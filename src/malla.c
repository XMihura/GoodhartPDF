#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "goodhart.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__SSE4_1__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern int gh_fast_op(const uint8_t **, const uint8_t *, char[4], double[6], char[128], char *);

/* Unlike a streaming sink, collect_vertices accepts out-of-order offsets. */
extern int gh_inflate_parallel_map(gh_pool *, const uint8_t *, size_t, uint64_t,
                                   gh_inflate_parallel_sink_fn, void *, uint64_t *);

/* Shared with the form renderer. */
int gh_fast_numbers(gh_doc *doc, gh_obj *obj, const char *key, double *a, int n)
{
    gh_obj *array = gh_dict_resolve(doc, obj, key);
    if (gh_array_len(array) != (size_t)n) return 0;
    for (int i = 0; i < n; ++i) {
        a[i] = gh_obj_as_double(gh_array_get(doc, array, i), NAN);
        if (!isfinite(a[i]) || fabs(a[i]) > 1e12) return 0;
    }
    return 1;
}

int gh_fast_matrix(gh_doc *doc, gh_obj *obj, gh_mat *m)
{
    *m = gh_mat_identity();
    if (!gh_dict_get(obj, "Matrix")) return 1;
    double a[6];
    if (!gh_fast_numbers(doc, obj, "Matrix", a, 6)) return 0;
    *m = (gh_mat){a[0], a[1], a[2], a[3], a[4], a[5]};
    return 1;
}

typedef struct {
    gh_mat m, mask_ctm;
    gh_obj *sh, *mask;
    gh_blend_mode bm;
    double alpha;
} paint;

/* A luminosity mask is evaluated in its group's blending color space.
 * Reusing RGB bytes is valid only for an RGB transparency group. */
static bool rgb_group(gh_doc *doc, gh_obj *group)
{
    return group && group->type == GH_OBJ_DICT &&
           gh_obj_is_name(gh_dict_resolve(doc, group, "S"), "Transparency") &&
           gh_obj_is_name(gh_dict_resolve(doc, group, "CS"), "DeviceRGB") &&
           (!gh_dict_get(group, "K") || !gh_obj_as_bool(gh_dict_resolve(doc, group, "K"), true));
}

static bool set_state(gh_doc *doc, gh_obj *gs, paint *state)
{
    if (!gs || gs->type != GH_OBJ_DICT) return false;
    /* Only accept the state we model. In particular, transfer functions
     * and overprinting cannot be folded into the cached RGB mesh. */
    for (size_t i = 0; i < gs->u.dict.len; ++i) {
        const char *key = gs->u.dict.entries[i].key;
        if (strcmp(key, "Type") && strcmp(key, "BM") && strcmp(key, "ca") &&
            strcmp(key, "CA") && strcmp(key, "SMask")) return false;
    }
    if (gh_dict_get(gs, "BM")) {
        gh_obj *mode = gh_dict_resolve(doc, gs, "BM");
        if (!gh_obj_as_name(mode)) return false;
        state->bm = gh_parse_blend_mode(mode);
        if (state->bm == GH_BM_NORMAL && !gh_obj_is_name(mode, "Normal") &&
            !gh_obj_is_name(mode, "Compatible")) return false;
    }
    if (gh_dict_get(gs, "ca")) {
        state->alpha = gh_obj_as_double(gh_dict_resolve(doc, gs, "ca"), NAN);
        if (!(state->alpha >= 0 && state->alpha <= 1)) return false;
    }
    if (gh_dict_get(gs, "SMask")) {
        gh_obj *mask = gh_dict_resolve(doc, gs, "SMask");
        if (gh_obj_is_name(mask, "None")) mask = NULL;
        else if (!mask || mask->type != GH_OBJ_DICT) return false;
        state->mask = mask;
        state->mask_ctm = state->m;
    }
    return true;
}

static int mesh_ops(gh_doc *doc, gh_obj *res, const uint8_t *data, size_t len,
                    gh_mat base, paint *draws, int max)
{
    const uint8_t *p = data;
    paint stack[32], state = {.m = base, .alpha = 1};
    int depth = 0, count = 0;
    char op[4], name[128];
    double a[6];
    if (!p || gh_dict_get(gh_dict_resolve(doc, res, "ColorSpace"), "DefaultRGB")) return 0;
    for (;;) {
        int n = gh_fast_op(&p, data + len, op, a, name, NULL);
        if (n < 0) return n == -2 && !depth ? count : 0;
        if (!!*name != (!strcmp(op, "gs") || !strcmp(op, "sh"))) return 0;
        if (!n && !strcmp(op, "q") && depth < 32) stack[depth++] = state;
        else if (!n && !strcmp(op, "Q") && depth) state = stack[--depth];
        else if (n == 6 && !strcmp(op, "cm"))
            state.m = gh_mat_mul((gh_mat){a[0], a[1], a[2], a[3], a[4], a[5]}, state.m);
        else if (!n && !strcmp(op, "gs")) {
            gh_obj *gs = gh_dict_resolve(doc, gh_dict_resolve(doc, res, "ExtGState"), name);
            if (!set_state(doc, gs, &state)) return 0;
        } else if (!n && !strcmp(op, "sh") && count < max) {
            gh_obj *s = gh_dict_resolve(doc, gh_dict_resolve(doc, res, "Shading"), name);
            if (!s || s->type != GH_OBJ_STREAM) return 0;
            state.sh = s;
            draws[count++] = state;
        } else return 0;
    }
}

/* A mask may share the first bitmap only if it samples the same mesh in
 * exactly the same device space and the form clip includes the viewport. */
static int same_mask(gh_doc *doc, paint *base, paint *over, int w, int h)
{
    gh_obj *mask = over->mask;
    if (!gh_obj_is_name(gh_dict_resolve(doc, mask, "S"), "Luminosity") ||
        gh_dict_get(mask, "TR") || gh_dict_get(mask, "BC")) return 0;
    gh_obj *form = gh_dict_resolve(doc, mask, "G");
    if (!form || form->type != GH_OBJ_STREAM) return 0;
    gh_obj *d = form->u.stream.dict;
    gh_mat m, inv;
    double bb[4];
    if (!gh_obj_is_name(gh_dict_resolve(doc, d, "Subtype"), "Form") ||
        gh_dict_get(d, "OC") || gh_dict_get(d, "Ref") ||
        !rgb_group(doc, gh_dict_resolve(doc, d, "Group")) ||
        !gh_fast_matrix(doc, d, &m) || !gh_fast_numbers(doc, d, "BBox", bb, 4)) return 0;
    m = gh_mat_mul(m, over->mask_ctm);
    if (!gh_mat_inv(m, &inv)) return 0;
    for (int i = 0; i < 4; ++i) {
        double x, y;
        /* Test the extreme sample centers. A fixed epsilon in form space
         * can cover the whole page after cm, and an exact edge test can
         * reject a full-page box due to roundoff in the inverse. */
        gh_mat_apply(inv, i & 1 ? w-.5 : .5, i & 2 ? h-.5 : .5, &x, &y);
        if (!(x > bb[0] && x < bb[2] && y > bb[1] && y < bb[3])) return 0;
    }
    uint8_t *ops = NULL;
    size_t len;
    if (gh_decode_stream(doc, form, 65536, &ops, &len) != GH_OK) return 0;
    paint draw;
    int n = mesh_ops(doc, gh_dict_resolve(doc, d, "Resources"), ops, len, m, &draw, 1);
    free(ops);
    return n == 1 && draw.sh == base->sh && !draw.mask && draw.alpha == 1 &&
           draw.bm == GH_BM_NORMAL && !memcmp(&draw.m, &base->m, sizeof(gh_mat));
}

enum { BLOCK = 16, MAX_BANDS = 64, RAW_LIMIT = 192u << 20 };
typedef struct {
    float lo, hi, left, right;
} bounds;

typedef struct {
    float x, y;
    const uint8_t *rgb;
} vertex;

typedef struct {
    uint8_t *raw, *ready, *rgba;
    int w, h, cols, rows, bands, blocks;
    float ax, bx, ay, by, tx, ty;
    bounds *range, *rows_y;
    int identity;
    uint8_t color[3][256];
    int failed[MAX_BANDS];
} lattice;

static inline float smaller(float a, float b) { return a < b ? a : b; }
static inline float larger(float a, float b) { return a > b ? a : b; }

static inline vertex decode(const lattice *s, const uint8_t *p)
{
    float x = p[0]*256 + p[1], y = p[2]*256 + p[3];
    return (vertex){s->tx + s->ax*x + s->bx*y, s->ty + s->ay*x + s->by*y, p+4};
}

/* Compute bounds for short runs of cells while copying the inflated
 * vertices. The last point of each run is shared with the next. */
static void row_bounds(lattice *s, int j, const uint8_t *p)
{
    float rowlo = INFINITY, rowhi = -INFINITY;
    for (int b = 0; b < s->blocks; b++) {
        int last = (b+1) * BLOCK;
#if defined(__SSE4_1__) || (defined(__aarch64__) && defined(__ARM_NEON))
        /* Axis-aligned transforms preserve the extrema in each axis.
         * Load pairs and discard the color bytes. The extra two
         * bytes of the last load lie in the shared endpoint. */
        if (last < s->cols && s->bx == 0 && s->ay == 0) {
            const uint8_t *q = p + 7*(last-BLOCK);
#if defined(__SSE4_1__)
            const __m128i swap = _mm_setr_epi8(1,0,3,2,8,7,10,9,-1,-1,-1,-1,-1,-1,-1,-1);
            __m128i l = _mm_set1_epi16(-1), r = _mm_setzero_si128();
            for (int k=0; k<BLOCK; k+=4) {
                __m128i a = _mm_loadu_si128((const __m128i *)(q+7*k));
                __m128i b = _mm_loadu_si128((const __m128i *)(q+7*k+14));
                __m128i xy = _mm_unpacklo_epi64(_mm_shuffle_epi8(a,swap),_mm_shuffle_epi8(b,swap));
                l = _mm_min_epu16(l,xy);
                r = _mm_max_epu16(r,xy);
            }
            l = _mm_min_epu16(l,_mm_srli_si128(l,8));
            r = _mm_max_epu16(r,_mm_srli_si128(r,8));
            l = _mm_min_epu16(l,_mm_srli_si128(l,4));
            r = _mm_max_epu16(r,_mm_srli_si128(r,4));
            float x0 = s->tx + s->ax*_mm_extract_epi16(l,0);
            float y0 = s->ty + s->by*_mm_extract_epi16(l,1);
            float x1 = s->tx + s->ax*_mm_extract_epi16(r,0);
            float y1 = s->ty + s->by*_mm_extract_epi16(r,1);
#elif defined(__aarch64__) && defined(__ARM_NEON)
            const uint8x16_t swap={1,0,3,2,8,7,10,9,17,16,19,18,24,23,26,25};
            uint16x8_t l=vdupq_n_u16(65535),r=vdupq_n_u16(0);
            for (int k=0;k<BLOCK;k+=4) {
                uint8x16x2_t data={{vld1q_u8(q+7*k),vld1q_u8(q+7*k+14)}};
                uint16x8_t xy=vreinterpretq_u16_u8(vqtbl2q_u8(data,swap));
                l=vminq_u16(l,xy);
                r=vmaxq_u16(r,xy);
            }
            uint16x4_t lo=vmin_u16(vget_low_u16(l),vget_high_u16(l));
            uint16x4_t hi=vmax_u16(vget_low_u16(r),vget_high_u16(r));
            lo=vmin_u16(lo,vext_u16(lo,lo,2));
            hi=vmax_u16(hi,vext_u16(hi,hi,2));
            float x0=s->tx+s->ax*vget_lane_u16(lo,0), y0=s->ty+s->by*vget_lane_u16(lo,1);
            float x1=s->tx+s->ax*vget_lane_u16(hi,0), y1=s->ty+s->by*vget_lane_u16(hi,1);
#endif
            vertex z = decode(s, p+7*last);
            s->range[j*s->blocks+b] = (bounds){smaller(z.y,smaller(y0,y1)),larger(z.y,larger(y0,y1)),
                                                smaller(z.x,smaller(x0,x1)),larger(z.x,larger(x0,x1))};
            rowlo=smaller(rowlo,s->range[j*s->blocks+b].lo);
            rowhi=larger(rowhi,s->range[j*s->blocks+b].hi);
            continue;
        }
#endif
        if (last >= s->cols) last = s->cols - 1;
        float lo = INFINITY, hi = -INFINITY, left = INFINITY, right = -INFINITY;
        for (int k = b*BLOCK; k <= last; k++) {
            vertex v = decode(s, p + 7*k);
            float y = v.y;
            left = smaller(left, v.x);
            right = larger(right, v.x);
            lo = smaller(lo, y);
            hi = larger(hi, y);
        }
        s->range[j*s->blocks + b] = (bounds){lo, hi, left, right};
        rowlo=smaller(rowlo,lo);
        rowhi=larger(rowhi,hi);
    }
    s->rows_y[j]=(bounds){rowlo,rowhi,0,0};
}

static void ranges(int task, void *ctx)
{
    lattice *s = ctx;
    int end = s->rows * (task + 1) / s->bands;
    for (int j = s->rows * task / s->bands; j < end; j++)
        if (!s->ready || !s->ready[j]) row_bounds(s,j,s->raw+(size_t)j*s->cols*7);
}

/* Traverse opaque cells in reverse paint order. A tile whose last
 * visible fragment has been resolved can reject earlier geometry. */
typedef struct {
    int stride, y0, remaining;
    uint16_t *left;
} coverage;

#if defined(__SSE4_1__)
static inline __m128 vertex_color(const uint8_t *p)
{
    /* Read from the last coordinate byte through blue, including at
     * the end of the vertex array. Discard the coordinate byte. */
    uint32_t x;
    memcpy(&x,p-1,sizeof x);
    return _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(x>>8)));
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t vertex_color(const uint8_t *p)
{
    uint32_t x;
    memcpy(&x,p-1,sizeof x);
    uint8x8_t rgb=vreinterpret_u8_u32(vdup_n_u32(x>>8));
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(rgb))));
}
#endif

static inline void fragment(lattice *s, coverage *cov, int x, int y, vertex a, vertex b, vertex c,
                            float u, float v)
{
    uint8_t *d = s->rgba + ((size_t)y * s->w + x) * 4;
    --cov->remaining;
    cov->left[((y-cov->y0)>>3)*cov->stride+(x>>3)]--;
#if defined(__SSE4_1__)
    if (s->identity) {
        __m128 rgb = vertex_color(a.rgb);
        __m128 color = rgb + _mm_set1_ps(u)*(vertex_color(b.rgb)-rgb)
                           + _mm_set1_ps(v)*(vertex_color(c.rgb)-rgb);
        __m128i ci = _mm_cvttps_epi32(color+_mm_set1_ps(.5f));
        ci = _mm_packs_epi32(ci,ci);
        uint32_t pixel = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(ci,ci)) | 0xff000000u;
        memcpy(d,&pixel,sizeof pixel);
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (s->identity) {
        float32x4_t rgb=vertex_color(a.rgb);
        float32x4_t t=vfmaq_n_f32(rgb,vsubq_f32(vertex_color(b.rgb),rgb),u);
        t=vfmaq_n_f32(t,vsubq_f32(vertex_color(c.rgb),rgb),v);
        uint16x4_t ci=vqmovn_u32(vcvtaq_u32_f32(t));
        uint8x8_t bytes=vqmovn_u16(vcombine_u16(ci,ci));
        uint32_t pixel=vget_lane_u32(vreinterpret_u32_u8(bytes),0) | 0xff000000u;
        memcpy(d,&pixel,sizeof pixel);
        return;
    }
#endif
    for (int k = 0; k < 3; k++) {
        float t = a.rgb[k] + u*(b.rgb[k]-a.rgb[k]) + v*(c.rgb[k]-a.rgb[k]);
        d[k] = s->color[k][(int)(smaller(255, larger(0, t)) + .5f)];
    }
    d[3] = 255;
}

static inline int triangle(lattice *s, coverage *cov, int top, int bottom, vertex a, vertex b, vertex c,
                           int64_t *budget)
{
    /* Vertices are shifted by half a pixel when decoded. */
    float x0 = larger(0, smaller(a.x, smaller(b.x, c.x)));
    float x1 = smaller(s->w-1, larger(a.x, larger(b.x, c.x)));
    int l = (int)ceilf(x0);
    if (l > x1) return 1;
    float y0 = larger(top, smaller(a.y, smaller(b.y, c.y)));
    float y1 = smaller(bottom, larger(a.y, larger(b.y, c.y)));
    int t = (int)ceilf(y0);
    if (t > y1) return 1;
    int r = (int)x1, bot = (int)y1;
    if (l == r && t == bot && s->rgba[((size_t)t*s->w+l)*4+3]) return 1;
    float dx = b.x-a.x, dy = b.y-a.y, ex = c.x-a.x, ey = c.y-a.y;
    float det = dx*ey - dy*ex;
    if (fabsf(det) < 1e-12f) return 1;
    float inv = 1.f/det;
    if (l == r && t == bot) {
        float u = ((l-a.x)*ey - (t-a.y)*ex)*inv;
        float v = ((t-a.y)*dx - (l-a.x)*dy)*inv;
        if (u >= 0 && v >= 0 && u+v <= 1) fragment(s, cov, l, t, a, b, c, u, v);
        return 1;
    }
    *budget -= (int64_t)(r-l+1)*(bot-t+1);
    if (*budget < 0) return 0;
    for (int y = t; y <= bot; y++) {
        int x = l;
#if defined(__aarch64__) && defined(__ARM_NEON)
        /* Test four centers at once for spans wider than the usual
         * subpixel cells. Only surviving lanes consume tile coverage. */
        for (; x+3 <= r; x+=4) {
            uint8x16_t seen=vld1q_u8(s->rgba+((size_t)y*s->w+x)*4);
            uint32x4_t mask=vceqzq_u32(vreinterpretq_u32_u8(seen));
            if (!vmaxvq_u32(mask)) continue;
            float32x4_t px=vsubq_f32((float32x4_t){x,x+1,x+2,x+3},vdupq_n_f32(a.x));
            float32x4_t u=vmulq_n_f32(vsubq_f32(vmulq_n_f32(px,ey),vdupq_n_f32((y-a.y)*ex)),inv);
            float32x4_t v=vmulq_n_f32(vfmsq_n_f32(vdupq_n_f32((y-a.y)*dx),px,dy),inv);
            mask=vandq_u32(mask,vcgezq_f32(vminq_f32(u,v)));
            mask=vandq_u32(mask,vcleq_f32(vaddq_f32(u,v),vdupq_n_f32(1)));
            unsigned bits=vaddvq_u32(vandq_u32(mask,(uint32x4_t){1,2,4,8}));
            while (bits) {
                int k=__builtin_ctz(bits);
                bits&=bits-1;
                fragment(s,cov,x+k,y,a,b,c,u[k],v[k]);
            }
        }
#endif
        for (; x <= r; x++) {
            if (s->rgba[((size_t)y*s->w+x)*4+3]) continue;
            float u = ((x-a.x)*ey - (y-a.y)*ex)*inv;
            float v = ((y-a.y)*dx - (x-a.x)*dy)*inv;
            if (u >= 0 && v >= 0 && u+v <= 1) fragment(s, cov, x, y, a, b, c, u, v);
        }
    }
    return 1;
}

static void band(int idx, void *ctx)
{
    lattice *s = ctx;
    int y0 = s->h*idx/s->bands, y1 = s->h*(idx+1)/s->bands - 1;
    memset(s->rgba+(size_t)y0*s->w*4,0,(size_t)(y1-y0+1)*s->w*4);
    int64_t budget = (int64_t)1024 * s->w * (y1-y0+1) + 16000000;
    int tw=(s->w+7)/8, th=(y1-y0+8)/8;
    coverage cov={.stride=tw,.y0=y0,.remaining=s->w*(y1-y0+1)};
    cov.left=malloc((size_t)tw*th*sizeof(uint16_t));
    if (!cov.left) { s->failed[idx]=1; return; }
    for (int y=0;y<th;y++) for (int x=0;x<tw;x++) {
        int width=s->w-8*x, height=y1-y0+1-8*y;
        cov.left[y*tw+x]=(width<8 ? width : 8)*(height<8 ? height : 8);
    }
    for (int j = s->rows-2; j >= 0 && cov.remaining; --j) {
        if (smaller(s->rows_y[j].lo,s->rows_y[j+1].lo)>y1 ||
            larger(s->rows_y[j].hi,s->rows_y[j+1].hi)<y0) continue;
        const uint8_t *row = s->raw + (size_t)j*s->cols*7;
        bounds *u = s->range + j*s->blocks, *v = u + s->blocks;
        for (int b = s->blocks-1; b >= 0; b--) {
            if (smaller(u[b].lo, v[b].lo) > y1 || larger(u[b].hi, v[b].hi) < y0) continue;
            float left=smaller(u[b].left,v[b].left), right=larger(u[b].right,v[b].right);
            if (left>s->w-1 || right<0) continue;
            int xl=(int)larger(0,left)>>3, xr=(int)smaller(s->w-1,right)>>3;
            int yt=((int)larger(y0,smaller(u[b].lo,v[b].lo))-y0)>>3;
            int yb=((int)smaller(y1,larger(u[b].hi,v[b].hi))-y0)>>3;
            int visible=0;
            for (int y=yt;y<=yb && !visible;y++)
                for (int x=xl;x<=xr;x++) if (cov.left[y*tw+x]) { visible=1; break; }
            if (!visible) continue;
            int first = b * BLOCK, last = first + BLOCK;
            if (last >= s->cols) last = s->cols - 1;
            const uint8_t *p = row + 7*last;
            vertex b1 = decode(s, p), d = decode(s, p + 7*s->cols);
            for (int i = last; i > first; i--) {
                p -= 7;
                vertex a = decode(s, p), c = decode(s, p + 7*s->cols);
                if (!triangle(s, &cov, y0, y1, b1, d, c, &budget) ||
                    !triangle(s, &cov, y0, y1, a, b1, c, &budget)) {
                    s->failed[idx] = 1;
                    free(cov.left);
                    return;
                }
                b1 = a;
                d = c;
            }
        }
    }
    free(cov.left);
}

/* A band traverses vertices backwards. Retain a single contiguous lattice
 * and reuse its pages for the next shading, without reallocating/copying
 * earlier chunks. Only the part actually decoded is touched. */
static int collect_vertices(const uint8_t *p, size_t n, uint64_t offset, void *ctx)
{
    if (offset > RAW_LIMIT || n > RAW_LIMIT-offset) return GH_ERR_LIMIT;
    lattice *s = ctx;
    size_t stride = 7*s->cols;
    /* Only process complete rows here. Disjoint chunks may arrive in any
     * order. The ranges pass after inflation handles rows spanning chunks. */
    size_t head = (stride-offset%stride)%stride;
    if (head > n) head = n;
    memcpy(s->raw+offset,p,n);
    offset += head;
    p += head;
    n -= head;
    while (n >= stride) {
        int row = (int)(offset/stride);
        row_bounds(s,row,p);
        s->ready[row] = 1;
        offset += stride;
        p += stride;
        n -= stride;
    }
    return GH_OK;
}

static int render_mesh(gh_doc *doc, paint draw, int w, int h, uint8_t **bitmap, uint8_t **scratch)
{
    gh_obj *d = draw.sh->u.stream.dict;
    gh_obj *columns = gh_dict_resolve(doc, d, "VerticesPerRow");
    if (!columns || columns->type != GH_OBJ_INT) return 0;
    int64_t cols = columns->u.i;
    /* Unlike a Type 1 function shading, a lattice has no shading matrix. */
    gh_mat m = draw.m;
    double a[10];
    if (cols < 100 || cols > 1000000 ||
        gh_obj_as_double(gh_dict_resolve(doc, d, "ShadingType"), 0) != 5 ||
        gh_obj_as_double(gh_dict_resolve(doc, d, "BitsPerCoordinate"), 0) != 16 ||
        gh_obj_as_double(gh_dict_resolve(doc, d, "BitsPerComponent"), 0) != 8 ||
        !gh_obj_is_name(gh_dict_resolve(doc, d, "ColorSpace"), "DeviceRGB") ||
        gh_dict_get(d, "Function") || gh_dict_get(d, "BBox") || gh_dict_get(d, "Background") ||
        gh_dict_get(d, "F") || gh_dict_get(d, "OC") ||
        !gh_fast_numbers(doc, d, "Decode", a, 10)) return 0;
    double dx = (a[1] - a[0])/65535., dy = (a[3] - a[2])/65535.;
    lattice s = {.w=w, .h=h, .cols=(int)cols, .ax=m.a*dx, .bx=m.c*dy, .ay=m.b*dx, .by=m.d*dy,
                 .tx=m.e + m.a*a[0] + m.c*a[2] - .5, .ty=m.f + m.b*a[0] + m.d*a[2] - .5};
    if (!(fabsf(s.tx)+fabsf(s.ty)+65535*(fabsf(s.ax)+fabsf(s.bx)+fabsf(s.ay)+fabsf(s.by)) < 1e8))
        return 0;
    s.identity = 1;
    for (int k = 0; k < 3; k++) {
        double lo = a[4+2*k], hi = a[5+2*k];
        if (lo != 0 || hi != 1) s.identity = 0;
        if (lo < 0 || lo > 1 || hi < 0 || hi > 1) return 0;
        for (int i = 0; i < 256; i++) s.color[k][i] = (uint8_t)(lo*255 + i*(hi-lo) + .5);
    }
    gh_stream_span span;
    if (gh_stream_raw_span(doc, draw.sh, &span) != GH_OK) return -1;
    gh_pool *pool = gh_doc_pool(doc);
    uint8_t *raw = NULL;
    size_t len = 0;
    int result = -1;
    s.blocks = (s.cols - 2)/BLOCK + 1;
    if (gh_stream_is_plain_flate(doc, draw.sh) && span.len >= (4u<<20)) {
        if (!*scratch) {
            *scratch = aligned_alloc(2u<<20, RAW_LIMIT);
            if (!*scratch) return -1;
#ifdef MADV_HUGEPAGE
            (void)madvise(*scratch, RAW_LIMIT, MADV_HUGEPAGE);
#endif
        }
        int max_rows = RAW_LIMIT/(7*cols);
        s.raw = *scratch;
        s.ready = calloc(max_rows,1);
        s.range = malloc((size_t)(s.blocks+1)*max_rows*sizeof(bounds));
        uint64_t total;
        if (!s.range || !s.ready) goto done;
        s.rows_y = s.range + s.blocks*max_rows;
        if (gh_inflate_parallel_map(pool, span.data, span.len, RAW_LIMIT,
                                    collect_vertices, &s, &total) != GH_OK) goto done;
        len = (size_t)total;
    } else {
        if (gh_decode_stream(doc, draw.sh, RAW_LIMIT, &raw, &len) != GH_OK) return -1;
        s.raw = raw;
    }
    if (len < 70000 || len % (7*cols) || len < (size_t)(14*cols)) {
        result = 0;
        goto done;
    }
    s.rows = (int)(len/(7*cols));
    s.bands = gh_pool_threads(pool);
    if (s.bands > MAX_BANDS) s.bands = MAX_BANDS;
    if (s.bands > h) s.bands = h;
    if (!s.range) {
        s.range = malloc((size_t)(s.blocks+1)*s.rows*sizeof(bounds));
        if (s.range) s.rows_y=s.range+s.blocks*s.rows;
    }
    s.rgba = *bitmap = malloc((size_t)w*h*4);
    if (s.range && s.rgba) {
        gh_pool_run(pool, ranges, &s, s.bands);
        gh_pool_run(pool, band, &s, s.bands);
        result = 1;
        for (int i = 0; i < s.bands; i++) if (s.failed[i]) result = -1;
    }
done:
    free(s.ready);
    free(s.range);
    free(raw);
    return result;
}

typedef struct {
    uint8_t *layers[2], *out;
    paint draws[2];
    int width;
    bool page_group;
} composite;

static inline double min3(const double *a)
{
    double t = a[0] < a[1] ? a[0] : a[1];
    return t < a[2] ? t : a[2];
}

static inline double max3(const double *a)
{
    double t = a[0] > a[1] ? a[0] : a[1];
    return t > a[2] ? t : a[2];
}

/* SetSat, then SetLum. All inputs are finite and normalized here. */
static inline void hue(const double *base, const double *over, double *out)
{
    double lo = min3(over), span = max3(over)-lo;
    double scale = span > 0 ? (max3(base)-min3(base))/span : 0;
    for (int i=0; i<3; ++i) out[i] = (over[i]-lo)*scale;
    double lum = .30*base[0]+.59*base[1]+.11*base[2];
    double shift = lum-(.30*out[0]+.59*out[1]+.11*out[2]);
    for (int i=0; i<3; ++i) out[i] += shift;
    double low = min3(out), high = max3(out);
    if (low < 0)
        for (int i=0; i<3; ++i) out[i] = lum+(out[i]-lum)*lum/(lum-low);
    if (high > 1)
        for (int i=0; i<3; ++i) out[i] = lum+(out[i]-lum)*(1-lum)/(high-lum);
}

#if defined(__AVX2__)
/* Hue with an opaque base and a luminosity mask. Work in byte units.
 * SetSat and ClipColor both scale each channel's deviation from the
 * luminosity by the same amount, so they need only one scale per pixel. */
static inline __m256 lum8(__m256 r, __m256 g, __m256 b)
{
    return r*_mm256_set1_ps(.30f) + g*_mm256_set1_ps(.59f) + b*_mm256_set1_ps(.11f);
}

static inline __m256 channel8(__m256i v, int shift)
{
    return _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(v,shift),_mm256_set1_epi32(255)));
}

static inline int hue_row(const composite *s, int i, int end)
{
    __m256 one = _mm256_set1_ps(1), white = _mm256_set1_ps(255);
    __m256 alpha = _mm256_set1_ps(s->draws[1].alpha/255.);
    for (; i+8 <= end; i+=8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(s->layers[0]+4*i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(s->layers[1]+4*i));
        __m256 r = channel8(a,0), g = channel8(a,8), blue = channel8(a,16);
        __m256 x = channel8(b,0), y = channel8(b,8), z = channel8(b,16);
        __m256 lum = lum8(r,g,blue), src = lum8(x,y,z);
        __m256 sat = _mm256_max_ps(r,_mm256_max_ps(g,blue))-_mm256_min_ps(r,_mm256_min_ps(g,blue));
        __m256 lo = _mm256_min_ps(x,_mm256_min_ps(y,z)), hi = _mm256_max_ps(x,_mm256_max_ps(y,z));
        __m256 scale = _mm256_and_ps(_mm256_cmp_ps(hi,lo,_CMP_GT_OQ),sat/_mm256_max_ps(one,hi-lo));
        /* Clamp the scale at each end of the gamut. A grey source has
         * zero deviations, independent of the saturation scale. */
        __m256 eps = _mm256_set1_ps(1.e-6f);
        scale = _mm256_min_ps(scale,lum/_mm256_max_ps(eps,src-lo));
        scale = _mm256_min_ps(scale,(white-lum)/_mm256_max_ps(eps,hi-src));
        __m256 mix = _mm256_and_ps(alpha*lum,_mm256_castsi256_ps(_mm256_srai_epi32(b,31)));
        __m256 half = _mm256_set1_ps(.5f);
        __m256i red = _mm256_cvttps_epi32(r + mix*(lum+scale*(x-src)-r)+half);
        __m256i green = _mm256_cvttps_epi32(g + mix*(lum+scale*(y-src)-g)+half);
        __m256i blue8 = _mm256_cvttps_epi32(blue + mix*(lum+scale*(z-src)-blue)+half);
        __m256i rgb = _mm256_or_si256(red,_mm256_or_si256(_mm256_slli_epi32(green,8),_mm256_slli_epi32(blue8,16)));
        rgb = _mm256_or_si256(rgb,_mm256_cmpeq_epi32(a,_mm256_setzero_si256()));
        __m128i pack = _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1);
        rgb = _mm256_shuffle_epi8(rgb,_mm256_broadcastsi128_si256(pack));
        __m128i l = _mm256_castsi256_si128(rgb), h = _mm256_extracti128_si256(rgb,1);
        _mm_storeu_si128((__m128i *)(s->out+3*i),_mm_or_si128(l,_mm_slli_si128(h,12)));
        _mm_storel_epi64((__m128i *)(s->out+3*i+16),_mm_srli_si128(h,4));
    }
    return i;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t lum4(float32x4_t r,float32x4_t g,float32x4_t b)
{
    return vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(r,.30f),g,.59f),b,.11f);
}

static inline float32x4_t channel4(uint32x4_t v)
{
    return vcvtq_f32_u32(vandq_u32(v,vdupq_n_u32(255)));
}

static inline uint32x4_t hue_channel(float32x4_t base,float32x4_t over,float32x4_t lum,
                                     float32x4_t src,float32x4_t scale,float32x4_t mix)
{
    float32x4_t ink=vfmaq_f32(lum,scale,vsubq_f32(over,src));
    return vcvtaq_u32_f32(vfmaq_f32(base,mix,vsubq_f32(ink,base)));
}

static inline int hue_row(const composite *s,int i,int end)
{
    float32x4_t one=vdupq_n_f32(1),white=vdupq_n_f32(255),eps=vdupq_n_f32(1.e-6f);
    float alpha=s->draws[1].alpha/255.;
    for (;i+4<=end;i+=4) {
        uint32x4_t a=vreinterpretq_u32_u8(vld1q_u8(s->layers[0]+4*i));
        uint32x4_t b=vreinterpretq_u32_u8(vld1q_u8(s->layers[1]+4*i));
        float32x4_t r=channel4(a),g=channel4(vshrq_n_u32(a,8)),blue=channel4(vshrq_n_u32(a,16));
        float32x4_t x=channel4(b),y=channel4(vshrq_n_u32(b,8)),z=channel4(vshrq_n_u32(b,16));
        float32x4_t lum=lum4(r,g,blue),src=lum4(x,y,z);
        float32x4_t sat=vsubq_f32(vmaxq_f32(r,vmaxq_f32(g,blue)),vminq_f32(r,vminq_f32(g,blue)));
        float32x4_t lo=vminq_f32(x,vminq_f32(y,z)),hi=vmaxq_f32(x,vmaxq_f32(y,z));
        float32x4_t scale=vdivq_f32(sat,vmaxq_f32(one,vsubq_f32(hi,lo)));
        scale=vbslq_f32(vcgtq_f32(hi,lo),scale,vdupq_n_f32(0));
        scale=vminq_f32(scale,vdivq_f32(lum,vmaxq_f32(eps,vsubq_f32(src,lo))));
        scale=vminq_f32(scale,vdivq_f32(vsubq_f32(white,lum),vmaxq_f32(eps,vsubq_f32(hi,src))));
        float32x4_t mix=vbslq_f32(vceqzq_u32(b),vdupq_n_f32(0),vmulq_n_f32(lum,alpha));
        uint32x4_t rgb=hue_channel(r,x,lum,src,scale,mix);
        rgb=vorrq_u32(rgb,vshlq_n_u32(hue_channel(g,y,lum,src,scale,mix),8));
        rgb=vorrq_u32(rgb,vshlq_n_u32(hue_channel(blue,z,lum,src,scale,mix),16));
        rgb=vorrq_u32(rgb,vceqzq_u32(a));
        uint8x16_t packed=vqtbl1q_u8(vreinterpretq_u8_u32(rgb),
                                      (uint8x16_t){0,1,2,4,5,6,8,9,10,12,13,14,0,0,0,0});
        memcpy(s->out+3*i,&packed,12);
    }
    return i;
}
#endif

static void composite_row(int y, void *ctx)
{
    composite *s = ctx;
    int end = (y+1)*s->width;
    paint a = s->draws[0], b = s->draws[1];
    int i = y*s->width;
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
    if (a.alpha == 1 && s->layers[1] && b.mask && b.bm == GH_BM_HUE)
        i = hue_row(s,i,end);
#endif
    for (; i < end; i++) {
        uint8_t *base = s->layers[0] + 4*i;
        uint8_t *over = s->layers[1] ? s->layers[1] + 4*i : NULL;
        double rgb[3], src[3], mix[3];
        double base_alpha = base[3] ? a.alpha : 0;
        for (int c = 0; c < 3; c++) rgb[c] = 1 - base_alpha + base_alpha*base[c]/255.;
        if (over && over[3]) {
            double alpha = b.alpha;
            if (b.mask)
                alpha *= base[3] ? (.30*base[0] + .59*base[1] + .11*base[2])/255. : 0;
            for (int c = 0; c < 3; c++) src[c] = over[c]/255.;
            /* Inside a page transparency group the backdrop starts clear.
             * Blend against its unassociated color before flattening to
             * white. Where the base is absent the source paints directly. */
            if (s->page_group && base_alpha < 1 && b.bm != GH_BM_NORMAL) {
                double backdrop[3];
                for (int c = 0; c < 3; c++) backdrop[c] = base[c]/255.;
                gh_blend_rgb(b.bm, backdrop, src, mix);
                for (int c = 0; c < 3; c++) mix[c] = src[c] + base_alpha*(mix[c]-src[c]);
            } else if (b.bm == GH_BM_HUE) hue(rgb, src, mix);
            else gh_blend_rgb(b.bm, rgb, src, mix);
            for (int c = 0; c < 3; c++) rgb[c] += alpha*(mix[c]-rgb[c]);
        }
        for (int c = 0; c < 3; c++)
            s->out[3*i+c] = (uint8_t)(rgb[c] >= 1 ? 255 : rgb[c] <= 0 ? 0 : 255*rgb[c]+.5);
    }
}

int gh_try_malla(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (!doc || !page || !out || w < 1 || h < 1 || w > GH_MAX_SIDE_PX || h > GH_MAX_SIDE_PX ||
        (size_t)w*h > 32u*1024*1024 || !gh_dict_resolve(doc, page->resources, "Shading")) return 0;
    bool page_group = gh_dict_get(page->page_dict, "Group") != NULL;
    if (page_group && !rgb_group(doc, gh_dict_resolve(doc, page->page_dict, "Group"))) return 0;
    uint8_t *buf = NULL;
    size_t len;
    if (gh_page_contents_decode(doc, page->page_dict, 65536, &buf, &len) != GH_OK) return 0;
    composite s = {.width=w, .out=out, .page_group=page_group};
    int n = mesh_ops(doc, page->resources, buf, len, gh_page_to_device_mat(page, w, h), s.draws, 2);
    free(buf);
    if (!n || s.draws[0].mask || s.draws[0].bm != GH_BM_NORMAL ||
        (s.draws[1].mask && !same_mask(doc, s.draws, s.draws+1, w, h))) return 0;
    int result = 1;
    uint8_t *scratch = NULL;
    for (int i = 0; i < n && result == 1; i++)
        result = render_mesh(doc, s.draws[i], w, h, &s.layers[i], &scratch);
    free(scratch);
    if (result == 1) gh_pool_run(gh_doc_pool(doc), composite_row, &s, h);
    free(s.layers[0]);
    free(s.layers[1]);
    return result;
}
