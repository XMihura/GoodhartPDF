#include "goodhart.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

int gh_inflate_parallel_map(gh_pool *, const uint8_t *, size_t, uint64_t,
                            gh_inflate_parallel_sink_fn, void *, uint64_t *);

/* Small content streams used by images, meshes and forms. The scanner is
 * deliberately limited to the operand types accepted by these renderers.
 * Keep strings binary-safe while parsing, then reject non-Latin labels. */
static int delimiter(unsigned char c)
{
    return c <= ' ' || c == '/' || c == '%' || c == '[' || c == ']' ||
           c == '(' || c == ')' || c == '<' || c == '>';
}

static int label_bytes(gh_obj *o, char *out)
{
    int n = 0;
    if (!o) return 0;
    size_t count = o->type == GH_OBJ_ARRAY ? o->u.arr.len : 1;
    for (size_t i = 0; i < count; ++i) {
        gh_obj *v = o->type == GH_OBJ_ARRAY ? o->u.arr.items[i] : o;
        if (!v || v->type != GH_OBJ_STRING || v->u.str.len > (size_t)(255 - n) ||
            memchr(v->u.str.ptr, 0, v->u.str.len)) return 0;
        memcpy(out + n, v->u.str.ptr, v->u.str.len);
        n += (int)v->u.str.len;
    }
    out[n] = 0;
    return 1;
}

/* Shared by the other small-stream paths. Returns the number of numeric
 * operands, -1 on an invalid token, or -2 at a clean end of stream. */
int gh_fast_op(const uint8_t **cursor, const uint8_t *end, char op[4],
               double a[6], char name[128], char *label)
{
    const uint8_t *p = *cursor;
    int n = 0, string = 0;
    name[0] = 0;
    if (label) label[0] = 0;
    for (;;) {
        while (p < end && *p <= ' ') ++p;
        if (p == end) return n || *name || string ? -1 : -2;
        if (*p == '%') {
            while (p < end && *p != '\n' && *p != '\r') ++p;
        } else if ((*p >= '0' && *p <= '9') || *p == '.' || *p == '-' || *p == '+') {
            const uint8_t *q;
            if (n == 6 || !gh_read_double(p, end, &q, &a[n]) || q <= p ||
                (q < end && !delimiter(*q)) || !isfinite(a[n]) || fabs(a[n]) > 1e12) return -1;
            p = q;
            n++;
        } else if (*p == '/') {
            const uint8_t *start = ++p;
            while (p < end && !delimiter(*p)) ++p;
            if (*name || p == start || p - start > 3*127) return -1;
            if (memchr(start, '#', p-start)) {
                /* Decode exactly once, using the same lexer as dictionary keys. */
                size_t used = 0;
                gh_obj *key = gh_parse_obj_from_bytes(start-1, p-start+1, &used);
                bool ok = gh_obj_as_name(key) && key->u.str.len < 128 &&
                          !memchr(key->u.str.ptr, 0, key->u.str.len);
                if (ok) memcpy(name, key->u.str.ptr, key->u.str.len+1);
                gh_obj_free(key);
                if (!ok) return -1;
            } else {
                if (p - start >= 128) return -1;
                memcpy(name, start, p - start);
                name[p - start] = 0;
            }
        } else if (*p == '(' || *p == '<' || *p == '[') {
            if (!label || string || (*p == '<' && end - p >= 2 && p[1] == '<')) return -1;
            size_t used = 0;
            gh_obj *o = gh_parse_obj_from_bytes(p, end - p, &used);
            int ok = label_bytes(o, label);
            gh_obj_free(o);
            if (!ok || !used || used > (size_t)(end - p)) return -1;
            p += used;
            string = 1;
        } else {
            const uint8_t *start = p;
            while (p < end && !delimiter(*p)) ++p;
            if (p == start || p - start > 3) return -1;
            memcpy(op, start, p - start);
            op[p - start] = 0;
            if (string != (!strcmp(op, "Tj") || !strcmp(op, "TJ"))) return -1;
            *cursor = p;
            return n;
        }
    }
}

/* Shared page path interpreter and scan converter in babel.c. */
struct gh_layers;
struct gh_layers *gh_image_layers(gh_doc *, const gh_page_info *, int, int, gh_obj **, gh_mat *);
void gh_paint_image_layers(gh_pool *, const struct gh_layers *, int, int, uint8_t *, bool);

typedef struct {
    int lo, hi, device;
    double coverage;
} interval;

typedef struct {
    int nx, ny, current, stride;
    int dx, dy, groups;
    interval *x, *y;
    uint16_t *small;
    uint32_t *wide;
    uint8_t *pixels;
    _Atomic uint64_t *sums;
    bool packed;
    uint64_t offset;
    double scale[3], bias[3];
} box_filter;

/* A complete box often fits in three 21-bit channels. A single atomic
 * addition then merges the whole RGB contribution, without any carries
 * between channels. Larger boxes use separate counters. */
enum { SUM_BITS = 21, SUM_MASK = (1u << SUM_BITS) - 1 };

static inline void add_box(const box_filter *f, int index, uint64_t r, uint64_t g, uint64_t b)
{
    if (f->packed) {
        uint64_t rgb = r | (g << SUM_BITS) | (b << (2*SUM_BITS));
        atomic_fetch_add_explicit(&f->sums[index], rgb, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&f->sums[3*index], r, memory_order_relaxed);
        atomic_fetch_add_explicit(&f->sums[3*index+1], g, memory_order_relaxed);
        atomic_fetch_add_explicit(&f->sums[3*index+2], b, memory_order_relaxed);
    }
}

/* Round shared source boundaries identically from either side. Keep the
 * actual footprint of the transformed unit square for edge compositing. */
static int intervals(interval *out, int src, int dst, double start, double step,
                     bool interpolate, bool top_down)
{
    double finish = start + step;
    if (fabs(start - round(start)) < 1e-9) start = round(start);
    if (fabs(finish - round(finish)) < 1e-9) finish = round(finish);
    double low = fmin(start, finish), high = fmax(start, finish);
    int first = (int)floor(fmin(dst, fmax(0, low)));
    int last = (int)ceil(fmin(dst, fmax(0, high)));
    int count = 0;
    for (int k = first; k < last; ++k) {
        int j = step < 0 ? last - 1 - (k - first) : k;
        double a = fmax(j, low), b = fmin(j + 1, high);
        if (a >= b) continue;
        if (!interpolate) {
            /* Default PDF image sampling selects one source pixel at the
             * device pixel center. A row boundary belongs to the row above
             * it because PDF image space has its origin at the bottom. */
            double pos = (j + .5 - start) / (finish - start);
            if (top_down ? (pos <= 0 || pos > 1) : (pos < 0 || pos >= 1)) continue;
            int ksrc = top_down ? (int)ceil(pos * src) - 1 : (int)(pos * src);
            out[count++] = (interval){ksrc, ksrc + 1, j, 1};
            continue;
        }
        double left = ((step < 0 ? b : a) - start) * src / (finish - start);
        double right = ((step < 0 ? a : b) - start) * src / (finish - start);
        int lo = (int)(fmin(src, fmax(0, left)) + .5);
        int hi = (int)(fmin(src, fmax(0, right)) + .5);
        if (hi <= lo) {
            lo = (int)fmin(src-1, fmax(0, (left+right)*.5));
            hi = lo+1;
        }
        /* A sliver can round to zero samples. Give it the adjacent sample
         * and keep neighboring multi-sample intervals disjoint. */
        if (count && out[count-1].hi > lo) {
            interval *prev = out+count-1;
            if (prev->hi - prev->lo > 1) prev->hi = lo;
            else if (hi - lo > 1) lo = prev->hi;
        }
        out[count++] = (interval){lo, hi, j, b-a};
    }
    return count;
}

static void finish_row(box_filter *f, int index)
{
    interval y = f->y[index];
    for (int i = 0; i < f->nx; i++) {
        interval x = f->x[i];
        uint64_t s[3] = {0, 0, 0};
        int end = 3 * x.hi;
        if (f->sums && !f->small) {
            int pos = index*f->nx+i;
            if (f->packed) {
                uint64_t rgb = atomic_load_explicit(&f->sums[pos], memory_order_relaxed);
                for (int c = 0; c < 3; c++) s[c] = (rgb >> (c*SUM_BITS)) & SUM_MASK;
            } else for (int c = 0; c < 3; c++)
                s[c] = atomic_load_explicit(&f->sums[3*pos+c], memory_order_relaxed);
        } else if (f->small) {
            for (int k = 3 * x.lo; k < end; k += 3) {
                s[0] += f->small[k];
                s[1] += f->small[k+1];
                s[2] += f->small[k+2];
            }
        } else {
            for (int k = 3 * x.lo; k < end; k += 3) {
                s[0] += f->wide[k];
                s[1] += f->wide[k+1];
                s[2] += f->wide[k+2];
            }
        }
        if (f->sums && f->small) {
            add_box(f, index*f->nx+i, s[0], s[1], s[2]);
            continue;
        }
        uint8_t *dst = f->pixels + x.device * f->dx + y.device * f->dy;
        double alpha = x.coverage * y.coverage;
        uint64_t count = (uint64_t)(x.hi - x.lo) * (y.hi - y.lo);
        for (int c = 0; c < 3; c++) {
            double v = f->bias[c] + (s[c] / (double)count) * f->scale[c];
            if (alpha < 1) v = alpha*v + (1-alpha)*dst[c];
            dst[c] = (uint8_t)(v <= 0 ? 0 : v >= 255 ? 255 : v + .5);
        }
    }
}

static void output_row(int index, void *ctx)
{
    finish_row(ctx, index);
}

/* Vertical sums first, with one contiguous vectorizable add per byte.
 * The input may start or finish part way through any RGB triplet. */
static int consume(const uint8_t *restrict src, size_t len, uint64_t off, void *ctx)
{
    box_filter *f = ctx;
    if (off != f->offset) return -1;
    f->offset += len;
    int row = (int)(off / f->stride), col = (int)(off % f->stride);
    while (len && f->current < f->ny) {
        interval y = f->y[f->current];
        size_t n = (size_t)(f->stride - col);
        if (n > len) n = len;
        int rows = 1;
        if (f->small && !col && row >= y.lo && y.hi-row >= 4 && len >= 4*n) {
            /* Combine four full scanlines per pass over the accumulator.
             * Each destination element is at most 257*255 = UINT16_MAX. */
            uint16_t *restrict dst = f->small;
            const uint8_t *b = src+n, *c = b+n, *d = c+n;
            if (row == y.lo) {
                for (size_t i = 0; i < n; i++) dst[i] = src[i]+b[i]+c[i]+d[i];
            } else {
                for (size_t i = 0; i < n; i++) dst[i] += src[i]+b[i]+c[i]+d[i];
            }
            rows = 4;
        } else if (row >= y.lo) {
            if (f->small) {
                uint16_t *restrict dst = f->small + col;
                if (y.lo == row) {
                    for (size_t i = 0; i < n; i++) dst[i] = src[i];
                    if (f->sums && col + n < (size_t)f->stride)
                        memset(dst+n, 0, (f->stride - col - n) * sizeof(*dst));
                } else for (size_t i = 0; i < n; i++) dst[i] += src[i];
            } else {
                uint32_t *restrict dst = f->wide + col;
                if (y.lo == row) for (size_t i = 0; i < n; i++) dst[i] = src[i];
                else for (size_t i = 0; i < n; i++) dst[i] += src[i];
            }
        }
        len -= n*rows;
        src += n*rows;
        col += (int)n;
        if (col == f->stride) {
            col = 0;
            row += rows;
            while (f->current < f->ny && f->y[f->current].hi == row)
                finish_row(f, f->current++);
        }
    }
    return 0;
}

#ifdef __AVX2__
/* A 15-byte step keeps the channels aligned. The sixteenth lane overlaps
 * the next group, so only lanes 0..14 are included in the result. */
static inline __m256i sum_rgb(__m256i accum, const uint8_t *p, int n)
{
    const uint8_t *end = p + n;
    while (end - p >= 61) {
        __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p));
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+15)));
        __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+30)));
        __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+45)));
        accum = _mm256_add_epi16(accum, _mm256_add_epi16(_mm256_add_epi16(a,b),
                                                         _mm256_add_epi16(c,d)));
        p += 60;
    }
    /* After the four-way loop, at most three full groups remain.
     * Keep the independent loads and additions off one dependency chain. */
    if (end - p >= 31) {
        __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p));
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p+15)));
        accum = _mm256_add_epi16(accum, _mm256_add_epi16(a,b));
        p += 30;
    }
    if (end - p >= 16) {
        __m128i bytes = _mm_loadu_si128((const __m128i *)p);
        accum = _mm256_add_epi16(accum, _mm256_cvtepu8_epi16(bytes));
        p += 15;
    }
    /* A final backward load is always inside this span. Align the last
     * five pixels to RGB and discard lanes already accounted for. */
    __m128i bytes = _mm_srli_si128(_mm_loadu_si128((const __m128i *)(end-16)), 1);
    __m128i left = _mm_set1_epi8((char)(end - p));
    __m128i lane = _mm_setr_epi8(14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,15);
    bytes = _mm_and_si128(bytes, _mm_cmpgt_epi8(left, lane));
    return _mm256_add_epi16(accum, _mm256_cvtepu8_epi16(bytes));
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
/* LD3 keeps RGB channels separate even for a partial last scanline.
 * On dot-product cores, accumulate four adjacent samples per 32-bit
 * lane. Otherwise each 16-byte add contributes two samples per lane,
 * exactly two groups in the overflow bound used by partial(). */
#ifdef __ARM_FEATURE_DOTPROD
typedef uint32x4x3_t rgb_sum;
#else
typedef uint16x8x3_t rgb_sum;
#endif

static inline rgb_sum sum_rgb(rgb_sum accum, const uint8_t *p, int n)
{
    const uint8_t *end = p + n;
    while (end - p >= 48) {
        uint8x16x3_t rgb = vld3q_u8(p);
        for (int c = 0; c < 3; ++c) {
#ifdef __ARM_FEATURE_DOTPROD
            accum.val[c] = vdotq_u32(accum.val[c], rgb.val[c], vdupq_n_u8(1));
#else
            accum.val[c] = vpadalq_u8(accum.val[c], rgb.val[c]);
#endif
        }
        p += 48;
    }
    if (p < end) {
        /* If more than eight pixels remain, take eight first. The
         * backward load always fits because spans have >=8 pixels. */
        uint8x8x3_t first = {0};
        if (end - p > 24) {
            first = vld3_u8(p);
            p += 24;
        }
        const uint8x8_t lanes = {21,18,15,12,9,6,3,0};
        uint8x8_t mask = vclt_u8(lanes, vdup_n_u8((uint8_t)(end-p)));
        uint8x8x3_t last = vld3_u8(end-24);
        for (int c = 0; c < 3; ++c) {
            uint8x8_t tail = vand_u8(last.val[c], mask);
#ifdef __ARM_FEATURE_DOTPROD
            uint8x16_t rgb = vcombine_u8(first.val[c], tail);
            accum.val[c] = vdotq_u32(accum.val[c], rgb, vdupq_n_u8(1));
#else
            accum.val[c] = vaddq_u16(accum.val[c], vaddl_u8(first.val[c], tail));
#endif
        }
    }
    return accum;
}
#endif

#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
static void reduce_boxes(const box_filter *f, const uint8_t *src, size_t len, uint64_t off)
{
    int stride = f->stride;
    int first = off / stride, last = (off + len - 1) / stride;
    int start = off % stride, end = (off + len - 1) % stride + 1;
    for (int j = f->current; j < f->ny && f->y[j].lo <= last; ++j) {
        int top = first > f->y[j].lo ? first : f->y[j].lo;
        int bottom = last + 1 < f->y[j].hi ? last + 1 : f->y[j].hi;
        for (int i = 0; i < f->nx; ++i) {
            int a = 3*f->x[i].lo, b = 3*f->x[i].hi;
            if (top == last && a >= end) break;
            if (bottom == first+1 && b <= start) continue;
            unsigned extra[3] = {0};
#ifdef __AVX2__
            __m256i v = _mm256_setzero_si256();
#elif defined(__aarch64__) && defined(__ARM_NEON)
            rgb_sum v = {0};
#endif
            int lo = top, hi = bottom;
            if (lo == first && start > a) {
                int stop = first == last && end < b ? end : b;
                for (int k = start; k < stop; ++k) extra[k%3] += src[k-start];
                lo++;
            }
            if (hi > lo && hi == last + 1 && end < b) {
                for (int k = a; k < end; ++k) extra[k%3] += src[len-(end-k)];
                hi--;
            }
            for (int r = lo; r < hi; ++r)
                v = sum_rgb(v, src + ((size_t)(r-first)*stride + a - start), b-a);
#ifdef __AVX2__
            __m128i x = _mm256_castsi256_si128(v), y = _mm256_extracti128_si256(v, 1);
            __m128i sum = _mm_add_epi32(_mm_cvtepu16_epi32(x),
                                         _mm_cvtepu16_epi32(_mm_srli_si128(x, 6)));
            sum = _mm_add_epi32(sum, _mm_cvtepu16_epi32(_mm_alignr_epi8(y, x, 12)));
            sum = _mm_add_epi32(sum, _mm_cvtepu16_epi32(_mm_srli_si128(y, 2)));
            sum = _mm_add_epi32(sum, _mm_cvtepu16_epi32(_mm_srli_si128(y, 8)));
            uint32_t cells[4];
            memcpy(cells, &sum, sizeof(cells));
#elif defined(__aarch64__) && defined(__ARM_NEON)
            uint32_t cells[3];
#ifdef __ARM_FEATURE_DOTPROD
            for (int c = 0; c < 3; ++c) cells[c] = vaddvq_u32(v.val[c]);
#else
            for (int c = 0; c < 3; ++c) cells[c] = vaddlvq_u16(v.val[c]);
#endif
#endif
            add_box(f, j*f->nx+i, cells[0]+extra[0], cells[1]+extra[1], cells[2]+extra[2]);
        }
    }
}
#endif

/* Each verified byte range contributes to one or more output rows.
 * Partial scanlines are zero outside the range. Only the three final
 * channel sums per box need synchronization between workers. */
static int partial(const uint8_t *src, size_t len, uint64_t off, void *ctx)
{
    box_filter f = *(box_filter *)ctx;
    int row = (int)(off / f.stride), hi = f.ny;
    while (f.current < hi) {
        int mid = (f.current + hi) / 2;
        if (f.y[mid].hi <= row) f.current = mid + 1;
        else hi = mid;
    }
    if (f.current == f.ny) return 0;
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
    /* A slice can intersect two partial rows in addition to its whole
     * rows. Each SIMD group contributes at most 255 to each lane. */
    if (len && f.groups && (len / f.stride + 2) * f.groups <= 257) {
        reduce_boxes(&f, src, len, off);
        return 0;
    }
#endif
    f.offset = off;
    f.small = calloc(f.stride, sizeof(*f.small));
    if (!f.small) return GH_ERR_OOM;
    int rc = consume(src, len, off, &f);
    if (f.current < f.ny && f.offset > (uint64_t)f.y[f.current].lo * f.stride)
        finish_row(&f, f.current);
    free(f.small);
    return rc;
}

static int draw_image(gh_doc *doc, gh_obj *image, gh_mat m, const struct gh_layers *layers,
                      int wpx, int hpx, uint8_t *rgb_out)
{
    if (!image || image->type != GH_OBJ_STREAM) return 0;
    gh_obj *dict = image->u.stream.dict;
    gh_obj *width = gh_dict_resolve(doc, dict, "Width");
    gh_obj *height = gh_dict_resolve(doc, dict, "Height");
    if (!width || width->type != GH_OBJ_INT || !height || height->type != GH_OBJ_INT) return 0;
    int64_t w = width->u.i, h = height->u.i;
    if (w < 1 || h < 1 || w > GH_MAX_IMAGE_DIM || h > GH_MAX_IMAGE_DIM ||
        !gh_obj_is_name(gh_dict_resolve(doc, dict, "Subtype"), "Image") ||
        !gh_obj_is_name(gh_dict_resolve(doc, dict, "ColorSpace"), "DeviceRGB") ||
        gh_obj_as_double(gh_dict_resolve(doc, dict, "BitsPerComponent"), 0) != 8 ||
        (gh_dict_get(dict, "ImageMask") && gh_obj_as_bool(gh_dict_resolve(doc, dict, "ImageMask"), true)) ||
        gh_dict_get(dict, "Mask") || gh_dict_get(dict, "SMask") || gh_dict_get(dict, "OC") ||
        gh_dict_get(dict, "Alternates") || gh_dict_get(dict, "F") ||
        !gh_stream_is_plain_flate(doc, image)) return 0;
    gh_obj *interp = gh_dict_resolve(doc, dict, "Interpolate");
    if (gh_dict_get(dict, "Interpolate") && (!interp || interp->type != GH_OBJ_BOOL)) return 0;
    bool interpolate = gh_obj_as_bool(interp, false);
    gh_obj *parms = gh_dict_resolve(doc, dict, "DecodeParms");
    if (parms && parms->type == GH_OBJ_ARRAY) {
        if (gh_array_len(parms) != 1) return 0;
        parms = gh_array_get(doc, parms, 0);
    }
    if (parms && parms->type != GH_OBJ_NULL && parms->type != GH_OBJ_DICT) return 0;
    if (gh_dict_get(parms, "Predictor") &&
        gh_obj_as_double(gh_dict_resolve(doc, parms, "Predictor"), 0) != 1) return 0;
    int swap = m.a == 0 && m.d == 0;
    double sx = swap ? m.b : m.a, sy = swap ? m.c : m.d;
    if ((!swap && (m.b != 0 || m.c != 0)) || !isfinite(fabs(sx)+fabs(sy)+fabs(m.e)+fabs(m.f)) ||
        fabs(sx) < 1e-8 || fabs(sy) < 1e-8) return 0;
    /* A box reducer cannot interpolate between magnified samples. */
    if (interpolate && (fabs(sx) > w || fabs(sy) > h)) return 0;
    uint64_t bytes = (uint64_t)w * h * 3;
    gh_stream_span span;
    if (gh_stream_raw_span(doc, image, &span) != GH_OK || !span.data ||
        span.len < 6 || span.len < bytes / 1032) return -1;
    box_filter f = {.pixels = rgb_out, .stride = (int)w * 3};
    gh_obj *decode = gh_dict_resolve(doc, dict, "Decode");
    if (gh_dict_get(dict, "Decode") && gh_array_len(decode) != 6) return 0;
    for (int c = 0; c < 3; ++c) {
        double lo = decode ? gh_obj_as_double(gh_array_get(doc, decode, 2*c), NAN) : 0;
        double hi = decode ? gh_obj_as_double(gh_array_get(doc, decode, 2*c+1), NAN) : 1;
        if (!(lo >= 0 && lo <= 1 && hi >= 0 && hi <= 1)) return 0;
        f.bias[c] = lo * 255;
        f.scale[c] = hi - lo;
    }
    f.dx = swap ? 3 * wpx : 3;
    f.dy = swap ? 3 : 3 * wpx;
    f.x = malloc((size_t)(wpx + hpx) * sizeof(interval));
    if (!f.x) return -1;
    f.y = f.x + (swap ? hpx : wpx);
    /* The first source scanline is the top of the PDF unit square. */
    f.nx = intervals(f.x, (int)w, swap ? hpx : wpx, swap ? m.f : m.e, sx, interpolate, false);
    f.ny = intervals(f.y, (int)h, swap ? wpx : hpx, (swap ? m.e : m.f) + sy, -sy, interpolate, true);
    int maxrows = 0;
    bool disjoint = true;
    for (int j = 0; j < f.ny; j++) {
        if (j && f.y[j-1].hi > f.y[j].lo) disjoint = false;
        if (f.y[j].hi - f.y[j].lo > maxrows) maxrows = f.y[j].hi - f.y[j].lo;
    }
    int maxcols = 0;
    for (int i = 0; i < f.nx; ++i)
        if (f.x[i].hi - f.x[i].lo > maxcols) maxcols = f.x[i].hi - f.x[i].lo;
    /* Every vectorized span must contain a complete first load. */
#if defined(__aarch64__) && defined(__ARM_NEON)
    enum { lanes = 8, min_pixels = 8 };
#else
    enum { lanes = 5, min_pixels = 6 };
#endif
    f.groups = (maxcols + lanes-1) / lanes;
    for (int i = 0; i < f.nx; ++i)
        if (f.x[i].hi - f.x[i].lo < min_pixels) f.groups = 0;
    gh_paint_image_layers(gh_doc_pool(doc), layers, wpx, hpx, rgb_out, false);
    if (!f.nx || !f.ny) { free(f.x); return 1; }
    f.packed = (uint64_t)maxcols * maxrows * 255 <= SUM_MASK;
    size_t cells = (size_t)f.nx * f.ny * (f.packed ? 1 : 3);
    /* Bound both the vertical partials and final RGB sums. Enlarged
     * images with repeated source rows keep the ordered row reducer. */
    if (disjoint && cells <= 3 * 1024 * 1024 && maxrows <= 257 &&
        bytes >= (64u << 20) && gh_pool_threads(gh_doc_pool(doc)) > 1) {
        f.sums = malloc(cells * sizeof(*f.sums));
        if (f.sums) {
            for (size_t i = 0; i < cells; ++i) atomic_init(&f.sums[i], 0);
            uint64_t total = 0;
            int rc = gh_inflate_parallel_map(gh_doc_pool(doc), span.data, span.len, bytes,
                                              partial, &f, &total);
            if (!rc && total == bytes)
                gh_pool_run(gh_doc_pool(doc), output_row, &f, f.ny);
            free(f.sums);
            free(f.x);
            return !rc && total == bytes ? 1 : -1;
        }
    }
    if (maxrows <= 257) f.small = malloc((size_t)f.stride * sizeof(*f.small));
    else f.wide = malloc((size_t)f.stride * sizeof(*f.wide));
    int result = -1;
    if (f.small || f.wide) {
        uint64_t total = 0;
        if (gh_inflate_parallel_stream(gh_doc_pool(doc), span.data, span.len, bytes, consume, &f,
                                       &total) == GH_OK && total == bytes && f.offset == bytes &&
            f.current == f.ny) result = 1;
    }
    free(f.small);
    free(f.wide);
    free(f.x);
    return result;
}

int gh_try_gigapixel(gh_doc *doc, const gh_page_info *page, int wpx, int hpx, uint8_t *rgb_out)
{
    if (!doc || !page || !rgb_out || wpx <= 0 || hpx <= 0 ||
        wpx > GH_MAX_SIDE_PX || hpx > GH_MAX_SIDE_PX) return 0;
    /* Avoid decoding large unrelated page streams. Only the actual Do
     * operand selects an image, even if the dictionary has other entries. */
    gh_obj *xobj = gh_dict_resolve(doc, page->resources, "XObject");
    if (!xobj || xobj->type != GH_OBJ_DICT) return 0;
    for (size_t i = 0; i < xobj->u.dict.len; ++i) {
        gh_obj *obj = gh_doc_resolve(doc, xobj->u.dict.entries[i].val);
        if (!obj || obj->type != GH_OBJ_STREAM ||
            !gh_obj_is_name(gh_dict_resolve(doc, obj, "Subtype"), "Image")) continue;
        gh_obj *image;
        gh_mat ctm;
        struct gh_layers *layers = gh_image_layers(doc, page, wpx, hpx, &image, &ctm);
        if (!layers) return 0;
        int rc = draw_image(doc, image, ctm, layers, wpx, hpx, rgb_out);
        if (rc == 1) gh_paint_image_layers(gh_doc_pool(doc), layers, wpx, hpx, rgb_out, true);
        free(layers);
        return rc;
    }
    return 0;
}
