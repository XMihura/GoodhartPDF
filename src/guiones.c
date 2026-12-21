#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Operand reader shared with the tiling-pattern parser. Only accepts the
 * numeric, single-name and simple array operands used by these painters. */
static bool delimiter(unsigned char c)
{
    return c <= 32 || c == '/' || c == '[' || c == ']' || c == '%' ||
           c == '(' || c == ')' || c == '<' || c == '>';
}

int gh_fast_operation(const uint8_t **pos, const uint8_t *end, double a[64],
                      char name[128], char op[5], int *array)
{
    const uint8_t *p = *pos;
    int n = 0;
    *array = -1;
    *name = 0;
    for (;;) {
        while (p < end && *p <= 32) ++p;
        if (p == end) return n || *name || *array != -1 ? -2 : -1;
        if (*p == '%') {
            while (p < end && *p != '\n' && *p != '\r') ++p;
        } else if (*p == '[' && !*name && !n && *array == -1) {
            *array = -2;
            ++p;
        } else if (*p == ']' && *array == -2) {
            *array = n;
            ++p;
        } else if (*p == '/') {
            if (*name || n || *array != -1) return -2;
            const uint8_t *start = ++p;
            while (p < end && !delimiter(*p)) ++p;
            if (p == start || p - start >= 128) return -2;
            memcpy(name, start, p - start);
            name[p - start] = 0;
        } else if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') {
            if (*name || n == 64 || !gh_read_double(p, end, &p, a + n) ||
                !(fabs(a[n]) <= 1e30) || (p != end && !delimiter(*p))) return -2;
            ++n;
        } else {
            const uint8_t *start = p;
            while (p < end && !delimiter(*p)) ++p;
            if (start == p || p - start > 4 || *array == -2) return -2;
            memcpy(op, start, p - start);
            op[p - start] = 0;
            *pos = p;
            return n;
        }
    }
}

typedef struct {
    gh_mat ctm;
    double color[3], width, period, ink;
    int cap;
    bool rgb;
} Pen;

typedef struct {
    gh_mat uv;  /* pixel centre -> (distance along, distance across) */
    double len, half, remain, paint[3];
} Strip;

typedef struct {
    Strip *lines;
    int count, w;
    uint8_t *out;
} Painting;

/* Intersect the row with a pair of parallel half-planes. The half-open
 * convention assigns a seam to just one of two adjacent strips. */
static inline bool interval(double a, double b, double low, double high,
                            double *left, double *right)
{
    if (a == 0) return b >= low && b < high;
    double u = (low - b) / a, v = (high - b) / a;
    if (a < 0) {
        double tmp = u;
        u = floor(v) + 1;
        v = floor(tmp) + 1;
    }
    if (u > *left) *left = u;
    if (v < *right) *right = v;
    return *left < *right;
}

static void strip_row(int row, void *arg)
{
    const Painting *pic = arg;
    double colors[GH_MAX_SIDE_PX * 3];
    for (int i = 0; i < pic->w * 3; ++i) colors[i] = 1;
    for (int k = 0; k < pic->count; ++k) {
        const Strip *s = pic->lines + k;
        gh_mat m = s->uv;
        double x, y, left = 0, right = pic->w;
        gh_mat_apply(m, .5, row + .5, &x, &y);
        if (!interval(m.b, y, -s->half, s->half, &left, &right) ||
            !interval(m.a, x, 0, s->len, &left, &right)) continue;
        int first = (int)ceil(left), last = (int)ceil(right);
        for (int i = first; i < last; ++i)
            for (int c = 0; c < 3; ++c)
                colors[i*3+c] = colors[i*3+c] * s->remain + s->paint[c];
    }
    uint8_t *dst = pic->out + (size_t)row * pic->w * 3;
    for (int i = 0; i < pic->w*3; ++i) dst[i] = (uint8_t)(colors[i]*255 + .5);
}

static bool add_strip(Painting *pic, const Pen *pen, const double path[4])
{
    double dx = path[2]-path[0], dy = path[3]-path[1], len = hypot(dx, dy);
    if (pen->cap || !(len > 0) || !(pen->width > 0) || !(pen->period > 0)) return false;
    double a = dx/len, b = dy/len;
    gh_mat axis = {a,b,-b,a,path[0],path[1]};
    gh_mat m = gh_mat_mul(axis, pen->ctm);
    /* Averaging removes phase. Bound the unmatched partial cycle both
     * in device pixels and relative to the length of the whole stroke. */
    if (!(pen->period * hypot(m.a, m.b) < 1./256 && pen->period <= len/256)) return false;
    Strip *s = pic->lines + pic->count;
    if (!gh_mat_inv(m, &s->uv)) return false;
    s->len = len;
    s->half = pen->width * .5;
    s->remain = 1 - pen->ink;
    for (int c = 0; c < 3; ++c) s->paint[c] = pen->ink * pen->color[c];
    ++pic->count;
    return true;
}

static bool read_strips(Painting *pic, const uint8_t *p, const uint8_t *end, gh_mat device)
{
    Pen stack[GH_MAX_GS_DEPTH], pen = {.ctm = device, .width = 1};
    int sp = 0, points = 0, cap = 0;
    double a[64], path[4]={0};
    char name[128], op[5];
    for (;;) {
        int array, n = gh_fast_operation(&p, end, a, name, op, &array);
        if (n < 0) return n == -1 && !sp && !points && pic->count >= 10;
        if (points && strcmp(op,"l") && strcmp(op,"c") && strcmp(op,"v") &&
            strcmp(op,"y") && strcmp(op,"S")) return false;
        if (array >= 0) {
            if (strcmp(op, "d") || array < 1 || n != array+1 || a[array] < 0) return false;
            double on = 0, total = 0;
            for (int i = 0; i < array; ++i) {
                if (a[i] < 0) return false;
                if (!(i & 1)) on += a[i];
                total += a[i];
            }
            if (!(total > 0)) return false;
            pen.ink = array & 1 ? .5 : on / total;
            pen.period = array & 1 ? 2*total : total;
        } else if (*name) {
            if (strcmp(op, "CS") || strcmp(name, "DeviceRGB")) return false;
            pen.rgb = true;
            memset(pen.color, 0, sizeof(pen.color));
        } else if (n == 0 && !strcmp(op, "q") && sp < GH_MAX_GS_DEPTH && !points) {
            stack[sp++] = pen;
        } else if (n == 0 && !strcmp(op, "Q") && sp && !points) {
            pen = stack[--sp];
        } else if (n == 6 && !strcmp(op, "cm") && !points) {
            pen.ctm = gh_mat_mul((gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]}, pen.ctm);
        } else if (n == 1 && !strcmp(op, "J") && (a[0]==0 || a[0]==1 || a[0]==2)) {
            pen.cap = (int)a[0];
        } else if (n == 1 && !strcmp(op, "w") && a[0]>=0) {
            pen.width = a[0];
        } else if (n == 3 && (!strcmp(op, "RG") ||
                   (pen.rgb && (!strcmp(op, "SC") || !strcmp(op, "SCN"))))) {
            pen.rgb = true;
            for (int i = 0; i < 3; ++i) pen.color[i] = fmin(1, fmax(0, a[i]));
        } else if (n == 2 && !strcmp(op, "m") && !points) {
            path[0] = a[0]; path[1] = a[1];
            points = 1;
        } else if (points == 1 && ((n == 2 && !strcmp(op,"l")) ||
                   (n == 6 && !strcmp(op,"c")) || (n == 4 && (!strcmp(op,"v") || !strcmp(op,"y"))))) {
            path[2] = a[n-2]; path[3] = a[n-1];
            for (int i = 0; i < n-2; i += 2)
                if ((a[i] != path[0] || a[i+1] != path[1]) &&
                    (a[i] != path[2] || a[i+1] != path[3])) return false;
            points = 2;
        } else if (n == 0 && !strcmp(op, "S") && points == 2) {
            if (pic->count == cap) {
                if (cap >= 65536) return false;
                cap = cap ? cap*2 : 256;
                Strip *more = realloc(pic->lines, (size_t)cap*sizeof(*more));
                if (!more) return false;
                pic->lines = more;
            }
            if (!add_strip(pic, &pen, path)) return false;
            points = 0;
        } else return false;
    }
}


/* Decimal-quantized strip widths and centres can leave microscopic seams or
 * draw a boundary pixel twice. Recover a uniform square lattice only after
 * proving all slots are occupied and every edge agrees to printing precision.
 * Stroke order and dash coverage are left intact. */
static void align_strips(Painting *pic)
{
    for (int start=0, stop; start<pic->count; start=stop) {
        Strip *run=pic->lines+start;
        gh_mat m=run->uv;
        double mean=m.f;
        for (stop=start+1; stop<pic->count; ++stop) {
            const Strip *s=pic->lines+stop;
            if (s->len!=run->len || s->half!=run->half || s->uv.a!=m.a || s->uv.b!=m.b ||
                s->uv.c!=m.c || s->uv.d!=m.d || fabs(s->uv.e-m.e)>1e-9*run->len) break;
            mean+=s->uv.f;
        }
        int n=stop-start;
        double step=run->len/n;
        if (n<10 || !isfinite(mean) || fabs(run->half*2-step)>step*1e-6) continue;
        mean/=n;
        double lo=mean-(n-1)*step*.5;
        /* One device pixel along the normal changes the transverse
         * coordinate by |grad v|. A small relative error in a very wide
         * off-page strip can otherwise shift a visible edge by pixels. */
        double tolerance=hypot(m.b,m.d)/256;
        bool *seen=calloc(n,sizeof(bool));
        if (!seen) return;
        bool valid=true;
        for (int i=0; i<n; ++i) {
            double index=(run[i].uv.f-lo)/step, k=round(index);
            double shift=fabs(run[i].uv.f-(lo+k*step))+fabs(run[i].half-step*.5);
            if (!(k>=0 && k<n && fabs(index-k)<1e-6 && shift<=tolerance) || seen[(int)k]) {
                valid=false;
                break;
            }
            seen[(int)k]=true;
        }
        free(seen);
        if (valid) for (int i=0; i<n; ++i) {
            run[i].uv.f=lo+round((run[i].uv.f-lo)/step)*step;
            run[i].half=step*.5;
        }
    }
}

int gh_try_guiones(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (w <= 0 || w > GH_MAX_SIDE_PX || h <= 0 || h > GH_MAX_SIDE_PX) return 0;
    if (gh_dict_get(page->resources,"ColorSpace") || gh_dict_get(page->page_dict,"Group")) return 0;
    gh_stream_span *spans = NULL;
    int count = 0;
    if (gh_page_contents_spans(doc, page->page_dict, &spans, &count) != GH_OK) return 0;
    bool small = true;
    for (int i = 0; i < count; ++i) if (spans[i].len > (2u << 20)) small = false;
    free(spans);
    if (!small) return 0;
    uint8_t *data = NULL;
    size_t len;
    if (gh_page_contents_decode(doc, page->page_dict, 8u << 20, &data, &len) != GH_OK) return 0;
    Painting pic = {.w = w, .out = out};
    bool match = len && read_strips(&pic, data, data+len, gh_page_to_device_mat(page,w,h));
    free(data);
    if (match) {
        align_strips(&pic);
        gh_pool_run(gh_doc_pool(doc), strip_row, &pic, h);
    }
    free(pic.lines);
    return match;
}
