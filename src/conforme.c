#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHANNELS 32
#define MAX_POINTS 1048576
#define MAX_DASH 4096
#define MAX_AUX_BYTES (256u << 20)
#define MAX_CONTENT (96u << 20)
#define MAX_NESTED (32u << 20)

typedef struct { int x0,y0,x1,y1; } box;
typedef struct { double x,y; bool move; } vertex;
typedef struct { vertex *v; int n,cap,start; bool failed; } path;
typedef struct { int refs; float pixels[]; } mask;
typedef struct { int refs,n; double phase,period,ends[]; } dashes;
typedef struct { double rgb[3],alpha; gh_obj *space,*pattern; } paint;

typedef struct {
    gh_mat ctm;
    paint fill,stroke;
    double width;
    dashes *dash;
    box clip;
    mask *coverage,*soft;
    gh_blend_mode blend;
    gh_obj *font;
    double size,word,spacing,scale,rise,leading;
    int mode,cap;
} graphics;

typedef struct {
    gh_doc *doc;
    int w,h,depth,saves;
    int active[GH_MAX_XOBJECT_DEPTH];
    size_t pixels,aux;
    int64_t work;
    int commands;
    uint8_t *rgb;
    gh_obj *off,*on;
    bool default_off;
} renderer;

typedef struct {
    renderer *r;
    graphics g;
    gh_obj *resources;
    float *layer; /* unassociated RGBA for a transparency group */
    gh_mat initial, text, line;
    path path;
    int pending_clip;
} frame;

static bool interpret(frame *f, const uint8_t *buf, size_t len);
static bool shade(frame *f, gh_obj *sh, gh_mat ctm);
static bool pattern(frame *f, gh_obj *pat);
static bool child(frame *parent, gh_obj *stream, gh_obj *res, gh_mat ctm,
                  float *layer, bool reset, bool bbox, const uint8_t *bytes, size_t length);

static gh_obj *get(frame *f, const gh_obj *o, const char *name)
{
    return gh_dict_resolve(f->r->doc,o,name);
}

static gh_obj *resource(frame *f, const char *category, gh_obj *name)
{
    const char *key = gh_obj_as_name(name);
    return key ? get(f,get(f,f->resources,category),key) : NULL;
}

static double at(frame *f, gh_obj *a, int i, double def)
{
    return gh_obj_as_double(gh_array_get(f->r->doc,a,i),def);
}

static int small(gh_obj *o, int fallback)
{
    int64_t n = gh_obj_as_int(o,fallback);
    return n >= -1000000 && n <= 1000000 ? (int)n : -1;
}

static gh_mat matrix(frame *f, gh_obj *obj)
{
    gh_obj *a = get(f,obj,"Matrix");
    return (gh_mat){at(f,a,0,1),at(f,a,1,0),at(f,a,2,0),
                    at(f,a,3,1),at(f,a,4,0),at(f,a,5,0)};
}

static double unit(double x) { return x > 0 ? (x < 1 ? x : 1) : 0; }
static uint8_t byte(double x) { return (uint8_t)(unit(x)*255+.5); }

static int boundary(double x, int lo, int hi)
{
    /* The half-open span [x0,x1) covers pixels whose centres lie in it. */
    return x > lo ? (x < hi ? (int)ceil(x-.5) : hi) : lo;
}

static bool empty(box b) { return b.x1 <= b.x0 || b.y1 <= b.y0; }

static bool charge(renderer *r, int64_t amount)
{
    if (amount > r->work) return false;
    r->work -= amount;
    return true;
}

static bool area(renderer *r, box b)
{
    return empty(b) || charge(r,(int64_t)(b.y1-b.y0)*(b.x1-b.x0));
}

static mask *new_mask(renderer *r)
{
    size_t bytes = sizeof(mask)+sizeof(float)*r->pixels;
    if (bytes > MAX_AUX_BYTES-r->aux) return NULL;
    mask *m = calloc(1,bytes);
    if (!m) return NULL;
    r->aux += bytes;
    m->refs = 1;
    return m;
}

static void drop_mask(renderer *r, mask *m)
{
    if (m && !--m->refs) {
        r->aux -= sizeof(mask)+sizeof(float)*r->pixels;
        free(m);
    }
}

static void drop_dash(dashes *d)
{
    if (d && !--d->refs) free(d);
}

static graphics retain(graphics g)
{
    if (g.coverage) g.coverage->refs++;
    if (g.soft) g.soft->refs++;
    if (g.dash) g.dash->refs++;
    return g;
}

static void release(renderer *r, graphics g)
{
    drop_mask(r,g.coverage);
    drop_mask(r,g.soft);
    drop_dash(g.dash);
}

static void pixel(frame *f, size_t pos, const double *src, double alpha)
{
    graphics *g = &f->g;
    if (g->coverage) alpha *= g->coverage->pixels[pos];
    if (g->soft) alpha *= g->soft->pixels[pos];
    if (!(alpha > 0)) return;
    uint8_t *dst = f->r->rgb+3*pos;
    if (!f->layer && alpha >= 1 && g->blend == GH_BM_NORMAL) {
        for (int i = 0; i < 3; i++) dst[i] = byte(src[i]);
        return;
    }
    float *layer = f->layer ? f->layer+4*pos : NULL;
    double bg[3], mixed[3], ab = layer ? layer[3] : 1;
    for (int i = 0; i < 3; i++) bg[i] = layer ? layer[i] : dst[i]/255.;
    gh_blend_rgb(g->blend,bg,src,mixed);
    double ao = alpha+(1-alpha)*ab;
    for (int i = 0; i < 3; i++) {
        double v = (alpha*((1-ab)*src[i]+ab*mixed[i])+(1-alpha)*ab*bg[i])/ao;
        if (layer) layer[i] = (float)unit(v);
        else dst[i] = byte(v);
    }
    if (layer) layer[3] = (float)ao;
}

static void append(path *p, double x, double y, bool move)
{
    if (p->failed) return;
    if (!(fabs(x) < 1e15 && fabs(y) < 1e15) || p->n >= MAX_POINTS) {
        p->failed = true;
        return;
    }
    if (p->n == p->cap) {
        int cap = p->cap ? 2*p->cap : 32;
        vertex *v = realloc(p->v,cap*sizeof(vertex));
        if (!v) { p->failed = true; return; }
        p->v = v; p->cap = cap;
    }
    if (move || !p->n) p->start = p->n;
    p->v[p->n++] = (vertex){x,y,move};
}

static vertex transform(gh_mat m, double x, double y)
{
    vertex v = {0};
    gh_mat_apply(m,x,y,&v.x,&v.y);
    return v;
}

static void add_point(frame *f, double x, double y, bool move)
{
    vertex v = transform(f->g.ctm,x,y);
    append(&f->path,v.x,v.y,move);
}

static void close_path(path *p)
{
    if (!p->n) return;
    vertex a = p->v[p->start], b = p->v[p->n-1];
    if (a.x != b.x || a.y != b.y) append(p,a.x,a.y,false);
}

static void rectangle(frame *f, double x, double y, double w, double h)
{
    add_point(f,x,y,true); add_point(f,x+w,y,false);
    add_point(f,x+w,y+h,false); add_point(f,x,y+h,false);
    close_path(&f->path);
}

static vertex mid(vertex a, vertex b)
{
    return (vertex){(a.x+b.x)/2,(a.y+b.y)/2,false};
}

static void flatten(path *p, vertex a, vertex b, vertex c, vertex d, int depth)
{
    if (p->failed) return;
    double ex = fabs(a.x-2*b.x+c.x)+fabs(b.x-2*c.x+d.x);
    double ey = fabs(a.y-2*b.y+c.y)+fabs(b.y-2*c.y+d.y);
    if (depth >= 11 || ex+ey < .45) { append(p,d.x,d.y,false); return; }
    vertex ab = mid(a,b), bc = mid(b,c), cd = mid(c,d);
    vertex l = mid(ab,bc), r = mid(bc,cd), m = mid(l,r);
    flatten(p,a,ab,l,m,depth+1);
    flatten(p,m,r,cd,d,depth+1);
}

static bool rectangular(const path *p)
{
    if (p->n != 5) return false;
    const vertex *v = p->v;
    if (v[0].x != v[4].x || v[0].y != v[4].y) return false;
    for (int i = 1; i < 5; i++)
        if (v[i].move || (v[i-1].x != v[i].x && v[i-1].y != v[i].y)) return false;
    return v[0].x != v[2].x && v[0].y != v[2].y;
}

static box bounds(box clip, const vertex *v, int n, double pad)
{
    if (!n || empty(clip)) return (box){0};
    double x0 = v[0].x, x1 = x0, y0 = v[0].y, y1 = y0;
    for (int i = 1; i < n; i++) {
        x0 = fmin(x0,v[i].x); x1 = fmax(x1,v[i].x);
        y0 = fmin(y0,v[i].y); y1 = fmax(y1,v[i].y);
    }
    return (box){boundary(x0-pad,clip.x0,clip.x1),boundary(y0-pad,clip.y0,clip.y1),
                 boundary(x1+pad,clip.x0,clip.x1),boundary(y1+pad,clip.y0,clip.y1)};
}

typedef struct { double x; int dir; } crossing;
static int compare_x(const void *a, const void *b)
{
    double d = ((const crossing *)a)->x-((const crossing *)b)->x;
    return (d > 0)-(d < 0);
}

static void span(frame *f, int y, int left, int right, mask *m)
{
    size_t pos = (size_t)y*f->r->w+left;
    const graphics *g = &f->g;
    if (m) {
        for (int x = left; x < right; x++,pos++)
            m->pixels[pos] = g->coverage ? g->coverage->pixels[pos] : 1;
    } else if (!f->layer && !g->coverage && !g->soft && g->blend == GH_BM_NORMAL &&
               g->fill.alpha >= 1) {
        uint8_t rgb[] = {byte(g->fill.rgb[0]),byte(g->fill.rgb[1]),byte(g->fill.rgb[2])};
        uint8_t *dst = f->r->rgb+3*pos;
        for (int x = left; x < right; x++,dst+=3) memcpy(dst,rgb,3);
    } else {
        for (int x = left; x < right; x++,pos++) pixel(f,pos,g->fill.rgb,g->fill.alpha);
    }
}

static bool raster(frame *f, bool even, bool clip)
{
    path *p = &f->path;
    renderer *r = f->r;
    if (p->failed) return false;
    box box = bounds(f->g.clip,p->v,p->n,0);
    bool rect = rectangular(p);
    if (empty(box) || (rect && clip)) {
        if (clip) f->g.clip = box;
        return true;
    }
    if (!area(r,box)) return false;
    if (rect) {
        for (int y = box.y0; y < box.y1; y++) span(f,y,box.x0,box.x1,NULL);
        return true;
    }
    if (!charge(r,(int64_t)(box.y1-box.y0)*p->n)) return false;
    crossing *hits = malloc(sizeof(*hits)*p->n);
    if (!hits) return false;
    mask *m = clip ? new_mask(r) : NULL;
    if (clip && !m) { free(hits); return false; }
    for (int y = box.y0; y < box.y1; y++) {
        int count = 0, first = 0;
        double cy = y+.5;
        for (int i = 0; i < p->n; i++) {
            vertex a = p->v[i];
            if (a.move) first = i;
            vertex b = p->v[i+1 == p->n || p->v[i+1].move ? first : i+1];
            if ((a.y > cy) != (b.y > cy))
                hits[count++] = (crossing){a.x+(cy-a.y)*(b.x-a.x)/(b.y-a.y),a.y < b.y ? 1 : -1};
        }
        qsort(hits,count,sizeof(*hits),compare_x);
        int winding = 0, left = box.x0;
        for (int i = 0; i < count; i++) {
            int x = boundary(hits[i].x,box.x0,box.x1);
            if ((even ? winding&1 : winding) && left < x) span(f,y,left,x,m);
            winding += hits[i].dir;
            left = x;
        }
    }
    free(hits);
    if (clip) {
        drop_mask(r,f->g.coverage);
        f->g.coverage = m;
        f->g.clip = box;
    }
    return true;
}

static bool fill(frame *f, bool even)
{
    if (!f->g.fill.pattern) return raster(f,even,false);
    graphics saved = retain(f->g);
    bool ok = raster(f,even,true) && (empty(f->g.clip) || pattern(f,f->g.fill.pattern));
    release(f->r,f->g);
    f->g = saved;
    return ok;
}

static bool set_dash(frame *f, gh_obj *a, double phase)
{
    size_t n = gh_array_len(a);
    if (n > MAX_DASH || !isfinite(phase)) return false;
    dashes *d = NULL;
    if (n) {
        d = malloc(sizeof(*d)+n*sizeof(double));
        if (!d) return false;
        d->refs = 1; d->phase = phase; d->n = (int)n; d->period = 0;
        for (size_t i = 0; i < n; i++) {
            double len = at(f,a,i,-1);
            if (!(len >= 0 && len <= 1e15)) { free(d); return false; }
            d->ends[i] = d->period += len;
        }
        if (!(d->period > 0)) { free(d); return false; }
    }
    drop_dash(f->g.dash);
    f->g.dash = d;
    return true;
}

static bool dash_on(const dashes *d, double x)
{
    if (!d) return true;
    x = fmod(x+d->phase,d->period*(1+(d->n&1)));
    if (x < 0) x += d->period*(1+(d->n&1));
    int invert = x >= d->period;
    if (invert) x -= d->period;
    int l = 0,h = d->n;
    while (l < h) {
        int i = (l+h)/2;
        if (x < d->ends[i]) h = i;
        else l = i+1;
    }
    return (l&1) == invert;
}

static bool stroke(frame *f)
{
    graphics *g = &f->g;
    path *p = &f->path;
    double scale = sqrt(fabs(g->ctm.a*g->ctm.d-g->ctm.b*g->ctm.c));
    double radius = fmax(.5,g->width*scale*.5), distance = 0;
    if (p->failed || !isfinite(radius)) return false;
    if (!(scale > 0)) scale = 1;
    for (int i = 1; i < p->n; i++) {
        vertex a = p->v[i-1], b = p->v[i];
        if (b.move) { distance = 0; continue; }
        double dx = b.x-a.x, dy = b.y-a.y, len = hypot(dx,dy);
        if (!len && g->cap != 1) continue;
        box bb = bounds(g->clip,p->v+i-1,2,radius);
        if (!area(f->r,bb)) return false;
        if (len) { dx /= len; dy /= len; }
        bool first = a.move, last = i+1==p->n || p->v[i+1].move;
        for (int y = bb.y0; y < bb.y1; y++) for (int x = bb.x0; x < bb.x1; x++) {
            double u = x+.5-a.x, v = y+.5-a.y, t = dx*u+dy*v;
            bool paint = t >= 0 && t < len && fabs(dx*v-dy*u) <= radius;
            if (!len) paint = u*u+v*v <= radius*radius;
            else if (g->cap && ((first && t<0) || (last && t>=len))) {
                double end = t<0 ? 0 : len, normal = dx*v-dy*u;
                paint = g->cap==1 ? (t-end)*(t-end)+normal*normal <= radius*radius :
                    fabs(t-end)<=radius && fabs(normal)<=radius;
                t = end;
            }
            if (paint && dash_on(g->dash,(distance+t)/scale))
                pixel(f,(size_t)y*f->r->w+x,g->stroke.rgb,g->stroke.alpha);
        }
        distance += len;
    }
    return true;
}

/* Both mesh samples and image rows are packed high bit first. */
typedef struct { const uint8_t *data; size_t pos,end; } bits;

static uint32_t take(bits *b, int n)
{
    if (n < 1 || n > 32 || b->pos+(unsigned)n > b->end) {
        b->pos = b->end+1;
        return 0;
    }
    if (n == 8 && !(b->pos&7)) {
        unsigned v = b->data[b->pos/8];
        b->pos += 8;
        return v;
    }
    unsigned v = 0;
    while (n--) {
        v = (v<<1) | ((b->data[b->pos/8]>>(7-(b->pos&7)))&1);
        b->pos++;
    }
    return v;
}

typedef struct {
    frame *f;
    gh_cs *cs;
    gh_obj *fn;
    gh_mat ctm;
    int n;
    double domain[4],range[CHANNELS*2];
    uint8_t *code;
    size_t len;
} shading;

static bool shade_pixel(shading *s, int x, int y, const double *v, int n)
{
    frame *f = s->f;
    double comp[CHANNELS],rgb[3];
    if (s->fn) {
        int rc;
        if (s->code) {
            if (!charge(f->r,s->len)) return false;
            rc = gh_ps4_eval_vm(s->code,s->len,s->domain,n,s->range,s->cs->n_comps,v,comp);
        } else rc = gh_eval_function(f->r->doc,s->fn,v,n,comp,s->cs->n_comps);
        if (rc) return false;
        v = comp;
    }
    gh_cs_to_rgb(f->r->doc,s->cs,v,rgb);
    pixel(f,(size_t)y*f->r->w+x,rgb,f->g.fill.alpha);
    return true;
}

static bool extension(double t, bool first, bool last)
{
    return (t >= 0 || first) && (t <= 1 || last);
}

static bool gradient(shading *s, gh_obj *sh, int type)
{
    frame *f = s->f;
    gh_obj *domain = get(f,sh,"Domain"), *coords = get(f,sh,"Coords"), *ext = get(f,sh,"Extend");
    double d[4], c[6];
    for (int i = 0; i < 4; i++) d[i] = at(f,domain,i,i%2);
    for (int i = 0; i < 6; i++) c[i] = at(f,coords,i,0);
    bool before = gh_obj_as_bool(gh_array_get(f->r->doc,ext,0),false);
    bool after = gh_obj_as_bool(gh_array_get(f->r->doc,ext,1),false);
    gh_mat inv;
    gh_mat m = type == 1 ? gh_mat_mul(matrix(f,sh),s->ctm) : s->ctm;
    if (!gh_mat_inv(m,&inv)) return true;
    double dx = c[type == 3 ? 3 : 2]-c[0], dy = c[type == 3 ? 4 : 3]-c[1];
    double dr = type == 3 ? c[5]-c[2] : 0, a = dx*dx+dy*dy-dr*dr;
    box b = f->g.clip;
    if (!area(f->r,b)) return false;
    for (int y = b.y0; y < b.y1; y++) for (int x = b.x0; x < b.x1; x++) {
        double v[2];
        gh_mat_apply(inv,x+.5,y+.5,&v[0],&v[1]);
        if (type == 1) {
            if (v[0] < d[0] || v[0] > d[1] || v[1] < d[2] || v[1] > d[3]) continue;
        } else {
            double u = v[0]-c[0], w = v[1]-c[1], t;
            double h = u*dx+w*dy;
            if (type == 2) {
                if (!a) continue;
                t = h/a;
            } else {
                /* Solve |p - (c0 + t dc)|^2 = (r0 + t dr)^2 and
                 * select the last valid circle in painting order. */
                h += c[2]*dr;
                double z = u*u+w*w-c[2]*c[2], disc = h*h-a*z;
                if (disc < 0 || (!a && !h)) continue;
                if (!a) t = z/(2*h);
                else {
                    double root = copysign(sqrt(disc),a);
                    t = (h+root)/a;
                    if (c[2]+t*dr < 0 || !extension(t,before,after)) t = (h-root)/a;
                }
                if (c[2]+t*dr < 0) continue;
            }
            if (!isfinite(t) || !extension(t,before,after)) continue;
            v[0] = d[0]+unit(t)*(d[1]-d[0]);
        }
        if (!shade_pixel(s,x,y,v,type == 1 ? 2 : 1)) return false;
    }
    return true;
}

typedef struct { vertex p; double c[CHANNELS]; } sample;
typedef struct {
    shading *s;
    bits b;
    int coord,component,flag;
    double low[CHANNELS+2],step[CHANNELS+2];
} mesh;

static double read_channel(mesh *m, int i)
{
    return m->low[i]+m->step[i]*take(&m->b,i < 2 ? m->coord : m->component);
}

static vertex coordinates(mesh *m)
{
    double x = read_channel(m,0);
    double y = read_channel(m,1);
    return transform(m->s->ctm,x,y);
}

static bool read_vertex(mesh *m, sample *v, int *flag)
{
    *flag = m->flag ? (int)take(&m->b,m->flag) : 0;
    v->p = coordinates(m);
    for (int i = 0; i < m->s->n; i++) v->c[i] = read_channel(m,i+2);
    m->b.pos = (m->b.pos+7)&~(size_t)7;
    return m->b.pos <= m->b.end;
}

static double edge(vertex a, vertex b, double x, double y)
{
    /* Adjacent triangles must evaluate their shared edge with identical
     * rounding, including when the compiler contracts multiply-adds. */
    bool reverse = a.y > b.y || (a.y == b.y && a.x > b.x);
    if (reverse) { vertex t = a; a = b; b = t; }
    double value = fma(b.x-a.x,y-a.y,-((b.y-a.y)*(x-a.x)));
    return reverse ? -value : value;
}

static bool inside(double v, vertex a, vertex b)
{
    return v > 0 || (!v && (a.y > b.y || (a.y == b.y && a.x < b.x)));
}

static bool triangle(shading *s, const sample *a, const sample *b, const sample *c)
{
    frame *f = s->f;
    double det = edge(a->p,b->p,c->p.x,c->p.y);
    if (!det || !isfinite(det)) return true;
    if (det < 0) { const sample *tmp = b; b = c; c = tmp; det = -det; }
    vertex v[] = {a->p,b->p,c->p};
    box bb = bounds(f->g.clip,v,3,0);
    if (!charge(f->r,32) || !area(f->r,bb)) return false;
    for (int y = bb.y0; y < bb.y1; y++) for (int x = bb.x0; x < bb.x1; x++) {
        double u = edge(b->p,c->p,x+.5,y+.5);
        double w = edge(c->p,a->p,x+.5,y+.5);
        double t = edge(a->p,b->p,x+.5,y+.5);
        if (!inside(u,b->p,c->p) || !inside(w,c->p,a->p) || !inside(t,a->p,b->p)) continue;
        double value[CHANNELS];
        for (int i = 0; i < s->n; i++) value[i] = (u*a->c[i]+w*b->c[i]+t*c->c[i])/det;
        if (!shade_pixel(s,x,y,value,s->n)) return false;
    }
    return true;
}

static bool free_mesh(mesh *m)
{
    sample v[3] = {0};
    bool started = false;
    while (m->b.pos < m->b.end) {
        int flag;
        sample a = {0};
        if (!read_vertex(m,&a,&flag)) return false;
        if (!flag) {
            v[0] = a;
            if (!read_vertex(m,v+1,&flag) || !read_vertex(m,v+2,&flag)) return false;
        } else {
            if (!started || flag > 2) return false;
            if (flag == 1) v[0] = v[1];
            v[1] = v[2];
            v[2] = a;
        }
        if (!triangle(m->s,v,v+1,v+2)) return false;
        started = true;
    }
    return started;
}

static bool lattice(mesh *m, int columns)
{
    if (columns < 2 || columns > 65536) return false;
    sample *rows = calloc(2*columns,sizeof(sample));
    if (!rows) return false;
    bool ok = true;
    int row = 0;
    while (m->b.pos < m->b.end && ok) {
        sample *current = rows+(row%2)*columns, *prev = rows+((row+1)%2)*columns;
        for (int i = 0; i < columns; i++) {
            int flag;
            if (!read_vertex(m,current+i,&flag) || (row && i &&
                (!triangle(m->s,prev+i-1,prev+i,current+i-1) ||
                 !triangle(m->s,prev+i,current+i-1,current+i)))) { ok = false; break; }
        }
        row++;
    }
    free(rows);
    return ok && row > 1;
}

static void bernstein(double u, double b[4])
{
    double v = 1-u;
    b[0] = v*v*v; b[1] = 3*u*v*v; b[2] = 3*u*u*v; b[3] = u*u*u;
}

static void add_weight(vertex *v, vertex a, double w)
{
    v->x += w*a.x; v->y += w*a.y;
}

/* Patch edges run clockwise from the lower left. Coons interpolation adds
 * the pairs of opposite boundary curves then removes the bilinear corners. */
static bool patch(shading *s, vertex *p, double colors[][CHANNELS], bool tensor)
{
    static const int grid[4][4] = {{0,11,10,9},{1,12,15,8},{2,13,14,7},{3,4,5,6}};
    enum { STEPS = 16 };
    sample rows[2][STEPS+1] = {0};
    for (int j = 0; j <= STEPS; j++) {
        sample *row = rows[j%2], *prev = rows[1-j%2];
        double v = (double)j/STEPS, by[4];
        bernstein(v,by);
        for (int i = 0; i <= STEPS; i++) {
            double u = (double)i/STEPS, bx[4];
            double w[] = {(1-u)*(1-v),(1-u)*v,u*v,u*(1-v)};
            bernstein(u,bx);
            vertex q = {0};
            for (int k = 0; k < 4; k++) {
                if (tensor) {
                    for (int l = 0; l < 4; l++) add_weight(&q,p[grid[k][l]],by[k]*bx[l]);
                } else {
                    add_weight(&q,p[grid[k][0]],by[k]*(1-u));
                    add_weight(&q,p[grid[k][3]],by[k]*u);
                    add_weight(&q,p[grid[0][k]],bx[k]*(1-v));
                    add_weight(&q,p[grid[3][k]],bx[k]*v);
                    add_weight(&q,p[3*k],-w[k]);
                }
            }
            row[i].p = q;
            for (int k = 0; k < s->n; k++) {
                row[i].c[k] = 0;
                for (int l = 0; l < 4; l++) row[i].c[k] += w[l]*colors[l][k];
            }
            if (i && j && (!triangle(s,prev+i-1,prev+i,row+i-1) ||
                           !triangle(s,prev+i,row+i-1,row+i))) return false;
        }
    }
    return true;
}

static bool patches(mesh *m, bool tensor)
{
    vertex p[16] = {0};
    double colors[4][CHANNELS] = {{0}};
    bool started = false;
    while (m->b.end-m->b.pos >= (unsigned)m->flag) {
        int flag = take(&m->b,m->flag);
        if (flag > 3 || (!started && flag)) return false;
        if (flag) {
            vertex edge[4];
            for (int i = 0; i < 4; i++) edge[i] = p[(3*flag+i)%12];
            memcpy(p,edge,sizeof(edge));
            double c[CHANNELS];
            memcpy(c,colors[(flag+1)%4],sizeof(c));
            memcpy(colors[0],colors[flag],sizeof(c));
            memcpy(colors[1],c,sizeof(c));
        }
        for (int i = flag ? 4 : 0; i < (tensor ? 16 : 12); i++) p[i] = coordinates(m);
        for (int i = flag ? 2 : 0; i < 4; i++)
            for (int j = 0; j < m->s->n; j++) colors[i][j] = read_channel(m,j+2);
        if (m->b.pos > m->b.end || !patch(m->s,p,colors,tensor)) return false;
        started = true;
        if (m->b.end-m->b.pos < 8) break;
    }
    return started;
}

static bool shade_mesh(shading *s, gh_obj *sh, int type)
{
    frame *f = s->f;
    mesh m = {.s=s,.coord=small(get(f,sh,"BitsPerCoordinate"),0),
              .component=small(get(f,sh,"BitsPerComponent"),0),
              .flag=type == 5 ? 0 : small(get(f,sh,"BitsPerFlag"),0)};
    gh_obj *decode = get(f,sh,"Decode");
    if (m.coord < 1 || m.coord > 32 || m.component < 1 || m.component > 32 ||
        (type != 5 && (m.flag < 1 || m.flag > 8)) ||
        gh_array_len(decode) < 4u+2*s->n) return false;
    for (int i = 0; i < s->n+2; i++) {
        m.low[i] = at(f,decode,2*i,0);
        m.step[i] = (at(f,decode,2*i+1,1)-m.low[i])/
                    ((UINT64_C(1)<<(i < 2 ? m.coord : m.component))-1);
    }
    uint8_t *data = NULL;
    size_t len;
    if (gh_decode_stream(f->r->doc,sh,GH_MAX_IMAGE_BYTES,&data,&len)) return false;
    m.b = (bits){data,0,len*8};
    bool ok = type == 4 ? free_mesh(&m) : type == 5 ?
        lattice(&m,small(get(f,sh,"VerticesPerRow"),0)) : patches(&m,type == 7);
    free(data);
    return ok;
}

static bool paint_shading(frame *f, gh_obj *sh, gh_mat ctm)
{
    int type = small(get(f,sh,"ShadingType"),0);
    if (type < 1 || type > 7) return false;
    gh_doc *doc = f->r->doc;
    shading s = {.f=f,.ctm=ctm,.fn=get(f,sh,"Function")};
    s.cs = gh_cs_parse(doc,get(f,sh,"ColorSpace"),f->resources,0);
    bool ok = false;
    if (!s.cs || !s.cs->n_comps || (type <= 3 && !s.fn)) goto done;
    s.n = s.fn ? 1 : s.cs->n_comps;
    if (small(get(f,s.fn,"FunctionType"),-1) == 4) {
        gh_obj *d = get(f,s.fn,"Domain"), *range = get(f,s.fn,"Range");
        for (int i = 0; i < 4; i++) s.domain[i] = at(f,d,i,i%2);
        for (int i = 0; i < 2*s.cs->n_comps; i++) s.range[i] = at(f,range,i,i%2);
        if (gh_decode_stream(doc,s.fn,16u<<20,&s.code,&s.len) || !s.len) goto done;
    }
    ok = type <= 3 ? gradient(&s,sh,type) : shade_mesh(&s,sh,type);
done:
    gh_cs_free(s.cs);
    free(s.code);
    return ok;
}

static bool shade(frame *f, gh_obj *sh, gh_mat ctm)
{
    gh_obj *rect = get(f,sh,"BBox");
    if (!rect) return paint_shading(f,sh,ctm);
    if (gh_array_len(rect)!=4) return false;
    /* The shading box is in target coordinates, before the optional
     * type 1 function matrix. Its clip lasts only for this paint. */
    frame clipped = *f;
    clipped.g = retain(f->g);
    clipped.g.ctm = ctm;
    clipped.path = (path){0};
    double x = at(f,rect,0,0), y = at(f,rect,1,0);
    rectangle(&clipped,x,y,at(f,rect,2,0)-x,at(f,rect,3,0)-y);
    bool ok = !clipped.path.failed && raster(&clipped,false,true) &&
              (empty(clipped.g.clip) || paint_shading(&clipped,sh,ctm));
    free(clipped.path.v);
    release(f->r,clipped.g);
    return ok;
}

static gh_obj *key(frame *f, gh_obj *o, const char *name, const char *shortname)
{
    gh_obj *v = get(f,o,name);
    return v ? v : get(f,o,shortname);
}

static bool image(frame *f, gh_obj *o, const uint8_t *inline_data,
                  size_t available, size_t *consumed, bool visible)
{
    gh_doc *doc = f->r->doc;
    int w = small(key(f,o,"Width","W"),0), h = small(key(f,o,"Height","H"),0);
    int nbits = small(key(f,o,"BitsPerComponent","BPC"),1);
    bool stencil = gh_obj_as_bool(key(f,o,"ImageMask","IM"),false);
    if (w < 1 || h < 1 || w > GH_MAX_IMAGE_DIM || h > GH_MAX_IMAGE_DIM ||
        nbits < 1 || nbits > 16 || (stencil && nbits != 1)) return false;
    gh_cs *cs = stencil ? NULL : gh_cs_parse(doc,key(f,o,"ColorSpace","CS"),f->resources,0);
    int count = cs ? cs->n_comps : stencil ? 1 : 0;
    size_t stride = ((size_t)w*count*nbits+7)/8;
    size_t len = 0;
    uint8_t *owned = NULL;
    const uint8_t *data = inline_data;
    bool ok = false;
    if (!count || stride > GH_MAX_IMAGE_BYTES/h) goto done;
    size_t needed = stride*h;
    if (inline_data) {
        gh_obj *filter = key(f,o,"Filter","F");
        if (filter) {
            size_t end = 1;
            while (end+1 < available && !(data[end-1] <= 32 && data[end] == 'E' &&
                   data[end+1] == 'I' && (end+2 == available || data[end+2] <= 32))) end++;
            if (end+1 >= available) goto done;
            *consumed = end;
            len = end-1;
            gh_obj *params = key(f,o,"DecodeParms","DP");
            size_t filters = filter->type == GH_OBJ_ARRAY ? gh_array_len(filter) : 1;
            if (!filters || filters > GH_MAX_OBJ_DEPTH) goto done;
            for (size_t i = 0; i < filters; i++) {
                gh_obj *v = filter->type == GH_OBJ_ARRAY ? gh_array_get(doc,filter,i) : filter;
                gh_obj *p = gh_array_len(params) ? gh_array_get(doc,params,i) : params;
                uint8_t *next = NULL;
                if (gh_decode_filter_name(gh_obj_as_name(v),data,len,doc,p,
                                          GH_MAX_IMAGE_BYTES,&next,&len)) goto done;
                free(owned);
                data = owned = next;
            }
        } else {
            if (available < needed) goto done;
            *consumed = len = needed;
        }
    } else {
        if (gh_decode_stream(doc,o,GH_MAX_IMAGE_BYTES,&owned,&len)) goto done;
        data = owned;
    }
    if (len < needed) goto done;
    ok = true;
    gh_mat inv,m = f->g.ctm;
    if (!visible || !gh_mat_inv(m,&inv)) goto done;
    vertex corners[] = {transform(m,0,0),transform(m,0,1),transform(m,1,0),transform(m,1,1)};
    box b = bounds(f->g.clip,corners,4,0);
    if (!area(f->r,b)) { ok = false; goto done; }
    gh_obj *decode = key(f,o,"Decode","D");
    double lo[CHANNELS],step[CHANNELS],max = (1u<<nbits)-1;
    for (int k = 0; k < count; k++) {
        double a = 0,z = 1;
        if (cs && cs->kind == GH_CS_INDEXED) z = max;
        if (cs && cs->kind == GH_CS_LAB) {
            if (k == 0) z = 100;
            else { a = cs->range[2*k-2]; z = cs->range[2*k-1]; }
        }
        lo[k] = at(f,decode,2*k,a);
        step[k] = (at(f,decode,2*k+1,z)-lo[k])/max;
    }
    for (int y = b.y0; y < b.y1; y++) for (int x = b.x0; x < b.x1; x++) {
        vertex v = transform(inv,x+.5,y+.5);
        if (!(v.x >= 0 && v.x < 1 && v.y >= 0 && v.y < 1)) continue;
        int col = (int)(v.x*w), row = h-1-(int)(v.y*h);
        bits stream = {data+row*stride,(size_t)col*nbits*count,stride*8};
        double c[CHANNELS],rgb[3];
        for (int k = 0; k < count; k++) c[k] = lo[k]+step[k]*take(&stream,nbits);
        if (stencil && c[0] >= .5) continue;
        if (!stencil) gh_cs_to_rgb(doc,cs,c,rgb);
        pixel(f,(size_t)y*f->r->w+x,stencil ? f->g.fill.rgb : rgb,f->g.fill.alpha);
    }
done:
    free(owned);
    gh_cs_free(cs);
    return ok;
}

static size_t skip(const uint8_t *buf, size_t pos, size_t len)
{
    while (pos < len) {
        if (buf[pos] == '%') {
            while (pos < len && buf[pos] != '\n' && buf[pos] != '\r') pos++;
        } else if (buf[pos] <= 32) pos++;
        else break;
    }
    return pos;
}

static bool inline_image(frame *f, const uint8_t *buf, size_t len, size_t *pos, bool visible)
{
    gh_dict_entry entries[48];
    gh_obj *keys[48] = {0};
    gh_obj dict = {.type=GH_OBJ_DICT,.u.dict.entries=entries};
    size_t p = *pos, n = 0;
    bool ok = false;
    while ((p = skip(buf,p,len)) < len) {
        if (p+2 < len && buf[p] == 'I' && buf[p+1] == 'D' && buf[p+2] <= 32) {
            p += 3;
            if (p < len && buf[p-1] == '\r' && buf[p] == '\n') p++;
            size_t used = 0;
            if (!image(f,&dict,buf+p,len-p,&used,visible)) break;
            p = skip(buf,p+used,len);
            if (p+2 > len || buf[p] != 'E' || buf[p+1] != 'I') break;
            *pos = p+2;
            ok = true;
            break;
        }
        if (n >= 48) break;
        gh_obj *k = gh_parse_obj_from_bytes(buf,len,&p);
        if (!k || k->type != GH_OBJ_NAME) { gh_obj_free(k); break; }
        gh_obj *v = gh_parse_obj_from_bytes(buf,len,&p);
        if (!v) { gh_obj_free(k); break; }
        keys[n] = k;
        entries[n] = (gh_dict_entry){k->u.str.ptr,v};
        dict.u.dict.len = ++n;
    }
    for (size_t i = 0; i < n; i++) { gh_obj_free(keys[i]); gh_obj_free(entries[i].val); }
    return ok;
}

static bool visible_group(frame *f, gh_obj *group)
{
    if (!group) return true;
    gh_obj *list = f->r->default_off ? f->r->on : f->r->off;
    for (size_t i = 0; i < gh_array_len(list) && i < 65536; i++)
        if (gh_array_get(f->r->doc,list,i) == group) return f->r->default_off;
    return !f->r->default_off;
}

/* A child stream owns its local path and a retained graphics state. The
 * parent's frame never changes address during text or Form recursion. */
static bool child(frame *parent, gh_obj *stream, gh_obj *res, gh_mat ctm,
                  float *layer, bool reset, bool bbox, const uint8_t *bytes, size_t length)
{
    renderer *r = parent->r;
    if (!stream || stream->type != GH_OBJ_STREAM || r->depth >= GH_MAX_XOBJECT_DEPTH)
        return false;
    int id = stream->u.stream.obj_num;
    for (int i = 0; i < r->depth; i++) if (id && r->active[i] == id) return false;
    frame f = {.r=r,.g=retain(parent->g),.initial=ctm,.layer=layer,
               .resources=res ? res : parent->resources};
    f.g.ctm = ctm;
    if (reset) {
        drop_mask(r,f.g.soft);
        f.g.soft = NULL;
        f.g.fill.alpha = f.g.stroke.alpha = 1;
        f.g.blend = GH_BM_NORMAL;
    }
    r->active[r->depth++] = id;
    gh_obj *rect = bbox ? get(&f,stream,"BBox") : NULL;
    bool ok = true;
    if (gh_array_len(rect) == 4) {
        double x = at(&f,rect,0,0), y = at(&f,rect,1,0);
        rectangle(&f,x,y,at(&f,rect,2,0)-x,at(&f,rect,3,0)-y);
        ok = raster(&f,false,true);
        f.path.n = 0;
    }
    uint8_t *owned = NULL;
    size_t used = 0;
    if (ok && !empty(f.g.clip)) {
        if (!bytes) {
            size_t max = MAX_AUX_BYTES-r->aux;
            if (max > MAX_NESTED) max = MAX_NESTED;
            ok = max && !gh_decode_stream(r->doc,stream,max,&owned,&length);
            bytes = owned;
            if (ok) { used = length; r->aux += used; }
        }
        if (ok) ok = charge(r,length) && interpret(&f,bytes,length);
    }
    r->aux -= used;
    free(owned);
    free(f.path.v);
    release(r,f.g);
    r->depth--;
    return ok;
}

static bool form(frame *f, gh_obj *stream, gh_obj *soft)
{
    renderer *r = f->r;
    gh_mat m = gh_mat_mul(matrix(f,stream),f->g.ctm);
    gh_obj *res = get(f,stream,"Resources");
    if (!soft && !gh_obj_is_name(get(f,get(f,stream,"Group"),"S"),"Transparency"))
        return child(f,stream,res,m,f->layer,false,true,NULL,0);
    size_t bytes = r->pixels*4*sizeof(float);
    if (bytes > MAX_AUX_BYTES-r->aux || !charge(r,r->pixels)) return false;
    float *layer = calloc(1,bytes);
    if (!layer) return false;
    r->aux += bytes;
    bool ok = child(f,stream,res,m,layer,true,true,NULL,0);
    if (ok && soft) {
        mask *mask = new_mask(r);
        if (mask) {
            bool lum = gh_obj_is_name(get(f,soft,"S"),"Luminosity");
            for (size_t i = 0; i < r->pixels; i++) {
                float *v = layer+4*i;
                mask->pixels[i] = v[3]*(lum ? .3*v[0]+.59*v[1]+.11*v[2] : 1);
            }
            drop_mask(r,f->g.soft);
            f->g.soft = mask;
        } else ok = false;
    } else if (ok) {
        for (size_t i = 0; i < r->pixels; i++) {
            float *v = layer+4*i;
            if (v[3] > 0) {
                double c[] = {v[0],v[1],v[2]};
                pixel(f,i,c,f->g.fill.alpha*v[3]);
            }
        }
    }
    free(layer);
    r->aux -= bytes;
    return ok;
}

static bool pattern(frame *f, gh_obj *pat)
{
    gh_mat m = gh_mat_mul(matrix(f,pat),f->initial), inv;
    int type = small(get(f,pat,"PatternType"),0);
    if (type == 2) return shade(f,get(f,pat,"Shading"),m);
    if (type != 1 || !gh_mat_inv(m,&inv)) return false;
    double dx = fabs(gh_obj_as_double(get(f,pat,"XStep"),0));
    double dy = fabs(gh_obj_as_double(get(f,pat,"YStep"),0));
    gh_obj *rect = get(f,pat,"BBox");
    if (!(dx > 0 && dy > 0) || gh_array_len(rect) != 4) return false;
    double x0 = INFINITY,x1 = -INFINITY,y0 = INFINITY,y1 = -INFINITY;
    box b = f->g.clip;
    for (int i = 0; i < 4; i++) {
        vertex p = transform(inv,i&1 ? b.x0 : b.x1,i&2 ? b.y0 : b.y1);
        x0 = fmin(p.x,x0); x1 = fmax(p.x,x1);
        y0 = fmin(p.y,y0); y1 = fmax(p.y,y1);
    }
    double left = floor((x0-at(f,rect,2,0))/dx)+1, right = ceil((x1-at(f,rect,0,0))/dx);
    double low = floor((y0-at(f,rect,3,0))/dy)+1, high = ceil((y1-at(f,rect,1,0))/dy);
    if (!(fabs(left) < 1e9 && fabs(right) < 1e9 && fabs(low) < 1e9 && fabs(high) < 1e9))
        return false;
    if (left >= right || low >= high) return true;
    if ((right-left)*(high-low) > 100000) return false;
    gh_obj *res = get(f,pat,"Resources");
    uint8_t *bytes = NULL;
    size_t len;
    if (gh_decode_stream(f->r->doc,pat,MAX_NESTED,&bytes,&len)) return false;
    bool ok = true;
    f->g.fill.pattern = f->g.stroke.pattern = NULL;
    for (int j = (int)low; j < (int)high && ok; j++)
        for (int i = (int)left; i < (int)right && ok; i++) {
            gh_mat tile = gh_mat_mul((gh_mat){1,0,0,1,i*dx,j*dy},m);
            ok = child(f,pat,res,tile,f->layer,false,true,bytes,len);
        }
    free(bytes);
    return ok;
}

static void glyph_move(void *ctx, double x, double y) { add_point(ctx,x,y,true); }
static void glyph_line(void *ctx, double x, double y) { add_point(ctx,x,y,false); }
static void glyph_close(void *ctx) { close_path(&((frame *)ctx)->path); }

static void glyph_quad(void *ctx, double cx, double cy, double x, double y)
{
    frame *f = ctx;
    if (!f->path.n) return;
    vertex a = f->path.v[f->path.n-1], b = transform(f->g.ctm,cx,cy);
    vertex d = transform(f->g.ctm,x,y);
    vertex c = {(d.x+2*b.x)/3,(d.y+2*b.y)/3,false};
    b.x = (a.x+2*b.x)/3; b.y = (a.y+2*b.y)/3;
    flatten(&f->path,a,b,c,d,0);
}

static void glyph_cubic(void *ctx, double x1, double y1, double x2, double y2, double x, double y)
{
    frame *f = ctx;
    if (!f->path.n) return;
    flatten(&f->path,f->path.v[f->path.n-1],transform(f->g.ctm,x1,y1),
            transform(f->g.ctm,x2,y2),transform(f->g.ctm,x,y),0);
}

static void advance(frame *f, double distance)
{
    f->text = gh_mat_mul((gh_mat){1,0,0,1,distance*f->g.scale,0},f->text);
}

static bool show_string(frame *f, gh_font *font, gh_obj *str, bool cid)
{
    if (!str || str->type != GH_OBJ_STRING) return false;
    static const gh_path_sink sink = {glyph_move,glyph_line,glyph_quad,glyph_cubic,glyph_close};
    graphics *g = &f->g;
    const uint8_t *bytes = (const uint8_t *)str->u.str.ptr;
    gh_mat fm = gh_font_matrix(font);
    gh_mat size = {g->size*g->scale,0,0,g->size,0,g->rise};
    for (size_t i = 0; i < str->u.str.len;) {
        if (--f->r->commands < 0) return false;
        uint32_t code = bytes[i++];
        if (cid) {
            if (i == str->u.str.len) return false;
            code = (code<<8)|bytes[i++];
        }
        gh_mat m = gh_mat_mul(gh_mat_mul(fm,size),gh_mat_mul(f->text,g->ctm));
        bool type3 = gh_font_is_type3(font);
        if ((g->mode&3) != 3) {
            if (type3) {
                gh_obj *res = NULL;
                gh_obj *proc = gh_font_type3_charproc(font,code,NULL,&res);
                if (proc && !child(f,proc,res,m,f->layer,false,false,NULL,0)) return false;
            } else {
                frame glyph = *f;
                glyph.path = (path){0};
                glyph.g.ctm = m;
                int rc = gh_font_trace_glyph(f->r->doc,font,code,&sink,&glyph);
                glyph.g.ctm = g->ctm;
                bool ok = rc >= 0 && !glyph.path.failed;
                if (ok && rc && (g->mode&3) != 1) ok = fill(&glyph,false);
                if (ok && rc && (g->mode&3) != 0) ok = stroke(&glyph);
                free(glyph.path.v);
                if (!ok) return false;
            }
        }
        double w = gh_font_glyph_width(font,code)*(type3 ? fm.a : .001);
        advance(f,w*g->size+g->spacing+(!cid && code == 32 ? g->word : 0));
    }
    return true;
}

static bool text(frame *f, gh_obj *obj)
{
    if (!f->g.font || !obj) return true;
    gh_font *font = gh_font_parse(f->r->doc,f->g.font);
    if (!font) return true;
    bool cid = gh_obj_is_name(get(f,f->g.font,"Subtype"),"Type0");
    bool ok = true;
    if (obj->type == GH_OBJ_ARRAY) {
        for (size_t i = 0; ok && i < gh_array_len(obj); i++) {
            gh_obj *v = gh_array_get(f->r->doc,obj,i);
            if (v && v->type == GH_OBJ_STRING) ok = show_string(f,font,v,cid);
            else advance(f,-gh_obj_as_double(v,0)*.001*f->g.size);
        }
    } else ok = show_string(f,font,obj,cid);
    gh_font_free(font);
    return ok;
}

static bool set_graphics(frame *f, gh_obj *obj)
{
    gh_obj *v;
    if (!obj) return false;
    if ((v = get(f,obj,"LC"))) {
        f->g.cap = small(v,-1);
        if (f->g.cap < 0 || f->g.cap > 2) return false;
    }
    if ((v = get(f,obj,"D"))) {
        if (gh_array_len(v)!=2 || !set_dash(f,gh_array_get(f->r->doc,v,0),at(f,v,1,0))) return false;
    }
    if ((v = get(f,obj,"ca"))) f->g.fill.alpha = unit(gh_obj_as_double(v,1));
    if ((v = get(f,obj,"CA"))) f->g.stroke.alpha = unit(gh_obj_as_double(v,1));
    if ((v = get(f,obj,"BM"))) f->g.blend = gh_parse_blend_mode(v);
    if ((v = get(f,obj,"LW"))) f->g.width = fabs(gh_obj_as_double(v,1));
    if ((v = get(f,obj,"SMask"))) {
        if (gh_obj_is_name(v,"None")) {
            drop_mask(f->r,f->g.soft);
            f->g.soft = NULL;
        } else if (!form(f,get(f,v,"G"),v)) return false;
    }
    return true;
}

static void device(paint *p, const double *v, int n)
{
    p->pattern = p->space = NULL;
    for (int i = 0; i < 3; i++) p->rgb[i] = n == 1 ? unit(v[0]) :
        n == 4 ? unit(1-unit(v[i])-unit(v[3])) : unit(v[i]);
}

static bool color(frame *f, paint *p, gh_obj *last, const double *v, int n)
{
    p->pattern = NULL;
    if (last && last->type == GH_OBJ_NAME) {
        p->pattern = resource(f,"Pattern",last);
        if (!p->pattern) return false;
        if (!--n) return true;
    }
    if (!p->space) {
        if (n != 1 && n != 3 && n != 4) return false;
        gh_obj *pat = p->pattern;
        device(p,v,n);
        p->pattern = pat;
        return true;
    }
    gh_cs *cs = gh_cs_parse(f->r->doc,p->space,f->resources,0);
    if (!cs) return false;
    bool ok = n == cs->n_comps;
    if (ok) gh_cs_to_rgb(f->r->doc,cs,v,p->rgb);
    gh_cs_free(cs);
    return ok;
}

static bool path_end(frame *f, const char *op)
{
    if (f->path.failed) return false;
    if (*op == 's' || *op == 'b') close_path(&f->path);
    bool ok = true;
    if (strchr("fFbB",*op)) ok = fill(f,op[1] == '*');
    if (ok && strchr("sSbB",*op)) ok = stroke(f);
    if (ok && f->pending_clip) ok = raster(f,f->pending_clip == 2,true);
    f->pending_clip = 0;
    f->path.n = 0;
    return ok;
}

static bool command(frame *f, const char *op, gh_obj **args, double *a, int n)
{
    graphics *g = &f->g;
    gh_obj *v = n ? args[n-1] : NULL;
    paint *p = *op >= 'A' && *op <= 'Z' ? &g->stroke : &g->fill;
#define IS(name) (!strcmp(op,name))
    if (IS("m") || IS("l")) {
        if (n != 2) return false;
        add_point(f,a[0],a[1],*op == 'm');
    } else if (IS("re")) {
        if (n < 4) return false;
        rectangle(f,a[n-4],a[n-3],a[n-2],a[n-1]);
    } else if (IS("c") || IS("v") || IS("y")) {
        if (n != (*op == 'c' ? 6 : 4) || !f->path.n) return false;
        vertex start = f->path.v[f->path.n-1], end = transform(g->ctm,a[n-2],a[n-1]);
        vertex b = *op == 'v' ? start : transform(g->ctm,a[0],a[1]);
        vertex c = *op == 'y' ? end : transform(g->ctm,a[n-4],a[n-3]);
        flatten(&f->path,start,b,c,end,0);
    } else if (IS("h")) close_path(&f->path);
    else if (IS("W") || IS("W*")) f->pending_clip = op[1] ? 2 : 1;
    else if (IS("f") || IS("F") || IS("f*") || IS("S") || IS("s") || IS("n") ||
             IS("B") || IS("B*") || IS("b") || IS("b*")) return path_end(f,op);
    else if (IS("cm") || IS("Tm")) {
        if (n != 6) return false;
        gh_mat m = {a[0],a[1],a[2],a[3],a[4],a[5]};
        if (*op == 'T') f->line = f->text = m;
        else g->ctm = gh_mat_mul(m,g->ctm);
    } else if (IS("w") && n == 1) g->width = fabs(a[0]);
    else if (IS("J") && n == 1 && (a[0]==0 || a[0]==1 || a[0]==2)) g->cap = (int)a[0];
    else if (IS("d") && n == 2) return set_dash(f,args[0],a[1]);
    else if (IS("gs")) return set_graphics(f,resource(f,"ExtGState",v));
    else if ((IS("g") || IS("G")) && n == 1) device(p,a,n);
    else if ((IS("rg") || IS("RG")) && n == 3) device(p,a,n);
    else if ((IS("k") || IS("K")) && n == 4) device(p,a,n);
    else if (IS("cs") || IS("CS")) {
        p->space = resource(f,"ColorSpace",v);
        p->pattern = NULL;
        memset(p->rgb,0,sizeof(p->rgb));
    } else if (IS("sc") || IS("SC") || IS("scn") || IS("SCN")) return color(f,p,v,a,n);
    else if (IS("sh")) return shade(f,resource(f,"Shading",v),g->ctm);
    else if (IS("Do")) {
        gh_obj *o = resource(f,"XObject",v);
        if (!o) return false;
        if (!visible_group(f,get(f,o,"OC"))) return true;
        gh_obj *type = get(f,o,"Subtype");
        if (gh_obj_is_name(type,"Form")) return form(f,o,NULL);
        if (gh_obj_is_name(type,"Image")) return image(f,o,NULL,0,NULL,true);
        return false;
    } else if (IS("BT")) f->text = f->line = gh_mat_identity();
    else if (IS("Tf") && n == 2) {
        g->font = resource(f,"Font",args[0]);
        g->size = a[1];
    } else if (IS("Tc") && n) g->spacing = a[0];
    else if (IS("Tw") && n) g->word = a[0];
    else if (IS("Tz") && n) g->scale = a[0]/100;
    else if (IS("Ts") && n) g->rise = a[0];
    else if (IS("TL") && n) g->leading = a[0];
    else if (IS("Tr") && n && a[0] >= 0 && a[0] < 8) g->mode = (int)a[0];
    else if (IS("Td") || IS("TD") || IS("T*") || IS("'") || IS("\"")) {
        double x = 0, y = -g->leading;
        if (op[0] == 'T' && op[1] != '*') {
            if (n != 2) return false;
            x = a[0]; y = a[1];
            if (op[1] == 'D') g->leading = -y;
        }
        f->text = f->line = gh_mat_mul((gh_mat){1,0,0,1,x,y},f->line);
        if (IS("\"") && n == 3) { g->word = a[0]; g->spacing = a[1]; }
        if (*op != 'T') return text(f,v);
    } else if (IS("Tj") || IS("TJ")) return text(f,v);
#undef IS
    return !f->path.failed;
}

static bool delimiter(uint8_t c)
{
    return c <= 32 || strchr("()<>[]{}/%",c) != NULL;
}

/* Reject oversized numeric arrays before building an AST for a dash list. */
static bool bounded_array(const uint8_t *buf, size_t pos, size_t len)
{
    for (int i = 0; i <= MAX_DASH; i++) {
        pos = skip(buf,pos,len);
        if (pos == len || !strchr("0123456789+-.",buf[pos])) return true;
        while (pos < len && !delimiter(buf[pos])) pos++;
    }
    return false;
}

static bool interpret(frame *f, const uint8_t *buf, size_t len)
{
    renderer *r = f->r;
    graphics *saved = NULL;
    gh_obj *args[CHANNELS+2] = {0};
    double values[CHANNELS+2] = {0};
    int depth = 0,cap = 0,n = 0,marked = 0,hidden = 0;
    size_t pos = 0;
    bool ok = true;
    while ((pos = skip(buf,pos,len)) < len) {
        if (--r->commands < 0) { ok = false; break; }
        uint8_t c = buf[pos];
        if (c && strchr("0123456789+-./[(<",c)) {
            if (n >= CHANNELS+2) { ok = false; break; }
            args[n] = NULL;
            values[n] = 0;
            if (strchr("/[(<",c)) {
                if (c == '[' && !bounded_array(buf,pos+1,len)) { ok = false; break; }
                args[n] = gh_parse_obj_from_bytes(buf,len,&pos);
                if (!args[n]) { ok = false; break; }
            } else {
                const uint8_t *next;
                if (!gh_read_double(buf+pos,buf+len,&next,values+n)) { ok = false; break; }
                pos = next-buf;
            }
            n++;
            continue;
        }
        size_t start = pos;
        while (pos < len && !delimiter(buf[pos])) pos++;
        char op[24];
        if (pos == start || pos-start >= sizeof(op)) { ok = false; break; }
        memcpy(op,buf+start,pos-start);
        op[pos-start] = 0;
        if (!strcmp(op,"BDC") || !strcmp(op,"BMC")) {
            if (++marked > GH_MAX_GS_DEPTH) { ok = false; break; }
            if (!hidden && n == 2 && gh_obj_is_name(args[0],"OC") &&
                !visible_group(f,resource(f,"Properties",args[1]))) hidden = marked;
        } else if (!strcmp(op,"EMC")) {
            if (hidden == marked) hidden = 0;
            if (marked) marked--;
        } else if (!strcmp(op,"BI")) {
            ok = inline_image(f,buf,len,&pos,!hidden);
        } else if (!hidden) {
            if (!strcmp(op,"q")) {
                if (r->saves >= GH_MAX_GS_DEPTH) { ok = false; break; }
                if (depth == cap) {
                    cap = cap ? cap*2 : 8;
                    graphics *temp = realloc(saved,sizeof(*temp)*cap);
                    if (!temp) { ok = false; break; }
                    saved = temp;
                }
                saved[depth++] = retain(f->g);
                r->saves++;
            } else if (!strcmp(op,"Q")) {
                if (depth) {
                    release(r,f->g);
                    f->g = saved[--depth];
                    r->saves--;
                }
            } else ok = command(f,op,args,values,n);
        }
        while (n) gh_obj_free(args[--n]);
        if (!ok) break;
    }
    while (n) gh_obj_free(args[--n]);
    r->saves -= depth;
    while (depth) release(r,saved[--depth]);
    free(saved);
    return ok;
}

int gh_render_general(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *rgb)
{
    if (!doc || !page || !rgb || w < 1 || h < 1 || w > GH_MAX_SIDE_PX || h > GH_MAX_SIDE_PX)
        return GH_ERR;
    renderer r = {.doc=doc,.rgb=rgb,.w=w,.h=h,.pixels=(size_t)w*h,
                  .work=1500000000,.commands=8000000};
    frame f = {.r=&r,.resources=page->resources,.initial=gh_page_to_device_mat(page,w,h)};
    f.g.clip = (box){0,0,w,h};
    f.g.ctm = f.initial;
    f.g.width = f.g.scale = f.g.fill.alpha = f.g.stroke.alpha = 1;
    gh_obj *root = gh_doc_get_obj(doc,gh_doc_root_num(doc));
    gh_obj *config = get(&f,get(&f,root,"OCProperties"),"D");
    r.off = get(&f,config,"OFF"); r.on = get(&f,config,"ON");
    r.default_off = gh_obj_is_name(get(&f,config,"BaseState"),"OFF");
    uint8_t *content = NULL;
    size_t len;
    if (gh_page_contents_decode(doc,page->page_dict,MAX_CONTENT,&content,&len)) return GH_ERR;
    memset(rgb,255,3*r.pixels);
    bool ok = interpret(&f,content,len);
    release(&r,f.g);
    free(f.path.v);
    free(content);
    return ok ? 1 : GH_ERR;
}
