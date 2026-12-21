#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#define GRID_SIMD
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define GRID_SIMD
#endif

/* Shared name/operand lexer in gigapixel.c. */
extern int gh_fast_op(const uint8_t **, const uint8_t *, char[4], double[6], char[128], char *);

typedef struct { double l,b,r,t; } Box;
typedef struct { double v[3]; } Color;
typedef struct {
    gh_mat m;
    Color fill, stroke;
    gh_obj *pattern;
    double width;
    int fill_components, stroke_components; /* zero selects coloured patterns */
} State;

typedef struct {
    Box box;
    Color color;
    gh_obj *pattern;
    double stroke;
    int paint;
} Shape;

enum { MAX_SHAPES = 32, MAX_TILES = 512 };
typedef struct Tile Tile;
struct Tile {
    gh_obj *obj;
    gh_mat inverse;
    Box cell, inside;
    double xs, ys, scale, split;
    Tile *child[2];
    int count;
    bool vertical, complete;
    double limit;
    uint8_t *classes;
    int stride;
    Color solid, frame, fill, mean;
    Box front[MAX_SHAPES];
};

static bool equal_box(Box a, Box b)
{
    return a.l == b.l && a.b == b.b && a.r == b.r && a.t == b.t;
}

static bool contains(Box a, Box b)
{
    return b.l >= a.l && b.b >= a.b && b.r <= a.r && b.t <= a.t;
}

static bool disjoint(Box a, Box b)
{
    return a.r <= b.l || b.r <= a.l || a.t <= b.b || b.t <= a.b;
}

static double area(Box b) { return (b.r-b.l)*(b.t-b.b); }

/* Normalize either re or a closed, axis-aligned polygon. Pluma rotates the
 * first corner, reverses winding, and sometimes leaves closure to f or s. */
static bool rectangle(double p[4][2], Box *out)
{
    Box b = {p[0][0],p[0][1],p[0][0],p[0][1]};
    for (int i=0; i<4; ++i) {
        int j = (i+1)%4;
        if ((p[i][0] == p[j][0]) == (p[i][1] == p[j][1])) return false;
        b.l = fmin(b.l,p[i][0]); b.b = fmin(b.b,p[i][1]);
        b.r = fmax(b.r,p[i][0]); b.t = fmax(b.t,p[i][1]);
    }
    if (!(area(b)>0) || p[0][0]==p[2][0] || p[0][1]==p[2][1] ||
        p[1][0]==p[3][0] || p[1][1]==p[3][1]) return false;
    *out = b;
    return true;
}

/* Keep page paths in device coordinates and cell paths in the cell's
 * default space. A path survives q/Q, so transform each vertex as read. */
typedef struct { double x,y; } Point;
typedef struct { Point a,b; } Edge;
typedef struct {
    int first, end;
    bool parity;
    Color color;
    gh_obj *pattern;
    double stroke;
} Paint;

enum { MAX_EDGES=4096, MAX_PAINTS=512 };
typedef struct gh_layers {
    int edges, count, split;
    gh_obj *image;
    gh_mat image_ctm;
    Edge edge[MAX_EDGES];
    Paint paint[MAX_PAINTS];
} Drawing;

typedef struct {
    Tile tiles[MAX_TILES];
    int used;
    gh_doc *doc;
    Drawing scratch;
} Tree;

static bool transform(gh_mat m, double x, double y, Point *p)
{
    gh_mat_apply(m,x,y,&p->x,&p->y);
    return fabs(p->x)<=1e12 && fabs(p->y)<=1e12;
}

static bool line(Drawing *d, Point *current, Point to)
{
    if (current->x==to.x && current->y==to.y) return true;
    if (d->edges==MAX_EDGES) return false;
    d->edge[d->edges++]=(Edge){*current,to};
    *current=to;
    return true;
}

/* Only accept Beziers whose controls lie on the straight segment. */
static bool on_segment(Point p, Point q, Point c)
{
    double dx=q.x-p.x, dy=q.y-p.y, x=c.x-p.x, y=c.y-p.y;
    return x*(x-dx)<=0 && y*(y-dy)<=0 &&
           fabs(dx*y-dy*x)<=1.e-12*(dx*dx+dy*dy);
}

static bool parse_drawing(gh_doc *doc, gh_obj *res, const uint8_t *p, size_t len,
                          gh_mat initial, bool cell, Drawing *d)
{
    gh_obj *spaces=gh_dict_resolve(doc,res,"ColorSpace");
    if (gh_dict_get(spaces,"DefaultRGB") || gh_dict_get(spaces,"DefaultGray")) return false;
    State state={.m=initial,.width=1,.fill_components=1,.stroke_components=1};
    State stack[GH_MAX_GS_DEPTH];
    Point start={0}, current={0};
    int sp=0, first=0;
    bool path=false, closed=false, compound=false;
    d->edges=d->count=d->split=0;
    d->image=NULL;
    if (!len) return false;
    const uint8_t *end=p+len;
    while (true) {
        double a[6];
        char name[128],op[4];
        int n=gh_fast_op(&p,end,op,a,name,NULL);
        if (n<0) return n==-2 && !sp && !path;
        if (*name) {
            if (n) return false;
            if (!strcmp(op,"cs") || !strcmp(op,"CS")) {
                const char *cs=name;
                if (strcmp(cs,"Pattern") && strcmp(cs,"DeviceRGB") && strcmp(cs,"DeviceGray")) {
                    cs=gh_obj_as_name(gh_dict_resolve(doc,spaces,name));
                    if (!cs) return false;
                }
                int components;
                if (!strcmp(cs,"DeviceRGB")) components=3;
                else if (!strcmp(cs,"DeviceGray")) components=1;
                else if (!strcmp(cs,"Pattern")) components=0;
                else return false;
                if (op[0]=='C') {
                    if (!components) return false;
                    state.stroke_components=components;
                    state.stroke=(Color){{0}};
                } else {
                    state.fill_components=components;
                    state.pattern=NULL;
                    state.fill=(Color){{0}};
                }
            } else if (!strcmp(op,"scn") && !state.fill_components) {
                gh_obj *table=gh_dict_resolve(doc,res,"Pattern");
                state.pattern=gh_dict_resolve(doc,table,name);
                if (!state.pattern) return false;
            } else if (!cell && !path && !d->image && !strcmp(op,"Do")) {
                gh_obj *table=gh_dict_resolve(doc,res,"XObject");
                d->image=gh_dict_resolve(doc,table,name);
                if (!d->image) return false;
                d->image_ctm=state.m;
                d->split=d->count;
            } else return false;
        } else if (!n && !strcmp(op,"q") && sp<GH_MAX_GS_DEPTH) {
            stack[sp++]=state;
        } else if (!n && !strcmp(op,"Q") && sp) {
            state=stack[--sp];
        } else if (n==6 && !strcmp(op,"cm")) {
            state.m=gh_mat_mul((gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]},state.m);
        } else if ((n==3 && !strcmp(op,"rg")) || (n==1 && !strcmp(op,"g")) ||
                   (n && n==state.fill_components && (!strcmp(op,"sc") || !strcmp(op,"scn")))) {
            state.fill_components=n;
            state.pattern=NULL;
            for (int i=0; i<3; ++i) state.fill.v[i]=fmin(1,fmax(0,a[n==1?0:i]));
        } else if ((n==3 && !strcmp(op,"RG")) || (n==1 && !strcmp(op,"G")) ||
                   (n==state.stroke_components && (!strcmp(op,"SC") || !strcmp(op,"SCN")))) {
            state.stroke_components=n;
            for (int i=0; i<3; ++i) state.stroke.v[i]=fmin(1,fmax(0,a[n==1?0:i]));
        } else if (n==1 && !strcmp(op,"w") && a[0]>0) {
            state.width=a[0];
        } else if ((n==4 && !strcmp(op,"re")) || (n==2 && !strcmp(op,"m"))) {
            compound=path;
            closed=n==4;
            if (path && !line(d,&current,start)) return false;
            if (!transform(state.m,a[0],a[1],&start)) return false;
            current=start;
            path=true;
            if (n==4) {
                for (int k=1; k<4; ++k) {
                    Point to;
                    if (!transform(state.m,a[0]+(k<3?a[2]:0),a[1]+(k>=2?a[3]:0),&to) ||
                        !line(d,&current,to)) return false;
                }
                if (!line(d,&current,start)) return false;
            }
        } else if (path && ((n==2 && !strcmp(op,"l")) || (n==6 && !strcmp(op,"c")) ||
                   (n==4 && (!strcmp(op,"v") || !strcmp(op,"y"))))) {
            closed=false;
            Point to,c;
            if (!transform(state.m,a[n-2],a[n-1],&to)) return false;
            for (int i=0; i<n-2; i+=2)
                if (!transform(state.m,a[i],a[i+1],&c) || !on_segment(current,to,c)) return false;
            if (!line(d,&current,to)) return false;
        } else if (path && !n && !strcmp(op,"h")) {
            closed=true;
            if (!line(d,&current,start)) return false;
        } else if (!n && !strcmp(op,"n")) {
            path=false;
            d->edges=first;
        } else if (!n && path && (!strcmp(op,"f") || !strcmp(op,"F") || !strcmp(op,"f*") ||
                   (cell && (!strcmp(op,"S") || !strcmp(op,"s"))))) {
            bool stroke=op[0]=='S' || op[0]=='s';
            /* The frame model needs one closed rectangle with a miter at
             * every corner. Returning to the start with l leaves two caps. */
            if (stroke && (compound || (op[0]=='S' && !closed) || !state.m.a ||
                state.m.b || state.m.c || fabs(state.m.a)!=fabs(state.m.d))) return false;
            if (!stroke && !state.fill_components && !state.pattern) return false;
            if (!line(d,&current,start) || d->count==MAX_PAINTS) return false;
            d->paint[d->count++]=(Paint){first,d->edges,op[1]=='*',stroke?state.stroke:state.fill,
                                        stroke?NULL:state.pattern,stroke?state.width*fabs(state.m.a):0};
            first=d->edges;
            path=false;
        } else return false;
    }
}

static Drawing *page_drawing(gh_doc *doc, const gh_page_info *page, int w, int h)
{
    gh_obj *group=gh_dict_resolve(doc,page->page_dict,"Group");
    if (gh_dict_get(page->page_dict,"Group") &&
        (!gh_obj_is_name(gh_dict_resolve(doc,group,"S"),"Transparency") ||
         !gh_obj_is_name(gh_dict_resolve(doc,group,"CS"),"DeviceRGB") ||
         gh_obj_as_bool(gh_dict_resolve(doc,group,"K"),false))) return NULL;
    uint8_t *bytes=NULL;
    size_t len;
    if (gh_page_contents_decode(doc,page->page_dict,1u<<20,&bytes,&len)!=GH_OK) return NULL;
    Drawing *d=malloc(sizeof(*d));
    if (d && !parse_drawing(doc,page->resources,bytes,len,gh_page_to_device_mat(page,w,h),false,d)) {
        free(d);
        d=NULL;
    }
    free(bytes);
    return d;
}

/* Cell recognition is deliberately stricter than page painting: the
 * analytic averages below require disjoint, axis-aligned rectangles. */
static int cell_shapes(const Drawing *d, Shape shapes[MAX_SHAPES])
{
    int count=0;
    for (int i=0; i<d->count; ++i) {
        const Paint *paint=d->paint+i;
        if ((paint->end-paint->first)%4) return 0;
        for (int j=paint->first; j<paint->end; j+=4) {
            double v[4][2];
            for (int k=0; k<4; ++k) {
                Edge e=d->edge[j+k];
                Point next=d->edge[j+(k+1)%4].a;
                if (e.b.x!=next.x || e.b.y!=next.y) return 0;
                v[k][0]=e.a.x; v[k][1]=e.a.y;
            }
            if (count==MAX_SHAPES || !rectangle(v,&shapes[count].box)) return 0;
            Shape *s=shapes+count++;
            s->paint=i;
            s->pattern=paint->pattern;
            s->color=paint->color;
            s->stroke=paint->stroke;
        }
    }
    return count;
}

static bool numbers(gh_doc *doc, gh_obj *arr, double *v, int n)
{
    if (gh_array_len(arr)!=(size_t)n) return false;
    for (int i=0; i<n; ++i) {
        v[i]=gh_obj_as_double(gh_array_get(doc,arr,i),NAN);
        if (!isfinite(v[i])) return false;
    }
    return true;
}

/* Lower bound on how far a unit step in any direction travels. The
 * smaller singular value composes conservatively even with skew or
 * nonuniform zoom. A large x step alone cannot hide resolved y detail. */
static double min_scale(gh_mat m)
{
    double largest=.5*(hypot(m.a+m.d,m.b-m.c)+hypot(m.a-m.d,m.b+m.c));
    return fabs(m.a*m.d-m.b*m.c)/largest;
}

static double first_part(Box b, bool vertical, double split)
{
    if (vertical) b.r=fmax(b.l,fmin(b.r,split));
    else b.t=fmax(b.b,fmin(b.t,split));
    return area(b);
}

/* Memoize resolved objects, rejecting cycles through incomplete cells.
 * Shared descendants are parsed and averaged once. */
static Tile *read_tile(Tree *tree, gh_obj *obj, int depth)
{
    if (depth>=GH_MAX_OBJ_DEPTH || !obj || obj->type!=GH_OBJ_STREAM) return NULL;
    for (int i=0; i<tree->used; ++i)
        if (tree->tiles[i].obj==obj) return tree->tiles[i].complete ? tree->tiles+i : NULL;
    if (tree->used==MAX_TILES) return NULL;
    Tile *t=tree->tiles+tree->used++;
    t->obj=obj;
    gh_doc *doc=tree->doc;
    gh_obj *d=obj->u.stream.dict;
    double tiling=gh_obj_as_double(gh_dict_resolve(doc,d,"TilingType"),0);
    if (gh_obj_as_double(gh_dict_resolve(doc,d,"PatternType"),0)!=1 ||
        gh_obj_as_double(gh_dict_resolve(doc,d,"PaintType"),0)!=1 ||
        !(tiling==1 || tiling==2 || tiling==3) || gh_dict_get(d,"OC")) return NULL;
    double b[4], m[6]={1,0,0,1,0,0};
    gh_obj *matrix=gh_dict_resolve(doc,d,"Matrix");
    if (!numbers(doc,gh_dict_resolve(doc,d,"BBox"),b,4) ||
        (gh_dict_get(d,"Matrix") && !numbers(doc,matrix,m,6))) return NULL;
    t->cell=(Box){b[0],b[1],b[2],b[3]};
    t->xs=gh_obj_as_double(gh_dict_resolve(doc,d,"XStep"),0);
    t->ys=gh_obj_as_double(gh_dict_resolve(doc,d,"YStep"),0);
    if (!(t->xs>0 && t->ys>0 && t->xs==b[2]-b[0] && t->ys==b[3]-b[1]) ||
        !isfinite(area(t->cell)) || !gh_mat_inv((gh_mat){m[0],m[1],m[2],m[3],m[4],m[5]},
                                                  &t->inverse)) return NULL;
    t->scale=min_scale(t->inverse);
    t->limit=.6*fmax(t->xs,t->ys)*(1+1e-12);
    if (!(t->scale>0 && isfinite(t->scale))) return NULL;
    uint8_t *bytes=NULL;
    size_t len;
    if (gh_decode_stream(doc,obj,1u<<20,&bytes,&len)!=GH_OK) return NULL;
    Shape s[MAX_SHAPES];
    int n=parse_drawing(doc,gh_dict_resolve(doc,d,"Resources"),bytes,len,
                        gh_mat_identity(),true,&tree->scratch) ? cell_shapes(&tree->scratch,s) : 0;
    free(bytes);
    if (n<3 || !s[n-1].stroke) return NULL;
    Shape frame=s[--n];
    double hw=frame.stroke*.5;
    Box r=frame.box;
    if (!equal_box((Box){r.l-hw,r.b-hw,r.r+hw,r.t+hw},t->cell)) return NULL;
    t->inside=(Box){r.l+hw,r.b+hw,r.r-hw,r.t-hw};
    t->frame=frame.color;
    int start=1;
    Color bg;
    if (s[0].pattern) {
        if (n<3 || !s[1].pattern) return NULL;
        start=2;
        t->vertical=s[0].box.l!=s[1].box.l;
        if (t->vertical ? s[0].box.l>s[1].box.l : s[0].box.b>s[1].box.b) {
            Shape tmp=s[1]; s[1]=s[0]; s[0]=tmp;
        }
        Box r0=t->cell, r1=t->cell;
        if (t->vertical) t->split=r0.r=r1.l=s[0].box.r;
        else t->split=r0.t=r1.b=s[0].box.t;
        if (!equal_box(r0,s[0].box) || !equal_box(r1,s[1].box) ||
            !(area(r0)>0 && area(r1)>0)) return NULL;
        for (int j=0; j<2; ++j) {
            Tile *child=read_tile(tree,s[j].pattern,depth+1);
            if (!child) return NULL;
            t->child[j]=child;
        }
        bg=(Color){{0}};
    } else {
        /* A nested contour in the same fill can cut a hole (even-odd
         * or opposite winding). It is not a second opaque paint. */
        if (s[0].stroke || s[0].paint==s[1].paint || !equal_box(s[0].box,t->cell)) return NULL;
        bg=t->solid=s[0].color;
    }
    t->fill=s[start].color;
    double ink=0, visible=first_part(t->inside,t->vertical,t->split);
    for (int j=start; j<n; ++j) {
        if (s[j].pattern || s[j].stroke || !contains(t->inside,s[j].box)) return NULL;
        for (int i=0; i<3; ++i) if (s[j].color.v[i]!=t->fill.v[i]) return NULL;
        for (int k=start; k<j; ++k) if (!disjoint(s[j].box,s[k].box)) return NULL;
        t->front[t->count++]=s[j].box;
        ink+=area(s[j].box);
        visible-=first_part(s[j].box,t->vertical,t->split);
    }
    double tower=ink/area(t->cell), border=1-area(t->inside)/area(t->cell);
    if (!(tower>=0 && border>=0 && tower+border<=1)) return NULL;
    if (t->child[0] && area(t->inside)>ink) {
        /* Average the two backgrounds over their uncovered areas. */
        double w=fmin(1,fmax(0,visible/(area(t->inside)-ink)));
        for (int i=0; i<3; ++i)
            bg.v[i]=w*t->child[0]->mean.v[i]+(1-w)*t->child[1]->mean.v[i];
    }
    for (int i=0; i<3; ++i)
        t->mean.v[i]=(1-border-tower)*bg.v[i]+tower*t->fill.v[i]+border*t->frame.v[i];
    t->complete=true;
    return t;
}

static inline double wrap(double x, double origin, double period)
{
    /* Subtract the tile offset, never the origin followed by its inverse.
     * With astronomical magnification x can be much smaller than ulp(origin). */
    return x-floor((x-origin)/period)*period;
}

static inline bool unresolved(const Tile *t, double pixel)
{
    return pixel > t->limit;
}

static bool integral(Box b)
{
    return b.l==floor(b.l) && b.b==floor(b.b) && b.r==floor(b.r) && b.t==floor(b.t);
}

/* When all edges land on integer coordinates, one byte per unit square
 * describes the exact shape covering its interior. Only build tables for
 * visible levels. Samples on the inclusive upper frame edges use the
 * ordinary geometry test. */
static void classify(Tile *t, double pixel, int depth)
{
    if (depth>5 || unresolved(t,pixel)) return;
    if (!t->classes && integral(t->cell) && integral(t->inside) &&
        t->xs<=128 && t->ys<=128 && t->split==floor(t->split)) {
        for (int i=0; i<t->count; ++i) if (!integral(t->front[i])) return;
        int w=(int)t->xs,h=(int)t->ys;
        uint8_t *a=malloc((size_t)w*h);
        if (!a) return;
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            double u=t->cell.l+x, v=t->cell.b+y;
            bool frame=u<t->inside.l || u>=t->inside.r || v<t->inside.b || v>=t->inside.t;
            a[y*w+x]=frame?0:2+((t->vertical?u:v)>=t->split);
        }
        for (int i=0; i<t->count; ++i) {
            Box b=t->front[i];
            for (int y=(int)(b.b-t->cell.b); y<(int)(b.t-t->cell.b); ++y)
                memset(a+y*w+(int)(b.l-t->cell.l),1,(size_t)(b.r-b.l));
        }
        t->classes=a; t->stride=w;
    }
    if (t->child[0]) for (int k=0; k<2; ++k)
        classify(t->child[k],pixel*t->child[k]->scale,depth+1);
}

static inline const Color *sample(const Tile *t, double x, double y, double pixel)
{
    for (;;) {
        if (unresolved(t,pixel)) return &t->mean;
        double u=wrap(x,t->cell.l,t->xs), v=wrap(y,t->cell.b,t->ys);
        Box b=t->inside;
        int half;
        if (t->classes && u>=t->cell.l && u<t->cell.r && v>=t->cell.b && v<t->cell.t &&
            u!=b.r && v!=b.t) {
            int col=(int)(floor(u)-t->cell.l), row=(int)(floor(v)-t->cell.b);
            int c=t->classes[row*t->stride+col];
            if (c<2) return c?&t->fill:&t->frame;
            half=c-2;
        } else {
            if (u<b.l || u>b.r || v<b.b || v>b.t) return &t->frame;
            for (int i=0; i<t->count; ++i) {
                b=t->front[i];
                if (v>=b.b && v<b.t && u>=b.l && u<b.r) return &t->fill;
            }
            half=(t->vertical?u:v)>=t->split;
        }
        if (!t->child[0]) return &t->solid;
        t=t->child[half];
        pixel*=t->scale;
        if (unresolved(t,pixel)) return &t->mean;
        gh_mat_apply(t->inverse,u,v,&x,&y);
    }
}

#ifdef GRID_SIMD
/* With subpixel children there are just four possible colors. Compute
 * four class indices together and preserve the original RGB sum order.
 * Guard the inclusive frame boundaries and any non-finite transforms. */
static inline bool final_grid(const Tile *t, gh_mat m, double x, double y, Color *sum)
{
    const Color *colors[]={&t->frame,&t->fill,&t->child[0]->mean,&t->child[1]->mean};
#ifdef __AVX2__
    __m256d j=_mm256_setr_pd(0,.25,.5,.75);
    __m256d a=_mm256_mul_pd(j,_mm256_set1_pd(m.c)), b=_mm256_mul_pd(j,_mm256_set1_pd(m.d));
    __m256d l=_mm256_set1_pd(t->cell.l), bot=_mm256_set1_pd(t->cell.b);
    __m256d w=_mm256_set1_pd(t->xs), h=_mm256_set1_pd(t->ys);
    __m256d iw=_mm256_set1_pd(1./t->xs), ih=_mm256_set1_pd(1./t->ys);
    __m256d r=_mm256_set1_pd(t->inside.r), top=_mm256_set1_pd(t->inside.t);
    __m256d zero=_mm256_setzero_pd();
    __m256d valid=_mm256_cmp_pd(zero,zero,_CMP_EQ_OQ);
    int pos[16];
    for (int i=0; i<4; ++i) {
        __m256d u=_mm256_add_pd(a,_mm256_set1_pd(x));
        __m256d v=_mm256_add_pd(b,_mm256_set1_pd(y));
        __m256d dx=_mm256_floor_pd(_mm256_mul_pd(_mm256_sub_pd(u,l),iw));
        __m256d dy=_mm256_floor_pd(_mm256_mul_pd(_mm256_sub_pd(v,bot),ih));
        u=_mm256_sub_pd(u,_mm256_mul_pd(dx,w));
        v=_mm256_sub_pd(v,_mm256_mul_pd(dy,h));
        valid=_mm256_and_pd(valid,_mm256_and_pd(_mm256_cmp_pd(u,r,_CMP_NEQ_OQ),
                                                _mm256_cmp_pd(v,top,_CMP_NEQ_OQ)));
        u=_mm256_sub_pd(_mm256_floor_pd(u),l);
        v=_mm256_sub_pd(_mm256_floor_pd(v),bot);
        valid=_mm256_and_pd(valid,_mm256_and_pd(_mm256_cmp_pd(u,w,_CMP_LT_OQ),
                                                _mm256_cmp_pd(v,h,_CMP_LT_OQ)));
        valid=_mm256_and_pd(valid,_mm256_cmp_pd(_mm256_min_pd(u,v),zero,_CMP_GE_OQ));
        _mm_storeu_si128((__m128i *)(pos+4*i),_mm256_cvttpd_epi32(_mm256_add_pd(u,_mm256_mul_pd(v,w))));
        x+=.25*m.a; y+=.25*m.b;
    }
    if (_mm256_movemask_pd(valid)!=15) return false;
#elif defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t l=vdupq_n_f64(t->cell.l), bot=vdupq_n_f64(t->cell.b);
    float64x2_t w=vdupq_n_f64(t->xs), h=vdupq_n_f64(t->ys);
    float64x2_t r=vdupq_n_f64(t->inside.r), top=vdupq_n_f64(t->inside.t);
    float64x2_t zero=vdupq_n_f64(0);
    uint64x2_t valid=vdupq_n_u64(UINT64_MAX);
    int32_t pos[16];
    for (int i=0; i<4; ++i) {
        for (int j=0; j<4; j+=2) {
            float64x2_t offset={j*.25,(j+1)*.25};
            float64x2_t u=vaddq_f64(vdupq_n_f64(x),vmulq_n_f64(offset,m.c));
            float64x2_t v=vaddq_f64(vdupq_n_f64(y),vmulq_n_f64(offset,m.d));
            float64x2_t dx=vrndmq_f64(vdivq_f64(vsubq_f64(u,l),w));
            float64x2_t dy=vrndmq_f64(vdivq_f64(vsubq_f64(v,bot),h));
            u=vsubq_f64(u,vmulq_f64(dx,w));
            v=vsubq_f64(v,vmulq_f64(dy,h));
            valid=vbicq_u64(valid,vorrq_u64(vceqq_f64(u,r),vceqq_f64(v,top)));
            u=vsubq_f64(vrndmq_f64(u),l);
            v=vsubq_f64(vrndmq_f64(v),bot);
            valid=vandq_u64(valid,vandq_u64(vcltq_f64(u,w),vcltq_f64(v,h)));
            valid=vandq_u64(valid,vcgeq_f64(vminq_f64(u,v),zero));
            vst1_s32(pos+4*i+j,vmovn_s64(vcvtq_s64_f64(vaddq_f64(u,vmulq_f64(v,w)))));
        }
        x+=.25*m.a; y+=.25*m.b;
    }
    if (!vminvq_u32(vreinterpretq_u32_u64(valid))) return false;
#endif
    for (int i=0; i<16; ++i) {
        const Color *c=colors[t->classes[pos[i]]];
        for (int k=0; k<3; ++k) sum->v[k]+=c->v[k];
    }
    return true;
}

/* Represent a period as a full turn of a 16-bit counter. Addition wraps
 * independently in each lane, so a single pair of vectors addresses the
 * entire footprint. Discard ambiguous samples near integer grid lines. */
typedef struct {
    gh_mat basis;
    const Tile *t;
    uint16_t du[16],dv[16];
    double kx,ky;
} Grid;

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline uint16x8_t mul_high_u16(uint16x8_t a, uint16x8_t b)
{
    uint32x4_t lo=vmull_u16(vget_low_u16(a),vget_low_u16(b));
    return vshrn_high_n_u32(vshrn_n_u32(lo,16),vmull_high_u16(a,b),16);
}
#endif

static inline bool packed_grid(Grid *g, const Tile *t, gh_mat m, double x, double y, Color *sum)
{
    if (g->t!=t || g->basis.a!=m.a || g->basis.b!=m.b ||
        g->basis.c!=m.c || g->basis.d!=m.d) {
        double kx=65536./t->xs, ky=65536./t->ys;
        if (fabs(t->cell.l)>1.e8 || fabs(t->cell.b)>1.e8) return false;
        if (!(fabs(m.a)+fabs(m.c)<t->xs*16 && fabs(m.b)+fabs(m.d)<t->ys*16)) return false;
        g->t=t; g->basis=m;
        g->kx=kx; g->ky=ky;
        for (int i=0; i<16; ++i) {
            g->du[i]=(int)nearbyint(((i>>2)*m.a+(i&3)*m.c)*.25*kx);
            g->dv[i]=(int)nearbyint(((i>>2)*m.b+(i&3)*m.d)*.25*ky);
        }
    }
    double ax=(x-t->cell.l)*g->kx, ay=(y-t->cell.b)*g->ky;
    if (!(fabs(ax)<2.e9 && fabs(ay)<2.e9)) return false;
    /* One rounding each for the origin and offset. Reserve two units
     * in normalized space, then scale to the larger grid dimension. */
    int margin=2*(t->stride>(int)t->ys?t->stride:(int)t->ys)+1;
    uint16_t pos[16];
#ifdef __AVX2__
    __m256i u=_mm256_add_epi16(_mm256_set1_epi16((int)nearbyint(ax)),
                              _mm256_loadu_si256((const __m256i *)g->du));
    __m256i v=_mm256_add_epi16(_mm256_set1_epi16((int)nearbyint(ay)),
                              _mm256_loadu_si256((const __m256i *)g->dv));
    __m256i w=_mm256_set1_epi16(t->stride), h=_mm256_set1_epi16((int)t->ys);
    __m256i ex=_mm256_abs_epi16(_mm256_mullo_epi16(u,w)), ey=_mm256_abs_epi16(_mm256_mullo_epi16(v,h));
    __m256i edge=_mm256_min_epu16(ex,ey);
    __m256i ambiguous=_mm256_subs_epu16(_mm256_set1_epi16(margin),edge);
    if (!_mm256_testz_si256(ambiguous,ambiguous)) return false;
    __m256i col=_mm256_mulhi_epu16(u,w), row=_mm256_mulhi_epu16(v,h);
    _mm256_storeu_si256((__m256i *)pos,_mm256_add_epi16(col,_mm256_mullo_epi16(row,w)));
#elif defined(__aarch64__) && defined(__ARM_NEON)
    uint16x8_t u0=vdupq_n_u16((uint16_t)(int)nearbyint(ax));
    uint16x8_t v0=vdupq_n_u16((uint16_t)(int)nearbyint(ay));
    uint16x8_t w=vdupq_n_u16(t->stride), h=vdupq_n_u16((int)t->ys);
    uint16x8_t edge=vdupq_n_u16(UINT16_MAX);
    for (int i=0; i<16; i+=8) {
        uint16x8_t u=vaddq_u16(u0,vld1q_u16(g->du+i));
        uint16x8_t v=vaddq_u16(v0,vld1q_u16(g->dv+i));
        uint16x8_t ex=vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(vmulq_u16(u,w))));
        uint16x8_t ey=vreinterpretq_u16_s16(vabsq_s16(vreinterpretq_s16_u16(vmulq_u16(v,h))));
        edge=vminq_u16(edge,vminq_u16(ex,ey));
        uint16x8_t col=mul_high_u16(u,w), row=mul_high_u16(v,h);
        vst1q_u16(pos+i,vmlaq_u16(col,row,w));
    }
    if (vminvq_u16(edge)<margin) return false;
#endif
    const Color *colors[]={&t->frame,&t->fill,&t->child[0]->mean,&t->child[1]->mean};
    for (int i=0; i<16; ++i) {
        const Color *c=colors[t->classes[pos[i]]];
        for (int k=0; k<3; ++k) sum->v[k]+=c->v[k];
    }
    return true;
}
#endif

typedef struct {
    Tile *root;
    gh_mat map;
    double pixel;
    int w, columns, rows, origin;
    const uint8_t *period_row;
#ifdef GRID_SIMD
    Grid *cache;
#endif
} Scene;

/* Descend once for the entire viewport while all corners are in one tile
 * and its bounding box is contained in one unobscured background region. */
static void reduce_zoom(Scene *s, int h)
{
    while (s->root->child[0] && !unresolved(s->root,s->pixel)) {
        Tile *t=s->root;
        gh_mat m=s->map;
        double x,y;
        gh_mat_apply(m,s->w*.5,h*.5,&x,&y);
        double dx=floor((x-t->cell.l)/t->xs)*t->xs;
        double dy=floor((y-t->cell.b)/t->ys)*t->ys;
        double ex=(fabs(m.a)*s->w+fabs(m.c)*h)*.5;
        double ey=(fabs(m.b)*s->w+fabs(m.d)*h)*.5;
        Box b={x-dx-ex,y-dy-ey,x-dx+ex,y-dy+ey};
        if (!contains(t->inside,b)) break;
        for (int i=0; i<t->count; ++i) if (!disjoint(t->front[i],b)) return;
        int k=(t->vertical?b.l:b.b)>=t->split;
        if (!k && (t->vertical?b.r:b.t)>=t->split) break;
        s->root=t->child[k];
        m.e-=dx; m.f-=dy;
        s->map=gh_mat_mul(m,s->root->inverse);
        s->pixel*=s->root->scale;
    }
}

/* Propagate the bounding box of the 4 x 4 sample grid through the
 * transforms. A wholly covered box has one answer for all 16 samples.
 * Subdivide only at a cell, fill or child boundary. */
/* Descend a horizontal span as long as all its samples follow the
 * same path. At a boundary, return the last common coordinate system. */
static inline const Color *descend(Scene *s, double *px, double *py, double radius)
{
    Tile *t=s->root;
    double x=*px,y=*py;
    gh_mat m=s->map;
    double pixel=s->pixel;
    for (;;) {
        if (unresolved(t,pixel)) return &t->mean;
#ifdef GRID_SIMD
        /* At this scale most footprints cross several texels. Skip the
         * scalar shape walk if both children already reduce to one color. */
        if (radius<.5 && t->classes && t->child[0] && pixel>=2 &&
            unresolved(t->child[0],pixel*t->child[0]->scale) &&
            unresolved(t->child[1],pixel*t->child[1]->scale)) break;
#endif
        double u=wrap(x,t->cell.l,t->xs), v=wrap(y,t->cell.b,t->ys);
        double ex=radius*fabs(m.a)+.375*fabs(m.c), ey=radius*fabs(m.b)+.375*fabs(m.d);
        Box grid={u-ex,v-ey,u+ex,v+ey};
        if (grid.l<t->cell.l || grid.r>=t->cell.r || grid.b<t->cell.b || grid.t>=t->cell.t) break;
        Box b=t->inside;
        if (grid.r<b.l || grid.l>b.r || grid.t<b.b || grid.b>b.t) return &t->frame;
        if (!contains(b,grid)) break;
        for (int i=0; i<t->count; ++i) {
            Box f=t->front[i];
            if (grid.t<f.b || grid.b>=f.t || grid.r<f.l || grid.l>=f.r) continue;
            if (grid.l>=f.l && grid.r<f.r && grid.b>=f.b && grid.t<f.t) return &t->fill;
            goto subdivide;
        }
        if (!t->child[0]) return &t->solid;
        int half=(t->vertical?grid.l:grid.b)>=t->split;
        if (!half && (t->vertical?grid.r:grid.t)>=t->split) break;
        t=t->child[half];
        pixel*=t->scale;
        gh_mat_apply(t->inverse,u,v,&x,&y);
        gh_mat a=t->inverse;
        m=(gh_mat){a.a*m.a+a.c*m.b,a.b*m.a+a.d*m.b,
                   a.a*m.c+a.c*m.d,a.b*m.c+a.d*m.d,0,0};
    }
subdivide:;
    s->root=t; s->map=m; s->pixel=pixel; *px=x; *py=y;
    return NULL;
}

static inline Color tile_pixel(const Scene *s, double x, double y)
{
    Scene sub=*s;
    const Color *color=descend(&sub,&x,&y,.375);
    if (color) return *color;
    const Tile *t=sub.root;
    gh_mat m=sub.map;
    double pixel=sub.pixel;
    Color sum={{0}};
    x-=.375*(m.a+m.c); y-=.375*(m.b+m.d);
#ifdef GRID_SIMD
    if (t->classes && t->child[0] && unresolved(t->child[0],pixel*t->child[0]->scale) &&
        unresolved(t->child[1],pixel*t->child[1]->scale) &&
        (packed_grid(s->cache,t,m,x,y,&sum) || final_grid(t,m,x,y,&sum))) {
        for (int c=0; c<3; ++c) sum.v[c]*=.0625;
        return sum;
    }
#endif
    for (int i=0; i<4; ++i) {
        for (int j=0; j<4; ++j) {
            const Color *c=sample(t,x+j*.25*m.c,y+j*.25*m.d,pixel);
            for (int k=0; k<3; ++k) sum.v[k]+=c->v[k];
        }
        x+=.25*m.a; y+=.25*m.b;
    }
    for (int c=0; c<3; ++c) sum.v[c]*=.0625;
    return sum;
}

static void tile_span(Scene *s, int j, int i, int end, uint8_t *out)
{
    if (s->pixel<=.25 && end>=16) {
        for (; i+8<=end; i+=8) {
            double x,y;
            gh_mat_apply(s->map,i+4,j+.5,&x,&y);
            Scene span=*s;
            const Color *uniform=descend(&span,&x,&y,3.875);
            if (uniform) {
                uint8_t rgb[3];
                for (int k=0; k<3; ++k) rgb[k]=(uint8_t)(uniform->v[k]*255+.5);
                for (int k=0; k<8; ++k) { memcpy(out,rgb,3); out+=3; }
            } else for (int q=0; q<8; ++q) {
                Color c=tile_pixel(&span,x+(q-3.5)*span.map.a,y+(q-3.5)*span.map.b);
                for (int k=0; k<3; ++k) *out++=(uint8_t)(c.v[k]*255+.5);
            }
        }
    }
    for (; i<end; ++i) {
        double x,y;
        gh_mat_apply(s->map,i+.5,j+.5,&x,&y);
        Color c=tile_pixel(s,x,y);
        for (int k=0; k<3; ++k) *out++=(uint8_t)(c.v[k]*255+.5);
    }
}

/* One task owns all rows with the same pattern phase. Reuse a complete
 * period only after rendering it in an actually visible span. */
static void pattern_span(Scene *s, int y, int x, int end, uint8_t *row)
{
    int n=s->columns;
    if (!s->period_row) {
        if (end-x<n) {
            tile_span(s,y,x,end,row+3*x);
            return;
        }
        tile_span(s,y,x,x+n,row+3*x);
        s->origin=x;
        s->period_row=row+3*x;
        x+=n;
    }
    int off=(x-s->origin)%n;
    if (off<0) off+=n;
    while (x<end) {
        int count=end-x<n-off ? end-x : n-off;
        memcpy(row+3*x,s->period_row+3*off,(size_t)count*3);
        x+=count;
        off=0;
    }
}

typedef struct {
    int x;
    uint16_t paint;
    uint8_t subrow;
    int8_t delta;
} Crossing;

static int compare_x(const void *a, const void *b)
{
    return ((const Crossing *)a)->x-((const Crossing *)b)->x;
}

typedef struct {
    const Drawing *d;
    Scene scene;
    int first, end, h;
    uint8_t *out;
    bool clear;
} Batch;

/* Sweep all four sample rows together. The first sample at or to the
 * right of an intersection changes winding. Use a half-open y interval
 * so shared vertices are counted once, including implicit closing edges. */
static int crossings(const Batch *b, int y, Crossing *hits)
{
    int count=0;
    for (int i=b->first; i<b->end; ++i) {
        const Paint *p=b->d->paint+i;
        for (int k=p->first; k<p->end; ++k) {
            Edge e=b->d->edge[k];
            Point a=e.a, z=e.b;
            int delta=1;
            if (a.y>z.y) { a=e.b; z=e.a; delta=-1; }
            if (y+.875<a.y || y+.125>=z.y || a.y==z.y) continue;
            double slope=(z.x-a.x)/(z.y-a.y);
            for (int j=0; j<4; ++j) {
                double v=y+.125+.25*j;
                if (v<a.y || v>=z.y) continue;
                double x=a.x+(v-a.y)*slope;
                if (x>=b->scene.w) continue;
                hits[count++]=(Crossing){x<=0 ? 0 : (int)ceil(4*x-.5), i, j, delta};
            }
        }
    }
    if (count>48) qsort(hits,count,sizeof(*hits),compare_x);
    else for (int i=1; i<count; ++i) {
        Crossing c=hits[i];
        int j=i;
        while (j && hits[j-1].x>c.x) { hits[j]=hits[j-1]; --j; }
        hits[j]=c;
    }
    return count;
}

/* Resolve painter's order at the sample level. Fully visible runs need
 * neither a per-pixel mask nor a visit to any obscured pattern levels. */
static void paint_run(const Batch *b, Scene *s, int winding[][4], uint8_t *row,
                      int y, int x, int end, Color *sum)
{
    const Paint *top[4]={0};
    for (int j=0; j<4; ++j) {
        for (int i=b->end-1; i>=b->first; --i) {
            const Paint *p=b->d->paint+i;
            int w=winding[i][j];
            if (p->parity ? w%2 : w) { top[j]=p; break; }
        }
    }
    bool same=top[0]==top[1] && top[0]==top[2] && top[0]==top[3];
    while (x<end) {
        int col=x/4;
        uint8_t *out=row+3*col;
        if (same && !(x%4) && end-x>=4) {
            int stop=end/4;
            const Paint *p=top[0];
            if (p && p->pattern) pattern_span(s,y,col,stop,row);
            else if (p) {
                uint8_t rgb[3];
                for (int c=0; c<3; ++c) rgb[c]=(uint8_t)(255*p->color.v[c]+.5);
                for (int i=col; i<stop; ++i) memcpy(row+3*i,rgb,3);
            }
            x=4*stop;
            continue;
        }
        for (int j=0; j<4; ++j) {
            const Paint *p=top[j];
            if (!p) {
                for (int c=0; c<3; ++c) sum->v[c]+=out[c]/255.;
                continue;
            }
            const Color *color=&p->color;
            if (p->pattern) {
                double u,v;
                gh_mat_apply(s->map,(x+.5)*.25,y+.125+.25*j,&u,&v);
                color=sample(s->root,u,v,s->pixel);
            }
            for (int c=0; c<3; ++c) sum->v[c]+=color->v[c];
        }
        if (!(++x%4)) {
            for (int c=0; c<3; ++c) out[c]=(uint8_t)(sum->v[c]*(255./16)+.5);
            *sum=(Color){{0}};
        }
    }
}

static void paint_row(int j, void *arg)
{
    const Batch *b=arg;
    Scene s=b->scene;
#ifdef GRID_SIMD
    Grid grid={0};
    s.cache=&grid;
#endif
    int edges=b->end>b->first ? b->d->paint[b->end-1].end-b->d->paint[b->first].first : 0;
    Crossing hits[4*edges+1];
    int winding[MAX_PAINTS][4];
    for (int y=j; y<b->h; y+=s.rows) {
        uint8_t *row=b->out+(size_t)y*s.w*3;
        if (b->clear) memset(row,255,(size_t)s.w*3);
        int n=crossings(b,y,hits);
        if (!n) continue;
        memset(winding+b->first,0,(b->end-b->first)*sizeof(*winding));
        Color sum={{0}};
        if (hits[0].x%4)
            paint_run(b,&s,winding,row,y,hits[0].x&~3,hits[0].x,&sum);
        for (int k=0; k<n;) {
            int x=hits[k].x;
            do {
                Crossing h=hits[k++];
                winding[h.paint][h.subrow]+=h.delta;
            } while (k<n && hits[k].x==x);
            int end=k<n ? hits[k].x : s.w*4;
            if (x<end) paint_run(b,&s,winding,row,y,x,end,&sum);
        }
    }
}

/* Opaque page description shared with the streaming image renderer. */
Drawing *gh_image_layers(gh_doc *doc, const gh_page_info *page, int w, int h,
                         gh_obj **image, gh_mat *ctm)
{
    Drawing *d=page_drawing(doc,page,w,h);
    if (!d) return NULL;
    bool ok=d->image!=NULL;
    for (int i=0; i<d->count; ++i) if (d->paint[i].pattern) ok=false;
    if (!ok) { free(d); return NULL; }
    *image=d->image;
    *ctm=d->image_ctm;
    return d;
}

void gh_paint_image_layers(gh_pool *pool, const Drawing *d, int w, int h, uint8_t *out, bool after)
{
    Batch b={.d=d,.scene={.w=w,.rows=h},.first=after?d->split:0,.end=after?d->count:d->split,
             .h=h,.out=out,.clear=!after};
    if (!after || b.first<b.end) gh_pool_run(pool,paint_row,&b,h);
}

static int period(double step, double length, int n)
{
    double p=length/fabs(step), r=round(p);
    return r>=1 && r<n && fabs(r-p)<1.e-12 ? (int)r : n;
}

int gh_try_babel(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (!doc || !page || !out || w<=0 || h<=0 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX ||
        !gh_dict_get(page->resources,"Pattern")) return 0;
    Drawing *d=page_drawing(doc,page,w,h);
    if (!d) return 0;
    gh_obj *pattern=NULL;
    for (int i=0; i<d->count; ++i) {
        gh_obj *p=d->paint[i].pattern;
        if (p && pattern && p!=pattern) { free(d); return 0; }
        if (p) pattern=p;
    }
    if (!pattern || d->image) { free(d); return 0; }
    Tree *tree=calloc(1,sizeof(*tree));
    if (!tree) { free(d); return -1; }
    tree->doc=doc;
    Tile *root=read_tile(tree,pattern,0);
    gh_mat inv;
    bool ok=root && gh_mat_inv(gh_page_to_device_mat(page,w,h),&inv);
    if (ok) {
        /* ISO 32000-1 8.7.2: /Matrix maps into the parent's initial user
         * space. The cm at fill time affects only the path above. */
        Scene scene={.root=root,.map=gh_mat_mul(inv,root->inverse),.w=w,.columns=w,.rows=h};
        scene.pixel=min_scale(scene.map);
        if (!(scene.pixel>0 && isfinite(scene.pixel) &&
              isfinite(scene.map.e) && isfinite(scene.map.f))) {
            free(tree);
            free(d);
            return 0;
        }
        reduce_zoom(&scene,h);
        if (!scene.map.b && !scene.map.c) {
            scene.columns=period(scene.map.a,scene.root->xs,w);
            scene.rows=period(scene.map.d,scene.root->ys,h);
        }
        classify(scene.root,scene.pixel,0);
        Batch b={.d=d,.scene=scene,.end=d->count,.h=h,.out=out,.clear=true};
        gh_pool_run(gh_doc_pool(doc),paint_row,&b,scene.rows);
    }
    for (int i=0; i<tree->used; ++i) free(tree->tiles[i].classes);
    free(tree);
    free(d);
    return ok;
}
