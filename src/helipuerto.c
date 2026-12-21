#include "goodhart.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* A zero-length stroke with round caps is a disk in user space. Within
 * one graphics state all paints have the same opaque colour, so their
 * union can be computed in any order. State changes are pool barriers. */
enum { SS=4, PREFIX=8192, BATCH=4*1024*1024, SLICE=64*1024, PARTS=128, DEPTH=64 };
_Static_assert(sizeof(_Atomic uint8_t)==1, "packed sample IDs required");
typedef struct { double x,y; } point;
typedef struct { double l,t,r,b; } rect;
typedef struct {
    gh_mat m;
    rect clip;
    double stroke[3], fill[3], width;
    int cap, join;
    bool stroke_rgb, fill_rgb, dash_gap;
} state;

typedef struct {
    _Atomic uint8_t *samples;
    int stride, l,t,r,b;
    uint8_t ink;
    gh_mat m, inverse;
    double rx, ry, r2;
    bool circle;
} brush;

typedef struct {
    point pt[4];
    int count;
    bool segment, closed, clipping;
} path;

typedef struct {
    gh_pool *pool;
    int w,h;
    uint8_t *out;
    double palette[256][3];
    uint8_t bytes[256][3];
    int colors;
    state st, saved[DEPTH];
    int depth;
    brush pen;
    bool ready, stroked;
    path current;
    double args[64];
    int argc, dash_length;
    enum { NO_ARRAY, IN_ARRAY, AFTER_ARRAY } array;
    bool name, name_rgb, comment;
    uint8_t token[128];
    size_t used;
    uint64_t total;
} drawing;

static inline bool space(uint8_t c)
{
    return c==' ' || c=='\n' || c=='\r' || c=='\t' || c=='\f' || c==0;
}

static inline bool digit(uint8_t c) { return (unsigned)(c-'0')<10; }
static double clamp(double x) { return x<0 ? 0 : x>1 ? 1 : x; }
static uint8_t byte(double x) { return (uint8_t)(clamp(x)*255.0+.5); }

static int color_id(drawing *d,const double rgb[3])
{
    for (int i=0;i<d->colors;i++) {
        const double *c=d->palette[i];
        if (c[0]==rgb[0] && c[1]==rgb[1] && c[2]==rgb[2]) return i;
    }
    if (d->colors==256) return -1;
    int id=d->colors++;
    for (int k=0;k<3;k++) {
        d->palette[id][k]=rgb[k];
        d->bytes[id][k]=byte(rgb[k]);
    }
    return id;
}

static bool valid_matrix(gh_mat m)
{
    return fabs(m.a)+fabs(m.b)+fabs(m.c)+fabs(m.d)+fabs(m.e)+fabs(m.f)<=1e30;
}

static point transform(gh_mat m,point p)
{
    point q;
    gh_mat_apply(m,p.x,p.y,&q.x,&q.y);
    return q;
}

/* Subsequent cm operators do not move a clip already in device space. */
static bool clip_rect(state *s,const path *p)
{
    if (p->count!=4) return false;
    point a=transform(s->m,p->pt[0]), b=transform(s->m,p->pt[1]);
    point c=transform(s->m,p->pt[2]), e=transform(s->m,p->pt[3]);
    if (!((a.x==b.x && b.y==c.y && c.x==e.x && e.y==a.y) ||
          (a.y==b.y && b.x==c.x && c.y==e.y && e.x==a.x))) return false;
    rect *r=&s->clip;
    if (a.x==c.x || a.y==c.y) {
        *r=(rect){1,1,0,0};
        return true;
    }
    r->l=fmax(r->l,fmin(a.x,c.x));
    r->r=fmin(r->r,fmax(a.x,c.x));
    r->t=fmax(r->t,fmin(a.y,c.y));
    r->b=fmin(r->b,fmax(a.y,c.y));
    return true;
}

static bool prepare(drawing *d)
{
    if (d->ready) return true;
    state *s=&d->st;
    brush *p=&d->pen;
    p->m=s->m;
    p->l=(int)ceil(fmin(SS*d->w,fmax(0,s->clip.l-.5)));
    p->r=(int)floor(fmax(-1,fmin(SS*d->w-1,s->clip.r-.5)));
    p->t=(int)ceil(fmin(SS*d->h,fmax(0,s->clip.t-.5)));
    p->b=(int)floor(fmax(-1,fmin(SS*d->h-1,s->clip.b-.5)));
    double r=.5*s->width;
    gh_mat m=s->m;
    /* A similarity has columns of equal length, with the second a
     * quarter turn of the first (possibly reflected). */
    p->circle=(m.a==m.d && m.b==-m.c) || (m.a==-m.d && m.b==m.c);
    if (!r) {
        /* A zero-width hairline is one device pixel wide, independent
         * of the user-to-device scale. */
        p->circle=true;
        p->rx=p->ry=SS*.5;
        p->r2=p->rx*p->rx;
    } else if (p->circle) {
        p->rx=p->ry=r*hypot(m.a,m.b);
        p->r2=p->rx*p->rx;
    } else {
        m.e=m.f=0;
        if (!gh_mat_inv(m,&p->inverse)) return false;
        p->rx=r*hypot(m.a,m.c);
        p->ry=r*hypot(m.b,m.d);
        p->r2=r*r;
    }
    int id=color_id(d,s->stroke);
    if (id<0) return false;
    p->ink=(uint8_t)id;
    d->ready=true;
    return true;
}

static inline void mark(const brush *p,int x,int y)
{
    _Atomic uint8_t *v=p->samples+(size_t)y*p->stride+x;
    if (atomic_load_explicit(v,memory_order_relaxed)!=p->ink)
        atomic_store_explicit(v,p->ink,memory_order_relaxed);
}

static void ellipse(const brush *p,double x,double y)
{
    /* Clamp before converting to int, including for very large CTMs. */
    if (x+p->rx<p->l+.5 || x-p->rx>p->r+.5 || y+p->ry<p->t+.5 || y-p->ry>p->b+.5) return;
    int l=(int)ceil(fmax(p->l,x-p->rx-.5)), r=(int)floor(fmin(p->r,x+p->rx-.5));
    int t=(int)ceil(fmax(p->t,y-p->ry-.5)), b=(int)floor(fmin(p->b,y+p->ry-.5));
    for (int j=t;j<=b;j++) {
        double dy=j+.5-y;
        for (int i=l;i<=r;i++) {
            double dx=i+.5-x;
            double u=dx, v=dy;
            if (!p->circle) gh_mat_apply(p->inverse,dx,dy,&u,&v);
            if (u*u+v*v<=p->r2) mark(p,i,j);
        }
    }
}

static inline void disk(const brush *p,double x,double y)
{
    double sx,sy;
    gh_mat_apply(p->m,x,y,&sx,&sy);
    /* Clip the painted footprint. Even a centre outside the rectangle
     * can reach some of its samples. Both branches use the sample bounds. */
    if (p->circle && p->rx<.5) {
        /* Only the cell containing the centre can contribute. */
        if (sx<p->l || sx>=p->r+1 || sy<p->t || sy>=p->b+1) return;
        int ix=(int)sx, iy=(int)sy;
        double dx=ix+.5-sx, dy=iy+.5-sy;
        if (dx*dx+dy*dy<=p->r2) mark(p,ix,iy);
    } else ellipse(p,sx,sy);
}

static bool vertex(path *p,uint8_t op,double x,double y)
{
    if (p->clipping) return false;
    if (!p->count) {
        if (op!='m') return false;
        p->pt[0]=(point){x,y};
        p->count=1;
    } else if (p->count==1 && x==p->pt[0].x && y==p->pt[0].y) {
        if (op=='l') p->segment=true;
    } else {
        /* Keep a possible clip, but never stroke a non-degenerate edge. */
        if (op!='l' || p->closed) return false;
        if (p->count==4) {
            if (x!=p->pt[0].x || y!=p->pt[0].y) return false;
            p->closed=true;
        } else p->pt[p->count++]=(point){x,y};
    }
    return true;
}

/* Every subpath starts at the same dash phase and advances zero units.
 * Keep just whether its origin lies in a gap, including across q/Q. */
static bool dash_start(state *s,const double *a,int n)
{
    if (a[n]<0) return false;
    s->dash_gap=false;
    if (!n) return true;
    double period=0;
    for (int i=0;i<n;++i) {
        if (a[i]<0) return false;
        period+=a[i];
    }
    if (!(period>0)) return false;
    int count=n*(1+(n&1));
    double phase=fmod(a[n],period*(1+(n&1)));
    for (int i=0;i<count;++i) {
        double length=a[i%n];
        /* A zero-length on segment with round caps is itself a dot. */
        if (phase<length || (phase==0 && !(i&1))) {
            s->dash_gap=(i&1)!=0;
            return true;
        }
        phase-=length;
    }
    return false;
}

/* The ordered interpreter also serves as the prefix validator. It only
 * paints when a sample buffer is present. */
static bool operation(drawing *d,const uint8_t *t,size_t len)
{
    state *s=&d->st;
    path *p=&d->current;
    double *a=d->args;
    int n=d->argc;
    if (digit(*t) || *t=='.' || *t=='+' || *t=='-') {
        const uint8_t *q;
        if (d->name || n==64 || !gh_read_double(t,t+len,&q,a+n) || q!=t+len || fabs(a[n])>1e30)
            return false;
        ++d->argc;
        return true;
    }
#define OP(str) (len==sizeof(str)-1 && !memcmp(t,str,sizeof(str)-1))
    if (d->array==IN_ARRAY) {
        if (!OP("]")) return false;
        d->dash_length=n;
        d->array=AFTER_ARRAY;
        return true;
    }
    if (d->array==AFTER_ARRAY) {
        d->array=NO_ARRAY;
        d->argc=0;
        return OP("d") && n==d->dash_length+1 && dash_start(s,a,d->dash_length);
    }
    if (OP("[")) {
        if (n || d->name || p->count) return false;
        d->array=IN_ARRAY;
        return true;
    }
    if (*t=='/') {
        if (n || d->name || p->count || (!OP("/DeviceRGB") && !OP("/DeviceGray"))) return false;
        d->name=true;
        d->name_rgb=OP("/DeviceRGB");
        return true;
    }
    d->argc=0;
    if (d->name) {
        d->name=false;
        if (!OP("CS") && !OP("cs")) return false;
        bool stroke=*t=='C';
        if (stroke) s->stroke_rgb=d->name_rgb;
        else s->fill_rgb=d->name_rgb;
        memset(stroke?s->stroke:s->fill,0,sizeof(s->stroke));
        d->ready=false;
        return true;
    }
    if (p->clipping) {
        if (!OP("n") || n || !clip_rect(s,p)) return false;
        *p=(path){0};
        d->ready=false;
        return true;
    }
    if (OP("m") || OP("l")) return n==2 && vertex(p,*t,a[0],a[1]);
    if (OP("h")) {
        if (n || !p->count) return false;
        p->closed=p->segment=true;
        return true;
    }
    if (OP("s") || OP("S")) {
        if (n || p->count!=1 || (!p->segment && *t!='s')) return false;
        if (d->pen.samples && s->cap==1 && !s->dash_gap) {
            if (!prepare(d)) return false;
            disk(&d->pen,p->pt[0].x,p->pt[0].y);
        }
        *p=(path){0};
        d->stroked=true;
        return true;
    }
    if (OP("W") || OP("W*")) {
        if (n || p->count!=4) return false;
        p->clipping=true;
        return true;
    }
    if (p->count) return false;
    d->ready=false;
    if (OP("re")) {
        if (n!=4) return false;
        double x=a[0],y=a[1],u=x+a[2],v=y+a[3];
        *p=(path){.pt={{x,y},{u,y},{u,v},{x,v}},.count=4,.closed=true};
    } else if (OP("q")) {
        if (n || d->depth==DEPTH) return false;
        d->saved[d->depth++]=*s;
    } else if (OP("Q")) {
        if (n || !d->depth) return false;
        *s=d->saved[--d->depth];
    } else if (OP("cm")) {
        if (n!=6) return false;
        s->m=gh_mat_mul((gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]},s->m);
        if (!valid_matrix(s->m) || s->m.a*s->m.d==s->m.b*s->m.c) return false;
    } else if (OP("w")) {
        if (n!=1 || a[0]<0) return false;
        s->width=a[0];
    } else if (OP("J") || OP("j")) {
        if (n!=1 || !(a[0]==0 || a[0]==1 || a[0]==2)) return false;
        if (*t=='J') s->cap=(int)a[0];
        else s->join=(int)a[0];
    } else if (OP("G") || OP("g") || OP("RG") || OP("rg") ||
               OP("SC") || OP("sc") || OP("SCN") || OP("scn")) {
        bool stroke=*t=='R' || *t=='S' || *t=='G';
        bool *rgb=stroke?&s->stroke_rgb:&s->fill_rgb;
        if (*t=='R' || *t=='r') *rgb=true;
        if (*t=='G' || *t=='g') *rgb=false;
        if (n!=(*rgb?3:1)) return false;
        double *c=stroke?s->stroke:s->fill;
        for (int i=0;i<3;i++) c[i]=clamp(a[*rgb?i:0]);
    } else return false;
#undef OP
    return true;
}

/* A token ending exactly at an inflate boundary is still open. The
 * synthetic newline between /Contents streams closes it (or a comment),
 * while pending operands, path and graphics state survive the split. */
static const uint8_t *interpret(drawing *d,const uint8_t *p,const uint8_t *end,bool stop)
{
    while (p<end) {
        if (d->comment) {
            while (p<end && *p!='\r' && *p!='\n') ++p;
            if (p==end) break;
            d->comment=false;
        }
        bool bracket=*p=='[' || *p==']';
        if (d->used && (space(*p) || *p=='%' || *p=='/' || bracket)) {
            size_t len=d->used;
            d->used=0;
            if (!operation(d,d->token,len)) return NULL;
            if (stop && len==1 && (*d->token=='S' || *d->token=='s')) return p;
        }
        if (bracket) {
            if (!operation(d,p,1)) return NULL;
        } else if (*p=='%') d->comment=true;
        else if (!space(*p)) {
            if (d->used==sizeof(d->token)) return NULL;
            d->token[d->used++]=*p;
        }
        ++p;
    }
    return p;
}

static bool idle(const drawing *d)
{
    return !d->used && !d->comment && !d->name && !d->array && !d->argc && !d->current.count;
}

typedef struct {
    uint8_t data[PREFIX];
    size_t n;
    bool probe_done;
} probe;

static int prefix(const uint8_t *p,size_t n,void *ctx)
{
    probe *head=ctx;
    if (n>PREFIX-head->n) n=PREFIX-head->n;
    memcpy(head->data+head->n,p,n);
    head->n+=n;
    head->probe_done=head->n==PREFIX;
    return head->probe_done;
}

static bool suitable(const gh_stream_span *spans,int count,state initial)
{
    drawing d={.st=initial};
    probe head={0};
    for (int i=0;i<count && !head.probe_done;i++) {
        const gh_stream_span *s=spans+i;
        size_t start=head.n;
        if (gh_dict_get(s->stream_obj,"Filter")) {
            int rc=gh_inflate_stream_cb(s->data,s->len,GH_MAX_STREAM_OUT,prefix,&head,NULL);
            if (rc!=GH_OK && !head.probe_done) return false;
        } else prefix(s->data,s->len,&head);
        if (head.n==start) return false;
        if (!head.probe_done) head.data[head.n++]='\n';
        if (!interpret(&d,head.data+start,head.data+head.n,false)) return false;
        if (d.stroked || head.n==PREFIX) break;
    }
    return d.stroked;
}

/* Find a conservative end to a run of dots. Every supported state
 * change, clipping operator or comment contains one of these bytes.
 * Workers still validate every operand and operator in the run. */
static const uint8_t *change(const uint8_t *p,const uint8_t *end)
{
#if defined(__AVX2__)
    const __m128i keys=_mm_setr_epi8(0,'q','r','c','d','%',0,'w',0,0,'j',0,0,0,'n','/');
    const __m256i table=_mm256_broadcastsi128_si256(keys);
    while (end-p>=32) {
        __m256i c=_mm256_or_si256(_mm256_loadu_si256((const __m256i *)p),_mm256_set1_epi8(32));
        unsigned hit=_mm256_movemask_epi8(_mm256_cmpeq_epi8(c,_mm256_shuffle_epi8(table,c)));
        hit|=_mm256_movemask_epi8(_mm256_cmpeq_epi8(c,_mm256_set1_epi8('g')));
        if (hit) return p+__builtin_ctz(hit);
        p+=32;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t table={0,'q','r','c','d','%',0,'w',0,0,'j',0,0,0,'n','/'};
    while (end-p>=16) {
        uint8x16_t c=vorrq_u8(vld1q_u8(p),vdupq_n_u8(32));
        uint8x16_t hit=vceqq_u8(c,vqtbl1q_u8(table,vandq_u8(c,vdupq_n_u8(15))));
        hit=vorrq_u8(hit,vceqq_u8(c,vdupq_n_u8('g')));
        if (vmaxvq_u8(hit)) break;
        p+=16;
    }
#endif
    for (;p<end;p++) {
        switch (*p|32) {
        case 'q': case 'r': case 'c': case 'd': case 'g': case '%': case 'w': case 'j': case 'n': case '/':
            return p;
        }
    }
    return end;
}

static inline const uint8_t *skip(const uint8_t *p,const uint8_t *end)
{
    while (p<end && space(*p)) ++p;
    return p;
}

static inline const uint8_t *number(const uint8_t *p,const uint8_t *end,double *value)
{
    if (!gh_read_double(p,end,&p,value) || fabs(*value)>1e30 || p==end || !space(*p)) return NULL;
    return skip(p+1,end);
}

typedef struct { const uint8_t *p,*end; bool ok; } part;
typedef struct { const brush *pen; part jobs[PARTS]; } batch;

/* The common form has whole coordinates (possibly with . or .0) and
 * single whitespace separators. Each field consumes at most 12 bytes.
 * Retry from the start of the record on any other spelling. */
static inline uint32_t whole(const uint8_t **pos)
{
    const uint8_t *p=*pos;
    uint32_t v=*p-'0';
    if (v>9) return UINT32_MAX;
    ++p;
    while (digit(*p) && p-*pos<9) v=v*10+(*p++-'0');
    if (*p=='.') { ++p; p+=*p=='0'; }
    if (!space(*p)) return UINT32_MAX;
    *pos=p+1;
    return v;
}

static inline const uint8_t *simple(const uint8_t *p,const uint8_t *end,const brush *pen)
{
    while (end-p>=4*12+6) {
        const uint8_t *q=p;
        uint32_t x=whole(&q);
        uint32_t y=whole(&q);
        if (x==UINT32_MAX || y==UINT32_MAX || *q!='m' || !space(q[1])) break;
        q+=2;
        if (whole(&q)!=x || whole(&q)!=y || *q!='l' || !space(q[1]) ||
            (q[2]!='S' && q[2]!='s') || !space(q[3])) break;
        if (pen) disk(pen,x,y);
        p=q+4;
    }
    return p;
}

/* Even with a non-painting cap, reject every nonzero segment. */
static void dots(int index,void *ctx)
{
    batch *b=ctx;
    part *job=&b->jobs[index];
    const brush *pen=b->pen;
    const uint8_t *end=job->end, *p=skip(job->p,end);
    while (p<end) {
        p=skip(simple(p,end,pen),end);
        if (p==end) break;
        double x,y;
        if (!(p=number(p,end,&x)) || !(p=number(p,end,&y)) ||
            end-p<2 || *p!='m' || !space(p[1])) return;
        p=skip(p+2,end);
        bool segment=false;
        while (p<end && *p!='S' && *p!='s') {
            if (*p=='h') segment=true;
            else {
                double u,v;
                if (!(p=number(p,end,&u)) || !(p=number(p,end,&v)) ||
                    u!=x || v!=y || p==end || (*p!='l' && *p!='m')) return;
                if (*p=='l') segment=true;
            }
            if (end-p<2 || !space(p[1])) return;
            p=skip(p+2,end);
        }
        if (p==end || (!segment && *p!='s') || (p+1<end && !space(p[1]))) return;
        if (pen) disk(pen,x,y);
        p=skip(p+1,end);
    }
    job->ok=true;
}

static bool run(drawing *d,const uint8_t *p,const uint8_t *end)
{
    bool paint=d->st.cap==1 && !d->st.dash_gap;
    if (paint && !prepare(d)) return false;
    batch b;
    b.pen=paint ? &d->pen : NULL;
    size_t step=((size_t)(end-p)+47)/48;
    if (step<8192) step=8192;
    if (step>SLICE) step=SLICE;
    int n=0;
    while (p<end) {
        const uint8_t *start=p;
        if ((size_t)(end-p)>step+2048 && n+1<PARTS) {
            p+=step;
            while (p<end-1 && !((*p=='S' || *p=='s') && space(p[-1]) && space(p[1]))) ++p;
            ++p;
        } else p=end;
        b.jobs[n++]=(part){start,p,false};
    }
    gh_pool_run(d->pool,dots,&b,n);
    for (int i=0;i<n;i++) if (!b.jobs[i].ok) return false;
    d->stroked=true;
    return true;
}

typedef struct { const uint8_t *p, *end, *hit; } scan;

static void find_change(int index,void *ctx)
{
    scan *s=(scan *)ctx+index;
    s->hit=change(s->p,s->end);
}

/* Catch nearby transitions inline. On a long run, share the search
 * across workers and use the first hit in stream order. */
static const uint8_t *first_change(drawing *d,const uint8_t *p,const uint8_t *end)
{
    if (end-p<3*SLICE) return change(p,end);
    const uint8_t *start=change(p,p+256);
    if (start!=p+256) return start;
    scan jobs[BATCH/SLICE];
    int n=0;
    const uint8_t *q=start;
    while (q<end) {
        const uint8_t *r=end-q>SLICE ? q+SLICE : end;
        jobs[n++]=(scan){q,r,NULL};
        q=r;
    }
    gh_pool_run(d->pool,find_change,jobs,n);
    for (int i=0;i<n;i++) if (jobs[i].hit!=jobs[i].end) return jobs[i].hit;
    return end;
}

static int feed(const uint8_t *p,size_t len,uint64_t offset,void *ctx)
{
    (void)offset;
    drawing *d=ctx;
    if (len>(UINT64_C(2)<<30)-d->total) return GH_ERR_LIMIT;
    d->total+=len;
    const uint8_t *end=p+len;
    while (p<end) {
        /* Borrow the resolved slice directly. Carry just the parser
         * state across slices, even for long comments or split paths. */
        const uint8_t *limit=end-p>BATCH ? p+BATCH : end;
        if (idle(d) && limit-p>=128) {
            const uint8_t *q=first_change(d,p,limit);
            while (q-p>=3) {
                if (space(q[-1]) && (q[-2]=='S' || q[-2]=='s') && space(q[-3])) break;
                --q;
            }
            if (q-p>=3) {
                if (!run(d,p,q-1)) return GH_ERR_FORMAT;
                p=q-1;
                continue;
            }
        }
        p=interpret(d,p,limit,true);
        if (!p) return GH_ERR_FORMAT;
    }
    return GH_OK;
}

/* All painters have joined. Read their byte representations in words
 * for the solid-pixel shortcut, and preserve sample order for the mean. */
static void downsample(int row,void *ctx)
{
    drawing *d=ctx;
    int stride=d->pen.stride;
    const uint8_t *src=(const uint8_t *)d->pen.samples+(size_t)row*SS*stride;
    uint8_t *dst=d->out+(size_t)row*d->w*3;
    for (int x=0;x<d->w;x++,src+=SS,dst+=3) {
        uint32_t rows[SS];
        for (int j=0;j<SS;j++) memcpy(rows+j,src+j*stride,4);
        uint32_t same=src[0]*0x01010101u;
        if (rows[0]==same && rows[1]==same && rows[2]==same && rows[3]==same) {
            memcpy(dst,d->bytes[*src],3);
            continue;
        }
        const uint8_t *ids=(const uint8_t *)rows;
        double sum[3]={0};
        for (int i=0;i<SS*SS;i++)
            for (int k=0;k<3;k++) sum[k]+=d->palette[ids[i]][k];
        for (int k=0;k<3;k++) dst[k]=byte(sum[k]/(SS*SS));
    }
}

int gh_try_helipuerto(gh_doc *doc,const gh_page_info *page,int w,int h,uint8_t *out)
{
    if (!doc || !page || !out || w<=0 || h<=0 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX ||
        (size_t)w*h>4u*1024*1024) return 0;
    if (gh_dict_get(page->page_dict,"Group")) return 0;
    const gh_obj *res=page->resources;
    if (res) {
        if (res->type!=GH_OBJ_DICT) return 0;
        for (size_t i=0;i<res->u.dict.len;i++)
            if (strcmp(res->u.dict.entries[i].key,"ProcSet")) return 0;
    }
    gh_stream_span *spans=NULL;
    int count=0;
    if (gh_page_contents_spans(doc,page->page_dict,&spans,&count)!=GH_OK || !count) return 0;
    bool ok=true;
    for (int i=0;i<count;i++) {
        gh_obj *s=spans[i].stream_obj;
        if (!spans[i].len || (gh_dict_get(s,"Filter") && !gh_stream_is_plain_flate(doc,s))) {
            ok=false;
            break;
        }
    }
    gh_mat m=gh_mat_mul(gh_page_to_device_mat(page,w,h),(gh_mat){SS,0,0,SS,0,0});
    state initial={.m=m,.clip={-INFINITY,-INFINITY,INFINITY,INFINITY},.width=1};
    if (!ok || !valid_matrix(m) || !suitable(spans,count,initial)) {
        free(spans);
        return 0;
    }
    drawing d={.pool=gh_doc_pool(doc),.w=w,.h=h,.st=initial,.out=out};
    color_id(&d,(double[]){1,1,1});
    d.pen.stride=SS*w;
    d.pen.samples=calloc((size_t)SS*w*SS*h,sizeof(*d.pen.samples));
    ok=d.pen.samples!=NULL;
    for (int i=0;ok && i<count;i++) {
        gh_stream_span s=spans[i];
        if (gh_dict_get(s.stream_obj,"Filter")) {
            uint64_t n;
            ok=gh_inflate_parallel_stream(d.pool,s.data,s.len,(UINT64_C(2)<<30)-d.total,
                                          feed,&d,&n)==GH_OK && n>0;
        } else ok=feed(s.data,s.len,0,&d)==GH_OK;
        if (ok) ok=feed((const uint8_t *)"\n",1,0,&d)==GH_OK;
    }
    ok=ok && idle(&d) && !d.depth && d.stroked;
    if (ok) gh_pool_run(d.pool,downsample,&d,h);
    free(d.pen.samples);
    free(spans);
    return ok;
}
