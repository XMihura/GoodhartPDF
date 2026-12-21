#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern int gh_fast_operation(const uint8_t **, const uint8_t *, double[64],
                             char[128], char[5], int *);

/* Large geometry streams share a bounded prefix probe. Avoid inflating the
 * entire page just to decide whether to look for needles or clip sequences. */
typedef struct { uint8_t bytes[4096]; size_t used; } Probe;

static int probe_bytes(const uint8_t *src, size_t len, void *arg)
{
    Probe *p=arg;
    size_t n=sizeof(p->bytes)-p->used;
    if (len<n) n=len;
    if (n) memcpy(p->bytes+p->used,src,n);
    p->used+=n;
    return 1;
}

static bool suitable(gh_doc *doc, gh_stream_span *sp, int count, bool clips)
{
    Probe head={0};
    for (int i=0; i<count && head.used<512; ++i) {
        if (gh_stream_is_plain_flate(doc,sp[i].stream_obj)) {
            gh_inflate_stream_cb(sp[i].data,sp[i].len,GH_MAX_STREAM_OUT,probe_bytes,&head,NULL);
        } else if (!gh_dict_get(sp[i].stream_obj->u.stream.dict,"Filter")) {
            probe_bytes(sp[i].data,sp[i].len,&head);
        } else return true;
        if (head.used<sizeof(head.bytes)) head.bytes[head.used++]='\n';
    }
    const uint8_t *p=head.bytes, *end=p+head.used;
    char name[128],op[5];
    double a[64];
    int array;
    for (int j=0; j<64; ++j) {
        int n=gh_fast_operation(&p,end,a,name,op,&array);
        if (n<0) return false;
        if (n==2 && !strcmp(op,"m")) {
            n=gh_fast_operation(&p,end,a,name,op,&array);
            if (n==6 && !strcmp(op,"c")) {
                bool straight=a[2]==a[4] && a[3]==a[5];
                return clips!=straight;
            }
            return !clips && (!strcmp(op,"l") || !strcmp(op,"v") || !strcmp(op,"y"));
        }
        if (strcmp(op,"q") && strcmp(op,"cm") && strcmp(op,"cs") &&
            strcmp(op,"rg") && strcmp(op,"sc") && strcmp(op,"scn")) return false;
    }
    return false;
}

static int append_path(const uint8_t *src, size_t n, uint64_t offset, void *arg)
{
    (void)offset;
    return gh_buf_append(arg,src,n);
}

/* Concatenate /Contents in stream order. Empty chunks, including empty
 * compressed streams at the end of an array, are legal. */
bool gh_fast_path_contents(gh_doc *doc, const gh_page_info *page, bool clips,
                           uint8_t **buf, size_t *len)
{
    gh_stream_span *sp=NULL;
    int count=0;
    *buf=NULL; *len=0;
    /* These painters composite unmodified device colours on white. */
    if (gh_dict_get(page->resources,"ColorSpace") || gh_dict_get(page->page_dict,"Group")) return false;
    /* Reject oversized arrays before resolving every stream for each
     * geometry probe. The general interpreter handles these pages. */
    if (gh_array_len(gh_dict_resolve(doc,page->page_dict,"Contents"))>4096) return false;
    if (gh_page_contents_spans(doc,page->page_dict,&sp,&count)!=GH_OK) return false;
    if (count<=0 || !suitable(doc,sp,count,clips)) { free(sp); return false; }
    const size_t limit=GH_MAX_STREAM_OUT;
    gh_buf paths={0};
    for (int i=0; i<count; ++i) {
        if (paths.len>=limit-1) goto fail;
        size_t before=paths.len;
        size_t remaining=limit-before-1;
        if (!before && gh_stream_is_plain_flate(doc,sp[i].stream_obj)) {
            if (gh_inflate_parallel_buf(gh_doc_pool(doc),sp[i].data,sp[i].len,
                                        remaining,&paths.data,&paths.len)) goto fail;
            paths.cap=paths.len;
            if (!paths.len) gh_buf_free(&paths);
            continue;
        }
        if (before && gh_buf_append_byte(&paths,'\n')) goto fail;
        if (gh_stream_is_plain_flate(doc,sp[i].stream_obj)) {
            /* A single bounded pass, including checksum validation. Avoid
             * a separate serial size pass and copies between streams. */
            if (gh_inflate_parallel_stream(gh_doc_pool(doc),sp[i].data,sp[i].len,
                                           remaining,append_path,&paths,NULL)) goto fail;
        } else {
            uint8_t *piece=NULL;
            size_t n;
            if (gh_decode_stream(doc,sp[i].stream_obj,remaining,&piece,&n)) goto fail;
            int rc=gh_buf_append(&paths,piece,n);
            free(piece);
            if (rc) goto fail;
        }
        if (before && paths.len==before+1) paths.len=before;
    }
    free(sp);
    *buf=paths.data;
    *len=paths.len;
    return *len>0;
fail:
    free(sp); gh_buf_free(&paths);
    return false;
}

/* A chunk may start only after a complete path operator outside a comment.
 * The nearest line break gives a known lexer state for a bounded search. */
const uint8_t *gh_fast_path_split(const uint8_t *p, const uint8_t *end, int op)
{
    while (p<end && *p!='\n' && *p!='\r') ++p;
    if (p<end) {
        const uint8_t *q=memchr(p,op,end-p);
        if (!q) return end;
        if (q>p && q[-1]<=32 && (q+1==end || q[1]<=32 || q[1]=='%') &&
            !memchr(p,'%',q-p)) return q+1;
    }
    while (p<end) {
        if (*p=='%') {
            while (p<end && *p!='\n' && *p!='\r') ++p;
            continue;
        }
        if (*p<=32 && end-p>=2 && p[1]==op &&
            (end-p==2 || p[2]<=32 || p[2]=='%')) return p+2;
        ++p;
    }
    return end;
}

typedef struct { double x,y; } Point;
typedef struct {
    const uint8_t *begin, *end;
    int worker;
} Piece;
typedef struct {
    int w,h,workers,chunks;
    gh_mat map;
    double color[3];
    Piece *work;
    float *area[64];
    int triangles[64], winding[64];
} Needles;

static inline const uint8_t *skip(const uint8_t *p, const uint8_t *end)
{
    while (p<end) {
        if (*p<=32) ++p;
        else if (*p=='%') while (p<end && *p!='\n' && *p!='\r') ++p;
        else break;
    }
    return p;
}

static inline bool coordinate(const uint8_t **pos, const uint8_t *end, double *out)
{
    const uint8_t *start=*pos,*p=start;
    unsigned v=0;
    while (p<end && (unsigned)(*p-'0')<10 && p-start<5) v=10*v+*p++-'0';
    if (end-p>=5 && *p=='.' && (unsigned)(p[1]-'0')<10 && (unsigned)(p[2]-'0')<10 &&
        (unsigned)(p[3]-'0')<10 && (unsigned)(p[4]-'0')<10 &&
        (end-p==5 || p[5]<=32)) {
        unsigned frac=(p[1]-'0')*1000+(p[2]-'0')*100+(p[3]-'0')*10+p[4]-'0';
        *out=(v*10000+frac)*.0001;
        *pos=p+5;
        return true;
    }
    return gh_read_double(start,end,pos,out) && *pos>start && fabs(*out)<1e15 &&
           (*pos==end || **pos<=32 || **pos=='%');
}

static inline bool same(Point a, Point b) { return a.x==b.x && a.y==b.y; }

static inline double dist2(Point a, Point b)
{
    double x=a.x-b.x, y=a.y-b.y;
    return x*x+y*y;
}

/* The short edge is the base, even if a bridge entered at the tip. In
 * device coordinates |base x centreline| is twice the area in pixels.
 * The coverage filter uses a uniform longitudinal midpoint grid. At each
 * crossing, sum the whole run of midpoints exactly: for a linear taper,
 * the sum is the integral over their combined intervals. No point loop. */
static bool integrate(const Needles *job, float *area, Point a, Point b, Point tip)
{
    double ab=dist2(a,b), at=dist2(a,tip), bt=dist2(b,tip);
    if (at<ab && at<=bt) { Point tmp=tip; tip=b; b=tmp; }
    else if (bt<ab) { Point tmp=tip; tip=a; a=tmp; }
    double x=(a.x+b.x)*.5, y=(a.y+b.y)*.5, dx=tip.x-x, dy=tip.y-y;
    double ux=b.x-a.x, uy=b.y-a.y;
    if (ux*ux+uy*uy>.25*.25) return false;
    double twice=fabs(ux*dy-uy*dx);
    if (!twice) return true;
    int col=(int)x, row=(int)y;
    int ix=dx<0?-1:1, iy=dy<0?-1:1;
    double sx=dx ? 1./fabs(dx) : INFINITY, sy=dy ? 1./fabs(dy) : INFINITY;
    double tx=dx ? (dx<0?x-col:col+1-x)*sx : INFINITY;
    double ty=dy ? (dy<0?y-row:row+1-y)*sy : INFINITY;
    int idx=(job->h-1-row)*job->w+col;
    int samples=(5*(job->w>job->h?job->w:job->h)+1)/2;
    /* Use a fixed-point clock for the two grid crossings. At most 16384
     * increments per axis cost less than 2^-31 of a sample in total.
     * Stop before the last midpoint, so an endpoint on a cell boundary
     * never causes an extra visit. Saturate parallel or near-parallel axes. */
    const uint64_t half=UINT64_C(1)<<44;
    double scale=(double)samples*2*half;
    uint64_t ax=(uint64_t)(fmin(1.,tx)*scale)+half;
    uint64_t ay=(uint64_t)(fmin(1.,ty)*scale)+half;
    uint64_t stepx=(uint64_t)(fmin(1.,sx)*scale), stepy=(uint64_t)(fmin(1.,sy)*scale);
    int stride=-iy*job->w;
    /* Visit every major-axis crossing. The other clock can fire at most
     * once before it. Differences of squared remaining sample counts give
     * the exact integer taper integral (samples <= 40960). */
    float weight=(float)(.5*twice/((double)samples*samples));
    if (stepy<stepx) {
        uint64_t d=stepy; stepy=stepx; stepx=d;
        d=ay; ay=ax; ax=d;
        int step=stride; stride=ix; ix=step;
    }
    int stop=job->w*job->h;
    int last=samples*samples;
#if defined(__GNUC__)
#pragma GCC unroll 2
#endif
    while ((ax>>45)<(unsigned)samples) {
        if (ay<ax) {
            int left=samples-(int)(ay>>45);
            int now=left*left;
            area[idx]+=weight*(last-now);
            last=now;
            idx+=stride;
            if ((unsigned)idx>=(unsigned)stop) return false;
            ay+=stepy;
        }
        int left=samples-(int)(ax>>45);
        int now=left*left;
        area[idx]+=weight*(last-now);
        last=now;
        idx+=ix;
        if ((unsigned)idx>=(unsigned)stop) return false;
        ax+=stepx;
    }
    if ((ay>>45)<(unsigned)samples) {
        int left=samples-(int)(ay>>45);
        int now=left*left;
        area[idx]+=weight*(last-now);
        last=now;
        idx+=stride;
        if ((unsigned)idx>=(unsigned)stop) return false;
    }
    area[idx]+=weight*last;
    return true;
}

static int parse_piece(const Needles *job, Piece piece, Point *path, float *area, int *winding)
{
    int n=0, triangles=0;
    const uint8_t *p=piece.begin, *end=piece.end;
    while ((p=skip(p,end))<end || n) {
        /* A fill also closes the last subpath when h was omitted. */
        bool close=p==end || *p=='h';
        Point q;
        if (close) {
            if (p<end) ++p;
            if (!n) return -1;
            q=path[0];
        } else {
            Point args[3];
            int k=0;
            do {
                if (k==3 || !coordinate(&p,end,&args[k].x)) return -1;
                p=skip(p,end);
                if (!coordinate(&p,end,&args[k].y)) return -1;
                ++k;
                p=skip(p,end);
                if (p==end) return -1;
            } while (*p<'a' || *p>'z');
            char op=(char)*p++;
            if ((op=='m')!=(n==0) || (k==1 && op!='m' && op!='l') ||
                (k==2 && op!='v' && op!='y') || (k==3 && op!='c')) return -1;
            q=args[k-1];
            for (int i=0; i<k-1; ++i)
                if (!same(args[i],q) && !same(args[i],path[n-1])) return -1;
        }
        if (p<end && *p>32 && *p!='%') return -1;
        if (n>=3 && same(path[n-3],q)) {
            Point tri[3];
            for (int i=0; i<3; ++i) {
                Point v=path[n-3+i];
                gh_mat_apply(job->map,v.x,v.y,&tri[i].x,&tri[i].y);
                tri[i].y=job->h-tri[i].y;
                if (!(tri[i].x>=0 && tri[i].x<job->w && tri[i].y>=0 && tri[i].y<job->h)) return -1;
            }
            /* Unsigned coverage is only applicable when no two loops can
             * cancel under the nonzero winding rule. Check before integrate
             * reorders the vertices to find the shortest side. */
            double cross=(tri[1].x-tri[0].x)*(tri[2].y-tri[0].y)-
                         (tri[1].y-tri[0].y)*(tri[2].x-tri[0].x);
            if (cross) {
                int sign=cross<0 ? -1 : 1;
                if (*winding && *winding!=sign) return -1;
                *winding=sign;
            }
            if (!integrate(job,area,tri[0],tri[1],tri[2])) return -1;
            ++triangles;
            n-=2;
        } else if (n>=2 && same(path[n-2],q)) {
            --n; /* retraced bridge */
        } else if (!n || !same(path[n-1],q)) {
            if (n==65536) return -1;
            path[n++]=q;
        }
        if (close) {
            if (n!=1) return -1;
            n=0;
        }
    }
    return n ? -1 : triangles;
}

static void trace_worker(int id, void *arg)
{
    Needles *job=arg;
    Point *path=malloc(sizeof(Point)*65536);
    float *area=job->area[id]=calloc((size_t)job->w*job->h,sizeof(float));
    int count=0, winding=0;
    if (!path || !area) count=-1;
    for (int i=0; count>=0 && i<job->chunks; ++i) {
        if (job->work[i].worker!=id) continue;
        int n=parse_piece(job,job->work[i],path,area,&winding);
        if (n<0) { count=-1; break; }
        count+=n;
    }
    job->triangles[id]=count;
    job->winding[id]=winding;
    free(path);
}

typedef struct { Needles *job; uint8_t *out,*data; } Composite;

static void composite(int j, void *data)
{
    Composite *c=data;
    Needles *job=c->job;
    /* Retire the input mapping concurrently with the independent rows. */
    if (!j) { free(c->data); return; }
    --j;
    float line[GH_MAX_SIDE_PX];
    int base=j*job->w;
    int start=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    /* Grid crossings in integrate scatter to data-dependent pixels.
     * Vectorize the contiguous reduction instead, retaining worker order
     * and keeping a cache line of partial sums in registers. */
    for (; start+16<=job->w; start+=16) {
        int pos=base+start;
        float32x4x4_t sum=vld1q_f32_x4(job->area[0]+pos);
        for (int k=1; k<job->workers; ++k) {
            float32x4x4_t part=vld1q_f32_x4(job->area[k]+pos);
            for (int v=0; v<4; ++v) sum.val[v]=vaddq_f32(sum.val[v],part.val[v]);
        }
        vst1q_f32_x4(line+start,sum);
    }
#endif
    memcpy(line+start,job->area[0]+base+start,(size_t)(job->w-start)*sizeof(float));
    for (int k=1; k<job->workers; ++k)
        for (int i=start; i<job->w; ++i) line[i]+=job->area[k][base+i];
    uint8_t *out=c->out+base*3;
    for (int i=0; i<job->w; ++i) {
        double transmission=exp(-line[i]);
        for (int k=0; k<3; ++k)
            *out++=(uint8_t)(255*(job->color[k]+(1-job->color[k])*transmission)+.5);
    }
}

static bool path_limits(Needles *job, const uint8_t **p, const uint8_t **end)
{
    double a[64];
    char name[128],op[5];
    int array;
    int n=gh_fast_operation(p,*end,a,name,op,&array);
    bool rgb=n==0 && array==-1 && !strcmp(name,"DeviceRGB") && !strcmp(op,"cs");
    if (rgb)
        n=gh_fast_operation(p,*end,a,name,op,&array);
    if (n!=3 || array!=-1 || (strcmp(op,"rg") &&
        (!rgb || (strcmp(op,"sc") && strcmp(op,"scn"))))) return false;
    for (int i=0; i<3; ++i) job->color[i]=fmin(1,fmax(0,a[i]));
    const uint8_t *e=*end;
    while (e>*p && e[-1]<=32) --e;
    /* Even-odd fills need parity, not accumulated coverage. Also ensure
     * the terminal fill is an operator, not the end of a comment. */
    if (e-*p<2 || e[-1]!='f' || e[-2]>32) return false;
    for (const uint8_t *q=e-1; q>*p && q[-1]!='\n' && q[-1]!='\r'; --q)
        if (q[-1]=='%') return false;
    *end=e-1;
    return true;
}

/* Nearby segments in a long path tend to have comparable lengths. The
 * longest side of the first triangle estimates the number of DDA steps
 * per byte. The estimate affects scheduling only, never path validation. */
static double piece_cost(gh_mat m, const uint8_t *p, const uint8_t *end)
{
    double x[3],y[3],cost=0;
    for (int i=0; i<3; ++i) {
        int n=0;
        do {
            p=skip(p,end);
            if (++n>3 || !coordinate(&p,end,x+i)) return 1;
            p=skip(p,end);
            if (!coordinate(&p,end,y+i)) return 1;
            p=skip(p,end);
            if (p==end) return 1;
        } while (*p<'a' || *p>'z');
        ++p;
        double a=x[i],b=y[i];
        gh_mat_apply(m,a,b,x+i,y+i);
        if (i) cost=fmax(cost,fabs(x[i]-x[0])+fabs(y[i]-y[0]));
    }
    return 100+cost;
}

int gh_try_ovillo(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (w<=0 || h<=0 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX) return 0;
    uint8_t *data;
    size_t len;
    if (!gh_fast_path_contents(doc,page,false,&data,&len)) return 0;
    const uint8_t *p=data, *end=data+len;
    Needles job={.w=w,.h=h,.map=gh_page_to_device_mat(page,w,h)};
    if (len<200000 || !path_limits(&job,&p,&end)) { free(data); return 0; }
    gh_pool *pool=gh_doc_pool(doc);
    job.workers=gh_pool_threads(pool);
    if (job.workers>64) job.workers=64;
    while (job.workers>1 && (size_t)job.workers*w*h*sizeof(float)>(256u<<20)) --job.workers;
    if ((size_t)w*h*sizeof(float)>GH_MAX_STREAM_OUT) { free(data); return 0; }
    int parts=job.workers*48;
    job.work=calloc(parts,sizeof(Piece));
    if (!job.work) { free(data); return -1; }
    const uint8_t *start=p;
    /* Deterministic assignments keep floating-point addition ordered. */
    double load[64]={0};
    for (int i=1; i<=parts && start<end; ++i) {
        const uint8_t *cut=p+((size_t)(end-p)*i/parts);
        if (cut<=start) continue;
        const uint8_t *next=gh_fast_path_split(cut,end,'h');
        int id=0;
        for (int k=1; k<job.workers; ++k) if (load[k]<load[id]) id=k;
        job.work[job.chunks++]=(Piece){start,next,id};
        load[id]+=(double)(next-start)*piece_cost(job.map,start,next);
        start=next;
    }
    gh_pool_run(pool,trace_worker,&job,job.workers);
    free(job.work);
    int count=0, winding=0;
    for (int i=0; i<job.workers; ++i) {
        if (job.triangles[i]<0 || (winding && job.winding[i] && winding!=job.winding[i])) {
            count=-1;
            break;
        }
        if (job.winding[i]) winding=job.winding[i];
        count+=job.triangles[i];
    }
    bool ok=count>=16667;
    if (ok) {
        Composite c={&job,out,data};
        gh_pool_run(pool,composite,&c,h+1);
    } else free(data);
    for (int i=0; i<job.workers; ++i) free(job.area[i]);
    return ok;
}
