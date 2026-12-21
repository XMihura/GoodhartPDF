#include "goodhart.h"
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <stdlib.h>
#include <string.h>

/* Shared content reader and token-safe split points (ovillo.c, guiones.c). */
extern bool gh_fast_path_contents(gh_doc *, const gh_page_info *, bool, uint8_t **, size_t *);
extern const uint8_t *gh_fast_path_split(const uint8_t *, const uint8_t *, int);
extern int gh_fast_operation(const uint8_t **, const uint8_t *, double[64],
                             char[128], char[5], int *);

#define TAU 6.283185307179586476925286766559
#define MAX_CLIPS 1000000

typedef struct { double x,y,r,rgb[3]; } Clip;
typedef struct {
    const uint8_t *p,*end;
    const gh_page_info *page;
    Clip *clips,*dest;
    double tolerance;
    int count;
} Chunk;

typedef struct {
    int first,n;
    double x,y,r,rho,step,inside2,outside2;
    double x0,y0,full2,empty2,first_empty2,annulus2,first_full2,invstep;
    uint8_t previous[3];
} Layer;

typedef struct {
    Clip *clips;
    Layer *layers;
    int count,levels;
    gh_mat map;
    double tolerance;
    int w;
    uint8_t *out,*data;
} Onion;

static inline const uint8_t *space(const uint8_t *p,const uint8_t *end)
{
    while (p<end) {
        if (*p<=32) ++p;
        else if (*p=='%') while (p<end && *p!='\n' && *p!='\r') ++p;
        else break;
    }
    return p;
}

static inline bool token(const uint8_t **s, const uint8_t *end, char c)
{
    const uint8_t *p=space(*s,end);
    if (p==end || *p++!=c || (p<end && *p>32 && *p!='%' && *p!='/')) return false;
    *s=p;
    return true;
}

/* The common case is a fixed-precision decimal. Fall back to the normal
 * bounded PDF number parser for other spellings. */
static inline bool number(const uint8_t **s, const uint8_t *end, double *v)
{
    const uint8_t *start=space(*s,end), *p=start;
    if (end-p>=9 && p[3]=='.' && (unsigned)(p[0]-'0')<10 &&
        (unsigned)(p[1]-'0')<10 && (unsigned)(p[2]-'0')<10 &&
        (unsigned)(p[4]-'0')<10 && (unsigned)(p[5]-'0')<10 &&
        (unsigned)(p[6]-'0')<10 && p[7+(p[7]=='0')]<=32) {
        unsigned hi=p[0]*100+p[1]*10+p[2]-111*'0';
        unsigned lo=p[4]*100+p[5]*10+p[6]-111*'0';
        *v=(hi*1000+lo)*.001;
        *s=p+7+(p[7]=='0');
        return true;
    }
    unsigned u=0;
    while (p<end && (unsigned)(*p-'0')<10 && p-start<6) u=u*10+*p++-'0';
    if (end-p>=4 && *p=='.' && (unsigned)(p[1]-'0')<10 &&
        (unsigned)(p[2]-'0')<10 && (unsigned)(p[3]-'0')<10) {
        u=u*1000+(p[1]-'0')*100+(p[2]-'0')*10+p[3]-'0';
        p+=4;
        if (p<end && *p=='0') ++p;
        if (p==end || *p<=32) { *v=u*.001; *s=p; return true; }
    }
    return gh_read_double(start,end,s,v) && *s>start && fabs(*v)<1e12 &&
           (*s==end || **s<=32 || **s=='%');
}

/* Opposite endpoints determine the centre. Validate the winding, all eight
 * successive 45-degree turns and both tangent handles on every arc, with
 * room for the quantization of the input decimal coordinates. */
static bool circle(const uint8_t **s, const uint8_t *end, Clip *c, double tol)
{
    double a[50];
    if (!number(s,end,a) || !number(s,end,a+1) || !token(s,end,'m')) return false;
    for (int i=2; i<50; i+=6) {
        for (int k=0; k<6; ++k) if (!number(s,end,a+i+k)) return false;
        if (!token(s,end,'c')) return false;
    }
    if (!token(s,end,'W') || !token(s,end,'n')) return false;
    double x=0,y=0;
    for (int i=0; i<48; i+=6) { x+=a[i]; y+=a[i+1]; }
    c->x=x*=.125; c->y=y*=.125;
    double sign=(a[0]-x)*(a[7]-y)>(a[1]-y)*(a[6]-x)?1:-1;
    const double h=sign*(4./3.)*tan(TAU/32), cs=sqrt(.5);
    double r2=0;
    for (int i=0; i<48; i+=6) {
        double u=a[i]-x, v=a[i+1]-y, w=a[i+6]-x, z=a[i+7]-y;
        if (fabs((u-sign*v)*cs-w)>2.5*tol || fabs((v+sign*u)*cs-z)>2.5*tol ||
            fabs(a[i+2]-a[i]+h*v)>2*tol || fabs(a[i+3]-a[i+1]-h*u)>2*tol ||
            fabs(a[i+4]-a[i+6]-h*z)>2*tol || fabs(a[i+5]-a[i+7]+h*w)>2*tol) return false;
        r2+=u*u+v*v;
    }
    c->r=sqrt(r2*.125);
    return c->r>.01 && fabs(a[0]-a[48])<1.5*tol && fabs(a[1]-a[49])<1.5*tol;
}

static bool paint(const uint8_t **s, const uint8_t *end, const gh_page_info *page, Clip *c, bool rgb)
{
    char name[128],op[5];
    double a[64];
    int array,n=gh_fast_operation(s,end,a,name,op,&array);
    if (!n && array==-1 && !strcmp(name,"DeviceRGB") && !strcmp(op,"cs")) {
        rgb=true;
        n=gh_fast_operation(s,end,a,name,op,&array);
    }
    if (n!=3 || array!=-1 || (strcmp(op,"rg") &&
        (!rgb || (strcmp(op,"sc") && strcmp(op,"scn"))))) return false;
    for (int k=0; k<3; ++k) c->rgb[k]=fmin(1,fmax(0,a[k]));
    n=gh_fast_operation(s,end,a,name,op,&array);
    double x0,y0,x1,y1;
    if (n==4 && array==-1 && !strcmp(op,"re")) {
        x0=fmin(a[0],a[0]+a[2]); x1=fmax(a[0],a[0]+a[2]);
        y0=fmin(a[1],a[1]+a[3]); y1=fmax(a[1],a[1]+a[3]);
    } else if (n==2 && array==-1 && !strcmp(op,"m")) {
        double x[4]={a[0]},y[4]={a[1]};
        for (int i=1; i<4; ++i) {
            if (!number(s,end,&x[i]) || !number(s,end,&y[i]) || !token(s,end,'l')) return false;
        }
        for (int i=0; i<4; ++i) {
            int j=(i+1)%4, k=(i+2)%4;
            if ((x[i]==x[j])==(y[i]==y[j]) || x[i]==x[k] || y[i]==y[k]) return false;
        }
        x0=fmin(x[0],x[2]); x1=fmax(x[0],x[2]);
        y0=fmin(y[0],y[2]); y1=fmax(y[0],y[2]);
        token(s,end,'h');
    } else return false;
    return x0<=page->mb[0] && y0<=page->mb[1] && x1>=page->mb[2] &&
           y1>=page->mb[3] && token(s,end,'f');
}

static void parse_chunk(int i, void *arg)
{
    Chunk *part=(Chunk *)arg+i;
    const uint8_t *p=part->p, *end=part->end;
    int n=0, capacity=0;
    while ((p=space(p,end))<end) {
        if (n==capacity) {
            if (n>=MAX_CLIPS) goto fail;
            capacity=capacity?capacity*2:2048;
            Clip *next=realloc(part->clips,(size_t)capacity*sizeof(Clip));
            if (!next) goto fail;
            part->clips=next;
        }
        /* Every accepted fill establishes DeviceRGB for its successor,
         * including at chunk boundaries. Reject the whole run on failure. */
        if (!circle(&p,end,part->clips+n,part->tolerance) ||
            !paint(&p,end,part->page,part->clips+n,i || n)) goto fail;
        ++n;
    }
    part->count=n;
    return;
fail:
    part->count=-1;
}

/* Workers own the temporary clip arrays. Once lengths are known their
 * destinations in the contiguous, document-order array are disjoint. */
static void join_chunk(int i, void *arg)
{
    Chunk *part=(Chunk *)arg+i;
    if (part->dest && part->count>0)
        memcpy(part->dest,part->clips,(size_t)part->count*sizeof(Clip));
    free(part->clips);
}

static bool read_clips(Onion *o, gh_pool *pool, const gh_page_info *page,
                       const uint8_t *data, size_t len)
{
    int parts=gh_pool_threads(pool)*4;
    Chunk *chunk=calloc(parts,sizeof(Chunk));
    if (!chunk) return false;
    const uint8_t *p=data,*end=data+len;
    int used=0;
    for (int i=1; i<=parts && p<end; ++i) {
        const uint8_t *cut=data+len*i/parts;
        if (cut<=p) continue;
        const uint8_t *next=gh_fast_path_split(cut,end,'f');
        chunk[used++]=(Chunk){.p=p,.end=next,.page=page,.tolerance=o->tolerance};
        p=next;
    }
    gh_pool_run(pool,parse_chunk,chunk,used);
    int count=0;
    for (int i=0; i<used; ++i) {
        if (chunk[i].count<0 || chunk[i].count>MAX_CLIPS-count) { count=0; break; }
        count+=chunk[i].count;
    }
    if (count>=1000) o->clips=malloc((size_t)count*sizeof(Clip));
    if (o->clips) for (int i=0; i<used; ++i) {
        chunk[i].dest=o->clips+o->count;
        o->count+=chunk[i].count;
    }
    gh_pool_run(pool,join_chunk,chunk,used);
    free(chunk);
    return o->count==count && count>=1000;
}

static inline double square(double x) { return x*x; }

/* Fit a complete revolution by projecting the centres onto the first
 * harmonic. Its phase is free, as are direction, centre, radius and length.
 * Validate every sample. Non-orbital runs use their individual circles. */
static bool fit(Layer *l, const Clip *c, int n, double tol)
{
    if (n<8) return false;
    double x=0,y=0,r=0;
    for (int i=0; i<n; ++i) { x+=c[i].x; y+=c[i].y; r+=c[i].r; }
    x/=n; y/=n; r/=n;
    double step=TAU/n;
    if ((c[0].x-x)*(c[1].y-y)<(c[0].y-y)*(c[1].x-x)) step=-step;
    double co=cos(step), si=sin(step), a=1,b=0, u=0,v=0;
    for (int i=0; i<n; ++i) {
        double dx=c[i].x-x, dy=c[i].y-y;
        u+=dx*a+dy*b; v+=dy*a-dx*b;
        double t=a*co-b*si; b=a*si+b*co; a=t;
    }
    u/=n; v/=n;
    double rho=hypot(u,v);
    if (rho<.002 || rho>=r) return false;
    l->x0=x+u; l->y0=y+v;
    for (int i=0; i<n; ++i) {
        if (fabs(c[i].r-r)>tol || fabs(c[i].x-x-u)>tol || fabs(c[i].y-y-v)>tol) return false;
        double t=u*co-v*si; v=u*si+v*co; u=t;
    }
    l->x=x; l->y=y; l->r=r; l->rho=rho; l->step=step;
    l->n=n; l->invstep=1./fabs(step);
    l->inside2=square(r-rho);
    l->outside2=square(r+rho);
    return true;
}

static bool layers(Onion *o)
{
    o->layers=calloc(o->count,sizeof(Layer));
    if (!o->layers) return false;
    for (int i=0; i<o->count;) {
        int end=i+1;
        while (end<o->count && fabs(o->clips[i].r-o->clips[end].r)<=.002) ++end;
        Layer *l=o->layers+o->levels++;
        l->first=i;
        if (!fit(l,o->clips+i,end-i,o->tolerance)) {
            /* For arbitrary input use conservative inscribed circles in
             * small blocks. No assumption about order or centre motion. */
            --o->levels;
            while (i<end) {
                l=o->layers+o->levels++;
                l->first=i;
                l->n=end-i<64?end-i:64;
                l->x=o->clips[i].x; l->y=o->clips[i].y;
                double core=o->clips[i].r;
                l->outside2=square(core);
                for (int j=1; j<l->n; ++j) {
                    Clip *c=o->clips+i+j;
                    core=fmin(core,c->r-hypot(c->x-l->x,c->y-l->y));
                }
                l->inside2=core>=0?square(core):-1;
                i+=l->n;
            }
        }
        i=end;
    }
    gh_mat m=o->map;
    double margin=.375*fmax(hypot(m.a+m.c,m.b+m.d),hypot(m.a-m.c,m.b-m.d));
    for (int i=0; i<o->levels; ++i) {
        Layer *l=o->layers+i;
        l->full2=l->inside2>=square(margin)?square(sqrt(l->inside2)-margin):-1;
        l->empty2=square(sqrt(l->outside2)+margin);
        l->first_empty2=square(l->r+margin);
        l->annulus2=square(l->r-l->rho+margin);
        l->first_full2=l->r>margin?square(l->r-margin):-1;
        /* Match the summation order for a uniform 4x4 footprint,
         * including colors exactly halfway between two bytes. */
        for (int c=0; c<3; ++c) {
            double color=l->first?o->clips[l->first-1].rgb[c]:1, sum=0;
            for (int j=0; j<16; ++j) sum+=color;
            l->previous[c]=(uint8_t)(sum*(255./16)+.5);
        }
    }
    return true;
}

/* First excluded clip in a layer. An inside point exits when the moving
 * centre crosses its angular half-width alpha in the direction of travel. */
static inline int first_out(const Onion *o, int start, double x, double y)
{
    for (int i=start; i<o->levels; ++i) {
        const Layer *l=o->layers+i;
        double dx=x-l->x, dy=y-l->y, d2=dx*dx+dy*dy;
        if (d2<=l->inside2) continue;
        if (d2>l->outside2) return l->first;
        if (!l->step) {
            for (int k=0; k<l->n; ++k) {
                const Clip *c=o->clips+l->first+k;
                if (square(x-c->x)+square(y-c->y)>square(c->r)) return l->first+k;
            }
            continue;
        }
        if (square(x-l->x0)+square(y-l->y0)>square(l->r)) return l->first;
        /* Form the difference angle directly. Both (co,si) for the
         * exit and (u,v) for the start are scaled by rho*distance,
         * which cancels in atan2. No per-sample acos or division. */
        double co=.5*(d2+square(l->rho)-square(l->r));
        double si2=d2*square(l->rho)-co*co;
        if (si2<=0) { if (co<0) continue; return l->first; }
        double si=sqrt(si2), a=l->x0-l->x, b=l->y0-l->y;
        double u=dx*a+dy*b, v=dx*b-dy*a;
        if (l->step<0) v=-v;
        double angle=atan2(si*u-co*v,co*u+si*v);
        if (angle<0) angle+=TAU;
        double stop=angle/fabs(l->step);
        if (stop<l->n-1) return l->first+(int)stop+1;
    }
    return o->count;
}

#if defined(__AVX2__) && defined(__FMA__)
/* atan2 in radians for four simultaneous exits. Reduce to [-pi/8,pi/8]
 * before the alternating series. Its first omitted term is below 1e-8
 * radians. Re-evaluate near integer steps with the scalar predicate. */
static inline __m256d exit_angle(__m256d y, __m256d x)
{
    const __m256d sign=_mm256_set1_pd(-0.);
    __m256d a=_mm256_andnot_pd(sign,x), b=_mm256_andnot_pd(sign,y);
    __m256d hi=_mm256_max_pd(a,b), lo=_mm256_min_pd(a,b);
    __m256d diag=_mm256_cmp_pd(lo,_mm256_mul_pd(hi,_mm256_set1_pd(.414213562373095)),_CMP_GT_OQ);
    __m256d z=_mm256_div_pd(_mm256_blendv_pd(lo,_mm256_sub_pd(lo,hi),diag),
                             _mm256_blendv_pd(hi,_mm256_add_pd(lo,hi),diag));
    __m256d z2=_mm256_mul_pd(z,z);
    __m256d p=_mm256_set1_pd(1./17);
    for (int i=15; i>=1; i-=2) p=_mm256_fnmadd_pd(p,z2,_mm256_set1_pd(1./i));
    __m256d t=_mm256_fmadd_pd(z,p,_mm256_and_pd(diag,_mm256_set1_pd(TAU/8)));
    t=_mm256_blendv_pd(t,_mm256_sub_pd(_mm256_set1_pd(TAU/4),t),_mm256_cmp_pd(b,a,_CMP_GT_OQ));
    t=_mm256_blendv_pd(t,_mm256_sub_pd(_mm256_set1_pd(TAU/2),t),x);
    return _mm256_blendv_pd(t,_mm256_sub_pd(_mm256_set1_pd(TAU),t),y);
}

/* If the footprint lies wholly in the annulus and inside its first
 * circle every ray exits this layer, except possibly in its final step. */
static inline bool grid_indices(const Onion *o, const Layer *l, double x, double y, int indices[16])
{
    const gh_mat m=o->map;
    __m256d j=_mm256_setr_pd(-.375,-.125,.125,.375);
    __m256d du=_mm256_mul_pd(j,_mm256_set1_pd(m.c));
    __m256d dv=_mm256_mul_pd(j,_mm256_set1_pd(m.d));
    __m256d ax=_mm256_set1_pd(l->x0-l->x), ay=_mm256_set1_pd(l->y0-l->y);
    __m256d ok=_mm256_castsi256_pd(_mm256_set1_epi32(-1));
    __m256d rho2=_mm256_set1_pd(square(l->rho));
    for (int i=0; i<4; ++i) {
        __m256d dx=_mm256_add_pd(_mm256_set1_pd(x-l->x+(.25*i-.375)*m.a),du);
        __m256d dy=_mm256_add_pd(_mm256_set1_pd(y-l->y+(.25*i-.375)*m.b),dv);
        __m256d d2=_mm256_fmadd_pd(dx,dx,_mm256_mul_pd(dy,dy));
        __m256d co=_mm256_mul_pd(_mm256_add_pd(d2,_mm256_set1_pd(square(l->rho)-square(l->r))),
                                 _mm256_set1_pd(.5));
        __m256d si=_mm256_sqrt_pd(_mm256_fmsub_pd(d2,rho2,_mm256_mul_pd(co,co)));
        __m256d u=_mm256_fmadd_pd(dx,ax,_mm256_mul_pd(dy,ay));
        __m256d v=_mm256_fmsub_pd(dx,ay,_mm256_mul_pd(dy,ax));
        if (l->step<0) v=_mm256_xor_pd(v,_mm256_set1_pd(-0.));
        __m256d angle=exit_angle(_mm256_fmsub_pd(si,u,_mm256_mul_pd(co,v)),
                                  _mm256_fmadd_pd(co,u,_mm256_mul_pd(si,v)));
        __m256d stop=_mm256_mul_pd(angle,_mm256_set1_pd(l->invstep));
        __m256d delta=_mm256_sub_pd(stop,_mm256_round_pd(stop,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
        ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.),delta),
                                          _mm256_set1_pd(l->n*2.e-9+1.e-8),_CMP_GT_OQ));
        ok=_mm256_and_pd(ok,_mm256_cmp_pd(stop,_mm256_set1_pd(l->n-1),_CMP_LT_OQ));
        _mm_storeu_si128((__m128i *)(indices+4*i),_mm256_cvttpd_epi32(stop));
    }
    return _mm256_movemask_pd(ok)==15;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
/* Same octant reduction and error bound as the four-lane polynomial. */
static inline float64x2_t exit_angle(float64x2_t y, float64x2_t x)
{
    float64x2_t a=vabsq_f64(x), b=vabsq_f64(y);
    float64x2_t hi=vmaxq_f64(a,b), lo=vminq_f64(a,b);
    uint64x2_t diag=vcgtq_f64(lo,vmulq_n_f64(hi,.414213562373095));
    float64x2_t z=vdivq_f64(vbslq_f64(diag,vsubq_f64(lo,hi),lo),
                            vbslq_f64(diag,vaddq_f64(lo,hi),hi));
    float64x2_t z2=vmulq_f64(z,z), p=vdupq_n_f64(1./17);
    for (int i=15; i>=1; i-=2) p=vfmsq_f64(vdupq_n_f64(1./i),p,z2);
    float64x2_t base=vbslq_f64(diag,vdupq_n_f64(TAU/8),vdupq_n_f64(0));
    float64x2_t t=vfmaq_f64(base,z,p);
    t=vbslq_f64(vcgtq_f64(b,a),vsubq_f64(vdupq_n_f64(TAU/4),t),t);
    t=vbslq_f64(vcltzq_f64(x),vsubq_f64(vdupq_n_f64(TAU/2),t),t);
    return vbslq_f64(vcltzq_f64(y),vsubq_f64(vdupq_n_f64(TAU),t),t);
}

static inline bool grid_indices(const Onion *o, const Layer *l, double x, double y, int indices[16])
{
    const gh_mat m=o->map;
    const double ax=l->x0-l->x, ay=l->y0-l->y, rho2=square(l->rho);
    const float64x2_t delta=vdupq_n_f64(rho2-square(l->r));
    uint64x2_t ok=vdupq_n_u64(UINT64_MAX);
    /* Keep the 4x4 footprint in scalar sample order, including both
     * halves of each column. Any uncertain exit retries the whole grid. */
    for (int j=0; j<4; j+=2) {
        float64x2_t offsets={.25*j-.375,.25*j-.125};
        float64x2_t du=vmulq_n_f64(offsets,m.c), dv=vmulq_n_f64(offsets,m.d);
        for (int i=0; i<4; ++i) {
            float64x2_t dx=vaddq_f64(vdupq_n_f64(x-l->x+(.25*i-.375)*m.a),du);
            float64x2_t dy=vaddq_f64(vdupq_n_f64(y-l->y+(.25*i-.375)*m.b),dv);
            float64x2_t d2=vfmaq_f64(vmulq_f64(dy,dy),dx,dx);
            float64x2_t co=vmulq_n_f64(vaddq_f64(d2,delta),.5);
            float64x2_t si=vsqrtq_f64(vfmaq_n_f64(vnegq_f64(vmulq_f64(co,co)),d2,rho2));
            float64x2_t u=vfmaq_n_f64(vmulq_n_f64(dy,ay),dx,ax);
            float64x2_t v=vfmaq_n_f64(vnegq_f64(vmulq_n_f64(dy,ax)),dx,ay);
            if (l->step<0) v=vnegq_f64(v);
            float64x2_t angle=exit_angle(vfmaq_f64(vnegq_f64(vmulq_f64(co,v)),si,u),
                                         vfmaq_f64(vmulq_f64(si,v),co,u));
            float64x2_t stop=vmulq_n_f64(angle,l->invstep);
            float64x2_t gap=vabsq_f64(vsubq_f64(stop,vrndnq_f64(stop)));
            ok=vandq_u64(ok,vcgtq_f64(gap,vdupq_n_f64(l->n*2.e-9+1.e-8)));
            ok=vandq_u64(ok,vcltq_f64(stop,vdupq_n_f64(l->n-1)));
            vst1_s32(indices+4*i+j,vmovn_s64(vcvtq_s64_f64(stop)));
        }
    }
    return vminvq_u32(vreinterpretq_u32_u64(ok))!=0;
}
#endif

#if (defined(__AVX2__) && defined(__FMA__)) || (defined(__aarch64__) && defined(__ARM_NEON))
static inline bool orbit_grid(const Onion *o, const Layer *l, double x, double y, double *sum)
{
    int indices[16];
    if (!grid_indices(o,l,x,y,indices)) return false;
    for (int i=0; i<16; ++i) {
        const Clip *c=o->clips+l->first+indices[i];
        for (int k=0; k<3; ++k) sum[k]+=c->rgb[k];
    }
    return true;
}
#endif

static void onion_row(int row, void *arg)
{
    const Onion *o=arg;
    if (!row) { free(o->data); return; }
    --row;
    gh_mat m=o->map;
    uint8_t *out=o->out+(size_t)row*o->w*3;
    for (int i=0; i<o->w; ++i) {
        double x,y,sum[3]={0};
        gh_mat_apply(m,i+.5,row+.5,&x,&y);
        int start=0;
        /* Reject whole pixels when all sixteen sample points are safely
         * inside the same common core or beyond a layer's outer boundary. */
        while (start<o->levels) {
            const Layer *l=o->layers+start;
            double d2=square(x-l->x)+square(y-l->y);
            if (d2>l->full2) break;
            ++start;
        }
        if (start==o->levels ||
            square(x-o->layers[start].x)+square(y-o->layers[start].y)>
            o->layers[start].empty2) {
            int index=start==o->levels?o->count:o->layers[start].first;
            for (int c=0; c<3; ++c)
                *out++=index?(uint8_t)(o->clips[index-1].rgb[c]*255+.5):255;
            continue;
        }
        const Layer *layer=o->layers+start;
        if (layer->step && square(x-layer->x0)+square(y-layer->y0)>layer->first_empty2) {
            memcpy(out,layer->previous,3);
            out+=3;
            continue;
        }
#if (defined(__AVX2__) && defined(__FMA__)) || (defined(__aarch64__) && defined(__ARM_NEON))
        if (layer->step && square(x-layer->x)+square(y-layer->y)>layer->annulus2 &&
            square(x-layer->x0)+square(y-layer->y0)<layer->first_full2 &&
            orbit_grid(o,layer,x,y,sum)) {
            for (int c=0; c<3; ++c) *out++=(uint8_t)(sum[c]*(255./16)+.5);
            continue;
        }
#endif
        for (int a=0; a<4; ++a) for (int b=0; b<4; ++b) {
            double u=x+(.25*a-.375)*m.a+(.25*b-.375)*m.c;
            double v=y+(.25*a-.375)*m.b+(.25*b-.375)*m.d;
            int idx=first_out(o,start,u,v);
            for (int c=0; c<3; ++c) sum[c]+=idx?o->clips[idx-1].rgb[c]:1;
        }
        for (int c=0; c<3; ++c) *out++=(uint8_t)(sum[c]*(255./16)+.5);
    }
}

int gh_try_cebolla(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    Onion o={.w=w,.out=out};
    if (w<=0 || h<=0 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX ||
        !gh_mat_inv(gh_page_to_device_mat(page,w,h),&o.map)) return 0;
    uint8_t *data;
    size_t len;
    if (!gh_fast_path_contents(doc,page,true,&data,&len)) return 0;
    /* A fixed decimal tolerance alone can hide visible shape changes on
     * small MediaBoxes. Limit the fit error in device space as well. */
    o.tolerance=fmin(.001,fmin(hypot(o.map.a,o.map.b),hypot(o.map.c,o.map.d))/64);
    gh_pool *pool=gh_doc_pool(doc);
    bool ok=read_clips(&o,pool,page,data,len);
    if (ok) ok=layers(&o);
    if (ok) {
        o.data=data;
        gh_pool_run(pool,onion_row,&o,h+1);
    } else free(data);
    free(o.layers); free(o.clips);
    return ok;
}
