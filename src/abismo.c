#include "goodhart.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__SSE4_1__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
#define VECTOR_RECORDS
#endif

extern void gh_fast_label_clip(uint8_t *, int, int, gh_mat, const char *, const uint8_t *, int, int);
extern int gh_fast_label_font(gh_doc *, gh_obj *);
extern void gh_fast_label_metrics(float [128], float [128]);

enum { BATCH=4*1024*1024, PARTS=64, RESERVE=512, WORKERS=32, VERTICES=10, LABEL=96 };
enum { INK=1, PEN=2, SIZE=4, PATTERN=8, CAP=16, JOIN=32 };
enum { RECT, POLY, TEXT, FRAME, WIDTH, FILL, STROKE, SAVE, RESTORE, END_STROKE, COLOR_POLY,
       DASH, LINE_CAP, LINE_JOIN, OPEN_PATH, CLOSED_PATH, SMALL_TEXT };
typedef struct { float x,y; } point;
typedef struct { float c[3]; } color;
/* Patterns are immutable. A saved state or a paint can outlive both
 * command banks, including when the next input stream starts mid-path. */
typedef struct dash {
    struct dash *next;
    int len;
    double phase, arr[];
} dash;
typedef struct {
    int type, n;
    float x0, x1, y0, y1, width;
    color rgb;
    union {
        struct { float a,b,c,d; } text;
        struct { const dash *pattern; int cap,join; } line;
    };
} command;

/* Keep the large, optional payload out of the stream of rectangles and
 * subpixel labels scanned on both the parser and the raster workers. */
typedef union { point pts[VERTICES]; char str[LABEL]; } payload;

typedef struct { color fill,stroke; float width; int cap,join; const dash *pattern; } state;
typedef struct {
    const uint8_t *start,*end;
    command *cmd;
    payload *extra;
    uint32_t *owners;
    int n,cap,ok,stack_ops,painted,pending,changes,needs,keep_frames,requires_empty;
    dash *patterns;
    size_t pattern_bytes;
    state result;
} part;
typedef struct {
    gh_pool *pool;
    uint8_t *rgb, *buf;
    size_t len;
    uint64_t total;
    gh_mat m;
    state st, stack[64];
    int depth,w,h,workers,parts,painted,pending;
    const char *font;
    float advance[128],density[128];
    uint8_t owner[GH_MAX_SIDE_PX];
    part *jobs, *prev;
    int nprev;
    int failed[WORKERS];
} drawing;

static inline float lower(float a, float b) { return a<b?a:b; }
static inline float upper(float a, float b) { return a>b?a:b; }
static inline uint8_t round_byte(float a) { return a<=0 ? 0 : a>=255 ? 255 : (uint8_t)(a+.5f); }

enum { SLOT=sizeof(command)+sizeof(payload)+sizeof(uint32_t) };

static void init_part(part *job,void *storage,int cap)
{
    job->cmd=storage;
    job->extra=(payload *)(job->cmd+cap);
    job->owners=(uint32_t *)(job->extra+cap);
    job->cap=cap;
}

static inline command *push(part *job,int type)
{
    if (job->n==job->cap) {
        if (job->cap>=32768) return NULL;
        int cap=job->cap*2;
        command *p=malloc((size_t)cap*SLOT);
        if (!p) return NULL;
        memcpy(p,job->cmd,(size_t)job->n*sizeof(command));
        memcpy(p+cap,job->extra,(size_t)job->n*sizeof(payload));
        if (job->cap>RESERVE) free(job->cmd);
        init_part(job,p,cap);
    }
    if (type==SAVE || type==RESTORE) job->stack_ops=1;
    command *c=job->cmd+job->n++;
    c->type=type;
    return c;
}

static inline const uint8_t *skip(const uint8_t *p, const uint8_t *end)
{
    while (p<end) {
        if (*p<=' ') { ++p; continue; }
        if (*p!='%') break;
        const uint8_t *comment=p;
        while (p<end && *p!='\r' && *p!='\n') ++p;
        /* A speculative slice boundary might be inside a comment.
         * Leave the token unconsumed so the parser declines the page. */
        if (p==end) return comment;
    }
    return p;
}

static inline int digit(uint8_t c) { return (unsigned)(c-'0')<10; }

#if defined(__SSE4_1__)
/* Right-align up to five integral digits, left-align up to six fractional
 * digits. Shuffle indices outside the field insert zeroes. */
static inline __m128i decimal_shuffle(int dot,int len)
{
    __m128i idx=_mm_add_epi8(_mm_setr_epi8(-8,-7,-6,-5,-4,-3,-2,-1,1,2,3,4,5,6,7,8),_mm_set1_epi8(dot));
    return _mm_or_si128(idx,_mm_cmpgt_epi8(idx,_mm_set1_epi8(len-1)));
}

static inline __m128i groups(__m128i dig,__m128i shuffle)
{
    __m128i pairs=_mm_maddubs_epi16(_mm_shuffle_epi8(dig,shuffle),_mm_set1_epi16(0x010a));
    return _mm_madd_epi16(pairs,_mm_set1_epi32(0x00010064));
}

static inline double decimal_value(__m128i quads)
{
    __m128i num=_mm_madd_epi16(_mm_packs_epi32(quads,quads),_mm_set1_epi32(0x00012710));
    return _mm_cvtsi128_si32(num)+_mm_extract_epi32(num,1)*1.e-8;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
/* Out-of-range table indices supply the leading/trailing zeroes. Pairwise
 * widening adds reduce the two eight-digit halves independently. */
static inline uint8x16_t decimal_shuffle(int dot,int len)
{
    uint8x16_t idx=vaddq_u8((uint8x16_t){248,249,250,251,252,253,254,255,1,2,3,4,5,6,7,8},
                           vdupq_n_u8(dot));
    return vorrq_u8(idx,vcgeq_u8(idx,vdupq_n_u8(len)));
}

static inline uint32x4_t groups(uint8x16_t dig,uint8x16_t shuffle)
{
    uint8x16_t v=vqtbl1q_u8(dig,shuffle);
    uint16x8_t pairs=vpaddlq_u8(vmulq_u8(v,(uint8x16_t){10,1,10,1,10,1,10,1,10,1,10,1,10,1,10,1}));
    return vpaddlq_u16(vmulq_u16(pairs,(uint16x8_t){100,1,100,1,100,1,100,1}));
}

static inline uint32x2_t halves(uint32x4_t q)
{
    uint32x4_t v=vmulq_u32(q,(uint32x4_t){10000,1,10000,1});
    return vpadd_u32(vget_low_u32(v),vget_high_u32(v));
}

static inline double decimal_value(uint32x4_t q)
{
    uint32x2_t v=halves(q);
    return vget_lane_u32(v,0)+vget_lane_u32(v,1)*1.e-8;
}

static inline uint64_t nibble_mask(uint8x16_t mask)
{
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(mask),4)),0);
}
#endif

/* Most coordinates fit in a single unsigned decimal mantissa. Fall back
 * to the full numeric reader for high-precision zoom coordinates. */
static inline const uint8_t *number(const uint8_t *p, const uint8_t *end, double *v)
{
    static const double scale[]={1,.1,.01,.001,.0001,.00001,.000001,.0000001,.00000001,.000000001};
#if defined(__SSE4_1__)
    /* Locate the decimal point and delimiter together. Align integral
     * and fractional digits on separate eight-digit lanes; zero-pad
     * both ends, then combine pairs, groups of four and groups of eight. */
    if (end-p>=16) {
        __m128i dig=_mm_sub_epi8(_mm_loadu_si128((const __m128i *)p),_mm_set1_epi8('0'));
        __m128i max=_mm_set1_epi8(9);
        unsigned other=0x3ffffu ^ _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(dig,max),dig));
        unsigned dot=__builtin_ctz(other), stop=__builtin_ctz(other&(other-1));
        if (dot<=5 && p[dot]=='.' && stop-dot<=7 && stop>=2) {
            *v=decimal_value(groups(dig,decimal_shuffle(dot,stop)));
            return p+stop;
        }
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (end-p>=16) {
        uint8x16_t dig=vsubq_u8(vld1q_u8(p),vdupq_n_u8('0'));
        uint64_t other=nibble_mask(vcgtq_u8(dig,vdupq_n_u8(9)));
        unsigned dot=__builtin_ctzll(other | (UINT64_C(15)<<60))/4;
        if (dot<=5 && p[dot]=='.') {
            other&=~(UINT64_C(15)<<(4*dot));
            unsigned stop=__builtin_ctzll(other | (UINT64_C(15)<<60))/4;
            if (stop-dot<=7 && stop>=2) {
                *v=decimal_value(groups(dig,decimal_shuffle(dot,stop)));
                return p+stop;
            }
        }
    }
#endif
    const uint8_t *original=p;
    int sign=*p=='-' ? -1 : 1;
    if (*p=='+' || *p=='-') ++p;
    const uint8_t *start=p;
    uint32_t n=0;
    while (p<end && digit(*p)) n=n*10+(*p++-'0');
    int count=(int)(p-start), decimals=0;
    if (p<end && *p=='.') {
        start=++p;
        while (p<end && digit(*p)) n=n*10+(*p++-'0');
        decimals=(int)(p-start);
        count+=decimals;
    }
    if (!count) return NULL;
    if (count>9) {
        if (!gh_read_double(original,end,&p,v) || fabs(*v)>1e9) return NULL;
    } else *v=sign*(double)n*scale[decimals];
    return p;
}

static int hex_digit(unsigned c)
{
    if (c>='0' && c<='9') return (int)(c-'0');
    c|=32;
    return c>='a' && c<='f' ? (int)(c-'a'+10) : -1;
}

/* Match decoded font and color-space names, including name escapes. */
static const uint8_t *match_name(const uint8_t *p,const uint8_t *end,const char *name)
{
    if (!name) return NULL;
    ++p;
    while (*name && p<end) {
        int c=*p++;
        if (c=='#') {
            if (end-p<2) return NULL;
            int hi=hex_digit(p[0]),lo=hex_digit(p[1]);
            if (hi<0 || lo<0) return NULL;
            c=16*hi+lo;
            p+=2;
        }
        if (c!=*name++) return NULL;
    }
    return !*name && p<end && (*p<=' ' || *p=='%') ? p : NULL;
}

static const uint8_t *string_value(const uint8_t *p,const uint8_t *end,char *text)
{
    int n=0, array=*p=='[';
    if (array) p=skip(p+1,end);
    do {
        if (p==end) return NULL;
        if (*p=='(') {
            ++p;
            while (p<end && *p!=')') {
                if (*p=='(' || !*p || n==LABEL-1) return NULL;
                unsigned c=*p++;
                if (c=='\\') {
                    if (p==end) return NULL;
                    c=*p++;
                    if (c=='\n' || c=='\r') {
                        if (c=='\r' && p<end && *p=='\n') ++p;
                        continue;
                    }
                    if (c>='0' && c<='7') {
                        c-='0';
                        for (int i=0;i<2 && p<end && *p>='0' && *p<='7';i++)
                            c=c*8+(*p++-'0');
                        c&=255;
                    } else if (strchr("nrtbf",c)) return NULL;
                }
                text[n++]=(char)c;
            }
            if (p==end) return NULL;
            ++p;
        } else if (*p=='<') {
            ++p;
            int first=-1;
            while (p<end && *p!='>') {
                if (*p<=' ') { ++p; continue; }
                int d=hex_digit(*p++);
                if (d<0 || n==LABEL-1) return NULL;
                if (first<0) first=d;
                else { text[n++]=(char)(16*first+d); first=-1; }
            }
            if (p==end) return NULL;
            if (first>=0) text[n++]=(char)(16*first);
            ++p;
        } else return NULL;
        if (array) p=skip(p,end);
    } while (array && p<end && *p!=']');
    if (array && p==end) return NULL;
    for (int i=0;i<n;i++) if ((unsigned char)text[i]<32 || (unsigned char)text[i]>126) return NULL;
    text[n]=0;
    return p+array;
}

static int axis_path(const point *v, int n)
{
    if (n<4) return 0;
    /* Four monotone sides, including any collinear subdivisions. A
     * rectilinear outline can have notches or double back on itself. */
    int first=0,prev=0,turns=0;
    for (int i=0,j=n-1;i<n;j=i++) {
        float dx=v[i].x-v[j].x, dy=v[i].y-v[j].y;
        if (dx && dy) return 0;
        if (!dx && !dy) continue;
        int dir=dx ? (dx>0 ? 1 : -1) : (dy>0 ? 2 : -2);
        if (!first) first=dir;
        else if (dir==-prev) return 0;
        else turns+=dir!=prev;
        prev=dir;
    }
    return first!=-prev && turns+(first!=prev)==4;
}

static int path_command(part *job,const point *v,int n,int fill,int closed)
{
    if (n<(fill?3:2)) return 0;
    int box=(closed || fill) && axis_path(v,n);
    int type=fill ? (box ? RECT : POLY) : box ? FRAME : closed ? CLOSED_PATH : OPEN_PATH;
    command *c=push(job,type);
    if (!c) return 0;
    float x0=v[0].x,x1=x0,y0=v[0].y,y1=y0;
    int i=1;
    /* Reduce the bounds of the first eight vertices without four
     * serial min/max dependency chains. Handle any closing point below. */
#if defined(__AVX2__)
    if (n>=8) {
        __m256 a,b;
        memcpy(&a,v,sizeof(a));
        memcpy(&b,v+4,sizeof(b));
        __m256 lo=_mm256_min_ps(a,b),hi=_mm256_max_ps(a,b);
        __m128 l=_mm_min_ps(_mm256_castps256_ps128(lo),_mm256_extractf128_ps(lo,1));
        __m128 h=_mm_max_ps(_mm256_castps256_ps128(hi),_mm256_extractf128_ps(hi,1));
        l=_mm_min_ps(l,_mm_movehl_ps(l,l));
        h=_mm_max_ps(h,_mm_movehl_ps(h,h));
        x0=l[0]; y0=l[1]; x1=h[0]; y1=h[1];
        i=8;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (n>=8) {
        float32x4x2_t a=vld2q_f32(&v[0].x),b=vld2q_f32(&v[4].x);
        x0=vminvq_f32(vminq_f32(a.val[0],b.val[0]));
        x1=vmaxvq_f32(vmaxq_f32(a.val[0],b.val[0]));
        y0=vminvq_f32(vminq_f32(a.val[1],b.val[1]));
        y1=vmaxvq_f32(vmaxq_f32(a.val[1],b.val[1]));
        i=8;
    }
#endif
    for (;i<n;i++) {
        x0=lower(x0,v[i].x); x1=upper(x1,v[i].x);
        y0=lower(y0,v[i].y); y1=upper(y1,v[i].y);
    }
    c->x0=x0; c->x1=x1; c->y0=y0; c->y1=y1;
    c->n=n;
    if (type!=RECT && (type!=FRAME || job->keep_frames))
        memcpy(job->extra[job->n-1].pts,v,(size_t)n*sizeof(point));
    return 1;
}

static inline point map(gh_mat m,double x,double y)
{
    return (point){m.a*x+m.c*y+m.e,m.b*x+m.d*y+m.f};
}

#define TWO(a,b) (((a)<<8)|(b))
#define THREE(a,b,c) ((TWO(a,b)<<8)|(c))

#ifdef VECTOR_RECORDS
/* Long runs of paths commonly have the same syntax and field widths.
 * Derive a layout from the current input. Every byte of the next record
 * must match, except that a digit in a numeric field can be any digit.
 * A change of operator, whitespace, precision, etc. ends the run. */
enum { RECORD=512 };
typedef struct {
    uint8_t lo[RECORD], span[RECORD];
    int len;
} layout;

static inline int matches(const layout *r,const uint8_t *p,const uint8_t *end)
{
    if (end-p<r->len+31) return 0;
#if defined(__AVX2__)
    __m256i bad=_mm256_setzero_si256();
    for (int j=0;j<r->len;j+=32) {
        __m256i v=_mm256_loadu_si256((const __m256i *)(p+j));
        __m256i lo=_mm256_loadu_si256((const __m256i *)(r->lo+j));
        __m256i span=_mm256_loadu_si256((const __m256i *)(r->span+j));
        bad=_mm256_or_si256(bad,_mm256_subs_epu8(_mm256_sub_epi8(v,lo),span));
    }
    return _mm256_testz_si256(bad,bad);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    uint8x16_t bad=vdupq_n_u8(0);
    for (int j=0;j<r->len;j+=16) {
        uint8x16_t diff=vsubq_u8(vld1q_u8(p+j),vld1q_u8(r->lo+j));
        bad=vorrq_u8(bad,vcgtq_u8(diff,vld1q_u8(r->span+j)));
    }
    return !vmaxvq_u8(bad);
#endif
}

static void pattern(layout *r,const uint8_t *p,int len)
{
    r->len=len;
    for (int i=0;i<len;i++) {
        int variable=digit(p[i]);
        r->lo[i]=variable ? '0' : p[i];
        r->span[i]=variable ? 9 : 0;
    }
    memset(r->lo+len,0,(-len)&31);
    memset(r->span+len,255,(-len)&31);
}

#if defined(__AVX2__)
typedef struct { __m128i shuffle; int off; } field;

static inline __m128i field_groups(const uint8_t *p,const field *f)
{
    __m128i dig=_mm_sub_epi8(_mm_loadu_si128((const __m128i *)(p+f->off)),_mm_set1_epi8('0'));
    return groups(dig,f->shuffle);
}

static inline point read_point(gh_mat m,const uint8_t *p,const field *f)
{
    __m128i q=_mm_packs_epi32(field_groups(p,f),field_groups(p,f+1));
    __m128i num=_mm_madd_epi16(q,_mm_set1_epi32(0x00012710));
    __m128d units=_mm_cvtepi32_pd(_mm_shuffle_epi32(num,0xd8));
    __m128d frac=_mm_cvtepi32_pd(_mm_shuffle_epi32(num,0xdd));
    __m128d xy=units+frac*_mm_set1_pd(1.e-8);
    __m128d pos=xy*_mm_setr_pd(m.a,m.d)+_mm_setr_pd(m.e,m.f);
    point v;
    _mm_storel_epi64((__m128i *)&v,_mm_castps_si128(_mm_cvtpd_ps(pos)));
    return v;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
typedef struct { uint8x16_t shuffle; int off; } field;

static inline uint32x4_t field_groups(const uint8_t *p,const field *f)
{
    return groups(vsubq_u8(vld1q_u8(p+f->off),vdupq_n_u8('0')),f->shuffle);
}

static inline point read_point(gh_mat m,const uint8_t *p,const field *f)
{
    const uint32x4_t scale={10000,1,10000,1};
    uint32x4_t xy4=vpaddq_u32(vmulq_u32(field_groups(p,f),scale),
                              vmulq_u32(field_groups(p,f+1),scale));
    uint32x2_t x=vget_low_u32(xy4),y=vget_high_u32(xy4);
    float64x2_t whole=vcvtq_f64_u64(vmovl_u32(vzip1_u32(x,y)));
    float64x2_t frac=vcvtq_f64_u64(vmovl_u32(vzip2_u32(x,y)));
    float64x2_t xy=vfmaq_n_f64(whole,frac,1.e-8);
    float32x2_t v=vcvt_f32_f64(vfmaq_f64((float64x2_t){m.e,m.f},xy,(float64x2_t){m.a,m.d}));
    return (point){vget_lane_f32(v,0),vget_lane_f32(v,1)};
}
#endif

static inline double read_field(const uint8_t *p,const field *f)
{
    return decimal_value(field_groups(p,f));
}

/* Restrict the repeated path to nonnegative decimals and straight
 * segments. As in the general parser, curve controls must coincide with
 * an endpoint. Leave the last record to the parser so that a following
 * stroke or fill can still act on its open path. */
static const uint8_t *paths(part *job,const uint8_t *p,const uint8_t *end,gh_mat m,
                            point *v,int *count)
{
    if (m.b!=0 || m.c!=0) return p;
    layout r;
    field f[3+6*VERTICES];
    int next[VERTICES],n=0,k=0,fill=0,rect=0;
    const uint8_t *q=p,*limit=end-p<RECORD ? end : p+RECORD;
    size_t prefix=0;
    if (*q=='/') {
        q=match_name(q,limit,"DeviceRGB");
        if (!q) return p;
        prefix=(size_t)(q-p);
        q=skip(q,limit);
        if (limit-q<3 || q[0]!='c' || q[1]!='s' || q[2]>' ') return p;
        q=skip(q+2,limit);
    }
    for (;;) {
        int start=k;
        while (q<limit && digit(*q)) {
            if (k-start==6) return p;
            const uint8_t *s=q;
            while (q<limit && digit(*q)) ++q;
            int dot=q-s;
            if (dot>5 || q==limit || *q++!='.') return p;
            while (q<limit && digit(*q)) ++q;
            if (q==limit || q-s-dot>7 || *q>' ') return p;
            f[k++]=(field){decimal_shuffle(dot,q-s),s-p};
            q=skip(q,limit);
        }
        if (limit-q<4) return p;
        int args=k-start,op=*q++;
        if (op=='r' || op=='s') {
            op=TWO(op,*q++);
            if (op==TWO('s','c') && *q=='n') ++q;
        }
        if (*q>' ') return p;
        q=skip(q,limit);
        if (!start && args==3 && (op==TWO('r','g') || op==TWO('s','c'))) {
            if (*count) return p;
            fill=1;
            continue;
        }
        if (!start && args==4 && op==TWO('r','e')) { rect=1; break; }
        if (!n) {
            if (op!='m' || args!=2) return p;
        } else {
            int arity=op=='l' ? 2 : op=='c' ? 6 : op=='v' || op=='y' ? 4 : -1;
            if (args!=arity) return p;
        }
        next[n++]=k-2;
        if (q<limit && *q=='h') {
            if (q+1==limit || q[1]>' ') return p;
            q=skip(q+1,limit);
            if (!fill) break;
            if (q==limit || *q!='f') return p;
        }
        if (fill && q<limit && *q=='f') {
            if (q+1==limit || q[1]>' ') return p;
            q=skip(q+1,limit);
            break;
        }
        if (n==VERTICES) return p;
    }
    if (q==limit || (!rect && n<3) || (prefix && !fill)) return p;
    pattern(&r,p,q-p);
    if (prefix) {
        /* Numeric characters in name escapes are fixed, too. */
        memcpy(r.lo,p,prefix);
        memset(r.span,0,prefix);
    }
    while (matches(&r,q,end)) {
        if (*count) {
            if (!path_command(job,v,*count,0,1)) return NULL;
            *count=0;
        }
        if (rect) {
            double x=read_field(p,f),y=read_field(p,f+1);
            double u=x+read_field(p,f+2),z=y+read_field(p,f+3);
            v[0]=map(m,x,y); v[1]=map(m,u,y);
            v[2]=map(m,u,z); v[3]=map(m,x,z);
        } else {
            int at=3*fill;
            for (int i=0;i<n;i++) {
                int pos=next[i];
                v[i]=read_point(m,p,f+pos);
                for (;at<pos;at+=2) {
                    point c=read_point(m,p,f+at);
                    if ((c.x!=v[i].x || c.y!=v[i].y) &&
                        (c.x!=v[i-1].x || c.y!=v[i-1].y)) return NULL;
                }
                at+=2;
            }
        }
        if (!path_command(job,v,rect?4:n,fill,1)) return NULL;
        if (fill) {
            command *c=&job->cmd[job->n-1];
            if (c->type==RECT) { --job->n; return p; }
            c->type=COLOR_POLY;
            for (int i=0;i<3;i++) c->rgb.c[i]=lower(255,read_field(p,f+i)*255);
        }
        p=q;
        q+=r.len;
    }
    return p;
}

/* Reuse the text transform, but retain each label's actual glyphs. */
static const uint8_t *labels(part *job,const uint8_t *start,const uint8_t *x,const uint8_t *str,
                             const uint8_t *p,const uint8_t *end,gh_mat m,double y)
{
    if (*str=='[') str=skip(str+1,p);
    if (m.b || m.c || str==p || *str!='(' || !digit(*x)) return p;
    const command *prev=job->cmd+job->n-1;
    int n=prev->n;
    float a=prev->text.a,b=prev->text.b,c=prev->text.c,d=prev->text.d;
    if (b!=0 || c!=0 || fabsf(a)>=.75f || fabsf(d)>=.75f || p-str<n+2 || str[n+1]!=')' ||
        memcmp(str+1,job->extra[job->n-1].str,n)) return p;
    const uint8_t *q=skip(p,end);
    if (q-start>RECORD || end-q<q-start+31) return p;
    const uint8_t *z=x;
    while (z<str && digit(*z)) ++z;
    int dot=z-x;
    if (dot>5 || z==str || *z++!='.') return p;
    while (z<str && digit(*z)) ++z;
    if (z-x-dot>7) return p;
    layout r;
    pattern(&r,start,q-start);
    memcpy(r.lo,start,x-start);
    memset(r.span,0,x-start);
    memcpy(r.lo+(z-start),z,str-z);
    memset(r.span+(z-start),0,str-z);
    field f={decimal_shuffle(dot,z-x),x-start};
    /* Everything after the literal, including other array elements,
     * must remain identical. */
    memset(r.span+(str+1+n-start),0,q-(str+1+n));
    memcpy(r.lo+(str+1+n-start),str+1+n,q-(str+1+n));
    while (matches(&r,q,end)) {
        command *label=push(job,TEXT);
        if (!label) return NULL;
        point o=map(m,read_field(q,&f),y);
        label->x0=o.x; label->y0=o.y; label->n=n;
        label->text.a=a; label->text.b=b; label->text.c=c; label->text.d=d;
        char *dst=job->extra[job->n-1].str;
        memcpy(dst,q+(str+1-start),n);
        dst[n]=0;
        q+=r.len;
    }
    return q;
}
#endif

static int assign(drawing *,part *,state);

static const uint8_t *dash_op(part *job,const uint8_t *p,const uint8_t *end,double scale)
{
    double a[64],period=0,phase;
    int n=0;
    p=skip(p+1,end);
    while (p<end && *p!=']') {
        if (n==64 || !(p=number(p,end,&a[n])) || !(a[n]>=0)) return NULL;
        period+=a[n++];
        p=skip(p,end);
    }
    if (p==end || (n && !(period>0))) return NULL;
    p=skip(p+1,end);
    if (p==end || !(p=number(p,end,&phase)) || !(phase>=0)) return NULL;
    p=skip(p,end);
    if (p==end || *p!='d') return NULL;
    command *c=push(job,DASH);
    if (!c) return NULL;
    c->line.pattern=NULL;
    if (n) {
        size_t bytes=sizeof(dash)+(size_t)n*sizeof(double);
        if (job->pattern_bytes+bytes>(1u<<20)) return NULL;
        dash *d=malloc(bytes);
        if (!d) return NULL;
        job->pattern_bytes+=bytes;
        d->next=job->patterns;
        job->patterns=d;
        d->len=n;
        /* An odd array repeats twice before returning to an on interval. */
        d->phase=fmod(phase,period*(1+(n&1)))*scale;
        for (int i=0;i<n;i++) d->arr[i]=a[i]*scale;
        c->line.pattern=d;
    }
    return p+1;
}

static void parse(int index, void *ctx)
{
    drawing *d=ctx;
    part *job=d->jobs+index;
    job->ok=job->n=job->stack_ops=0;
    /* Solid frames need only their bounds. A restored state is only
     * known during the ordered pass, so retain its vertices as well. */
    job->keep_frames=d->st.pattern!=NULL;
    const uint8_t *p=job->start,*end=job->end;
    gh_mat m=d->m;
    double a[6],fs=0;
    int count=0,closed=0,n=0,bt=0,have_text=0,named=0,have_font=0;
    char text[LABEL];
    gh_mat tm=gh_mat_identity(),line=tm;
    point points[VERTICES];
#ifdef VECTOR_RECORDS
    const uint8_t *start=NULL,*arg[6],*x=NULL,*str=NULL;
    /* Track only the simple BT Tf Td/Tm Tj/TJ ET sequence for labels. */
    int phase=0;
#endif
    while ((p=skip(p,end))<end) {
#ifdef VECTOR_RECORDS
        if (!n && !bt && !named && (!count || closed) && end-p>=128 && (digit(*p) || *p=='/')) {
            p=paths(job,p,end,m,points,&count);
            if (!p) return;
        }
#endif
        if (digit(*p) || *p=='.' || *p=='+' || *p=='-') {
#ifdef VECTOR_RECORDS
            if (bt && n<6) arg[n]=p;
#endif
            if (n==6 || !(p=number(p,end,a+n))) return;
            ++n;
            continue;
        }
        if (*p=='/') {
            if (named || !(p=match_name(p,end,bt ? d->font : "DeviceRGB"))) return;
            named=1;
            continue;
        }
        if (*p=='[' && !bt) {
            if (n || !(p=dash_op(job,p,end,hypot(m.a,m.b)))) return;
            job->keep_frames=job->cmd[job->n-1].line.pattern!=NULL;
            continue;
        }
        if (*p=='[' || *p=='(' || *p=='<') {
#ifdef VECTOR_RECORDS
            if (phase==3 && !have_text) str=p;
            else phase=0;
#endif
            if (!bt || have_text || !(p=string_value(p,end,text))) return;
            have_text=1;
            continue;
        }
        int op=*p++;
        if (p<end && ((*p>='A' && *p<='Z') || (*p>='a' && *p<='z'))) {
            op=TWO(op,*p++);
            if (p<end && (*p=='n' || *p=='N')) op=TWO(op,*p++);
        }
#ifdef VECTOR_RECORDS
        if (op==TWO('B','T')) { start=p-2; str=NULL; phase=1; }
        else if (phase==1 && op==TWO('T','f')) phase=2;
        else if (phase==2 && ((op==TWO('T','d') && n==2) || (op==TWO('T','m') && n==6))) {
            x=arg[n-2]; phase=3;
        } else if (phase==3 && (op==TWO('T','J') || op==TWO('T','j'))) phase=4;
        else if (phase==4 && op==TWO('E','T') && str && x<str) {
            if (!(p=labels(job,start,x,str,p,end,m,line.f))) return;
            phase=0;
        } else phase=0;
#endif
        command *c;
        if (named!=(op==TWO('T','f') || op==TWO('c','s') || op==TWO('C','S'))) return;
        named=0;
        switch (op) {
        case 'q': case 'Q':
            if (n || bt || !push(job,op=='q' ? SAVE : RESTORE)) return;
            if (op=='Q') job->keep_frames=1;
            break;
        case 'J': case 'j':
            if (n!=1 || !(a[0]==0 || a[0]==1 || a[0]==2) ||
                !(c=push(job,op=='J' ? LINE_CAP : LINE_JOIN))) return;
            c->n=(int)a[0];
            break;
        case 'w':
            if (n!=1 || a[0]<0 || !(c=push(job,WIDTH))) return;
            c->width=a[0]*hypot(m.a,m.b);
            break;
        case TWO('c','s'): case TWO('C','S'):
            if (n || !(c=push(job,op==TWO('c','s') ? FILL : STROKE))) return;
            c->rgb=(color){0};
            break;
        case TWO('r','g'): case TWO('s','c'): case THREE('s','c','n'):
        case TWO('R','G'): case TWO('S','C'): case THREE('S','C','N'):
            if (n!=3 || !(c=push(job,(op & 32) ? FILL : STROKE))) return;
            for (int k=0;k<3;k++) c->rgb.c[k]=lower(255,upper(0,a[k]*255));
            break;
        case TWO('r','e'): case 'm':
            if (count && !path_command(job,points,count,0,closed)) return;
            if (op=='m') {
                if (n!=2) return;
                points[0]=map(m,a[0],a[1]);
                count=1;
                closed=0;
            } else {
                if (n!=4) return;
                points[0]=map(m,a[0],a[1]);
                points[1]=map(m,a[0]+a[2],a[1]);
                points[2]=map(m,a[0]+a[2],a[1]+a[3]);
                points[3]=map(m,a[0],a[1]+a[3]);
                count=4;
                closed=1;
            }
            break;
        case 'l': case 'c': case 'v': case 'y': {
            if (!count || count==VERTICES || closed ||
                n!=(op=='l' ? 2 : op=='c' ? 6 : 4)) return;
            point next=map(m,a[n-2],a[n-1]);
            /* v has implicit P1=current, y has implicit P2=P3. Each
             * explicit control must also be an endpoint for this exact
             * straight-segment reduction, for fills as well as strokes. */
            for (int j=0;j<n-2;j+=2) {
                point control=map(m,a[j],a[j+1]);
                if ((control.x!=next.x || control.y!=next.y) &&
                    (control.x!=points[count-1].x || control.y!=points[count-1].y)) return;
            }
            points[count++]=next;
            break;
        }
        case 'h':
            if (!count || n) return;
            closed=1;
            break;
        case 's': case 'S': case 'f':
            if (n || (op=='f' && !count) ||
                (count && !path_command(job,points,count,op=='f',closed || op=='s'))) return;
            if (op!='f' && !push(job,END_STROKE)) return;
            count=closed=0;
            break;
        case TWO('B','T'):
            if (bt || n) return;
            bt=1;
            have_font=0;
            tm=line=gh_mat_identity();
            break;
        case TWO('T','f'):
            if (n!=1 || !bt) return;
            fs=a[0];
            have_font=1;
            break;
        case TWO('T','d'):
            if (n!=2 || !bt) return;
            tm=line=gh_mat_mul((gh_mat){1,0,0,1,a[0],a[1]},line);
            break;
        case TWO('T','m'):
            if (n!=6 || !bt) return;
            tm=line=(gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]};
            break;
        case TWO('T','J'): case TWO('T','j'): {
            if (n || !bt || !have_font || !have_text || !(c=push(job,TEXT))) return;
            gh_mat mat=gh_mat_mul((gh_mat){fs,0,0,fs,0,0},gh_mat_mul(tm,m));
            if (!(fabs(mat.a)+fabs(mat.b)+fabs(mat.c)+fabs(mat.d)<1e6 &&
                  fabs(mat.e)+fabs(mat.f)<1e12)) return;
            c->x0=mat.e; c->y0=mat.f; c->n=(int)strlen(text);
            c->text.a=mat.a; c->text.b=mat.b; c->text.c=mat.c; c->text.d=mat.d;
            memcpy(job->extra[job->n-1].str,text,(size_t)c->n+1);
            double advance=0;
            for (int i=0;i<c->n;i++) advance+=d->advance[(unsigned char)text[i]];
            tm=gh_mat_mul((gh_mat){1,0,0,1,advance*fs,0},tm);
            have_text=0;
            break;
        }
        case TWO('E','T'):
            if (!bt || n || have_text) return;
            bt=0;
            break;
        default: return;
        }
        n=0;
    }
    if (count && (!closed || !path_command(job,points,count,0,1))) return;
    if (!n && !bt && !named) job->ok=job->stack_ops || assign(d,job,d->st);
}

/* Most slices inherit the state of the previous batch. Assign their
 * paints directly on the parsing worker. A slice containing q/Q, or one
 * starting with a different state, is replayed by the ordered prefix pass.
 * Only that serial pass ever reads or writes the graphics stack. */
static int assign(drawing *d,part *job,state st)
{
    int words=(job->n+31)/32;
    if (words) memset(job->owners,0,(size_t)words*d->workers*sizeof(uint32_t));
    job->painted=job->needs=job->changes=job->requires_empty=0;
    job->pending=-1;
    for (int j=0;j<job->n;j++) {
        command *c=job->cmd+j;
        float left,right;
        /* A completed subpath was tentatively emitted as a stroke. Only
         * further subpaths and a stroke operator can confirm that choice. */
        if (job->pending!=0 && c->type!=FRAME && c->type!=OPEN_PATH &&
            c->type!=CLOSED_PATH && c->type!=END_STROKE) {
            if (job->pending==1) return 0;
            job->requires_empty=1;
            job->pending=0;
        }
        switch (c->type) {
        case SAVE:
            if (d->depth>=64) return 0;
            d->stack[d->depth++]=st;
            continue;
        case RESTORE:
            if (!d->depth) return 0;
            st=d->stack[--d->depth];
            continue;
        case FILL: job->changes|=INK; st.fill=c->rgb; continue;
        case STROKE: job->changes|=PEN; st.stroke=c->rgb; continue;
        case WIDTH: job->changes|=SIZE; st.width=c->width; continue;
        case DASH: job->changes|=PATTERN; st.pattern=c->line.pattern; continue;
        case LINE_CAP: job->changes|=CAP; st.cap=c->n; continue;
        case LINE_JOIN: job->changes|=JOIN; st.join=c->n; continue;
        case END_STROKE: job->pending=0; continue;
        case COLOR_POLY:
            job->changes|=INK;
            st.fill=c->rgb;
            left=c->x0;
            right=c->x1;
            break;
        case FRAME: case OPEN_PATH: case CLOSED_PATH:
            job->needs|=(PEN|SIZE|PATTERN|CAP|JOIN)&~job->changes;
            job->pending=1;
            c->width=st.width>0 ? st.width : 1;
            c->rgb=st.stroke;
            c->line.pattern=st.pattern;
            c->line.cap=st.cap;
            c->line.join=st.join;
            left=c->x0-c->width*.5f;
            right=c->x1+c->width*.5f;
            if (!st.join && c->type!=FRAME) { left-=5*c->width; right+=5*c->width; }
            else if (st.cap==2) { left-=c->width; right+=c->width; }
            break;
        case TEXT: case SMALL_TEXT:
            job->needs|=INK&~job->changes;
            c->rgb=st.fill;
            c->width=c->text.b==0 ? fabsf(c->text.a) : hypotf(c->text.a,c->text.b);
            if (c->text.a>0 && c->text.b==0 && c->text.c==0 && c->width<.75f && fabsf(c->text.d)<.75f)
                c->type=SMALL_TEXT;
            left=c->x0+lower(0,c->text.a*c->n*1.016f)-fabsf(c->text.c);
            right=c->x0+upper(0,c->text.a*c->n*1.016f)+fabsf(c->text.c);
            break;
        default:
            job->needs|=INK&~job->changes;
            c->rgb=st.fill;
            left=c->x0;
            right=c->x1;
        }
        if (!(left<d->w && right>0)) continue;
        int first=d->owner[(int)upper(0,left)];
        int last=d->owner[(int)ceilf(lower(d->w,right))-1];
        for (int k=first;k<=last;k++)
            job->owners[k*words+(j>>5)] |= UINT32_C(1)<<(j&31);
        job->painted=1;
    }
    job->result=st;
    return 1;
}

static int distribute(drawing *d)
{
    state initial=d->st;
    for (int i=0;i<d->parts;i++) {
        part *job=d->jobs+i;
        if (!job->ok) return 0;
        /* Only a dash enabled in an earlier slice of this batch can
         * invalidate the solid-frame assumption. Its source is still
         * available here, before the next bank is submitted for drawing. */
        if (!initial.pattern && d->st.pattern && (job->stack_ops || (job->needs&PATTERN))) {
            parse(i,d);
            if (!job->ok) return 0;
        }
        if (job->stack_ops ||
            ((job->needs&PATTERN) && initial.pattern!=d->st.pattern) ||
            ((job->needs&CAP) && initial.cap!=d->st.cap) ||
            ((job->needs&JOIN) && initial.join!=d->st.join) ||
            ((job->needs&SIZE) && initial.width!=d->st.width) ||
            ((job->needs&INK) && memcmp(&initial.fill,&d->st.fill,sizeof(color))) ||
            ((job->needs&PEN) && memcmp(&initial.stroke,&d->st.stroke,sizeof(color)))) {
            if (!assign(d,job,d->st)) return 0;
        } else {
            if (!(job->changes&PATTERN)) job->result.pattern=d->st.pattern;
            if (!(job->changes&CAP)) job->result.cap=d->st.cap;
            if (!(job->changes&JOIN)) job->result.join=d->st.join;
            if (!(job->changes&SIZE)) job->result.width=d->st.width;
            if (!(job->changes&INK)) job->result.fill=d->st.fill;
            if (!(job->changes&PEN)) job->result.stroke=d->st.stroke;
        }
        if (job->requires_empty && d->pending) return 0;
        d->st=job->result;
        d->painted|=job->painted;
        if (job->pending>=0) d->pending=job->pending;
    }
    return 1;
}

typedef struct {
    int l,r,w,h;
    uint8_t *dst;
    int64_t budget;
} strip;

static inline void mix(uint8_t *p, color rgb, float coverage)
{
    /* Both endpoints are in [0,255] and coverage is in [0,1]. */
    for (int i=0;i<3;i++) p[i]=(uint8_t)(p[i]+coverage*(rgb.c[i]-p[i])+.5f);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
/* Wide horizontal interiors have constant coverage, including the
 * fractional top and bottom rows of strokes. Keep both edge pixels
 * in the ordinary box loop. */
static inline uint8x8_t mix8(uint8x8_t pixels,float ink,float a)
{
    uint16x8_t x=vmovl_u8(pixels);
    float32x4_t lo=vcvtq_f32_u32(vmovl_u16(vget_low_u16(x)));
    float32x4_t hi=vcvtq_f32_u32(vmovl_high_u16(x));
    float32x4_t c=vdupq_n_f32(ink);
    lo=vfmaq_n_f32(lo,vsubq_f32(c,lo),a);
    hi=vfmaq_n_f32(hi,vsubq_f32(c,hi),a);
    return vmovn_u16(vcombine_u16(vmovn_u32(vcvtaq_u32_f32(lo)),vmovn_u32(vcvtaq_u32_f32(hi))));
}

static inline void span8(uint8_t *p,int n,color rgb,float a)
{
    if (a==1) {
        uint8x8x3_t paint;
        for (int k=0;k<3;k++) paint.val[k]=vdup_n_u8(round_byte(rgb.c[k]));
        for (int i=0;i<n;i+=8) vst3_u8(p+3*i,paint);
    } else {
        for (int i=0;i<n;i+=8) {
            uint8x8x3_t paint=vld3_u8(p+3*i);
            for (int k=0;k<3;k++) paint.val[k]=mix8(paint.val[k],rgb.c[k],a);
            vst3_u8(p+3*i,paint);
        }
    }
}
#endif

static inline void box(strip *s,float x0,float y0,float x1,float y1,color rgb,float opacity)
{
    x0=upper(x0,s->l); x1=lower(x1,s->r);
    y0=upper(y0,0); y1=lower(y1,s->h);
    if (!(x0<x1 && y0<y1)) return;
    s->budget-=(int64_t)((int)x1-(int)x0+1)*((int)y1-(int)y0+1);
    if (s->budget<0) return;
    int ix=(int)x0, iy=(int)y0;
    if (x1<=ix+1 && y1<=iy+1) {
        mix(s->dst+3*(iy*s->w+ix),rgb,opacity*(y1-y0)*(x1-x0));
        return;
    }
    for (int y=iy;y<y1;y++) {
        float a=opacity*(lower(y+1,y1)-upper(y,y0));
        uint8_t *p=s->dst+3*(y*s->w+(int)x0);
        int x=(int)x0;
#if defined(__AVX2__)
        if (a==1 && x1-x0>=16) {
            if (x<x0) { mix(p,rgb,x+1-x0); x++; p+=3; }
            uint8_t r=round_byte(rgb.c[0]),g=round_byte(rgb.c[1]),b=round_byte(rgb.c[2]);
            __m128i v=_mm_setr_epi8(r,g,b,r,g,b,r,g,b,r,g,b,r,g,b,r);
            for (;x+16<=(int)x1;x+=16,p+=48) {
                _mm_storeu_si128((__m128i *)p,v);
                _mm_storeu_si128((__m128i *)(p+16),_mm_setr_epi8(g,b,r,g,b,r,g,b,r,g,b,r,g,b,r,g));
                _mm_storeu_si128((__m128i *)(p+32),_mm_setr_epi8(b,r,g,b,r,g,b,r,g,b,r,g,b,r,g,b));
            }
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (x1-x0>=8) {
            if (x<x0) { mix(p,rgb,a*(x+1-x0)); x++; p+=3; }
            int n=((int)x1-x)&~7;
            span8(p,n,rgb,a);
            p+=3*n;
            x+=n;
        }
#endif
        for (;x<x1;x++,p+=3) mix(p,rgb,a*(lower(x+1,x1)-upper(x,x0)));
    }
}

/* A tiny frame often straddles a single grid intersection. When none
 * of its sides straddles that intersection in the thickness direction,
 * each corner pixel sees exactly two ordered blends. */
#ifndef VECTOR_RECORDS
static inline void corner(uint8_t *p,color rgb,float horizontal,float vertical)
{
    for (int i=0;i<3;i++) {
        float t=(int)(p[i]+horizontal*(rgb.c[i]-p[i])+.5f);
        p[i]=(uint8_t)(t+vertical*(rgb.c[i]-t)+.5f);
    }
}
#endif

/* Two adjacent RGB corners. A partial load/store is important at the
 * right edge of the strip, which belongs to another drawing task. */
static inline void corners(uint8_t *dst,color rgb,float h0,float h1,float v0,float v1)
{
#if defined(__AVX2__)
    uint64_t pair=0;
    memcpy(&pair,dst,6);
    __m256 b=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(pair)));
    __m256 ink=_mm256_setr_ps(rgb.c[0],rgb.c[1],rgb.c[2],rgb.c[0],rgb.c[1],rgb.c[2],0,0);
    __m256 h=_mm256_setr_ps(h0,h0,h0,h1,h1,h1,0,0),v=_mm256_setr_ps(v0,v0,v0,v1,v1,v1,0,0);
    b=_mm256_floor_ps(b+h*(ink-b)+_mm256_set1_ps(.5f));
    __m256i p=_mm256_cvttps_epi32(b+v*(ink-b)+_mm256_set1_ps(.5f));
    __m128i w=_mm_packus_epi32(_mm256_castsi256_si128(p),_mm256_extracti128_si256(p,1));
    pair=_mm_cvtsi128_si64(_mm_packus_epi16(w,w));
    memcpy(dst,&pair,6);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    uint8x8_t pair=vdup_n_u8(0);
    memcpy(&pair,dst,6);
    uint16x8_t words=vmovl_u8(pair);
    float32x4_t a=vcvtq_f32_u32(vmovl_u16(vget_low_u16(words)));
    float32x4_t b=vcvtq_f32_u32(vmovl_high_u16(words));
    float32x4_t i={rgb.c[0],rgb.c[1],rgb.c[2],rgb.c[0]},j=vextq_f32(i,i,1);
    a=vrndaq_f32(vfmaq_f32(a,vsubq_f32(i,a),(float32x4_t){h0,h0,h0,h1}));
    b=vrndaq_f32(vfmaq_n_f32(b,vsubq_f32(j,b),h1));
    a=vfmaq_f32(a,vsubq_f32(i,a),(float32x4_t){v0,v0,v0,v1});
    b=vfmaq_n_f32(b,vsubq_f32(j,b),v1);
    pair=vmovn_u16(vcombine_u16(vmovn_u32(vcvtaq_u32_f32(a)),vmovn_u32(vcvtaq_u32_f32(b))));
    memcpy(dst,&pair,6);
#else
    corner(dst,rgb,h0,v0);
    corner(dst+3,rgb,h1,v1);
#endif
}

static inline void frame(strip *s, command *c)
{
    float r=c->width*.5f;
    float x=c->x0,y=c->y0,u=c->x1,v=c->y1;
    if (u-x<=2*r || v-y<=2*r) {
        box(s,x-r,y-r,u+r,v+r,c->rgb,1);
        return;
    }
    float left=x-r,right=u+r,top=y-r,bottom=v+r;
    if (left>=s->l && right<=s->r && top>=0 && bottom<=s->h) {
        int i=(int)left+1,j=(int)top+1;
        if (x+r<=i && u-r>=i && right<=i+1 && y+r<=j && v-r>=j && bottom<=j+1 &&
            right>i && bottom>j) {
            s->budget-=8;
            if (s->budget<0) return;
            uint8_t *p=s->dst+3*((j-1)*s->w+i-1);
            float l=x+r-left,h=y+r-top,w=right-(u-r),b=bottom-(v-r);
            corners(p,c->rgb,h*(i-left),h*(right-i),l*(j-(y+r)),w*(j-(y+r)));
            p+=3*s->w;
            corners(p,c->rgb,b*(i-left),b*(right-i),l*(v-r-j),w*(v-r-j));
            return;
        }
    }
    box(s,x-r,y-r,u+r,y+r,c->rgb,1);
    box(s,x-r,v-r,u+r,v+r,c->rgb,1);
    box(s,x-r,y+r,x+r,v-r,c->rgb,1);
    box(s,u-r,y+r,u+r,v-r,c->rgb,1);
}

static inline int clip(point *dst,const point *p,int n,int axis,float limit,int side)
{
    if (!n) return 0;
    int count=0;
    point a=p[n-1];
    float u=((axis ? a.y : a.x)-limit)*side;
    for (int i=0;i<n;i++) {
        point b=p[i];
        float v=((axis ? b.y : b.x)-limit)*side;
        if ((u<0)!=(v<0)) {
            float t=u/(u-v);
            dst[count++]=(point){a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)};
        }
        if (v>=0) dst[count++]=b;
        a=b;
        u=v;
    }
    return count;
}

static inline float area(const point *v,int n)
{
    float sum=0;
    /* Translate to the first vertex to retain precision for subpixel faces. */
    for (int i=2;i<n;i++)
        sum+=(v[i-1].x-v[0].x)*(v[i].y-v[0].y)-(v[i-1].y-v[0].y)*(v[i].x-v[0].x);
    return lower(1,.5f*fabsf(sum));
}

/* When a polygon covers at most two rows and columns, split it once at
 * each crossing instead of clipping the two halves independently. */
static inline int split(point *lo,point *hi,const point *p,int n,int axis,float limit,int *nh)
{
    int l=0,h=0;
    point a=p[n-1];
    float u=(axis ? a.y : a.x)-limit;
    for (int i=0;i<n;i++) {
        point b=p[i];
        float v=(axis ? b.y : b.x)-limit;
        if ((u<0 && v>0) || (u>0 && v<0)) {
            float t=u/(u-v);
            point cut={a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)};
            lo[l++]=hi[h++]=cut;
        }
        if (v<=0) lo[l++]=b;
        if (v>=0) hi[h++]=b;
        a=b;
        u=v;
    }
    *nh=h;
    return l;
}

static inline void column(strip *s,const point *p,int n,int x,int y,color rgb,int two)
{
    if (n<3) return;
    uint8_t *dst=s->dst+3*(y*s->w+x);
    if (two) {
        point a[4*VERTICES],b[4*VERTICES];
        int k;
        int l=split(a,b,p,n,1,y+1,&k);
        if (l>=3) mix(dst,rgb,area(a,l));
        if (k>=3) mix(dst+s->w*3,rgb,area(b,k));
    } else mix(dst,rgb,area(p,n));
}

static inline void polygon(strip *s,command *c,const point *pts)
{
    float x0=upper(s->l,c->x0),x1=lower(s->r,c->x1);
    float y0=upper(0,c->y0),y1=lower(s->h,c->y1);
    if (!(x0<x1 && y0<y1)) return;
    s->budget-=(int64_t)((int)x1-(int)x0+1)*((int)y1-(int)y0+1);
    if (s->budget<0) return;
    int ix=(int)x0,iy=(int)y0;
    if (c->x0>=ix && c->y0>=iy && c->x1<=ix+2 && c->y1<=iy+2 &&
        c->x1<=s->r && c->y1<=s->h) {
        int two=c->y1>iy+1;
        if (c->x1>ix+1) {
            point a[2*VERTICES],b[2*VERTICES];
            int k;
            int l=split(a,b,pts,c->n,0,ix+1,&k);
            column(s,a,l,ix,iy,c->rgb,two);
            column(s,b,k,ix+1,iy,c->rgb,two);
        } else column(s,pts,c->n,ix,iy,c->rgb,two);
        return;
    }
    point a[2*VERTICES],b[4*VERTICES],u[8*VERTICES],v[16*VERTICES];
    for (int x=(int)x0;x<x1;x++) {
        const point *p=pts;
        int n=c->n;
        if (c->x0<x) { n=clip(a,p,n,0,x,1); p=a; }
        if (c->x1>x+1) { n=clip(b,p,n,0,x+1,-1); p=b; }
        if (n<3) continue;
        for (int y=(int)y0;y<y1;y++) {
            const point *q=p;
            int m=n;
            if (c->y0<y) { m=clip(u,q,m,1,y,1); q=u; }
            if (c->y1>y+1) { m=clip(v,q,m,1,y+1,-1); q=v; }
            if (m>=3) mix(s->dst+3*(y*s->w+x),c->rgb,area(q,m));
        }
    }
}

static inline point offset(point a,point dir,double t)
{
    return (point){a.x+t*dir.x,a.y+t*dir.y};
}

static void stroke_polygon(strip *s,color rgb,const point *v,int n)
{
    command poly={.rgb=rgb,.n=n,.x0=v[0].x,.x1=v[0].x,.y0=v[0].y,.y1=v[0].y};
    for (int i=1;i<n;i++) {
        poly.x0=lower(poly.x0,v[i].x); poly.x1=upper(poly.x1,v[i].x);
        poly.y0=lower(poly.y0,v[i].y); poly.y1=upper(poly.y1,v[i].y);
    }
    polygon(s,&poly,v);
}

/* A transformed bitmap run is a parallelogram, not the bounding box
 * of its diagonal. Use the same strip-clipped polygon integrator. */
void gh_fast_glyph_quad(uint8_t *out,int w,int h,int left,int right,const uint8_t *ink,
                        gh_mat m,double x,double y,double u,double v)
{
    strip s={.dst=out,.w=w,.h=h,.l=left,.r=right,.budget=INT64_MAX};
    point p[]={map(m,x,y),map(m,u,y),map(m,u,v),map(m,x,v)};
    stroke_polygon(&s,(color){{ink[0],ink[1],ink[2]}},p,4);
}

/* Accumulate the area of subpixel glyphs before quantizing the pixel.
 * Spaces advance the pen without adding ink. */
static void small_text(strip *s,const drawing *d,const command *c,const char *str)
{
    float y=c->y0,v=y+.714f*c->text.d,x=c->x0;
    if (x>=s->r || x+c->n<s->l || lower(y,v)>=s->h || upper(y,v)<=0) return;
    int col=(int)floorf(x);
    float sum=0;
    for (int i=0;i<c->n;i++) {
        unsigned ch=(unsigned char)str[i];
        float next=x+c->text.a*d->advance[ch],ink=d->density[ch];
        if (next>col+1) {
            sum+=(col+1-x)*ink;
            if (sum>0) box(s,col,lower(y,v),col+1,upper(y,v),c->rgb,sum);
            ++col;
            sum=(next-col)*ink;
        } else sum+=(next-x)*ink;
        x=next;
    }
    if (sum>0) box(s,col,lower(y,v),col+1,upper(y,v),c->rgb,sum);
}

/* A butt-ended piece. Projecting caps simply extend it by a radius. */
static inline void piece(strip *s,point a,point b,point dir,float r,color rgb)
{
    if (!dir.x) box(s,a.x-r,lower(a.y,b.y),a.x+r,upper(a.y,b.y),rgb,1);
    else if (!dir.y) box(s,lower(a.x,b.x),a.y-r,upper(a.x,b.x),a.y+r,rgb,1);
    else {
        point normal={-dir.y,dir.x};
        point v[]={offset(a,normal,r),offset(b,normal,r),offset(b,normal,-r),offset(a,normal,-r)};
        stroke_polygon(s,rgb,v,4);
    }
}

static void disc(strip *s,point a,float r,color rgb)
{
    float l=upper(s->l,a.x-r),u=lower(s->r,a.x+r);
    float t=upper(0,a.y-r),b=lower(s->h,a.y+r);
    if (!(l<u && t<b)) return;
    s->budget-=(int64_t)((int)u-(int)l+1)*((int)b-(int)t+1);
    if (s->budget<0) return;
    for (int y=(int)t;y<b;y++) for (int x=(int)l;x<u;x++) {
        float dx=x+.5f-a.x,dy=y+.5f-a.y;
        float f=r+.5f-sqrtf(dx*dx+dy*dy);
        if (f>0) mix(s->dst+3*(y*s->w+x),rgb,lower(1,f));
    }
}

static inline void cap_end(strip *s,const command *c,point a,point dir,float r)
{
    if (c->line.cap==1) disc(s,a,fabsf(r),c->rgb);
    else if (c->line.cap==2) piece(s,a,offset(a,dir,r),dir,fabsf(r),c->rgb);
}

static void join_edges(strip *s,const command *c,point a,point in,point out,float r)
{
    if (c->line.join==1) { disc(s,a,r,c->rgb); return; }
    float cross=in.x*out.y-in.y*out.x;
    if (!cross) return;
    float t=cross<0 ? -r : r;
    point n={in.y,-in.x},m={out.y,-out.x};
    point v[4]={a,offset(a,n,t),offset(a,m,t)};
    float den=1+in.x*out.x+in.y*out.y;
    if (!c->line.join && den>=.02f) { /* default miter limit of 10 */
        v[3]=v[2];
        v[2]=offset(a,(point){n.x+m.x,n.y+m.y},t/den);
        stroke_polygon(s,c->rgb,v,4);
    } else stroke_polygon(s,c->rgb,v,3);
}

/* Restart the phase at each moveto, never at a vertex. Defer the two
 * ends at the seam so a single dash crossing closepath gets a join. */
static void stroke_path(strip *s,const command *c,const point *v)
{
    const dash *d=c->line.pattern;
    int closed=c->type!=OPEN_PATH,idx=0,on=1;
    double remain=INFINITY;
    if (d) {
        double phase=d->phase;
        remain=d->arr[0];
        while (phase>0 && phase>=remain) {
            if (--s->budget<0) return;
            phase-=remain;
            idx=(idx+1)%d->len;
            on^=1;
            remain=d->arr[idx];
        }
        remain-=phase;
    }
    float r=c->width*.5f;
    point first={0},prev={0},a=v[0];
    int seen=0,starts=0,ends=0;
    for (int i=1;i<c->n+closed;i++) {
        point b=v[i==c->n ? 0 : i];
        double dx=(double)b.x-a.x,dy=(double)b.y-a.y;
        double len=dx==0 ? fabs(dy) : dy==0 ? fabs(dx) : hypot(dx,dy);
        if (!len) continue;
        point dir={dx/len,dy/len};
        if (!seen) { first=dir; starts=on; }
        else if (ends && on && remain>0) join_edges(s,c,a,prev,dir,r);
        else if (ends) cap_end(s,c,a,prev,r);
        double at=0;
        do {
            if (--s->budget<0) return; /* Includes zero-length dash elements. */
            double take=fmin(remain,len-at);
            int boundary=take==remain,last=take==len-at;
            if (on) {
                point p=at==0 ? a : offset(a,dir,at);
                point q=last ? b : offset(a,dir,at+take);
                if (at>0 || (seen && !ends)) cap_end(s,c,p,dir,-r);
                if (take>0) piece(s,p,q,dir,r,c->rgb);
                if (boundary && !last) cap_end(s,c,q,dir,r);
            }
            ends=on && (!boundary || last);
            if (boundary) {
                idx=(idx+1)%d->len;
                remain=d->arr[idx];
                on^=1;
            } else remain-=take;
            if (last) break;
            at+=take;
        } while (at<len);
        seen=1;
        prev=dir;
        a=b;
    }
    if (!seen) {
        if (on && c->line.cap==1) disc(s,a,r,c->rgb);
    } else if (closed && starts && ends) join_edges(s,c,a,prev,first,r);
    else {
        if (starts) cap_end(s,c,v[0],first,-r);
        if (ends) cap_end(s,c,a,prev,r);
    }
}

static void draw(int idx,void *ctx)
{
    drawing *d=ctx;
    strip s={.l=(d->w*idx+d->workers-1)/d->workers,
             .r=(d->w*(idx+1)+d->workers-1)/d->workers,.w=d->w,.h=d->h,.dst=d->rgb,
             .budget=16000000+(int64_t)d->w*d->h};
    for (int i=0;i<d->nprev;i++) {
        part *job=d->prev+i;
        int words=(job->n+31)/32;
        for (int w=0;w<words;w++) {
            uint32_t bits=job->owners[idx*words+w];
            while (bits) {
                int j=32*w+__builtin_ctz(bits);
                bits&=bits-1;
                command *c=job->cmd+j;
                if (c->type==RECT) box(&s,c->x0,c->y0,c->x1,c->y1,c->rgb,1);
                else if (c->type==FRAME && !c->line.pattern) {
                    if (!c->line.join || c->width<.5f) frame(&s,c);
                    else {
                        point corners[]={{c->x0,c->y0},{c->x1,c->y0},{c->x1,c->y1},{c->x0,c->y1}};
                        command rect=*c;
                        rect.n=4;
                        stroke_path(&s,&rect,corners);
                    }
                }
                else if (c->type==FRAME || c->type==OPEN_PATH || c->type==CLOSED_PATH)
                    stroke_path(&s,c,job->extra[j].pts);
                else if (c->type==POLY || c->type==COLOR_POLY) polygon(&s,c,job->extra[j].pts);
                else if (c->type==SMALL_TEXT) small_text(&s,d,c,job->extra[j].str);
                else {
                    uint8_t ink[3];
                    for (int k=0;k<3;k++) ink[k]=round_byte(c->rgb.c[k]);
                    float height=fabsf(c->text.b)*c->n*1.016f+fabsf(c->text.d);
                    float width=fabsf(c->text.a)*c->n*1.016f+fabsf(c->text.c);
                    double extent=lower(d->h,height)*lower(s.r-s.l,width);
                    s.budget-=(int64_t)extent;
                    if (s.budget>=0) {
                        gh_mat m={c->text.a,c->text.b,c->text.c,c->text.d,c->x0,c->y0};
                        gh_fast_label_clip(s.dst,s.w,s.h,m,job->extra[j].str,ink,s.l,s.r);
                    }
                }
                if (s.budget<0) { d->failed[idx]=1; return; }
            }
        }
    }
}

/* Split after complete subpaths, paint operations or text objects. Never
 * split between a closepath/rectangle and its explicit fill or stroke. */
static const uint8_t *boundary(const uint8_t *p,const uint8_t *end)
{
    for (;end-p>=4;p++) {
#if defined(__AVX2__)
        /* Skip spans without a possible subpath or object terminator. */
        if (end-p>=35) {
            __m128i ops=_mm_setr_epi8(0,0,'r','s',0,'e','f',0,'h',0,0,0,0,0,0,0);
            __m256i c=_mm256_or_si256(_mm256_loadu_si256((const __m256i *)(p+1)),_mm256_set1_epi8(32));
            __m256i want=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(ops),c);
            unsigned hits=_mm256_movemask_epi8(_mm256_cmpeq_epi8(want,c));
            if (!hits) { p+=31; continue; }
            p+=__builtin_ctz(hits);
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (end-p>=19) {
            const uint8x16_t ops={0,0,'r','s',0,'e','f',0,'h',0,0,0,0,0,0,0};
            uint8x16_t c=vorrq_u8(vld1q_u8(p+1),vdupq_n_u8(32));
            uint8x16_t want=vqtbl1q_u8(ops,vandq_u8(c,vdupq_n_u8(15)));
            uint64_t hits=nibble_mask(vceqq_u8(want,c));
            if (!hits) { p+=15; continue; }
            p+=__builtin_ctzll(hits)/4;
        }
#endif
        if (*p>' ') continue;
        const uint8_t *op=p+1;
        if ((op[0]=='E' && op[1]=='T') || (op[0]=='r' && op[1]=='e')) {
            if (op[2]>' ') continue;
            p=op+2;
        } else if ((*op=='h' || *op=='f' || *op=='S' || *op=='s') && op[1]<=' ') p=op+1;
        else continue;
        if (*op=='h' || *op=='r') {
            const uint8_t *q=skip(p,end);
            if (q==end) break;
            if (*q=='S' || *q=='s' || *q=='f') {
                if (q+1<end && q[1]<=' ') return q+1;
                continue;
            }
        }
        return p;
    }
    return end;
}

/* Rasterize the preceding slice and parse the next one on the same
 * pool. Two command banks keep their lifetimes independent. Each pool
 * barrier completes a whole paint pass before the following one starts. */
static void pipeline(int index,void *ctx)
{
    drawing *d=ctx;
    if (d->nprev) {
        if (index<d->workers) { draw(index,d); return; }
        index-=d->workers;
    }
    parse(index,d);
}

static int batch(drawing *d,const uint8_t *p,size_t len,size_t prefix)
{
    const uint8_t *end=p+len;
    d->parts=0;
    if (prefix) {
        d->jobs[0].start=d->buf;
        d->jobs[0].end=d->buf+prefix;
        ++d->parts;
    }
    /* The joined tail already occupies one slot. Start with full-sized
     * records, then halve the last slices to shorten the barrier tail. */
    size_t slices=(len>=2u*1024*1024 ? PARTS : 32)-d->parts-4;
    size_t step=(len+slices-1)/slices;
    if (step<16384) step=16384;
    while (p<end) {
        part *j=d->jobs+d->parts++;
        j->start=p;
        size_t chunk=step;
        if ((size_t)(end-p)<=4*step) chunk=step/2;
        if (d->parts==PARTS || (size_t)(end-p)<=chunk+1024) p=end;
        else p=boundary(p+chunk,end);
        j->end=p;
    }
    gh_pool_run(d->pool,pipeline,d,d->parts+(d->nprev?d->workers:0));
    for (int i=0;i<d->workers;i++) if (d->failed[i]) return 0;
    if (!distribute(d)) return 0;
    part *old=d->prev;
    d->prev=d->jobs;
    d->jobs=old;
    d->nprev=d->parts;
    return 1;
}

static int feed(const uint8_t *data,size_t len,uint64_t offset,void *ctx)
{
    (void)offset;
    drawing *d=ctx;
    if (len>(UINT64_C(2)<<30)-d->total) return -1;
    d->total+=len;
    while (len) {
        /* A large inflater slice remains valid until the callback returns.
         * Copy only its two incomplete ends across the batch boundary. */
        if (len>=128*1024 && d->len<=65536) {
            const uint8_t *start=boundary(data,data+8192);
            size_t n=len>2*BATCH ? 2*BATCH : len;
            const uint8_t *cut=boundary(data+n-8192,data+n);
            if (start<data+8192 && cut<data+n) {
                size_t prefix=d->len+(size_t)(start-data);
                memcpy(d->buf+d->len,data,(size_t)(start-data));
                if (!batch(d,start,(size_t)(cut-start),prefix)) return -1;
                len-=(size_t)(cut-data);
                data=cut;
                d->len=0;
                continue;
            }
        }
        size_t n=BATCH-d->len;
        if (n>len) n=len;
        memcpy(d->buf+d->len,data,n);
        data+=n;
        len-=n;
        d->len+=n;
        if (d->len==BATCH) {
            const uint8_t *cut=boundary(d->buf+BATCH-8192,d->buf+BATCH);
            size_t used=(size_t)(cut-d->buf);
            if (used==BATCH || !batch(d,d->buf,used,0)) return -1;
            d->len-=used;
            memmove(d->buf,cut,d->len);
        }
    }
    return 0;
}

int gh_try_abismo(gh_doc *doc,const gh_page_info *page,int w,int h,uint8_t *out)
{
    if (!doc || !page || !out || w<1 || h<1 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX) return 0;
    gh_stream_span *spans=NULL;
    int count=0;
    if (gh_page_contents_spans(doc,page->page_dict,&spans,&count)!=GH_OK) return 0;
    uint64_t size=0;
    for (int i=0;i<count;i++) size+=spans[i].len;
    if (size<(5u<<20) && page->user_unit<1000) { free(spans); return 0; }
    drawing d={.w=w,.h=h,.rgb=out,.m=gh_page_to_device_mat(page,w,h),.pool=gh_doc_pool(doc)};
    if (gh_dict_get(gh_dict_resolve(doc,page->resources,"ColorSpace"),"DefaultRGB")) {
        free(spans); return 0;
    }
    /* Resolve once on the caller thread. Workers only read this key. */
    gh_obj *fonts=gh_dict_resolve(doc,page->resources,"Font");
    if (fonts && fonts->type==GH_OBJ_DICT && fonts->u.dict.len==1 &&
        gh_fast_label_font(doc,gh_doc_resolve(doc,fonts->u.dict.entries[0].val)))
        d.font=fonts->u.dict.entries[0].key;
    gh_fast_label_metrics(d.advance,d.density);
    if (!(fabs(d.m.a)+fabs(d.m.b)+fabs(d.m.c)+fabs(d.m.d)<1e8 &&
          fabs(d.m.e)+fabs(d.m.f)<1e12)) { free(spans); return 0; }
    /* The pool claims disjoint strips dynamically. Use more tasks per
     * thread on heterogeneous ARM cores, up to the 32 ownership masks. */
    int threads=gh_pool_threads(d.pool);
#if defined(__aarch64__)
    d.workers=threads==1 ? 1 : threads*3;
#else
    d.workers=threads+threads/2;
#endif
    if (d.workers>WORKERS) d.workers=WORKERS;
    if (d.workers>w) d.workers=w;
    for (int i=0;i<w;i++) d.owner[i]=i*d.workers/w;
    d.st.width=hypot(d.m.a,d.m.b);
    d.buf=malloc(BATCH);
    /* Reserve the common case in one allocation; avoid a large number of
     * cross-thread reallocations and per-thread mmap/munmap calls. */
    part jobs[2*PARTS]={0};
    d.jobs=jobs;
    d.prev=jobs+PARTS;
    uint8_t *arena=malloc((size_t)2*PARTS*RESERVE*SLOT);
    int ok=d.buf && arena;
    if (ok) for (int i=0;i<2*PARTS;i++)
        init_part(jobs+i,arena+(size_t)i*RESERVE*SLOT,RESERVE);
    if (ok) memset(out,255,(size_t)w*h*3);
    for (int i=0;i<count && ok;i++) {
        gh_stream_span span=spans[i];
        if (gh_stream_is_plain_flate(doc,span.stream_obj)) {
            uint64_t total;
            ok=gh_inflate_parallel_stream(d.pool,span.data,span.len,(UINT64_C(2)<<30)-d.total,
                                          feed,&d,&total)==GH_OK;
        } else if (!gh_dict_get(span.stream_obj,"Filter")) ok=feed(span.data,span.len,0,&d)==0;
        else ok=0;
        if (ok) ok=feed((const uint8_t *)"\n",1,0,&d)==0;
    }
    ok=ok && (!d.len || batch(&d,d.buf,d.len,0)) && d.painted && !d.depth && !d.pending;
    if (ok) {
        gh_pool_run(d.pool,draw,&d,d.workers);
        for (int i=0;i<d.workers;i++) if (d.failed[i]) ok=0;
    }
    for (int i=0;i<2*PARTS;i++) {
        if (jobs[i].cap>RESERVE) free(jobs[i].cmd);
        while (jobs[i].patterns) {
            dash *next=jobs[i].patterns->next;
            free(jobs[i].patterns);
            jobs[i].patterns=next;
        }
    }
    free(arena);
    free(d.buf);
    free(spans);
    return ok;
}
