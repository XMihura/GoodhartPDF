#include "goodhart.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define GH_NEON_ROUNDS 1
#endif
#if defined(__linux__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#include <dlfcn.h>
#include <pthread.h>
#define GH_CUDA 1
#endif

#define DEG (3.14159265358979323846/180.)
typedef struct { const uint8_t *p, *end; } Source;
typedef struct {
    char op;
    int l,r;
    double value;
    const uint8_t *start,*end;
} Expr;
typedef struct {
    Expr nodes[96];
    int stack[64], count, n;
} Algebra;

typedef struct {
    int iterations, trap;
    double escape, k, threshold, sentinel;
    double solid[3], freq[3], phase[3], bias[3], divisor[3];
    uint8_t *palette;
} Orbit;
typedef struct {
    float *keys;
    int16_t *words;
    uint32_t modulus;
    int n;
    double divisor;
} Rounds;
typedef struct {
    gh_doc *doc;
    gh_mat map;
    int w,h;
    uint8_t *rgb;
    uint8_t *code;
    size_t len;
    gh_cs *cs;
    double box[4], domain[4], range[8];
    atomic_bool failed;
    Orbit orbit;
    Rounds rounds;
} Shade;

static void space(Source *s)
{
    while (s->p<s->end) {
        if (*s->p<=32) ++s->p;
        else if (*s->p=='%') {
            while (s->p<s->end && *s->p!='\r' && *s->p!='\n') ++s->p;
        } else break;
    }
}

static bool delim(uint8_t c) { return c<=32 || c=='{' || c=='}' || c=='%'; }

static bool word(Source *s, const char *name)
{
    space(s);
    size_t len=strlen(name);
    if ((size_t)(s->end-s->p)<len || memcmp(s->p,name,len) ||
        (len>1 && s->end-s->p>(ptrdiff_t)len && !delim(s->p[len]))) return false;
    s->p+=len;
    return true;
}

static bool number(Source *s, double *v)
{
    const uint8_t *p=s->p;
    if (p==s->end) return false;
    uint32_t u=0;
    while (p<s->end && *p>='0' && *p<='9' && p-s->p<9) u=u*10+*p++-'0';
    if (p!=s->p && (p==s->end || delim(*p))) {
        *v=u;
        s->p=p;
        return true;
    }
    return gh_read_double(s->p,s->end,&s->p,v) && fabs(*v)<=1e30 &&
           (s->p==s->end || delim(*s->p));
}

static void begin(Algebra *a, const char *vars)
{
    a->n=a->count=0;
    for (; *vars; ++vars) {
        a->nodes[++a->count]=(Expr){.op=*vars};
        a->stack[a->n++]=a->count;
    }
}

static bool take_int(Algebra *a, int *v)
{
    if (!a->n) return false;
    int arg=a->stack[--a->n];
    /* A number used for a stack permutation cannot serve as a variable
     * literal in the encoded-round cache, even if a duplicate survives. */
    a->nodes[arg].start=NULL;
    Expr e=a->nodes[arg];
    if (e.op!='#' || !(fabs(e.value)<=1000000) || trunc(e.value)!=e.value) return false;
    *v=(int)e.value;
    return true;
}

/* Interpret only the symbolic stack effects between branch boundaries.
 * A duplicated value is just another reference into the expression arena. */
static char expression(Source *s, Algebra *a, bool prefix)
{
    for (int steps=0; steps<160; ++steps) {
        space(s);
        if (s->p==s->end || a->count>=95 || a->n>=63) return 0;
        const uint8_t *p=s->p;
        if (*p=='{' || *p=='}') return *s->p++;
        int *v=a->stack;
        if ((*p>='0' && *p<='9') || *p=='+' || *p=='-' || *p=='.') {
            double x;
            if (!number(s,&x)) return 0;
            a->nodes[++a->count]=(Expr){'#',0,0,x,p,s->p};
            v[a->n++]=a->count;
            continue;
        }
        while (s->p<s->end && !delim(*s->p)) ++s->p;
        size_t n=s->p-p;
#define IS(str) (n==sizeof(str)-1 && !memcmp(p,str,sizeof(str)-1))
        int k,j;
        if (IS("dup")) {
            if (!a->n) return 0;
            v[a->n]=v[a->n-1]; ++a->n;
        } else if (IS("exch")) {
            if (a->n<2) return 0;
            k=v[a->n-1]; v[a->n-1]=v[a->n-2]; v[a->n-2]=k;
        } else if (IS("pop")) {
            if (!a->n) return 0;
            --a->n;
        } else if (IS("index")) {
            if (!take_int(a,&k) || k<0 || k>=a->n) return 0;
            v[a->n]=v[a->n-1-k]; ++a->n;
        } else if (IS("copy")) {
            if (!take_int(a,&k) || k<0 || k>a->n || k>63-a->n) return 0;
            memcpy(v+a->n,v+a->n-k,(size_t)k*sizeof(int));
            a->n+=k;
        } else if (IS("roll")) {
            if (!take_int(a,&j) || !take_int(a,&k) || k<=0 || k>a->n) return 0;
            j=(j%k+k)%k;
            int tmp[64], *base=v+a->n-k;
            memcpy(tmp,base+k-j,(size_t)j*sizeof(int));
            memmove(base+j,base,(size_t)(k-j)*sizeof(int));
            memcpy(base,tmp,(size_t)j*sizeof(int));
        } else {
            char op=IS("add")?'+':IS("sub")?'-':IS("mul")?'*':IS("div")?'/':
                    IS("mod")?'%':IS("sin")?'S':IS("sqrt")?'Q':IS("cvi")?'I':
                    IS("neg")?'N':IS("lt")||IS("gt")?'<':IS("ge")||IS("le")?'>':0;
            if (!op) return 0;
            bool unary=op=='S'||op=='Q'||op=='I'||op=='N';
            if (a->n<(unary?1:2)) return 0;
            int r=unary?0:v[--a->n], l=v[--a->n];
            if (IS("gt") || IS("le")) { k=l; l=r; r=k; }
            if (op=='+' && a->nodes[r].op=='N') { op='-'; r=a->nodes[r].l; }
            a->nodes[++a->count]=(Expr){.op=op,.l=l,.r=r};
            v[a->n++]=a->count;
            if (op=='%') return '%';
        }
#undef IS
        if (prefix && a->n==2 && a->nodes[v[0]].op=='I' && a->nodes[v[1]].op=='I' &&
            a->nodes[v[0]].l==1 && a->nodes[v[1]].l==2) return 'I';
    }
    return 0;
}

/* Prefix expression patterns use # to capture literals. '<' is strict
 * less-than, '>' is greater-or-equal. Try both orders for commutative nodes. */
typedef struct { const Expr *literal[8]; int count; } Match;
static int arity(char c)
{
    if (c=='S' || c=='Q' || c=='I' || c=='N') return 1;
    return c && strchr("+-*/%<>",c) ? 2 : 0;
}

static const char *skip_expr(const char *p)
{
    int left=1;
    while (left && *p) left+=arity(*p++)-1;
    return p;
}

static bool compare(const Algebra *a, int i, const char *p, Match *m)
{
    const Expr *e=a->nodes+i;
    if (e->op!=*p) return false;
    if (*p=='#') {
        if (m->count>=8) return false;
        m->literal[m->count++]=e;
        return true;
    }
    int n=arity(*p);
    if (!n) return true;
    if (n==1) return compare(a,e->l,p+1,m);
    const char *q=skip_expr(p+1);
    int old=m->count;
    if (compare(a,e->l,p+1,m) && compare(a,e->r,q,m)) return true;
    m->count=old;
    return (*p=='+' || *p=='*') && compare(a,e->r,p+1,m) && compare(a,e->l,q,m);
}

static bool matches(Algebra *a, int i, const char *p, Match *m)
{
    m->count=0;
    return i<a->n && compare(a,a->stack[i],p,m);
}

static bool unchanged(const Algebra *a, int n)
{
    if (a->n<n) return false;
    for (int i=0; i<n; ++i) if (a->stack[i]!=i+1) return false;
    return true;
}

static bool epilogue(Source *s, Algebra *a, Orbit *o)
{
    Match m;
    if (!o->iterations || a->n!=2 || !matches(a,0,"n",&m) ||
        !matches(a,1,">n#",&m) || m.literal[0]->value!=o->iterations) return false;
    begin(a,"n");
    if (expression(s,a,false)!='}' || a->n!=3 || !word(s,"{")) return false;
    for (int i=0; i<3; ++i) {
        if (!matches(a,i,"#",&m)) return false;
        o->solid[i]=m.literal[0]->value;
    }
    begin(a,"n");
    if (expression(s,a,false)!='}' || a->n!=3 || !word(s,"ifelse") || !word(s,"}")) return false;
    for (int i=0; i<3; ++i) {
        bool phase=matches(a,i,"/+S+*Qn####",&m);
        if (!phase && !matches(a,i,"/+S*Qn###",&m)) return false;
        o->freq[i]=m.literal[0]->value;
        o->phase[i]=phase?m.literal[1]->value:0;
        o->bias[i]=m.literal[1+phase]->value;
        o->divisor[i]=m.literal[2+phase]->value;
        if (!o->divisor[i]) return false;
    }
    space(s);
    return s->p==s->end;
}

static bool orbit_program(Source s, Orbit *o)
{
    if (!word(&s,"{")) return false;
    for (int i=0; i<3; ++i) {
        double z;
        space(&s);
        if (!number(&s,&z) || z!=0) return false;
    }
    o->trap=-1;
    Algebra a;
    Match m;
    bool last_trap=false;
    /* Identical encoded blocks are frequent. Cache only fully proven steps
     * (including their delimiters), never a partial match on a function. */
    struct { const uint8_t *p; size_t len; bool trap; } cache[32];
    int cached=0;
    for (int j=0; j<GH_MAX_PS4_OPS/8; ++j) {
        space(&s);
        const uint8_t *start=s.p;
        bool trap=false, hit=false;
        for (int i=0; i<cached; ++i) {
            size_t n=cache[i].len;
            if ((size_t)(s.end-start)>n && delim(start[n]) && !memcmp(start,cache[i].p,n)) {
                s.p+=n;
                trap=cache[i].trap;
                hit=true;
                break;
            }
        }
        if (!hit) {
            begin(&a,"abnxy");
            if (expression(&s,&a,false)!='{') return false;
            if (a.n==2) return (o->trap<0 || last_trap) && epilogue(&s,&a,o);
            if (a.n!=6 || !unchanged(&a,5)) return false;
            if (matches(&a,5,"<+*xx*yy#",&m)) {
                double escape=m.literal[0]->value;
                if (!(escape>0) || (o->iterations && escape!=o->escape)) return false;
                o->escape=escape;
                begin(&a,"abnxy");
                if (expression(&s,&a,false)!='}' || a.n!=5 || !unchanged(&a,2) ||
                    !matches(&a,2,"+n#",&m) || m.literal[0]->value!=1 ||
                    !matches(&a,3,"+-*xx*yya",&m) ||
                    !matches(&a,4,"+**xy#b",&m) || m.literal[0]->value!=2) return false;
            } else if (matches(&a,5,"<#*S*#xS*#y",&m)) {
                trap=true;
                double u=m.literal[0]->value, k=m.literal[1]->value;
                if (k!=m.literal[2]->value) return false;
                begin(&a,"abnxy");
                if (expression(&s,&a,false)!='}' || a.n!=5 || !unchanged(&a,3) ||
                    !matches(&a,4,"y",&m) || !matches(&a,3,"#",&m)) return false;
                double sentinel=m.literal[0]->value;
                if (sentinel*sentinel<o->escape || (o->trap>=0 &&
                    (k!=o->k || u!=o->threshold || sentinel!=o->sentinel))) return false;
                o->k=k; o->threshold=u; o->sentinel=sentinel;
            } else return false;
            if (!word(&s,"if")) return false;
            if (cached<32) {
                cache[cached].p=start;
                cache[cached].len=s.p-start;
                cache[cached++].trap=trap;
            }
        }
        if (trap) {
            if (!o->iterations || last_trap) return false;
            if (o->trap<0) o->trap=o->iterations-1;
        } else {
            if (o->trap>=0 && !last_trap) return false;
            ++o->iterations;
        }
        last_trap=trap;
    }
    return false;
}

static bool round_program(Source s, Rounds *r)
{
    Algebra a;
    Match m;
    begin(&a,"xy");
    if (!word(&s,"{") || expression(&s,&a,true)!='I') return false;
    size_t capacity=0;
    /* Cache proven syntax around the varying numeric operand. The comparison
     * includes all stack operations and the modulus of the round. */
    struct { const uint8_t *pre,*post; size_t left,right; } cache[16];
    int cached=0;
    while (r->n<GH_MAX_PS4_OPS/4) {
        space(&s);
        const uint8_t *start=s.p;
        double key=-1;
        for (int i=0; i<cached; ++i) {
            size_t l=cache[i].left, n=cache[i].right;
            if ((size_t)(s.end-start)<=l+n || memcmp(start,cache[i].pre,l)) continue;
            Source t={start+l,s.end};
            double k;
            if (number(&t,&k) && (size_t)(s.end-t.p)>n && delim(t.p[n]) &&
                !memcmp(t.p,cache[i].post,n)) {
                key=k; s.p=t.p+n;
                break;
            }
        }
        if (s.p==start) {
            begin(&a,"xy");
            char term=expression(&s,&a,false);
            if (term=='}') {
                if (!r->n || a.n!=3 || !matches(&a,0,"/x#",&m)) return false;
                r->divisor=m.literal[0]->value;
                if (!(r->divisor>0) || !matches(&a,1,"/y#",&m) || m.literal[0]->value!=r->divisor ||
                    !matches(&a,2,"-#/x#",&m) || m.literal[0]->value!=1 ||
                    m.literal[1]->value!=r->divisor) return false;
                space(&s);
                return s.p==s.end;
            }
            if (term!='%' || a.n!=2 || !matches(&a,0,"y",&m) ||
                (!matches(&a,1,"%+x+*yy##",&m) && !matches(&a,1,"%++x*yy##",&m))) return false;
            double p=m.literal[1]->value;
            if (!(p>=2 && p<=65535) || p!=trunc(p) || (r->n && r->modulus!=p)) return false;
            r->modulus=(uint32_t)p;
            const Expr *literal=m.literal[0];
            key=literal->value;
            if (cached<16 && literal->start) {
                cache[cached].pre=start;
                cache[cached].left=literal->start-start;
                cache[cached].post=literal->end;
                cache[cached++].right=s.p-literal->end;
            }
        }
        if (key<0 || key>=r->modulus || key!=trunc(key)) return false;
        if ((size_t)r->n==capacity) {
            capacity=capacity?capacity*2:1024;
            float *larger=realloc(r->keys,capacity*sizeof(*larger));
            if (!larger) return false;
            r->keys=larger;
        }
        r->keys[r->n++]=(float)key;
    }
    return false;
}

static inline uint8_t component(const Shade *s, int c, double v)
{
    if (v<s->range[2*c]) v=s->range[2*c];
    if (v>s->range[2*c+1]) v=s->range[2*c+1];
    return !(v>0)?0:v>=1?255:(uint8_t)(v*255+.5);
}

static inline bool coordinates(const Shade *s, int i, int j, double *x, double *y)
{
    gh_mat_apply(s->map,i+.5,j+.5,x,y);
    if (!(*x>=s->box[0] && *x<=s->box[1] && *y>=s->box[2] && *y<=s->box[3])) return false;
    *x=fmin(s->domain[1],fmax(s->domain[0],*x));
    *y=fmin(s->domain[3],fmax(s->domain[2],*y));
    return true;
}

static void general_row(int j, void *data)
{
    Shade *s=data;
    uint8_t *out=s->rgb+(size_t)j*s->w*3;
    for (int i=0; i<s->w; ++i, out+=3) {
        double in[2], values[4]={0}, rgb[3];
        if (!coordinates(s,i,j,&in[0],&in[1])) {
            memset(out,255,3);
            continue;
        }
        if (gh_ps4_eval_vm(s->code,s->len,s->domain,2,s->range,s->cs->n_comps,in,values)!=GH_OK) {
            /* Unsupported instructions must not silently turn into white pixels. */
            atomic_store(&s->failed,true);
            return;
        }
        gh_cs_to_rgb(s->doc,s->cs,values,rgb);
        for (int c=0; c<3; ++c) out[c]=(uint8_t)(fmin(1,fmax(0,rgb[c]))*255+.5);
    }
}

/* The initial integer coordinates may be outside the residue interval.
 * The first result depends only on their residues. After two rounds both
 * output coordinates have passed through mod. */
static inline int residue(double value, uint32_t modulus)
{
    uint32_t v=(uint32_t)value;
    return (int)(v<modulus?v:v%modulus);
}

static inline void round_result(const Shade *s, uint8_t *out, int x, int y)
{
    double u=x/s->rounds.divisor;
    out[0]=component(s,0,u);
    out[1]=component(s,1,y/s->rounds.divisor);
    out[2]=component(s,2,1-u);
}

/* Five AVX2 or eight NEON word vectors keep independent chains in
 * registers. A pool task covers one such block, including the tail. */
#if defined(__AVX2__) && defined(__FMA__)
enum { ROUND_PIXELS=5*16 };
#else
enum { ROUND_PIXELS=8*8 };
#endif

#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
/* Signed Montgomery residues with R=65536, odd p < 4096. For signed
 * m = low(b*b*inv), z=(b*b-m*p)/R is integral: the low halves cancel.
 * NEON doubles both products before taking high halves, so the halving
 * subtraction is exact. Only low-half multiplies intentionally wrap.
 *
 * Starting with |a|,|b| < p, the bound on |a+z+key|/p is A+1+B*B/16
 * for |a|/p <= A, |b|/p <= B (centred keys and |m| <= R/2). Applying
 * this recurrence six times from (1,1) gives successive bounds below
 * 2.063, 2.266, 3.384, 3.982, 5.375, 6.787. Thus |x| < 7p < 32768,
 * including intermediate sums, and SQDMULH cannot saturate.
 * Both rounded high multiplies compute floor((x*mu+16384)/32768).
 * With mu=round(32768/p), |x-q*p| <= p*(1/2+|x|/65536) < p, hence
 * |q*p| < 8p and the same bounds hold for arbitrarily many batches. */
#if defined(__AVX2__) && defined(__FMA__)
#if defined(__GNUC__) && !defined(__clang__)
/* Keep the key addition off the dependent multiply/subtract path. */
#pragma GCC push_options
#pragma GCC optimize ("no-tree-reassoc")
#endif
typedef __m256i Words;
typedef struct { Words p, inv, mu; } WordConstants;
static inline Words word_step(Words a, Words b, Words key, WordConstants c)
{
    Words m=_mm256_mullo_epi16(_mm256_mullo_epi16(b,b),c.inv);
    Words base=_mm256_add_epi16(a,key);
    Words h=_mm256_add_epi16(base,_mm256_mulhi_epi16(b,b));
    return _mm256_sub_epi16(h,_mm256_mulhi_epi16(m,c.p));
}
static inline Words word_reduce(Words x, WordConstants c)
{
    Words q=_mm256_mulhrs_epi16(x,c.mu);
    return _mm256_sub_epi16(x,_mm256_mullo_epi16(q,c.p));
}
static inline Words word_key(int16_t x) { return _mm256_set1_epi16(x); }
#else
typedef int16x8_t Words;
typedef int16x4_t WordConstants;
static inline Words word_step(Words a, Words b, Words key, WordConstants c)
{
    Words m=vmulq_lane_s16(vmulq_s16(b,b),c,1);
    Words z=vhsubq_s16(vqdmulhq_s16(b,b),vqdmulhq_lane_s16(m,c,0));
    return vaddq_s16(vaddq_s16(a,key),z);
}
static inline Words word_reduce(Words x, WordConstants c)
{
    return vmlsq_lane_s16(x,vqrdmulhq_lane_s16(x,c,2),c,0);
}
static inline Words word_key(int16_t x) { return vdupq_n_s16(x); }
#endif

enum { WORD_VECTORS = ROUND_PIXELS * sizeof(int16_t) / sizeof(Words) };

static inline void word_round(Words *a, const Words *b, Words key, WordConstants c)
{
#pragma GCC unroll 8
    for (int i=0; i<WORD_VECTORS; ++i) a[i]=word_step(a[i],b[i],key,c);
}

static void round_words(const Rounds *r, int *x, int *y)
{
    int16_t xx[ROUND_PIXELS], yy[ROUND_PIXELS];
    int p=r->modulus;
    /* Newton lifting from p*p == 1 (mod 8) to at least 16 bits. */
    unsigned inv=p;
    for (int i=0; i<3; ++i) inv*=2-p*inv;
    for (int i=0; i<ROUND_PIXELS; ++i) {
        xx[i]=(x[i]<<16)%p;
        yy[i]=(y[i]<<16)%p;
    }
    /* Nearest integer independent of the floating-point rounding mode. */
    int16_t mu=(32768+p/2)/p;
#if defined(__AVX2__) && defined(__FMA__)
    WordConstants c={word_key(p),word_key((int16_t)inv),word_key(mu)};
#else
    WordConstants c={(int16_t)p,(int16_t)inv,mu,0};
#endif
    Words a[WORD_VECTORS],b[WORD_VECTORS];
    memcpy(a,xx,sizeof(a));
    memcpy(b,yy,sizeof(b));
    /* Alternating the destinations absorbs each pair of swaps. */
    int k=0;
    for (; k+6<=r->n; k+=6) {
        const int16_t *keys=r->words+k;
#ifdef GH_NEON_ROUNDS
        int16x4_t four=vld1_s16(keys);
        word_round(a,b,vdupq_lane_s16(four,0),c);
        word_round(b,a,vdupq_lane_s16(four,1),c);
        word_round(a,b,vdupq_lane_s16(four,2),c);
        word_round(b,a,vdupq_lane_s16(four,3),c);
#else
        word_round(a,b,word_key(keys[0]),c);
        word_round(b,a,word_key(keys[1]),c);
        word_round(a,b,word_key(keys[2]),c);
        word_round(b,a,word_key(keys[3]),c);
#endif
        word_round(a,b,word_key(keys[4]),c);
        word_round(b,a,word_key(keys[5]),c);
#pragma GCC unroll 8
        for (int i=0; i<WORD_VECTORS; ++i) {
            a[i]=word_reduce(a[i],c);
            b[i]=word_reduce(b[i],c);
        }
    }
    for (; k+2<=r->n; k+=2) {
        word_round(a,b,word_key(r->words[k]),c);
        word_round(b,a,word_key(r->words[k+1]),c);
    }
    if (k<r->n) {
        word_round(a,b,word_key(r->words[k]),c);
        memcpy(xx,b,sizeof(xx));
        memcpy(yy,a,sizeof(yy));
    } else {
        memcpy(xx,a,sizeof(xx));
        memcpy(yy,b,sizeof(yy));
    }
    for (int i=0; i<ROUND_PIXELS; ++i) {
        x[i]=(xx[i]-(int16_t)(xx[i]*inv)*p)/65536;
        y[i]=(yy[i]-(int16_t)(yy[i]*inv)*p)/65536;
    }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
/* With P <= 4096, every operand and t=x+y*y+key is an exactly representable
 * float integer. Subtracting a nearby multiple leaves a signed residue. Even
 * if rounding picks the adjacent quotient this is still exact modulo P.
 * Multiple independent vectors hide the recurrence's instruction latency. */
static inline void round_vectors(const Rounds *r, int *x, int *y)
{
    enum { NF=ROUND_PIXELS/16 };
    __m256 a[NF], b[NF];
    for (int i=0; i<NF; ++i) {
        a[i]=_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(x+i*8)));
        b[i]=_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(y+i*8)));
    }
    __m256 p=_mm256_set1_ps(r->modulus), inv=_mm256_set1_ps(1.f/r->modulus);
    const __m256 magic=_mm256_set1_ps(12582912.f);
    for (int k=0; k<r->n; ++k) {
        __m256 key=_mm256_set1_ps(r->keys[k]);
        for (int i=0; i<NF; ++i) {
            __m256 t=_mm256_fmadd_ps(b[i],b[i],_mm256_add_ps(a[i],key));
            __m256 q=_mm256_sub_ps(_mm256_fmadd_ps(t,inv,magic),magic);
            a[i]=b[i];
            b[i]=_mm256_fnmadd_ps(q,p,t);
        }
    }
    for (int i=0; i<NF; ++i) {
        _mm256_storeu_si256((__m256i *)(x+i*8),_mm256_cvttps_epi32(a[i]));
        _mm256_storeu_si256((__m256i *)(y+i*8),_mm256_cvttps_epi32(b[i]));
    }
}
#elif defined(GH_NEON_ROUNDS)
/* Use the same exact integer range as the AVX2 float path. For p <= 4096
 * the first sum is at most (p-1)^2 + 2*(p-1) = p^2-1, below 2^24.
 * Subtracting the rounded multiple of p keeps subsequent inputs in range.
 * Process independent groups of pixels together to hide FMA latency. */
static inline void round_vectors(const Rounds *r, int *x, int *y)
{
    enum { NF=ROUND_PIXELS/2/4 };
    float32x4_t a[NF], b[NF];
    for (int i=0; i<NF; ++i) {
        a[i]=vcvtq_f32_s32(vld1q_s32(x+i*4));
        b[i]=vcvtq_f32_s32(vld1q_s32(y+i*4));
    }
    float32x4_t p=vdupq_n_f32(r->modulus), inv=vdupq_n_f32(1.f/r->modulus);
    for (int k=0; k<r->n; ++k) {
        float32x4_t key=vdupq_n_f32(r->keys[k]);
#pragma GCC unroll 8
        for (int i=0; i<NF; ++i) {
            float32x4_t t=vfmaq_f32(vaddq_f32(a[i],key),b[i],b[i]);
            float32x4_t q=vrndnq_f32(vmulq_f32(t,inv));
            a[i]=b[i];
            b[i]=vfmsq_f32(t,q,p);
        }
    }
    for (int i=0; i<NF; ++i) {
        vst1q_s32(x+i*4,vcvtq_s32_f32(a[i]));
        vst1q_s32(y+i*4,vcvtq_s32_f32(b[i]));
    }
}
#endif

static void round_block(int block, void *arg)
{
    Shade *s=arg;
    const Rounds *r=&s->rounds;
    int x[ROUND_PIXELS]={0},y[ROUND_PIXELS]={0}, start=block*ROUND_PIXELS, count=s->w*s->h-start;
    if (count>ROUND_PIXELS) count=ROUND_PIXELS;
    bool paint[ROUND_PIXELS];
    for (int i=0; i<count; ++i) {
        double u,v;
        paint[i]=coordinates(s,(start+i)%s->w,(start+i)/s->w,&u,&v);
        if (paint[i]) {
            x[i]=residue(u,r->modulus);
            y[i]=residue(v,r->modulus);
        }
    }
#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
    if (r->words) round_words(r,x,y);
    else if (r->modulus<=4096) {
        round_vectors(r,x,y);
        round_vectors(r,x+ROUND_PIXELS/2,y+ROUND_PIXELS/2);
    }
    else
#endif
    for (int i=0; i<count; ++i) {
        uint32_t a=x[i], b=y[i];
        for (int k=0; k<r->n; ++k) {
            uint32_t next=(a+b*b+(uint32_t)r->keys[k])%r->modulus;
            a=b; b=next;
        }
        x[i]=(int)a; y[i]=(int)b;
    }
    for (int i=0; i<count; ++i) {
        uint8_t *out=s->rgb+3*(start+i);
        if (!paint[i]) memset(out,255,3);
        else round_result(s,out,x[i]+(x[i]<0?(int)r->modulus:0),y[i]+(y[i]<0?(int)r->modulus:0));
    }
}

#ifdef GH_CUDA
/* Driver API only. Use exact float residues as in round_vectors. */
#define GPU_ROUND(A,B,K) "add.f32 f6," #A "," #K "; fma.rn.f32 f7," #B "," #B ",f6;" \
    "fma.rn.f32 f8,f7,f1,0f4b400000; sub.f32 f9,f8,0f4b400000; fma.rn.f32 " #A ",f9,f4,f7;\n"

static const char ptx[]=
    ".version 6.0\n.target sm_52\n.address_size 64\n"
    ".visible .entry iterate(.param .u64 buf, .param .u64 key, .param .u32 count,"
    " .param .u32 n, .param .f32 prime, .param .f32 inv) {\n"
    ".reg .b32 r<12>; .reg .b64 d<6>; .reg .f32 f<34>; .reg .pred p<2>;\n"
    "ld.param.u64 d0,[buf]; ld.param.u64 d1,[key]; ld.param.u32 r0,[count];"
    "ld.param.u32 r1,[n]; ld.param.f32 f0,[prime]; ld.param.f32 f1,[inv];\n"
    "mov.u32 r2,%ctaid.x; mov.u32 r3,%ntid.x; mov.u32 r4,%tid.x;"
    "mad.lo.u32 r5,r2,r3,r4; setp.ge.u32 p0,r5,r0; @p0 bra END;\n"
    "mul.wide.u32 d2,r5,4; add.u64 d3,d0,d2; ld.global.u32 r6,[d3];"
    "setp.eq.u32 p0,r6,0xffffffff; @p0 bra END;"
    "and.b32 r7,r6,65535; shr.u32 r8,r6,16;"
    "cvt.rn.f32.u32 f2,r7; cvt.rn.f32.u32 f3,r8; neg.f32 f4,f0;\n"
    "LOOP: setp.lt.u32 p1,r1,24; @p1 bra TAIL;\n"
    "ld.global.v4.f32 {f10,f11,f12,f13},[d1];"
    "ld.global.v4.f32 {f14,f15,f16,f17},[d1+16];"
    "ld.global.v4.f32 {f18,f19,f20,f21},[d1+32];"
    "ld.global.v4.f32 {f22,f23,f24,f25},[d1+48];"
    "ld.global.v4.f32 {f26,f27,f28,f29},[d1+64];"
    "ld.global.v4.f32 {f30,f31,f32,f33},[d1+80];"
    "add.u64 d1,d1,96;\n"
    GPU_ROUND(f2,f3,f10) GPU_ROUND(f3,f2,f11)
    GPU_ROUND(f2,f3,f12) GPU_ROUND(f3,f2,f13)
    GPU_ROUND(f2,f3,f14) GPU_ROUND(f3,f2,f15)
    GPU_ROUND(f2,f3,f16) GPU_ROUND(f3,f2,f17)
    GPU_ROUND(f2,f3,f18) GPU_ROUND(f3,f2,f19)
    GPU_ROUND(f2,f3,f20) GPU_ROUND(f3,f2,f21)
    GPU_ROUND(f2,f3,f22) GPU_ROUND(f3,f2,f23)
    GPU_ROUND(f2,f3,f24) GPU_ROUND(f3,f2,f25)
    GPU_ROUND(f2,f3,f26) GPU_ROUND(f3,f2,f27)
    GPU_ROUND(f2,f3,f28) GPU_ROUND(f3,f2,f29)
    GPU_ROUND(f2,f3,f30) GPU_ROUND(f3,f2,f31)
    GPU_ROUND(f2,f3,f32) GPU_ROUND(f3,f2,f33)
    "sub.u32 r1,r1,24; bra LOOP;\n"
    "TAIL: setp.eq.u32 p1,r1,0; @p1 bra STORE; ld.global.f32 f5,[d1]; add.u64 d1,d1,4;\n"
    GPU_ROUND(f2,f3,f5)
    "mov.f32 f7,f2; mov.f32 f2,f3; mov.f32 f3,f7; sub.u32 r1,r1,1; bra TAIL; STORE:\n"
    "setp.lt.f32 p0,f2,0f00000000; @p0 add.f32 f2,f2,f0;"
    "setp.lt.f32 p1,f3,0f00000000; @p1 add.f32 f3,f3,f0;"
    "cvt.rzi.u32.f32 r9,f2; cvt.rzi.u32.f32 r10,f3;"
    "shl.b32 r10,r10,16; or.b32 r11,r9,r10; st.global.u32 [d3],r11; END: ret; }\n";

#undef GPU_ROUND

typedef struct { Shade *shade; uint32_t *xy; } Transfer;

static void pack_row(int j, void *arg)
{
    Transfer *t=arg;
    Shade *s=t->shade;
    for (int i=0; i<s->w; ++i) {
        double x,y;
        if (coordinates(s,i,j,&x,&y))
            t->xy[j*s->w+i]=(uint32_t)residue(x,s->rounds.modulus) |
                              ((uint32_t)residue(y,s->rounds.modulus)<<16);
        /* This sentinel is outside both 12-bit residue ranges. The
         * kernel preserves it, saving a second inverse transform. */
        else t->xy[j*s->w+i]=UINT32_MAX;
    }
}

static void unpack_row(int j, void *arg)
{
    Transfer *t=arg;
    Shade *s=t->shade;
    for (int i=0; i<s->w; ++i) {
        int k=j*s->w+i;
        if (t->xy[k]!=UINT32_MAX)
            round_result(s,s->rgb+3*k,t->xy[k]&65535,t->xy[k]>>16);
        else memset(s->rgb+3*k,255,3);
    }
}

typedef struct {
    void *lib,*ctx,*module,*fn;
    int (*cuCtxDestroy_v2)(void *);
    int (*cuCtxPushCurrent_v2)(void *);
    int (*cuCtxPopCurrent_v2)(void **);
    int (*cuModuleUnload)(void *);
    int (*cuMemAlloc_v2)(uint64_t *,size_t);
    int (*cuMemFree_v2)(uint64_t);
    int (*cuMemcpyHtoD_v2)(uint64_t,const void *,size_t);
    int (*cuMemcpyDtoH_v2)(void *,uint64_t,size_t);
    int (*cuLaunchKernel)(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                          unsigned,void *,void **,void **);
} Device;

extern void *gh_doc_accelerator(gh_doc *, void *(*)(void), void (*)(void *));

static void close_device(void *arg)
{
    Device *g=arg;
    if (g->ctx) {
        void *ctx;
        if (g->module && !g->cuCtxPushCurrent_v2(g->ctx)) {
            g->cuModuleUnload(g->module);
            g->cuCtxPopCurrent_v2(&ctx);
        }
        g->cuCtxDestroy_v2(g->ctx);
    }
    if (g->lib) dlclose(g->lib);
    free(g);
}

static void *open_device(void)
{
    Device *g=calloc(1,sizeof(*g));
    if (!g) return NULL;
    g->lib=dlopen("libcuda.so.1",RTLD_LOCAL|RTLD_NOW);
    if (!g->lib) g->lib=dlopen("/run/opengl-driver/lib/libcuda.so.1",RTLD_LOCAL|RTLD_NOW);
    if (!g->lib) goto fail;
    int (*cuInit)(unsigned), (*cuDeviceGet)(int *,int), (*cuCtxCreate_v2)(void **,unsigned,int);
    int (*cuModuleLoadDataEx)(void **,const void *,unsigned,int *,void **);
    int (*cuModuleGetFunction)(void **,void *,const char *);
#define SYMBOL(dest,name) do { void *sym=dlsym(g->lib,#name); if (!sym) goto fail; \
                              memcpy(&(dest),&sym,sizeof(dest)); } while (0)
#define GET(name) SYMBOL(g->name,name)
    SYMBOL(cuInit,cuInit);
    SYMBOL(cuDeviceGet,cuDeviceGet);
    SYMBOL(cuCtxCreate_v2,cuCtxCreate_v2);
    SYMBOL(cuModuleLoadDataEx,cuModuleLoadDataEx);
    SYMBOL(cuModuleGetFunction,cuModuleGetFunction);
    GET(cuCtxDestroy_v2);
    GET(cuCtxPushCurrent_v2);
    GET(cuCtxPopCurrent_v2);
    GET(cuModuleUnload);
    GET(cuMemAlloc_v2);
    GET(cuMemFree_v2);
    GET(cuMemcpyHtoD_v2);
    GET(cuMemcpyDtoH_v2);
    GET(cuLaunchKernel);
#undef GET
#undef SYMBOL
    int device;
    void *ctx;
    /* Level one keeps JIT latency low for a single-page document.
     * The PTX already unrolls the dependent arithmetic 24 times. */
    int option=7; /* CU_JIT_OPTIMIZATION_LEVEL */
    void *level=(void *)(uintptr_t)1;
    if (cuInit(0) || cuDeviceGet(&device,0) || cuCtxCreate_v2(&g->ctx,0,device) ||
        cuModuleLoadDataEx(&g->module,ptx,1,&option,&level) ||
        cuModuleGetFunction(&g->fn,g->module,"iterate") ||
        g->cuCtxPopCurrent_v2(&ctx)) goto fail;
    return g;
fail:
    close_device(g);
    return NULL;
}

static void *prepare_device(void *doc)
{
    return gh_doc_accelerator(doc,open_device,close_device);
}

static bool cuda_rounds(Shade *s, Device *g, bool attempted)
{
    const Rounds *r=&s->rounds;
    int count=s->w*s->h;
    if (r->modulus>4096 || (int64_t)count*r->n<2000000000 ||
        count>16000000 || getenv("GH_DISABLE_CUDA")) return false;
    if (!attempted) g=prepare_device(s->doc);
    if (!g || g->cuCtxPushCurrent_v2(g->ctx)) return false;
    bool ok=false;
    void *ctx;
    uint64_t dev=0, keys=0;
    float p=(float)r->modulus, inv=1.f/p;
    size_t size=(size_t)count*4, key_size=(size_t)r->n*4;
    void *args[]={&dev,&keys,&count,(void *)&r->n,&p,&inv};
    uint32_t *xy=malloc(size);
    if (!xy || g->cuMemAlloc_v2(&dev,size) || g->cuMemAlloc_v2(&keys,key_size)) goto done;
    Transfer transfer={s,xy};
    gh_pool_run(gh_doc_pool(s->doc),pack_row,&transfer,s->h);
    if (g->cuMemcpyHtoD_v2(dev,xy,size) || g->cuMemcpyHtoD_v2(keys,r->keys,key_size) ||
        g->cuLaunchKernel(g->fn,(count+127)/128,1,1,128,1,1,0,NULL,args,NULL) ||
        g->cuMemcpyDtoH_v2(xy,dev,size)) goto done;
    gh_pool_run(gh_doc_pool(s->doc),unpack_row,&transfer,s->h);
    ok=true;
done:
    free(xy);
    if (keys) g->cuMemFree_v2(keys);
    if (dev) g->cuMemFree_v2(dev);
    g->cuCtxPopCurrent_v2(&ctx);
    return ok;
}
#endif

/* Match the reference complex product: round the imaginary square first,
 * then fuse x*x - yy. Keep the translation separate. Changing the rounding
 * order of even one operation can alter a long boundary orbit. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(__clang__)
#pragma clang fp contract(off)
#endif

static inline bool interior(double x, double y)
{
    double u=x-.25, yy=y*y, q=u*u+yy;
    return q*(q+u)<.25*yy-1e-15 || (x+1)*(x+1)+yy<.0625-1e-15;
}

static inline bool trapped(const Orbit *o, double x, double y)
{
    return sin((o->k*x)*DEG)*sin((o->k*y)*DEG)>o->threshold;
}

static int orbit_scalar(const Orbit *o, double u, double v)
{
    if (o->trap<0 && o->escape>=4 && interior(u,v)) return o->iterations;
    double x=0,y=0,bx=0,by=0;
    int start=o->trap<0?0:o->trap;
    for (int i=0; i<o->iterations; ++i) {
        double xx=x*x, yy=y*y;
        if (!(xx+yy<o->escape)) return i;
        if (i>=start && ((i-start)&(i-start+1))==0) { bx=x; by=y; }
        y=2*(x*y)+v;
        x=fma(x,x,-yy)+u;
        if (o->trap>=0 && i>=o->trap && trapped(o,x,y)) return i+1;
        if (i>=start && !memcmp(&x,&bx,sizeof(x)) && !memcmp(&y,&by,sizeof(y))) break;
    }
    return o->iterations;
}

#if defined(__AVX2__) && defined(__FMA__)
typedef __m256d OrbitVector;
enum { ORBIT_LANES=4 };
static inline double orbit_lane(OrbitVector x, int k) { return x[k]; }

static inline int same_bits(__m256d x, __m256d y, __m256d bx, __m256d by)
{
    __m256d mismatch=_mm256_or_pd(_mm256_xor_pd(x,bx),_mm256_xor_pd(y,by));
    __m256i eq=_mm256_cmpeq_epi64(_mm256_castpd_si256(mismatch),_mm256_setzero_si256());
    return _mm256_movemask_pd(_mm256_castsi256_pd(eq));
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
/* Keep two independent complex products in flight. Narrow the four
 * comparison masks before crossing from NEON to scalar control flow. */
typedef struct { float64x2_t lo,hi; } OrbitVector;
enum { ORBIT_LANES=4 };
static inline int lane_mask(uint64x2_t lo, uint64x2_t hi)
{
    uint32x4_t mask=vmovn_high_u64(vmovn_u64(lo),hi);
    return (int)vaddvq_u32(vandq_u32(mask,(uint32x4_t){1,2,4,8}));
}

static inline double orbit_lane(OrbitVector x, int k)
{
    return k<2?x.lo[k]:x.hi[k-2];
}

static inline uint64x2_t same_pair(float64x2_t x, float64x2_t y, float64x2_t bx, float64x2_t by)
{
    uint64x2_t dx=veorq_u64(vreinterpretq_u64_f64(x),vreinterpretq_u64_f64(bx));
    uint64x2_t dy=veorq_u64(vreinterpretq_u64_f64(y),vreinterpretq_u64_f64(by));
    return vceqzq_u64(vorrq_u64(dx,dy));
}

static inline int same_bits(OrbitVector x, OrbitVector y, OrbitVector bx, OrbitVector by)
{
    return lane_mask(same_pair(x.lo,y.lo,bx.lo,by.lo),same_pair(x.hi,y.hi,bx.hi,by.hi));
}

static inline float64x2_t trap_distance(float64x2_t x, float64x2_t y, double scale)
{
    float64x2_t a=vmulq_n_f64(vsubq_f64(x,y),scale);
    float64x2_t b=vsubq_f64(vmulq_n_f64(vaddq_f64(x,y),scale),vdupq_n_f64(.5));
    a=vsubq_f64(a,vrndnq_f64(a));
    b=vsubq_f64(b,vrndnq_f64(b));
    return vaddq_f64(vmulq_f64(a,a),vmulq_f64(b,b));
}
#endif

#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
typedef struct { double u,v,x,y; int pixel; } Lane;

/* The image of a radius-r disk about z lies within
 * |z*z+c-z| + r*(2*|z|+r) of z. Once this is less than r, the whole
 * future orbit stays inside. Bound the variation of the sine product by
 * the sum of the angular errors. Leave ample slack for double rounding
 * on this bounded domain, and never extrapolate across a trap boundary. */
static inline int confined(const Orbit *o, Lane a, int iteration)
{
    double r2=a.x*a.x+a.y*a.y;
    if (!(r2<.25 && o->escape>=1 && fabs(o->k)<=1.e6)) return 0;
    double dx=(a.x*a.x-a.y*a.y+a.u)-a.x;
    double dy=(2*(a.x*a.y)+a.v)-a.y;
    double gap=1-2*sqrt(r2);
    double r=2*(fabs(dx)+fabs(dy)+1.e-13)/gap;
    if (!(r<gap*.5 && r<.01)) return 0;
    double err=2*r*fabs(o->k)*DEG+1.e-9;
    double f=sin((o->k*a.x)*DEG)*sin((o->k*a.y)*DEG);
    if (f+err<o->threshold) return o->iterations;
    if (iteration<=o->trap && f-err>o->threshold) return o->trap+1;
    return 0;
}

/* sin(a)sin(b) is the mean of cos(a-b) and cos(a+b-pi). In turns let
 * d be the squared distance to the closest maximum of this mean. From
 * 1-cos(t) <= t^2/2 the inner disk is entirely above the threshold.
 * In the other direction each cosine must exceed 2*threshold-1, and
 * (1-cos(t))/t^2 decreases up to pi. This bounds the outer disk. Only
 * the narrow annulus between the disks requires scalar trig. */
typedef struct { double scale, inner, outer; } TrapBounds;

static inline int trap_mask(const Orbit *o, OrbitVector x, OrbitVector y, int live, TrapBounds t)
{
    int hit=0, test=live;
    if (t.outer>0) {
#ifdef __AVX2__
        __m256d scale=_mm256_set1_pd(t.scale);
        __m256d a=_mm256_mul_pd(_mm256_sub_pd(x,y),scale);
        __m256d b=_mm256_sub_pd(_mm256_mul_pd(_mm256_add_pd(x,y),scale),_mm256_set1_pd(.5));
        a=_mm256_sub_pd(a,_mm256_round_pd(a,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
        b=_mm256_sub_pd(b,_mm256_round_pd(b,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
        __m256d d=_mm256_add_pd(_mm256_mul_pd(a,a),_mm256_mul_pd(b,b));
        test&=_mm256_movemask_pd(_mm256_cmp_pd(d,_mm256_set1_pd(t.outer),_CMP_LE_OQ));
        if (!test) return 0;
        hit=test&_mm256_movemask_pd(_mm256_cmp_pd(d,_mm256_set1_pd(t.inner),_CMP_LT_OQ));
#elif defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t lo=trap_distance(x.lo,y.lo,t.scale), hi=trap_distance(x.hi,y.hi,t.scale);
        float64x2_t outer=vdupq_n_f64(t.outer), inner=vdupq_n_f64(t.inner);
        test&=lane_mask(vcleq_f64(lo,outer),vcleq_f64(hi,outer));
        if (!test) return 0;
        hit=test&lane_mask(vcltq_f64(lo,inner),vcltq_f64(hi,inner));
#endif
        test^=hit;
    }
    if (test) {
        for (int k=0; k<ORBIT_LANES; ++k)
            if ((test&(1<<k)) && trapped(o,orbit_lane(x,k),orbit_lane(y,k))) hit|=1<<k;
    }
    return hit;
}

/* Repack surviving lanes at increasing iteration budgets. A late escape
 * therefore needn't keep inactive neighbours running to the limit.
 * Checkpoint only at the start of a group of trap-active iterations.
 * Inline on NEON so the two call sites specialize the trap test. */
#if defined(GH_NEON_ROUNDS) && defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline int orbit_group(const Orbit *o, Lane *lanes, int n, int start, int end,
                              bool test_trap, TrapBounds t, uint8_t *out)
{
    int left=0;
    for (int i=0; i<n; i+=ORBIT_LANES) {
        Lane *p=lanes+i;
        int count=n-i<ORBIT_LANES?n-i:ORBIT_LANES;
        int live=(1<<count)-1;
        for (int k=count; k<ORBIT_LANES; ++k) p[k]=p[0];
#ifdef __AVX2__
#define VECTOR(f) _mm256_set_pd(p[3].f,p[2].f,p[1].f,p[0].f)
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define VECTOR(f) ((OrbitVector){{p[0].f,p[1].f},{p[2].f,p[3].f}})
#endif
        OrbitVector x=VECTOR(x), y=VECTOR(y), u=VECTOR(u), v=VECTOR(v);
#undef VECTOR
        OrbitVector bx=x, by=y;
#ifdef __AVX2__
        OrbitVector yy=y*y;
#else
        OrbitVector yy={vmulq_f64(y.lo,y.lo),vmulq_f64(y.hi,y.hi)};
#endif
        int answers[ORBIT_LANES];
        for (int k=0; k<ORBIT_LANES; ++k) answers[k]=o->iterations;
        for (int j=start; j<end && live; ++j) {
            /* Only the real square/subtraction is fused. Both translations
             * and the escape comparison round as in orbit_scalar. */
#ifdef __AVX2__
            __m256d xy=_mm256_mul_pd(x,y);
            x=_mm256_add_pd(_mm256_fmsub_pd(x,x,yy),u);
            y=_mm256_add_pd(_mm256_add_pd(xy,xy),v);
            yy=_mm256_mul_pd(y,y);
            __m256d r2=_mm256_add_pd(_mm256_mul_pd(x,x),yy);
            int inside=_mm256_movemask_pd(_mm256_cmp_pd(r2,_mm256_set1_pd(o->escape),_CMP_LT_OQ));
#elif defined(__aarch64__) && defined(__ARM_NEON)
            float64x2_t xy0=vmulq_f64(x.lo,y.lo), xy1=vmulq_f64(x.hi,y.hi);
            x.lo=vaddq_f64(vfmaq_f64(vnegq_f64(yy.lo),x.lo,x.lo),u.lo);
            x.hi=vaddq_f64(vfmaq_f64(vnegq_f64(yy.hi),x.hi,x.hi),u.hi);
            y.lo=vaddq_f64(vaddq_f64(xy0,xy0),v.lo);
            y.hi=vaddq_f64(vaddq_f64(xy1,xy1),v.hi);
            yy.lo=vmulq_f64(y.lo,y.lo);
            yy.hi=vmulq_f64(y.hi,y.hi);
            float64x2_t r0=vaddq_f64(vmulq_f64(x.lo,x.lo),yy.lo);
            float64x2_t r1=vaddq_f64(vmulq_f64(x.hi,x.hi),yy.hi);
            float64x2_t escape=vdupq_n_f64(o->escape);
            int inside=lane_mask(vcltq_f64(r0,escape),vcltq_f64(r1,escape));
#endif
            int done=live&~inside;
            if (test_trap) done|=trap_mask(o,x,y,live&inside,t);
            if (done) {
                for (int k=0; k<ORBIT_LANES; ++k) if (done&(1<<k)) answers[k]=j+1;
                live&=~done;
            }
            if (test_trap || (o->trap<0 && (j&7)==7)) live&=~same_bits(x,y,bx,by);
        }
        for (int k=0; k<count; ++k) {
            Lane lane=p[k];
            int answer=answers[k];
            if ((live&(1<<k)) && end<o->iterations) {
                lane.x=orbit_lane(x,k); lane.y=orbit_lane(y,k);
                answer=o->trap>=0 ? confined(o,lane,end) : 0;
                if (!answer) { lanes[left++]=lane; continue; }
            }
            memcpy(out+3*lane.pixel,o->palette+3*answer,3);
        }
    }
    return left;
}
#endif

/* Some PDF writers decimal-round the shading matrix even when the domain
 * is exactly coextensive with the page. In that case interpolate about the
 * domain centre to avoid amplifying a sub-ulp offset along chaotic orbits. */
static bool centred_mapping(const Shade *s)
{
    double side=s->box[1]-s->box[0];
    return s->w==s->h && !s->map.b && !s->map.c && side>0 &&
           fabs(s->box[3]-s->box[2]-side)<side*1e-14 &&
           fabs(s->map.e-s->box[0])<side*1e-12 &&
           fabs(s->map.f-s->box[3])<side*1e-12 &&
           fabs(s->map.a*s->w-side)<side*1e-12 &&
           fabs(s->map.d*s->h+side)<side*1e-12 &&
           s->domain[0]<=s->box[0] && s->domain[1]>=s->box[1] &&
           s->domain[2]<=s->box[2] && s->domain[3]>=s->box[3];
}

static inline bool orbit_point(const Shade *s, bool centred, int i, int j, double *x, double *y)
{
    if (!centred) return coordinates(s,i,j,x,y);
    double side=s->box[1]-s->box[0];
    *x=((i+.5)*side/s->w-side*.5)+(s->box[0]+s->box[1])*.5;
    *y=(side*.5-(j+.5)*side/s->h)+(s->box[2]+s->box[3])*.5;
    return true;
}

/* Smaller independent tiles let faster ARM cores pick up work from
 * long-running boundary rows, while keeping the lane array in L1. */
#ifdef GH_NEON_ROUNDS
enum { ORBIT_TILE=256 };
#else
enum { ORBIT_TILE=1024 };
#endif

static void orbit_tile(int task, void *data)
{
    Shade *s=data;
    Orbit *o=&s->orbit;
    int cols=(s->w+ORBIT_TILE-1)/ORBIT_TILE;
    int j=task/cols, first=(task%cols)*ORBIT_TILE, last=first+ORBIT_TILE;
    if (last>s->w) last=s->w;
    uint8_t *out=s->rgb+(size_t)j*s->w*3;
    bool centred=centred_mapping(s);
#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
    bool mirror=false;
    if (centred && o->trap<0) {
        double x,a,b;
        orbit_point(s,true,0,j,&x,&a);
        orbit_point(s,true,0,s->h-1-j,&x,&b);
        mirror=a==-b && j!=s->h-1-j;
        if (mirror && j>s->h-1-j) return;
    }
    TrapBounds t={0};
    if (o->threshold>0 && o->threshold<1 && fabs(o->k)*sqrt(o->escape)<1.e7) {
        double pi=180*DEG, angle=acos(2*o->threshold-1)/(2*pi);
        t=(TrapBounds){o->k/360.,(1-o->threshold)/(pi*pi)-1.e-9,angle*angle+1.e-9};
    }
    if (last-first>=ORBIT_LANES) {
        Lane lanes[ORBIT_TILE];
        int n=0;
        for (int k=first; k<last; ++k) {
            double u,v;
            if (!orbit_point(s,centred,k,j,&u,&v)) memset(out+3*k,255,3);
            else if (o->trap<0 && o->escape>=4 && interior(u,v))
                memcpy(out+3*k,o->palette+3*o->iterations,3);
            else lanes[n++]=(Lane){u,v,0,0,k};
        }
        /* Bound wasted work in sparsely occupied groups late in the orbit. */
        for (int start=0, span=o->trap<0?32:16; n; span=span<256?span*2:span) {
            bool trap=o->trap>=0 && start>=o->trap;
            int end=start+span;
            if (!trap && o->trap>start && end>=o->trap) { end=o->trap; span=16; }
            if (end>o->iterations) end=o->iterations;
            if (trap) n=orbit_group(o,lanes,n,start,end,true,t,out);
            else n=orbit_group(o,lanes,n,start,end,false,t,out);
            start=end;
        }
    } else
#endif
    for (int i=first; i<last; ++i) {
        double u,v;
        if (!orbit_point(s,centred,i,j,&u,&v)) memset(out+3*i,255,3);
        else memcpy(out+3*i,o->palette+3*orbit_scalar(o,u,v),3);
    }
#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
    if (mirror) memcpy(s->rgb+((size_t)(s->h-1-j)*s->w+first)*3,out+3*first,(size_t)(last-first)*3);
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

static void palette_run(int run, void *arg)
{
    Shade *s=arg;
    Orbit *o=&s->orbit;
    int start=run*512,end=start+512;
    if (end>o->iterations+1) end=o->iterations+1;
    for (int n=start; n<end; ++n)
        for (int c=0; c<3; ++c) {
            double q=sqrt(n)*o->freq[c]+o->phase[c];
            double val=n==o->iterations?o->solid[c]:(sin(q*DEG)+o->bias[c])/o->divisor[c];
            o->palette[n*3+c]=component(s,c,val);
        }
}

static bool array(gh_doc *doc, gh_obj *arr, double *v, int n, bool bounds)
{
    if (gh_array_len(arr)!=(size_t)n) return false;
    for (int i=0; i<n; ++i) {
        v[i]=gh_obj_as_double(gh_array_get(doc,arr,i),NAN);
        if (!isfinite(v[i]) || (bounds && i%2 && v[i]<v[i-1])) return false;
    }
    return true;
}

int gh_try_ps4_shading(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (!gh_dict_get(page->resources,"Shading") || w<=0 || h<=0 ||
        w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX) return 0;
    gh_obj *sh=NULL;
    gh_mat ctm;
    if (!gh_page_is_single_shading(doc,page,&sh,&ctm) ||
        gh_obj_as_int(gh_dict_resolve(doc,sh,"ShadingType"),0)!=1 || gh_dict_get(sh,"BBox")) return 0;
    gh_obj *fn=gh_dict_resolve(doc,sh,"Function");
    if (!fn || fn->type!=GH_OBJ_STREAM) return 0;
    gh_obj *dict=fn->u.stream.dict;
    if (gh_obj_as_int(gh_dict_resolve(doc,dict,"FunctionType"),0)!=4) return 0;
    Shade s={.doc=doc,.w=w,.h=h,.rgb=out,.box={0,1,0,1}};
    gh_obj *box=gh_dict_resolve(doc,sh,"Domain"), *matrix=gh_dict_resolve(doc,sh,"Matrix");
    double m[6]={1,0,0,1,0,0};
    if ((box && !array(doc,box,s.box,4,true)) || (matrix && !array(doc,matrix,m,6,false)) ||
        !array(doc,gh_dict_resolve(doc,dict,"Domain"),s.domain,4,true)) return 0;
    gh_mat local={m[0],m[1],m[2],m[3],m[4],m[5]};
    gh_mat page_map=gh_mat_mul(ctm,gh_page_to_device_mat(page,w,h));
    if (!gh_mat_inv(gh_mat_mul(local,page_map),&s.map)) return 0;
    gh_obj *colorspace=gh_dict_resolve(doc,sh,"ColorSpace");
    s.cs=gh_cs_parse(doc,colorspace,page->resources,0);
    if (!s.cs) return 0;
    int handled=0;
#ifdef GH_CUDA
    /* Overlap initialization with decoding a large integer-domain program.
     * Only a full symbolic match below can dispatch the device kernel. */
    pthread_t init;
    bool started=s.cs->kind==GH_CS_RGB && s.domain[0]>=0 && s.domain[2]>=0 &&
        s.domain[1]<=INT32_MAX && s.domain[3]<=65535 && fn->u.stream.data_len>=131072 &&
        w*h>=250000 && w*h<=16000000 && !getenv("GH_DISABLE_CUDA") &&
        !pthread_create(&init,NULL,prepare_device,doc);
#endif
    if (s.cs->n_comps<1 || s.cs->n_comps>4 ||
        !array(doc,gh_dict_resolve(doc,dict,"Range"),s.range,s.cs->n_comps*2,true) ||
        gh_decode_stream(doc,fn,32u<<20,&s.code,&s.len)!=GH_OK || !s.len) goto done;
    Source src={s.code,s.code+s.len};
    gh_pool *pool=gh_doc_pool(doc);
    if (s.cs->kind==GH_CS_RGB && orbit_program(src,&s.orbit)) {
        s.orbit.palette=malloc((size_t)(s.orbit.iterations+1)*3);
        if (!s.orbit.palette) { handled=-1; goto done; }
        gh_pool_run(pool,palette_run,&s,s.orbit.iterations/512+1);
        gh_pool_run(pool,orbit_tile,&s,h*((w+ORBIT_TILE-1)/ORBIT_TILE));
    } else if (s.cs->kind==GH_CS_RGB && round_program(src,&s.rounds) &&
               s.domain[0]>=0 && s.domain[1]<=INT32_MAX &&
               s.domain[2]>=0 && s.domain[3]<=65535 &&
               (s.rounds.n>=2 || s.domain[3]<s.rounds.modulus)) {
#ifdef GH_CUDA
        void *device=NULL;
        bool attempted=started;
        if (started) { pthread_join(init,&device); started=false; }
        if (!cuda_rounds(&s,device,attempted))
#endif
        {
#if (defined(__AVX2__) && defined(__FMA__)) || defined(GH_NEON_ROUNDS)
            Rounds *r=&s.rounds;
            int p=r->modulus;
            if (p<=4096 && (p&1) && (r->words=malloc(r->n*sizeof(int16_t)))) {
                for (int k=0; k<r->n; ++k) {
                    int key=((int)r->keys[k]<<16)%p;
                    r->words[k]=(int16_t)(key>p/2?key-p:key);
                }
            }
#endif
            gh_pool_run(pool,round_block,&s,(w*h+ROUND_PIXELS-1)/ROUND_PIXELS);
            free(s.rounds.words);
        }
    } else {
        atomic_init(&s.failed,false);
        gh_pool_run(pool,general_row,&s,h);
        if (atomic_load(&s.failed)) goto done;
    }
    handled=1;
done:
#ifdef GH_CUDA
    if (started) pthread_join(init,NULL);
#endif
    free(s.orbit.palette);
    free(s.rounds.keys);
    free(s.code);
    gh_cs_free(s.cs);
    return handled;
}
