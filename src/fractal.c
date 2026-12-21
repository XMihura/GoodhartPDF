#include "goodhart.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern int gh_fast_op(const uint8_t **, const uint8_t *, char[4], double[6], char[128], char *);
extern int gh_fast_numbers(gh_doc *, gh_obj *, const char *, double *, int);
extern int gh_fast_matrix(gh_doc *, gh_obj *, gh_mat *);
extern int gh_fast_leaf_masks(gh_doc *, gh_obj *, gh_mat, int, uint8_t *, uint8_t *, uint8_t[3],
                              gh_obj **, gh_mat *);
extern void gh_fast_label(uint8_t *, int, int, gh_mat, const char *, const uint8_t *);
extern int gh_fast_label_font(gh_doc *, gh_obj *);

enum { NODES=64, DRAWS=32, MASKS=16, TABLE=1024 };

typedef struct { float v[4]; } pixel; /* premultiplied RGBA */
typedef struct {
    gh_obj *object;
    gh_mat to_form, shade_to_group;
    double x,y,r,dr,bbox[4];
    int extend[2];
    float gray[TABLE+1];
    gh_mat cache_inv;
    float *cache;
    int cache_w, cache_h;
} radial;

typedef struct node node;
typedef struct {
    double size;
    uint8_t color[3];
} label_state;
typedef struct {
    gh_mat m, mask_ctm;
    float ca, CA;
    gh_blend_mode mode;
    radial *mask;
    node *child;
    label_state label;
} instance;

struct node {
    gh_obj *form;
    int n, size, ready, depth;
    double bbox[4];
    gh_mat to_tex;
    instance calls[DRAWS];
    pixel *bitmap;
    int pooled;
    uint8_t *stroke;
    float ink[3];
};

typedef struct {
    gh_doc *doc;
    node nodes[NODES];
    radial masks[MASKS];
    int nn, nm;
    size_t texels, used;
    pixel *slab;
    char label[256];
    gh_mat text;
    uint8_t color[3];
} scene;

static inline float clamp(float x) { return !(x > 0) ? 0 : x >= 1 ? 1 : x; }
static uint8_t sample_byte(float x) { return (uint8_t)(clamp(x)*255+.5f); }

static gh_obj *mask_shading(gh_doc *doc, gh_obj *form, radial *mask)
{
    gh_obj *d=form->u.stream.dict;
    gh_obj *res=gh_dict_resolve(doc,d,"Resources");
    gh_obj *group=gh_dict_resolve(doc,d,"Group");
    gh_mat form_matrix;
    if (!gh_obj_is_name(gh_dict_resolve(doc,d,"Subtype"),"Form") ||
        !gh_obj_is_name(gh_dict_resolve(doc,group,"S"),"Transparency") ||
        !gh_obj_is_name(gh_dict_resolve(doc,group,"CS"),"DeviceGray") ||
        gh_dict_get(d,"OC") || !gh_fast_matrix(doc,d,&form_matrix) ||
        !gh_fast_numbers(doc,d,"BBox",mask->bbox,4) ||
        mask->bbox[0]>=mask->bbox[2] || mask->bbox[1]>=mask->bbox[3])
        return NULL;
    uint8_t *buf=NULL;
    size_t len;
    if (gh_decode_stream(doc,form,65536,&buf,&len)!=GH_OK || !buf) return NULL;
    const uint8_t *p=buf;
    gh_mat stack[16], state=gh_mat_identity();
    gh_obj *sh=NULL;
    int depth=0;
    for (;;) {
        char name[128], op[4];
        double a[6];
        int n=gh_fast_op(&p,buf+len,op,a,name,NULL);
        if (n==-2 && !depth) break;
        if (!n && !strcmp(op,"q") && depth<16) stack[depth++]=state;
        else if (!n && !strcmp(op,"Q") && depth) state=stack[--depth];
        else if (n==6 && !strcmp(op,"cm"))
            state=gh_mat_mul((gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]},state);
        else if (!n && !strcmp(op,"sh") && !sh) {
            sh=gh_dict_resolve(doc,gh_dict_resolve(doc,res,"Shading"),name);
            if (!sh) break;
            mask->shade_to_group=state;
            mask->to_form=gh_mat_mul(state,form_matrix);
        } else { sh=NULL; break; }
    }
    free(buf);
    return sh;
}

static radial *get_mask(scene *s, gh_obj *object)
{
    for (int i=0;i<s->nm;i++) if (s->masks[i].object==object) return s->masks+i;
    gh_doc *doc=s->doc;
    if (s->nm==MASKS || !gh_obj_is_name(gh_dict_resolve(doc,object,"S"),"Luminosity") ||
        gh_dict_get(object,"TR") || gh_dict_get(object,"BC")) return NULL;
    gh_obj *form=gh_dict_resolve(doc,object,"G");
    if (!form || form->type!=GH_OBJ_STREAM) return NULL;
    radial *m=s->masks+s->nm;
    gh_obj *sh=mask_shading(doc,form,m);
    double a[6], domain[2]={0,1};
    if (!sh || gh_obj_as_int(gh_dict_resolve(doc,sh,"ShadingType"),0)!=3 ||
        gh_dict_get(sh,"BBox") ||
        (gh_dict_get(sh,"Domain") && !gh_fast_numbers(doc,sh,"Domain",domain,2)) ||
        !gh_obj_is_name(gh_dict_resolve(doc,sh,"ColorSpace"),"DeviceGray") ||
        !gh_fast_numbers(doc,sh,"Coords",a,6) || a[0]!=a[3] || a[1]!=a[4] ||
        a[2]<0 || a[5]<=a[2]) return NULL;
    gh_obj *fn=gh_dict_resolve(doc,sh,"Function");
    if (gh_obj_as_int(gh_dict_resolve(doc,fn,"FunctionType"),0)!=2 ||
        !gh_dict_get(fn,"N") || gh_array_len(gh_dict_resolve(doc,fn,"Domain"))!=2) return NULL;
    gh_obj *extend=gh_dict_resolve(doc,sh,"Extend");
    if (extend && gh_array_len(extend)!=2) return NULL;
    for (int i=0;i<2;i++) {
        gh_obj *flag=gh_array_get(doc,extend,i);
        if (extend && (!flag || flag->type!=GH_OBJ_BOOL)) return NULL;
        m->extend[i]=gh_obj_as_bool(flag,false);
    }
    m->object=object;
    m->x=a[0]; m->y=a[1]; m->r=a[2]; m->dr=a[5]-a[2];
    /* The shading maps radius to a parameter. The function then clips
     * that parameter to its own Domain and its output to Range. */
    for (int i=0;i<=TABLE;i++) {
        double t=domain[0]+(domain[1]-domain[0])*((double)i/TABLE),gray;
        if (gh_eval_function(doc,fn,&t,1,&gray,1)!=GH_OK) return NULL;
        m->gray[i]=clamp(gray);
    }
    ++s->nm;
    return m;
}

static node *lookup(scene *s, gh_obj *form)
{
    if (!form || form->type!=GH_OBJ_STREAM || form->u.stream.obj_num<=0) return NULL;
    for (int i=0;i<s->nn;i++) {
        if (s->nodes[i].form->u.stream.obj_num==form->u.stream.obj_num) return s->nodes+i;
    }
    if (s->nn>=NODES) return NULL;
    node *v=s->nodes+s->nn;
    gh_obj *d=form->u.stream.dict;
    if (!gh_obj_is_name(gh_dict_resolve(s->doc,d,"Subtype"),"Form") || gh_dict_get(d,"OC") ||
        !gh_fast_numbers(s->doc,d,"BBox",v->bbox,4) || !(v->bbox[2]>v->bbox[0]) ||
        !(v->bbox[3]>v->bbox[1])) return NULL;
    v->form=form;
    ++s->nn;
    return v;
}

static int read_calls(scene *s, node *parent, gh_obj *res, const uint8_t *data, size_t len, gh_mat m)
{
    if (!data || !len) return 0;
    gh_doc *doc=s->doc;
    instance stack[32], st={.m=m,.ca=1,.CA=1};
    int depth=0, bt=0;
    const uint8_t *p=data;
    gh_mat tm=gh_mat_identity();
    for (;;) {
        char name[128],op[4],label[256];
        double a[6];
        int n=gh_fast_op(&p,data+len,op,a,name,label);
        if (n<0) return n==-2 && !depth && !bt && parent->n;
        if (!n && !strcmp(op,"q") && depth<32) stack[depth++]=st;
        else if (!n && !strcmp(op,"Q") && depth) st=stack[--depth];
        else if (n==6 && !strcmp(op,"cm"))
            st.m=gh_mat_mul((gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]},st.m);
        else if (!n && !strcmp(op,"gs")) {
            gh_obj *gs=gh_dict_resolve(doc,gh_dict_resolve(doc,res,"ExtGState"),name);
            if (!gs || gs->type!=GH_OBJ_DICT) return 0;
            /* Only the following graphics state parameters are implemented
             * in the cached transparency compositor. */
            for (size_t i=0;i<gs->u.dict.len;i++) {
                const char *key=gs->u.dict.entries[i].key;
                if (strcmp(key,"Type") && strcmp(key,"BM") && strcmp(key,"ca") &&
                    strcmp(key,"CA") && strcmp(key,"SMask")) return 0;
            }
            gh_obj *bm=gh_dict_resolve(doc,gs,"BM");
            if (bm) st.mode=gh_parse_blend_mode(bm);
            st.ca=gh_obj_as_double(gh_dict_resolve(doc,gs,"ca"),st.ca);
            st.CA=gh_obj_as_double(gh_dict_resolve(doc,gs,"CA"),st.CA);
            if (!(st.ca>=0 && st.ca<=1 && st.CA>=0 && st.CA<=1)) return 0;
            gh_obj *mask=gh_dict_resolve(doc,gs,"SMask");
            if (mask) {
                st.mask_ctm=st.m;
                if (gh_obj_is_name(mask,"None")) st.mask=NULL;
                else if (!(st.mask=get_mask(s,mask))) return 0;
            }
        } else if (!n && !strcmp(op,"Do") && parent->n<DRAWS) {
            if (!parent->form && s->label[0]) return 0;
            gh_obj *form=gh_dict_resolve(doc,gh_dict_resolve(doc,res,"XObject"),name);
            node *child=lookup(s,form);
            gh_mat fm;
            if (!child || !gh_fast_matrix(doc,form->u.stream.dict,&fm)) return 0;
            instance *call=parent->calls+parent->n++;
            *call=st;
            call->m=gh_mat_mul(fm,st.m);
            call->child=child;
        } else if (parent->form) return 0;
        else if (n==3 && (!strcmp(op,"rg") || !strcmp(op,"sc") || !strcmp(op,"scn"))) {
            for (int c=0;c<3;c++) st.label.color[c]=sample_byte(a[c]);
        } else if (!n && !strcmp(op,"cs") && !strcmp(name,"DeviceRGB")) {
            memset(st.label.color,0,sizeof(st.label.color));
        }
        else if (!n && !strcmp(op,"BT") && !bt) { tm=gh_mat_identity(); bt=1; }
        else if (!n && !strcmp(op,"ET") && bt) bt=0;
        else if (bt && n==1 && !strcmp(op,"Tf")) {
            gh_obj *font=gh_dict_resolve(doc,gh_dict_resolve(doc,res,"Font"),name);
            if (!gh_fast_label_font(doc,font)) return 0;
            st.label.size=a[0];
        }
        else if (bt && n==2 && !strcmp(op,"Td")) tm=gh_mat_mul((gh_mat){1,0,0,1,a[0],a[1]},tm);
        else if (bt && n==6 && !strcmp(op,"Tm")) tm=(gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]};
        else if (bt && !n && (!strcmp(op,"Tj") || !strcmp(op,"TJ")) && !s->label[0]) {
            if (st.ca!=1 || st.mode!=GH_BM_NORMAL || st.mask || !st.label.size) return 0;
            for (const unsigned char *q=(const unsigned char *)label;*q;q++)
                if (*q<32 || *q>126) return 0;
            double fs=st.label.size;
            s->text=gh_mat_mul((gh_mat){fs,0,0,fs,0,0},gh_mat_mul(tm,st.m));
            memcpy(s->color,st.label.color,3);
            strcpy(s->label,label);
        } else return 0;
    }
}

/* Compile the straight-line arithmetic subset of a Type 4 function
 * once per texture. Stack permutations move register numbers at compile
 * time. Branches, dynamic permutations and larger programs use the VM. */
enum { REGISTERS=64 };
typedef struct {
    int op, a, b;
    double value;
} instruction;
typedef struct {
    instruction code[REGISTERS];
    int result[3], count;
} program;

static const uint8_t *space(const uint8_t *p,const uint8_t *end)
{
    while (p<end) {
        if (*p<=' ') ++p;
        else if (*p=='%') while (p<end && *p!='\r' && *p!='\n') ++p;
        else break;
    }
    return p;
}

static int compile_leaf(program *fn,const uint8_t *data,size_t len)
{
    if (!data || !len) return 0;
    const uint8_t *end=data+len,*p=space(data,end);
    if (p==end || *p++!='{') return 0;
    int stack[REGISTERS]={0,1},n=2,next=2;
    while ((p=space(p,end))<end && *p!='}') {
        const uint8_t *t=p;
        while (p<end && *p>' ' && *p!='%' && *p!='{' && *p!='}') ++p;
        size_t size=p-t;
        if (!size || size>96 || n==REGISTERS || next==REGISTERS) return 0;
#define TOKEN(str) (size==sizeof(str)-1 && !memcmp(t,str,sizeof(str)-1))
        instruction *v=fn->code+next;
        if (*t=='+' || *t=='-' || *t=='.' || (*t>='0' && *t<='9')) {
            const uint8_t *q;
            if (!gh_read_double(t,p,&q,&v->value) || q!=p || !isfinite(v->value)) return 0;
            v->op='#';
        } else if (TOKEN("dup") && n) {
            stack[n]=stack[n-1]; n++;
            continue;
        } else if (TOKEN("exch") && n>=2) {
            int tmp=stack[n-2]; stack[n-2]=stack[n-1]; stack[n-1]=tmp;
            continue;
        } else if (TOKEN("copy") || TOKEN("roll")) {
            int roll=TOKEN("roll");
            if (n<1+roll) return 0;
            instruction a=fn->code[stack[--n]],b=roll ? fn->code[stack[--n]] : a;
            if (a.op!='#' || b.op!='#' || fabs(a.value)>REGISTERS ||
                b.value<1 || b.value>n || (int)a.value!=a.value || (int)b.value!=b.value) return 0;
            int k=(int)b.value;
            if (!roll) {
                if (n+k>REGISTERS) return 0;
                memcpy(stack+n,stack+n-k,(size_t)k*sizeof(int));
                n+=k;
            } else {
                int tmp[REGISTERS],shift=((int)a.value%k+k)%k;
                memcpy(tmp,stack+n-k,(size_t)k*sizeof(int));
                for (int i=0;i<k;i++) stack[n-k+(i+shift)%k]=tmp[i];
            }
            continue;
        } else if ((TOKEN("sin") || TOKEN("cos")) && n) {
            v->op=*t;
            v->a=stack[--n];
        } else if (n>=2 && (TOKEN("add") || TOKEN("sub") || TOKEN("mul") || TOKEN("div"))) {
            v->op=TOKEN("sub") ? '-' : *t;
            v->b=stack[--n]; v->a=stack[--n];
        } else return 0;
        stack[n++]=next++;
#undef TOKEN
    }
    if (p==end || space(p+1,end)!=end || n<3 || n>5) return 0;
    memcpy(fn->result,stack+n-3,sizeof(fn->result));
    fn->count=next;
    return 1;
}

static inline double bounded(double x,const double *range)
{
    return x>range[0] ? (x<range[1] ? x : range[1]) : range[0];
}

static int evaluate(const program *fn,const double *domain,const double *range,
                    const double *in,double *out)
{
    double v[REGISTERS];
    v[0]=bounded(in[0],domain); v[1]=bounded(in[1],domain+2);
    if (!isfinite(v[0]) || !isfinite(v[1])) return GH_ERR_FORMAT;
    for (int i=2;i<fn->count;i++) {
        const instruction *op=fn->code+i;
        double a=v[op->a], b=v[op->b];
        switch (op->op) {
        case '#': v[i]=op->value; break;
        case 's': v[i]=sin(a*(3.14159265358979323846/180.)); break;
        case 'c': v[i]=cos(a*(3.14159265358979323846/180.)); break;
        case 'a': v[i]=a+b; break;
        case '-': v[i]=a-b; break;
        case 'm': v[i]=a*b; break;
        default:
            if (!b) return GH_ERR_FORMAT;
            v[i]=a/b;
        }
        if (!isfinite(v[i])) return GH_ERR_FORMAT;
    }
    for (int k=0;k<3;k++) out[k]=bounded(v[fn->result[k]],range+2*k);
    return GH_OK;
}

typedef struct {
    node *v;
    gh_mat from_tex;
    double domain[4], range[6], bounds[4];
    uint8_t *clip, *code;
    size_t len;
    program fn;
    int failed[128];
} shading;

static void shade_rows(int i, void *ctx)
{
    shading *s=ctx;
    int n=s->v->size;
    int end=(i+1)*2;
    if (end>n) end=n;
    for (int y=i*2;y<end;y++) {
        for (int x=0;x<n;x++) {
            int pos=y*n+x;
            if (!s->clip[pos]) continue;
            double in[2],out[3];
            gh_mat_apply(s->from_tex,x+.5,y+.5,&in[0],&in[1]);
            if (in[0]<s->bounds[0] || in[0]>s->bounds[1] ||
                in[1]<s->bounds[2] || in[1]>s->bounds[3]) continue;
            int rc=s->fn.count ? evaluate(&s->fn,s->domain,s->range,in,out) :
                gh_ps4_eval_vm(s->code,s->len,s->domain,2,s->range,3,in,out);
            if (rc!=GH_OK) {
                s->failed[i]=1;
                return;
            }
            pixel *p=s->v->bitmap+pos;
            p->v[3]=s->clip[pos]/255.f;
            for (int c=0;c<3;c++) p->v[c]=p->v[3]*clamp(out[c]);
        }
    }
}

static int leaf(scene *scene, node *v)
{
    gh_doc *doc=scene->doc;
    int n=v->size;
    shading s={.v=v};
    s.clip=calloc((size_t)n*n,1);
    v->stroke=calloc((size_t)n*n,1);
    uint8_t ink[3];
    gh_obj *sh=NULL;
    gh_mat m,sm;
    int ok=0;
    if (!s.clip || !v->stroke ||
        !gh_fast_leaf_masks(doc,v->form,v->to_tex,n,s.clip,v->stroke,ink,&sh,&m) ||
        gh_obj_as_int(gh_dict_resolve(doc,sh,"ShadingType"),0)!=1 ||
        !gh_obj_is_name(gh_dict_resolve(doc,sh,"ColorSpace"),"DeviceRGB") ||
        !gh_fast_numbers(doc,sh,"Domain",s.bounds,4) || !gh_fast_matrix(doc,sh,&sm) ||
        !gh_mat_inv(gh_mat_mul(sm,m),&s.from_tex)) goto done;
    gh_obj *fn=gh_dict_resolve(doc,sh,"Function");
    if (!fn || fn->type!=GH_OBJ_STREAM ||
        gh_obj_as_int(gh_dict_resolve(doc,fn->u.stream.dict,"FunctionType"),0)!=4 ||
        !gh_fast_numbers(doc,fn->u.stream.dict,"Range",s.range,6) ||
        !gh_fast_numbers(doc,fn->u.stream.dict,"Domain",s.domain,4) ||
        gh_decode_stream(doc,fn,4096,&s.code,&s.len)!=GH_OK) goto done;
    for (int c=0;c<3;c++) v->ink[c]=ink[c]/255.f;
    int compiled=compile_leaf(&s.fn,s.code,s.len);
    /* The masked leaf can be much sparser than its allocation. */
    int active=0;
    if (compiled) for (int i=0;i<n*n && active<=1024;i++) active+=s.clip[i]!=0;
    if (compiled && (n<=96 || active<=1024)) {
        for (int i=0;i<(n+1)/2;i++) shade_rows(i,&s);
    } else gh_pool_run(gh_doc_pool(doc),shade_rows,&s,(n+1)/2);
    for (int i=0;i<(n+1)/2;i++) if (s.failed[i]) goto done;
    ok=1;
done:
    free(s.clip);
    free(s.code);
    return ok;
}

/* Composite directly in premultiplied space. Only non-separable modes
 * require unassociated colors and the general PDF blending equations. */
static inline void blend(pixel *b, pixel a, float opacity, gh_blend_mode mode)
{
    float ab=b->v[3], as=a.v[3];
    if (as<=0 || opacity<=0) return;
    float keep=1-opacity*as;
    if (ab<=0 || mode==GH_BM_NORMAL) {
        for (int i=0;i<3;i++) b->v[i]=keep*b->v[i]+opacity*a.v[i];
    } else if (mode==GH_BM_MULTIPLY) {
        for (int i=0;i<3;i++) b->v[i]=keep*b->v[i]+opacity*a.v[i]*(1-ab+b->v[i]);
    } else if (mode==GH_BM_SCREEN) {
        for (int i=0;i<3;i++) b->v[i]+=opacity*a.v[i]*(1-b->v[i]);
    } else if (mode==GH_BM_DIFFERENCE) {
        for (int i=0;i<3;i++) {
            float u=b->v[i]*as, v=a.v[i]*ab;
            b->v[i]+=opacity*(a.v[i]-2*(u<v?u:v));
        }
    } else {
        double base[3],src[3],result[3];
        for (int i=0;i<3;i++) { base[i]=b->v[i]/ab; src[i]=a.v[i]/as; }
        gh_blend_rgb(mode,base,src,result);
        for (int i=0;i<3;i++)
            b->v[i]=keep*b->v[i]+opacity*((1-ab)*a.v[i]+ab*as*result[i]);
    }
    b->v[3]=ab+as*opacity*(1-ab);
}

typedef struct {
    instance *call;
    gh_mat uv, mask;
    int x0,x1,y0,y1;
    const float *alpha;
    int populate;
} layer;

typedef struct {
    int w,h,count;
    layer layers[DRAWS];
    pixel *bitmap;
    uint8_t *rgb;
    int isolated, clip;
    gh_mat page_to_tex;
    int failed[128];
} canvas;

static inline float mask_value(radial *m, gh_mat inv, int x, int y)
{
    double sx,sy,gx,gy;
    gh_mat_apply(inv,x+.5,y+.5,&sx,&sy);
    gh_mat_apply(m->shade_to_group,sx,sy,&gx,&gy);
    if (gx<m->bbox[0] || gy<m->bbox[1] || gx>=m->bbox[2] || gy>=m->bbox[3]) return 0;
    float a=sx-m->x,b=sy-m->y;
    float value=(sqrtf(a*a+b*b)-m->r)/m->dr;
    if (!(value>0)) return value==0 || m->extend[0] ? m->gray[0] : 0;
    if (value>=1) return value==1 || m->extend[1] ? m->gray[TABLE] : 0;
    float index=value*TABLE;
    int k=(int)index;
    return m->gray[k]+(index-k)*(m->gray[k+1]-m->gray[k]);
}

static inline float bilinear(float a, float b, float c, float d, float x, float y)
{
    float top=a+x*(b-a), bottom=c+x*(d-c);
    return top+y*(bottom-top);
}

#if defined(__AVX2__)
/* Two adjacent RGBA pixels. The common interior case needs one load
 * from each of two rows of each footprint. Leave clamping at texture
 * boundaries and separate leaf strokes to the scalar path. */
static inline __m256 fetch2(const pixel *p, int i, int j)
{
    return _mm256_loadu2_m128(p[j].v,p[i].v);
}

static inline void blend2(pixel *dst, __m256 src, __m256 opacity, gh_blend_mode mode)
{
    __m256 b=_mm256_loadu_ps(dst->v), one=_mm256_set1_ps(1);
    __m256 ab=_mm256_permute_ps(b,255), as=_mm256_permute_ps(src,255);
    __m256 a=opacity*src;
    __m256 rgb;
    if (mode==GH_BM_SCREEN) {
        rgb=b+a*(one-b);
    } else if (mode==GH_BM_MULTIPLY) {
        rgb=(one-opacity*as)*b+a*(one-ab+b);
    } else if (mode==GH_BM_DIFFERENCE) {
        __m256 m=_mm256_min_ps(b*as,src*ab);
        rgb=b+opacity*(src-(m+m));
    } else if (mode==GH_BM_NORMAL || _mm256_testz_si256(_mm256_castps_si256(ab),_mm256_castps_si256(ab))) {
        rgb=(one-opacity*as)*b+a;
    } else {
        pixel pair[2];
        _mm256_storeu_ps(pair[0].v,src);
        blend(dst,pair[0],_mm_cvtss_f32(_mm256_castps256_ps128(opacity)),mode);
        blend(dst+1,pair[1],_mm_cvtss_f32(_mm256_extractf128_ps(opacity,1)),mode);
        return;
    }
    __m256 alpha=ab+as*opacity*(one-ab);
    _mm256_storeu_ps(dst->v,_mm256_blend_ps(rgb,alpha,0x88));
}

/* Pack four premultiplied pixels against opaque white, dropping alpha. */
static inline __m256i on_paper(const pixel *p)
{
    __m256 a=_mm256_loadu_ps(p->v);
    __m256 v=a+(_mm256_set1_ps(1)-_mm256_permute_ps(a,255));
    return _mm256_cvttps_epi32(v*_mm256_set1_ps(255)+_mm256_set1_ps(.5f));
}

static inline void pack_four(uint8_t *dst,const pixel *p)
{
    __m256i v=_mm256_packus_epi32(on_paper(p),on_paper(p+2));
    __m128i bytes=_mm_packus_epi16(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    bytes=_mm_shuffle_epi8(bytes,_mm_setr_epi8(0,1,2,8,9,10,4,5,6,12,13,14,-1,-1,-1,-1));
    memcpy(dst,&bytes,12);
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t sample_rgba(const pixel *p,int n,float32x4_t fx,float32x4_t fy)
{
    float32x4_t top=vld1q_f32(p->v),bottom=vld1q_f32(p[n].v);
    top=vfmaq_f32(top,vsubq_f32(vld1q_f32(p[1].v),top),fx);
    bottom=vfmaq_f32(bottom,vsubq_f32(vld1q_f32(p[n+1].v),bottom),fx);
    return vfmaq_f32(top,vsubq_f32(bottom,top),fy);
}

/* Compute Ab*As*SetLum(Cb,Lum(Cs)) without unpremultiplying either
 * operand. Clip the deviations from the new luminosity in [0,Ab*As].
 * The alpha lane is excluded from the extrema by setting it to zero. */
static inline float32x4_t luminosity(float32x4_t b,float32x4_t src,float ab,float as)
{
    const float32x4_t weights={.30f,.59f,.11f,0};
    float lb=vaddvq_f32(vmulq_f32(b,weights));
    float target=ab*vaddvq_f32(vmulq_f32(src,weights));
    float32x4_t delta=vmulq_n_f32(vsubq_f32(b,vdupq_n_f32(lb)),as);
    delta=vsetq_lane_f32(0,delta,3);
    float lo=vminvq_f32(delta),hi=vmaxvq_f32(delta);
    float scale=1,room=ab*as-target;
    if (lo < -target) scale=-target/lo;
    if (hi>room && hi>0) scale=fminf(scale,room/hi);
    return vfmaq_n_f32(vdupq_n_f32(target),delta,scale);
}

static inline void blend_rgba(pixel *dst,float32x4_t src,float opacity,gh_blend_mode mode)
{
    float32x4_t b=vld1q_f32(dst->v);
    float32x4_t ab=vdupq_laneq_f32(b,3),as=vdupq_laneq_f32(src,3);
    float32x4_t one=vdupq_n_f32(1),a=vmulq_n_f32(src,opacity),rgb;
    float32x4_t keep=vfmsq_n_f32(one,as,opacity);
    if (mode==GH_BM_NORMAL)
        rgb=vfmaq_f32(a,b,keep);
    else if (mode==GH_BM_SCREEN)
        rgb=vfmaq_f32(b,a,vsubq_f32(one,b));
    else if (mode==GH_BM_MULTIPLY)
        rgb=vfmaq_f32(vmulq_f32(b,keep),a,vaddq_f32(vsubq_f32(one,ab),b));
    else if (mode==GH_BM_DIFFERENCE) {
        float32x4_t m=vminq_f32(vmulq_f32(b,as),vmulq_f32(src,ab));
        rgb=vfmaq_n_f32(b,vsubq_f32(src,vaddq_f32(m,m)),opacity);
    } else if (mode==GH_BM_LUMINOSITY) {
        if (vgetq_lane_f32(as,0)<=0 || opacity<=0) return;
        if (vgetq_lane_f32(ab,0)<=0) { vst1q_f32(dst->v,a); return; }
        float32x4_t lum=luminosity(b,src,vgetq_lane_f32(ab,0),vgetq_lane_f32(as,0));
        float32x4_t mixed=vfmaq_f32(lum,src,vsubq_f32(one,ab));
        rgb=vfmaq_n_f32(vmulq_f32(b,keep),mixed,opacity);
    } else {
        pixel p;
        vst1q_f32(p.v,src);
        blend(dst,p,opacity,mode);
        return;
    }
    float32x4_t alpha=vfmaq_f32(ab,vmulq_n_f32(as,opacity),vsubq_f32(one,ab));
    vst1q_f32(dst->v,vcopyq_laneq_f32(rgb,3,alpha,3));
}

static inline uint16x4_t on_paper(const pixel *p)
{
    float32x4_t a=vld1q_f32(p->v);
    a=vaddq_f32(a,vdupq_n_f32(1-vgetq_lane_f32(a,3)));
    return vqmovn_u32(vcvtaq_u32_f32(vmulq_n_f32(a,255)));
}

static inline void pack_four(uint8_t *dst,const pixel *p)
{
    uint8x8_t lo=vqmovn_u16(vcombine_u16(on_paper(p),on_paper(p+1)));
    uint8x8_t hi=vqmovn_u16(vcombine_u16(on_paper(p+2),on_paper(p+3)));
    uint8x16_t rgb=vqtbl1q_u8(vcombine_u8(lo,hi),(uint8x16_t){0,1,2,4,5,6,8,9,10,12,13,14,0,0,0,0});
    memcpy(dst,&rgb,12);
}
#endif

static inline float layer_alpha(const layer *l,int x,int y)
{
    radial *mask=l->call->mask;
    if (!mask) return 1;
    if (l->alpha) return l->alpha[y*mask->cache_w+x];
    return mask_value(mask,l->mask,x,y);
}

static inline void trim(float origin,float step,int n,int *left,int *right)
{
    if (!(fabsf(step)>1.e-6f) || !isfinite(origin) || !isfinite(step)) return;
    float a=-origin/step,b=(n-origin)/step;
    float start=fminf(a,b)-1,stop=fmaxf(a,b)+2;
    if (start>=*right || stop<=*left) { *right=*left; return; }
    if (start>*left) *left=(int)start;
    if (stop<*right) *right=(int)stop;
}

static void draw_layer(layer *l, pixel *row, int y)
{
    instance *c=l->call;
    node *v=c->child;
    int n=v->size;
    gh_mat m=l->uv;
    float sx=m.a, sy=m.b;
    float tx=m.c*(y+.5)+m.e+.5*m.a, ty=m.d*(y+.5)+m.f+.5*m.b;
#if defined(__AVX2__)
    const __m128 step=_mm_setr_ps(sx,sy,sx,sy);
    const __m128 offset=_mm_setr_ps(tx,ty,tx,ty);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t step={sx,sy,sx,sy},offset={tx,ty,tx,ty};
#endif
    int left=l->x0,right=l->x1;
    trim(tx,sx,n,&left,&right);
    trim(ty,sy,n,&left,&right);
    for (int x=left;x<right;x++) {
#if defined(__AVX2__)
        if (!v->stroke && x+1<right) {
            __m128 uv=step*_mm_setr_ps(x,x,x+1,x+1)+offset-_mm_set1_ps(.5f);
            __m128 valid=_mm_and_ps(_mm_cmpge_ps(uv,_mm_setzero_ps()),_mm_cmplt_ps(uv,_mm_set1_ps(n-1)));
            if (_mm_movemask_ps(valid)==15) {
                __m128i ij=_mm_cvttps_epi32(uv);
                __m128 weight=uv-_mm_cvtepi32_ps(ij);
                __m128i index=_mm_madd_epi16(_mm_packs_epi32(ij,ij),_mm_setr_epi16(1,n,1,n,1,n,1,n));
                int i=_mm_cvtsi128_si32(index),j=_mm_extract_epi32(index,1);
                __m256 f=_mm256_insertf128_ps(_mm256_castps128_ps256(weight),_mm_movehl_ps(weight,weight),1);
                __m256 fx=_mm256_permute_ps(f,0), fy=_mm256_permute_ps(f,85);
                const pixel *p=v->bitmap;
                __m256 a=fetch2(p,i,j), b=fetch2(p+1,i,j);
                __m256 c0=fetch2(p+n,i,j), d=fetch2(p+n+1,i,j);
                __m256 top=a+fx*(b-a), bottom=c0+fx*(d-c0);
                __m256 opacity=_mm256_set1_ps(c->ca);
                if (c->mask) {
                    __m128 u=_mm_set1_ps(layer_alpha(l,x,y)), t=_mm_set1_ps(layer_alpha(l,x+1,y));
                    opacity*=_mm256_set_m128(t,u);
                }
                blend2(row+x,top+fy*(bottom-top),opacity,c->mode);
                x++;
                continue;
            }
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (!v->stroke && x+1<right) {
            float32x4_t uv=vfmaq_f32(offset,step,(float32x4_t){x,x,x+1,x+1});
            uv=vsubq_f32(uv,vdupq_n_f32(.5f));
            uint32x4_t valid=vandq_u32(vcgezq_f32(uv),vcltq_f32(uv,vdupq_n_f32(n-1)));
            if (vminvq_u32(valid)) {
                int32x4_t ij=vcvtq_s32_f32(uv);
                float32x4_t f=vsubq_f32(uv,vcvtq_f32_s32(ij));
                int32x4_t xy=vmulq_s32(ij,(int32x4_t){1,n,1,n});
                int32x2_t index=vpadd_s32(vget_low_s32(xy),vget_high_s32(xy));
                const pixel *p=v->bitmap+vget_lane_s32(index,0);
                const pixel *q=v->bitmap+vget_lane_s32(index,1);
                float32x4_t a=sample_rgba(p,n,vdupq_laneq_f32(f,0),vdupq_laneq_f32(f,1));
                float32x4_t b=sample_rgba(q,n,vdupq_laneq_f32(f,2),vdupq_laneq_f32(f,3));
                blend_rgba(row+x,a,c->ca*layer_alpha(l,x,y),c->mode);
                blend_rgba(row+x+1,b,c->ca*layer_alpha(l,x+1,y),c->mode);
                ++x;
                continue;
            }
        }
#endif
        float u=sx*x+tx, t=sy*x+ty;
        if (!(u>=0 && u<n && t>=0 && t<n)) continue;
        u-=.5f; t-=.5f;
        if (u<0) u=0;
        if (t<0) t=0;
        int i=(int)u, j=(int)t;
        float fx=u-i, fy=t-j;
        int off=j*n+i, right=off+(i<n-1), next=j<n-1 ? n : 0;
        pixel *p=v->bitmap;
        pixel src;
        for (int k=0;k<4;k++)
            src.v[k]=bilinear(p[off].v[k],p[right].v[k],p[off+next].v[k],p[right+next].v[k],fx,fy);
        float alpha=layer_alpha(l,x,y);
        blend(&row[x],src,c->ca*alpha,c->mode);
        if (v->stroke) {
            const uint8_t *s=v->stroke;
            float sa=bilinear(s[off],s[right],s[off+next],s[right+next],fx,fy)/255.f;
            pixel stroke={{sa*v->ink[0],sa*v->ink[1],sa*v->ink[2],sa}};
            blend(&row[x],stroke,c->CA*alpha,c->mode);
        }
    }
}

static void draw_rows(int idx, void *ctx)
{
    canvas *s=ctx;
    int nt=(s->h+7)/8;
    if (nt>128) nt=128;
    int top=s->h*idx/nt, bottom=s->h*(idx+1)/nt;
    pixel local[1024];
    pixel *scratch=s->rgb ? (s->w<=1024 ? local : malloc((size_t)s->w*sizeof(pixel))) : NULL;
    if (s->rgb && !scratch) { s->failed[idx]=1; return; }
    for (int y=top;y<bottom;y++) {
        pixel *row=scratch ? scratch : s->bitmap+(size_t)y*s->w;
        if (scratch && !s->isolated) {
            for (int i=0;i<s->w;i++) row[i]=(pixel){{1,1,1,1}};
        } else memset(row,0,(size_t)s->w*sizeof(pixel));
        for (int j=0;j<s->count;j++) {
            layer *l=s->layers+j;
            if (l->populate) {
                radial *r=l->call->mask;
                for (int x=0;x<s->w;x++) r->cache[y*s->w+x]=mask_value(r,l->mask,x,y);
            }
            if (y>=l->y0 && y<l->y1) draw_layer(l,row,y);
        }
        if (scratch) {
            uint8_t *dst=s->rgb+(size_t)y*s->w*3;
            int i=0;
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
            if (!s->clip) for (;i+3<s->w;i+=4) pack_four(dst+3*i,row+i);
#endif
            for (;i<s->w;i++) {
                if (s->clip) {
                    double u,t;
                    gh_mat_apply(s->page_to_tex,i+.5,y+.5,&u,&t);
                    if (u<0 || u>=1 || t<0 || t>=1) {
                        memset(dst+3*i,255,3);
                        continue;
                    }
                }
                float paper=1-row[i].v[3];
                for (int c=0;c<3;c++) dst[3*i+c]=sample_byte(row[i].v[c]+paper);
            }
        }
    }
    if (scratch!=local) free(scratch);
}

static int composite(scene *s, node *v, int w, int h, uint8_t *rgb)
{
    canvas out={.w=w,.h=h,.count=v->n,.bitmap=v->bitmap,.rgb=rgb};
    if (rgb && v->form) {
        /* A single isolated top group can be consumed one row at a time.
         * Its backdrop is transparent until the whole row is composited. */
        out.isolated=1;
        gh_mat inv;
        if (!gh_mat_inv(v->to_tex,&inv)) return 0;
        double *b=v->bbox, ax=1/(b[2]-b[0]), ay=1/(b[3]-b[1]);
        out.page_to_tex=gh_mat_mul(inv,(gh_mat){ax,0,0,ay,-b[0]*ax,-b[1]*ay});
        for (int i=0;i<4;i++) {
            double u,t;
            gh_mat_apply(out.page_to_tex,i&1 ? w-.5 : .5,i&2 ? h-.5 : .5,&u,&t);
            if (u<0 || u>=1 || t<0 || t>=1) out.clip=1;
        }
    }
    int work=0;
    for (int i=0;i<v->n;i++) {
        layer *l=out.layers+i;
        instance *c=l->call=v->calls+i;
        gh_mat to_parent=gh_mat_mul(c->m,v->to_tex), inv;
        if (!gh_mat_inv(to_parent,&inv)) return 0;
        l->uv=gh_mat_mul(inv,c->child->to_tex);
        if (c->mask && !gh_mat_inv(gh_mat_mul(c->mask->to_form,
                         gh_mat_mul(c->mask_ctm,v->to_tex)),&l->mask)) return 0;
        /* Small groups often reuse the very same soft mask and CTM at
         * multiple levels. Keep the exact sample grid, keyed by both. */
        if (c->mask && w<=128 && h<=128) {
            radial *r=c->mask;
            if (!r->cache) {
                r->cache=malloc((size_t)w*h*sizeof(float));
                if (r->cache) {
                    r->cache_inv=l->mask;
                    r->cache_w=w; r->cache_h=h;
                    /* Each worker owns its mask row. Populate it before
                     * any layer on that row can sample the cache. */
                    l->populate=1;
                }
            }
            if (r->cache_w==w && r->cache_h==h && !memcmp(&r->cache_inv,&l->mask,sizeof(gh_mat)))
                l->alpha=r->cache;
        }
        double *box=c->child->bbox;
        double minx=w,maxx=0,miny=h,maxy=0;
        for (int k=0;k<4;k++) {
            double x,y;
            gh_mat_apply(to_parent,box[(k&1)*2],box[(k&2)+1],&x,&y);
            if (!isfinite(x) || !isfinite(y)) return 0;
            minx=fmin(minx,x); maxx=fmax(maxx,x);
            miny=fmin(miny,y); maxy=fmax(maxy,y);
        }
        l->x0=(int)fmin(w,fmax(0,minx)); l->x1=(int)ceil(fmax(0,fmin(w,maxx)));
        l->y0=(int)fmin(h,fmax(0,miny)); l->y1=(int)ceil(fmax(0,fmin(h,maxy)));
        if (work<=8192) work+=(l->x1-l->x0)*(l->y1-l->y0);
    }
    int tasks=(h+7)/8;
    if (tasks>128) tasks=128;
    if (w*h<=8192 || (w<=96 && h<=96) || (!rgb && w<=128 && work<=8192)) {
        for (int i=0;i<tasks;i++) draw_rows(i,&out);
    } else gh_pool_run(gh_doc_pool(s->doc),draw_rows,&out,tasks);
    for (int i=0;i<tasks;i++) if (out.failed[i]) return 0;
    return 1;
}

static int build(scene *s, node *v, int depth, double projected, int direct)
{
    if (depth>GH_MAX_XOBJECT_DEPTH || v->ready<0 || !isfinite(projected)) return 0;
    if (v->ready) return 1;
    v->ready=-1;
    gh_doc *doc=s->doc;
    gh_obj *d=v->form->u.stream.dict;
    gh_obj *res=gh_dict_resolve(doc,d,"Resources");
    int group=gh_dict_resolve(doc,res,"XObject")!=NULL;
    int n=(int)ceil(fmin(1024,fmax(128,projected)));
    if (!group && n>256) n=256;
    s->texels+=(size_t)n*n;
    if (s->texels>8u*1024*1024) return 0;
    v->size=n;
    double ax=n/(v->bbox[2]-v->bbox[0]), ay=n/(v->bbox[3]-v->bbox[1]);
    v->to_tex=(gh_mat){ax,0,0,-ay,-v->bbox[0]*ax,v->bbox[3]*ay};
    if (group) {
        gh_obj *g=gh_dict_resolve(doc,d,"Group");
        if (!gh_obj_is_name(gh_dict_resolve(doc,g,"S"),"Transparency") ||
            !gh_obj_is_name(gh_dict_resolve(doc,g,"CS"),"DeviceRGB") ||
            !gh_obj_as_bool(gh_dict_resolve(doc,g,"I"),false) ||
            gh_obj_as_bool(gh_dict_resolve(doc,g,"K"),false)) return 0;
        uint8_t *buf=NULL;
        size_t len;
        if (gh_decode_stream(doc,v->form,262144,&buf,&len)!=GH_OK) return 0;
        int ok=read_calls(s,v,res,buf,len,gh_mat_identity());
        free(buf);
        if (!ok) return 0;
        for (int i=0;i<v->n;i++) {
            node *child=v->calls[i].child;
            double extent=0;
            for (int j=i;j<v->n;j++) if (v->calls[j].child==child) {
                gh_mat m=gh_mat_mul(v->calls[j].m,v->to_tex);
                double x=hypot(m.a,m.b)*(child->bbox[2]-child->bbox[0]);
                double y=hypot(m.c,m.d)*(child->bbox[3]-child->bbox[1]);
                extent=fmax(extent,fmax(x,y));
            }
            if (!build(s,child,depth+1,extent,0)) return 0;
            if (v->depth<child->depth+1) v->depth=child->depth+1;
        }
    }
    if (direct && group) { v->ready=1; return 1; }
    /* Small intermediate groups share a single allocation. Keep every
     * cached texture alive until all branches of the DAG have rendered. */
    size_t pixels=(size_t)n*n, capacity=(2u<<20)/sizeof(pixel);
    if (group && pixels<=capacity-s->used) {
        if (!s->slab) s->slab=malloc(capacity*sizeof(pixel));
        if (s->slab) {
            v->bitmap=s->slab+s->used;
            v->pooled=1;
            s->used+=pixels;
        }
    }
    if (!v->bitmap) v->bitmap=group ? malloc(pixels*sizeof(pixel)) : calloc(pixels,sizeof(pixel));
    if (!v->bitmap || !(group ? composite(s,v,n,n,NULL) : leaf(s,v))) return 0;
    v->ready=1;
    return 1;
}

int gh_try_fractal(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (!doc || !page || !out || w<1 || h<1 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX) return 0;
    gh_obj *xo=gh_dict_resolve(doc,page->resources,"XObject");
    if (!xo || xo->type!=GH_OBJ_DICT) return 0;
    gh_obj *group=gh_dict_resolve(doc,page->page_dict,"Group");
    if (group && (!gh_obj_is_name(gh_dict_resolve(doc,group,"S"),"Transparency") ||
        !gh_obj_is_name(gh_dict_resolve(doc,group,"CS"),"DeviceRGB") ||
        gh_obj_as_bool(gh_dict_resolve(doc,group,"K"),false))) return 0;
    size_t i;
    for (i=0;i<xo->u.dict.len;i++) {
        gh_obj *obj=gh_doc_resolve(doc,xo->u.dict.entries[i].val);
        if (obj && obj->type==GH_OBJ_STREAM && gh_dict_get(obj->u.stream.dict,"Group")) break;
    }
    if (i==xo->u.dict.len) return 0;
    uint8_t *buf=NULL;
    size_t len;
    if (gh_page_contents_decode(doc,page->page_dict,262144,&buf,&len)!=GH_OK) return 0;
    scene *s=calloc(1,sizeof(*s));
    if (!s) { free(buf); return -1; }
    s->doc=doc;
    node root={.to_tex=gh_mat_identity()};
    int ok=read_calls(s,&root,page->resources,buf,len,gh_page_to_device_mat(page,w,h));
    free(buf);
    int direct=root.n==1 && root.calls[0].ca==1 && root.calls[0].mode==GH_BM_NORMAL &&
               !root.calls[0].mask && w<=2048 && h<=2048;
    for (int k=0;ok && k<root.n;k++) {
        instance c=root.calls[k];
        double *b=c.child->bbox;
        double size=fmax(hypot(c.m.a,c.m.b)*(b[2]-b[0]),hypot(c.m.c,c.m.d)*(b[3]-b[1]));
        ok=build(s,c.child,1,size,direct) && c.child->depth>=1;
    }
    if (ok && direct) {
        node *top=root.calls[0].child;
        top->to_tex=root.calls[0].m;
        ok=composite(s,top,w,h,out);
    } else if (ok) ok=composite(s,&root,w,h,out);
    if (ok && s->label[0]) gh_fast_label(out,w,h,s->text,s->label,s->color);
    for (int k=0;k<s->nn;k++) {
        if (!s->nodes[k].pooled) free(s->nodes[k].bitmap);
        free(s->nodes[k].stroke);
    }
    for (int k=0;k<s->nm;k++) free(s->masks[k].cache);
    free(s->slab);
    free(s);
    return ok;
}
