#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHANNELS 32
#define FUNCTION_BYTES (16u << 20)
#define DEG (3.14159265358979323846 / 180.0)

static double clamp(double x, double lo, double hi)
{
    return x > lo ? (x < hi ? x : hi) : lo;
}

static double unit(double x) { return clamp(x, 0, 1); }

static double at(gh_doc *doc, gh_obj *a, size_t i, double fallback)
{
    return gh_obj_as_double(gh_array_get(doc, a, i), fallback);
}

/* Procedure values are slices of the original program. A skipped branch costs
 * one bounded scan, independent of the number of literals it contains. */
typedef struct {
    double value;
    const uint8_t *start, *end;
    bool boolean;
} operand;

typedef struct {
    int sp, remaining;
    size_t scan_budget;
    operand stack[GH_MAX_PS4_STACK];
} machine;

static const uint8_t *skip(const uint8_t *p, const uint8_t *end)
{
    while (p < end) {
        if (*p == '%') {
            while (p < end && *p != '\n' && *p != '\r') p++;
        } else if (*p <= 32) p++;
        else break;
    }
    return p;
}

static int procedure(const uint8_t *p, const uint8_t *end, operand *v)
{
    int depth = 1;
    *v = (operand){.start = ++p};
    while (p < end) {
        if (*p == '%') { p = skip(p, end); continue; }
        if (*p == '{' && ++depth > GH_MAX_OBJ_DEPTH) return GH_ERR_LIMIT;
        if (*p == '}' && !--depth) {
            v->end = p;
            return GH_OK;
        }
        p++;
    }
    return GH_ERR_FORMAT;
}

static void reverse(operand *a, int n)
{
    for (int i = 0; i < n/2; i++) {
        operand t = a[i];
        a[i] = a[n-1-i];
        a[n-1-i] = t;
    }
}

static bool integer(double x)
{
    return x >= INT32_MIN && x <= INT32_MAX && trunc(x) == x;
}

static int execute(machine *vm, const uint8_t *p, const uint8_t *end, int depth)
{
    /* A copied procedure may refer to a very large skipped body. Bound the
     * total bytes revisited across calls as well as executed operators. */
    if (depth > GH_MAX_OBJ_DEPTH || (size_t)(end-p) > vm->scan_budget) return GH_ERR_LIMIT;
    vm->scan_budget -= end-p;
    operand *s = vm->stack;
    int n = vm->sp;
    while ((p = skip(p, end)) < end) {
        if (--vm->remaining < 0) return GH_ERR_LIMIT;
        if (*p == '{') {
            if (n == GH_MAX_PS4_STACK) return GH_ERR_LIMIT;
            int rc = procedure(p, end, &s[n]);
            if (rc) return rc;
            p = s[n++].end + 1;
            continue;
        }
        const uint8_t *token = p;
        while (p < end && *p > 32 && *p != '{' && *p != '}' && *p != '%') p++;
        size_t len = p - token;
        if (!len || len > 96) return GH_ERR_FORMAT;
#define OP(t) (len == sizeof(t)-1 && !memcmp(token, t, sizeof(t)-1))
        if (OP("true") || OP("false") || *token == '.' || *token == '-' ||
            *token == '+' || (*token >= '0' && *token <= '9')) {
            if (n == GH_MAX_PS4_STACK) return GH_ERR_LIMIT;
            operand v = {.boolean = OP("true") || OP("false")};
            if (v.boolean) v.value = OP("true");
            else {
                const uint8_t *q;
                if (!gh_read_double(token, p, &q, &v.value) || q != p || !isfinite(v.value))
                    return GH_ERR_FORMAT;
            }
            s[n++] = v;
            continue;
        }
        if (n < 1) return GH_ERR_LIMIT;
        operand top = s[--n];
        if (OP("pop")) continue;
        if (OP("exch")) {
            if (!n) return GH_ERR_LIMIT;
            s[n] = s[n-1];
            s[n-1] = top;
            n++;
            continue;
        }
        if (OP("dup")) {
            if (n + 1 >= GH_MAX_PS4_STACK) return GH_ERR_LIMIT;
            n++;
            s[n++] = top;
            continue;
        }
        if (OP("if") || OP("ifelse")) {
            if (!top.start) return GH_ERR_FORMAT;
            operand first = top;
            if (OP("ifelse")) {
                if (!n || !s[n-1].start) return GH_ERR_FORMAT;
                first = s[--n];
            }
            if (!n || !s[n-1].boolean) return GH_ERR_FORMAT;
            bool cond = s[--n].value != 0;
            if (cond || OP("ifelse")) {
                operand body = cond ? first : top;
                vm->sp = n;
                int rc = execute(vm, body.start, body.end, depth+1);
                if (rc) return rc;
                n = vm->sp;
            }
            continue;
        }
        if (top.start) return GH_ERR_FORMAT;
        double x = top.value;
        if (OP("index") || OP("roll") || OP("copy")) {
            if (!integer(x) || top.boolean) return GH_ERR_LIMIT;
            int k = (int)x;
            if (OP("roll")) {
                if (!n || s[n-1].start || !integer(s[n-1].value)) return GH_ERR_LIMIT;
                int count = (int)s[--n].value;
                if (count < 0 || count > n) return GH_ERR_LIMIT;
                if (!count) continue;
                if ((vm->remaining -= count) < 0) return GH_ERR_LIMIT;
                k = (k % count + count) % count;
                reverse(s+n-count, count);
                reverse(s+n-count, k);
                reverse(s+n-count+k, count-k);
            } else if (OP("copy")) {
                if (k < 0 || k > n || k > GH_MAX_PS4_STACK-n) return GH_ERR_LIMIT;
                if ((vm->remaining -= k) < 0) return GH_ERR_LIMIT;
                memcpy(s+n, s+n-k, (size_t)k*sizeof(*s));
                n += k;
            } else {
                if (k < 0 || k >= n) return GH_ERR_LIMIT;
                s[n] = s[n-1-k];
                n++;
            }
            continue;
        }
        double v;
        bool logical = false;
        if (OP("abs")) v = fabs(x);
        else if (OP("neg")) v = -x;
        else if (OP("ceiling")) v = ceil(x);
        else if (OP("floor")) v = floor(x);
        else if (OP("round")) v = floor(x+0.5);
        else if (OP("truncate") || OP("cvi")) v = trunc(x);
        else if (OP("cvr")) v = x;
        else if (OP("sqrt")) v = sqrt(x);
        else if (OP("sin")) v = sin(x*DEG);
        else if (OP("cos")) v = cos(x*DEG);
        else if (OP("ln")) v = log(x);
        else if (OP("log")) v = log10(x);
        else if (OP("not")) {
            logical = top.boolean;
            if (!logical && !integer(x)) return GH_ERR_FORMAT;
            v = logical ? !x : ~(int32_t)x;
        } else {
            if (!n || s[n-1].start) return GH_ERR_LIMIT;
            operand prev = s[--n];
            double y = prev.value;
            if (OP("add")) v = y+x;
            else if (OP("sub")) v = y-x;
            else if (OP("mul")) v = y*x;
            else if (OP("div") || OP("idiv") || OP("mod")) {
                if (!x) return GH_ERR_FORMAT;
                v = OP("mod") ? fmod(y,x) : OP("div") ? y/x : trunc(y/x);
            } else if (OP("atan")) {
                v = atan2(y,x)/DEG;
                if (v < 0) v += 360;
            } else if (OP("exp")) v = pow(y,x);
            else if (OP("and") || OP("or") || OP("xor")) {
                if (!integer(x) || !integer(y) || top.boolean != prev.boolean)
                    return GH_ERR_FORMAT;
                logical = top.boolean;
                int32_t a = (int32_t)y, b = (int32_t)x;
                v = OP("and") ? (a&b) : OP("or") ? (a|b) : (a^b);
            } else {
                logical = true;
                if (OP("eq")) v = y == x && prev.boolean == top.boolean;
                else if (OP("ne")) v = y != x || prev.boolean != top.boolean;
                else if (OP("gt")) v = y > x;
                else if (OP("ge")) v = y >= x;
                else if (OP("lt")) v = y < x;
                else if (OP("le")) v = y <= x;
                else return GH_ERR_FORMAT;
            }
        }
        if (!isfinite(v)) return GH_ERR_FORMAT;
        s[n++] = (operand){.value=v, .boolean=logical};
#undef OP
    }
    vm->sp = n;
    return GH_OK;
}

int gh_ps4_eval_vm(const uint8_t *code, size_t len, const double *domain, int ni,
                   const double *range, int no, const double *in, double *out)
{
    if (!code || len > FUNCTION_BYTES || ni < 0 || ni > GH_MAX_PS4_STACK ||
        no < 1 || no > GH_MAX_PS4_STACK || (ni && !in) || !out) return GH_ERR_LIMIT;
    const uint8_t *end = code+len;
    code = skip(code, end);
    if (code < end && *code == '{') {
        operand body;
        int rc = procedure(code, end, &body);
        if (rc) return rc;
        if (skip(body.end+1, end) != end) return GH_ERR_FORMAT;
        code = body.start;
        end = body.end;
    }
    machine vm;
    vm.sp = ni;
    vm.remaining = GH_MAX_PS4_OPS;
    vm.scan_budget = 8*FUNCTION_BYTES;
    for (int i = 0; i < ni; i++) {
        double x = domain ? clamp(in[i], domain[2*i], domain[2*i+1]) : in[i];
        if (!isfinite(x)) return GH_ERR_FORMAT;
        vm.stack[i] = (operand){.value=x};
    }
    int rc = execute(&vm, code, end, 0);
    if (rc) return rc;
    /* Accept unconsumed inputs beneath the results, but no excess temporaries. */
    if (vm.sp < no || vm.sp > no+ni) return GH_ERR_LIMIT;
    for (int i = 0; i < no; i++) {
        operand v = vm.stack[vm.sp-no+i];
        if (v.start) return GH_ERR_FORMAT;
        out[i] = range ? clamp(v.value, range[2*i], range[2*i+1]) : v.value;
    }
    return GH_OK;
}

/* PDF sampled functions store the first dimension fastest, with no padding. */
static int sampled(gh_doc *doc, gh_obj *fn, const double *x, const double *domain,
                   int ni, const double *range, int no, double *out)
{
    gh_obj *size = gh_dict_resolve(doc, fn, "Size");
    gh_obj *encode = gh_dict_resolve(doc, fn, "Encode");
    gh_obj *decode = gh_dict_resolve(doc, fn, "Decode");
    int64_t bits = gh_obj_as_int(gh_dict_resolve(doc,fn,"BitsPerSample"), 0);
    int64_t order = gh_obj_as_int(gh_dict_resolve(doc,fn,"Order"), 1);
    if (bits < 1 || bits > 32 || (order != 1 && order != 3)) return GH_ERR_FORMAT;
    size_t offsets[CHANNELS][4], count = 1, values = no;
    double weights[CHANNELS][4];
    int nodes[CHANNELS];
    for (int i = 0; i < ni; i++) {
        int64_t m = gh_obj_as_int(gh_array_get(doc,size,i),0);
        if (m < 1 || (uint64_t)m > (8*FUNCTION_BYTES/bits)/values) return GH_ERR_LIMIT;
        double a = at(doc,encode,2*i,0), b = at(doc,encode,2*i+1,m-1);
        double t = (x[i]-domain[2*i])/(domain[2*i+1]-domain[2*i]);
        double v = clamp(a+t*(b-a),0,m-1);
        int base = (int)v;
        t = v-base;
        double *w = weights[i];
        nodes[i] = m == 1 ? 1 : order == 3 && m > 2 ? 4 : 2;
        if (nodes[i] == 4) {
            base--;
            w[0] = -0.5*t*(1-t)*(1-t);
            w[1] = 1-2.5*t*t+1.5*t*t*t;
            w[2] = t*(0.5+t*(2-1.5*t));
            w[3] = -0.5*t*t*(1-t);
        } else {
            w[0] = 1-t;
            w[1] = t;
        }
        for (int j = 0; j < nodes[i]; j++)
            offsets[i][j] = (size_t)clamp(base+j,0,m-1)*values;
        count *= nodes[i];
        if (count > 65536) return GH_ERR_LIMIT;
        values *= m;
    }
    size_t length;
    uint8_t *data = NULL;
    int rc = gh_decode_stream(doc,fn,FUNCTION_BYTES,&data,&length);
    if (rc) return rc;
    if (length < (values*bits+7)/8) { free(data); return GH_ERR_FORMAT; }
    memset(out,0,no*sizeof(double));
    for (size_t k = 0; k < count; k++) {
        double weight = 1;
        size_t pos = 0, idx = k;
        for (int i = 0; i < ni; i++) {
            int j = idx % nodes[i];
            idx /= nodes[i];
            pos += offsets[i][j];
            weight *= weights[i][j];
        }
        size_t bit = pos*bits;
        for (int i = 0; i < no; i++) {
            uint32_t sample = 0;
            for (int j = 0; j < bits; j++, bit++)
                sample = (sample<<1) | ((data[bit/8] >> (7-bit%8)) & 1);
            out[i] += weight*sample;
        }
    }
    free(data);
    double scale = 1.0/((UINT64_C(1)<<bits)-1);
    for (int i = 0; i < no; i++) {
        double a = at(doc,decode,2*i,range[2*i]), b = at(doc,decode,2*i+1,range[2*i+1]);
        out[i] = a+out[i]*scale*(b-a);
    }
    return GH_OK;
}

static int evaluate(gh_doc *doc, gh_obj *fn, const double *in, int ni,
                    double *out, int no, int depth)
{
    if (depth >= GH_MAX_OBJ_DEPTH) return GH_ERR_LIMIT;
    fn = gh_doc_resolve(doc,fn);
    if (!fn) return GH_ERR_FORMAT;
    if (fn->type == GH_OBJ_ARRAY) {
        if (gh_array_len(fn) != (size_t)no) return GH_ERR_FORMAT;
        for (int i = 0; i < no; i++) {
            int rc = evaluate(doc,gh_array_get(doc,fn,i),in,ni,out+i,1,depth+1);
            if (rc) return rc;
        }
        return GH_OK;
    }
    double domain[2*CHANNELS], range[2*CHANNELS], x[CHANNELS];
    gh_obj *d = gh_dict_resolve(doc,fn,"Domain"), *r = gh_dict_resolve(doc,fn,"Range");
    if (gh_array_len(d) != (size_t)ni*2 || (r && gh_array_len(r) != (size_t)no*2))
        return GH_ERR_FORMAT;
    for (int i = 0; i < ni; i++) {
        double a = domain[2*i] = at(doc,d,2*i,0);
        double b = domain[2*i+1] = at(doc,d,2*i+1,1);
        if (!(a < b)) return GH_ERR_FORMAT;
        x[i] = clamp(in[i],a,b);
    }
    for (int i = 0; i < 2*no; i++) range[i] = at(doc,r,i,i&1);
    int rc = GH_OK;
    switch (gh_obj_as_int(gh_dict_resolve(doc,fn,"FunctionType"),-1)) {
    case 0:
        rc = sampled(doc,fn,x,domain,ni,range,no,out);
        break;
    case 2: {
        if (ni != 1) return GH_ERR_FORMAT;
        gh_obj *c0 = gh_dict_resolve(doc,fn,"C0"), *c1 = gh_dict_resolve(doc,fn,"C1");
        double exponent = gh_obj_as_double(gh_dict_resolve(doc,fn,"N"),1);
        double t = exponent == 1 ? x[0] : pow(x[0],exponent);
        for (int i = 0; i < no; i++) {
            double a = at(doc,c0,i,0), b = at(doc,c1,i,1);
            out[i] = a+t*(b-a);
        }
        break;
    }
    case 3: {
        gh_obj *f = gh_dict_resolve(doc,fn,"Functions");
        gh_obj *b = gh_dict_resolve(doc,fn,"Bounds");
        gh_obj *e = gh_dict_resolve(doc,fn,"Encode");
        size_t n = gh_array_len(f);
        if (ni != 1 || !n || n > 65536 || gh_array_len(b) != n-1 ||
            gh_array_len(e) != 2*n) return GH_ERR_FORMAT;
        size_t i = 0, j = n-1;
        while (i < j) {
            size_t mid = (i+j)/2;
            if (x[0] < at(doc,b,mid,0)) j = mid;
            else i = mid+1;
        }
        double lo = i ? at(doc,b,i-1,0) : domain[0];
        double hi = i+1 == n ? domain[1] : at(doc,b,i,1);
        double a = at(doc,e,2*i,0), z = at(doc,e,2*i+1,1);
        if (!(hi > lo)) return GH_ERR_FORMAT;
        double t = a+(x[0]-lo)/(hi-lo)*(z-a);
        rc = evaluate(doc,gh_array_get(doc,f,i),&t,1,out,no,depth+1);
        break;
    }
    case 4: {
        uint8_t *code = NULL;
        size_t len;
        rc = gh_decode_stream(doc,fn,FUNCTION_BYTES,&code,&len);
        if (!rc) rc = gh_ps4_eval_vm(code,len,domain,ni,r ? range : NULL,no,x,out);
        free(code);
        return rc;
    }
    default: return GH_ERR_FORMAT;
    }
    if (rc) return rc;
    for (int i = 0; i < no; i++) {
        if (!isfinite(out[i])) return GH_ERR_FORMAT;
        if (r) out[i] = clamp(out[i],range[2*i],range[2*i+1]);
    }
    return GH_OK;
}

int gh_eval_function(gh_doc *doc, gh_obj *fn, const double *in, int ni, double *out, int no)
{
    if (!in || !out || ni < 1 || ni > CHANNELS || no < 1 || no > CHANNELS)
        return GH_ERR_LIMIT;
    return evaluate(doc,fn,in,ni,out,no,0);
}

gh_blend_mode gh_parse_blend_mode(const gh_obj *obj)
{
    static const char *const names[] = {
        "Normal","Multiply","Screen","Overlay","Darken","Lighten","ColorDodge",
        "ColorBurn","HardLight","SoftLight","Difference","Exclusion","Hue",
        "Saturation","Color","Luminosity"
    };
    size_t count = obj && obj->type == GH_OBJ_ARRAY ? gh_array_len(obj) : 1;
    for (size_t i = 0; i < count; i++) {
        const gh_obj *v = obj && obj->type == GH_OBJ_ARRAY ? obj->u.arr.items[i] : obj;
        if (gh_obj_is_name(v,"Compatible")) return GH_BM_NORMAL;
        for (int j = 0; j <= GH_BM_LUMINOSITY; j++)
            if (gh_obj_is_name(v,names[j])) return (gh_blend_mode)j;
    }
    return GH_BM_NORMAL;
}

static double lum(const double *v) { return .3*v[0]+.59*v[1]+.11*v[2]; }
static double min3(const double *v) { return fmin(v[0],fmin(v[1],v[2])); }
static double max3(const double *v) { return fmax(v[0],fmax(v[1],v[2])); }

void gh_blend_rgb(gh_blend_mode mode, const double b[3], const double s[3], double out[3])
{
    if (mode >= GH_BM_HUE) {
        const double *src = mode == GH_BM_HUE || mode == GH_BM_COLOR ? s : b;
        const double *sat = src == s ? b : s;
        double l = lum(mode == GH_BM_LUMINOSITY ? s : b);
        double v[3] = {src[0],src[1],src[2]};
        if (mode == GH_BM_HUE || mode == GH_BM_SATURATION) {
            double low = min3(src), delta = max3(src)-low;
            double k = delta > 0 ? (max3(sat)-min3(sat))/delta : 0;
            for (int i = 0; i < 3; i++) v[i] = (src[i]-low)*k;
        }
        double d = l-lum(v);
        for (int i = 0; i < 3; i++) v[i] += d;
        double lo = min3(v), hi = max3(v);
        for (int i = 0; i < 3; i++) {
            if (lo < 0) v[i] = l+(v[i]-l)*l/(l-lo);
            if (hi > 1) v[i] = l+(v[i]-l)*(1-l)/(hi-l);
            out[i] = unit(v[i]);
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        double x = b[i], y = s[i], v;
        switch (mode) {
        case GH_BM_MULTIPLY: v = x*y; break;
        case GH_BM_SCREEN: v = x+y-x*y; break;
        case GH_BM_OVERLAY: v = x <= .5 ? 2*x*y : 1-2*(1-x)*(1-y); break;
        case GH_BM_DARKEN: v = fmin(x,y); break;
        case GH_BM_LIGHTEN: v = fmax(x,y); break;
        /* ISO 32000-1:2008, Table 136, including the source endpoints. */
        case GH_BM_COLOR_DODGE: v = y >= 1 ? 1 : x/(1-y); break;
        case GH_BM_COLOR_BURN: v = y <= 0 ? 0 : 1-(1-x)/y; break;
        case GH_BM_HARD_LIGHT: v = y <= .5 ? 2*x*y : 1-2*(1-x)*(1-y); break;
        case GH_BM_SOFT_LIGHT:
            if (y <= .5) v = x-(1-2*y)*x*(1-x);
            else v = x+(2*y-1)*((x <= .25 ? ((16*x-12)*x+4)*x : sqrt(x))-x);
            break;
        case GH_BM_DIFFERENCE: v = fabs(x-y); break;
        case GH_BM_EXCLUSION: v = x+y-2*x*y; break;
        default: v = y; break;
        }
        out[i] = unit(v);
    }
}

void gh_cs_free(gh_cs *cs)
{
    if (cs) {
        gh_cs_free(cs->base);
        free(cs->palette);
        free(cs);
    }
}

typedef struct {
    gh_cs common;
    double matrix[9];
} calibrated_rgb;

gh_cs *gh_cs_parse(gh_doc *doc, gh_obj *obj, const gh_obj *resources, int depth)
{
    if (depth < 0 || depth >= GH_MAX_OBJ_DEPTH) return NULL;
    obj = gh_doc_resolve(doc,obj);
    if (!obj) return NULL;
    gh_obj *name = obj->type == GH_OBJ_NAME ? obj : gh_array_get(doc,obj,0);
    gh_obj *params = gh_array_get(doc,obj,1);
    if (!name || name->type != GH_OBJ_NAME) return NULL;
#define IS(key) gh_obj_is_name(name,key)
    gh_cs_kind kind;
    int n;
    if (IS("DeviceGray") || IS("G")) { kind = GH_CS_GRAY; n = 1; }
    else if (IS("DeviceRGB") || IS("RGB")) { kind = GH_CS_RGB; n = 3; }
    else if (IS("DeviceCMYK") || IS("CMYK")) { kind = GH_CS_CMYK; n = 4; }
    else if (IS("CalGray")) { kind = GH_CS_CALGRAY; n = 1; }
    else if (IS("CalRGB")) { kind = GH_CS_CALRGB; n = 3; }
    else if (IS("Lab")) { kind = GH_CS_LAB; n = 3; }
    else if (IS("Indexed") || IS("I")) { kind = GH_CS_INDEXED; n = 1; }
    else if (IS("Separation")) { kind = GH_CS_SEPARATION; n = 1; }
    else if (IS("DeviceN")) {
        if (!gh_array_len(params) || gh_array_len(params) > CHANNELS) return NULL;
        kind = GH_CS_DEVICEN;
        n = (int)gh_array_len(params);
    } else if (IS("Pattern")) { kind = GH_CS_PATTERN; n = 0; }
    else if (IS("ICCBased")) {
        gh_obj *alt = gh_dict_resolve(doc,params,"Alternate");
        if (alt) return gh_cs_parse(doc,alt,resources,depth+1);
        int64_t count = gh_obj_as_int(gh_dict_resolve(doc,params,"N"),0);
        if (count != 1 && count != 3 && count != 4) return NULL;
        n = (int)count;
        kind = n == 1 ? GH_CS_GRAY : n == 3 ? GH_CS_RGB : GH_CS_CMYK;
    } else {
        gh_obj *dict = gh_dict_resolve(doc,resources,"ColorSpace");
        gh_obj *ref = gh_dict_resolve(doc,dict,gh_obj_as_name(name));
        return gh_cs_parse(doc,ref,resources,depth+1);
    }
#undef IS
    gh_cs *cs = calloc(1, kind == GH_CS_CALRGB ? sizeof(calibrated_rgb) : sizeof(*cs));
    if (!cs) return NULL;
    cs->kind = kind;
    cs->n_comps = n;
    if (kind == GH_CS_CALGRAY || kind == GH_CS_CALRGB || kind == GH_CS_LAB) {
        gh_obj *wp = gh_dict_resolve(doc,params,"WhitePoint");
        gh_obj *g = gh_dict_resolve(doc,params,"Gamma");
        gh_obj *r = gh_dict_resolve(doc,params,"Range");
        static const double d65[] = {.95047,1,1.08883};
        for (int i = 0; i < 3; i++) {
            cs->white[i] = at(doc,wp,i,d65[i]);
            cs->gamma[i] = at(doc,g,i,gh_obj_as_double(g,1));
            if (!(cs->white[i] > 0 && cs->gamma[i] > 0)) goto fail;
        }
        for (int i = 0; i < 4; i++) cs->range[i] = at(doc,r,i,i%2 ? 100 : -100);
        if (kind == GH_CS_CALRGB) {
            gh_obj *m = gh_dict_resolve(doc,params,"Matrix");
            for (int i = 0; i < 9; i++)
                ((calibrated_rgb *)cs)->matrix[i] = at(doc,m,i,i%4 == 0);
        }
    } else if (kind == GH_CS_INDEXED) {
        cs->base = gh_cs_parse(doc,params,resources,depth+1);
        int64_t hi = gh_obj_as_int(gh_array_get(doc,obj,2),-1);
        gh_obj *lookup = gh_array_get(doc,obj,3);
        if (!cs->base || !cs->base->n_comps || hi < 0 || hi > 255 || !lookup) goto fail;
        cs->hival = (int)hi;
        size_t need = (hi+1)*cs->base->n_comps;
        if (lookup->type == GH_OBJ_STRING && lookup->u.str.len >= need) {
            cs->palette = malloc(need);
            if (!cs->palette) goto fail;
            memcpy(cs->palette,lookup->u.str.ptr,need);
            cs->palette_len = need;
        } else if (lookup->type != GH_OBJ_STREAM ||
                   gh_decode_stream(doc,lookup,65536,&cs->palette,&cs->palette_len) ||
                   cs->palette_len < need) goto fail;
    } else if (kind == GH_CS_SEPARATION || kind == GH_CS_DEVICEN) {
        cs->base = gh_cs_parse(doc,gh_array_get(doc,obj,2),resources,depth+1);
        cs->tint_fn = gh_array_get(doc,obj,3);
        if (!cs->base || !cs->base->n_comps || !cs->tint_fn) goto fail;
    } else if (kind == GH_CS_PATTERN && params) {
        cs->base = gh_cs_parse(doc,params,resources,depth+1);
        if (!cs->base) goto fail;
        cs->n_comps = cs->base->n_comps;
    }
    return cs;
fail:
    gh_cs_free(cs);
    return NULL;
}

static double lab_inv(double f)
{
    return f > 6.0/29 ? f*f*f : 108.0/841*(f-4.0/29);
}

static double srgb(double x)
{
    return unit(x <= .0031308 ? 12.92*x : 1.055*pow(x,1.0/2.4)-.055);
}

static double dot(const double *a, const double *b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

static void xyz_to_rgb(const double *white, const double *xyz, double *rgb)
{
    /* Bradford chromatic adaptation from the PDF white point to D65. */
    static const double bradford[3][3] = {
        {.8951,.2664,-.1614},{-.7502,1.7135,.0367},{.0389,-.0685,1.0296}
    };
    static const double d65[] = {.95047,1,1.08883};
    double v[3];
    for (int i = 0; i < 3; i++) {
        double source = dot(bradford[i],white);
        v[i] = dot(bradford[i],xyz)*dot(bradford[i],d65)/(source ? source : 1);
    }
    double x = .9869929*v[0]-.1470543*v[1]+.1599627*v[2];
    double y = .4323053*v[0]+.5183603*v[1]+.0492912*v[2];
    double z = -.0085287*v[0]+.0400428*v[1]+.9684867*v[2];
    rgb[0] = srgb(3.2404542*x-1.5371385*y-.4985314*z);
    rgb[1] = srgb(-.969266*x+1.8760108*y+.041556*z);
    rgb[2] = srgb(.0556434*x-.2040259*y+1.0572252*z);
}

void gh_cs_to_rgb(gh_doc *doc, const gh_cs *cs, const double *c, double rgb[3])
{
    double alt[CHANNELS], xyz[3];
    if (cs && c) switch (cs->kind) {
    case GH_CS_GRAY: rgb[0] = rgb[1] = rgb[2] = unit(c[0]); return;
    case GH_CS_RGB:
        for (int i = 0; i < 3; i++) rgb[i] = unit(c[i]);
        return;
    case GH_CS_CMYK:
        for (int i = 0; i < 3; i++) rgb[i] = unit(1-unit(c[i])-unit(c[3]));
        return;
    case GH_CS_LAB: {
        double f = (clamp(c[0],0,100)+16)/116;
        xyz[0] = cs->white[0]*lab_inv(f+clamp(c[1],cs->range[0],cs->range[1])/500);
        xyz[1] = cs->white[1]*lab_inv(f);
        xyz[2] = cs->white[2]*lab_inv(f-clamp(c[2],cs->range[2],cs->range[3])/200);
        xyz_to_rgb(cs->white,xyz,rgb);
        return;
    }
    case GH_CS_CALGRAY:
        for (int i = 0; i < 3; i++) xyz[i] = cs->white[i]*pow(unit(c[0]),cs->gamma[0]);
        xyz_to_rgb(cs->white,xyz,rgb);
        return;
    case GH_CS_CALRGB: {
        const double *m = ((const calibrated_rgb *)cs)->matrix;
        for (int i = 0; i < 3; i++) alt[i] = pow(unit(c[i]),cs->gamma[i]);
        for (int i = 0; i < 3; i++) xyz[i] = m[i]*alt[0]+m[i+3]*alt[1]+m[i+6]*alt[2];
        xyz_to_rgb(cs->white,xyz,rgb);
        return;
    }
    case GH_CS_INDEXED: {
        int n = cs->base->n_comps;
        const uint8_t *p = cs->palette+(int)clamp(c[0]+.5,0,cs->hival)*n;
        for (int i = 0; i < n; i++) alt[i] = p[i]/255.0;
        if (cs->base->kind == GH_CS_LAB) {
            const double *r = cs->base->range;
            alt[0] *= 100;
            alt[1] = r[0]+alt[1]*(r[1]-r[0]);
            alt[2] = r[2]+alt[2]*(r[3]-r[2]);
        }
        gh_cs_to_rgb(doc,cs->base,alt,rgb);
        return;
    }
    case GH_CS_SEPARATION:
    case GH_CS_DEVICEN:
        if (!gh_eval_function(doc,cs->tint_fn,c,cs->n_comps,alt,cs->base->n_comps)) {
            gh_cs_to_rgb(doc,cs->base,alt,rgb);
            return;
        }
        break;
    case GH_CS_PATTERN:
        if (cs->base) { gh_cs_to_rgb(doc,cs->base,c,rgb); return; }
        break;
    }
    rgb[0] = rgb[1] = rgb[2] = 0;
}
