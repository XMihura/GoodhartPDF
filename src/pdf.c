#include "goodhart.h"

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void gh_pool_map_input(gh_pool *, const uint8_t *, size_t);

void gh_buf_free(gh_buf *b)
{
    if (b) { free(b->data); *b = (gh_buf){0}; }
}

int gh_buf_reserve(gh_buf *b, size_t need)
{
    if (!b) return GH_ERR;
    if (need <= b->cap) return GH_OK;
    size_t cap = b->cap ? b->cap : 32;
    while (cap < need) {
        if (cap > SIZE_MAX/2) { cap = need; break; }
        cap *= 2;
    }
    uint8_t *p = realloc(b->data, cap);
    if (!p) return GH_ERR_OOM;
    b->data = p;
    b->cap = cap;
    return GH_OK;
}

int gh_buf_append(gh_buf *b, const void *src, size_t n)
{
    if (!b || (!src && n)) return GH_ERR;
    if (!n) return GH_OK;
    if (n > SIZE_MAX - b->len) return GH_ERR_LIMIT;
    uintptr_t offset = (uintptr_t)src - (uintptr_t)b->data;
    int err = gh_buf_reserve(b, b->len+n);
    if (err) return err;
    if (offset < b->len) src = b->data + offset;
    memmove(b->data+b->len, src, n);
    b->len += n;
    return GH_OK;
}

int gh_buf_append_byte(gh_buf *b, uint8_t c)
{
    return gh_buf_append(b, &c, 1);
}

gh_mat gh_mat_mul(gh_mat m, gh_mat n)
{
    return (gh_mat){
        m.a*n.a+m.b*n.c, m.a*n.b+m.b*n.d, m.c*n.a+m.d*n.c, m.c*n.b+m.d*n.d,
        m.e*n.a+m.f*n.c+n.e, m.e*n.b+m.f*n.d+n.f
    };
}

bool gh_mat_inv(gh_mat m, gh_mat *out)
{
    double det = m.a*m.d-m.b*m.c;
    if (!out || !det || !isfinite(det)) return false;
    gh_mat r = {m.d/det, -m.b/det, -m.c/det, m.a/det,
                (m.f*m.c-m.e*m.d)/det, (m.e*m.b-m.f*m.a)/det};
    if (!isfinite(r.a) || !isfinite(r.b) || !isfinite(r.c) || !isfinite(r.d) ||
        !isfinite(r.e) || !isfinite(r.f)) return false;
    *out = r;
    return true;
}

gh_mat gh_page_to_device_mat(const gh_page_info *p, int w, int h)
{
    if (!p) return gh_mat_identity();
    double x = p->mb[0], y = p->mb[1], X = p->mb[2], Y = p->mb[3];
    if (!(X > x && Y > y)) return gh_mat_identity();
    double sx = w/(X-x), sy = h/(Y-y), rx = w/(Y-y), ry = h/(X-x);
    switch (p->rotate) {
    case 90: return (gh_mat){0,ry,rx,0,-y*rx,-x*ry};
    case 180: return (gh_mat){-sx,0,0,sy,X*sx,-y*sy};
    case 270: return (gh_mat){0,-ry,-rx,0,Y*rx,X*ry};
    default: return (gh_mat){sx,0,0,-sy,-x*sx,Y*sy};
    }
}

static inline bool space(int c)
{
    return !c || c == 9 || c == 10 || c == 12 || c == 13 || c == 32;
}

static inline bool delimiter(int c)
{
    return space(c) || c == '(' || c == ')' || c == '<' || c == '>' || c == '[' ||
           c == ']' || c == '/' || c == '%';
}

static inline bool digit(int c) { return c >= '0' && c <= '9'; }

static int hex_digit(int c)
{
    if (digit(c)) return c - '0';
    c |= 32;
    return c >= 'a' && c <= 'f' ? c-'a'+10 : -1;
}

static const uint8_t *skip(const uint8_t *p, const uint8_t *end)
{
    while (p < end) {
        if (space(*p)) ++p;
        else if (*p == '%') {
            while (p < end && *p != '\n' && *p != '\r') ++p;
        } else break;
    }
    return p;
}

bool gh_read_int64(const uint8_t *p, const uint8_t *end, const uint8_t **next, int64_t *out)
{
    if (!p || !end || !out || p >= end) return false;
    bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    if (p == end || !digit(*p)) return false;
    uint64_t v = 0, lim = (uint64_t)INT64_MAX + neg;
    do {
        unsigned d = *p++ - '0';
        if (v > (lim-d)/10) return false;
        v = v*10 + d;
    } while (p < end && digit(*p));
    *out = v > INT64_MAX ? INT64_MIN : neg ? -(int64_t)v : (int64_t)v;
    if (next) *next = p;
    return true;
}

bool gh_read_double(const uint8_t *p, const uint8_t *end, const uint8_t **next, double *out)
{
    if (!p || !end || !out || p >= end) return false;
    bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    const uint8_t *start = p;
    double v = 0, scale = 1;
    while (p < end && digit(*p)) v = v*10 + (*p++-'0');
    bool any = p != start;
    if (p < end && *p == '.') {
        start = ++p;
        while (p < end && digit(*p)) {
            if (scale < 1e290) { v = v*10 + (*p-'0'); scale *= 10; }
            ++p;
        }
        any |= p != start;
    }
    if (!any) return false;
    v /= scale;
    if (p < end && (*p == 'e' || *p == 'E')) {
        const uint8_t *q = p+1;
        bool minus = q < end && *q == '-';
        if (q < end && (*q == '+' || minus)) ++q;
        if (q < end && digit(*q)) {
            int exponent = 0;
            do {
                if (exponent < 1000) exponent = exponent*10 + (*q-'0');
                ++q;
            } while (q < end && digit(*q));
            v *= pow(10, minus ? -exponent : exponent);
            p = q;
        }
    }
    if (!isfinite(v)) return false;
    *out = neg ? -v : v;
    if (next) *next = p;
    return true;
}

typedef struct { const uint8_t *p, *end; unsigned objects; } parser;
static void blanks(parser *s) { s->p = skip(s->p, s->end); }

static bool word(parser *s, const char *text)
{
    size_t n = strlen(text);
    if ((size_t)(s->end-s->p) < n || memcmp(s->p, text, n) ||
        (s->p+n < s->end && !delimiter(s->p[n]))) return false;
    s->p += n;
    return true;
}

static bool integer(parser *s, int64_t *v)
{
    blanks(s);
    return gh_read_int64(s->p,s->end,&s->p,v) && (s->p == s->end || delimiter(*s->p));
}

static gh_obj *new_object(gh_obj_type type)
{
    gh_obj *o = calloc(1, sizeof(*o));
    if (o) o->type = type;
    return o;
}

void gh_obj_free(gh_obj *o)
{
    if (!o) return;
    switch (o->type) {
    case GH_OBJ_NAME: case GH_OBJ_STRING: free(o->u.str.ptr); break;
    case GH_OBJ_ARRAY:
        for (size_t i = 0; i < o->u.arr.len; ++i) gh_obj_free(o->u.arr.items[i]);
        free(o->u.arr.items);
        break;
    case GH_OBJ_DICT:
        for (size_t i = 0; i < o->u.dict.len; ++i) {
            free(o->u.dict.entries[i].key);
            gh_obj_free(o->u.dict.entries[i].val);
        }
        free(o->u.dict.entries);
        break;
    case GH_OBJ_STREAM: gh_obj_free(o->u.stream.dict); break;
    default: break;
    }
    free(o);
}

static char *name(parser *s, size_t *len)
{
    if (s->p == s->end || *s->p != '/') return NULL;
    const uint8_t *start = ++s->p;
    while (s->p < s->end && !delimiter(*s->p)) {
        if (s->p - start >= GH_MAX_NAME_LEN*3) return NULL;
        ++s->p;
    }
    size_t raw = s->p-start;
    char *p = malloc((raw < GH_MAX_NAME_LEN ? raw : GH_MAX_NAME_LEN)+1);
    if (!p) return NULL;
    size_t n = 0;
    while (start < s->p) {
        int c = *start++;
        /* Decode once, so an escaped '#' is data, never the start of
         * another escape. A literal '#' must have two hex digits. */
        if (c == '#') {
            if (s->p-start < 2) { free(p); return NULL; }
            int a = hex_digit(start[0]), b = hex_digit(start[1]);
            if (a < 0 || b < 0) { free(p); return NULL; }
            c = a*16+b;
            start += 2;
        }
        if (n == GH_MAX_NAME_LEN || !c) { free(p); return NULL; }
        p[n++] = (char)c;
    }
    p[n] = 0;
    if (len) *len = n;
    return p;
}

static bool string(parser *s, gh_obj *o)
{
    bool hex = *s->p++ == '<';
    gh_buf b = {0};
    int depth = 1, hi = -1;
    while (s->p < s->end) {
        int c = *s->p++;
        if (hex) {
            if (c == '>') {
                if (hi >= 0 && gh_buf_append_byte(&b, hi << 4)) goto fail;
                depth = 0;
                break;
            }
            if (space(c)) continue;
            if ((c = hex_digit(c)) < 0) goto fail;
            if (hi < 0) { hi = c; continue; }
            c |= hi << 4;
            hi = -1;
        } else if (c == '(') {
            if (++depth > GH_MAX_NAME_LEN) goto fail;
        } else if (c == ')') {
            if (!--depth) break;
        } else if (c == '\r') {
            if (s->p < s->end && *s->p == '\n') ++s->p;
            c = '\n';
        } else if (c == '\\') {
            if (s->p == s->end) goto fail;
            c = *s->p++;
            if (c == '\r' || c == '\n') {
                if (c == '\r' && s->p < s->end && *s->p == '\n') ++s->p;
                continue;
            }
            if (c >= '0' && c <= '7') {
                c -= '0';
                for (int i = 0; i < 2 && s->p < s->end && *s->p >= '0' && *s->p <= '7'; ++i)
                    c = c*8 + *s->p++-'0';
            } else {
                switch (c) {
                case 'n': c='\n'; break;
                case 'r': c='\r'; break;
                case 't': c='\t'; break;
                case 'b': c='\b'; break;
                case 'f': c='\f'; break;
                }
            }
        }
        if (b.len >= GH_MAX_STREAM_OUT || gh_buf_append_byte(&b, c)) goto fail;
    }
    if (depth || gh_buf_append_byte(&b, 0)) goto fail;
    o->type = GH_OBJ_STRING;
    o->u.str.ptr = (char *)b.data;
    o->u.str.len = b.len-1;
    return true;
fail:
    gh_buf_free(&b);
    return false;
}

static void *expand(void *p, size_t *cap, size_t size)
{
    size_t n = *cap ? *cap * 2 : 4;
    if (n <= *cap || n > SIZE_MAX/size) return NULL;
    void *q = realloc(p, n*size);
    if (q) *cap = n;
    return q;
}

static gh_obj *parse(parser *s, unsigned depth)
{
    blanks(s);
    if (s->p == s->end || depth > GH_MAX_OBJ_DEPTH || ++s->objects > GH_MAX_PAGE_NODES) return NULL;
    gh_obj *o = new_object(GH_OBJ_NULL);
    if (!o) return NULL;
    int c = *s->p;
    if (c == '/') {
        o->type = GH_OBJ_NAME;
        if (!(o->u.str.ptr = name(s, &o->u.str.len))) goto fail;
    } else if (c == '[') {
        ++s->p;
        o->type = GH_OBJ_ARRAY;
        for (;;) {
            blanks(s);
            if (s->p == s->end) goto fail;
            if (*s->p == ']') { ++s->p; break; }
            if (o->u.arr.len == o->u.arr.cap) {
                void *q = expand(o->u.arr.items, &o->u.arr.cap, sizeof(gh_obj *));
                if (!q) goto fail;
                o->u.arr.items = q;
            }
            gh_obj *item = parse(s, depth+1);
            if (!item) goto fail;
            o->u.arr.items[o->u.arr.len++] = item;
        }
    } else if (c == '<' && s->end-s->p >= 2 && s->p[1] == '<') {
        s->p += 2;
        o->type = GH_OBJ_DICT;
        for (;;) {
            blanks(s);
            if (s->end-s->p < 2) goto fail;
            if (s->p[0] == '>' && s->p[1] == '>') { s->p += 2; break; }
            if (o->u.dict.len == o->u.dict.cap) {
                void *q = expand(o->u.dict.entries, &o->u.dict.cap, sizeof(gh_dict_entry));
                if (!q) goto fail;
                o->u.dict.entries = q;
            }
            char *key = name(s, NULL);
            if (!key) goto fail;
            gh_obj *val = parse(s, depth+1);
            if (!val) { free(key); goto fail; }
            o->u.dict.entries[o->u.dict.len++] = (gh_dict_entry){key,val};
        }
    } else if (c == '(' || c == '<') {
        if (!string(s, o)) goto fail;
    } else if (c == 't' || c == 'f') {
        o->type = GH_OBJ_BOOL;
        o->u.b = c == 't';
        if (!word(s, c == 't' ? "true" : "false")) goto fail;
    } else if (c == 'n') {
        if (!word(s, "null")) goto fail;
    } else {
        parser test = *s;
        int64_t v, gen;
        if (integer(&test, &v)) {
            *s = test;
            o->type = GH_OBJ_INT;
            o->u.i = v;
            if (v > 0 && v < GH_MAX_XREF_ENTRIES && integer(&test,&gen) && gen >= 0 && gen <= 65535) {
                blanks(&test);
                if (word(&test, "R")) {
                    *s = test;
                    o->type = GH_OBJ_REF;
                    o->u.ref.num = (int)v;
                    o->u.ref.gen = (int)gen;
                }
            }
        } else {
            o->type = GH_OBJ_REAL;
            const uint8_t *start = s->p;
            if (!gh_read_double(start,s->end,&s->p,&o->u.r) ||
                (s->p < s->end && !delimiter(*s->p)) ||
                !memchr(start, '.', s->p-start)) goto fail;
        }
    }
    return o;
fail:
    gh_obj_free(o);
    return NULL;
}

gh_obj *gh_parse_obj_from_bytes(const uint8_t *data, size_t n, size_t *pos)
{
    if (!data || !pos || *pos >= n) return NULL;
    parser s = {data+*pos, data+n, 0};
    gh_obj *o = parse(&s, 0);
    if (o) *pos = s.p-data;
    return o;
}

gh_obj *gh_dict_get(const gh_obj *o, const char *key)
{
    if (o && o->type == GH_OBJ_STREAM) o = o->u.stream.dict;
    if (!o || o->type != GH_OBJ_DICT || !key) return NULL;
    for (size_t i = o->u.dict.len; i; --i) {
        gh_dict_entry *e = &o->u.dict.entries[i-1];
        if (!strcmp(key, e->key)) return e->val;
    }
    return NULL;
}

gh_obj *gh_dict_resolve(gh_doc *d, const gh_obj *o, const char *key)
{
    return gh_doc_resolve(d,gh_dict_get(o,key));
}

size_t gh_array_len(const gh_obj *o) { return o && o->type == GH_OBJ_ARRAY ? o->u.arr.len : 0; }
gh_obj *gh_array_get(gh_doc *d, const gh_obj *o, size_t i)
{
    return i < gh_array_len(o) ? gh_doc_resolve(d, o->u.arr.items[i]) : NULL;
}

bool gh_obj_is_name(const gh_obj *o, const char *value)
{
    return o && o->type == GH_OBJ_NAME && value && !strcmp(o->u.str.ptr, value);
}

const char *gh_obj_as_name(const gh_obj *o) { return o && o->type == GH_OBJ_NAME ? o->u.str.ptr : NULL; }
bool gh_obj_as_bool(const gh_obj *o, bool def) { return o && o->type == GH_OBJ_BOOL ? o->u.b : def; }
int64_t gh_obj_as_int(const gh_obj *o, int64_t def)
{
    if (o && o->type == GH_OBJ_INT) return o->u.i;
    if (o && o->type == GH_OBJ_REAL && o->u.r >= -0x1p63 && o->u.r < 0x1p63) return (int64_t)o->u.r;
    return def;
}
double gh_obj_as_double(const gh_obj *o, double def)
{
    if (o && o->type == GH_OBJ_INT) return (double)o->u.i;
    if (o && o->type == GH_OBJ_REAL) return o->u.r;
    return def;
}

typedef struct { uint32_t num, off; } member;
typedef struct { uint8_t *data; size_t len; int count; member entries[]; } packed;
typedef struct { double box[4], unit; gh_obj *resources; int rotation; } attributes;
typedef struct { int num, attrs; } page_item;
/* Positive first means a simple Pages dictionary, -1 a leaf, and zero
 * an unrecognized dictionary. Values below -1 encode a Pages node with
 * inherited attributes and first child -first-1. */
typedef struct { int first, second; } summary;

/* Length-only stream dictionaries are common in large content arrays.
 * Keep their normal public representation, with document ownership and
 * a single allocation per block instead of five allocations per stream. */
enum { CONTENT_RUN=512 };
typedef struct {
    gh_obj stream, dict, length;
    gh_dict_entry entry;
} plain_stream;
typedef struct stream_block {
    struct stream_block *next;
    int used;
    plain_stream items[CONTENT_RUN];
} stream_block;

struct gh_doc {
    const uint8_t *data;
    size_t size;
    gh_pool *pool;
    gh_xref_entry *xref;
    uint8_t *packed_xref;
    uint32_t *offsets;
    int n, cap, root, pages, count;
    _Atomic(gh_obj *) *objects;
    stream_block *blocks;
    _Atomic(packed *) *packs;
    pthread_mutex_t cache_lock, page_lock;
    uint64_t cached_bytes;
    void *form_cache;
    void (*form_drop)(void *);
    void *accelerator;
    void (*accelerator_drop)(void *);
    page_item *stack, *index;
    attributes *attrs;
    summary *summaries;
    uint8_t *seen, *touched;
    size_t sp, stack_cap, indexed, index_cap, nattr, attr_cap, visited;
    bool failed;
};

static _Thread_local unsigned loading;
static gh_obj unavailable;
static packed invalid_pack;

gh_pool *gh_doc_pool(const gh_doc *d) { return d && !loading ? d->pool : NULL; }
const uint8_t *gh_doc_data(const gh_doc *d, size_t *size)
{
    if (size) *size = d ? d->size : 0;
    return d ? d->data : NULL;
}
int gh_doc_root_num(const gh_doc *d) { return d ? d->root : 0; }
int gh_doc_xref_count(const gh_doc *d) { return d ? d->n : 0; }
int gh_doc_page_count(gh_doc *d) { return d ? d->count : 0; }
void *gh_doc_get_form_cache(const gh_doc *d) { return d ? d->form_cache : NULL; }
void gh_doc_set_form_cache(gh_doc *d, void *p, void (*drop)(void *))
{
    if (!d) return;
    if (d->form_cache != p && d->form_drop && d->form_cache) d->form_drop(d->form_cache);
    d->form_cache = p;
    d->form_drop = drop;
}

/* The device context and compiled program belong to one document.
 * Concurrent renders can share them, but never share page buffers. */
void *gh_doc_accelerator(gh_doc *d, void *(*create)(void), void (*drop)(void *))
{
    pthread_mutex_lock(&d->cache_lock);
    if (!d->accelerator) {
        d->accelerator=create();
        d->accelerator_drop=drop;
    }
    void *p=d->accelerator;
    pthread_mutex_unlock(&d->cache_lock);
    return p;
}

/* Large, complete [1 6 2] xref streams already are random-access tables.
 * Keep their validated bytes and unpack individual rows on demand. A
 * hybrid or incremental file still goes through the merging table. */
static inline gh_xref_entry xref_row(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v,p+1,sizeof(v));
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    v=__builtin_bswap64(v);
#endif
    return (gh_xref_entry){p[0]<=2?p[0]:0,1,(uint16_t)v,v>>16};
}

static inline gh_xref_entry xref_at(const gh_doc *d, int id)
{
    if (d->packed_xref) return xref_row(d->packed_xref+9*(size_t)id);
    if (d->offsets) return (gh_xref_entry){id!=0,1,id?0:65535,d->offsets[id]};
    return d->xref[id];
}

static bool valid_ref(const gh_doc *d, int n, int gen)
{
    if (!d || n <= 0 || n >= d->n) return false;
    gh_xref_entry e = xref_at(d,n);
    return e.type == 2 ? gen == 0 : e.type == 1 && e.gen == gen;
}

gh_obj *gh_doc_resolve(gh_doc *d, gh_obj *o)
{
    int seen[GH_MAX_OBJ_DEPTH], n = 0;
    while (o && o->type == GH_OBJ_REF) {
        int id = o->u.ref.num;
        if (n == GH_MAX_OBJ_DEPTH || !valid_ref(d,id,o->u.ref.gen)) return NULL;
        for (int i = 0; i < n; ++i) if (seen[i] == id) return NULL;
        seen[n++] = id;
        o = gh_doc_get_obj(d, id);
    }
    return o;
}

static int object_header(gh_doc *d, size_t pos, int expect, int gen, parser *s)
{
    if (pos >= d->size) return 0;
    *s = (parser){d->data+pos,d->data+d->size,0};
    int64_t id, g;
    if (!integer(s,&id) || id <= 0 || id >= GH_MAX_XREF_ENTRIES ||
        !integer(s,&g) || g < 0 || g > 65535 || (expect && (expect != id || gen != g))) return 0;
    blanks(s);
    return word(s,"obj") ? (int)id : 0;
}

static const uint8_t *stream_body(parser *s, int64_t length)
{
    while (s->p < s->end && (*s->p == ' ' || *s->p == '\t')) ++s->p;
    if (s->p == s->end || (*s->p != '\r' && *s->p != '\n')) return NULL;
    if (*s->p++ == '\r' && s->p < s->end && *s->p == '\n') ++s->p;
    if (length < 0 || length > s->end-s->p) return NULL;
    const uint8_t *body = s->p;
    s->p += length;
    blanks(s);
    if (!word(s,"endstream")) return NULL;
    blanks(s);
    return body;
}

static gh_obj *indirect(gh_doc *d, size_t pos, int expect, int gen)
{
    parser s;
    int id = object_header(d,pos,expect,gen,&s);
    if (!id) return NULL;
    gh_obj *o = parse(&s, 0);
    if (!o) return NULL;
    blanks(&s);
    if (o->type == GH_OBJ_DICT && word(&s, "stream")) {
        gh_obj *length = gh_dict_resolve(d,o,"Length");
        if (!length || length->type != GH_OBJ_INT) goto fail;
        const uint8_t *body = stream_body(&s,length->u.i);
        if (!body) goto fail;
        gh_obj *stream = new_object(GH_OBJ_STREAM);
        if (!stream) goto fail;
        stream->u.stream.dict = o;
        stream->u.stream.data_off = body-d->data;
        stream->u.stream.data_len = length->u.i;
        stream->u.stream.obj_num = id;
        o = stream;
    }
    if (!word(&s, "endobj")) goto fail;
    return o;
fail:
    gh_obj_free(o);
    return NULL;
}

int gh_stream_raw_span(gh_doc *d, gh_obj *stream, gh_stream_span *out)
{
    stream = gh_doc_resolve(d, stream);
    if (!d || !stream || !out || stream->type != GH_OBJ_STREAM ||
        stream->u.stream.data_off > d->size ||
        stream->u.stream.data_len > d->size-stream->u.stream.data_off) return GH_ERR_FORMAT;
    *out = (gh_stream_span){d->data+stream->u.stream.data_off,stream->u.stream.data_len,stream};
    return GH_OK;
}

static gh_obj *filter_param(gh_doc *d, gh_obj *p, size_t i)
{
    return p && p->type == GH_OBJ_ARRAY ? gh_array_get(d,p,i) : i ? NULL : p;
}

bool gh_stream_is_plain_flate(gh_doc *d, gh_obj *stream)
{
    stream = gh_doc_resolve(d,stream);
    if (!stream || stream->type != GH_OBJ_STREAM) return false;
    gh_obj *f = gh_dict_resolve(d,stream,"Filter");
    if (gh_array_len(f) == 1) f = gh_array_get(d,f,0);
    if (!gh_obj_is_name(f,"FlateDecode") && !gh_obj_is_name(f,"Fl")) return false;
    gh_obj *p = filter_param(d,gh_dict_resolve(d,stream,"DecodeParms"),0);
    return gh_obj_as_int(gh_dict_resolve(d,p,"Predictor"),1) <= 1;
}

int gh_decode_stream(gh_doc *d, gh_obj *stream, size_t max, uint8_t **out, size_t *len)
{
    if (!out || !len) return GH_ERR;
    *out = NULL;
    *len = 0;
    gh_stream_span raw;
    if (gh_stream_raw_span(d,stream,&raw)) return GH_ERR_FORMAT;
    gh_obj *filter = gh_dict_get(raw.stream_obj,"Filter");
    gh_obj *f = gh_doc_resolve(d,filter);
    if (filter && !f) return GH_ERR_FORMAT;
    gh_obj *parms = gh_dict_resolve(d,raw.stream_obj,"DecodeParms");
    size_t count = !f || f->type == GH_OBJ_NULL ? 0 : f->type == GH_OBJ_ARRAY ? gh_array_len(f) : 1;
    if (count > GH_MAX_OBJ_DEPTH) return GH_ERR_LIMIT;
    size_t n = raw.len;
    const uint8_t *data = raw.data;
    uint8_t *owned = NULL;
    if (!count) {
        if (n > max) return GH_ERR_LIMIT;
        if (n && !(owned = malloc(n))) return GH_ERR_OOM;
        if (n) memcpy(owned, data, n);
    }
    for (size_t i = 0; i < count; ++i) {
        const char *key = gh_obj_as_name(f->type == GH_OBJ_ARRAY ? gh_array_get(d,f,i) : f);
        gh_obj *param = filter_param(d,parms,i);
        uint8_t *next = NULL;
        size_t decoded = 0;
        int err = gh_decode_filter_name(key,data,n,d,param,max,&next,&decoded);
        free(owned);
        if (err) return err;
        data = owned = next;
        n = decoded;
    }
    *out = owned;
    *len = n;
    return GH_OK;
}

typedef struct {
    gh_doc *doc;
    gh_obj **items;
    gh_stream_span *spans;
    int count;
    atomic_bool failed;
} content_job;

/* Try just the direct /Length grammar. Extra keys, escaped names and
 * indirect lengths go through the regular resolver, including its cycle
 * checks. Both paths validate the xref identity and stream delimiters. */
static bool plain_span(gh_doc *d, gh_xref_entry e, int id, gh_stream_span *span)
{
    parser s;
    int64_t len;
    if (!object_header(d,e.off_or_stm,id,e.gen,&s)) return false;
    blanks(&s);
    if (!word(&s,"<<")) return false;
    blanks(&s);
    if (!word(&s,"/Length") || !integer(&s,&len)) return false;
    blanks(&s);
    if (!word(&s,">>")) return false;
    blanks(&s);
    if (!word(&s,"stream")) return false;
    const uint8_t *data = stream_body(&s,len);
    if (!data || !word(&s,"endobj")) return false;
    *span = (gh_stream_span){data,(size_t)len,NULL};
    return true;
}

/* Called under cache_lock. Repeated references consume only one slot. */
static void publish_plain(gh_doc *d, int id, const gh_stream_span *span)
{
    if (atomic_load_explicit(&d->objects[id],memory_order_relaxed)) return;
    stream_block *block = d->blocks;
    if (!block || block->used == CONTENT_RUN) {
        block = malloc(sizeof(*block));
        if (!block) return; /* fall back to the ordinary loader */
        block->next = d->blocks;
        block->used = 0;
        d->blocks = block;
    }
    plain_stream *p = &block->items[block->used++];
    p->length = (gh_obj){.type=GH_OBJ_INT,.u.i=(int64_t)span->len};
    p->entry = (gh_dict_entry){"Length",&p->length};
    p->dict = (gh_obj){.type=GH_OBJ_DICT,.u.dict={&p->entry,1,1}};
    p->stream = (gh_obj){.type=GH_OBJ_STREAM,
        .u.stream={&p->dict,(size_t)(span->data-d->data),span->len,id}};
    atomic_store_explicit(&d->objects[id],&p->stream,memory_order_release);
}

static void content_run(int run, void *arg)
{
    content_job *job = arg;
    if (atomic_load_explicit(&job->failed,memory_order_relaxed)) return;
    gh_doc *d = job->doc;
    int first = run*CONTENT_RUN, end = first+CONTENT_RUN;
    if (end > job->count) end = job->count;
    int pending[CONTENT_RUN], used = 0;
    for (int i = first; i < end; ++i) {
        gh_obj *ref = job->items[i];
        if (!ref || ref->type != GH_OBJ_REF) continue;
        int id = ref->u.ref.num;
        if (id <= 0 || id >= d->n ||
            atomic_load_explicit(&d->objects[id],memory_order_acquire)) continue;
        gh_xref_entry e = xref_at(d,id);
        if (e.type != 1 || e.gen != ref->u.ref.gen) continue;
        if (plain_span(d,e,id,job->spans+i)) pending[used++] = i;
    }
    if (used) {
        pthread_mutex_lock(&d->cache_lock);
        for (int k = 0; k < used; ++k) {
            int i = pending[k];
            publish_plain(d,job->items[i]->u.ref.num,job->spans+i);
        }
        pthread_mutex_unlock(&d->cache_lock);
    }
    for (int i = first; i < end; ++i) {
        if (gh_stream_raw_span(d,job->items[i],job->spans+i)) {
            atomic_store_explicit(&job->failed,true,memory_order_relaxed);
            return;
        }
    }
}

static int content_spans(gh_doc *d, const gh_obj *page, size_t max, gh_stream_span **out, int *count)
{
    if (!d || !page || !out || !count) return GH_ERR;
    *out = NULL;
    *count = 0;
    gh_obj *raw = gh_dict_get(page,"Contents");
    gh_obj *obj = gh_doc_resolve(d,raw);
    if (!raw || (obj && obj->type == GH_OBJ_NULL)) return GH_OK;
    if (!obj) return GH_ERR_FORMAT;
    size_t n = obj->type == GH_OBJ_ARRAY ? gh_array_len(obj) : 1;
    if (!n) return GH_OK;
    /* Even empty streams need n-1 separators. Avoid loading their
     * dictionaries when the caller's budget already rules them out. */
    if (n > GH_MAX_PAGE_NODES || n-1 > max) return GH_ERR_LIMIT;
    gh_stream_span *spans = malloc(n*sizeof(*spans));
    if (!spans) return GH_ERR_OOM;
    gh_pool *pool = gh_doc_pool(d);
    if (n >= 2*CONTENT_RUN) {
        content_job job = {.doc=d,.items=obj->u.arr.items,.spans=spans,.count=(int)n};
        gh_pool_run(pool,content_run,&job,(job.count+CONTENT_RUN-1)/CONTENT_RUN);
        if (atomic_load(&job.failed)) { free(spans); return GH_ERR_FORMAT; }
    } else for (size_t i = 0; i < n; ++i) {
        gh_obj *stream = obj->type == GH_OBJ_ARRAY ? obj->u.arr.items[i] : obj;
        if (gh_stream_raw_span(d,stream,spans+i)) { free(spans); return GH_ERR_FORMAT; }
    }
    *out = spans;
    *count = (int)n;
    return GH_OK;
}

int gh_page_contents_spans(gh_doc *d, const gh_obj *page, gh_stream_span **out, int *count)
{
    return content_spans(d,page,SIZE_MAX,out,count);
}

int gh_page_contents_decode(gh_doc *d, const gh_obj *page, size_t max, uint8_t **out, size_t *len)
{
    if (!out || !len) return GH_ERR;
    *out = NULL;
    *len = 0;
    int n;
    gh_stream_span *spans;
    int err = content_spans(d,page,max,&spans,&n);
    if (err || !n) return err;
    if (n == 1) {
        err = gh_decode_stream(d,spans[0].stream_obj,max,out,len);
        free(spans);
        return err;
    }
    /* Raw lengths give an exact allocation for unfiltered arrays and
     * a lower bound for mixed arrays. Include separators in the bound. */
    size_t need = (size_t)n-1;
    bool filtered = false;
    for (int i = 0; i < n; ++i) {
        if (gh_dict_get(spans[i].stream_obj,"Filter")) { filtered = true; continue; }
        if (spans[i].len > max-need) { free(spans); return GH_ERR_LIMIT; }
        need += spans[i].len;
    }
    gh_buf b = {.data=malloc(need),.cap=need};
    if (!b.data) { free(spans); return GH_ERR_OOM; }
    for (int i = 0; i < n; ++i) {
        if (i) b.data[b.len++] = '\n';
        const uint8_t *src = spans[i].data;
        size_t size = spans[i].len;
        uint8_t *owned = NULL;
        if (filtered && gh_dict_get(spans[i].stream_obj,"Filter")) {
            /* Keep all later raw streams and separators reserved. */
            err = gh_decode_stream(d,spans[i].stream_obj,max-need,&owned,&size);
            if (!err && size > max-need) err = GH_ERR_LIMIT;
            if (!err) err = gh_buf_reserve(&b,need+size);
            if (err) { free(owned); break; }
            need += size;
            src = owned;
        }
        if (size) memcpy(b.data+b.len,src,size);
        b.len += size;
        free(owned);
    }
    free(spans);
    if (err) { gh_buf_free(&b); return err; }
    *out = b.data;
    *len = b.len;
    return GH_OK;
}

static void drop_pack(packed *p)
{
    if (p && p != &invalid_pack) { free(p->data); free(p); }
}

/* Object-stream headers normally contain short unsigned decimal pairs.
 * Fall back for comments, signs, extra whitespace or longer tokens. */
static inline bool member_field(parser *s, int64_t *out)
{
    const uint8_t *p=s->p;
    if (p<s->end && space(*p)) ++p;
    if (p<s->end && digit(*p)) {
        unsigned v=0;
        do {
            if (v>=100000000) return integer(s,out);
            v=10*v+*p++-'0';
        } while (p<s->end && digit(*p));
        if (p<s->end && !delimiter(*p)) return false;
        s->p=p;
        *out=v;
        return true;
    }
    return integer(s,out);
}

static packed *unpack(gh_doc *d, gh_obj *o, size_t limit)
{
    if (!o || o->type != GH_OBJ_STREAM || !gh_obj_is_name(gh_dict_get(o,"Type"),"ObjStm")) return NULL;
    int64_t count = gh_obj_as_int(gh_dict_resolve(d,o,"N"),-1);
    int64_t first = gh_obj_as_int(gh_dict_resolve(d,o,"First"),-1);
    if (count <= 0 || count > 65536 || first < count*3 || (uint64_t)first > limit) return NULL;
    uint8_t *bytes;
    size_t n;
    if (gh_decode_stream(d,o,limit,&bytes,&n)) return NULL;
    if ((size_t)first >= n) { free(bytes); return NULL; }
    packed *pack = malloc(sizeof(*pack) + (count+1)*sizeof(member));
    if (!pack) { free(bytes); return NULL; }
    *pack = (packed){bytes,n,(int)count};
    parser s = {bytes,bytes+first,0};
    for (int i = 0; i < count; ++i) {
        int64_t num, off;
        if (!member_field(&s,&num) || num <= 0 || num >= GH_MAX_XREF_ENTRIES ||
            !member_field(&s,&off) || off < 0 || (uint64_t)off >= n-first ||
            (i && first+off <= pack->entries[i-1].off)) { drop_pack(pack); return NULL; }
        pack->entries[i] = (member){num,first+off};
    }
    pack->entries[count] = (member){0,n};
    return pack;
}

/* Under cache_lock, track which parts of the two sparse pointer arrays
 * contain allocations. Closing a large, lightly used document needn't
 * fault in every untouched page of both arrays. */
enum { CACHE_RUN=64 };
static inline void touch_cache(gh_doc *d, int id)
{
    if (d->touched) d->touched[id/CACHE_RUN]=1;
}

static packed *get_pack(gh_doc *d, int id)
{
    if (id <= 0 || id >= d->n || xref_at(d,id).type != 1) return NULL;
    packed *p = atomic_load(&d->packs[id]);
    if (!p) {
        /* Called by the object loader under its recursive cache lock. */
        touch_cache(d,id);
        atomic_store(&d->packs[id], &invalid_pack);
        gh_obj *obj = gh_doc_get_obj(d,id);
        size_t remaining = GH_MAX_STREAM_OUT - d->cached_bytes;
        p = unpack(d,obj,remaining);
        if (p && p->len > GH_MAX_STREAM_OUT-d->cached_bytes) { drop_pack(p); p = NULL; }
        if (p) {
            d->cached_bytes += p->len;
            atomic_store(&d->packs[id],p);
        }
    }
    return p == &invalid_pack ? NULL : p;
}

gh_obj *gh_doc_get_obj(gh_doc *d, int id)
{
    if (!d || !d->objects || id <= 0 || id >= d->n || loading >= GH_MAX_OBJ_DEPTH) return NULL;
    gh_obj *o = atomic_load_explicit(&d->objects[id], memory_order_acquire);
    if (o && o != &unavailable) return o;
    pthread_mutex_lock(&d->cache_lock);
    o = atomic_load(&d->objects[id]);
    if (!o) {
        ++loading;
        /* Publish an in-progress sentinel so /Length and ObjStm cycles fail.
         * Other threads observing it wait on cache_lock before retrying. */
        touch_cache(d,id);
        atomic_store(&d->objects[id], &unavailable);
        gh_xref_entry e = xref_at(d,id);
        if (e.type == 1) o = indirect(d,e.off_or_stm,id,e.gen);
        else if (e.type == 2 && e.off_or_stm < (uint64_t)d->n) {
            packed *p = get_pack(d,(int)e.off_or_stm);
            if (p && e.gen < p->count && p->entries[e.gen].num == (unsigned)id) {
                member *m = &p->entries[e.gen];
                parser s = {p->data+m->off,p->data+m[1].off,0};
                o = parse(&s,0);
            }
        }
        if (o) atomic_store_explicit(&d->objects[id],o,memory_order_release);
        --loading;
    }
    pthread_mutex_unlock(&d->cache_lock);
    return o == &unavailable ? NULL : o;
}

/* Cross-reference sections are processed newest first. _pad distinguishes
 * an explicit free entry from a slot not yet covered by any section. */
static bool reserve_xref(gh_doc *d, int64_t first, int64_t count)
{
    if (first < 0 || count < 0 || first > GH_MAX_XREF_ENTRIES ||
        count > GH_MAX_XREF_ENTRIES-first) return false;
    int end = (int)(first+count);
    if (end > d->cap) {
        int cap = d->cap*2;
        if (cap < end) cap = end;
        if (cap > GH_MAX_XREF_ENTRIES) cap = GH_MAX_XREF_ENTRIES;
        gh_xref_entry *p = calloc((size_t)cap,sizeof(*p));
        if (!p) return false;
        if (d->n) memcpy(p,d->xref,d->n*sizeof(*p));
        free(d->xref);
        d->xref = p;
        d->cap = cap;
    }
    if (end > d->n) d->n = end;
    return true;
}

static bool record(gh_doc *d, int id, uint64_t type, uint64_t loc, uint64_t gen, bool supplement)
{
    gh_xref_entry *e = d->xref+id;
    if (e->_pad && !(supplement && !e->type)) return true;
    if ((type == 1 && loc >= d->size) || (type == 2 && (!loc || loc >= GH_MAX_XREF_ENTRIES)) ||
        ((type == 1 || type == 2) && gen > UINT16_MAX)) return false;
    *e = (gh_xref_entry){type <= 2 ? type : 0,1,(uint16_t)gen,loc};
    return true;
}

/* Common 20-byte in-use rows with generation zero. Check the exact
 * separators before consuming anything. Decode the low eight digits in
 * parallel, collapsing adjacent pairs into four, then two, then one. */
static inline bool classic_offset(const uint8_t *p, uint64_t *off)
{
    if (!digit(p[0]) || !digit(p[1]) || memcmp(p+10," 00000 n \n",10)) return false;
    uint64_t v;
    memcpy(&v,p+2,sizeof(v));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v=__builtin_bswap64(v);
#endif
    /* The first non-digit sets its high bit in at least one expression.
     * Lower valid bytes cannot carry or borrow across byte boundaries. */
    uint64_t d=v-UINT64_C(0x3030303030303030);
    if ((d | (v+UINT64_C(0x4646464646464646))) & UINT64_C(0x8080808080808080)) return false;
    d=(d*10+(d>>8)) & UINT64_C(0x00ff00ff00ff00ff);
    d=(d*100+(d>>16)) & UINT64_C(0x0000ffff0000ffff);
    *off=((p[0]-'0')*10+p[1]-'0')*UINT64_C(100000000) + (uint32_t)d*10000 + (d>>32);
    return true;
}

/* Complete, non-incremental classic tables often have just one free
 * entry followed by generation-zero objects. Validate every offset and
 * keep only the 32-bit locations. Noncanonical rows, extra subsections
 * and hybrid files use the normal merging parser below. */
static gh_obj *compact_classic(gh_doc *d, parser s)
{
    int64_t first, count;
    if (!integer(&s,&first) || first || !integer(&s,&count) ||
        count < 4096 || count > GH_MAX_XREF_ENTRIES) return NULL;
    blanks(&s);
    if (count > (s.end-s.p)/20 || memcmp(s.p,"0000000000 65535 f \n",20)) return NULL;
    const uint8_t *rows=s.p;
    s.p+=20*count;
    blanks(&s);
    if (!word(&s,"trailer")) return NULL;
    uint32_t *offsets=malloc((size_t)count*sizeof(*offsets));
    if (!offsets) return NULL;
    offsets[0]=0;
    for (int i=1; i<count; ++i) {
        uint64_t off;
        if (!classic_offset(rows+20*i,&off) || off>=d->size || off>UINT32_MAX) {
            free(offsets);
            return NULL;
        }
        offsets[i]=(uint32_t)off;
    }
    gh_obj *t=parse(&s,0);
    if (!t || gh_dict_get(t,"Prev") || gh_dict_get(t,"XRefStm")) {
        gh_obj_free(t);
        free(offsets);
        return NULL;
    }
    d->offsets=offsets;
    d->n=(int)count;
    return t;
}

static gh_obj *classic(gh_doc *d, parser s)
{
    for (;;) {
        blanks(&s);
        if (word(&s,"trailer")) break;
        int64_t first, count;
        if (!integer(&s,&first) || !integer(&s,&count) || count > (s.end-s.p)/5 ||
            !reserve_xref(d,first,count)) return NULL;
        for (int i = 0; i < count; ++i) {
            int64_t off, gen;
            if (!integer(&s,&off) || !integer(&s,&gen) || off < 0 || gen < 0) return NULL;
            blanks(&s);
            int type = word(&s,"n") ? 1 : word(&s,"f") ? 0 : -1;
            if (type < 0 || !record(d,(int)first+i,type,off,gen,false)) return NULL;
        }
    }
    return parse(&s,0);
}

static inline uint64_t field(const uint8_t **p, int w)
{
    uint64_t v = 0;
    while (w--) v = v*256 + *(*p)++;
    return v;
}

static int64_t exact_int(const gh_obj *o)
{
    return o && o->type == GH_OBJ_INT ? o->u.i : -1;
}

enum { XREF_RUN = 16384 };
typedef struct {
    gh_doc *doc;
    atomic_bool bad;
} xref_job;

static void xref_run(int run, void *arg)
{
    xref_job *job=arg;
    gh_doc *d=job->doc;
    int start=run*XREF_RUN, end=start+XREF_RUN;
    if (end>d->n) end=d->n;
    const uint8_t *p=d->packed_xref+(size_t)start*9;
    for (int i=start; i<end; ++i,p+=9) {
        gh_xref_entry e=xref_row(p);
        if ((e.type==1 && e.off_or_stm>=d->size) ||
            (e.type==2 && (!e.off_or_stm || e.off_or_stm>=GH_MAX_XREF_ENTRIES))) {
            atomic_store_explicit(&job->bad,true,memory_order_relaxed);
            return;
        }
    }
}

static bool cross_stream(gh_doc *d, gh_obj *o, bool supplement, bool first_section)
{
    if (!o || o->type != GH_OBJ_STREAM || !gh_obj_is_name(gh_dict_get(o,"Type"),"XRef")) return false;
    gh_obj *width = gh_dict_get(o,"W"), *index = gh_dict_get(o,"Index");
    int64_t size = exact_int(gh_dict_get(o,"Size"));
    if (size < 1 || size > GH_MAX_XREF_ENTRIES || gh_array_len(width) != 3) return false;
    int w[3], stride = 0;
    for (int i = 0; i < 3; ++i) {
        int64_t v = exact_int(width->u.arr.items[i]);
        if (v < 0 || v > 8) return false;
        stride += w[i] = (int)v;
    }
    size_t ranges = index ? gh_array_len(index) : 2;
    if (!stride || !ranges || ranges%2) return false;
    size_t rows = 0;
    for (size_t i = 0; i < ranges; i += 2) {
        int64_t first = index ? exact_int(index->u.arr.items[i]) : 0;
        int64_t count = index ? exact_int(index->u.arr.items[i+1]) : size;
        if (first < 0 || first > size || count < 0 || count > size-first ||
            (uint64_t)count > GH_MAX_XREF_ENTRIES-rows) return false;
        rows += count;
    }
    size_t expected = rows * stride, n;
    uint8_t *data;
    if (!rows || gh_decode_stream(d,o,expected,&data,&n)) return false;
    if (first_section && n==expected && !index && !d->n && !supplement && size>=XREF_RUN &&
        w[0]==1 && w[1]==6 && w[2]==2 && !gh_dict_get(o,"Prev") && !gh_dict_get(o,"XRefStm")) {
        d->packed_xref=data;
        d->n=(int)size;
        xref_job job={d,false};
        gh_pool_run(d->pool,xref_run,&job,(d->n+XREF_RUN-1)/XREF_RUN);
        return !atomic_load(&job.bad);
    }
    bool ok = n == expected && reserve_xref(d,0,size);
    const uint8_t *p = data;
    for (size_t i = 0; ok && i < ranges; i += 2) {
        int first = index ? (int)index->u.arr.items[i]->u.i : 0;
        int count = index ? (int)index->u.arr.items[i+1]->u.i : (int)size;
        for (int j = 0; j < count; ++j) {
            uint64_t type = w[0] ? field(&p,w[0]) : 1;
            uint64_t loc = field(&p,w[1]);
            uint64_t gen = field(&p,w[2]);
            if (!record(d,first+j,type,loc,gen,supplement)) { ok = false; break; }
        }
    }
    free(data);
    return ok;
}

typedef struct { size_t off; bool supplement; } section;
static bool read_xref(gh_doc *d)
{
    if (d->size < 16) return false;
    const uint8_t *begin = d->data, *end = begin+d->size;
    const uint8_t *low = d->size > 65536 ? end-65536 : begin, *p = end-9;
    while (p > low && memcmp(p,"startxref",9)) --p;
    if (p == low && memcmp(p,"startxref",9)) return false;
    parser s = {p+9,end,0};
    int64_t start;
    if (!integer(&s,&start) || start <= 0 || (uint64_t)start >= d->size) return false;
    enum { SECTIONS = 4096 };
    size_t visited[SECTIONS*2] = {0};
    section stack[SECTIONS];
    unsigned sp = 1, count = 0;
    stack[0] = (section){start,false};
    while (sp) {
        section job = stack[--sp];
        size_t slot = (job.off * 2654435761u) % (SECTIONS*2);
        while (visited[slot] && visited[slot] != job.off) slot = (slot+1)%(SECTIONS*2);
        if (visited[slot]) continue;
        if (++count > SECTIONS) return false;
        visited[slot] = job.off;
        s = (parser){begin+job.off,end,0};
        blanks(&s);
        gh_obj *t;
        if (word(&s,"xref")) {
            t = count==1 ? compact_classic(d,s) : NULL;
            if (!t) t = classic(d,s);
        } else {
            t = indirect(d,job.off,0,0);
            if (!cross_stream(d,t,job.supplement,count==1)) { gh_obj_free(t); return false; }
        }
        if (!t) return false;
        gh_obj *root = gh_dict_get(t,"Root");
        if (!d->root && root && root->type == GH_OBJ_REF) d->root = root->u.ref.num;
        int64_t size = exact_int(gh_dict_get(t,"Size"));
        bool ok = size > 0 && size <= GH_MAX_XREF_ENTRIES;
        for (int i = 0; ok && i < 2; ++i) {
            gh_obj *v = gh_dict_get(t,i ? "XRefStm" : "Prev");
            if (!v) continue;
            int64_t off = exact_int(v);
            if (off < 0 || (uint64_t)off >= d->size || sp >= SECTIONS) ok = false;
            else if (off) stack[sp++] = (section){off,i == 1};
        }
        gh_obj_free(t);
        if (!ok) return false;
    }
    return d->n > 0 && d->root > 0 && d->root < d->n;
}

void gh_doc_close(gh_doc *d)
{
    if (!d) return;
    gh_pool_destroy(d->pool);
    if (d->accelerator) d->accelerator_drop(d->accelerator);
    if (d->form_cache && d->form_drop) d->form_drop(d->form_cache);
    /* Remove embedded objects before freeing individually owned ones. */
    while (d->blocks) {
        stream_block *block = d->blocks;
        d->blocks = block->next;
        for (int i = 0; i < block->used; ++i) {
            int id = block->items[i].stream.u.stream.obj_num;
            atomic_store_explicit(&d->objects[id],NULL,memory_order_relaxed);
        }
        free(block);
    }
    for (int start=0; d->objects && start<d->n; start+=CACHE_RUN) {
        if (d->touched && !d->touched[start/CACHE_RUN]) continue;
        int end=start+CACHE_RUN<d->n?start+CACHE_RUN:d->n;
        for (int i=start; i<end; ++i) {
            gh_obj *o=atomic_load(&d->objects[i]);
            if (o!=&unavailable) gh_obj_free(o);
            if (d->packs) drop_pack(atomic_load(&d->packs[i]));
        }
    }
    free(d->touched);
    free(d->objects);
    free(d->packs);
    free(d->xref);
    free(d->packed_xref);
    free(d->offsets);
    free(d->stack);
    free(d->index);
    free(d->attrs);
    free(d->summaries);
    free(d->seen);
    if (d->data) munmap((void *)d->data,d->size);
    pthread_mutex_destroy(&d->cache_lock);
    pthread_mutex_destroy(&d->page_lock);
    free(d);
}

static bool push(gh_doc *d, int num, int attrs)
{
    if (num <= 0 || num >= d->n || d->sp + d->visited >= GH_MAX_PAGE_NODES) return false;
    if (d->sp == d->stack_cap) {
        page_item *items = expand(d->stack,&d->stack_cap,sizeof(page_item));
        if (!items) return false;
        d->stack = items;
    }
    d->stack[d->sp++] = (page_item){num,attrs};
    return true;
}

static int save_attrs(gh_doc *d, attributes a)
{
    if (d->nattr == d->attr_cap) {
        attributes *p = expand(d->attrs,&d->attr_cap,sizeof(*p));
        if (!p) return -1;
        d->attrs = p;
    }
    d->attrs[d->nattr] = a;
    return (int)d->nattr++;
}

static void warm(gh_doc *d);

gh_doc *gh_doc_open(const char *path, char *err, size_t err_sz)
{
    const char *message = "Cannot open PDF";
    if (err && err_sz) *err = 0;
    int fd = path ? open(path,O_RDONLY|O_NONBLOCK|O_CLOEXEC) : -1;
    if (fd < 0) goto fail;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size < 8 ||
        (uintmax_t)st.st_size > PTRDIFF_MAX) { close(fd); goto fail; }
    size_t size = st.st_size;
    void *data = mmap(NULL,size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if (data == MAP_FAILED) goto fail;
    message = "Invalid PDF header";
    if (memcmp(data,"%PDF-",5)) { munmap(data,size); goto fail; }
    message = "Cannot allocate document";
    gh_doc *d = calloc(1,sizeof(*d));
    if (!d) { munmap(data,size); goto fail; }
    d->size = size;
    d->data = data;
    pthread_mutexattr_t attr;
    if (pthread_mutexattr_init(&attr)) goto fail_mutex;
    int status = pthread_mutexattr_settype(&attr,PTHREAD_MUTEX_RECURSIVE);
    if (!status) status = pthread_mutex_init(&d->cache_lock,&attr);
    pthread_mutexattr_destroy(&attr);
    if (status) goto fail_mutex;
    if (pthread_mutex_init(&d->page_lock,NULL)) {
        pthread_mutex_destroy(&d->cache_lock);
        goto fail_mutex;
    }
    d->pool = gh_pool_create(0);
    gh_pool_map_input(d->pool,d->data,d->size);
    message = "Invalid PDF cross-reference table";
    if (!read_xref(d)) goto fail_doc;
    d->objects = calloc(d->n,sizeof(*d->objects));
    d->packs = calloc(d->n,sizeof(*d->packs));
    d->seen = calloc(((size_t)d->n+7)/8,1);
    if (d->n>4096) d->touched=calloc((d->n+CACHE_RUN-1)/CACHE_RUN,1);
    if (!d->objects || !d->packs || !d->seen) goto fail_doc;
    message = "Invalid PDF page tree";
    gh_obj *root = gh_doc_resolve(d,gh_doc_get_obj(d,d->root));
    gh_obj *ref = gh_dict_get(root,"Pages");
    if (!ref || ref->type != GH_OBJ_REF) goto fail_doc;
    d->pages = ref->u.ref.num;
    gh_obj *pages = gh_doc_resolve(d,ref);
    int64_t count = exact_int(gh_dict_resolve(d,pages,"Count"));
    if (!pages || pages->type != GH_OBJ_DICT || count < 0 || count > GH_MAX_PAGE_NODES ||
        !gh_dict_get(pages,"Kids")) goto fail_doc;
    d->count = count;
    if (save_attrs(d,(attributes){.unit=1}) < 0 || !push(d,d->pages,0)) goto fail_doc;
    /* Build large packed page indexes before publishing the document.
     * Other tree shapes still have the bounded traversal rooted above. */
    if (d->count >= 4096) warm(d);
    return d;
fail_doc:
    gh_doc_close(d);
    goto fail;
fail_mutex:
    free(d);
    munmap(data,size);
fail:
    if (err && err_sz) snprintf(err,err_sz,"%s",message);
    return NULL;
}

/* Short unsigned tokens in ObjStm dictionaries. Longer numbers, escapes,
 * comments and the other legal PDF spellings fall back to the full parser. */
static inline int small_id(const uint8_t **pos, const uint8_t *end)
{
    const uint8_t *p=*pos;
    if (p<end && space(*p)) ++p;
    if (p==end || !digit(*p)) return 0;
    int n=0;
    do {
        n=10*n+*p++-'0';
        if (n>=GH_MAX_XREF_ENTRIES) return 0;
    } while (p<end && digit(*p));
    *pos=p;
    return n;
}

static inline int short_ref(const uint8_t **pos, const uint8_t *end, int limit)
{
    int n=small_id(pos,end);
    if (!n || n>=limit || end-*pos<4 || memcmp(*pos," 0 R",4) ||
        (end-*pos>4 && !delimiter((*pos)[4]))) return 0;
    *pos+=4;
    return n;
}

typedef struct {
    gh_doc *d;
    int *ids;
    _Atomic uint8_t *marked;
    atomic_int streams, inherited;
    summary *info;
    _Atomic int *order;
    page_item *index;
    atomic_bool broken;
} warm_job;

enum { MAX_PREFETCH=65536 };

static void collect_streams(int run, void *arg)
{
    warm_job *job=arg;
    gh_doc *d=job->d;
    int start=run*XREF_RUN, end=start+XREF_RUN;
    if (end>d->n) end=d->n;
    for (int k=start?start:1; k<end; ++k) {
        gh_xref_entry e=xref_at(d,k);
        if (e.gen || e.type!=2 || e.off_or_stm>=(unsigned)d->n) continue;
        int id=(int)e.off_or_stm;
        unsigned bit=1u<<(id&7);
        if (xref_at(d,id).type!=1 ||
            (atomic_fetch_or_explicit(&job->marked[id/8],bit,memory_order_relaxed)&bit)) continue;
        int n=atomic_fetch_add_explicit(&job->streams,1,memory_order_relaxed);
        if (n>=MAX_PREFETCH) return;
        job->ids[n]=id;
    }
}

/* Only direct, non-duplicated keys can participate. A leaf records its
 * parent for checking uniqueness. Negative first children below -1 mark
 * nodes whose inherited attributes still need the ordinary parser. */
static inline summary summarize(warm_job *job, int id, const uint8_t *p, const uint8_t *end)
{
    gh_doc *d=job->d;
    summary none={0}, children={0};
    if (end-p<4 || p[0]!='<' || p[1]!='<') return none;
    p+=2;
    int count=0, parent=0, type=0;
    unsigned fields=0;
    enum { TYPE=1, KIDS=2, PARENT=4, COUNT=8, CONTENTS=16, BOX=32, ROT=64, RES=128, UNIT=256 };
    for (;;) {
        if (p<end && space(*p)) ++p;
        if (end-p<2) return none;
        if (*p=='>') {
            if (p[1]!='>') return none;
            break;
        }
        if (end-p<6 || *p++!='/') return none;
        unsigned field;
        if (!memcmp(p,"Type",4)) {
            p+=4; field=TYPE;
            if (space(*p)) ++p;
            if (end-p<6 || memcmp(p,"/Page",5)) return none;
            p+=5;
            type=1;
            if (*p=='s') { ++p; type=2; }
        } else if (!memcmp(p,"Kids",4)) {
            p+=4; field=KIDS;
            if (space(*p)) ++p;
            if (p==end || *p++!='[' || !(children.first=short_ref(&p,end,d->n))) return none;
            if (p<end && space(*p)) ++p;
            if (p<end && *p!=']') {
                if (!(children.second=short_ref(&p,end,d->n))) return none;
                if (p<end && space(*p)) ++p;
            }
            if (p==end || *p++!=']') return none;
        } else if (end-p>=7 && !memcmp(p,"Parent ",7)) {
            p+=7; field=PARENT;
            if (!(parent=short_ref(&p,end,d->n))) return none;
        } else if (end-p>=6 && !memcmp(p,"Count ",6)) {
            p+=6; field=COUNT;
            if (!(count=small_id(&p,end)) || count>GH_MAX_PAGE_NODES) return none;
        } else if (end-p>=9 && !memcmp(p,"Contents ",9)) {
            p+=9; field=CONTENTS;
            if (!short_ref(&p,end,d->n)) return none;
        } else if (end-p>=9 && !memcmp(p,"MediaBox",8)) {
            p+=8; field=BOX;
            if (space(*p)) ++p;
            if (p==end || *p++!='[') return none;
            for (int i=0; i<4; ++i) {
                double v;
                p=skip(p,end);
                if (!gh_read_double(p,end,&p,&v) || p==end || !delimiter(*p)) return none;
            }
            p=skip(p,end);
            if (p==end || *p++!=']') return none;
        } else if (end-p>=7 && !memcmp(p,"Rotate ",7)) {
            p+=7; field=ROT;
            int64_t v;
            if (!gh_read_int64(p,end,&p,&v)) return none;
        } else if (end-p>=10 && !memcmp(p,"Resources ",10)) {
            p+=10; field=RES;
            if (!short_ref(&p,end,d->n)) return none;
        } else if (end-p>=9 && !memcmp(p,"UserUnit ",9)) {
            p+=9; field=UNIT;
            double v;
            if (!gh_read_double(p,end,&p,&v)) return none;
        } else return none;
        if (fields&field) return none;
        fields|=field;
    }
    if (type==1 && !(fields&KIDS)) return (summary){-1,parent};
    if (type!=2 || !children.first || (fields&CONTENTS)) return none;
    if (fields&(BOX|ROT|RES|UNIT)) children.first=-1-children.first;
    if (job->order && count && count<=d->count)
        atomic_store_explicit(job->order+(d->count-count),id,memory_order_relaxed);
    return children;
}

static void warm_one(int idx, void *arg)
{
    warm_job *job = arg;
    gh_doc *d = job->d;
    int id = job->ids[idx];
    packed *p = atomic_load(&d->packs[id]);
    bool owned=!p;
    if (owned) {
        gh_obj *stm=gh_doc_get_obj(d,id);
        ++loading;
        p=unpack(d,stm,2u*1024*1024);
        --loading;
    }
    if (!p || p==&invalid_pack) return;
    bool keep=!job->order;
    for (int i=0; i<p->count; ++i) {
        const member *m=&p->entries[i];
#if defined(__GNUC__)
        if (i+8<p->count && m[8].num<(unsigned)d->n) {
            if (d->packed_xref) __builtin_prefetch(d->packed_xref+9*m[8].num,0,0);
            else __builtin_prefetch(d->xref+m[8].num,0,0);
            __builtin_prefetch(job->info+m[8].num,1,1);
        }
#endif
        if (m->num>=(unsigned)d->n) continue;
        gh_xref_entry e=xref_at(d,m->num);
        if (e.type!=2 || e.off_or_stm!=(unsigned)id || e.gen!=i) continue;
        summary info=summarize(job,m->num,p->data+m->off,p->data+m[1].off);
        if (info.first) job->info[m->num]=info;
        if (info.first < -1 && !keep) {
            /* Preserve small inheritance dictionaries directly. Bound the
             * speculative allocation independently of the document size. */
            if (m[1].off-m->off>512 || atomic_fetch_add(&job->inherited,1)>=2048) {
                keep=true;
                continue;
            }
            parser s={p->data+m->off,p->data+m[1].off,0};
            gh_obj *obj=parse(&s,0);
            if (!obj) { keep=true; continue; }
            pthread_mutex_lock(&d->cache_lock);
            if (!atomic_load(&d->objects[m->num])) {
                touch_cache(d,m->num);
                atomic_store(&d->objects[m->num],obj);
                obj=NULL;
            }
            pthread_mutex_unlock(&d->cache_lock);
            gh_obj_free(obj);
        }
    }
    if (!owned) return;
    /* The chain needs full dictionaries only at inheritance changes. Let
     * other buffers be reused by the worker, retaining the summaries. A
     * later request for an actual leaf still loads its stream on demand. */
    if (keep) {
        pthread_mutex_lock(&d->cache_lock);
        if (!atomic_load(&d->packs[id]) && p->len<=GH_MAX_STREAM_OUT-d->cached_bytes) {
            d->cached_bytes+=p->len;
            touch_cache(d,id);
            atomic_store(&d->packs[id],p);
            p=NULL;
        }
        pthread_mutex_unlock(&d->cache_lock);
    }
    drop_pack(p);
}

enum { CHAIN_RUN=4096 };

/* /Count suggests a rank for a [Page, Pages] chain. Prove every edge,
 * starting from the catalog's root and ending at a one-child node. Each
 * packed object has one xref-checked identity and one rank. The /Parent
 * check also prevents a leaf being used twice. Any inconsistency, missing
 * stream or other tree shape falls back to the bounded, cycle-checked DFS. */
static void check_chain(int run, void *arg)
{
    warm_job *job=arg;
    int n=job->d->count, start=run*CHAIN_RUN, end=start+CHAIN_RUN;
    if (end>n) end=n;
    for (int i=start; i<end; ++i) {
        int node=atomic_load_explicit(&job->order[i],memory_order_relaxed);
        int next=i+1<n?atomic_load_explicit(&job->order[i+1],memory_order_relaxed):0;
        summary kids=job->info[node];
        int leaf=kids.first<0?-1-kids.first:kids.first;
        if (!node || !leaf || kids.second!=next || (!i && node!=job->d->pages) ||
            job->info[leaf].first!=-1 || job->info[leaf].second!=node) {
            atomic_store_explicit(&job->broken,true,memory_order_relaxed);
            return;
        }
        job->index[i]=(page_item){leaf,kids.first<0?node:0};
    }
}

static bool inherit(gh_doc *, gh_obj *, attributes *);

static bool install_chain(warm_job *job)
{
    gh_doc *d=job->d;
    int attrs=0;
    for (int i=0; i<d->count; ++i) {
        int node=job->index[i].attrs;
        if (node) {
            attributes a=d->attrs[attrs];
            gh_obj *obj=gh_doc_get_obj(d,node);
            if (!obj || obj->type!=GH_OBJ_DICT || !inherit(d,obj,&a) ||
                (attrs=save_attrs(d,a))<0) return false;
        }
        job->index[i].attrs=attrs;
    }
    free(d->index);
    d->index=job->index;
    job->index=NULL;
    d->indexed=d->index_cap=d->count;
    d->sp=0;
    return true;
}

static void warm(gh_doc *d)
{
    if (d->offsets) return; /* No packed objects in a classic-only table. */
    /* The entry at offset zero provides one candidate per object stream.
     * A missing/replaced first member just leaves that stream on demand. */
    warm_job job={.d=d};
    job.marked=calloc(((size_t)d->n+7)/8,sizeof(*job.marked));
    job.ids=malloc(MAX_PREFETCH*sizeof(*job.ids));
    if (!job.marked || !job.ids) { free(job.marked); free(job.ids); return; }
    gh_pool_run(d->pool,collect_streams,&job,(d->n+XREF_RUN-1)/XREF_RUN);
    free(job.marked);
    int n=atomic_load(&job.streams);
    if (n>MAX_PREFETCH) n=MAX_PREFETCH;
    summary *info=n?calloc(d->n,sizeof(summary)):NULL;
    if (info) {
        job.info=info;
        if (2*d->count<=GH_MAX_PAGE_NODES && 2*d->count<d->n) {
            job.order=calloc(d->count,sizeof(*job.order));
            if (job.order) job.index=malloc((size_t)d->count*sizeof(*job.index));
        }
        /* Claim a single stream at a time: inflation costs vary by stream. */
        gh_pool_run(d->pool,warm_one,&job,n);
        if (job.index) gh_pool_run(d->pool,check_chain,&job,(d->count+CHAIN_RUN-1)/CHAIN_RUN);
    }
    if (info) {
        if (job.index && !atomic_load(&job.broken) && !d->failed && install_chain(&job))
            free(info);
        else d->summaries=info;
        free(job.order);
        free(job.index);
    }
    free(job.ids);
}

static bool inherit(gh_doc *d, gh_obj *obj, attributes *a)
{
    gh_obj *box = gh_dict_resolve(d,obj,"MediaBox");
    if (box) {
        if (gh_array_len(box) != 4) return false;
        for (int i = 0; i < 4; ++i) {
            a->box[i] = gh_obj_as_double(gh_array_get(d,box,i),NAN);
            if (!isfinite(a->box[i])) return false;
        }
    }
    gh_obj *r = gh_dict_resolve(d,obj,"Resources");
    if (r && r->type == GH_OBJ_DICT) a->resources = r;
    int rotation = gh_obj_as_int(gh_dict_resolve(d,obj,"Rotate"),a->rotation) % 360;
    a->rotation = rotation < 0 ? rotation+360 : rotation;
    a->unit = gh_obj_as_double(gh_dict_resolve(d,obj,"UserUnit"),a->unit);
    return a->rotation%90 == 0 && a->unit > 0 && isfinite(a->unit);
}

/* The explicit DFS stack contains pending siblings, not ancestors. For a
 * [Page, Pages] chain its size never exceeds two. Attribute records are
 * immutable and shared until an inheritable value changes. */
static bool visit(gh_doc *d)
{
    if (!d->sp || ++d->visited > GH_MAX_PAGE_NODES) return false;
    page_item item = d->stack[--d->sp];
    unsigned id = item.num;
    unsigned mask = 1u << (id & 7);
    if (d->seen[id/8] & mask) return false;
    d->seen[id/8] |= mask;
    summary info = d->summaries ? d->summaries[id] : (summary){0};
    if (info.first > 0)
        return valid_ref(d,info.first,0) && (!info.second || valid_ref(d,info.second,0)) &&
               (!info.second || push(d,info.second,item.attrs)) && push(d,info.first,item.attrs);
    if (info.first != -1) {
        gh_obj *obj = gh_doc_resolve(d,gh_doc_get_obj(d,id));
        if (!obj || obj->type != GH_OBJ_DICT) return false;
        gh_obj *type = gh_dict_resolve(d,obj,"Type");
        if (!gh_obj_is_name(type,"Page")) {
            gh_obj *kids = gh_dict_resolve(d,obj,"Kids");
            if (!kids || kids->type != GH_OBJ_ARRAY) return false;
            if (gh_dict_get(obj,"MediaBox") || gh_dict_get(obj,"Rotate") ||
                gh_dict_get(obj,"Resources") || gh_dict_get(obj,"UserUnit")) {
                attributes a = d->attrs[item.attrs];
                if (!inherit(d,obj,&a) || (item.attrs = save_attrs(d,a)) < 0) return false;
            }
            for (size_t i = gh_array_len(kids); i; --i) {
                gh_obj *ref = kids->u.arr.items[i-1];
                if (!ref || ref->type != GH_OBJ_REF || !valid_ref(d,ref->u.ref.num,ref->u.ref.gen) ||
                    !push(d,ref->u.ref.num,item.attrs)) return false;
            }
            return true;
        }
    }
    if (d->indexed == d->index_cap) {
        page_item *p = expand(d->index,&d->index_cap,sizeof(*p));
        if (!p) return false;
        d->index = p;
    }
    d->index[d->indexed++] = item;
    return true;
}

int gh_doc_get_page(gh_doc *d, int num, gh_page_info *out)
{
    if (!d || !out || num < 1 || num > d->count) return GH_ERR_NOT_FOUND;
    pthread_mutex_lock(&d->page_lock);
    while (!d->failed && d->indexed < (unsigned)num) {
        if (!visit(d)) d->failed = true;
    }
    if (d->indexed < (unsigned)num) {
        pthread_mutex_unlock(&d->page_lock);
        return GH_ERR_FORMAT;
    }
    page_item item = d->index[num-1];
    attributes a = d->attrs[item.attrs];
    pthread_mutex_unlock(&d->page_lock);
    gh_obj *obj = gh_doc_resolve(d,gh_doc_get_obj(d,item.num));
    if (!obj || !gh_obj_is_name(gh_dict_resolve(d,obj,"Type"),"Page") || !inherit(d,obj,&a))
        return GH_ERR_FORMAT;
    double w = (a.box[2]-a.box[0])*a.unit, h = (a.box[3]-a.box[1])*a.unit;
    if (!(w > 0 && h > 0 && isfinite(w) && isfinite(h))) return GH_ERR_FORMAT;
    bool swap = a.rotation%180 != 0;
    *out = (gh_page_info){.page_num=num,.obj_num=item.num,.user_unit=a.unit,.rotate=a.rotation,
        .width_pt=swap?h:w,.height_pt=swap?w:h,.page_dict=obj,.resources=a.resources};
    memcpy(out->mb,a.box,sizeof(a.box));
    return GH_OK;
}

bool gh_page_is_single_shading(gh_doc *d, const gh_page_info *page, gh_obj **out, gh_mat *ctm)
{
    if (!d || !page || !out || !ctm) return false;
    *out = NULL;
    uint8_t *data;
    size_t n;
    if (gh_page_contents_decode(d,page->page_dict,65536,&data,&n)) return false;
    if (!n) { free(data); return false; }
    parser s = {data,data+n,0};
    gh_mat stack[GH_MAX_GS_DEPTH], current = gh_mat_identity(), saved = current;
    int depth = 0, argc = 0;
    double args[6];
    gh_obj *shading = NULL;
    bool ok = false;
    for (;;) {
        blanks(&s);
        if (s.p == s.end) break;
        if (word(&s,"q")) {
            if (argc || depth == GH_MAX_GS_DEPTH) goto done;
            stack[depth++] = current;
        } else if (word(&s,"Q")) {
            if (argc || !depth) goto done;
            current = stack[--depth];
        } else if (word(&s,"cm")) {
            if (argc != 6) goto done;
            current = gh_mat_mul((gh_mat){args[0],args[1],args[2],args[3],args[4],args[5]},current);
            argc = 0;
        } else if (*s.p == '/') {
            if (argc || shading) goto done;
            char *key = name(&s,NULL);
            if (!key) goto done;
            shading = gh_dict_resolve(d,gh_dict_resolve(d,page->resources,"Shading"),key);
            free(key);
            blanks(&s);
            if (!word(&s,"sh") || gh_obj_as_int(gh_dict_resolve(d,shading,"ShadingType"),0) != 1 ||
                gh_obj_as_int(gh_dict_resolve(d,gh_dict_resolve(d,shading,"Function"),"FunctionType"),0) != 4)
                goto done;
            saved = current;
        } else {
            if (argc >= 6 || !gh_read_double(s.p,s.end,&s.p,&args[argc++]) ||
                (s.p != s.end && !delimiter(*s.p))) goto done;
        }
    }
    if (!depth && !argc && shading) { *out = shading; *ctm = saved; ok = true; }
done:
    free(data);
    return ok;
}
