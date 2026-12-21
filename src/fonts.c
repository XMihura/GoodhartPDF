#include "goodhart.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FONT_BYTES (32u << 20)
#define GLYPH_POINTS 262144
#define GLYPH_DEPTH 24
#define GLYPH_OPS 100000

/* Every offset is relative to a checked slice. Empty and invalid slices
 * cannot be dereferenced by the integer readers. */
typedef struct { const uint8_t *p; size_t n; } slice;

static slice cut(slice s, size_t off, size_t len)
{
    if (!s.p || off > s.n || len > s.n-off) return (slice){0};
    return (slice){s.p+off,len};
}

static slice tail(slice s, size_t off)
{
    return off <= s.n ? cut(s,off,s.n-off) : (slice){0};
}

static uint32_t be(slice s, size_t off, int n)
{
    if (off > s.n || (size_t)n > s.n-off) return 0;
    uint32_t v = 0;
    for (int i = 0; i < n; i++) v = (v<<8) | s.p[off+i];
    return v;
}

static int u16(slice s, size_t off) { return (int)be(s,off,2); }
static int s16(slice s, size_t off) { return (int16_t)u16(s,off); }
static uint32_t u32(slice s, size_t off) { return be(s,off,4); }

static bool equal(slice a, const char *b)
{
    return a.p && b && strlen(b) == a.n && !memcmp(a.p,b,a.n);
}

static slice literal(const char *s)
{
    return (slice){(const uint8_t *)s,s ? strlen(s) : 0};
}

typedef struct { int count, width; slice offsets, data; } index_table;
typedef struct { slice name, program; } glyph_entry;

struct gh_font {
    enum { TYPE3, TT, CFF, TYPE1 } kind;
    gh_doc *doc;
    gh_mat matrix;
    gh_obj *procs, *resources, *widths;
    int first;
    bool cid;
    double missing, nominal;
    double *cid_width;
    const char *names[256];
    uint16_t gids[256], standard[256];
    uint8_t *data, *cid_map;
    size_t cid_bytes;
    slice glyf, loca, hmtx;
    int num_glyphs, metrics, loc_size, units;
    index_table strings, chars, local, global;
    glyph_entry *glyphs;
    slice *subrs;
    int sub_count;
};

static const char *const latin[] = {
    "space","exclam","quotedbl","numbersign","dollar","percent","ampersand","quotesingle",
    "parenleft","parenright","asterisk","plus","comma","hyphen","period","slash",
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "colon","semicolon","less","equal","greater","question","at",
    "A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "bracketleft","backslash","bracketright","asciicircum","underscore","grave",
    "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z",
    "braceleft","bar","braceright","asciitilde"
};

static const char *const high[] = {
    "Euro",NULL,"quotesinglbase","florin","quotedblbase","ellipsis","dagger","daggerdbl",
    "circumflex","perthousand","Scaron","guilsinglleft","OE",NULL,"Zcaron",NULL,
    NULL,"quoteleft","quoteright","quotedblleft","quotedblright","bullet","endash","emdash",
    "tilde","trademark","scaron","guilsinglright","oe",NULL,"zcaron","Ydieresis",
    "space","exclamdown","cent","sterling","currency","yen","brokenbar","section",
    "dieresis","copyright","ordfeminine","guillemotleft","logicalnot","hyphen","registered","macron",
    "degree","plusminus","twosuperior","threesuperior","acute","mu","paragraph","periodcentered",
    "cedilla","onesuperior","ordmasculine","guillemotright","onequarter","onehalf","threequarters","questiondown",
    "Agrave","Aacute","Acircumflex","Atilde","Adieresis","Aring","AE","Ccedilla",
    "Egrave","Eacute","Ecircumflex","Edieresis","Igrave","Iacute","Icircumflex","Idieresis",
    "Eth","Ntilde","Ograve","Oacute","Ocircumflex","Otilde","Odieresis","multiply",
    "Oslash","Ugrave","Uacute","Ucircumflex","Udieresis","Yacute","Thorn","germandbls",
    "agrave","aacute","acircumflex","atilde","adieresis","aring","ae","ccedilla",
    "egrave","eacute","ecircumflex","edieresis","igrave","iacute","icircumflex","idieresis",
    "eth","ntilde","ograve","oacute","ocircumflex","otilde","odieresis","divide",
    "oslash","ugrave","uacute","ucircumflex","udieresis","yacute","thorn","ydieresis"
};

static const char *win_name(int code)
{
    if (code >= 32 && code <= 126) return latin[code-32];
    return code >= 128 && code < 256 ? high[code-128] : NULL;
}

static const char *standard_name(int code)
{
    static const char *const ext[256] = {
        [161]="exclamdown","cent","sterling","fraction","yen","florin","section",
        "currency","quotesingle","quotedblleft","guillemotleft","guilsinglleft",
        "guilsinglright","fi","fl",[177]="endash","dagger","daggerdbl",
        "periodcentered",[182]="paragraph","bullet","quotesinglbase","quotedblbase",
        "quotedblright","guillemotright","ellipsis","perthousand",[191]="questiondown",
        [193]="grave","acute","circumflex","tilde","macron","breve","dotaccent","dieresis",
        [202]="ring","cedilla",[205]="hungarumlaut","ogonek","caron","emdash",
        [225]="AE",[227]="ordfeminine",[232]="Lslash","Oslash","OE","ordmasculine",
        [241]="ae",[245]="dotlessi",[248]="lslash","oslash","oe","germandbls"
    };
    if (code == 39) return "quoteright";
    if (code == 96) return "quoteleft";
    return code >= 32 && code <= 126 ? win_name(code) : ext[code];
}

static uint32_t unicode_name(const char *name, int code)
{
    static const uint16_t extra[32] = {
        0x20ac,0,0x201a,0x192,0x201e,0x2026,0x2020,0x2021,0x2c6,0x2030,0x160,0x2039,0x152,0,0x17d,0,
        0,0x2018,0x2019,0x201c,0x201d,0x2022,0x2013,0x2014,0x2dc,0x2122,0x161,0x203a,0x153,0,0x17e,0x178
    };
    if (name && name[0] && !name[1]) return (uint8_t)name[0];
    if (name && (!strncmp(name,"uni",3) || name[0] == 'u')) {
        const char *hex = name + (!strncmp(name,"uni",3) ? 3 : 1);
        char *end;
        unsigned long u = strtoul(hex,&end,16);
        if (!*end && end-hex >= 4 && u <= 0x10ffff) return (uint32_t)u;
    }
    for (int i = 32; name && i < 256; i++)
        if (win_name(i) && !strcmp(name,win_name(i))) { code = i; break; }
    return code >= 128 && code < 160 ? extra[code-128] : code;
}

static slice table(slice font, const char *tag)
{
    int n = u16(font,4);
    if (n > 4096 || font.n < 12+16u*n) return (slice){0};
    for (int i = 0; i < n; i++) {
        size_t k = 12+16*i;
        if (!memcmp(font.p+k,tag,4)) return cut(font,u32(font,k+8),u32(font,k+12));
    }
    return (slice){0};
}

static uint32_t lookup_cmap(slice s, uint32_t c)
{
    switch (u16(s,0)) {
    case 0: return c < 256 ? be(s,6+c,1) : 0;
    case 6: {
        uint32_t k = c-u16(s,6);
        return k < (unsigned)u16(s,8) ? u16(s,10+2*k) : 0;
    }
    case 4: {
        int n = u16(s,6)/2, lo = 0, hi = n;
        if (c > 65535 || s.n < 16+8u*n) return 0;
        while (lo < hi) {
            int i = (lo+hi)/2;
            if (u16(s,14+2*i) < (int)c) lo = i+1;
            else hi = i;
        }
        if (lo == n) return 0;
        size_t p = 16+2*n+2*lo;
        int start = u16(s,p), delta = s16(s,p+2*n), range = u16(s,p+4*n);
        if (start > (int)c) return 0;
        if (!range) return (c+delta)&65535;
        int gid = u16(s,p+4*n+range+2*(c-start));
        return gid ? (gid+delta)&65535 : 0;
    }
    case 12: {
        uint32_t a = 0, b = u32(s,12);
        if (s.n < 16 || b > (s.n-16)/12) return 0;
        while (a < b) {
            uint32_t i = a+(b-a)/2;
            size_t pos = 16+12*(size_t)i;
            if (c < u32(s,pos)) b = i;
            else if (c > u32(s,pos+4)) a = i+1;
            else return u32(s,pos+8)+c-u32(s,pos);
        }
        break;
    }
    }
    return 0;
}

static bool truetype(gh_font *f, slice file)
{
    slice head = table(file,"head"), cmap = table(file,"cmap");
    f->units = u16(head,18);
    f->loc_size = s16(head,50) == 1 ? 4 : 2;
    f->num_glyphs = u16(table(file,"maxp"),4);
    f->metrics = u16(table(file,"hhea"),34);
    f->hmtx = table(file,"hmtx");
    f->loca = table(file,"loca");
    f->glyf = table(file,"glyf");
    if (head.n < 54 || !f->units || !f->num_glyphs ||
        f->loca.n < (size_t)(f->num_glyphs+1)*f->loc_size || !f->glyf.p) return false;
    f->matrix.a = f->matrix.d = 1.0/f->units;
    if (f->cid) return true;
    int best = 0;
    slice chosen = {0};
    for (int i = 0; i < u16(cmap,2) && i < 1024; i++) {
        size_t k = 4+8*i;
        if (k+8 > cmap.n) return false;
        slice s = tail(cmap,u32(cmap,k+4));
        int fmt = u16(s,0);
        int rank = fmt == 12 ? 4 : fmt == 4 ? 3 : fmt == 6 ? 2 : fmt == 0 ? 1 : 0;
        if (!rank) continue;
        if (u16(cmap,k) == 3 || !u16(cmap,k)) rank += 4;
        s = cut(s,0,fmt == 12 ? u32(s,4) : (uint32_t)u16(s,2));
        if (s.n >= 6 && rank > best) { best = rank; chosen = s; }
    }
    for (int i = 0; i < 256; i++) {
        uint32_t gid = lookup_cmap(chosen,unicode_name(f->names[i],i));
        if (!gid) gid = lookup_cmap(chosen,0xf000+i);
        if (gid < (unsigned)f->num_glyphs) f->gids[i] = (uint16_t)gid;
    }
    return true;
}

typedef struct { double x,y; uint8_t flags; bool last; } point;
typedef struct { point *v; int n, cap, remaining; } outline;

static bool simple_glyph(slice g, int contours, outline *o)
{
    size_t pos = 10+2*contours;
    if (!contours) return true;
    if (g.n < pos+2) return false;
    int count = u16(g,pos-2)+1;
    if (count > GLYPH_POINTS-o->n) return false;
    if (o->n+count > o->cap) {
        int cap = 2*(o->n+count);
        point *v = realloc(o->v,sizeof(point)*cap);
        if (!v) return false;
        o->v = v;
        o->cap = cap;
    }
    point *p = o->v+o->n;
    pos += 2+u16(g,pos);
    for (int i = 0; i < count;) {
        if (pos >= g.n) return false;
        uint8_t flags = g.p[pos++];
        if ((flags&8) && pos >= g.n) return false;
        int run = flags&8 ? 1+g.p[pos++] : 1;
        if (run > count-i) return false;
        while (run--) p[i++] = (point){.flags=flags};
    }
    int prev = -1;
    for (int i = 0; i < contours; i++) {
        int end = u16(g,10+2*i);
        if (end <= prev || end >= count) return false;
        p[end].last = true;
        prev = end;
    }
    for (int axis = 0; axis < 2; axis++) {
        double v = 0;
        for (int i = 0; i < count; i++) {
            int flags = p[i].flags>>axis;
            if (flags&2) {
                if (pos == g.n) return false;
                v += (flags&16 ? 1 : -1)*g.p[pos++];
            } else if (!(flags&16)) {
                if (pos+2 > g.n) return false;
                v += s16(g,pos);
                pos += 2;
            }
            if (axis) p[i].y = v;
            else p[i].x = v;
        }
    }
    o->n += count;
    return true;
}

static bool collect(const gh_font *f, int gid, outline *o, int depth)
{
    if (depth >= GLYPH_DEPTH || gid >= f->num_glyphs || --o->remaining < 0) return false;
    int size = f->loc_size, scale = size == 2 ? 2 : 1;
    size_t a = (size_t)be(f->loca,gid*size,size)*scale;
    size_t b = (size_t)be(f->loca,(gid+1)*size,size)*scale;
    if (b < a || b > f->glyf.n) return false;
    if (a == b) return true;
    slice g = cut(f->glyf,a,b-a);
    if (g.n < 10) return false;
    int contours = s16(g,0);
    if (contours >= 0) return simple_glyph(g,contours,o);
    size_t pos = 10;
    int flags, first = o->n;
    do {
        if (pos+4 > g.n) return false;
        flags = u16(g,pos);
        int child = u16(g,pos+2);
        pos += 4;
        int bytes = flags&1 ? 2 : 1;
        int u = be(g,pos,bytes), v = be(g,pos+bytes,bytes);
        pos += bytes*2;
        gh_mat m = gh_mat_identity();
        if (flags&8) { m.a = m.d = s16(g,pos)/16384.; pos += 2; }
        else if (flags&64) {
            m.a = s16(g,pos)/16384.; m.d = s16(g,pos+2)/16384.; pos += 4;
        } else if (flags&128) {
            m.a = s16(g,pos)/16384.; m.b = s16(g,pos+2)/16384.;
            m.c = s16(g,pos+4)/16384.; m.d = s16(g,pos+6)/16384.; pos += 8;
        }
        int start = o->n;
        if (pos > g.n || !collect(f,child,o,depth+1)) return false;
        double dx, dy;
        if (flags&2) {
            dx = bytes == 2 ? (int16_t)u : (int8_t)u;
            dy = bytes == 2 ? (int16_t)v : (int8_t)v;
            if (flags&2048) gh_mat_apply(m,dx,dy,&dx,&dy);
        } else {
            if (u >= start-first || v >= o->n-start) return false;
            point t = o->v[start+v];
            gh_mat_apply(m,t.x,t.y,&dx,&dy);
            dx = o->v[first+u].x-dx;
            dy = o->v[first+u].y-dy;
        }
        m.e = dx; m.f = dy;
        for (int i = start; i < o->n; i++) {
            point *p = o->v+i;
            gh_mat_apply(m,p->x,p->y,&p->x,&p->y);
        }
    } while (flags&32);
    return true;
}

static void draw_contour(point *p, int count, const gh_path_sink *s, void *ctx)
{
    point first = p[0], last = p[count-1];
    int start = 0, end = count;
    if (first.flags&1) start++;
    else if (last.flags&1) { first = last; end--; }
    else { first.x = (first.x+last.x)/2; first.y = (first.y+last.y)/2; }
    s->move_to(ctx,first.x,first.y);
    for (int i = start; i < end; i++) {
        point a = p[i];
        if (a.flags&1) s->line_to(ctx,a.x,a.y);
        else {
            point b = i+1 < end ? p[i+1] : first;
            if (i+1 == end || (b.flags&1)) i++;
            else { b.x = (a.x+b.x)/2; b.y = (a.y+b.y)/2; }
            s->quad_to(ctx,a.x,a.y,b.x,b.y);
        }
    }
    s->close_path(ctx);
}

/* CFF INDEX offsets start at one, relative to the first object. */
static bool read_index(slice *src, index_table *idx)
{
    if (src->n < 2) return false;
    idx->count = u16(*src,0);
    *src = tail(*src,2);
    if (!idx->count) return true;
    int w = idx->width = be(*src,0,1);
    if (w < 1 || w > 4) return false;
    size_t bytes = (size_t)(idx->count+1)*w;
    idx->offsets = cut(*src,1,bytes);
    size_t last = be(idx->offsets,bytes-w,w);
    if (!last || be(idx->offsets,0,w) != 1) return false;
    idx->data = cut(*src,1+bytes,last-1);
    *src = tail(*src,bytes+last);
    return idx->data.p != NULL;
}

static slice item(const index_table *idx, int i)
{
    if (i < 0 || i >= idx->count) return (slice){0};
    int w = idx->width;
    size_t a = be(idx->offsets,i*w,w), b = be(idx->offsets,(i+1)*w,w);
    if (!a || b < a) return (slice){0};
    return cut(idx->data,a-1,b-a);
}

/* DICT and the two charstring formats share the compact integer encodings. */
static bool number(slice s, size_t *pos, int b, bool dict, bool type1, double *value)
{
    size_t p = *pos;
    if (b >= 32 && b <= 246) *value = b-139;
    else if (b >= 247 && b <= 254) {
        if (p >= s.n) return false;
        *value = (b < 251 ? 1 : -1)*(108+((b-247)%4)*256+s.p[p++]);
    } else if (b == 28) { *value = s16(s,p); p += 2; }
    else if (b == 255 || (dict && b == 29)) {
        *value = (int32_t)u32(s,p)/(dict || type1 ? 1. : 65536.);
        p += 4;
    } else if (dict && b == 30) {
        char buf[80];
        size_t n = 0;
        bool done = false;
        while (p < s.n && !done) {
            int byte = s.p[p++];
            for (int j = 4; j >= 0; j -= 4) {
                int digit = (byte>>j)&15;
                if (digit == 15) { done = true; break; }
                if (n > sizeof(buf)-3 || digit == 13) return false;
                buf[n++] = "0123456789.EE?-"[digit];
                if (digit == 12) buf[n++] = '-';
            }
        }
        buf[n] = 0;
        if (!done || !isfinite(*value = strtod(buf,NULL))) return false;
    } else return false;
    *pos = p;
    return p <= s.n;
}

typedef struct {
    size_t charset, encoding, chars, private_off, private_len, subrs;
} offsets;

static bool read_dict(slice s, gh_font *f, offsets *o, bool private)
{
    double a[48];
    int n = 0;
    for (size_t p = 0; p < s.n;) {
        int b = s.p[p++];
        if (b >= 28) {
            if (n == 48 || !number(s,&p,b,true,false,&a[n])) return false;
            n++;
            continue;
        }
        if (b == 12) {
            if (p == s.n) return false;
            b = 1200+s.p[p++];
        }
        if (n && b >= 15 && b <= 19 && (a[0] < 0 || a[0] > FONT_BYTES)) return false;
        if (!private) {
            if (b == 15 && n == 1) o->charset = a[0];
            if (b == 16 && n == 1) o->encoding = a[0];
            if (b == 17 && n == 1) o->chars = a[0];
            if (b == 18 && n == 2) {
                if (a[1] < 0 || a[1] > FONT_BYTES) return false;
                o->private_len = a[0]; o->private_off = a[1];
            }
            if (b == 1207 && n == 6) f->matrix = (gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]};
        } else if (n == 1) {
            if (b == 19) o->subrs = a[0];
            if (b == 20) f->missing = a[0];
            if (b == 21) f->nominal = a[0];
        }
        n = 0;
    }
    return true;
}

static slice sid_name(const gh_font *f, int sid)
{
    static const char *const more[] = {
        "exclamdown","cent","sterling","fraction","yen","florin","section","currency",
        "quotesingle","quotedblleft","guillemotleft","guilsinglleft","guilsinglright","fi","fl",
        "endash","dagger","daggerdbl","periodcentered","paragraph","bullet","quotesinglbase",
        "quotedblbase","quotedblright","guillemotright","ellipsis","perthousand","questiondown",
        "grave","acute","circumflex","tilde","macron","breve","dotaccent","dieresis","ring","cedilla",
        "hungarumlaut","ogonek","caron","emdash","AE","ordfeminine","Lslash","Oslash","OE",
        "ordmasculine","ae","dotlessi","lslash","oslash","oe","germandbls","onesuperior",
        "logicalnot","mu","trademark","Eth","onehalf","plusminus","Thorn","onequarter","divide",
        "brokenbar","degree","thorn","threequarters","twosuperior","registered","minus","eth",
        "multiply","threesuperior","copyright","Aacute","Acircumflex","Adieresis","Agrave","Aring",
        "Atilde","Ccedilla","Eacute","Ecircumflex","Edieresis","Egrave","Iacute","Icircumflex",
        "Idieresis","Igrave","Ntilde","Oacute","Ocircumflex","Odieresis","Ograve","Otilde",
        "Scaron","Uacute","Ucircumflex","Udieresis","Ugrave","Yacute","Ydieresis","Zcaron",
        "aacute","acircumflex","adieresis","agrave","aring","atilde","ccedilla","eacute",
        "ecircumflex","edieresis","egrave","iacute","icircumflex","idieresis","igrave","ntilde",
        "oacute","ocircumflex","odieresis","ograve","otilde","scaron","uacute","ucircumflex",
        "udieresis","ugrave","yacute","ydieresis","zcaron"
    };
    if (!sid) return literal(".notdef");
    if (sid <= 95) return literal(standard_name(sid+31));
    if ((unsigned)(sid-96) < sizeof(more)/sizeof(*more)) return literal(more[sid-96]);
    return item(&f->strings,sid-391);
}

static void assign_glyph(gh_font *f, slice name, int gid)
{
    if (!name.n || name.n > 255) return;
    for (int i = 0; i < 256; i++) {
        if (equal(name,f->names[i])) f->gids[i] = gid;
        if (equal(name,standard_name(i))) f->standard[i] = gid;
    }
}

static bool cff_encoding(gh_font *f, slice s, const uint16_t *sid)
{
    if (!s.n) return false;
    int format = s.p[0]&127, gid = 1;
    if (format > 1 || s.n < 2) return false;
    size_t p = 2;
    for (int i = 0; i < s.p[1]; i++) {
        if (p+1+format > s.n) return false;
        int code = s.p[p++], count = format ? 1+s.p[p++] : 1;
        if (count > 256-code || gid+count > f->num_glyphs) return false;
        while (count--) f->gids[code++] = gid++;
    }
    if (s.p[0]&128) {
        if (p >= s.n) return false;
        int count = s.p[p++];
        while (count--) {
            if (p+3 > s.n) return false;
            int code = s.p[p++], id = u16(s,p);
            p += 2;
            for (int j = 1; j < f->num_glyphs; j++) if (sid[j] == id) f->gids[code] = j;
        }
    }
    return true;
}

static bool cff(gh_font *f, slice file, bool builtin)
{
    if (file.n < 4 || file.p[0] != 1 || file.p[2] < 4) return false;
    slice s = tail(file,file.p[2]);
    index_table names, top;
    offsets o = {0};
    if (!read_index(&s,&names) || !read_index(&s,&top) || !top.count ||
        !read_index(&s,&f->strings) || !read_index(&s,&f->global) ||
        !read_dict(item(&top,0),f,&o,false) || !o.chars) return false;
    if (o.private_len) {
        slice priv = cut(file,o.private_off,o.private_len);
        if (!priv.p || !read_dict(priv,f,&o,true)) return false;
        if (o.subrs) {
            s = tail(file,o.private_off+o.subrs);
            if (!read_index(&s,&f->local)) return false;
        }
    }
    s = tail(file,o.chars);
    if (!read_index(&s,&f->chars) || !f->chars.count) return false;
    f->num_glyphs = f->chars.count;
    uint16_t *sid = calloc(f->num_glyphs,sizeof(*sid));
    if (!sid) return false;
    bool ok = true;
    if (o.charset <= 2) {
        for (int i = 1; i < f->num_glyphs; i++) sid[i] = i;
    } else {
        s = tail(file,o.charset);
        int format = be(s,0,1);
        size_t p = 1;
        for (int i = 1; i < f->num_glyphs;) {
            if (format > 2 || p+2+format > s.n) { ok = false; break; }
            int id = u16(s,p), count = 1+be(s,p+2,format);
            p += 2+format;
            if (count > f->num_glyphs-i || id+count > 65536) { ok = false; break; }
            while (count--) sid[i++] = id++;
        }
    }
    if (ok) {
        for (int i = 1; i < f->num_glyphs; i++) assign_glyph(f,sid_name(f,sid[i]),i);
        if (builtin && o.encoding > 1) ok = cff_encoding(f,tail(file,o.encoding),sid);
    }
    free(sid);
    return ok;
}

/* Type 1 fonts are parsed as data. No PostScript from the font is executed. */
static void decrypt(uint8_t *p, size_t n, uint32_t r)
{
    for (size_t i = 0; i < n; i++) {
        unsigned c = p[i];
        p[i] ^= r>>8;
        r = ((r+c)*52845u+22719u)&65535u;
    }
}

static slice token(slice s, size_t *pos)
{
    size_t p = *pos;
    while (p < s.n) {
        if (s.p[p] == '%') {
            while (p < s.n && s.p[p] != 10 && s.p[p] != 13) p++;
        } else if (s.p[p] <= 32) p++;
        else break;
    }
    size_t a = p;
    if (p < s.n && strchr("[]{}",s.p[p])) p++;
    else while (p < s.n && s.p[p] > 32 && !strchr("[]{}",s.p[p])) p++;
    *pos = p;
    return cut(s,a,p-a);
}

static int num_token(slice t)
{
    if (!t.n || t.n > 9) return -1;
    int v = 0;
    for (size_t i = 0; i < t.n; i++) {
        if (t.p[i] < '0' || t.p[i] > '9') return -1;
        v = v*10+t.p[i]-'0';
    }
    return v;
}

static bool type1(gh_font *f, slice file, gh_obj *stream, bool builtin)
{
    int64_t a = gh_obj_as_int(gh_dict_resolve(f->doc,stream,"Length1"),0);
    int64_t b = gh_obj_as_int(gh_dict_resolve(f->doc,stream,"Length2"),0);
    int64_t c = gh_obj_as_int(gh_dict_resolve(f->doc,stream,"Length3"),0);
    if (a <= 0 || b < 4 || c < 0 || (uint64_t)a > file.n ||
        (uint64_t)b > file.n-a || (uint64_t)c > file.n-a-b) return false;
    slice header = cut(file,0,a), enc[256] = {{0}};
    for (size_t pos = 0; pos < header.n;) {
        slice t = token(header,&pos);
        if (equal(t,"dup") && builtin) {
            int code = num_token(token(header,&pos));
            if (code >= 0 && code <= 255) {
                slice name = token(header,&pos);
                if (name.n && name.p[0] == '/') enc[code] = tail(name,1);
            }
        } else if (equal(t,"/FontMatrix")) {
            double m[6];
            token(header,&pos);
            int i = 0;
            for (; i < 6; i++) {
                slice v = token(header,&pos);
                const uint8_t *next;
                if (!v.n || !gh_read_double(v.p,v.p+v.n,&next,m+i) || !isfinite(m[i])) break;
            }
            if (i == 6) f->matrix = (gh_mat){m[0],m[1],m[2],m[3],m[4],m[5]};
        }
    }
    decrypt(f->data+a,b,55665);
    slice s = cut(file,a,b);
    size_t p = 4;
    int iv = 4, slots = 0;
    while (p < s.n) {
        slice t = token(s,&p);
        if (equal(t,"/lenIV")) {
            slice arg = token(s,&p);
            iv = equal(arg,"-1") ? -1 : num_token(arg);
            if (iv > 256) return false;
        } else if (equal(t,"/Subrs")) {
            f->sub_count = num_token(token(s,&p));
            if (f->subrs || f->sub_count < 0 || f->sub_count > 65535) return false;
            if (f->sub_count && !(f->subrs = calloc(f->sub_count,sizeof(slice)))) return false;
        } else if (equal(t,"/CharStrings")) {
            slots = num_token(token(s,&p));
            if (f->glyphs || slots < 1 || slots > 65535) return false;
            f->glyphs = calloc(slots+1,sizeof(glyph_entry));
            if (!f->glyphs) return false;
            f->num_glyphs = 1;
        } else {
            bool glyph = slots && t.n > 1 && t.p[0] == '/';
            if (!glyph && (!f->subrs || !equal(t,"dup"))) continue;
            size_t q = p;
            int idx = glyph ? f->num_glyphs : num_token(token(s,&q));
            int bytes = num_token(token(s,&q));
            slice rd = token(s,&q);
            if (!equal(rd,"RD") && !equal(rd,"-|")) continue;
            if (bytes < 0 || bytes < iv || q >= s.n || s.p[q] > 32 ||
                (size_t)bytes > s.n-(q+1)) return false;
            p = ++q+bytes;
            if (iv >= 0) decrypt(f->data+a+q,bytes,4330);
            slice program = tail(cut(s,q,bytes),iv < 0 ? 0 : iv);
            if (glyph) {
                if (idx > slots) return false;
                slice name = tail(t,1);
                f->glyphs[idx] = (glyph_entry){name,program};
                assign_glyph(f,name,idx);
                for (int i = 0; i < 256; i++)
                    if (enc[i].n == name.n && !memcmp(name.p,enc[i].p,name.n)) f->gids[i] = idx;
                f->num_glyphs++;
            } else {
                if (idx < 0 || idx >= f->sub_count) return false;
                f->subrs[idx] = program;
            }
        }
    }
    return f->num_glyphs > 1;
}

typedef struct {
    const gh_font *font;
    const gh_path_sink *sink;
    void *ctx;
    double x,y,ox,oy,stack[96],width;
    int n,hints,remaining;
    bool open,drawn,have_width,metrics_only;
} pen;

static void close_contour(pen *p)
{
    if (p->open) p->sink->close_path(p->ctx);
    p->open = false;
}

static void move(pen *p, double dx, double dy)
{
    close_contour(p);
    p->x += dx; p->y += dy;
    p->sink->move_to(p->ctx,p->x,p->y);
    p->open = true;
}

static void line(pen *p, double dx, double dy)
{
    if (!p->open) move(p,0,0);
    p->x += dx; p->y += dy;
    p->sink->line_to(p->ctx,p->x,p->y);
    p->drawn = true;
}

static void curve(pen *p, double a, double b, double c, double d, double e, double f)
{
    if (!p->open) move(p,0,0);
    double x1 = p->x+a, y1 = p->y+b, x2 = x1+c, y2 = y1+d;
    p->x = x2+e; p->y = y2+f;
    p->sink->cubic_to(p->ctx,x1,y1,x2,y2,p->x,p->y);
    p->drawn = true;
}

static void cubic(pen *p, const double *v)
{
    curve(p,v[0],v[1],v[2],v[3],v[4],v[5]);
}

static slice program(const gh_font *f, int id)
{
    if (id < 0 || id >= f->num_glyphs) return (slice){0};
    return f->kind == TYPE1 ? f->glyphs[id].program : item(&f->chars,id);
}

static int charstring(pen *p, slice s, int depth);

static int composite(pen *p, double *a, int depth, double asb)
{
    if (!(a[2] >= 0 && a[2] < 256 && a[3] >= 0 && a[3] < 256)) return GH_ERR_FORMAT;
    double x = p->x-asb+a[0], y = p->oy+a[1];
    close_contour(p);
    for (int i = 0; i < 2; i++) {
        int id = p->font->standard[(int)a[2+i]];
        if (!id) return GH_ERR_FORMAT;
        pen part = {.font=p->font,.sink=p->sink,.ctx=p->ctx,.remaining=p->remaining,
                    .x=i ? x : p->ox,.y=i ? y : p->oy};
        part.ox = part.x; part.oy = part.y;
        int rc = charstring(&part,program(p->font,id),depth+1);
        if (rc < 0) return rc;
        close_contour(&part);
        p->drawn |= part.drawn;
        p->remaining = part.remaining;
    }
    return 1;
}

/* Return 0 for return-from-subroutine, 1 for endchar. Operands and current
 * point are deliberately shared across calls to local and global subrs. */
static int charstring(pen *p, slice s, int depth)
{
    if (depth >= GLYPH_DEPTH || !s.p) return GH_ERR_LIMIT;
    const gh_font *f = p->font;
    bool t1 = f->kind == TYPE1;
    double *a = p->stack;
    for (size_t pos = 0; pos < s.n;) {
        if (--p->remaining < 0) return GH_ERR_LIMIT;
        int op = s.p[pos++], n = p->n;
        if (op >= 32 || op == 28) {
            if (n >= 96 || !number(s,&pos,op,false,t1,&a[n])) return GH_ERR_FORMAT;
            p->n++;
            continue;
        }
        if (op == 12) {
            if (pos >= s.n) return GH_ERR_FORMAT;
            op = 1200+s.p[pos++];
        }
        if (op == 10 || op == 29) {
            if (!n || !(a[n-1] >= -65536 && a[n-1] <= 65535)) return GH_ERR_FORMAT;
            int k = (int)a[--p->n];
            slice sub;
            if (t1) {
                if (k < 0 || k >= f->sub_count) return GH_ERR_FORMAT;
                sub = f->subrs[k];
            } else {
                const index_table *idx = op == 10 ? &f->local : &f->global;
                k += idx->count < 1240 ? 107 : idx->count < 33900 ? 1131 : 32768;
                sub = item(idx,k);
            }
            int rc = charstring(p,sub,depth+1);
            if (rc) return rc;
            continue;
        }
        if (op == 11) return 0;
        if (op == 1212 || (!t1 && (op == 1210 || op == 1211 || op == 1224))) {
            if (n < 2 || (op == 1212 && !a[n-1])) return GH_ERR_FORMAT;
            double x = a[n-2], y = a[n-1];
            a[n-2] = op == 1212 ? x/y : op == 1210 ? x+y : op == 1211 ? x-y : x*y;
            if (!isfinite(a[n-2])) return GH_ERR_FORMAT;
            p->n--;
            continue;
        }
        if (!t1 && !p->have_width) {
            bool stems = op == 1 || op == 3 || op == 18 || op == 19 || op == 20 || op == 23;
            bool width = stems || op == 14 ? n%2 : op == 21 ? n == 3 : (op == 4 || op == 22) && n == 2;
            if (width) {
                p->width = f->nominal+a[0];
                n--;
                memmove(a,a+1,n*sizeof(*a));
            }
            p->have_width = stems || op == 14 || op == 21 || op == 4 || op == 22;
            if (p->metrics_only && p->have_width) return 1;
        }
        if (p->metrics_only && op != 13 && op != 1207) return GH_ERR_FORMAT;
        p->n = 0;
        int i = 0;
        switch (op) {
        case 1: case 3: case 18: case 23: case 19: case 20:
            p->hints += n/2;
            if (op == 19 || op == 20) {
                pos += (p->hints+7)/8;
                if (pos > s.n) return GH_ERR_FORMAT;
            }
            break;
        case 13: case 1207:
            if (n < (op == 13 ? 2 : 4)) return GH_ERR_FORMAT;
            p->x = p->ox+a[0]; p->y = p->oy+(op == 13 ? 0 : a[1]);
            p->width = a[op == 13 ? 1 : 2];
            if (p->metrics_only) return 1;
            break;
        case 4: case 21: case 22:
            if (n < (op == 21 ? 2 : 1)) return GH_ERR_FORMAT;
            move(p,op == 4 ? 0 : a[0],op == 22 ? 0 : a[n-1]);
            break;
        case 5: case 25:
            if (op == 25 && n < 8) return GH_ERR_FORMAT;
            while (i+2 <= n-(op == 25 ? 6 : 0)) {
                line(p,a[i],a[i+1]); i += 2;
            }
            if (op == 25) cubic(p,a+i);
            break;
        case 6: case 7:
            for (; i < n; i++) {
                bool horizontal = (op == 6) != (i%2 != 0);
                line(p,horizontal ? a[i] : 0,horizontal ? 0 : a[i]);
            }
            break;
        case 8: case 24:
            while (i+6 <= n) { cubic(p,a+i); i += 6; }
            if (op == 24 && i+2 == n) line(p,a[i],a[i+1]);
            break;
        case 26: case 27: {
            double extra = n%2 ? a[i++] : 0;
            while (i+4 <= n) {
                if (op == 26) curve(p,extra,a[i],a[i+1],a[i+2],0,a[i+3]);
                else curve(p,a[i],extra,a[i+1],a[i+2],a[i+3],0);
                extra = 0; i += 4;
            }
            break;
        }
        case 30: case 31: {
            bool h = op == 31;
            while (i+4 <= n) {
                double extra = i+5 == n ? a[i+4] : 0;
                if (h) curve(p,a[i],0,a[i+1],a[i+2],extra,a[i+3]);
                else curve(p,0,a[i],a[i+1],a[i+2],a[i+3],extra);
                h = !h; i += 4;
            }
            break;
        }
        case 1234:
            if (n != 7) return GH_ERR_FORMAT;
            curve(p,a[0],0,a[1],a[2],a[3],0);
            curve(p,a[4],0,a[5],-a[2],a[6],0);
            break;
        case 1235:
            if (n != 13) return GH_ERR_FORMAT;
            cubic(p,a); cubic(p,a+6);
            break;
        case 1236:
            if (n != 9) return GH_ERR_FORMAT;
            curve(p,a[0],a[1],a[2],a[3],a[4],0);
            curve(p,a[5],0,a[6],a[7],a[8],-a[1]-a[3]-a[7]);
            break;
        case 1237: {
            if (n != 11) return GH_ERR_FORMAT;
            double x = a[0]+a[2]+a[4]+a[6]+a[8], y = a[1]+a[3]+a[5]+a[7]+a[9];
            bool h = fabs(x) > fabs(y);
            cubic(p,a); curve(p,a[6],a[7],a[8],a[9],h ? a[10] : -x,h ? -y : a[10]);
            break;
        }
        case 1200: case 1201: case 1202: break;
        case 1206:
            if (n < 5) return GH_ERR_FORMAT;
            return composite(p,a+1,depth,a[0]);
        case 1233:
            if (n < 2) return GH_ERR_FORMAT;
            p->x = a[0]; p->y = a[1];
            break;
        case 9: close_contour(p); break;
        case 14:
            if (!t1 && n == 4) return composite(p,a,depth,0);
            close_contour(p);
            return 1;
        default: return GH_ERR_FORMAT;
        }
    }
    return 0;
}

static bool cid_widths(gh_font *f, gh_obj *arr)
{
    if (!gh_array_len(arr)) return true;
    f->cid_width = malloc(65536*sizeof(double));
    if (!f->cid_width) return false;
    for (int i = 0; i < 65536; i++) f->cid_width[i] = f->missing;
    size_t remaining = 262144;
    for (size_t i = 0; i < gh_array_len(arr);) {
        int64_t first = gh_obj_as_int(gh_array_get(f->doc,arr,i++),-1);
        gh_obj *next = gh_array_get(f->doc,arr,i++);
        if (first < 0 || first > 65535 || !next || !remaining--) return false;
        if (next->type == GH_OBJ_ARRAY) {
            size_t count = gh_array_len(next);
            if (count > (size_t)(65536-first) || count > remaining) return false;
            remaining -= count;
            for (size_t j = 0; j < count; j++)
                f->cid_width[first+j] = gh_obj_as_double(gh_array_get(f->doc,next,j),f->missing);
        } else {
            int64_t last = gh_obj_as_int(next,-1);
            double width = gh_obj_as_double(gh_array_get(f->doc,arr,i++),f->missing);
            if (last < first || last > 65535 || (size_t)(last-first+1) > remaining) return false;
            remaining -= last-first+1;
            for (; first <= last; first++) f->cid_width[first] = width;
        }
    }
    return true;
}

gh_font *gh_font_parse(gh_doc *doc, gh_obj *dict)
{
    dict = gh_doc_resolve(doc,dict);
    if (!dict) return NULL;
    gh_font *f = calloc(1,sizeof(*f));
    if (!f) return NULL;
    f->doc = doc;
    f->matrix = (gh_mat){.001,0,0,.001,0,0};
    gh_obj *enc = gh_dict_resolve(doc,dict,"Encoding");
    gh_obj *type = gh_dict_resolve(doc,dict,"Subtype");
    if (gh_obj_is_name(type,"Type0")) {
        /* Only predefined identity CMaps are supported. Reject other CMaps
         * before decompressing or lexing any embedded PostScript. */
        if (!gh_obj_is_name(enc,"Identity-H") && !gh_obj_is_name(enc,"Identity-V")) goto fail;
        dict = gh_array_get(doc,gh_dict_resolve(doc,dict,"DescendantFonts"),0);
        if (!gh_obj_is_name(gh_dict_resolve(doc,dict,"Subtype"),"CIDFontType2")) goto fail;
        f->cid = true;
        gh_obj *map = gh_dict_resolve(doc,dict,"CIDToGIDMap");
        if (map && !gh_obj_is_name(map,"Identity")) {
            if (map->type != GH_OBJ_STREAM ||
                gh_decode_stream(doc,map,131072,&f->cid_map,&f->cid_bytes) || !f->cid_bytes) goto fail;
        }
        f->missing = gh_obj_as_double(gh_dict_resolve(doc,dict,"DW"),1000);
        if (!cid_widths(f,gh_dict_resolve(doc,dict,"W"))) goto fail;
    } else {
        int64_t first = gh_obj_as_int(gh_dict_resolve(doc,dict,"FirstChar"),0);
        if (first < 0 || first > 255) goto fail;
        f->first = (int)first;
        f->widths = gh_dict_resolve(doc,dict,"Widths");
        gh_obj *base = enc && enc->type == GH_OBJ_NAME ? enc : gh_dict_resolve(doc,enc,"BaseEncoding");
        bool win = gh_obj_is_name(base,"WinAnsiEncoding") || gh_obj_is_name(type,"TrueType");
        for (int i = 0; i < 256; i++) f->names[i] = win ? win_name(i) : standard_name(i);
        gh_obj *diff = gh_dict_resolve(doc,enc,"Differences");
        if (gh_array_len(diff) > 4096) goto fail;
        int64_t code = 0;
        for (size_t i = 0; i < gh_array_len(diff); i++) {
            gh_obj *v = gh_array_get(doc,diff,i);
            if (v && v->type == GH_OBJ_INT) code = v->u.i;
            else if (code >= 0 && code < 256) {
                if (!v || v->type != GH_OBJ_NAME || v->u.str.len > 255) goto fail;
                f->names[code++] = gh_obj_as_name(v);
            }
        }
    }
    if (gh_obj_is_name(type,"Type3")) {
        f->kind = TYPE3;
        f->resources = gh_dict_resolve(doc,dict,"Resources");
        f->procs = gh_dict_resolve(doc,dict,"CharProcs");
        gh_obj *m = gh_dict_resolve(doc,dict,"FontMatrix");
        if (gh_array_len(m) == 6) {
            double a[6];
            for (int i = 0; i < 6; i++) a[i] = gh_obj_as_double(gh_array_get(doc,m,i),0);
            f->matrix = (gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]};
        }
        return f;
    }
    gh_obj *desc = gh_dict_resolve(doc,dict,"FontDescriptor");
    if (!f->cid) f->missing = gh_obj_as_double(gh_dict_resolve(doc,desc,"MissingWidth"),0);
    gh_obj *stream = gh_dict_resolve(doc,desc,"FontFile2");
    f->kind = TT;
    if (!stream && !f->cid) {
        stream = gh_dict_resolve(doc,desc,"FontFile3");
        f->kind = CFF;
        if (!stream) { stream = gh_dict_resolve(doc,desc,"FontFile"); f->kind = TYPE1; }
    }
    size_t len;
    if (!stream || stream->type != GH_OBJ_STREAM ||
        gh_decode_stream(doc,stream,FONT_BYTES,&f->data,&len)) goto fail;
    slice file = {f->data,len};
    if (f->kind == TT ? !truetype(f,file) :
        f->kind == CFF ? !cff(f,file,!enc) : !type1(f,file,stream,!enc)) goto fail;
    return f;
fail:
    gh_font_free(f);
    return NULL;
}

void gh_font_free(gh_font *f)
{
    if (!f) return;
    free(f->cid_map); free(f->cid_width);
    free(f->glyphs); free(f->subrs);
    free(f->data); free(f);
}

bool gh_font_is_type3(const gh_font *f) { return f && f->kind == TYPE3; }
gh_mat gh_font_matrix(const gh_font *f) { return f ? f->matrix : gh_mat_identity(); }

static int glyph_id(const gh_font *f, uint32_t code)
{
    if (!f->cid) return code > 255 ? 0 : f->gids[code];
    if (code > 65535) return 0;
    if (!f->cid_map) return (int)code;
    return u16((slice){f->cid_map,f->cid_bytes},code*2);
}

double gh_font_glyph_width(const gh_font *f, uint32_t code)
{
    if (!f) return 0;
    if (f->cid) return f->cid_width && code < 65536 ? f->cid_width[code] : f->missing;
    if (code >= (unsigned)f->first && code-f->first < gh_array_len(f->widths))
        return gh_obj_as_double(gh_array_get(f->doc,f->widths,code-f->first),f->missing);
    if (f->kind == TT && f->metrics) {
        int id = glyph_id(f,code);
        return 1000.*u16(f->hmtx,4*(id < f->metrics ? id : f->metrics-1))/f->units;
    }
    if (f->kind == CFF || f->kind == TYPE1) {
        int id = glyph_id(f,code);
        if (id) {
            pen p = {.font=f,.remaining=GLYPH_OPS,.metrics_only=true,.width=f->missing};
            if (charstring(&p,program(f,id),0) > 0) return p.width;
        }
    }
    return f->missing;
}

int gh_font_trace_glyph(gh_doc *doc, const gh_font *f, uint32_t code,
                        const gh_path_sink *sink, void *ctx)
{
    if (!f || !sink || f->kind == TYPE3) return 0;
    int id = glyph_id(f,code);
    if (id >= f->num_glyphs) return 0;
    if (f->kind == TT) {
        outline o = {.remaining=4096};
        bool valid = collect(f,id,&o,0);
        if (valid) {
            int first = 0;
            for (int i = 0; i < o.n; i++) if (o.v[i].last) {
                draw_contour(o.v+first,i+1-first,sink,ctx);
                first = i+1;
            }
        }
        free(o.v);
        return !valid ? GH_ERR_FORMAT : o.n > 0;
    }
    if (!id && f->kind == TYPE1) return 0;
    pen p = {.font=f,.sink=sink,.ctx=ctx,.remaining=GLYPH_OPS};
    int rc = charstring(&p,program(f,id),0);
    if (rc < 0) return rc;
    close_contour(&p);
    return p.drawn;
}

gh_obj *gh_font_type3_charproc(const gh_font *f, uint32_t code, gh_mat *matrix, gh_obj **res)
{
    if (!gh_font_is_type3(f) || code > 255 || !f->names[code]) return NULL;
    if (matrix) *matrix = f->matrix;
    if (res) *res = f->resources;
    return gh_dict_resolve(f->doc,f->procs,f->names[code]);
}
