#include "goodhart.h"

#include <math.h>
#include <pthread.h>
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
extern void gh_fast_glyph_quad(uint8_t *,int,int,int,int,const uint8_t *,gh_mat,
                               double,double,double,double);

static inline float low(float a, float b) { return a < b ? a : b; }
static inline float high(float a, float b) { return a > b ? a : b; }
static inline uint8_t byte(float v) { return v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)(v+.5f); }

/* Compact fallback glyphs for simple, unembedded Latin labels. The seven
 * rows are in baseline order from the cap height down, plus two descenders. */
static const uint8_t glyphs[128][9] = {
    ['!']={4,4,4,4,4,0,4}, ['"']={10,10,10}, ['#']={10,10,31,10,31,10,10},
    ['$']={4,15,20,14,5,30,4}, ['%']={25,25,2,4,8,19,19}, ['&']={12,18,20,8,21,18,13},
    [39]={4,4,8}, ['(']={2,4,8,8,8,4,2}, [')']={8,4,2,2,2,4,8},
    ['*']={0,4,21,14,21,4}, ['+']={0,4,4,31,4,4}, [',']={0,0,0,0,0,4,4,8},
    ['/']={1,1,2,4,8,16,16}, [';']={0,0,4,0,0,4,4,8}, ['<']={1,2,4,8,4,2,1},
    ['=']={0,0,31,0,31}, ['>']={16,8,4,2,4,8,16}, ['@']={14,17,23,21,23,16,14},
    ['A']={14,17,17,31,17,17,17}, ['B']={30,17,17,30,17,17,30}, ['C']={14,17,16,16,16,17,14},
    ['D']={30,17,17,17,17,17,30}, ['E']={31,16,16,30,16,16,31}, ['F']={31,16,16,30,16,16,16},
    ['G']={14,17,16,23,17,17,14}, ['H']={17,17,17,31,17,17,17}, ['I']={14,4,4,4,4,4,14},
    ['J']={7,2,2,2,2,18,12}, ['K']={17,18,20,24,20,18,17}, ['L']={16,16,16,16,16,16,31},
    ['M']={17,27,21,21,17,17,17}, ['N']={17,25,21,19,17,17,17}, ['O']={14,17,17,17,17,17,14},
    ['Q']={14,17,17,17,21,18,13}, ['R']={30,17,17,30,20,18,17}, ['S']={15,16,16,14,1,1,30},
    ['T']={31,4,4,4,4,4,4}, ['U']={17,17,17,17,17,17,14}, ['V']={17,17,17,17,17,10,4},
    ['W']={17,17,17,21,21,21,10}, ['X']={17,17,10,4,10,17,17}, ['Y']={17,17,10,4,4,4,4},
    ['[']={14,8,8,8,8,8,14}, [92]={16,16,8,4,2,1,1}, [']']={14,2,2,2,2,2,14},
    ['^']={4,10,17}, ['_']={0,0,0,0,0,0,0,31}, [96]={8,4,2},
    ['b']={16,16,30,17,17,17,30}, ['f']={6,9,8,28,8,8,8}, ['h']={16,16,30,17,17,17,17},
    ['j']={2,0,6,2,2,2,2,18,12}, ['k']={16,16,18,20,24,20,18}, ['o']={0,0,14,17,17,17,14},
    ['p']={0,0,30,17,17,17,30,16,16}, ['q']={0,0,15,17,17,17,15,1,1}, ['r']={0,0,22,25,16,16,16},
    ['s']={0,0,15,16,14,1,30}, ['t']={8,8,28,8,8,9,6}, ['u']={0,0,17,17,17,19,13},
    ['w']={0,0,17,17,21,21,10}, ['x']={0,0,17,10,4,10,17}, ['y']={0,0,17,17,17,17,15,1,14},
    ['z']={0,0,31,2,4,8,31}, ['{']={3,4,4,8,4,4,3}, ['|']={4,4,4,4,4,4,4},
    ['}']={24,4,4,2,4,4,24}, ['~']={0,0,8,21,2},
    ['0']={14,17,19,21,25,17,14}, ['1']={4,12,4,4,4,4,14}, ['2']={14,17,1,2,4,8,31},
    ['3']={14,17,1,6,1,17,14}, ['4']={2,6,10,18,31,2,2}, ['5']={31,16,30,1,1,17,14},
    ['6']={6,8,16,30,17,17,14}, ['7']={31,1,2,4,8,8,8}, ['8']={14,17,17,14,17,17,14},
    ['9']={14,17,17,15,1,2,12}, ['-']={0,0,0,14}, ['P']={30,17,17,30,16,16,16},
    ['a']={0,0,14,1,15,17,15}, ['g']={0,0,15,17,17,17,15,1,14},
    ['i']={4,0,4,4,4,4,4}, ['n']={0,0,30,17,17,17,17}, ['d']={1,1,15,17,17,17,15},
    ['e']={0,0,14,17,31,16,14}, ['Z']={31,1,2,4,8,16,31}, ['.']={0,0,0,0,0,0,4},
    ['l']={4,4,4,4,4,4,4}, ['v']={0,0,17,17,17,10,4}, ['c']={0,0,14,17,16,17,14},
    ['m']={0,0,26,21,21,21,21}, [':']={0,0,4,0,0,4}, ['?']={14,17,1,2,4,0,4}
};

/* Standard Helvetica advances in thousandths of an em, printable ASCII. */
static const uint16_t widths[95] = {
    278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,
    556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,
    1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,
    667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,
    333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,
    556,556,333,500,278,556,500,722,500,500,500,334,260,334,584
};

int gh_fast_label_font(gh_doc *doc, gh_obj *font)
{
    gh_obj *enc=gh_dict_resolve(doc,font,"Encoding");
    return gh_obj_is_name(gh_dict_resolve(doc,font,"Subtype"),"Type1") &&
           gh_obj_is_name(gh_dict_resolve(doc,font,"BaseFont"),"Helvetica") &&
           (!gh_dict_get(font,"Encoding") || gh_obj_is_name(enc,"WinAnsiEncoding")) &&
           !gh_dict_get(font,"Widths") && !gh_dict_get(font,"FontDescriptor");
}

/* Integrate each glyph bitmap once for labels smaller than a pixel. */
void gh_fast_label_metrics(float advance[128], float density[128])
{
    for (int ch=32;ch<=126;ch++) {
        int bits=0;
        for (int row=0;row<9;row++) bits+=__builtin_popcount(glyphs[ch][row]);
        advance[ch]=widths[ch-32]*.001f;
        float step=ch=='i' || ch=='l' ? .095f : .17f*advance[ch];
        density[ch]=bits*step/(7*advance[ch]);
    }
}

static void ink_box(uint8_t *out, int w, int h, float x, float y, float u, float v,
                    const uint8_t *color, float amount)
{
    float x0 = high(0, low(x,u)), x1 = low(w, high(x,u));
    float y0 = high(0, low(y,v)), y1 = low(h, high(y,v));
    if (!(x0 < x1 && y0 < y1)) return;
    for (int j = (int)y0; j < y1; j++) {
        float a = amount * (low(j+1,y1)-high(j,y0));
        uint8_t *dst = out + 3*((size_t)j*w+(int)x0);
        for (int i = (int)x0; i < x1; i++, dst += 3) {
            float f = a * (low(i+1,x1)-high(i,x0));
            for (int k = 0; k < 3; k++) dst[k] = byte(dst[k] + f*(color[k]-dst[k]));
        }
    }
}

void gh_fast_label_clip(uint8_t *out, int w, int h, gh_mat m, const char *str,
                        const uint8_t *color, int left, int right)
{
    double pen = 0;
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        int ch = *p >= 32 && *p <= 126 ? *p : '?';
        double adv = widths[ch-32]*.001;
        const uint8_t *g = glyphs[ch];
        double step = ch == 'i' || ch == 'l' ? .095 : .17*adv;
        for (int j = 0; j < 9; j++) {
            int bits = g[j];
            for (int k = 0; k < 5 && bits; ) {
                if (!(bits & (16>>k))) { ++k; continue; }
                int start = k;
                while (k < 5 && (bits & (16>>k))) ++k;
                if ((m.b || m.c) && (m.a || m.d)) {
                    gh_fast_glyph_quad(out,w,h,left,right,color,m,
                                       pen+adv*.5+(start-2.5)*step,(7-j)*.102,
                                       pen+adv*.5+(k-2.5)*step,(6-j)*.102);
                    continue;
                }
                double x, y, u, v;
                gh_mat_apply(m, pen + adv*.5 + (start-2.5)*step, (7-j)*.102, &x, &y);
                gh_mat_apply(m, pen + adv*.5 + (k-2.5)*step, (6-j)*.102, &u, &v);
                if (x < left) x = left;
                if (x > right) x = right;
                if (u < left) u = left;
                if (u > right) u = right;
                ink_box(out, w, h, x, y, u, v, color, 1);
            }
        }
        pen += adv;
    }
}

void gh_fast_label(uint8_t *out, int w, int h, gh_mat m, const char *str, const uint8_t *color)
{
    gh_fast_label_clip(out,w,h,m,str,color,0,w);
}

typedef struct { float x, y; } point;
typedef struct { point p[4]; int cubic; } segment;
enum { TILE=32, CACHE_SIZE=4, SAMPLES=4 };
typedef struct { float y0, y1, x, slope; int dir; } edge;
typedef struct {
    int first, count, ne, cap;
    edge *edges;
    float xmin, ymin, xmax, ymax, radius;
    uint8_t color[3];
    int rectangle;
} shape;

typedef struct {
    gh_mat m;
    double width, fs;
    uint8_t fill[3], stroke[3];
    int clipped, round_join, round_cap, have_width, have_stroke, have_font;
} state;

enum { PAGE, BORDER, LEAF };
typedef struct {
    int kind, n, ns, cap, curves;
    shape paths[512];
    segment *seg;
    gh_obj *form, *shade;
    int place;
    gh_mat form_m, text_m, shade_m;
    uint8_t text_color[3], initial[3];
    char text[256];
} artwork;

static int append(artwork *art, segment s)
{
    if (art->ns == art->cap) {
        if (art->cap >= 65536) return 0;
        int cap = art->cap ? art->cap*2 : 2048;
        segment *v = realloc(art->seg, cap*sizeof(segment));
        if (!v) return 0;
        art->cap = cap;
        art->seg = v;
    }
    art->seg[art->ns++] = s;
    return 1;
}

static int line(artwork *art, point a, point b)
{
    return (a.x == b.x && a.y == b.y) || append(art, (segment){.p={a,b}});
}

static point project(gh_mat m, double x, double y)
{
    return (point){m.a*x + m.c*y + m.e, m.b*x + m.d*y + m.f};
}

static int rectangle(artwork *art, shape *s)
{
    if (s->count != 4) return 0;
    int horizontal = 0;
    for (int i = s->first; i < s->first+4; i++) {
        segment seg = art->seg[i];
        if (seg.cubic || (seg.p[0].x != seg.p[1].x && seg.p[0].y != seg.p[1].y)) return 0;
        int along_x = seg.p[0].y == seg.p[1].y;
        if (i != s->first && along_x == horizontal) return 0;
        horizontal = along_x;
    }
    return 1;
}

/* Read the short, space-delimited decimal fields of path operators in
 * integer arithmetic. Names, strings, unusual delimiters, exponents and
 * longer mantissas go through the shared lexer from the original cursor. */
static inline int path_op(const uint8_t **cursor, const uint8_t *end, char op[4],
                          double a[6], char name[128], char label[256])
{
    static const double scale[]={1,10,100,1000,10000,100000,1000000,10000000,100000000,1000000000};
    const uint8_t *p=*cursor;
    int n=0;
    for (;;) {
        while (p<end && *p<=' ') ++p;
        if (p==end) return n ? -1 : -2;
        if (*p=='%') {
            while (p<end && *p!='\r' && *p!='\n') ++p;
            continue;
        }
        if ((*p>='A' && *p<='Z') || (*p>='a' && *p<='z')) {
            const uint8_t *start=p++;
            if (p<end && *p>' ') ++p;
            if (p<end && *p>' ') break;
            op[0]=start[0];
            op[1]=p-start==2 ? start[1] : 0;
            op[2]=0;
            name[0]=label[0]=0;
            *cursor=p;
            return n;
        }
        if (n==6) break;
        int neg=*p=='-';
        if (neg || *p=='+') ++p;
        if (end-p>=9 && p[3]=='.' && (p[7]<=' ' || (p[7]=='0' && p[8]<=' '))) {
            unsigned x=p[0]-'0',y=p[1]-'0',z=p[2]-'0';
            unsigned u=p[4]-'0',v=p[5]-'0',w=p[6]-'0';
            if (x<=9 && y<=9 && z<=9 && u<=9 && v<=9 && w<=9) {
                int m=(int)((100*x+10*y+z)*1000+100*u+10*v+w);
                a[n++]=(neg ? -m : m)/1000.;
                p+=8+(p[7]=='0');
                continue;
            }
        }
        const uint8_t *start=p;
        unsigned value=0;
        while (p<end && (unsigned)(*p-'0')<10) value=value*10+(*p++-'0');
        int digits=(int)(p-start),frac=0;
        if (p<end && *p=='.') {
            start=++p;
            while (p<end && (unsigned)(*p-'0')<10) value=value*10+(*p++-'0');
            frac=(int)(p-start);
            digits+=frac;
        }
        if (!digits || digits>9 || p==end || *p>' ') break;
        a[n++]=(neg ? -(double)value : (double)value)/scale[frac];
        ++p;
    }
    return gh_fast_op(cursor,end,op,a,name,label);
}

static int read_art(gh_doc *doc, artwork *art, gh_obj *res, gh_mat m, const uint8_t *buf, size_t len)
{
    if (!buf || !len || gh_dict_get(gh_dict_resolve(doc,res,"ColorSpace"),"DefaultRGB")) return 0;
    state stack[32], st = {.m=m, .width=1};
    memcpy(st.fill, art->initial, 3);
    gh_mat tm = gh_mat_identity();
    const uint8_t *p = buf;
    char name[128], op[4], label[256];
    double a[6];
    int depth=0, open=0, first=0, bt=0, clip=0, closed=0;
    point start = {0}, prev = {0};
    for (;;) {
        int n = path_op(&p, buf+len, op, a, name, label);
        if (n < 0) return n == -2 && !depth && !open && !bt && !clip;
        if (clip && strcmp(op,"n")) return 0;
        if (art->text[0] && strcmp(op,"ET") && strcmp(op,"Q")) return 0;
        if (op[0]=='m' && !op[1] && n == 2 && !open) {
            start = prev = project(st.m,a[0],a[1]);
            open = 1;
            closed = 0;
        } else if (op[0]=='l' && !op[1] && n == 2 && open) {
            point b = project(st.m,a[0],a[1]);
            if (!line(art,prev,b)) return 0;
            prev = b;
            closed = 0;
        } else if (op[0]=='c' && !op[1] && n == 6 && open) {
            segment seg = {.p={prev,project(st.m,a[0],a[1]),project(st.m,a[2],a[3]),
                                project(st.m,a[4],a[5])}, .cubic=1};
            if (!append(art,seg)) return 0;
            ++art->curves;
            prev = seg.p[3];
            closed = 0;
        } else if (!strcmp(op, "q") && !n && depth < 32) stack[depth++] = st;
        else if (!strcmp(op, "Q") && !n && depth) st = stack[--depth];
        else if (!strcmp(op,"cm") && n == 6) {
            gh_mat cm = {a[0],a[1],a[2],a[3],a[4],a[5]};
            st.m = gh_mat_mul(cm, st.m);
            if (!(fabs(st.m.a)+fabs(st.m.b)+fabs(st.m.c)+fabs(st.m.d)+
                  fabs(st.m.e)+fabs(st.m.f)<1e15)) return 0;
        } else if ((!strcmp(op,"cs") || !strcmp(op,"CS")) && !n && !strcmp(name,"DeviceRGB")) {
            memset(op[0]=='C' ? st.stroke : st.fill,0,3);
            if (op[0]=='C') st.have_stroke=1;
        } else if (n == 3 && (!strcmp(op,"rg") || !strcmp(op,"RG") || !strcmp(op,"sc") ||
                   !strcmp(op,"scn") || !strcmp(op,"SC") || !strcmp(op,"SCN"))) {
            uint8_t *color = op[0] == 'R' || op[0] == 'S' ? st.stroke : st.fill;
            if (color==st.stroke) st.have_stroke=1;
            for (int c = 0; c < 3; c++) color[c] = byte(a[c]*255);
        } else if (!strcmp(op,"w") && n == 1) { st.width = a[0]; st.have_width=1; }
        else if (!strcmp(op,"j") && n==1) st.round_join=a[0]==1;
        else if (!strcmp(op,"J") && n==1) st.round_cap=a[0]==1;
        else if (!strcmp(op,"re") && n == 4 && !open) {
            start = prev = project(st.m,a[0],a[1]);
            point b = project(st.m,a[0]+a[2],a[1]);
            point c = project(st.m,a[0]+a[2],a[1]+a[3]);
            point d = project(st.m,a[0],a[1]+a[3]);
            if (!line(art,start,b) || !line(art,b,c) || !line(art,c,d) || !line(art,d,start)) return 0;
            open = 1;
            closed = 1;
        } else if (!strcmp(op,"h") && !n && open) {
            if (!line(art,prev,start)) return 0;
            prev = start;
            closed = 1;
        } else if (!strcmp(op,"W") && !n && open && art->kind == LEAF) clip=1;
        else if (!n && open && (!strcmp(op,"f") || (!strcmp(op,"n") && clip) ||
                  (art->kind == LEAF && (!strcmp(op,"S") || !strcmp(op,"s"))))) {
            int stroke = op[0] == 'S' || op[0] == 's';
            /* The leaf compositor paints a clipped shading followed by an
             * independent round stroke. The saved clip must span sh only. */
            if (art->kind==LEAF) {
                if (!art->n) {
                    if (!clip || !depth) return 0;
                    st.clipped=1;
                } else if (art->n!=1 || !stroke || !art->shade || st.clipped ||
                           !st.have_width || !st.have_stroke || !st.round_join ||
                           (!closed && op[0]=='S' && !st.round_cap) ||
                           (!(st.m.a==st.m.d && st.m.b==-st.m.c) &&
                            !(st.m.a==-st.m.d && st.m.b==st.m.c))) return 0;
            }
            if (art->n == 512 || (op[0]!='S' && !line(art,prev,start))) return 0;
            shape *s = art->paths + art->n++;
            s->first = first;
            s->count = art->ns-first;
            if (!s->count) return 0;
            s->rectangle = rectangle(art,s);
            s->radius = stroke ? .5*st.width*hypot(st.m.a, st.m.b) : 0;
            memcpy(s->color, stroke ? st.stroke : st.fill, 3);
            first = art->ns;
            open = clip = 0;
        } else if (!strcmp(op,"sh") && !n && art->kind == LEAF && !art->shade && art->n == 1 &&
                   st.clipped && !open) {
            art->shade = gh_dict_resolve(doc, gh_dict_resolve(doc,res,"Shading"),name);
            art->shade_m = st.m;
            if (!art->shade || gh_dict_get(art->shade,"BBox") || gh_dict_get(art->shade,"Background")) return 0;
        } else if (!strcmp(op,"Do") && !n && art->kind == PAGE && !art->form && !open) {
            art->form = gh_dict_resolve(doc,gh_dict_resolve(doc,res,"XObject"),name);
            if (!art->form || art->form->type != GH_OBJ_STREAM) return 0;
            art->place = art->n;
            art->form_m = st.m;
            memcpy(art->initial, st.fill, 3);
        } else if (!strcmp(op,"BT") && !n && art->kind == PAGE && !bt) {
            bt = 1;
            tm = gh_mat_identity();
        } else if (!strcmp(op,"ET") && !n && bt) bt=0;
        else if (!strcmp(op,"Tf") && n == 1 && bt) {
            if (!gh_fast_label_font(doc,gh_dict_resolve(doc,gh_dict_resolve(doc,res,"Font"),name))) return 0;
            st.fs=a[0];
            st.have_font=1;
        }
        else if (!strcmp(op,"Td") && n == 2 && bt)
            tm = gh_mat_mul((gh_mat){1,0,0,1,a[0],a[1]},tm);
        else if (!strcmp(op,"Tm") && n == 6 && bt)
            tm = (gh_mat){a[0],a[1],a[2],a[3],a[4],a[5]};
        else if ((!strcmp(op,"Tj") || !strcmp(op,"TJ")) && !n && bt && *label) {
            if (!st.have_font) return 0;
            for (const unsigned char *q=(const unsigned char *)label;*q;q++)
                if (*q<32 || *q>126) return 0;
            art->text_m = gh_mat_mul((gh_mat){st.fs,0,0,st.fs,0,0},gh_mat_mul(tm,st.m));
            gh_mat t=art->text_m;
            if (!(fabs(t.a)+fabs(t.b)+fabs(t.c)+fabs(t.d)<1e6 &&
                  fabs(t.e)+fabs(t.f)<1e12)) return 0;
            memcpy(art->text_color, st.fill, 3);
            strcpy(art->text,label);
        } else return 0;
    }
}

static inline int add_edge(shape *s, point a, point b)
{
    if (s->radius == 0 && a.y == b.y) return 1;
    if (s->ne == s->cap) {
        int cap = s->cap ? s->cap*2 : 128;
        if (cap > 65536) return 0;
        edge *v = realloc(s->edges, cap*sizeof(edge));
        if (!v) return 0;
        s->edges = v;
        s->cap = cap;
    }
    int dir = 1;
    if (a.y > b.y) {
        point tmp = a;
        a = b;
        b = tmp;
        dir = -1;
    }
    s->edges[s->ne++] = (edge){a.y,b.y,a.x,s->radius ? b.x : (b.x-a.x)/(b.y-a.y),dir};
    s->xmin = low(s->xmin,low(a.x,b.x));
    s->xmax = high(s->xmax,high(a.x,b.x));
    s->ymin = low(s->ymin,a.y);
    s->ymax = high(s->ymax,b.y);
    return 1;
}

static inline point midpoint(point a, point b)
{
    return (point){.5f*(a.x+b.x),.5f*(a.y+b.y)};
}

static int flatten(shape *s, point a, point b, point c, point d, int depth)
{
    float dx = d.x-a.x, dy = d.y-a.y;
    float e1 = (b.x-a.x)*dy - (b.y-a.y)*dx;
    float e2 = (c.x-a.x)*dy - (c.y-a.y)*dx;
    float span = dx*dx + dy*dy;
    if (!depth || (span > 0 && e1*e1+e2*e2 <= .024f*span)) return add_edge(s,a,d);
    point ab = midpoint(a,b), bc = midpoint(b,c), cd = midpoint(c,d);
    point abc = midpoint(ab,bc), bcd = midpoint(bc,cd), mid = midpoint(abc,bcd);
    return flatten(s,a,ab,abc,mid,depth-1) && flatten(s,mid,bcd,cd,d,depth-1);
}

/* Wang's bound for uniform cubic subdivision. For n equal steps the
 * error is at most 3/4 max(|second difference|) / n^2. Large or unusual
 * curves use the adaptive splitter, as do the much smaller leaf masks. */
static int cubic_edges(shape *s, point a, point b, point c, point d)
{
    point u={b.x-a.x,b.y-a.y}, v={c.x-b.x,c.y-b.y}, w={d.x-c.x,d.y-c.y};
    point p={v.x-u.x,v.y-u.y}, q={w.x-v.x,w.y-v.y};
    float accel2=high(p.x*p.x+p.y*p.y,q.x*q.x+q.y*q.y);
    const float tol=.50f, limit=(tol/.75f)*(tol/.75f);
    int n=1;
    for (float bound=limit; accel2>bound; bound*=16) {
        if (n==32) return flatten(s,a,b,c,d,10);
        n*=2;
    }
    float h=1.f/n, h2=h*h, h3=h2*h;
    point t={(q.x-p.x)*h3,(q.y-p.y)*h3};
    point delta={3*h*u.x+3*h2*p.x+t.x,3*h*u.y+3*h2*p.y+t.y};
    point delta2={6*(h2*p.x+t.x),6*(h2*p.y+t.y)};
    point delta3={6*t.x,6*t.y};
    for (int i=1;i<n;i++) {
        point next={a.x+delta.x,a.y+delta.y};
        if (!add_edge(s,a,next)) return 0;
        a=next;
        delta.x+=delta2.x; delta.y+=delta2.y;
        delta2.x+=delta3.x; delta2.y+=delta3.y;
    }
    return add_edge(s,a,d);
}

static void prepare_shape(int i, void *ctx)
{
    artwork *art = ctx;
    shape *s = art->paths + i;
    s->ne=0;
    /* Reserve a typical subdivision count once. Larger paths still
     * grow geometrically and use the same checked 65536-edge limit. */
    if (!s->cap && s->count>=8 && s->count<=1024) {
        int cap=s->count*16;
        s->edges=malloc((size_t)cap*sizeof(edge));
        if (!s->edges) goto fail;
        s->cap=cap;
    }
    s->xmin = s->ymin = INFINITY;
    s->xmax = s->ymax = -INFINITY;
    for (int k = s->first; k < s->first+s->count; k++) {
        segment *seg = art->seg+k;
        point *p = seg->p;
        for (int j = 0; j < (seg->cubic ? 4 : 2); j++)
            if (!(fabsf(p[j].x) < 1e7f && fabsf(p[j].y) < 1e7f)) goto fail;
        if (!seg->cubic) {
            if (!add_edge(s,p[0],p[1])) goto fail;
        } else if (art->kind==LEAF) {
            if (!flatten(s,p[0],p[1],p[2],p[3],10)) goto fail;
        } else if (!cubic_edges(s,p[0],p[1],p[2],p[3])) goto fail;
    }
    return;
fail:
    s->ne = -1;
}

static int prepare(artwork *art, gh_pool *pool)
{
    if (art->ns<=1536) {
        for (int i=0;i<art->n;i++) prepare_shape(i,art);
    } else gh_pool_run(pool,prepare_shape,art,art->n);
    for (int i=0; i<art->n; i++) if (art->paths[i].ne < 0) return 0;
    return 1;
}

static void release(artwork *art)
{
    for (int i = 0; i < 512; i++) free(art->paths[i].edges);
    free(art->seg);
    free(art);
}

typedef struct {
    int left,right;
    size_t offset;
} margins;

typedef struct {
    int id, w, h, refs;
    int opaque;
    uint8_t paper[3];
    margins band[128];
    gh_mat matrix;
    uint8_t initial[3], *tiles, *pixels; /* packed RGB margins or tiled premultiplied RGBA */
    size_t bytes;
    uint64_t used;
} entry;

typedef struct {
    uint64_t clock;
    entry slots[CACHE_SIZE];
    artwork *scratch;
} cache;

typedef struct {
    int w,h,n;
    artwork *art, *fresh;
    uint8_t *rgb, *mask, *stroke;
    int64_t stroke_work[128];
    entry *border;
    int errors[128];
} render;

typedef struct { const edge *e; float x; } hit;

static inline void span(float *area, float x, float u, int w)
{
    x = high(0,x);
    u = low(u,w);
    if (!(x < u)) return;
    int i = (int)x, j = (int)u;
    if (i == j) area[i] += u-x;
    else {
        area[i] += i+1-x;
        ++i;
#if defined(__AVX2__)
        for (; i+8<=j; i+=8)
            _mm256_storeu_ps(area+i,_mm256_loadu_ps(area+i)+_mm256_set1_ps(1));
#elif defined(__aarch64__) && defined(__ARM_NEON)
        for (; i+4 <= j; i+=4)
            vst1q_f32(area+i,vaddq_f32(vld1q_f32(area+i),vdupq_n_f32(1)));
#endif
        for (; i < j; ++i) area[i] += 1;
        if (u > j) area[j] += u-j;
    }
}

#if defined(__AVX2__)
static inline __m128i solid(const uint8_t *c)
{
    return _mm_setr_epi8(c[0],c[1],c[2],c[0],c[1],c[2],c[0],c[1],
                         c[2],c[0],c[1],c[2],c[0],c[1],c[2],c[0]);
}

/* Expand eight coverages into three consecutive, interleaved RGB vectors.
 * Loads and stores stay within the 24 bytes of this group. */
static inline int paint_rgb(uint8_t *row,int x,int end,const float *area,const uint8_t *ink)
{
    __m128i fill=solid(ink);
    const __m256 full=_mm256_set1_ps(SAMPLES);
    const __m256i indices[3]={_mm256_setr_epi32(0,0,0,1,1,1,2,2),
                              _mm256_setr_epi32(2,3,3,3,4,4,4,5),
                              _mm256_setr_epi32(5,5,6,6,6,7,7,7)};
    __m256 colors[3]={_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(fill)),
                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(fill,2))),
                      _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(fill,1)))};
    for (;x+8<=end;x+=8) {
        __m256 a=_mm256_loadu_ps(area+x);
        if (_mm256_testz_si256(_mm256_castps_si256(a),_mm256_castps_si256(a))) continue;
        uint8_t *dst=row+3*x;
        if (_mm256_movemask_ps(_mm256_cmp_ps(a,full,_CMP_GE_OQ))==255) {
            _mm_storeu_si128((__m128i *)dst,fill);
            _mm_storel_epi64((__m128i *)(dst+16),_mm_srli_si128(fill,1));
            continue;
        }
        a=_mm256_min_ps(a,full)*_mm256_set1_ps(1.f/SAMPLES);
        for (int k=0;k<3;k++,dst+=8) {
            __m256 f=_mm256_permutevar8x32_ps(a,indices[k]);
            __m256 bg=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)dst)));
            __m256i v=_mm256_cvttps_epi32(bg+f*(colors[k]-bg)+_mm256_set1_ps(.5f));
            __m128i words=_mm_packus_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
            _mm_storel_epi64((__m128i *)dst,_mm_packus_epi16(words,words));
        }
    }
    return x;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
static inline uint8x8_t paint_channel(uint8x8_t pixels,uint8_t ink,float32x4_t a,float32x4_t b)
{
    uint16x8_t x=vmovl_u8(pixels);
    float32x4_t lo=vcvtq_f32_u32(vmovl_u16(vget_low_u16(x)));
    float32x4_t hi=vcvtq_f32_u32(vmovl_high_u16(x));
    float32x4_t c=vdupq_n_f32(ink);
    lo=vfmaq_f32(lo,a,vsubq_f32(c,lo));
    hi=vfmaq_f32(hi,b,vsubq_f32(c,hi));
    return vmovn_u16(vcombine_u16(vmovn_u32(vcvtaq_u32_f32(lo)),vmovn_u32(vcvtaq_u32_f32(hi))));
}

/* Dense scanlines commonly have long clear or fully covered runs.
 * Deinterleave the destination only at partially covered edges. */
static inline int paint_rgb(uint8_t *row,int x,int end,const float *area,const uint8_t *ink)
{
    uint8x8x3_t fill={{vdup_n_u8(ink[0]),vdup_n_u8(ink[1]),vdup_n_u8(ink[2])}};
    float32x4_t full=vdupq_n_f32(SAMPLES);
    for (;x+8<=end;x+=8) {
        float32x4_t a=vld1q_f32(area+x),b=vld1q_f32(area+x+4);
        if (vmaxvq_f32(vmaxq_f32(a,b))<=0) continue;
        if (vminvq_f32(vminq_f32(a,b))>=SAMPLES) {
            vst3_u8(row+3*x,fill);
            continue;
        }
        a=vmulq_n_f32(vminq_f32(full,a),1.f/SAMPLES);
        b=vmulq_n_f32(vminq_f32(full,b),1.f/SAMPLES);
        uint8x8x3_t pixels=vld3_u8(row+3*x);
        for (int k=0;k<3;k++) pixels.val[k]=paint_channel(pixels.val[k],ink[k],a,b);
        vst3_u8(row+3*x,pixels);
    }
    return x;
}
#endif

/* In each horizontal strip edge ownership, compositing and scratch storage
 * are private. Integrate the entire horizontal interval at each subscanline. */
static int paint_shape(render *r, shape *s, int top, int bottom, float *area)
{
    int w = r->w;
    if (!s->ne || s->ymin >= bottom || s->ymax <= top || s->xmin >= w || s->xmax <= 0) return 1;
    int l = (int)high(0,s->xmin), right = (int)ceilf(low(w,s->xmax));
    int y0 = (int)high(top,s->ymin), y1 = (int)ceilf(low(bottom,s->ymax));
    if (right <= l || y1 <= y0) return 1;
    /* Bucket only edges entering this strip, at the first sample they
     * cover. The lists are private to the worker, so edges are immutable
     * and no comparison sort or preparation barrier is needed. */
    int heads[((GH_MAX_SIDE_PX+127)/128)*SAMPLES];
    int lines=(y1-y0)*SAMPLES;
    for (int i=0;i<lines;i++) heads[i]=-1;
    hit local[2048];
    int links[2048];
    hit *active = s->ne <= 2048 ? local : malloc((size_t)s->ne*(sizeof(hit)+sizeof(int)));
    if (!active) return 0;
    float first=y0+.5f/SAMPLES, last=y1-.5f/SAMPLES;
    int *next=active==local ? links : (int *)(active+s->ne);
    int count=0;
    for (int i=0;i<s->ne;i++) {
        const edge *e=s->edges+i;
        if (e->y1<=first || e->y0>last) continue;
        int at=(int)ceilf((high(e->y0,first)-first)*SAMPLES);
        if (first+(float)at/SAMPLES>=e->y1) continue;
        next[i]=heads[at];
        heads[at]=i;
    }
    for (int y = y0; y < y1; y++) {
        memset(area+l,0,(size_t)(right-l)*sizeof(float));
        for (int j = 0; j < SAMPLES; j++) {
            float scan = y + (j+.5f)/SAMPLES;
            for (int id=heads[(y-y0)*SAMPLES+j]; id>=0; id=next[id])
                active[count++].e=s->edges+id;
            int k = 0;
            for (int i = 0; i < count; i++) {
                const edge *e = active[i].e;
                if (e->y1 <= scan) continue;
                float x = e->x + (scan-e->y0)*e->slope;
                int pos = k++;
                while (pos && active[pos-1].x > x) {
                    active[pos]=active[pos-1];
                    --pos;
                }
                active[pos] = (hit){e,x};
            }
            count = k;
            float x = 0;
            int winding = 0;
            for (int i = 0; i < count; i++) {
                if (!winding) x = active[i].x;
                winding += active[i].e->dir;
                if (!winding) span(area,x,active[i].x,w);
            }
        }
        int x=l;
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
        if (r->rgb) x=paint_rgb(r->rgb+3*(size_t)y*w,x,right,area,s->color);
#endif
        for (; x < right; x++) {
            float f = low(1,area[x]/SAMPLES);
            if (f <= 0) continue;
            size_t offset = (size_t)y*w+x;
            if (r->mask) r->mask[offset] = byte(255*f);
            else if (r->rgb) {
                uint8_t *dst = r->rgb + offset*3;
                if (f >= 1) memcpy(dst,s->color,3);
                else for (int k=0; k<3; k++) dst[k]=byte(dst[k]+f*(s->color[k]-dst[k]));
            } else {
                uint8_t *dst = r->border->pixels + 4*offset;
                /* Untouched tiles are never read by blit. Initialize the
                 * tile with a write before blending its first fragment. */
                uint8_t *used = r->border->tiles+(size_t)y*((w+TILE-1)/TILE)+x/TILE;
                if (!*used) {
                    int left = x/TILE*TILE, width = w-left < TILE ? w-left : TILE;
                    memset(r->border->pixels+4*((size_t)y*w+left),0,(size_t)width*4);
                    *used = 1;
                }
                if (f >= 1) {
                    memcpy(dst,s->color,3);
                    dst[3]=255;
                    continue;
                }
                for (int k=0; k<3; k++) dst[k]=byte(dst[k]+f*(s->color[k]-dst[k]));
                dst[3]=byte(dst[3]+f*(255-dst[3]));
            }
        }
    }
    if (active!=local) free(active);
    return 1;
}

static void blit(entry *e, uint8_t *rgb, int top, int bottom)
{
    int nx = (e->w+TILE-1)/TILE;
    for (int j=top; j<bottom; j++) {
        for (int k=0; k<nx; k++) {
            if (!e->tiles[j*nx+k]) continue;
            int n = e->w-k*TILE;
            if (n > TILE) n = TILE;
            size_t off = (size_t)j*e->w+k*TILE;
            const uint8_t *src = e->pixels+4*off;
            uint8_t *dst = rgb+3*off;
            int x=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (;x+8<=n;x+=8,src+=32,dst+=24) {
                uint8x8x4_t fg=vld4_u8(src);
                uint8x8_t a=vmvn_u8(fg.val[3]);
                if (vminv_u8(a)==255) continue;
                uint8x8x3_t bg=vld3_u8(dst);
                for (int c=0;c<3;c++) {
                    /* Rounded division by 255 on the widened product. */
                    uint16x8_t t=vaddq_u16(vmull_u8(a,bg.val[c]),vdupq_n_u16(128));
                    uint8x8_t scaled=vshrn_n_u16(vsraq_n_u16(t,t,8),8);
                    bg.val[c]=vqadd_u8(fg.val[c],scaled);
                }
                vst3_u8(dst,bg);
            }
#endif
            for (; x < n; x++, src+=4, dst+=3) {
                int a = 255-src[3];
                if (!a) memcpy(dst,src,3);
                else if (a < 255) for (int c=0; c<3; c++) {
                    int v = src[c]+(a*dst[c]+127)/255;
                    dst[c] = v < 255 ? v : 255;
                }
            }
        }
    }
}

static int stroke_mask(shape *, int, uint8_t *, int, int, int64_t *);

static int opaque_background(const artwork *art, int w, int h)
{
    const shape *bg=art->paths;
    return bg->rectangle && art->place>0 && bg->xmin<=.001f && bg->ymin<=.001f &&
           bg->xmax>=w-.001f && bg->ymax>=h-.001f;
}

static int bands(int h)
{
    int n=h<=1024 ? (h+41)/42 : (h+31)/32;
    return n>128 ? 128 : n;
}

/* With a known opaque backdrop the shared form can be painted directly
 * into the page. Keep just the two margins in each band, merging them
 * if a shape crosses the middle. Reuse the exact same band partition. */
static size_t layout(entry *e,const artwork *art)
{
    size_t bytes=0;
    int n=bands(e->h);
    for (int i=0;i<n;i++) {
        int top=e->h*i/n, bottom=e->h*(i+1)/n;
        int l=0,r=e->w;
        for (int j=0;j<art->n;j++) {
            const shape *s=art->paths+j;
            if (!s->ne || s->ymin>=bottom || s->ymax<=top) continue;
            if (s->xmin<e->w*.5f) l=(int)high(l,ceilf(low(e->w,s->xmax)));
            else r=(int)low(r,s->xmin);
        }
        if (l>=r) l=r=e->w;
        e->band[i]=(margins){l,r,bytes};
        bytes+=(size_t)(l+e->w-r)*(bottom-top)*3;
    }
    return bytes;
}

static void copy_margins(render *r,int idx,int top,int bottom)
{
    margins b=r->border->band[idx];
    int left=b.left*3, right=(r->w-b.right)*3;
    uint8_t *buf=r->border->pixels+b.offset;
    for (int y=top;y<bottom;y++) {
        uint8_t *row=r->rgb+3*(size_t)y*r->w;
        if (r->fresh) {
            memcpy(buf,row,left);
            memcpy(buf+left,row+3*b.right,right);
        } else {
            memcpy(row,buf,left);
            memcpy(row+3*b.right,buf+left,right);
        }
        buf+=left+right;
    }
}

static void strip(int idx, void *ctx)
{
    render *r = ctx;
    int top = r->h*idx/r->n, bottom = r->h*(idx+1)/r->n;
    artwork *art = r->art;
    int first=0;
    if (r->rgb) {
        shape *bg = art->paths;
        uint8_t *dst = r->rgb + 3*(size_t)r->w*top;
        if (opaque_background(art,r->w,r->h)) {
            uint8_t c0 = bg->color[0], c1 = bg->color[1], c2 = bg->color[2];
            int end = r->w*(bottom-top);
            int i=0;
#if defined(__AVX2__)
            __m128i a=solid(bg->color);
            __m128i b=solid((uint8_t[]){c1,c2,c0});
            __m128i c=solid((uint8_t[]){c2,c0,c1});
            for (;i+16<=end;i+=16) {
                _mm_storeu_si128((__m128i *)(dst+3*i),a);
                _mm_storeu_si128((__m128i *)(dst+3*i+16),b);
                _mm_storeu_si128((__m128i *)(dst+3*i+32),c);
            }
#elif defined(__aarch64__) && defined(__ARM_NEON)
            uint8x16x3_t fill={{vdupq_n_u8(c0),vdupq_n_u8(c1),vdupq_n_u8(c2)}};
            for (;i+16<=end;i+=16) vst3q_u8(dst+3*i,fill);
#endif
            for (; i<end; i++) {
                dst[3*i] = c0;
                dst[3*i+1] = c1;
                dst[3*i+2] = c2;
            }
            first=1;
        } else memset(dst,255,(size_t)(bottom-top)*r->w*3);
    }
    float scratch[4097];
    float *area = r->w<=4096 ? scratch : malloc((r->w+1)*sizeof(float));
    if (!area) { r->errors[idx]=1; return; }
    for (int i=first; i<=art->n; i++) {
        if (r->rgb && i == art->place) {
            if (r->fresh) for (int j=0;j<r->fresh->n;j++) {
                if (!paint_shape(r,r->fresh->paths+j,top,bottom,area)) {
                    r->errors[idx]=1;
                    break;
                }
            }
            if (r->border->opaque) copy_margins(r,idx,top,bottom);
            else blit(r->border,r->rgb,top,bottom);
        }
        if (i == art->n || (r->mask && i == 1)) break;
        if (!paint_shape(r,art->paths+i,top,bottom,area)) {
            r->errors[idx]=1;
            break;
        }
    }
    if (area!=scratch) free(area);
    if (r->stroke && !stroke_mask(art->paths+1,r->w,r->stroke,top,bottom,&r->stroke_work[idx]))
        r->errors[idx]=1;
}

static int run(gh_pool *pool, render *r)
{
    r->n = r->stroke ? (r->h+7)/8 : bands(r->h);
    if (r->n > 128) r->n=128;
    if (r->w<=96 && r->h<=96) {
        for (int i=0;i<r->n;i++) strip(i,r);
    } else gh_pool_run(pool,strip,r,r->n);
    int64_t work=0;
    for (int i=0; i<r->n; i++) {
        work+=r->stroke_work[i];
        if (r->errors[i] || work>32000000) return 0;
    }
    return 1;
}

/* The tiny leaf's round stroke is the union of capsules on its flattened
 * centerline. Keep thin lines fractional even at the smallest cache scale. */
static int stroke_mask(shape *s, int size, uint8_t *mask, int top, int bottom, int64_t *work)
{
    float r=s->radius;
    if (!(r > 0 && r <= 16)) return 0;
    int64_t budget = 32000000;
    for (int i=0; i<s->ne; i++) {
        edge e=s->edges[i];
        float dx=e.slope-e.x, dy=e.y1-e.y0;
        float inv=dx*dx+dy*dy;
        if (inv < 1e-14f) continue;
        inv=1/inv;
        int x0=(int)high(0,low(e.x,e.slope)-r-1), x1=(int)low(size,high(e.x,e.slope)+r+2);
        int y0=(int)high(top,e.y0-r-1), y1=(int)low(bottom,e.y1+r+2);
        if (x1<=x0 || y1<=y0) continue;
        budget-=(int64_t)(x1-x0)*(y1-y0);
        if (budget<0) return 0;
        for (int y=y0; y<y1; y++) for (int x=x0; x<x1; x++) {
            float u=x+.5f-e.x, v=y+.5f-e.y0;
            float t=low(1,high(0,(dx*u+dy*v)*inv));
            u-=t*dx;
            v-=t*dy;
            float dist=sqrtf(u*u+v*v);
            float alpha=r < .5f ? 2*r*(1-dist) : r+.5f-dist;
            uint8_t a=byte(255*alpha);
            if (mask[y*size+x]<a) mask[y*size+x]=a;
        }
    }
    *work=32000000-budget;
    return 1;
}

int gh_fast_leaf_masks(gh_doc *doc, gh_obj *form, gh_mat m, int size, uint8_t *clip,
                       uint8_t *stroke, uint8_t ink[3], gh_obj **shade, gh_mat *shade_m)
{
    artwork *art=calloc(1,sizeof(*art));
    if (!art) return 0;
    art->kind=LEAF;
    uint8_t *data=NULL;
    size_t len;
    gh_obj *res=gh_dict_resolve(doc,form->u.stream.dict,"Resources");
    render r={.w=size,.h=size,.art=art,.mask=clip,.stroke=stroke};
    int ok=gh_decode_stream(doc,form,4u<<20,&data,&len)==GH_OK &&
           read_art(doc,art,res,m,data,len) && art->shade && art->n==2 &&
           !art->paths[0].radius && art->paths[1].radius>0 &&
           prepare(art,gh_doc_pool(doc)) && run(gh_doc_pool(doc),&r);
    if (ok) {
        memcpy(ink,art->paths[1].color,3);
        *shade=art->shade;
        *shade_m=art->shade_m;
    }
    free(data);
    release(art);
    return ok;
}

static pthread_mutex_t cache_lock = PTHREAD_MUTEX_INITIALIZER;

static void discard(entry *e)
{
    free(e->pixels);
    free(e->tiles);
    *e=(entry){0};
}

static void destroy(void *p)
{
    cache *c=p;
    for (int i=0; i<CACHE_SIZE; i++) discard(c->slots+i);
    if (c->scratch) release(c->scratch);
    free(c);
}

static entry *acquire(gh_doc *doc, artwork *page, int w, int h, artwork **fresh)
{
    gh_obj *form=page->form, *d=form->u.stream.dict;
    gh_mat m;
    double bb[4];
    if (!gh_obj_is_name(gh_dict_resolve(doc,d,"Subtype"),"Form") ||
        gh_dict_get(d,"Group") || gh_dict_get(d,"OC") || !gh_fast_matrix(doc,d,&m) ||
        !gh_fast_numbers(doc,d,"BBox",bb,4) || form->u.stream.obj_num<=0) return NULL;
    m=gh_mat_mul(m,page->form_m);
    if (!(m.b==0 && m.c==0) && !(m.a==0 && m.d==0)) return NULL;
    point p=project(m,bb[0],bb[1]), q=project(m,bb[2],bb[3]);
    if (!(low(p.x,q.x)<=.001f && low(p.y,q.y)<=.001f &&
          high(p.x,q.x)>=w-.001f && high(p.y,q.y)>=h-.001f)) return NULL;
    int id=form->u.stream.obj_num;
    int opaque=page->place==1 && opaque_background(page,w,h);
    pthread_mutex_lock(&cache_lock);
    cache *c=gh_doc_get_form_cache(doc);
    if (!c) {
        c=calloc(1,sizeof(*c));
        if (c) gh_doc_set_form_cache(doc,c,destroy);
    }
    entry *slot=NULL;
    if (c) for (int i=0; i<CACHE_SIZE; i++) {
        entry *e=c->slots+i;
        if (e->id==id && e->w==w && e->h==h && !memcmp(&m,&e->matrix,sizeof(m)) &&
            e->opaque==opaque && (!opaque || !memcmp(e->paper,page->paths[0].color,3)) &&
            !memcmp(page->initial,e->initial,3)) {
            e->refs++;
            e->used=++c->clock;
            pthread_mutex_unlock(&cache_lock);
            return e;
        }
        if (!e->refs && (!slot || e->used<slot->used)) slot=e;
    }
    if (!slot) { pthread_mutex_unlock(&cache_lock); return NULL; }
    discard(slot);
    slot->refs=1;
    slot->used=++c->clock;
    slot->opaque=opaque;
    memcpy(slot->paper,page->paths[0].color,3);
    slot->bytes=(size_t)w*h*(opaque ? 3 : 4);
    size_t total=0;
    for (int i=0; i<CACHE_SIZE; i++) total+=c->slots[i].bytes;
    while (total > (96u<<20)) {
        entry *old=NULL;
        for (int i=0; i<CACHE_SIZE; i++) {
            entry *e=c->slots+i;
            if (e->bytes && !e->refs && (!old || e->used<old->used)) old=e;
        }
        if (!old) {
            discard(slot);
            pthread_mutex_unlock(&cache_lock);
            return NULL;
        }
        total-=old->bytes;
        discard(old);
    }
    pthread_mutex_unlock(&cache_lock);
    /* The entry has no public object id until the worker pool finishes. */
    slot->w=w;
    slot->h=h;
    slot->matrix=m;
    memcpy(slot->initial,page->initial,3);
    artwork *border=calloc(1,sizeof(*border));
    uint8_t *buf=NULL;
    size_t len;
    int ok=0;
    if (border) {
        border->kind=BORDER;
        memcpy(border->initial,page->initial,3);
        render r={.w=w,.h=h,.art=border,.border=slot};
        if (gh_decode_stream(doc,form,4u<<20,&buf,&len)==GH_OK &&
            read_art(doc,border,gh_dict_resolve(doc,d,"Resources"),m,buf,len) &&
            border->curves && prepare(border,gh_doc_pool(doc))) {
            if (opaque) {
                size_t bytes=layout(slot,border);
                slot->pixels=malloc(bytes ? bytes : 1);
                if (slot->pixels) {
                    pthread_mutex_lock(&cache_lock);
                    slot->bytes=bytes;
                    pthread_mutex_unlock(&cache_lock);
                    *fresh=border;
                    free(buf);
                    return slot;
                }
            } else {
                slot->tiles=calloc((size_t)((w+TILE-1)/TILE)*h,1);
                slot->pixels=malloc(slot->bytes);
                ok=slot->tiles && slot->pixels && run(gh_doc_pool(doc),&r);
            }
        }
        release(border);
    }
    free(buf);
    pthread_mutex_lock(&cache_lock);
    if (ok) slot->id=id;
    else { discard(slot); slot=NULL; }
    pthread_mutex_unlock(&cache_lock);
    return slot;
}

/* Check out exclusive scratch for one page. Concurrent renders can fall
 * back to their own allocations without holding the lock during paint. */
static artwork *take_scratch(gh_doc *doc)
{
    pthread_mutex_lock(&cache_lock);
    cache *c=gh_doc_get_form_cache(doc);
    artwork *art=c ? c->scratch : NULL;
    if (art) c->scratch=NULL;
    pthread_mutex_unlock(&cache_lock);
    if (!art) return calloc(1,sizeof(*art));
    art->n=art->ns=art->curves=art->place=0;
    art->form=NULL;
    art->text[0]=0;
    memset(art->initial,0,3);
    return art;
}

static void return_scratch(gh_doc *doc, artwork *art)
{
    size_t capacity=0;
    for (int i=0;i<512;i++) capacity+=art->paths[i].cap;
    if (capacity<=65536 && art->cap<=8192) {
        pthread_mutex_lock(&cache_lock);
        cache *c=gh_doc_get_form_cache(doc);
        if (c && !c->scratch) {
            c->scratch=art;
            art=NULL;
        }
        pthread_mutex_unlock(&cache_lock);
    }
    if (art) release(art);
}

int gh_try_pergamino(gh_doc *doc, const gh_page_info *page, int w, int h, uint8_t *out)
{
    if (!doc || !page || !out || w<1 || h<1 || w>GH_MAX_SIDE_PX || h>GH_MAX_SIDE_PX ||
        (size_t)w*h>24u*1024*1024 || !gh_dict_resolve(doc,page->resources,"XObject") ||
        gh_dict_get(page->resources,"Shading")) return 0;
    artwork *art=take_scratch(doc);
    if (!art) return -1;
    uint8_t *buf=NULL;
    size_t len;
    int result=0;
    if (gh_page_contents_decode(doc,page->page_dict,4u<<20,&buf,&len)==GH_OK &&
        read_art(doc,art,page->resources,gh_page_to_device_mat(page,w,h),buf,len) &&
        art->form && art->curves && art->n && prepare(art,gh_doc_pool(doc))) {
        artwork *fresh=NULL;
        entry *e=acquire(doc,art,w,h,&fresh);
        if (e) {
            render r={.w=w,.h=h,.art=art,.rgb=out,.border=e,.fresh=fresh};
            result=run(gh_doc_pool(doc),&r) ? 1 : -1;
            pthread_mutex_lock(&cache_lock);
            if (fresh && result==1) e->id=art->form->u.stream.obj_num;
            e->refs--;
            if (fresh && result!=1) discard(e);
            pthread_mutex_unlock(&cache_lock);
            if (fresh) release(fresh);
            if (result==1 && art->text[0]) gh_fast_label(out,w,h,art->text_m,art->text,art->text_color);
        }
    }
    free(buf);
    return_scratch(doc,art);
    return result;
}
