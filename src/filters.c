#include "goodhart.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static bool ws(uint8_t c)
{
    return c == 0 || c == 9 || c == 10 || c == 12 || c == 13 || c == 32;
}

static int init(const uint8_t *src, size_t n, uint8_t **out, size_t *len)
{
    if (!out || !len) return GH_ERR;
    *out = NULL;
    *len = 0;
    return !src && n ? GH_ERR_FORMAT : GH_OK;
}

static int append(gh_buf *b, const void *p, size_t n, size_t max)
{
    if (n > max - b->len) return GH_ERR_LIMIT;
    return gh_buf_append(b, p, n);
}

static int finish(gh_buf *b, int err, uint8_t **out, size_t *len)
{
    if (err) gh_buf_free(b);
    else { *out = b->data; *len = b->len; }
    return err;
}

int gh_decode_ascii_hex(const uint8_t *src, size_t n, size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len)) return GH_ERR_FORMAT;
    gh_buf b = {0};
    int hi = -1, err = 0;
    for (size_t i = 0; i < n; ++i) {
        int c = src[i];
        if (ws(c)) continue;
        if (c == '>') break;
        if (c >= '0' && c <= '9') c -= '0';
        else if ((c|32) >= 'a' && (c|32) <= 'f') c = (c|32) - 'a' + 10;
        else { err = GH_ERR_FORMAT; break; }
        if (hi < 0) hi = c;
        else {
            uint8_t v = (hi << 4) | c;
            if ((err = append(&b, &v, 1, max))) break;
            hi = -1;
        }
    }
    if (!err && hi >= 0) {
        uint8_t v = hi << 4;
        err = append(&b, &v, 1, max);
    }
    return finish(&b, err, out, len);
}

int gh_decode_ascii_85(const uint8_t *src, size_t n, size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len)) return GH_ERR_FORMAT;
    gh_buf b = {0};
    uint64_t acc = 0;
    int cnt = 0, err = 0;
    size_t i = 0;
    while (i < n && ws(src[i])) ++i;
    if (n - i >= 2 && src[i] == '<' && src[i+1] == '~') i += 2;
    for (;;) {
        int c = i < n ? src[i++] : -1;
        if (c >= 0 && ws(c)) continue;
        bool end = c == '~' || c < 0;
        if (end) {
            if ((c == '~' && (i == n || src[i] != '>')) || cnt == 1) err = GH_ERR_FORMAT;
            if (err || !cnt) break;
            for (int j = cnt; j < 5; ++j) acc = acc * 85 + 84;
        } else if (c == 'z' && !cnt) cnt = 5;
        else if (c >= '!' && c <= 'u') {
            acc = acc * 85 + c - '!';
            if (++cnt < 5) continue;
        } else { err = GH_ERR_FORMAT; break; }
        if (acc > UINT32_MAX) { err = GH_ERR_FORMAT; break; }
        uint8_t bytes[4] = {acc >> 24, acc >> 16, acc >> 8, acc};
        err = append(&b, bytes, cnt - 1, max);
        if (err || end) break;
        cnt = 0;
        acc = 0;
    }
    return finish(&b, err, out, len);
}

int gh_decode_rle(const uint8_t *src, size_t n, size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len)) return GH_ERR_FORMAT;
    gh_buf b = {0};
    int err = 0;
    for (size_t i = 0; i < n;) {
        unsigned tag = src[i++];
        if (tag == 128) break;
        unsigned run = tag < 128 ? tag + 1 : 257 - tag;
        if (n - i < (tag < 128 ? run : 1)) { err = GH_ERR_FORMAT; break; }
        if (tag < 128) {
            err = append(&b, src + i, run, max);
            i += run;
        } else {
            uint8_t bytes[128];
            memset(bytes, src[i++], run);
            err = append(&b, bytes, run, max);
        }
        if (err) break;
    }
    return finish(&b, err, out, len);
}

typedef struct {
    const uint8_t *data;
    size_t len, i;
    unsigned bits, acc;
} msb;

static int read_bits(msb *s, unsigned n)
{
    while (s->bits < n) {
        if (s->i == s->len) return -1;
        s->acc = (s->acc << 8) | s->data[s->i++];
        s->bits += 8;
    }
    s->bits -= n;
    return (s->acc >> s->bits) & ((1u << n) - 1);
}

int gh_decode_lzw(const uint8_t *src, size_t n, int early, size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len) || (early != 0 && early != 1)) return GH_ERR_FORMAT;
    msb s = {.data=src, .len=n};
    gh_buf b = {0};
    uint16_t prefix[4096];
    uint8_t suffix[4096], stack[4097], first = 0;
    int width = 9, next = 258, prev = -1, err = 0;
    for (;;) {
        int code = read_bits(&s, width);
        if (code == 257) break;
        if (code == 256) { width = 9; next = 258; prev = -1; continue; }
        if (code < 0 || code > next || (code == next && prev < 0)) { err = GH_ERR_FORMAT; break; }
        size_t pos = sizeof(stack);
        int k = code;
        if (code == next) { stack[--pos] = first; k = prev; }
        /* Every prefix points to an earlier code in this dictionary. */
        while (k >= 258) {
            stack[--pos] = suffix[k];
            k = prefix[k];
        }
        first = stack[--pos] = k;
        err = append(&b, stack + pos, sizeof(stack) - pos, max);
        if (err) break;
        if (prev >= 0 && next < 4096) {
            prefix[next] = prev;
            suffix[next++] = first;
            if (width < 12 && next + early == (1 << width)) ++width;
        }
        prev = code;
    }
    return finish(&b, err, out, len);
}

static unsigned sample(const uint8_t *row, size_t i, int bpc)
{
    if (bpc == 16) return row[2*i] * 256 + row[2*i+1];
    return (row[i*bpc/8] >> (8-bpc-i*bpc%8)) & ((1u << bpc)-1);
}

static int paeth(int a, int b, int c)
{
    int da = abs(b-c), db = abs(a-c), dc = abs(a+b-2*c);
    return da <= db && da <= dc ? a : db <= dc ? b : c;
}

int gh_apply_predictor(const uint8_t *src, size_t n, int pred, int colors, int bpc, int cols,
                       size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len)) return GH_ERR_FORMAT;
    if (pred == 1) {
        if (n > max) return GH_ERR_LIMIT;
        if (n && !(*out = malloc(n))) return GH_ERR_OOM;
        if (n) memcpy(*out, src, n);
        *len = n;
        return GH_OK;
    }
    if ((pred != 2 && (pred < 10 || pred > 15)) || colors <= 0 || colors > 32 || cols <= 0 ||
        (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16)) return GH_ERR_FORMAT;
    uint64_t bits = (uint64_t)cols * colors * bpc;
    if (bits > SIZE_MAX - 7) return GH_ERR_LIMIT;
    size_t row = (bits+7)/8, stride = row + (pred != 2), bpp = (colors*bpc + 7)/8;
    if (n % stride) return GH_ERR_FORMAT;
    size_t rows = n / stride;
    if (rows * row > max) return GH_ERR_LIMIT;
    if (!rows) return GH_OK;
    uint8_t *buf = malloc(rows * row);
    if (!buf) return GH_ERR_OOM;
    for (size_t y = 0; y < rows; ++y) {
        const uint8_t *p = src + y*stride;
        uint8_t *d = buf + y*row;
        if (pred == 2) {
            memcpy(d, p, row);
            for (size_t i = colors; i < (size_t)cols * colors; ++i) {
                unsigned value = sample(d, i, bpc) + sample(d, i-colors, bpc);
                if (bpc == 16) { d[2*i] = value >> 8; d[2*i+1] = value; }
                else {
                    unsigned shift = 8 - bpc - i*bpc%8, mask = ((1u << bpc)-1) << shift;
                    size_t k = i*bpc/8;
                    d[k] = (d[k] & ~mask) | ((value << shift) & mask);
                }
            }
            continue;
        }
        unsigned tag = *p++;
        if (tag > 4) { free(buf); return GH_ERR_FORMAT; }
        for (size_t x = 0; x < row; ++x) {
            int a = x >= bpp ? d[x-bpp] : 0, b = y ? *(d+x-row) : 0;
            int c = y && x >= bpp ? *(d+x-row-bpp) : 0;
            d[x] = p[x] + (tag == 1 ? a : tag == 2 ? b : tag == 3 ? (a+b)/2 :
                           tag == 4 ? paeth(a,b,c) : 0);
        }
    }
    *out = buf;
    *len = rows * row;
    return GH_OK;
}

/* T.4 tables in run order: 0..63, multiples of 64, common long makeups. */
static const char *const runs[2] = {
    "00110101 000111 0111 1000 1011 1100 1110 1111 10011 10100 00111 01000 001000 000011 110100 110101 "
    "101010 101011 0100111 0001100 0001000 0010111 0000011 0000100 0101000 0101011 0010011 0100100 "
    "0011000 00000010 00000011 00011010 00011011 00010010 00010011 00010100 00010101 00010110 "
    "00010111 00101000 00101001 00101010 00101011 00101100 00101101 00000100 00000101 00001010 "
    "00001011 01010010 01010011 01010100 01010101 00100100 00100101 01011000 01011001 01011010 "
    "01011011 01001010 01001011 00110010 00110011 00110100 "
    "11011 10010 010111 0110111 00110110 00110111 01100100 01100101 01101000 01100111 "
    "011001100 011001101 011010010 011010011 011010100 011010101 011010110 011010111 "
    "011011000 011011001 011011010 011011011 010011000 010011001 010011010 011000 010011011 ",
    "0000110111 010 11 10 011 0011 0010 00011 000101 000100 0000100 0000101 0000111 00000100 00000111 "
    "000011000 0000010111 0000011000 0000001000 00001100111 00001101000 00001101100 00000110111 "
    "00000101000 00000010111 00000011000 000011001010 000011001011 000011001100 000011001101 "
    "000001101000 000001101001 000001101010 000001101011 000011010010 000011010011 000011010100 "
    "000011010101 000011010110 000011010111 000001101100 000001101101 000011011010 000011011011 "
    "000001010100 000001010101 000001010110 000001010111 000001100100 000001100101 000001010010 "
    "000001010011 000000100100 000000110111 000000111000 000000100111 000000101000 000001011000 "
    "000001011001 000000101011 000000101100 000001011010 000001100110 000001100111 "
    "0000001111 000011001000 000011001001 000001011011 000000110011 000000110100 000000110101 "
    "0000001101100 0000001101101 0000001001010 0000001001011 0000001001100 0000001001101 "
    "0000001110010 0000001110011 0000001110100 0000001110101 0000001110110 0000001110111 "
    "0000001010010 0000001010011 0000001010100 0000001010101 0000001011010 0000001011011 "
    "0000001100100 0000001100101 "
};

typedef struct { int16_t child[2]; } run_node;

static void run_tree(run_node *nodes, int black)
{
    const char *common =
        "00000001000 00000001100 00000001101 000000010010 000000010011 000000010100 "
        "000000010101 000000010110 000000010111 000000011100 000000011101 000000011110 000000011111 ";
    int last = 0, run = 0;
    for (int part = 0; part < 2; ++part) {
        const char *p = part ? common : runs[black];
        while (*p) {
            int node = 0;
            do {
                int bit = *p++ - '0';
                int16_t *child = &nodes[node].child[bit];
                if (*p == ' ') { *child = -1 - run; ++p; break; }
                if (!*child) *child = ++last;
                node = *child;
            } while (*p);
            run += run < 64 ? 1 : 64;
        }
    }
}

static int read_run(msb *s, const run_node *tree, int left)
{
    int total = 0;
    for (;;) {
        int node = 0;
        do {
            int bit = read_bits(s, 1);
            if (bit < 0 || !(node = tree[node].child[bit])) return -1;
        } while (node > 0);
        int run = -1 - node;
        if (run > left - total) return -1;
        total += run;
        if (run < 64) return total;
    }
}

static void ink(uint8_t *row, int a, int b)
{
    while (a < b && (a & 7)) { row[a/8] |= 128 >> (a & 7); ++a; }
    if (b - a >= 8) { memset(row+a/8, 255, (b-a)/8); a = b & ~7; }
    for (; a < b; ++a) row[a/8] |= 128 >> (a & 7);
}

int gh_decode_ccitt_g4(const uint8_t *src, size_t n, int cols, int rows, int black_is_1,
                       size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len) || cols <= 0 || rows < 0) return GH_ERR_FORMAT;
    if (cols > GH_MAX_IMAGE_DIM || rows > GH_MAX_IMAGE_DIM ||
        (uint64_t)cols * rows > GH_MAX_IMAGE_BYTES * 8) return GH_ERR_LIMIT;
    size_t stride = (cols+7)/8;
    if (max > GH_MAX_IMAGE_BYTES) max = GH_MAX_IMAGE_BYTES;
    if (stride > max || (size_t)rows > max/stride) return GH_ERR_LIMIT;
    int *ref = malloc((cols+3) * sizeof(int));
    if (!ref) return GH_ERR_OOM;
    int changes = 0;
    run_node tree[2][256] = {0};
    run_tree(tree[0], 0);
    run_tree(tree[1], 1);
    msb s = {.data=src, .len=n};
    gh_buf b = {0};
    int err = GH_ERR_FORMAT;
    for (int y = 0; !rows || y < rows; ++y) {
        msb probe = s;
        if (read_bits(&probe, 24) == 0x001001) {
            if (!rows && y) err = GH_OK;
            goto done;
        }
        if (y == GH_MAX_IMAGE_DIM || stride > max - b.len) { err = GH_ERR_LIMIT; goto done; }
        if (gh_buf_reserve(&b, b.len+stride)) { err = GH_ERR_OOM; goto done; }
        uint8_t *row = b.data + b.len;
        memset(row, 0, stride);
        ref[changes] = ref[changes+1] = ref[changes+2] = cols;
        int a = -1, color = 0, at = 0;
        while (a < cols) {
            while (ref[at] <= a) ++at;
            int i = at + ((at ^ color) & 1);
            int from = a < 0 ? 0 : a;
            int zeros = 0, bit;
            while ((bit = read_bits(&s, 1)) == 0 && ++zeros < 7) {}
            if (bit <= 0) goto done;
            int next;
            if (zeros == 2) {
                int r1 = read_run(&s, tree[color], cols-from);
                if (r1 < 0) goto done;
                int r2 = read_run(&s, tree[!color], cols-from-r1);
                if (r2 < 0 || !(r1+r2)) goto done;
                next = from + r1 + r2;
                if (color) ink(row, from, from + r1);
                else ink(row, from + r1, next);
            } else {
                if (zeros == 3) next = ref[i+1];
                else {
                    int delta = 0;
                    if (zeros) {
                        if (zeros != 1 && zeros != 4 && zeros != 5) goto done;
                        int sign = read_bits(&s, 1);
                        if (sign < 0) goto done;
                        delta = (sign ? 1 : -1) * (zeros == 1 ? 1 : zeros - 2);
                    }
                    next = ref[i] + delta;
                }
                if (next <= a || next > cols) goto done;
                if (color) ink(row, from, next);
                if (zeros != 3) color ^= 1;
            }
            a = next;
        }
        changes = 0;
        int prev = 0;
        for (int x = 0; x < cols; ++x) {
            int cur = (row[x/8] >> (7-(x&7))) & 1;
            if (prev != cur) ref[changes++] = x;
            prev = cur;
        }
        if (!black_is_1) for (size_t j = 0; j < stride; ++j) row[j] ^= 255;
        b.len += stride;
    }
    err = GH_OK;
done:
    free(ref);
    return finish(&b, err, out, len);
}

/* Baseline sequential JPEG. Each component has a padded plane, so the
 * entropy reader also supports separate single-component scans. */
typedef struct {
    unsigned first[17], count[17], base[17];
    const uint8_t *values;
} jpeg_tree;
typedef struct {
    int id, x, y, q, dc, ac, pred;
    size_t pitch;
    uint8_t *plane;
    bool seen;
} component;
typedef struct {
    int w, h, nc, mx, my, interval;
    bool rgb;
    component c[3];
    jpeg_tree trees[2][4];
    uint16_t quant[4][64];
    double basis[8][8];
} jpeg;
typedef struct {
    const uint8_t *p, *end;
    unsigned byte, bits;
} entropy;

static unsigned big16(const uint8_t *p) { return p[0]*256u+p[1]; }

static int jpg_bit(entropy *s)
{
    if (!s->bits) {
        if (s->p == s->end) return -1;
        s->byte = *s->p++;
        if (s->byte == 255 && (s->p == s->end || *s->p++ != 0)) return -1;
        s->bits = 8;
    }
    return (s->byte >> --s->bits) & 1;
}

static int jpg_symbol(entropy *s, const jpeg_tree *t)
{
    unsigned v = 0;
    for (int i = 1; i <= 16; ++i) {
        int b = jpg_bit(s);
        if (b < 0) break;
        v = 2*v + b;
        if (v - t->first[i] < t->count[i]) return t->values[t->base[i]+v-t->first[i]];
    }
    return -1;
}

static bool jpg_value(entropy *s, int n, int *out)
{
    int v = 0;
    for (int i = 0; i < n; ++i) {
        int bit = jpg_bit(s);
        if (bit < 0) return false;
        v = v*2+bit;
    }
    *out = n && v < (1 << (n-1)) ? v + 1 - (1 << n) : v;
    return true;
}

static uint8_t clip(double v)
{
    return v < 0 ? 0 : v >= 255 ? 255 : (uint8_t)(v+0.5);
}

static bool jpg_block(jpeg *j, component *c, entropy *s, uint8_t *dst)
{
    static const uint8_t zig[64] = {
        0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,
        27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,
        51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63
    };
    int cat = jpg_symbol(s, &j->trees[0][c->dc]), v;
    if (cat < 0 || cat > 11 || !jpg_value(s, cat, &v)) return false;
    c->pred += v;
    if (c->pred < -32768 || c->pred > 32767) return false;
    const uint16_t *q = j->quant[c->q];
    double coeff[64] = {0}, tmp[64];
    coeff[0] = (double)c->pred * q[0];
    bool ac = false;
    for (int k = 1; k < 64;) {
        int code = jpg_symbol(s, &j->trees[1][c->ac]);
        if (!code) break;
        if (code < 0) return false;
        if (code == 240) { k += 16; if (k > 64) return false; continue; }
        k += code >> 4;
        int size = code & 15;
        if (size == 0 || size > 10 || k >= 64 || !jpg_value(s, size, &v)) return false;
        coeff[zig[k]] = (double)v * q[k];
        ++k;
        ac = true;
    }
    if (!ac) {
        uint8_t gray = clip(128 + coeff[0]/8);
        for (int y = 0; y < 8; ++y) memset(dst+y*c->pitch, gray, 8);
        return true;
    }
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            double v0 = 0;
            for (int k = 0; k < 8; ++k) v0 += j->basis[x][k]*coeff[y*8+k];
            tmp[y*8+x] = v0;
        }
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            double v0 = 128;
            for (int k = 0; k < 8; ++k) v0 += j->basis[y][k]*tmp[k*8+x];
            dst[y*c->pitch+x] = clip(v0);
        }
    return true;
}

static int frame(jpeg *j, const uint8_t *p, size_t n, size_t max)
{
    if (j->nc || n < 6 || p[0] != 8 || (p[5] != 1 && p[5] != 3) ||
        n != 6u + p[5]*3u) return GH_ERR_FORMAT;
    j->nc = p[5];
    j->w = big16(p+3);
    j->h = big16(p+1);
    if (!j->w || !j->h) return GH_ERR_FORMAT;
    uint64_t size = (uint64_t)j->w * j->h * j->nc;
    if (size > max || size > GH_MAX_IMAGE_BYTES) return GH_ERR_LIMIT;
    p += 6;
    for (int i = 0; i < j->nc; ++i, p += 3) {
        component *c = &j->c[i];
        c->id = p[0];
        for (int k = 0; k < i; ++k) if (c->id == j->c[k].id) return GH_ERR_FORMAT;
        c->x = p[1] >> 4;
        c->y = p[1] & 15;
        c->q = p[2];
        if (!c->x || c->x > 4 || !c->y || c->y > 4 || c->q > 3) return GH_ERR_FORMAT;
        if (c->x > j->mx) j->mx = c->x;
        if (c->y > j->my) j->my = c->y;
    }
    if (j->c[0].id == 'R' && j->c[1].id == 'G' && j->c[2].id == 'B') j->rgb = true;
    for (int x = 0; x < 8; ++x)
        for (int k = 0; k < 8; ++k)
            j->basis[x][k] = k ? 0.5*cos((2*x+1)*k*3.14159265358979323846/16) : sqrt(0.125);
    return GH_OK;
}

static int scan(jpeg *j, const uint8_t *p, size_t n, entropy *s)
{
    if (!n || !p[0] || p[0] > j->nc || n != 4u + 2u*p[0] ||
        p[n-3] || p[n-2] != 63 || p[n-1]) return GH_ERR_FORMAT;
    int ns = *p++, nx = (j->w+8*j->mx-1)/(8*j->mx), ny = (j->h+8*j->my-1)/(8*j->my);
    component *order[3];
    for (int i = 0; i < ns; ++i, p += 2) {
        int k = 0;
        while (k < j->nc && j->c[k].id != p[0]) ++k;
        if (k == j->nc || j->c[k].seen) return GH_ERR_FORMAT;
        component *c = order[i] = &j->c[k];
        c->dc = p[1] >> 4;
        c->ac = p[1] & 15;
        if (c->dc > 3 || c->ac > 3 || !j->trees[0][c->dc].values ||
            !j->trees[1][c->ac].values || !j->quant[c->q][0]) return GH_ERR_FORMAT;
        c->seen = true;
        c->pitch = nx * 8 * c->x;
        size_t area = c->pitch * ny * 8 * c->y;
        if (area > GH_MAX_IMAGE_BYTES) return GH_ERR_LIMIT;
        if (!(c->plane = malloc(area))) return GH_ERR_OOM;
    }
    if (ns == 1) {
        nx = (j->w * order[0]->x + 8*j->mx - 1)/(8*j->mx);
        ny = (j->h * order[0]->y + 8*j->my - 1)/(8*j->my);
    }
    int seq = 0;
    for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
        if (j->interval && (x || y) && (y*nx+x) % j->interval == 0) {
            s->bits = 0;
            if (s->p == s->end || *s->p++ != 255) return GH_ERR_FORMAT;
            while (s->p < s->end && *s->p == 255) ++s->p;
            if (s->p == s->end || *s->p++ != 0xd0+(seq++ & 7)) return GH_ERR_FORMAT;
            for (int i = 0; i < ns; ++i) order[i]->pred = 0;
        }
        for (int i = 0; i < ns; ++i) {
            component *c = order[i];
            int dx = ns == 1 ? 1 : c->x, dy = ns == 1 ? 1 : c->y;
            for (int a = 0; a < dy; ++a) for (int b = 0; b < dx; ++b) {
                uint8_t *dst = c->plane + (y*dy+a)*8*c->pitch + (x*dx+b)*8;
                if (!jpg_block(j, c, s, dst)) return GH_ERR_FORMAT;
            }
        }
    }
    return GH_OK;
}

static int parse_jpeg(jpeg *j, const uint8_t *p, const uint8_t *end, size_t max)
{
    while (p < end) {
        if (*p++ != 255) return GH_ERR_FORMAT;
        while (p < end && *p == 255) ++p;
        if (p == end) break;
        int marker = *p++;
        if (marker == 0xd9) {
            if (!j->nc) break;
            for (int i = 0; i < j->nc; ++i) if (!j->c[i].seen) return GH_ERR_FORMAT;
            return GH_OK;
        }
        if (end-p < 2) break;
        size_t n = big16(p);
        if (n < 2 || (size_t)(end-p) < n) break;
        const uint8_t *next = p + n;
        p += 2;
        n -= 2;
        if (marker == 0xc0) {
            int err = frame(j, p, n, max);
            if (err) return err;
        } else if (marker == 0xc4) {
            while (p < next) {
                if (next-p < 17) return GH_ERR_FORMAT;
                int kind = *p >> 4, id = *p++ & 15;
                if (kind > 1 || id > 3) return GH_ERR_FORMAT;
                jpeg_tree *t = &j->trees[kind][id];
                unsigned code = 0, num = 0;
                for (int k = 1; k <= 16; ++k) {
                    t->first[k] = code;
                    t->base[k] = num;
                    num += t->count[k] = *p++;
                    code += t->count[k];
                    if (code > (1u << k)) return GH_ERR_FORMAT;
                    code <<= 1;
                }
                if (!num || num > 256 || (size_t)(next-p) < num) return GH_ERR_FORMAT;
                t->values = p;
                p += num;
            }
        } else if (marker == 0xdb) {
            while (p < next) {
                int bytes = (*p >> 4) + 1, id = *p++ & 15;
                if (bytes > 2 || id > 3 || next-p < 64*bytes) return GH_ERR_FORMAT;
                for (int i = 0; i < 64; ++i, p += bytes) {
                    unsigned q = bytes == 1 ? *p : big16(p);
                    if (!q) return GH_ERR_FORMAT;
                    j->quant[id][i] = q;
                }
            }
        } else if (marker == 0xdd) {
            if (n != 2) return GH_ERR_FORMAT;
            j->interval = big16(p);
        } else if (marker == 0xee && n >= 12 && !memcmp(p, "Adobe", 5)) {
            j->rgb = p[11] == 0;
        } else if (marker == 0xda) {
            entropy s = {.p=next, .end=end};
            int err = scan(j, p, n, &s);
            if (err) return err;
            next = s.p;
        } else if (marker != 0xfe && (marker < 0xe0 || marker > 0xef)) break;
        p = next;
    }
    return GH_ERR_FORMAT;
}

/* JPEG chroma samples lie at the center of their sampling cells. Interpolate
 * between centers, replicating edges instead of reading MCU padding. */
static int jpeg_sample(const jpeg *j, const component *c, int x, int y)
{
    if (c->x == j->mx && c->y == j->my) return c->plane[y*c->pitch+x];
    int w = (j->w*c->x+j->mx-1)/j->mx, h = (j->h*c->y+j->my-1)/j->my;
    int u = (2*x+1)*c->x-j->mx, v = (2*y+1)*c->y-j->my;
    if (u < 0) u = 0;
    if (v < 0) v = 0;
    int dx = 2*j->mx, dy = 2*j->my;
    int x0 = u/dx, y0 = v/dy;
    int x1 = x0+1 < w ? x0+1 : x0, y1 = y0+1 < h ? y0+1 : y0;
    int a = u%dx, b = v%dy;
    const uint8_t *p = c->plane+y0*c->pitch, *q = c->plane+y1*c->pitch;
    int top = p[x0]*(dx-a) + p[x1]*a, bottom = q[x0]*(dx-a) + q[x1]*a;
    return (top*(dy-b)+bottom*b+dx*dy/2)/(dx*dy);
}

int gh_decode_jpeg(const uint8_t *src, size_t n, size_t max, uint8_t **out,
                   int *w, int *h, int *comps)
{
    if (!out || !w || !h || !comps) return GH_ERR;
    *out = NULL;
    *w = *h = *comps = 0;
    if (!src || n < 4 || big16(src) != 0xffd8) return GH_ERR_FORMAT;
    jpeg j = {0};
    int err = parse_jpeg(&j, src+2, src+n, max);
    if (!err) {
        uint8_t *dst = *out = malloc((size_t)j.w*j.h*j.nc);
        if (!dst) { err = GH_ERR_OOM; goto done; }
        for (int y = 0; y < j.h; ++y) for (int x = 0; x < j.w; ++x) {
            int v[3] = {0};
            for (int i = 0; i < j.nc; ++i) {
                component *c = &j.c[i];
                v[i] = jpeg_sample(&j,c,x,y);
            }
            if (j.nc == 1 || j.rgb) {
                for (int i = 0; i < j.nc; ++i) *dst++ = v[i];
            } else {
                int u = v[1]-128, r = v[2]-128;
                *dst++ = clip(v[0] + 1.402*r);
                *dst++ = clip(v[0] - 0.344136*u - 0.714136*r);
                *dst++ = clip(v[0] + 1.772*u);
            }
        }
        *w = j.w;
        *h = j.h;
        *comps = j.nc;
    }
done:
    for (int i = 0; i < 3; ++i) free(j.c[i].plane);
    return err;
}

static int parameter(gh_doc *doc, gh_obj *p, const char *key, int def)
{
    int64_t v = gh_obj_as_int(gh_dict_resolve(doc, p, key), def);
    return v < INT_MIN || v > INT_MAX ? INT_MIN : (int)v;
}

int gh_decode_filter_name(const char *name, const uint8_t *src, size_t n,
                          gh_doc *doc, gh_obj *p, size_t max, uint8_t **out, size_t *len)
{
    if (init(src, n, out, len) || !name) return GH_ERR_FORMAT;
    if (*name == '/') ++name;
    if (!strcmp(name, "ASCIIHexDecode") || !strcmp(name, "AHx"))
        return gh_decode_ascii_hex(src, n, max, out, len);
    if (!strcmp(name, "ASCII85Decode") || !strcmp(name, "A85"))
        return gh_decode_ascii_85(src, n, max, out, len);
    if (!strcmp(name, "RunLengthDecode") || !strcmp(name, "RL"))
        return gh_decode_rle(src, n, max, out, len);
    if (!strcmp(name, "DCTDecode") || !strcmp(name, "DCT")) {
        int w, h, nc;
        int err = gh_decode_jpeg(src, n, max, out, &w, &h, &nc);
        if (!err) *len = (size_t)w*h*nc;
        return err;
    }
    if (!strcmp(name, "CCITTFaxDecode") || !strcmp(name, "CCF")) {
        if (parameter(doc, p, "K", 0) >= 0) return GH_ERR_FORMAT;
        int black = gh_obj_as_bool(gh_dict_resolve(doc, p, "BlackIs1"), false);
        return gh_decode_ccitt_g4(src, n, parameter(doc,p,"Columns",1728),
                                  parameter(doc,p,"Rows",0), black, max, out, len);
    }
    bool flate = !strcmp(name, "FlateDecode") || !strcmp(name, "Fl");
    if (!flate && strcmp(name, "LZWDecode") && strcmp(name, "LZW")) return GH_ERR_FORMAT;
    int pred = parameter(doc, p, "Predictor", 1);
    int cols = parameter(doc, p, "Columns", 1), colors = parameter(doc, p, "Colors", 1);
    int bpc = parameter(doc, p, "BitsPerComponent", 8);
    size_t bound = max;
    if (pred >= 10 && pred <= 15 && cols > 0 && colors > 0 && colors <= 32 && bpc > 0 && bpc <= 16) {
        uint64_t row = ((uint64_t)cols*colors*bpc+7)/8;
        size_t extra = max/row;
        bound = max > SIZE_MAX-extra ? SIZE_MAX : max+extra;
    }
    int err = flate ? gh_inflate_parallel_buf(gh_doc_pool(doc), src, n, bound, out, len) :
        gh_decode_lzw(src, n, parameter(doc,p,"EarlyChange",1), bound, out, len);
    if (!err && pred != 1) {
        uint8_t *raw = *out;
        err = gh_apply_predictor(raw, *len, pred, colors, bpc, cols, max, out, len);
        free(raw);
    }
    return err;
}
