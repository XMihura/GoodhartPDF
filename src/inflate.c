#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "goodhart.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

void gh_pool_release_input(const gh_pool *, const uint8_t *, size_t);

enum { WINDOW = 32768, SLAB = 128 * 1024, ROOT = 10, MAIN = 1 << ROOT };
typedef struct {
    const uint8_t *p;
    uint64_t pos, end;
} bits;

/* One unaligned load covers the longest possible length/distance pair
 * (15 + 5 + 15 + 13 bits), even at bit offset 7. Never read past end. */
static inline uint64_t peek(const bits *b)
{
    size_t i = b->pos >> 3, left = (b->end >> 3) - i;
    uint64_t w = 0;
    if (left >= 8) memcpy(&w, b->p + i, 8);
    else memcpy(&w, b->p + i, left);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    w = __builtin_bswap64(w);
#endif
    return w >> (b->pos & 7);
}

static int take(bits *b, int n)
{
    if (b->end - b->pos < (unsigned)n) return -1;
    int x = peek(b) & ((1u << n) - 1);
    b->pos += n;
    return x;
}

typedef struct {
    uint16_t fast[MAIN];
    uint16_t long_code[144][32];
} huff;
typedef struct { huff lit, dist; uint32_t pair[MAIN]; } trees;
static trees fixed;
static uint8_t reverse[256];
static uint32_t dist_code[30];
static pthread_once_t init_fixed = PTHREAD_ONCE_INIT;

/* In the primary table the low four bits are the code length. Only
 * prefixes longer than ROOT need another lookup. */
static bool build(huff *h, const uint8_t *len, int n, int kind)
{
    unsigned count[16] = {0}, next[16];
    for (int i = 0; i < n; ++i) ++count[len[i]];
    int left = 1;
    unsigned first = 0;
    for (unsigned i = 1; i <= 15; ++i) {
        next[i] = first;
        left = left * 2 - (int)count[i];
        if (left < 0) return false;
        first = (first + count[i]) << 1;
    }
    if (left) {
        /* Only distance trees may be empty. A singleton has length one. */
        if (!kind || (count[0] != (unsigned)n && !(count[1] == 1 && count[0]+1 == (unsigned)n)))
            return false;
        memset(h->fast, 0, sizeof(h->fast));
    }
    for (int i = 0; i < n; ++i) {
        unsigned k = len[i];
        if (!k) continue;
        unsigned v = next[k]++;
        unsigned r = ((reverse[v & 255] << 8) | reverse[v >> 8]) >> (16 - k);
        uint16_t e = (i << 4) | k;
        if (k <= ROOT) {
            for (; r < (kind ? MAIN : 128); r += 1u << k) h->fast[r] = e;
        } else {
            /* Canonical codes longer than ROOT occupy a contiguous suffix
             * of the primary code space. Each such prefix has >=2 leaves. */
            unsigned row = MAIN - (v >> (k - ROOT));
            if (!row || row > 144) return false;
            h->fast[r & (MAIN - 1)] = row << 4;
            for (r >>= ROOT; r < 32; r += 1u << (k - ROOT))
                h->long_code[row - 1][r] = e;
        }
    }
    return true;
}

static inline unsigned lookup(const huff *h, uint64_t w)
{
    unsigned e = h->fast[w & (MAIN - 1)];
    if (!(e & 15) && e) e = h->long_code[(e >> 4) - 1][(w >> ROOT) & 31];
    return e;
}

static const uint16_t lengths[] = {
    3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
};
static const uint8_t extras[] = {
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
};
static const uint16_t distances[] = {
    1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
    1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
};

/* Fold common length/distance pairs into one lookup. Bits 0..4
 * count all consumed bits, 5..8 give the trailing distance field width,
 * 9..23 the base distance, 24..31 the copy length. A zero entry uses
 * the full decoder. Lengths one and two carry literal bytes in bits 8..23. */
static void build_pairs(trees *t)
{
    for (unsigned i = 0; i < MAIN; ++i) {
        unsigned e = t->lit.fast[i], v = e >> 4, k = e & 15;
        uint32_t entry = 0;
        if (k && v < 256) {
            entry = (1u << 24) | (v << 8) | k;
            /* Pair frequent short literals without another table. */
            if (k <= ROOT / 2) {
                unsigned next = t->lit.fast[i >> k];
                if ((next & 15) && (next >> 4) < 256 && k + (next & 15) <= ROOT)
                    entry += (1u << 24) + ((next >> 4) << 16) + (next & 15);
            }
        } else if (k && v > 256 && v <= 285) {
            unsigned x = extras[v - 257];
            unsigned n = lengths[v - 257] + ((i >> k) & ((1u << x) - 1));
            k += x;
            unsigned de = t->dist.fast[i >> k], dc = de >> 4;
            k += de & 15;
            if ((de & 15) && dc < 30 && k <= ROOT && n <= 255)
                entry = (n << 24) | (dist_code[dc] + k);
        }
        t->pair[i] = entry;
    }
}

/* Sum of the Kraft weights for four packed 3-bit code lengths. */
static uint16_t space4[4096];

#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
static uint8_t repeat[16][32], stride16[16];
#endif
static void make_fixed(void)
{
    for (unsigned i = 0; i < 30; ++i) {
        unsigned x = i < 4 ? 0 : (i >> 1) - 1;
        dist_code[i] = ((unsigned)distances[i] << 9) | (x << 5) | x;
    }
    for (unsigned i = 1; i < 256; ++i)
        reverse[i] = (reverse[i >> 1] >> 1) | ((i & 1) << 7);
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
    for (unsigned i = 1; i < 16; ++i) {
        stride16[i] = 16 - 16 % i;
        for (unsigned j = 0; j < 32; ++j) repeat[i][j] = j % i;
    }
#endif
    for (unsigned i = 0; i < 4096; ++i) {
        unsigned sum = 0;
        for (unsigned k = 0; k < 12; k += 3) {
            unsigned n = (i >> k) & 7;
            if (n) sum += 128 >> n;
        }
        space4[i] = sum;
    }
    uint8_t len[288];
    for (int i = 0; i < 288; ++i)
        len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
    build(&fixed.lit, len, 288, 1);
    memset(len, 5, 32);
    build(&fixed.dist, len, 32, 2);
    build_pairs(&fixed);
}

static bool dynamic(bits *b, trees *t)
{
    static const uint8_t perm[] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    int header = take(b, 14);
    if (header < 0) return false;
    int nl = 257 + (header & 31), nd = 1 + ((header >> 5) & 31), nc = 4 + (header >> 10);
    if (nl > 286 || nd > 30 || b->end - b->pos < (unsigned)nc * 3) return false;
    uint8_t cl[19] = {0}, len[318];
    int space = 128;
    uint64_t w = peek(b);
    for (int i = 0; i < nc; ++i, w >>= 3) {
        int n = w & 7;
        cl[perm[i]] = n;
        if (n && (space -= 128 >> n) < 0) return false;
    }
    b->pos += 3 * nc;
    if (space || !build(&t->lit, cl, 19, 0)) return false;
    int n = 0;
    /* A complete code-length tree covers all 128 indices. peek()
     * supplies at least 57 bits away from EOF and zero-pads the last
     * word. A symbol plus its repeat count takes at most 14 bits.
     * Check actual consumption before requesting another word. */
    while (n < nl + nd) {
        w = peek(b);
        unsigned used = 0;
        do {
            unsigned e = t->lit.fast[w & 127];
            w >>= e & 15;
            used += e & 15;
            int v = e >> 4;
            if (v < 16) {
                len[n++] = (uint8_t)v;
                continue;
            }
            if (v == 16 && !n) return false;
            unsigned extra = v == 16 ? 2 : v == 17 ? 3 : 7;
            int reps = (v == 18 ? 11 : 3) + (w & ((1u << extra) - 1));
            if (reps > nl + nd - n) return false;
            memset(len + n, v == 16 ? len[n - 1] : 0, reps);
            n += reps;
            w >>= extra;
            used += extra;
        } while (used <= 57 - 14 && n < nl + nd);
        if ((b->pos += used) > b->end) return false;
    }
    return len[256] && build(&t->lit, len, nl, 1) && build(&t->dist, len + nl, nd, 2);
}

#define MOD 65521u
/* Independent 32-byte sums allow vectorization without an ISA dependency. */
static uint32_t checksum(uint32_t state, const uint8_t *p, size_t n)
{
    unsigned a = state & 65535, b = state >> 16;
    while (n) {
        unsigned m = n < 5536 ? (unsigned)n : 5536;
        n -= m;
#ifdef __AVX2__
        /* Each 32-byte group contributes sum(bytes) to A and its reverse
         * weighted sum to B. Defer horizontal reduction until the modulo.
         * The largest adjacent pair, (32+31)*255, fits signed 16 bits. */
        const __m256i weights = _mm256_setr_epi8(
            32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,
            16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1);
        __m256i sum = _mm256_setzero_si256(), prefix = sum, weighted = sum;
        b += (m & ~31u) * a;
        while (m >= 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)p);
            prefix = _mm256_add_epi32(prefix, sum);
            sum = _mm256_add_epi32(sum, _mm256_sad_epu8(v, _mm256_setzero_si256()));
            __m256i z = _mm256_maddubs_epi16(v, weights);
            weighted = _mm256_add_epi32(weighted, _mm256_madd_epi16(z, _mm256_set1_epi16(1)));
            p += 32;
            m -= 32;
        }
        weighted = _mm256_add_epi32(weighted, _mm256_slli_epi32(prefix, 5));
        uint32_t x[8], y[8];
        memcpy(x, &sum, sizeof(x));
        memcpy(y, &weighted, sizeof(y));
        for (int i = 0; i < 8; ++i) { a += x[i]; b += y[i]; }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        /* 173 groups at most: each column fits 16 bits (173*255).
         * Defer weighting the columns and both horizontal sums until
         * the end of the same overflow-safe chunk as the scalar path. */
        if (m >= 32) {
            uint32x4_t sum = vdupq_n_u32(0), prefix = sum;
            uint16x8_t c0 = vdupq_n_u16(0), c1 = c0, c2 = c0, c3 = c0;
            b += (m & ~31u) * a;
            do {
                uint8x16_t lo = vld1q_u8(p), hi = vld1q_u8(p + 16);
                prefix = vaddq_u32(prefix, sum);
                sum = vpadalq_u16(sum, vpadalq_u8(vpaddlq_u8(lo), hi));
                c0 = vaddw_u8(c0, vget_low_u8(lo));
                c1 = vaddw_high_u8(c1, lo);
                c2 = vaddw_u8(c2, vget_low_u8(hi));
                c3 = vaddw_high_u8(c3, hi);
                p += 32;
                m -= 32;
            } while (m >= 32);
            uint32x4_t weighted = vshlq_n_u32(prefix, 5);
            const uint16x8_t weights = {8,7,6,5,4,3,2,1};
            uint16x8_t cols[] = {c0, c1, c2, c3};
            for (int i = 0; i < 4; ++i) {
                uint16x8_t w = vaddq_u16(weights, vdupq_n_u16(24 - 8*i));
                weighted = vmlal_u16(weighted, vget_low_u16(cols[i]), vget_low_u16(w));
                weighted = vmlal_high_u16(weighted, cols[i], w);
            }
            a += vaddvq_u32(sum);
            b += vaddvq_u32(weighted);
        }
#else
        while (m >= 32) {
            unsigned s = 0, z = 0;
            for (unsigned i = 0; i < 32; ++i) {
                s += p[i];
                z += (32 - i) * p[i];
            }
            b += 32 * a + z;
            a += s;
            p += 32;
            m -= 32;
        }
#endif
        while (m--) { a += *p++; b += a; }
        a %= MOD;
        b %= MOD;
    }
    return (b << 16) | a;
}

static uint32_t combine(uint32_t a, uint32_t b, size_t n)
{
    uint64_t x = (a & 65535) + MOD - 1;
    unsigned y = ((a >> 16) + (b >> 16) + (n % MOD) * x) % MOD;
    return (y << 16) | ((x + (b & 65535)) % MOD);
}

int gh_inflate_zlib_skip_header(const uint8_t *src, size_t n, size_t *hlen)
{
    if (!src || n < 2 || !hlen || (src[0] & 15) != 8 || src[0] > 120 ||
        (src[1] & 32) || (src[0] * 256 + src[1]) % 31) return GH_ERR_FORMAT;
    *hlen = 2;
    return GH_OK;
}

static int begin(const uint8_t *src, size_t n, bits *b)
{
    size_t h;
    if (n < 8 || n > UINT64_MAX / 8 || gh_inflate_zlib_skip_header(src, n, &h))
        return GH_ERR_FORMAT;
    pthread_once(&init_fixed, make_fixed);
    *b = (bits){src+h, 0, (n-h-4)*8};
    return GH_OK;
}

static int finish(bits b, uint32_t sum)
{
    if (b.pos > b.end) return GH_ERR_FORMAT;
    const uint8_t *p = b.p + ((b.pos+7) >> 3);
    uint32_t adler = (uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | p[2]<<8 | p[3];
    return sum == adler ? GH_OK : GH_ERR_FORMAT;
}

typedef struct {
    gh_inflate_parallel_sink_fn sink;
    void *ctx;
    uint64_t total, limit;
    bool unordered;
    uint32_t adler;
    size_t hist;
    uint8_t tail[WINDOW];
} stream;

typedef struct {
    stream *s;                 /* non-NULL for bounded sequential streaming */
    uint8_t *data;
    uint16_t *symbols;         /* speculative chunks use 16-bit output */
    size_t len, cap, need_hist;
    uint64_t max;
    bool count_only;
} output;

static int flush(output *o)
{
    stream *s = o->s;
    if (!o->len) return GH_OK;
    s->adler = checksum(s->adler, o->data, o->len);
    int err = s->sink(o->data, o->len, s->total, s->ctx);
    if (err) return err;
    s->total += o->len;
    size_t keep = s->hist + o->len;
    s->hist = keep > WINDOW ? WINDOW : keep;
    memmove(o->data - s->hist, o->data + o->len - s->hist, s->hist);
    o->len = 0;
    o->max = s->limit - s->total;
    return GH_OK;
}

static int grow(output *o, size_t n)
{
    if (o->s) return flush(o);
    if (o->symbols) return GH_ERR_LIMIT;
    size_t cap = o->cap ? o->cap : 4096;
    while (cap - o->len < n) {
        if (cap > SIZE_MAX / 2) { cap = SIZE_MAX; break; }
        cap *= 2;
    }
    if (cap > o->max) cap = (size_t)o->max;
    uint8_t *p = realloc(o->data, cap);
    if (!p) return GH_ERR_OOM;
    o->data = p;
    o->cap = cap;
    return GH_OK;
}

/* Keep long and overlapping copies outside the unrolled decoder.
 * This path also handles unpadded destinations at the end of a slab. */
static __attribute__((noinline)) void match(uint8_t *p, size_t dist, size_t n)
{
    if (dist >= n) { memcpy(p, p - dist, n); return; }
    if (dist == 1) { memset(p, p[-1], n); return; }
#if defined(__AVX2__) || (defined(__aarch64__) && defined(__ARM_NEON))
    if (dist >= 16) {
        /* The source and destination of each individual copy are disjoint. */
        do {
            memcpy(p, p - dist, 16);
            p += 16;
            n -= 16;
        } while (n >= 16);
        if (n) memcpy(p + n - 16, p + n - 16 - dist, 16);
        return;
    }
    if (n >= 16) {
        /* The load is inside the match's reserved space. A shuffle
         * selects only the already initialized history bytes. */
        unsigned step = stride16[dist];
#ifdef __AVX2__
        __m128i src = _mm_loadu_si128((const __m128i *)(p - dist));
        __m128i block = _mm_shuffle_epi8(src, _mm_loadu_si128((const __m128i *)repeat[dist]));
        while (n > 32) {
            _mm_storeu_si128((__m128i *)p, block);
            p += step;
            n -= step;
        }
        _mm_storeu_si128((__m128i *)p, block);
        if (n > 16) {
            __m128i mask = _mm_loadu_si128((const __m128i *)(repeat[dist] + n - 16));
            _mm_storeu_si128((__m128i *)(p + n - 16), _mm_shuffle_epi8(src, mask));
        }
#else
        uint8x16_t src = vld1q_u8(p - dist);
        uint8x16_t block = vqtbl1q_u8(src, vld1q_u8(repeat[dist]));
        while (n > 32) {
            vst1q_u8(p, block);
            p += step;
            n -= step;
        }
        vst1q_u8(p, block);
        if (n > 16)
            vst1q_u8(p + n - 16, vqtbl1q_u8(src, vld1q_u8(repeat[dist] + n - 16)));
#endif
        return;
    }
#endif
    memcpy(p, p - dist, dist);
    while (dist < n) {
        size_t m = n - dist < dist ? n - dist : dist;
        memcpy(p + dist, p, m);
        dist += m;
    }
}

/* Expand a verified length symbol, returning the combined bit count.
 * This uses the same distance representation as a paired table hit. */
static inline unsigned full_match(const trees *t, uint64_t w, unsigned e,
                                  unsigned *length, uint32_t *entry)
{
    unsigned v = (e >> 4) - 257;
    unsigned k = e & 15, x = extras[v];
    *length = lengths[v] + ((w >> k) & ((1u << x) - 1));
    k += x;
    unsigned de = lookup(&t->dist, w >> k);
    if (!de || (de >> 4) >= 30) return 0;
    *entry = dist_code[de >> 4];
    return k + (de & 15) + (*entry & 31);
}

static inline unsigned match_distance(uint64_t w, uint32_t entry, unsigned bits_used)
{
    unsigned x = (entry >> 5) & 15;
    return ((entry >> 9) & 32767) + ((w >> (bits_used - x)) & ((1u << x) - 1));
}

/* There is a 32 KiB prefix before each speculative output, initialized to
 * distinct markers 256..33023. Copies propagate these markers transitively. */
static inline int compressed(bits *b, output *o, const trees *t, bool spec, bool paired)
{
    size_t pos = o->len;
    for (;;) {
        if (paired) {
            /* Two table hits, up to four literals, per 64-bit refill.
             * A full length/distance lookup may take up to 48 bits. Leave
             * enough for a second table hit or retry at the checked tail.
             * Reserve two full matches, including any unused vector lanes. */
            size_t limit = o->cap < o->max ? o->cap : (size_t)o->max;
            uint64_t reservoir = peek(b);
            unsigned have = 56 - (b->pos & 7);
            size_t in = (b->pos >> 3) + 7;
            const uint8_t *input = b->p;
            const size_t end = b->end >> 3;
            uint16_t *symbols = o->symbols;
            uint8_t *data = o->data;
            const uint32_t *pair = t->pair;
            uint16_t *sp = spec ? symbols + pos : NULL;
            uint16_t *earliest = spec ? symbols - o->need_hist : NULL;
            if (limit - pos < 2*258) goto slow;
            uint16_t *last = spec ? symbols + limit - 2*258 : NULL;
            while (in + 8 <= end && (spec ? sp <= last : pos <= limit - 2*258)) {
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 2
#endif
                for (int j = 0; j < 2; ++j) {
                    uint64_t w = reservoir;
                    uint32_t entry = pair[w & (MAIN - 1)];
                    unsigned n = entry >> 24;
                    unsigned bits_used = entry & 31;
                    reservoir >>= bits_used;
                    have -= bits_used;
                    if (n < 3) {
                        if (!n) {
                            /* Keep the reservoir on a table miss. Retry
                             * EOB, invalid codes and pairs that do not fit
                             * in the checked decoder below. */
                            unsigned e = lookup(&t->lit, w), v = e >> 4;
                            if (!e || v == 256 || v > 285) goto slow;
                            if (v > 256) {
                                bits_used = full_match(t, w, e, &n, &entry);
                                if (!bits_used || bits_used > have - (j ? 0 : ROOT + 13))
                                    goto slow;
                                reservoir >>= bits_used;
                                have -= bits_used;
                                goto copy_match;
                            }
                            reservoir >>= e & 15;
                            have -= e & 15;
                            entry = v << 8;
                            n = 1;
                        }
                        if (spec) {
                            sp[0] = (uint8_t)(entry >> 8);
                            sp[1] = (uint8_t)(entry >> 16);
                        } else {
                            data[pos] = (uint8_t)(entry >> 8);
                            data[pos+1] = (uint8_t)(entry >> 16);
                        }
                    } else {
                        unsigned d;
copy_match:
                        d = match_distance(w, entry, bits_used);
                        if (spec) {
                            if (sp - d < earliest) earliest = sp - d;
                        } else if (d > pos && (!o->s || d - pos > o->s->hist)) return GH_ERR_FORMAT;
                        unsigned width = spec ? 2 : 1;
                        uint8_t *p = spec ? (uint8_t *)sp : data + pos;
                        /* Load first because unused lanes may overlap
                         * the destination even for a disjoint match. */
                        if (__builtin_expect(d >= n && n <= 16, 1)) {
                            uint8_t tmp[32];
                            memcpy(tmp, p - d*width, 16*width);
                            memcpy(p, tmp, 16*width);
#ifdef __AVX2__
                        } else if (d*width < 16 && n <= 16) {
                            __m128i a = _mm_loadu_si128((const __m128i *)(p - d*width));
                            const uint8_t *mask = repeat[d*width];
                            if (spec) {
                                __m256i pattern = _mm256_broadcastsi128_si256(a);
                                __m256i lanes = _mm256_loadu_si256((const __m256i *)mask);
                                _mm256_storeu_si256((__m256i *)p, _mm256_shuffle_epi8(pattern, lanes));
                            } else {
                                __m128i lanes = _mm_loadu_si128((const __m128i *)mask);
                                _mm_storeu_si128((__m128i *)p, _mm_shuffle_epi8(a, lanes));
                            }
#elif defined(__aarch64__) && defined(__ARM_NEON)
                        } else if (d*width < 16 && n <= 16) {
                            const uint8_t *mask = repeat[d*width];
                            uint8x16_t a = vld1q_u8(p - d*width);
                            vst1q_u8(p, vqtbl1q_u8(a, vld1q_u8(mask)));
                            if (spec) vst1q_u8(p+16, vqtbl1q_u8(a, vld1q_u8(mask+16)));
#endif
                        } else if (d >= n && n <= 32) {
                            uint8_t tmp[64];
                            memcpy(tmp, p - d*width, 32*width);
                            memcpy(p, tmp, 32*width);
                        } else match(p, d*width, n*width);
                    }
                    if (spec) sp += n;
                    else pos += n;
                }
                uint64_t word;
                memcpy(&word, input + in, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
                word = __builtin_bswap64(word);
#endif
                reservoir |= word << have;
                in += (63 - have) >> 3;
                have |= 56;
            }
slow:
            if (spec) {
                pos = sp - symbols;
                o->need_hist = symbols - earliest;
            }
            b->pos = in * 8 - have;
        }
        uint64_t w = peek(b);
        unsigned e = lookup(&t->lit, w), v = e >> 4, skip = e & 15;
        unsigned n = 1, d = 0;
        if (v >= 256) {
            if (v == 256) {
                o->len = pos;
                return (b->pos += skip) <= b->end ? GH_OK : GH_ERR_FORMAT;
            }
            if (v > 285) return GH_ERR_FORMAT;
            uint32_t entry;
            skip = full_match(t, w, e, &n, &entry);
            if (!skip) return GH_ERR_FORMAT;
            d = match_distance(w, entry, skip);
            if (d > pos) {
                if (spec) {
                    if (d - pos > o->need_hist) o->need_hist = d - pos;
                } else if (!o->s || d - pos > o->s->hist) return GH_ERR_FORMAT;
            }
        }
        if (!e || (b->pos += skip) > b->end) return GH_ERR_FORMAT;
        if (n > o->max - pos) return GH_ERR_LIMIT;
        if (n > o->cap - pos) {
            o->len = pos;
            int err = grow(o, n);
            if (err) return err;
            pos = o->len;
        }
        if (spec) {
            uint16_t *p = o->symbols + pos;
            if (!d) *p = v;
            else if (d == 1) {
                uint16_t val = p[-1];
                for (unsigned i = 0; i < n; ++i) p[i] = val;
            } else match((uint8_t *)p, d*2, n*2);
        } else if (!o->count_only) {
            if (d) match(o->data + pos, d, n);
            else o->data[pos] = v;
        }
        pos += n;
    }
}

static int stored(bits *b, output *o)
{
    b->pos = (b->pos + 7) & ~UINT64_C(7);
    int n = take(b, 16), neg = take(b, 16);
    if (n < 0 || (n ^ neg) != 65535 || (unsigned)n * 8 > b->end - b->pos)
        return GH_ERR_FORMAT;
    if ((unsigned)n > o->max - o->len) return GH_ERR_LIMIT;
    if (!n) return GH_OK;
    if ((unsigned)n > o->cap - o->len) {
        int err = grow(o, n);
        if (err) return err;
    }
    const uint8_t *p = b->p + (b->pos >> 3);
    if (o->symbols) {
        for (int i = 0; i < n; ++i) o->symbols[o->len + i] = p[i];
    } else if (!o->count_only) memcpy(o->data + o->len, p, n);
    b->pos += n * 8;
    o->len += n;
    return GH_OK;
}

static int decode(bits *b, output *o, uint64_t target, bool *final)
{
    trees t;
    *final = false;
    do {
        int header = take(b, 3);
        if (header < 0 || (header >> 1) == 3) return GH_ERR_FORMAT;
        int err;
        if (header < 2) err = stored(b, o);
        else {
            if (header >= 4 && !dynamic(b, &t)) return GH_ERR_FORMAT;
            /* Skip the extra build for short inputs and count-only passes. */
            bool paired = o->symbols || (!o->count_only && b->end - b->pos >= 8192);
            if (header >= 4 && paired) build_pairs(&t);
            const trees *table = header >= 4 ? &t : &fixed;
            if (o->symbols) err = compressed(b, o, table, true, true);
            else err = compressed(b, o, table, false, paired);
        }
        if (err) return err;
        *final = header & 1;
    } while (!*final && b->pos < target);
    if (!*final && b->pos == b->end) return GH_ERR_FORMAT;
    return GH_OK;
}

static int exact(bits *b, stream *s, uint64_t target, bool *final)
{
    uint8_t *mem = malloc(SLAB + WINDOW);
    if (!mem) return GH_ERR_OOM;
    output o = {.s=s, .max=s->limit - s->total, .data=mem+WINDOW, .cap=SLAB};
    memcpy(o.data - s->hist, s->tail + WINDOW - s->hist, s->hist);
    int err = decode(b, &o, target, final);
    if (!err) err = flush(&o);
    if (!err) memcpy(s->tail + WINDOW - s->hist, o.data - s->hist, s->hist);
    free(mem);
    return err;
}

typedef struct { gh_inflate_sink_fn fn; void *arg; } sequential_sink;
static int send_seq(const uint8_t *p, size_t n, uint64_t offset, void *ctx)
{
    (void)offset;
    sequential_sink *sink = ctx;
    return sink->fn(p, n, sink->arg);
}

int gh_inflate_stream_cb(const uint8_t *src, size_t n, size_t max_out,
                         gh_inflate_sink_fn sink, void *ctx, size_t *total)
{
    if (total) *total = 0;
    bits b;
    if (!sink || begin(src, n, &b)) return GH_ERR_FORMAT;
    sequential_sink cb = {sink, ctx};
    stream s = {.adler=1, .sink=send_seq, .ctx=&cb, .limit=max_out};
    bool final;
    int err = exact(&b, &s, b.end, &final);
    if (!err) err = finish(b, s.adler);
    if (total) *total = (size_t)s.total;
    return err;
}

/* An extremely compressible stream may exceed a large caller budget. Count
 * tokens before allocating large buffers in that case. */
static int preflight(bits b, size_t max, size_t *size)
{
    *size = 0;
    if (max < 8 * 1024 * 1024 || b.end / 8 < max / 1032 || b.end / 8 > max / 32)
        return GH_OK;
    output o = {.max=max, .cap=max, .count_only=true};
    bool final;
    /* Only pay for a full count pass if the initial blocks also look
     * highly compressible. The actual decoder enforces max independently. */
    int err = decode(&b, &o, 8192 * 8, &final);
    if (!err && !final && o.len >= 32 * (b.pos >> 3))
        err = decode(&b, &o, b.end, &final);
    if (!err && final) *size = o.len;
    return err;
}

int gh_inflate_buf(const uint8_t *src, size_t n, size_t max,
                   uint8_t **result, size_t *len)
{
    if (!result || !len) return GH_ERR;
    *result = NULL;
    *len = 0;
    bits b;
    if (begin(src, n, &b)) return GH_ERR_FORMAT;
    size_t size;
    int err = preflight(b, max, &size);
    if (err) return err;
    output o = {.max=max, .cap=size};
    if (size && !(o.data = malloc(size))) return GH_ERR_OOM;
    bool final;
    err = decode(&b, &o, b.end, &final);
    if (!err) err = finish(b, checksum(1, o.data, o.len));
    if (err) { free(o.data); return err; }
    *result = o.data;
    *len = o.len;
    return GH_OK;
}

/* A search result is a hint, never a synchronization point by itself.
 * Acceptance requires an independently decoded preceding end-of-block at
 * exactly the same bit position (or the same aligned stored payload). */
typedef struct {
    bits b;
    uint64_t grid, start, stop;
    size_t cap, len, need_hist;
    uint16_t *mem;
    uint8_t *out;
    stream *map;
    uint64_t offset;
    uint8_t prior[256 + WINDOW];
    bool final;
    int err, state;
    uint32_t sum;
} chunk;

static bool stored_header(bits b)
{
    b.pos = (b.pos + 10) & ~UINT64_C(7);
    if (b.pos > b.end || b.end - b.pos < 32) return false;
    unsigned v = peek(&b);
    unsigned n = v & 65535;
    return (n ^ (v >> 16)) == 65535 && b.end - b.pos >= 32 + n * 8;
}

/* Most bit positions cannot begin a dynamic tree. Its 4..19 code
 * lengths must fill the complete 7-bit code space. Test this property
 * before building tables or walking the run-length encoded header. */
static inline bool possible_tree(bits b)
{
    unsigned nc = 4 + ((peek(&b) >> 13) & 15);
    b.pos += 17;
    uint64_t w = peek(&b) & ((UINT64_C(1) << (3 * nc)) - 1);
    return space4[w & 4095] + space4[(w >> 12) & 4095] +
           space4[(w >> 24) & 4095] + space4[(w >> 36) & 4095] +
           space4[w >> 48] == 128;
}

static void locate(int index, void *ctx)
{
    chunk *c = (chunk *)ctx + index;
    bits b = c->b;
    trees t;
    uint64_t stop = c->stop;
    if (stop - c->grid > 65536 * 8) stop = c->grid + 65536 * 8;
    c->start = UINT64_MAX;
    /* Test 48 possible bit alignments at a time for a non-final dynamic
     * header with 29/30 distance codes and >=12 code-length codes. This
     * is only a hint. A general search follows on a miss, and the ordered
     * pass always verifies the guessed boundary against an actual EOB. */
    if (b.end - c->grid >= 80) {
        uint64_t first = c->grid & ~UINT64_C(7);
        for (uint64_t pos = first; pos < stop && b.end - pos >= 80; pos += 48) {
            bits scan = b;
            scan.pos = pos;
            uint64_t w;
            memcpy(&w, b.p + (pos >> 3), 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            w = __builtin_bswap64(w);
#endif
            uint64_t mask = ~(w | (w >> 1) | (w >> 9)) & (w >> 2) &
                            (w >> 10) & (w >> 11) & (w >> 12) & (w >> 16);
            /* The high bit tested is 16 positions past the candidate. */
            if (pos < c->grid) mask &= UINT64_MAX << (c->grid - pos);
            while (mask) {
                scan.pos = pos + __builtin_ctzll(mask);
                if (scan.pos >= stop) break;
                if (possible_tree(scan)) {
                    bits probe = scan;
                    probe.pos += 3;
                    if (dynamic(&probe, &t)) {
                        c->start = scan.pos;
                        return;
                    }
                }
                mask &= mask - 1;
            }
        }
    }
    for (b.pos = c->grid; b.pos < stop && b.end - b.pos >= 32; ++b.pos) {
        unsigned type = peek(&b) & 6;
        if (type == 4) {
            if (!possible_tree(b)) continue;
            bits probe = b;
            probe.pos += 3;
            if (!dynamic(&probe, &t)) continue;
        } else {
            if (type != 0 || !stored_header(b)) continue;
            /* A random LEN/NLEN pair alone gives too many false hits. */
            bits after = b;
            after.pos = (b.pos + 10) & ~UINT64_C(7);
            after.pos += 32 + 8 * (peek(&after) & 65535);
            if (peek(&b) & 1) {
                if (after.pos != after.end) continue;
            } else {
                if (after.end - after.pos < 3) continue;
                unsigned next = peek(&after) & 6;
                if (next == 4) {
                    after.pos += 3;
                    if (!dynamic(&after, &t)) continue;
                } else if (next != 0 || !stored_header(after)) continue;
            }
        }
        c->start = b.pos;
        break;
    }
}

static void speculate(int index, void *ctx)
{
    chunk *c = (chunk *)ctx + index;
    c->out = NULL;
    c->err = GH_ERR_FORMAT;
    if (c->start == UINT64_MAX) return;
    if (!c->mem) {
        c->mem = malloc((c->cap + WINDOW) * sizeof(uint16_t));
        if (!c->mem) { c->err = GH_ERR_OOM; return; }
        for (int i = 0; i < WINDOW; ++i) c->mem[i] = i + 256;
        for (unsigned j = 0; j < 256; ++j) c->prior[j] = (uint8_t)j;
    }
    output o = {.max=c->cap, .cap=c->cap, .symbols=c->mem+WINDOW};
    c->b.pos = c->start;
    c->err = decode(&c->b, &o, c->stop, &c->final);
    c->len = o.len;
    c->need_hist = o.need_hist;
}

static bool joins(bits b, const chunk *c)
{
    if (c->err || c->start > b.pos) return false;
    if (b.pos == c->start) return true;
    if (b.end - b.pos < 3 || (b.pos+10)/8 != (c->start+10)/8) return false;
    bits guess = b;
    guess.pos = c->start;
    return (peek(&b) & 6) == 0 && (peek(&b) & 7) == (peek(&guess) & 7);
}

/* Literal codes map to themselves. Grouping eight independent lookups
 * in a word reduces store pressure when long-lived markers are common. */
static inline void unpack(uint8_t *dst, const uint16_t *p, const uint8_t *prior)
{
    uint64_t word = 0;
    for (unsigned k = 0; k < 8; ++k)
        word |= (uint64_t)prior[p[k]] << (8*k);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    memcpy(dst, &word, 8);
}

static inline void pack_symbols(const chunk *c, uint8_t *out, const uint16_t *p, size_t n)
{
    /* Forward packing is safe: each write stays behind all unread symbols. */
    size_t i = 0;
#ifdef __AVX2__
    /* A group without history markers only needs narrowing. */
    for (; n - i >= 64; i += 64) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(p + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(p + i + 16));
        __m256i d = _mm256_loadu_si256((const __m256i *)(p + i + 32));
        __m256i e = _mm256_loadu_si256((const __m256i *)(p + i + 48));
        __m256i v = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(d, e));
        if (_mm256_testz_si256(v, _mm256_set1_epi16(-256))) {
            a = _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8);
            d = _mm256_permute4x64_epi64(_mm256_packus_epi16(d, e), 0xd8);
            _mm256_storeu_si256((__m256i *)(out + i), a);
            _mm256_storeu_si256((__m256i *)(out + i + 32), d);
        } else {
            /* Dense markers often persist across adjacent vectors.
             * Resolve a short run without more marker tests. Literal
             * indices address the identity prefix of prior as usual. */
            size_t run = n - i >= 256 ? 256 : 64;
            for (size_t k = 0; k < run; k += 8) unpack(out+i+k, p+i+k, c->prior);
            i += run - 64;
        }
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (; n - i >= 32; i += 32) {
        uint16x8_t a = vld1q_u16(p+i), b = vld1q_u16(p+i+8);
        uint16x8_t d = vld1q_u16(p+i+16), e = vld1q_u16(p+i+24);
        uint16x8_t bits = vorrq_u16(vorrq_u16(a,b), vorrq_u16(d,e));
        if (vmaxvq_u16(bits) < 256) {
            vst1q_u8(out+i, vmovn_high_u16(vmovn_u16(a), b));
            vst1q_u8(out+i+16, vmovn_high_u16(vmovn_u16(d), e));
        } else {
            size_t run = n - i >= 128 ? 128 : 32;
            for (size_t k = 0; k < run; k += 8) unpack(out+i+k, p+i+k, c->prior);
            i += run - 32;
        }
    }
#endif
    for (; n - i >= 8; i += 8)
        unpack(out+i, p+i, c->prior);
    for (; i < n; ++i) out[i] = c->prior[p[i]];
}

static void advance_window(chunk *c, stream *s)
{
    /* The decoder tracks the earliest marker actually referenced. */
    size_t start = WINDOW - c->need_hist;
    if (c->need_hist) memcpy(c->prior + 256 + start, s->tail + start, c->need_hist);
    size_t n = c->len < WINDOW ? c->len : WINDOW;
    if (n < WINDOW) memmove(s->tail, s->tail + n, WINDOW - n);
    /* Resolve the tail once. Its symbols can be packed in place since
     * the remaining prefix ends before it. Save these bytes for the sink. */
    uint16_t *p = c->mem + WINDOW + c->len - n;
    uint8_t *dst = s->tail + WINDOW - n;
    uint8_t *tail = (uint8_t *)p;
    pack_symbols(c, tail, p, n);
    memcpy(dst, tail, n);
    s->hist = s->hist + n < WINDOW ? s->hist + n : WINDOW;
}

static void resolve_chunk(int index, void *ctx)
{
    chunk *c = (chunk *)ctx + index;
    const uint16_t *p = c->mem + WINDOW;
    uint8_t *out = c->out ? c->out : (uint8_t *)(c->mem + WINDOW);
    size_t keep = c->len < WINDOW ? c->len : WINDOW;
    size_t left = c->len - keep;
    pack_symbols(c, out, p, left);
    if (keep) memmove(out + left, p + left, keep);
    c->sum = checksum(1, out, c->len);
    if (c->map && c->len)
        c->err = c->map->sink(out, c->len, c->offset, c->map->ctx);
}

/* Each slot passes through speculative decode, ordered history transfer,
 * then independent resolution and checksum. A fast worker can start the
 * next decode while a slower one is still finishing an earlier slice. */
enum { BUSY, READY, DONE };
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t ready;
    gh_pool *pool;
    stream *s;
    output *buf;
    bits input, cursor;
    uint64_t grid, step, released;
    chunk *jobs;
    int slots, head, count, checked;
    size_t page;
    bool stop, final;
    int err;
} pipeline;

static void run_pipeline(int index, void *arg)
{
    (void)index;
    pipeline *p = arg;
    stream *s = p->s;
    pthread_mutex_lock(&p->lock);
    while (!p->stop) {
        chunk *c = &p->jobs[(p->head + p->checked) % p->slots];
        if (p->checked < p->count && c->state == READY) {
            /* Only the first unverified slot can mutate the cursor or
             * tail. Keep it BUSY until its successor can proceed. */
            if (!joins(p->cursor, c) || c->need_hist > s->hist || c->len > s->limit - s->total ||
                (p->buf && c->len > p->buf->cap - p->buf->len)) {
                p->stop = true;
                break;
            }
            c->state = BUSY;
            pthread_mutex_unlock(&p->lock);
            c->offset = s->total;
            if (p->buf) {
                c->out = p->buf->data + p->buf->len;
                p->buf->len += c->len;
            } else c->map = s;
            advance_window(c, s);
            s->total += c->len;
            p->cursor = c->b;
            uint64_t end = c->b.pos >> 3;
            if (p->input.end > UINT64_C(512)*1024*1024 && end - p->released >= 2 * 1024 * 1024) {
                gh_pool_release_input(p->pool, c->b.p + p->released, end - p->released);
                p->released = end;
            }
            pthread_mutex_lock(&p->lock);
            ++p->checked;
            if (c->final) p->stop = p->final = true;
            pthread_cond_signal(&p->ready);
            pthread_mutex_unlock(&p->lock);

            resolve_chunk(0, c);
#ifdef MADV_DONTNEED
            /* Rare high-expansion chunks should not permanently inflate
             * every slot. Discard only whole interior scratch pages after
             * resolution. Keep the marker prefix and normal working set. */
            if (p->page && c->len > 1024 * 1024) {
                uintptr_t a = (uintptr_t)(c->mem + WINDOW + 512 * 1024);
                uintptr_t z = (uintptr_t)(c->mem + WINDOW + c->len);
                a += (p->page - a % p->page) % p->page;
                z -= z % p->page;
                if (a < z) (void)madvise((void *)a, z - a, MADV_DONTNEED);
            }
#endif
            pthread_mutex_lock(&p->lock);
            if (c->err) {
                p->stop = true;
                p->err = c->err;
            }
            c->state = DONE;
            while (p->checked && p->jobs[p->head].state == DONE) {
                chunk *first = p->jobs + p->head;
                s->adler = combine(s->adler, first->sum, first->len);
                p->head = (p->head + 1) % p->slots;
                --p->checked;
                --p->count;
                pthread_cond_signal(&p->ready);
            }
        } else if (p->grid < p->input.end && p->count < p->slots) {
            c = &p->jobs[(p->head + p->count++) % p->slots];
            c->state = BUSY;
            c->b = p->input;
            c->grid = p->grid;
            uint64_t left = p->input.end - p->grid;
            p->grid += left < p->step ? left : p->step;
            c->stop = p->grid;
            pthread_mutex_unlock(&p->lock);
            if (!c->grid) c->start = 0;
            else locate(0, c);
            speculate(0, c);
            pthread_mutex_lock(&p->lock);
            c->state = READY;
            pthread_cond_signal(&p->ready);
        } else if (p->checked == p->count && p->grid == p->input.end) {
            break;
        } else {
            pthread_cond_wait(&p->ready, &p->lock);
        }
    }
    pthread_cond_broadcast(&p->ready);
    pthread_mutex_unlock(&p->lock);
}

static int parallel_map(gh_pool *pool, bits *b, stream *s, output *buf, bool *final, int workers)
{
    pipeline p = {.lock=PTHREAD_MUTEX_INITIALIZER, .ready=PTHREAD_COND_INITIALIZER,
                  .pool=pool, .s=s, .input=*b, .cursor=*b, .buf=buf};
#ifdef MADV_DONTNEED
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) p.page = (size_t)page;
#endif
    /* Shorter slices bound the active working set of sustained streams.
     * Small buffers need enough independent jobs to keep workers busy. */
    bool large = b->end > UINT64_C(8) * 128 * 1024 * 1024;
    unsigned kib = large ? 144 : buf ? 96 : 384;
#if defined(__aarch64__) && defined(__ARM_NEON)
    /* Let the faster cores take more slices on heterogeneous CPUs.
     * Keep a full boundary-search interval even for small maps. */
    if (!large) {
        unsigned target = (unsigned)(b->end / (8 * 1024 * 6 * workers));
        unsigned ceiling = buf ? 128 : 192;
        kib = target < 64 ? 64 : target > ceiling ? ceiling : target;
    }
#endif
    p.step = kib * 1024 * 8;
    p.slots = (large ? 3 : 2) * workers;
    /* Bound live speculative output and the active input mapping on
     * larger pools. Slots are reused as soon as their checksums commit. */
    if (large && p.slots > 40) p.slots = 40;
    uint64_t slices = 1 + (b->end - 1) / p.step;
    if (slices < (unsigned)p.slots) p.slots = (int)slices;
    p.jobs = calloc(p.slots, sizeof(chunk));
    if (p.jobs) {
        size_t cap = 2u * 1024 * 1024;
        if (cap > s->limit) cap = (size_t)s->limit;
        for (int i = 0; i < p.slots; ++i) p.jobs[i].cap = cap;
        gh_pool_run(pool, run_pipeline, &p, workers);
        for (int i = 0; i < p.slots; ++i) free(p.jobs[i].mem);
        free(p.jobs);
    }
    pthread_cond_destroy(&p.ready);
    pthread_mutex_destroy(&p.lock);
    *b = p.cursor;
    *final = p.final;
    return p.err;
}

static int parallel(gh_pool *pool, bits b, stream *s, output *buf)
{
    int workers = gh_pool_threads(pool);
    if (workers > 32) workers = 32;
    bool final = false;
    if (workers <= 1 || b.end < 8 * 256 * 1024 || s->limit < 256 * 1024) {
        int status = exact(&b, s, b.end, &final);
        return status ? status : finish(b, s->adler);
    }

    if ((s->unordered || buf) && b.end >= 8 * 1024 * 1024 * 4) {
        /* Buffer destinations cannot move while workers write. Reserve
         * up to 4x the input and switch to the growable batched path
         * at the last verified EOB on a larger expansion or a bad hint. */
        if (buf && !buf->cap) {
            size_t n = 64u * 1024 * 1024;
            if (n > b.end / 2) n = (size_t)(b.end / 2);
            if (n > buf->max) n = (size_t)buf->max;
            buf->data = malloc(n);
            if (buf->data) buf->cap = n;
        }
        if (!buf || buf->cap) {
            int rc = parallel_map(pool, &b, s, buf, &final, workers);
            if (rc || final) return rc ? rc : finish(b, s->adler);
        }
    }
    int slots = workers;
#if defined(__aarch64__) && defined(__ARM_NEON)
    /* Ordered callbacks can themselves submit work to this pool. Finish
     * a bounded batch before calling them, with extra jobs per worker so
     * a slow core need not take a full share at each barrier. */
    if (!buf && !s->unordered && b.end - b.pos >= 8 * 4 * 1024 * 1024)
        slots = workers < 16 ? 4 * workers : 64;
#endif
    chunk *jobs = calloc(slots, sizeof(*jobs));
    if (!jobs) return GH_ERR_OOM;
    /* Keep the batch of symbols close to the shared cache size.
     * A separate output buffer needs space too. Reserve extra capacity
     * for abrupt changes in compression ratio, touching pages on demand. */
    size_t budget = (slots > workers ? 512u : buf ? 768u : 1152u) * 1024;
    if (budget > s->limit) budget = s->limit;
    size_t cap = 4 * budget < s->limit ? 4 * budget : (size_t)s->limit;
    uint64_t stride = budget; /* bits of input, start conservatively at 8:1 */
    int err = GH_OK;
    while (!final && !err) {
        uint64_t remaining = b.end - b.pos;
        if (remaining <= 256 * 1024 * 8 || s->limit - s->total < 256 * 1024) {
            err = exact(&b, s, b.end, &final);
            break;
        }
        uint64_t step = (remaining - 1) / slots + 1;
        if (step > stride) step = stride;
        if (step < 65536 * 8) step = 65536 * 8;
        int count = 0;
        uint64_t at = b.pos;
        while (count < slots && at < b.end) {
            chunk *c = &jobs[count++];
            c->b = b;
            c->grid = at;
            c->cap = cap;
            at += step < b.end - at ? step : b.end - at;
            c->stop = at;
        }
        jobs[0].start = b.pos;
        gh_pool_run(pool, locate, jobs + 1, count - 1);
        for (int i = 1; i < count; ++i)
            if (jobs[i].start != UINT64_MAX) jobs[i-1].stop = jobs[i].start;
        gh_pool_run(pool, speculate, jobs, count);

        int i = 0;
        uint64_t batch_in = b.pos, batch_out = s->total;
        while (i < count && !final && !err) {
            if (jobs[i].stop <= b.pos) { ++i; continue; }
            if (!joins(b, &jobs[i])) {
                /* False candidate, large block, or no boundary was found.
                 * Resume from the last proven bit position and history. */
                err = exact(&b, s, jobs[i++].stop, &final);
                continue;
            }
            int begin_idx = i;
            uint64_t available = s->limit - s->total;
            do {
                chunk *c = &jobs[i];
                if (c->need_hist > s->hist || c->len > available) break;
                c->offset = s->limit - available;
                c->map = s->unordered ? s : NULL;
                advance_window(c, s);
                available -= c->len;
                b = c->b;
                final = c->final;
                ++i;
            } while (i < count && !final && joins(b, &jobs[i]));
            if (i == begin_idx) {
                err = exact(&b, s, jobs[i++].stop, &final);
                continue;
            }
            /* The verified lengths give disjoint destinations. Resolve
             * directly into the caller's buffer in parallel, including
             * first-touch of the output pages. */
            if (buf) {
                size_t n = (size_t)(s->limit - s->total - available);
                if (n > buf->cap - buf->len) {
                    err = grow(buf, n);
                    if (err) break;
                }
                for (int j = begin_idx; j < i; ++j) {
                    chunk *c = &jobs[j];
                    if (c->len) c->out = buf->data + buf->len;
                    buf->len += c->len;
                }
            }
            gh_pool_run(pool, resolve_chunk, jobs + begin_idx, i - begin_idx);
            for (int j = begin_idx; j < i; ++j) {
                chunk *c = &jobs[j];
                if (c->map) err = c->err;
                else if (!buf && c->len) err = s->sink((uint8_t *)(c->mem + WINDOW), c->len, s->total, s->ctx);
                if (err) break;
                s->total += c->len;
                s->adler = combine(s->adler, c->sum, c->len);
            }
        }
        if (b.end > UINT64_C(512)*1024*1024 && b.pos > batch_in)
            gh_pool_release_input(pool, b.p + (batch_in>>3), (b.pos>>3) - (batch_in>>3));
        if (s->total > batch_out && b.pos > batch_in) {
            double target = budget * 0.60 * ((double)(b.pos - batch_in) / (s->total - batch_out));
            if (target < 65536 * 8) target = 65536 * 8;
            if (target > 4 * 1024 * 1024 * 8) target = 4 * 1024 * 1024 * 8;
            stride = (uint64_t)target;
        }
    }
    for (int i = 0; i < slots; ++i) free(jobs[i].mem);
    free(jobs);
    return err ? err : finish(b, s->adler);
}

static int stream_chunks(gh_pool *pool, const uint8_t *src, size_t n, uint64_t max,
                         gh_inflate_parallel_sink_fn sink, void *ctx, uint64_t *total,
                         bool unordered)
{
    if (total) *total = 0;
    bits b;
    if (!sink || begin(src, n, &b)) return GH_ERR_FORMAT;
    stream s = {.adler=1, .sink=sink, .ctx=ctx, .limit=max, .unordered=unordered};
    int err = parallel(pool, b, &s, NULL);
    if (total) *total = s.total;
    return err;
}

int gh_inflate_parallel_stream(gh_pool *pool, const uint8_t *src, size_t n, uint64_t max,
                               gh_inflate_parallel_sink_fn sink, void *ctx, uint64_t *total)
{
    return stream_chunks(pool, src, n, max, sink, ctx, total, false);
}

/* Private to the image reducer. It can process disjoint, verified slices
 * concurrently on their decoding workers while the data is still hot. */
int gh_inflate_parallel_map(gh_pool *pool, const uint8_t *src, size_t n, uint64_t max,
                            gh_inflate_parallel_sink_fn sink, void *ctx, uint64_t *total)
{
    return stream_chunks(pool, src, n, max, sink, ctx, total, true);
}

static int collect(const uint8_t *p, size_t n, uint64_t offset, void *ctx)
{
    (void)offset;
    output *o = ctx;
    if (n > o->max - o->len) return GH_ERR_LIMIT;
    if (o->cap - o->len < n) {
        int err = grow(o, n);
        if (err) return err;
    }
    memcpy(o->data + o->len, p, n);
    o->len += n;
    return GH_OK;
}

int gh_inflate_parallel_buf(gh_pool *pool, const uint8_t *src, size_t n, size_t max,
                            uint8_t **result, size_t *len)
{
    if (!result || !len) return GH_ERR;
    *result = NULL;
    *len = 0;
    if (n < 256 * 1024 || gh_pool_threads(pool) < 2 || max < 256 * 1024)
        return gh_inflate_buf(src, n, max, result, len);
    bits b;
    if (begin(src, n, &b)) return GH_ERR_FORMAT;
    size_t size;
    int err = preflight(b, max, &size);
    if (err) return err;
    output o = {.max=max, .cap=size};
    if (size && !(o.data = malloc(size))) return GH_ERR_OOM;
    stream s = {.adler=1, .sink=collect, .ctx=&o, .limit=max};
    err = parallel(pool, b, &s, &o);
    if (err) { free(o.data); return err; }
    *result = o.data;
    *len = o.len;
    return GH_OK;
}
