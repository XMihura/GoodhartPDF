/* Exercise the PDF shading vector path against scalar pixel evaluation.
 * On Linux ARM64 or x86 with AVX2 and FMA, from goodhart/:
 * cc -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -march=native -ffunction-sections \
 *   tests/round_vectors.c -Wl,--gc-sections -lm -o /tmp/test-rounds
 */
#include "../src/ps4.c"
#include <stdio.h>

static uint32_t sample(void)
{
    static uint32_t state = 42;
    state = state * 1664525u + 1013904223u;
    return state;
}

int main(void)
{
#if defined(GH_NEON_ROUNDS) || (defined(__AVX2__) && defined(__FMA__))
    enum { N = ROUND_PIXELS / 2 };
    int x[N], y[N], expected_x[N], expected_y[N];
    float constants[129];
    for (int p = 2; p <= 4096; ++p) {
        for (int n = 1; n <= 129; n += 64) {
            for (int i = 0; i < N; ++i) {
                x[i] = expected_x[i] = i < 2 ? i * (p - 1) : (int)(sample() % p);
                y[i] = expected_y[i] = i < 2 ? p - 1 : (int)(sample() % p);
            }
            for (int k = 0; k < n; ++k) {
                int value = k ? (int)(sample() % p) : p - 1;
                constants[k] = (float)value;
                for (int i = 0; i < N; ++i) {
                    int a = expected_x[i], b = expected_y[i];
                    expected_x[i] = b;
                    expected_y[i] = (a + b * b + value) % p;
                }
            }
            Rounds r = {.keys = constants, .n = n, .modulus = (uint32_t)p};
            round_vectors(&r, x, y);
            for (int i = 0; i < N; ++i) {
                if (x[i] < 0) x[i] += p;
                if (y[i] < 0) y[i] += p;
                if (x[i] != expected_x[i] || y[i] != expected_y[i]) {
                    fprintf(stderr, "Mismatch at p=%d n=%d lane=%d\n", p, n, i);
                    return 1;
                }
            }
        }
    }
    puts("All 393120 pixel comparisons passed");
    return 0;
#else
    puts("Skipped: no supported SIMD instructions");
    return 77;
#endif
}
