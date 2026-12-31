/* 種の組み合わせを探す焼きなまし。
   損失を2次式で近似し、特徴を1つ選んでは、全候補の種を一度に比べて選び直す。 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define DIGITS 10
#define NOISE (1 << 21)

static uint64_t state;
static float *noise;

static inline uint64_t rnd(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

/* 乱数を初期化し、候補選びに使うガンベル乱数の表を作る */
void init(uint64_t seed) {
    state = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int i = 0; i < 20; i++) rnd();
    if (!noise) noise = malloc(NOISE * sizeof(float));
    for (int i = 0; i < NOISE; i++)
        noise[i] = -log(-log(((rnd() >> 11) + 0.5) / 9007199254740992.0));
}

/* H: 2次の係数 [n*10][n*10], G: 今の勾配 [n*10](更新される)
   C: 候補の重み [10][K], pick: 今選んでいる候補 [n](更新される) */
void anneal(int n, int K, const float *H, float *G, const float *C, int *pick,
            long steps, double t_start, double t_end) {
    int D = n * DIGITS;
    float *self = calloc((size_t)n * K, sizeof(float)), *energy = malloc(K * sizeof(float));
    for (int j = 0; j < n; j++)
        for (int a = 0; a < DIGITS; a++)
            for (int b = 0; b < DIGITS; b++) {
                float h = 0.5f * H[(size_t)(DIGITS * j + a) * D + DIGITS * j + b];
                for (int m = 0; m < K; m++)
                    self[(size_t)j * K + m] += h * C[(size_t)a * K + m] * C[(size_t)b * K + m];
            }

    for (long t = 0; t < steps; t++) {
        float T = t_start * exp(log(t_end / t_start) * t / steps);
        int j = rnd() % n;
        const float *g = noise + rnd() % (NOISE - K);
        for (int m = 0; m < K; m++) energy[m] = self[(size_t)j * K + m] - T * g[m];
        for (int a = 0; a < DIGITS; a++) {
            const float *c = C + (size_t)a * K, *h = H + (size_t)(DIGITS * j + a) * D + DIGITS * j;
            float slope = G[DIGITS * j + a];
            for (int b = 0; b < DIGITS; b++) slope -= h[b] * C[(size_t)b * K + pick[j]];
            for (int m = 0; m < K; m++) energy[m] += slope * c[m];
        }
        int best = 0;
        for (int m = 1; m < K; m++)
            if (energy[m] < energy[best]) best = m;
        if (best == pick[j]) continue;
        for (int a = 0; a < DIGITS; a++) {
            float d = C[(size_t)a * K + best] - C[(size_t)a * K + pick[j]];
            const float *h = H + (size_t)(DIGITS * j + a) * D;
            for (int i = 0; i < D; i++) G[i] += d * h[i];
        }
        pick[j] = best;
    }
    free(self);
    free(energy);
}
