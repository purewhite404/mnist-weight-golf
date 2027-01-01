/* 種の組み合わせを、温度 T でランダムに動かす(メトロポリス法)。
   特徴を1つ選び、その種を変えたときの損失を2次式で見積もって候補を1つ引く。
   引いた候補の本当の損失を計算し、見積もりとのずれに応じて受け入れるか決める。

   損失は smooth=1 なら 1 - p(正解)、つまり間違い率をなめらかにしたもの。smooth=0 なら -log p(正解)。
   画像は同じ数字どうしを B 枚ずつまとめる(足りない分は 0 で埋める)。
   F は [特徴][画像]、Z(点数)は [塊][数字][B]、P は [塊][11][B] で 0〜9 行が w*p、10 行が w (w = smooth ? p(正解) : 1) */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define A 10
#define B 512
#define STALE 24 /* 曲がり具合は、種がこの回数変わるまで使い回す */

static double uniform(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    return ((*s >> 11) + 0.5) / 9007199254740992.0;
}

static inline float fastexp(float x) { /* x <= 0。小さすぎる値は計算が遅くなるので -25 で止める */
    x = x < -25.f ? -25.f : x;
    int k = (int)(x * 1.44269504f - 0.5f);
    float r = x - k * 0.693359375f + k * 2.12194440e-4f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.0416666f + r * 0.0083333f))));
    union { int i; float f; } u;
    u.i = (k + 127) << 23;
    return p * u.f;
}

/* 点数 Z に f*d を足したものを Zn に、確率を P に入れ、損失の平均を返す */
static double forward(int nb, int N, const int *label, const int *count, int smooth,
                      const float *Z, const float *f, const float *d, float *Zn, float *P) {
    double total = 0;
    for (int b = 0; b < nb; b++, f += B, Z += A * B, Zn += A * B, P += (A + 1) * B) {
        float top[B], sum[B], t = 0, *w = P + A * B;
        const float *py = P + label[b] * B, *zy = Zn + label[b] * B;
        for (int i = 0; i < B; i++) top[i] = -1e30f, sum[i] = 0;
        for (int a = 0; a < A; a++)
            for (int i = 0; i < B; i++) {
                float z = Z[a * B + i] + f[i] * d[a];
                Zn[a * B + i] = z;
                top[i] = z > top[i] ? z : top[i];
            }
        for (int a = 0; a < A; a++)
            for (int i = 0; i < B; i++) sum[i] += P[a * B + i] = fastexp(Zn[a * B + i] - top[i]);
        if (smooth) {
            for (int i = 0; i < B; i++) { sum[i] = 1.f / sum[i]; w[i] = py[i] * sum[i]; }
            for (int i = 0; i < count[b]; i++) t += 1.f - w[i];
            for (int i = 0; i < B; i++) sum[i] *= w[i];
        } else {
            for (int i = 0; i < count[b]; i++) t += top[i] - zy[i] + logf(sum[i]);
            for (int i = 0; i < B; i++) { sum[i] = 1.f / sum[i]; w[i] = 1; }
        }
        for (int a = 0; a < A; a++)
            for (int i = 0; i < B; i++) P[a * B + i] *= sum[i];
        total += t;
    }
    return total / N;
}

/* 温度 T で steps 回動かす。戻り値は今の損失。pick, scale, Z, P, H, Q, age は入出力。Zn, Pn は作業用 */
double mcmc(int nb, int N, int n, int K, const int *label, const int *count, int smooth, float curve, const float *F, const float *C, const int *limit,
            int *pick, float *scale, float *Z, float *P, float *Zn, float *Pn, float *H, float *Q, int *age,
            double T, int steps, uint64_t *rng, int *moves) {
    const float zero[A] = {0};
    float *home = Z, *homeP = P, sc = *scale, est[K], prob[K];
    if (!smooth) { /* 全体の倍率を、損失が下がる向きに少し直す(正解率には影響しない) */
        double s1 = 0, s2 = 0;
        for (int b = 0; b < nb; b++) {
            float m1[B] = {0}, m2[B] = {0}, u = 0, v = 0;
            const float *zy = Z + (b * A + label[b]) * B;
            for (int a = 0; a < A; a++) {
                const float *p = P + (b * (A + 1) + a) * B, *z = Z + (b * A + a) * B;
                for (int i = 0; i < B; i++) { float q = p[i] * z[i]; m1[i] += q; m2[i] += q * z[i]; }
            }
            for (int i = 0; i < count[b]; i++) u += m1[i] - zy[i], v += m2[i] - m1[i] * m1[i];
            s1 += u; s2 += v;
        }
        float r = fmax(.9, fmin(1.1, 1 - s1 / (s2 + 1e-9 * N)));
        for (size_t k = 0; k < (size_t)nb * A * B; k++) Z[k] *= r;
        sc *= r;
    }
    double L = forward(nb, N, label, count, smooth, Z, F, zero, Z, P);

    for (int t = 0; t < steps; t++) {
        int j = uniform(rng) * n, old = pick[j], new = 0;
        const float *f = F + (size_t)j * nb * B;
        float *h = H + j * A * A, *quad = Q + j * K, u[A];
        if (age[j] <= 0) { /* 特徴 j の重みを動かしたときの、損失の曲がり h を計算し直す */
            double hd[A][A] = {{0}};
            for (int b = 0; b < nb; b++) {
                const float *p = P + (size_t)b * (A + 1) * B, *w = p + A * B, *fb = f + b * B;
                float fp[A][B], fq[A][B];
                for (int a = 0; a < A; a++) {
                    float v = 0;
                    for (int i = 0; i < B; i++) { fp[a][i] = fb[i] * p[a * B + i]; fq[a][i] = fp[a][i] / (w[i] + 1e-30f); v += fb[i] * fp[a][i]; }
                    hd[a][a] += v;
                    for (int c = 0; c <= a; c++) { float s = 0; for (int i = 0; i < B; i++) s += fp[a][i] * fq[c][i]; hd[a][c] -= s; }
                }
            }
            memset(quad, 0, sizeof(float) * K);
            for (int a = 0; a < A; a++) for (int c = 0; c <= a; c++) {
                float q = h[a * A + c] = h[c * A + a] = curve * hd[a][c] / N;
                if (a == c) q *= .5f;
                for (int m = 0; m < K; m++) quad[m] += q * C[a * K + m] * C[c * K + m];
            }
            age[j] = STALE;
        }
        /* 損失の傾きを計算し、候補ごとの損失を見積もる */
        double g[A] = {0};
        for (int b = 0; b < nb; b++)
            for (int a = 0; a <= A; a++) {
                const float *p = P + (size_t)(b * (A + 1) + a) * B, *fb = f + b * B;
                float s = 0;
                for (int i = 0; i < B; i++) s += fb[i] * p[i];
                if (a < A) g[a] += s; else g[label[b]] -= s;
            }
        for (int a = 0; a < A; a++) {
            double s = 0;
            for (int c = 0; c < A; c++) s += h[a * A + c] * C[c * K + old];
            u[a] = sc * g[a] / N - sc * sc * s;
        }
        for (int m = 0; m < K; m++) est[m] = sc * sc * quad[m];
        for (int a = 0; a < A; a++) for (int m = 0; m < K; m++) est[m] += u[a] * C[a * K + m];
        /* 見積もりの小さい候補ほど出やすいくじを引く */
        float low = 1e30f, beta = 1 / T, sum = 0;
        for (int m = 0; m < limit[j]; m++) low = est[m] < low ? est[m] : low;
        for (int m = 0; m < limit[j]; m++) sum += prob[m] = fastexp((low - est[m]) * beta);
        for (double v = uniform(rng) * sum; new < limit[j] - 1 && (v -= prob[new]) > 0;) new++;
        if (new == old) continue;
        float d[A];
        moves[1]++;
        for (int a = 0; a < A; a++) d[a] = sc * (C[a * K + new] - C[a * K + old]);
        double Ln = forward(nb, N, label, count, smooth, Z, f, d, Zn, Pn);
        if (log(uniform(rng)) * T < (est[new] - est[old]) - (Ln - L)) {
            float *q = Z; Z = Zn; Zn = q;
            q = P; P = Pn; Pn = q;
            L = Ln; pick[j] = new; moves[0]++;
            for (int k = 0; k < n; k++) age[k]--;
        }
    }
    if (Z != home) {
        memcpy(home, Z, sizeof(float) * nb * A * B);
        memcpy(homeP, P, sizeof(float) * nb * (A + 1) * B);
    }
    *scale = sc;
    return L;
}
