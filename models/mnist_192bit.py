"""種24個(合計192ビット)で重み240個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 種の大きさ: 縦0・1・2の波ごとに、(縦横の線の特徴, 斜めの線の特徴) のビット数。合計 192
SEED_BITS = [11, 6] * 4 + [11, 6] * 4 + [6, 8] * 4
SEEDS = [1893, 13, 1980, 14, 219, 41, 1349, 5,
         16, 57, 1292, 21, 897, 13, 1102, 22,
         51, 126, 39, 13, 49, 24, 50, 40]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 8) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 24 x 10

# 波(しま模様): 縦0〜2 x 横0〜3 の12種類。中央ほど細かくなるように、位置の目盛りを伸び縮みさせる
t = 13.5 + 10 * np.tanh(0.09 * (np.arange(28) - 13.5)) / np.tanh(0.9)
v, h, r, c = np.ogrid[:3, :4, :28, :28]
WAVES = np.cos(2 * np.pi * (v * (t[r] - 2) / 27 + h * t[c] / 50))

def normalize(X):
    """重心を中央に寄せ、傾きを9割直し、縦横の広がりをそろえる(3/4倍〜4/3倍まで)"""
    r, c = np.mgrid[:28, :28].astype(float)
    s = X.sum() + 1e-9
    cy, cx = (X * r).sum() / s, (X * c).sum() / s
    vy = (X * (r - cy) ** 2).sum() / s
    vx = (X * (c - cx) ** 2).sum() / s
    vxy = (X * (r - cy) * (c - cx)).sum() / s
    a = 0.9 * vxy / (vy + 1e-9)                        # 傾き
    vx = max(vx - 2 * a * vxy + a * a * vy, 0.05)      # 傾きを直したあとの横の広がり
    fy = np.clip(vy ** 0.5 / 5.9, 0.75, 1.33)          # 縦の広がりを標準に
    fx = np.clip(vx ** 0.5 / 4.2, 0.75, 1.33)
    u = (r - 13.5) * fy
    return map_coordinates(X, [cy + u, cx + (c - 13.5) * fx + a * u], order=1)

def blur(X):
    """縦横に 1:2:1 で軽くぼかす"""
    for _ in range(2):
        P = np.pad(X, ((1, 1), (0, 0)))
        X = ((P[:-2] + 2 * P[1:-1] + P[2:]) / 4).T
    return X

def features(X):
    """画像1枚から24個の特徴を取り出す"""
    gy, gx = np.gradient(blur(normalize(np.asarray(X, float))))
    g = gx + 1j * gy
    z = g ** 2 * (abs(g) + 1e-9) ** -1.2               # 角度を2倍にし、大きさは0.8乗にする
    return np.einsum("vhrc,krc->vhk", WAVES, [z.real, z.imag]).ravel()

def classify(X):
    return int(np.argmax(features(X) @ W))
