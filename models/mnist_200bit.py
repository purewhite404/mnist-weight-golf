"""種24個(合計200ビット)で重み240個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 種の大きさ: 縦1の波は9ビット、縦0と縦2の波は8ビット。8 x 9 + 16 x 8 = 200
SEED_BITS = [8] * 8 + [9] * 8 + [8] * 8
SEEDS = [221, 62, 117, 244, 154, 22, 124, 81,
         62, 263, 300, 54, 168, 145, 121, 482,
         74, 126, 112, 38, 246, 142, 252, 159]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 8) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 24 x 10

# 波(しま模様): 縦0〜2 x 横0〜3 の12種類。1周の長さは縦26画素、横50画素
v, h, r, c = np.ogrid[:3, :4, :28, :28]
WAVES = np.cos(2 * np.pi * (v * r / 26 + h * c / 50))

def normalize(X):
    """重心を中央に寄せ、傾きを直し、縦横の広がりをそろえる(1.25倍まで)"""
    r, c = np.mgrid[:28, :28].astype(float)
    s = X.sum() + 1e-9
    cy, cx = (X * r).sum() / s, (X * c).sum() / s
    vy = (X * (r - cy) ** 2).sum() / s
    vx = (X * (c - cx) ** 2).sum() / s
    vxy = (X * (r - cy) * (c - cx)).sum() / s
    a = vxy / (vy + 1e-9)                              # 傾き
    fy = np.clip(vy ** 0.5 / 5.54, 0.8, 1.25)          # 縦の広がりを標準に
    fx = np.clip(max(vx - a * vxy, 0.05) ** 0.5 / 4.20, 0.8, 1.25)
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
    X = blur(normalize(np.asarray(X, float))) ** 0.7
    gy, gx = np.gradient(X)
    g = gx + 1j * gy
    z = g ** 2 / (abs(g) + 1e-9)                       # 角度を2倍にし、大きさは元のまま
    return np.einsum("vhrc,krc->vhk", WAVES, [z.real, z.imag]).ravel()

def classify(X):
    return int(np.argmax(features(X) @ W))
