"""種22個(各15ビット、計330ビット)で重み220個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 使う特徴: (0=横の2乗-縦の2乗, 1=2x横x縦, 縦の波番号, 横の波番号)
FEATURES = [(0, 1, 3), (0, 0, 4), (0, 0, 3), (0, 2, 2), (0, 1, 1), (1, 2, 0), (0, 1, 4), (0, 27, 0), (1, 26, 3), (1, 27, 1), (1, 0, 3), (1, 2, 3), (0, 25, 1), (0, 3, 0), (0, 2, 3), (0, 27, 2), (0, 2, 0), (1, 1, 2), (0, 0, 2), (1, 0, 4), (1, 2, 4), (1, 0, 0)]
SEEDS = [32402, 5166, 20790, 6024, 2066, 7147, 29624, 6213, 1226, 31417, 22527, 7149, 31871, 30500, 22029, 28894, 5322, 13880, 1331, 19885, 9489, 11807]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 4) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 22 x 10

def deskew(X):
    """重心を中央に寄せ、傾きを直す"""
    r, c = np.mgrid[:28, :28].astype(float)
    s = X.sum() + 1e-9
    cy, cx = (X * r).sum() / s, (X * c).sum() / s
    a = (X * (r - cy) * (c - cx)).sum() / ((X * (r - cy) ** 2).sum() + 1e-9)
    return map_coordinates(X, [r - 13.5 + cy, c - 13.5 + cx + a * (r - 13.5)], order=1)

def blur(X):
    """縦横に 1:2:1 で軽くぼかす"""
    for _ in range(2):
        P = np.pad(X, ((1, 1), (0, 0)))
        X = ((P[:-2] + 2 * P[1:-1] + P[2:]) / 4).T
    return X

def classify(X):
    X = np.sqrt(np.maximum(blur(deskew(np.asarray(X, float))), 0))
    gy, gx = np.gradient(X)
    z = (gx + 1j * gy) ** 2                      # 角度を2倍にする
    waves = [np.fft.irfftn(z.real), np.fft.irfftn(z.imag)]
    f = np.array([waves[k][v, h] for k, v, h in FEATURES])
    return int(np.argmax(f @ W))
