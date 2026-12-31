"""種24個(各10ビット、計240ビット)で重み240個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 使う特徴は規則で決まる: 縦0〜2 x 横0〜3 の低い波 x 実部と虚部 = 24個
SEEDS = [221, 20, 260, 365, 510, 739, 705, 931, 402, 449, 1010, 534, 897, 1009, 231, 404, 466, 2, 311, 38, 769, 51, 686, 1005]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 8) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 24 x 10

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
    fx = np.clip(max(vx - a * vxy, 0.05) ** 0.5 / 3.50, 0.8, 1.25)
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
    z = (gx + 1j * gy) ** 2                      # 角度を2倍にする
    waves = np.stack([np.fft.irfftn(z.real), np.fft.irfftn(z.imag)], -1)
    return waves[:3, :4].ravel()

def classify(X):
    return int(np.argmax(features(X) @ W))
