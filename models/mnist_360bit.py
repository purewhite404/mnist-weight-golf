"""種24個(各15ビット、計360ビット)で重み240個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 使う特徴は規則で決まる: 縦0〜2 x 横0〜3 の低い波 x 実部と虚部 = 24個
SEEDS = [12545, 825, 15933, 3807, 4528, 18825, 13133, 14790, 11924, 16766, 30780, 9090, 14502, 18423, 29538, 25556, 9562, 18236, 29672, 3907, 23274, 8834, 24147, 27582]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 4) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 24 x 10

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
    waves = np.stack([np.fft.irfftn(z.real), np.fft.irfftn(z.imag)], -1)
    return int(np.argmax(waves[:3, :4].ravel() @ W))
