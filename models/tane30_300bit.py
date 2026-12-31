"""種30個(各10ビット、計300ビット)で重み300個を作る手書き数字分類器
入力 X: 28x28, 画素値0〜255 (黒地に白) / 出力: 0〜9"""
import numpy as np
from scipy.ndimage import map_coordinates

# 使う特徴は規則で決まる: 縦0〜2 x 横0〜4 の低い波 x 実部と虚部 = 30個
SEEDS = [995, 319, 876, 553, 150, 250, 475, 273, 916, 514, 89, 50, 651, 135, 897, 561, 186, 50, 868, 357, 466, 736, 950, 125, 245, 597, 201, 400, 9, 401]

def weights_from_seed(seed):
    """線形合同法で、種1つから重みを10個作る"""
    x, w = seed + 1, []
    for i in range(16):
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        if 5 <= i < 15:
            w.append((x - 2**64 if x >= 2**63 else x) / 2**63)
    return [v * 2.0 ** -((x >> 60) / 8) for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])  # 30 x 10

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
    X = np.maximum(blur(deskew(np.asarray(X, float))), 0) ** 0.7
    gy, gx = np.gradient(X)
    z = (gx + 1j * gy) ** 2                      # 角度を2倍にする
    waves = np.stack([np.fft.irfftn(z.real), np.fft.irfftn(z.imag)], -1)
    return int(np.argmax(waves[:3, :5].ravel() @ W))
