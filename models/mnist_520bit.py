"""種26個から260個の重みを作る手書き数字分類器 (numpyのみ)
入力 X: 28x28, 画素値0〜255 / 出力: 0〜9"""
import numpy as np

# 使う特徴: (画像の種類, 横の波番号, 縦の波番号)
# 種類 0=縦に2回, 1=横に2回, 2=縦横1回ずつ, 3=横の差-縦の差
FEATURES = [(0, 0, 0), (0, 1, 1), (0, 2, 0), (0, 2, 1), (0, 2, 2), (0, 2, 27), (0, 3, 0), (0, 3, 2), (1, 0, 0), (1, 1, 2), (1, 1, 27), (1, 2, 0), (1, 2, 2), (1, 2, 27), (1, 2, 26), (1, 3, 0), (1, 3, 2), (2, 1, 1), (2, 1, 2), (2, 1, 26), (2, 2, 1), (2, 2, 2), (2, 2, 27), (2, 2, 26), (3, 2, 27)]
# つまみ: 特徴25個 + 定数1個 の種 (それぞれ20ビット)
SEEDS = [1036767, 569122, 333342, 66904, 376794, 419556, 594802, 443677, 557362, 232639, 304123, 404117, 285062, 1047951, 300335, 44411, 988815, 637207, 510737, 868614, 2940, 677264, 841248, 873266, 164108, 229082]
SCALE = 383.139162966355
MASK = 2**64 - 1

def weights_from_seed(seed):
    """線形合同法で1つの種から10個の重みを作る"""
    x = seed + 1
    def step(x):  # 掛けて、足して、64ビットからあふれた桁を捨てる
        return (x * 6364136223846793005 + 1442695040888963407) & MASK
    for _ in range(5):          # 空回しして混ぜる
        x = step(x)
    w = []
    for _ in range(10):
        x = step(x)
        signed = x - 2**64 if x >= 2**63 else x
        w.append(signed / 2**63)            # -1〜1
    x = step(x)
    size = 2.0 ** -((x >> 60) / 4)          # 特徴全体の大きさも種から決める
    return [v * size for v in w]

W = np.array([weights_from_seed(s) for s in SEEDS])   # 26 x 10

def classify(X):
    X = np.asarray(X, float)
    gy, gx = np.gradient(X)
    maps = [np.gradient(gy, axis=0), np.gradient(gx, axis=1),
            np.gradient(gy, axis=1), gx - gy]
    waves = [np.fft.irfftn(X * m) for m in maps]
    f = [waves[k][v, h] / SCALE for k, h, v in FEATURES] + [1.0]
    return int(np.argmax(np.array(f) @ W))
