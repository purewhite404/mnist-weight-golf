"""Search for the 24 ten-bit seeds of models/mnist_240bit.py.

Usage: python search/search_seeds.py TRAIN_IMAGES.gz TRAIN_LABELS.gz [--seconds 180] [--seed 1]

学習画像15,000枚で種を探し、別の10,000枚で検証する。テスト画像は使わない。
時間で打ち切るので、同じ --seed でも結果は少し変わる。Cコンパイラ(cc)が必要。
"""
import argparse
import ctypes
import gzip
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from mnist_240bit import features, weights_from_seed

DECAY = 5e-4  # 重みが大きくなりすぎないようにする罰則


def load_anneal():
    """anneal.c をコンパイルして読み込む"""
    with tempfile.TemporaryDirectory() as d:
        so = os.path.join(d, "anneal.so")
        subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
                        os.path.join(HERE, "anneal.c"), "-o", so, "-lm"], check=True)
        lib = ctypes.CDLL(so)
    f = np.ctypeslib.ndpointer(np.float32, flags="C")
    i = np.ctypeslib.ndpointer(np.int32, flags="C")
    lib.init.argtypes = [ctypes.c_uint64]
    lib.anneal.argtypes = [ctypes.c_int, ctypes.c_int, f, f, f, i,
                           ctypes.c_long, ctypes.c_double, ctypes.c_double]
    lib.init.restype = lib.anneal.restype = None
    return lib


def search(F, y, seconds, seed):
    N, n = F.shape
    rows, onehot = np.arange(N), np.eye(10, dtype=np.float32)[y]
    # 候補: 1,024通りの種が作る重み。答えは変わらないので、数字間の平均を引いておく
    C = np.array([weights_from_seed(s) for s in range(1024)], np.float32)
    C -= C.mean(1, keepdims=True)
    K = len(C)

    def probs(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        s = e.sum(1)
        return e / s[:, None], float((np.log(s) - z[rows, y]).mean())

    def free_loss(w):
        W = w.reshape(n, 10).astype(np.float32)
        p, l = probs(F @ W)
        return l + DECAY * float((W ** 2).sum()), (F.T @ (p - onehot) / N + 2 * DECAY * W).ravel().astype(float)

    def quadratic(W):
        """W のまわりで損失を2次式に近似する"""
        p, l = probs(F @ W)
        H = np.empty((n, 10, n, 10), np.float32)
        for a in range(10):
            for b in range(a, 10):
                h = (F * (p[:, a] * ((a == b) - p[:, b]))[:, None]).T @ F / N
                H[:, a, :, b] = H[:, b, :, a] = h
        return H.reshape(n * 10, -1), (F.T @ (p - onehot) / N).ravel().astype(np.float32), l

    def tune(pick, scale):
        """重み全体の倍率を選び直す(正解率には影響しない)"""
        S = F @ C[pick]
        trial = scale * np.array([.7, .85, 1, 1.18, 1.4])
        losses = [probs(S * t)[1] for t in trial]
        i = int(np.argmin(losses))
        return losses[i], trial[i]

    lib, rng, start = load_anneal(), np.random.default_rng(seed), time.time()
    lib.init(seed)
    steps = max(40 * n, min(50000, int(1.2e8 / K)))

    # まず自由な重みを学習し、それに近い種の組から始める
    W0 = minimize(free_loss, np.zeros(n * 10), jac=True, method="L-BFGS-B",
                  options=dict(maxiter=200)).x.reshape(n, 10).astype(np.float32)
    H, g, _ = quadratic(W0)
    starts = []
    for q in (.6, 1, 1.6, 2.5):
        scale = q * np.quantile(abs(W0), .9) / np.quantile(abs(C), .9)
        pick = rng.integers(0, K, n).astype(np.int32)
        G = (g + H @ (scale * C[pick] - W0).ravel()).astype(np.float32)
        lib.anneal(n, K, H, G, np.ascontiguousarray(scale * C.T, np.float32), pick, 2 * steps, 2e-3, 1e-6)
        starts.append((*tune(pick, scale), pick))
    loss, scale, pick = best = min(starts, key=lambda t: t[0])

    # 今の種のまわりで近似し直しながら、焼きなましを繰り返す
    damping = 1.0
    while time.time() - start < seconds:
        H, g, now = quadratic(scale * C[pick])
        Ct = np.ascontiguousarray(scale * C.T, np.float32)
        found = []
        for m in (.4, 1, 2.5, 1):
            new = pick.copy()
            lib.anneal(n, K, ((1 + damping * m) * H).astype(np.float32), g.copy(), Ct, new,
                       steps, 10 ** rng.uniform(-5, -3.3), 1e-7)
            if (new != pick).any():
                found.append((*tune(new, scale), new, damping * m))
        if not found:
            damping = max(.02, damping * .6)
            continue
        l, s, new, d = min(found, key=lambda t: t[0])
        slack = .003 * (1 - (time.time() - start) / seconds) * rng.exponential()
        if l < now + slack:  # 序盤は少し悪くなっても受け入れる
            loss, scale, pick, damping = l, s, new, min(20, max(.02, d))
        else:
            damping = min(20, damping * 1.5)
        if l < best[0]:
            best = l, s, new
    return best[2].tolist(), best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    with gzip.open(a.images) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(a.labels) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)

    order = np.random.default_rng(0).permutation(len(X))
    use = np.r_[order[:15000], order[50000:]]
    F = np.array([features(x) for x in X[use]], np.float32)
    F /= F[:15000].std()
    y = y[use]
    seeds, loss = search(F[:15000], y[:15000], a.seconds, a.seed)
    W = np.array([weights_from_seed(s) for s in seeds])
    print("SEEDS =", seeds)
    print(f"training loss {loss:.4f}, validation accuracy {100 * ((F[15000:] @ W).argmax(1) == y[15000:]).mean():.2f}%")


if __name__ == "__main__":
    main()
