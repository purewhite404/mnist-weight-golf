"""Search for the 24 seeds (208 bits) of models/mnist_208bit.py.

Usage: python search/search_seeds.py TRAIN_IMAGES.gz TRAIN_LABELS.gz [--seconds 200] [--starts 400] [--seed 21]

1. 学習画像15,000枚の損失 -log p(正解) を下げる。温度の違う12個の探索を同時に走らせ、ときどき入れ替える(交換モンテカルロ法)。
2. そこで通った組から始めて、学習画像50,000枚の「なめらかにした間違い率」1 - p(正解) を下げる。一番小さい組を選ぶ。
残りの学習画像10,000枚は確認だけに使う。テスト画像は使わない。
1は時間で打ち切るので、同じ --seed でも結果は変わりうる。Cコンパイラ(cc)が必要。Windowsでは動かない。
"""
import argparse
import ctypes
import gzip
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from mnist_208bit import SEED_BITS, features, weights_from_seed

B = 512          # mcmc.c が一度に計算する画像の数
SHARPNESS = 9.0  # 2で確率を計算するとき、点数に掛ける倍率
LIMIT = (2 ** np.array(SEED_BITS)).astype(np.int32)
TABLE = np.array([weights_from_seed(s) for s in range(LIMIT.max())])
TABLE -= TABLE.mean(1, keepdims=True)  # 数字に共通の値は、答えに影響しないので引いておく


def load_mcmc():
    """mcmc.c をコンパイルして読み込む"""
    with tempfile.TemporaryDirectory() as d:
        so = os.path.join(d, "mcmc.so")
        subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
                        os.path.join(HERE, "mcmc.c"), "-o", so, "-lm"], check=True)
        mcmc = ctypes.CDLL(so).mcmc
    f = np.ctypeslib.ndpointer(np.float32, flags="C")
    i = np.ctypeslib.ndpointer(np.int32, flags="C")
    u = np.ctypeslib.ndpointer(np.uint64, flags="C")
    n = ctypes.c_int
    mcmc.argtypes = [n, n, n, n, i, i, n, ctypes.c_float, f, f, i, i, f, f, f, f, f, f, f, i,
                     ctypes.c_double, n, u, i]
    mcmc.restype = ctypes.c_double
    return mcmc


class Problem:
    """画像を数字ごとに B 枚ずつまとめたもの。smooth=1 なら損失は 1 - p(正解)"""

    def __init__(self, mcmc, F, y, smooth):
        self.mcmc, self.smooth = mcmc, smooth
        self.curve = .5 if smooth else 1.  # 見積もりの曲がり具合の補正(測って決めた)
        self.N, self.n = F.shape
        blocks = [(c, k[q:q + B]) for c in range(10) for k in [np.flatnonzero(y == c)] for q in range(0, len(k), B)]
        self.nb = len(blocks)
        self.label = np.array([c for c, _ in blocks], np.int32)
        self.count = np.array([len(k) for _, k in blocks], np.int32)
        self.F = np.zeros((self.n, self.nb * B), np.float32)
        for b, (_, k) in enumerate(blocks):
            self.F[:, b * B:b * B + len(k)] = F[k].T
        self.C = np.ascontiguousarray(TABLE.T, np.float32)
        self.Zn = np.zeros((self.nb, 10, B), np.float32)
        self.Pn = np.zeros((self.nb, 11, B), np.float32)


class Walker:
    """種の組を1つ持ち、決めた温度で動かす"""

    def __init__(self, problem, pick, scale, seed):
        p = self.problem = problem
        self.pick = np.array(pick, np.int32)
        self.scale = np.array([scale], np.float32)
        self.rng = np.array([(seed + 1) * 0x9E3779B97F4A7C15 % 2 ** 64 | 1], np.uint64)
        self.moves = np.zeros(2, np.int32)
        Z = p.F.T @ (self.scale[0] * p.C[:, self.pick]).T
        self.Z = np.ascontiguousarray(Z.reshape(p.nb, B, 10).transpose(0, 2, 1), np.float32)
        e = np.exp(self.Z - self.Z.max(1, keepdims=True))
        self.P = np.ones((p.nb, 11, B), np.float32)
        self.P[:, :10] = e / e.sum(1, keepdims=True)
        self.H = np.zeros((p.n, 10, 10), np.float32)
        self.Q = np.zeros((p.n, p.C.shape[1]), np.float32)
        self.age = np.zeros(p.n, np.int32)

    def run(self, T, steps):
        p = self.problem
        self.loss = p.mcmc(p.nb, p.N, p.n, p.C.shape[1], p.label, p.count, p.smooth, p.curve, p.F, p.C, LIMIT,
                           self.pick, self.scale, self.Z, self.P, p.Zn, p.Pn, self.H, self.Q, self.age,
                           T, steps, self.rng, self.moves)
        return self.loss


def explore(a):
    """1: 温度の違う探索を入れ替えながら走らせ、損失が 0.2 を下回った組をすべて返す"""
    seed, seconds = a
    rng, begin = np.random.default_rng(seed), time.time()
    temps = np.geomspace(6e-4, 6e-3, 12)
    walkers = [Walker(coarse, rng.integers(0, LIMIT), 1., seed * 100 + r) for r in range(len(temps))]
    for w, T in zip(walkers, temps):
        for t in np.geomspace(3e-2, T, 30):
            w.run(t, 100)
    found, turn = {}, 0
    while time.time() - begin < seconds:
        for w, T in zip(walkers, temps):
            if w.run(T, 48) < .2:
                found[tuple(w.pick.tolist())] = w.loss
        for r in range(turn % 2, len(temps) - 1, 2):  # 隣の温度と入れ替える
            u, v = walkers[r], walkers[r + 1]
            if np.log(rng.random()) < (1 / temps[r] - 1 / temps[r + 1]) * (u.loss - v.loss):
                walkers[r], walkers[r + 1] = v, u
        turn += 1
    return found


def refine(a):
    """2: 温度を下げながら、なめらかにした間違い率を下げる"""
    seed, pick = a
    w, best = Walker(fine, pick, SHARPNESS, seed), (9., None)
    for T in np.geomspace(6e-4, 1e-4, 12):
        if w.run(T, 333) < best[0]:
            best = w.loss, w.pick.tolist()
    return best


def main():
    global coarse, fine
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--seconds", type=float, default=200)
    ap.add_argument("--starts", type=int, default=400)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    with gzip.open(a.images) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(a.labels) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)

    fork, cores = multiprocessing.get_context("fork"), os.cpu_count()
    order = np.random.default_rng(0).permutation(len(X))
    with fork.Pool(cores) as pool:
        F = np.array(pool.map(features, X[order], chunksize=250), np.float32)
    F, y = F / F[:15000].std(), y[order]
    mcmc = load_mcmc()
    coarse, fine = Problem(mcmc, F[:15000], y[:15000], 0), Problem(mcmc, F[:50000], y[:50000], 1)
    with fork.Pool(cores) as pool:
        found = {}
        for r in pool.imap(explore, [(a.seed + k, a.seconds) for k in range(cores)], chunksize=1):
            print(f"1: {len(r)} seed sets, best loss {min(r.values(), default=np.nan):.4f}", flush=True)
            found.update(r)
        if not found:
            sys.exit("no seed set reached a loss of 0.2; increase --seconds")
        picks = sorted(found, key=found.get)
        half = a.starts // 2  # 半分は損失の小さい順、残りは無作為に選ぶ
        rest = np.random.default_rng(0).permutation(len(picks[half:]))[:a.starts - half]
        starts = picks[:half] + [picks[half + k] for k in rest]
        loss, seeds = min(pool.imap_unordered(refine, enumerate(starts), chunksize=4))
    accuracy = 100 * ((F[50000:] @ TABLE[seeds]).argmax(1) == y[50000:]).mean()
    print("SEEDS =", seeds)
    print(f"2: smoothed error {loss:.5f}, validation accuracy {accuracy:.2f}%")


if __name__ == "__main__":
    main()
