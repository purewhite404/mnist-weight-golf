# mnist-weight-golf

English | [日本語](README.ja.md)

An MNIST digit classifier with only **200 bits of learned weights**.

| Measured on | Accuracy |
|---|---|
| MNIST test set (10,000), for comparison with other entries | **95.50%** |
| 50,000 QMNIST images that are not in MNIST | **95.00%** |

The second number is the better guide to accuracy on new images, which is probably right around 95%. Neither set was used to choose the seeds, and both were scored after the seeds were fixed. Scores on both had been checked while choosing features for earlier versions.

## What the 200 bits are

The classifier multiplies 24 features by 240 weights. The weights are not stored: each feature has one seed that generates its 10 weights, one per digit.

**8 seeds × 9 bits + 16 seeds × 8 bits = 200 bits**

The 9-bit seeds go to the 8 features whose waves make one vertical cycle.

Only the seeds are counted. The code and hand-chosen settings are not, so this is a different measure from byte golf, where the whole program counts.

## How it works

1. **Normalize:** center the digit, remove its slant, and adjust its height and width.
2. **Smooth:** blur lightly and raise pixel values to the power 0.7.
3. **Find stroke directions:** square the complex gradient but keep its original magnitude, so the two edges of a stroke reinforce each other.
4. **Keep coarse patterns:** multiply by slow waves and sum, giving 24 values. The base wavelengths are 26 pixels vertically and 50 horizontally.
5. **Classify:** generate the weights from the seeds and pick the digit with the highest score.

The whole classifier is in [`models/mnist_200bit.py`](models/mnist_200bit.py).

## Run it

Download `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`, then:

```bash
pip install numpy scipy
python evaluate.py t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz
```

To search for new seeds, use the training files. This needs a C compiler and takes about six minutes on two cores:

```bash
python search/search_seeds.py train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
```

The search first collects candidates on 15,000 training images, then lowers a smoothed error rate on 50,000, and finally picks the set that gets the most of those 50,000 right. The other 10,000 are only for checking. Results can vary: of two runs of this script, one found the published seeds and the other did not.

## What this builds on

| Source | What was taken from it |
|---|---|
| [Miles Cranmer's 154-byte classifier](https://x.com/MilesCranmer/status/2137236204248764563), the starting point | Low-frequency Fourier features of image gradients, with a linear classifier; generating weights from short codes by integer overflow |
| The Jelly entries [mnist-jelly-golf](https://github.com/bookworm1000-cyber/mnist-jelly-golf) and [mnist-golf](https://github.com/morshalevz/mnist-golf), which the first one follows | Blurring, compressing pixel values, squaring the complex gradient, and using a fixed set of low frequencies |

The first target was the 302 bits of [mnist-78](https://github.com/AngadBasandrai/mnist-78). Slant removal is a common MNIST preprocessing step. The main choices made here were one 8- to 10-bit seed per feature, which 24 waves to use, the height and width adjustment, and the seed search.

## Other entries

Scores for other entries are as reported by their authors on December 31, 2026. I have not rerun them, and the list may be incomplete.

| Entry | Method | Learned bits | MNIST test |
|---|---|---|---|
| **This repository** | Learned weights | **200** | **95.50%** |
| Earlier version of this repository | Learned weights | 208 | 95.36% |
| Earlier version of this repository | Learned weights | 240 | 96.13% |
| [Ring46](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26) | Learned weights | 260 | 95.74% |
| [mnist-78](https://github.com/AngadBasandrai/mnist-78) | Learned weights | 302 | 95.08% |
| [StrokeSum](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/27) | One pen stroke per digit | 112 | 95.36% |
| [Scribble](https://github.com/Karaoki15/scribble) | One pen stroke per digit | 120 | 95.58% |

The pen-stroke method needs fewer learned bits. More entries are on the [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench).

## More

[`HISTORY.ja.md`](HISTORY.ja.md) is the full experiment log in Japanese, including what did not work. `models/` also has the earlier versions, including [`mnist_240bit_golf.py`](models/mnist_240bit_golf.py), the 240-bit classifier in 530 bytes of NumPy.

Developed with Claude. Released under the [MIT License](LICENSE).
