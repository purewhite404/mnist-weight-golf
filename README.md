# mnist-weight-golf

English | [日本語](README.ja.md)

An MNIST digit classifier with only **240 bits of learned weights**.

| Measured on | Accuracy |
|---|---|
| MNIST test set, for comparison with other entries | **96.13%** |
| 30,000 images never scored during development | **95.44%** |

The second number is the better guide to accuracy on new images. Test scores were checked while choosing the features, so the first may be slightly optimistic. The 30,000 images come from the MNIST training set. They were not used to search for or select the seeds, and were scored once, after the classifier was fixed. They were used as training data in some early feature experiments and in setting two size constants, so they are not completely untouched.

## What the 240 bits are

The classifier multiplies 24 features by 240 weights. The weights are not stored: each feature has one 10-bit seed that generates its 10 weights, one per digit.

**24 seeds × 10 bits = 240 bits**

Only the seeds are counted. The code and hand-chosen settings are not, so this is a different measure from byte golf, where the whole program counts.

## How it works

1. **Normalize:** center the digit, remove its slant, and adjust its height and width.
2. **Smooth:** blur lightly and raise pixel values to the power 0.7.
3. **Find stroke directions:** square the complex gradient, so the two edges of a stroke reinforce each other.
4. **Keep coarse patterns:** take a Fourier transform and keep 24 low-frequency values.
5. **Classify:** generate the weights from the seeds and pick the digit with the highest score.

The whole classifier is in [`models/mnist_240bit.py`](models/mnist_240bit.py). [`models/mnist_240bit_golf.py`](models/mnist_240bit_golf.py) is a 530-byte version that needs only NumPy. It reads the image from `X` and leaves the digit in `p`.

## Run it

Download `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`, then:

```bash
pip install numpy scipy
python evaluate.py t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz
```

To search for new seeds, use the training files. This needs a C compiler and takes about three minutes:

```bash
python search/search_seeds.py train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
```

The search uses simulated annealing on 15,000 training images and validates on another 10,000. Results vary from run to run.

## What this builds on

| Source | What was taken from it |
|---|---|
| [Miles Cranmer's 154-byte classifier](https://x.com/MilesCranmer/status/2137236204248764563), the starting point | Low-frequency Fourier features of image gradients, with a linear classifier; generating weights from short codes by integer overflow |
| The Jelly entries [mnist-jelly-golf](https://github.com/bookworm1000-cyber/mnist-jelly-golf) and [mnist-golf](https://github.com/morshalevz/mnist-golf), which the first one follows | Blurring, compressing pixel values, squaring the complex gradient, and using a fixed set of low frequencies |

The first target was the 302 bits of [mnist-78](https://github.com/AngadBasandrai/mnist-78). Slant removal is a common MNIST preprocessing step. The main choices made here were one 10-bit seed per feature, which 24 low-frequency values to keep, and the height and width adjustment.

## Other entries

Scores are as reported by their authors on December 31, 2026. I have not rerun them, and the list may be incomplete.

| Entry | Method | Learned bits | MNIST test |
|---|---|---|---|
| **This repository** | Learned weights | **240** | **96.13%** |
| [Ring46](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26) | Learned weights | 260 | 95.74% |
| [mnist-78](https://github.com/AngadBasandrai/mnist-78) | Learned weights | 302 | 95.08% |
| [StrokeSum](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/27) | One pen stroke per digit | 112 | 95.36% |
| [Scribble](https://github.com/Karaoki15/scribble) | One pen stroke per digit | 120 | 95.58% |

The pen-stroke method needs fewer learned bits. More entries are on the [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench).

## More

[`HISTORY.ja.md`](HISTORY.ja.md) is the full experiment log in Japanese, including what did not work. `models/` also has the earlier versions.

Developed with Claude. Released under the [MIT License](LICENSE).
