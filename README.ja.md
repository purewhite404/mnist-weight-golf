# mnist-weight-golf

[English](README.md) | 日本語

学習で決めた重みが**240ビット**だけの、手書き数字（MNIST）分類器です。

| 測った画像 | 正解率 |
|---|---|
| MNISTのテスト（ほかの記録との比較用） | **96.13%** |
| 開発中に一度も採点しなかった3万枚 | **95.44%** |

新しい画像での実力に近いのは、2つ目の数字です。特徴を選ぶときにテストの点も見ていたので、1つ目は少し高めかもしれません。3万枚はMNISTの学習用画像の一部です。種探しにも特徴選びにも使わず、分類器を固定したあとに1回だけ採点しました。

## 240ビットの中身

24個の特徴に240個の重みを掛けて分類します。重みそのものは保存しません。特徴ごとに10ビットの種が1つあり、そこから数字0〜9用の重み10個を作ります。

**種24個 × 10ビット ＝ 240ビット**

数えているのは種だけです。コードや、人が決めた設定は含みません。プログラム全体の短さを競うバイト数の記録とは、数え方が違います。

## 仕組み

1. **形をそろえる：** 字を中央に寄せ、傾きを直し、縦横の大きさを調整する。
2. **なめらかにする：** 軽くぼかし、画素の値を0.7乗する。
3. **線の向きを取り出す：** 縦横の微分を複素数にして2乗する。線の両側のふちが打ち消し合わず、強め合う。
4. **大まかな模様だけ残す：** フーリエ変換し、低い周波数の値を24個だけ使う。
5. **分類する：** 種から重みを作り、点数が一番高い数字を答える。

分類器の全体は [`models/mnist_240bit.py`](models/mnist_240bit.py) にあります。同じ分類器を573バイトに縮めた版が [`models/mnist_240bit_golf.py`](models/mnist_240bit_golf.py) です。

## 動かし方

`t10k-images-idx3-ubyte.gz` と `t10k-labels-idx1-ubyte.gz` をダウンロードして、次を実行します。

```bash
pip install numpy scipy
python evaluate.py t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz
```

新しい種を探すには、学習用のファイルを使います。Cコンパイラが必要で、3分ほどかかります。

```bash
python search/search_seeds.py train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
```

学習用画像15,000枚で焼きなまし法を使って探し、別の10,000枚で検証します。結果は毎回少し変わります。

## 参考にしたもの

| 参考にした先 | 取り入れたこと |
|---|---|
| [Miles Cranmerさんの154バイト版](https://x.com/MilesCranmer/status/2137236204248764563)（出発点） | 画像の微分をフーリエ変換し、低い周波数の値を足し合わせて分類すること。短い符号から、整数の桁あふれで重みを作ること |
| Jelly版の [mnist-jelly-golf](https://github.com/bookworm1000-cyber/mnist-jelly-golf) と、その元になった [mnist-golf](https://github.com/morshalevz/mnist-golf) | ぼかし、画素の値の圧縮、複素数にした微分の2乗、使う低い周波数を固定すること |
| [Ring46](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26) | 今の比較相手。重みを学習する方式で見つかった公開記録の最小で、260ビット。最初の目標は [mnist-78](https://github.com/AngadBasandrai/mnist-78) の302ビットだった |

傾き直しは、MNISTでよく使われる前処理です。ここで主に工夫したのは、特徴1個につき10ビットの種を使うこと、低い周波数のうちどの24個を残すか、縦横の大きさの調整です。

## ほかの記録

2026年12月31日時点で、作者が報告している値です。手元では確かめておらず、抜けている記録もありえます。

| 記録 | 方式 | 学習で決めたビット数 | MNISTのテスト |
|---|---|---|---|
| **このリポジトリ** | 重みを学習 | **240** | **96.13%** |
| [Ring46](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/26) | 重みを学習 | 260 | 95.74% |
| [mnist-78](https://github.com/AngadBasandrai/mnist-78) | 重みを学習 | 302 | 95.08% |
| [StrokeSum](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/27) | 数字ごとに線を1本選ぶ | 112 | 95.36% |
| [Scribble](https://github.com/Karaoki15/scribble) | 数字ごとに線を1本選ぶ | 120 | 95.58% |

線を選ぶ方式のほうが、学習で決めるビット数は少なく済みます。ほかの記録は [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench) にあります。

## そのほか

うまくいかなかったものも含む全記録は [`HISTORY.ja.md`](HISTORY.ja.md) にあります。`models/` には以前の版も入っています。

Claudeと一緒に開発しました。ライセンスは [MIT](LICENSE) です。
