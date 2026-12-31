"""Usage: python evaluate.py IMAGES.gz LABELS.gz [MODEL]   (MNIST idx files; MODEL is a file name in models/)"""
import gzip
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
name = sys.argv[3] if len(sys.argv) > 3 else "mnist_240bit"
model = importlib.import_module(name.removesuffix(".py"))
classify = model.f if name.endswith(("_golf", "_golf.py")) else model.classify

with gzip.open(sys.argv[1]) as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
with gzip.open(sys.argv[2]) as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8)

correct = sum(classify(x) == y for x, y in zip(images, labels))
print(f"{correct} / {len(labels)} = {100 * correct / len(labels):.2f}%")
