"""Usage: python evaluate.py IMAGES.gz LABELS.gz   (MNIST idx files)"""
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
from tane24_240bit import classify

with gzip.open(sys.argv[1]) as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
with gzip.open(sys.argv[2]) as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8)

correct = sum(classify(x) == y for x, y in zip(images, labels))
print(f"{correct} / {len(labels)} = {100 * correct / len(labels):.2f}%")
