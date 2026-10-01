"""Loading and preprocessing for MNIST (60,000 training and 10,000 test images of handwritten digits, 28 x 28).

Data: Yann LeCun, Corinna Cortes and Christopher Burges, the MNIST database (CC BY-SA 3.0), via the copy Keras
hosts at storage.googleapis.com. Kaggle's "Digit Recognizer" is the same data in CSV form.
"""
import ssl
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load():
    path = HERE / "data" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
        path.write_bytes(urllib.request.urlopen(URL, context=ctx, timeout=120).read())
    d = np.load(path)
    return d["x_train"], d["y_train"], d["x_test"], d["y_test"]


def scale(x):
    """0-255 ink values -> 0-1. Many models (and optimisers) behave badly on the raw range."""
    return x.astype(np.float32) / 255.0


def deskew(img):
    """Straighten a slanted digit: shear it so its ink's covariance has no x-y slant (moments method, LeCun et al.)."""
    img = img.astype(np.float32)
    total = img.sum()
    if total == 0:
        return img
    rows, cols = np.mgrid[:28, :28]
    cy, cx = (rows * img).sum() / total, (cols * img).sum() / total
    var_y = ((rows - cy) ** 2 * img).sum() / total
    cov = ((rows - cy) * (cols - cx) * img).sum() / total
    skew = cov / var_y if var_y > 0 else 0.0
    # output pixel (r, c) takes the input at column c + skew * (r - centre): sample with bilinear interpolation
    src_c = cols + skew * (rows - 14.0) + (cx - 14.0)
    src_r = rows + (cy - 14.0)
    c0, r0 = np.floor(src_c).astype(int), np.floor(src_r).astype(int)
    fc, fr = src_c - c0, src_r - r0
    out = np.zeros_like(img)
    for dr, dc, w in [(0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)]:
        rr, cc = r0 + dr, c0 + dc
        ok = (rr >= 0) & (rr < 28) & (cc >= 0) & (cc < 28)
        out[ok] += w[ok] * img[rr[ok], cc[ok]]
    return out


def deskew_all(x):
    return np.stack([deskew(i) for i in x])
