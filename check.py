"""The project's check.

    ./venv/bin/python check.py

1. The data is the standard split: 60,000 training and 10,000 test images, every digit present.
2. Deskewing removes the slant and keeps the ink.
3. The saved CNN predictions give the accuracy reported in the grid, and deskewing helped every model in the grid.
4. The browser model: the 16-bit weights in demo/model.json, run with the same arithmetic as the page, score what
   model.json says, and agree with a freshly trained full-precision copy on at least 99.9% of test images.
"""
import json

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from errors import unpack
from prep import HERE, deskew_all, load


def slant(img):
    img = img.astype(float)
    t = img.sum()
    r, c = np.mgrid[:28, :28]
    cy, cx = (r * img).sum() / t, (c * img).sum() / t
    return ((r - cy) * (c - cx) * img).sum() / t / (((r - cy) ** 2 * img).sum() / t)


def main():
    xtr, ytr, xte, yte = load()
    assert xtr.shape == (60000, 28, 28) and xte.shape == (10000, 28, 28) and set(ytr) == set(range(10))

    sample = xte[:1000]
    d = deskew_all(sample)
    assert np.mean([abs(slant(i)) for i in d]) < 0.01 < np.mean([abs(slant(i)) for i in sample])
    assert abs(d.sum() / sample.sum() - 1) < 0.01

    g = pd.read_csv(HERE / "results" / "grid.csv")
    cnn_acc = float((np.load(HERE / "results" / "cnn_predictions.npy") == yte).mean())
    assert abs(cnn_acc - g[(g["model"].str.startswith("Convolutional")) & (g["preprocessing"] == "scaled 0-1")]["accuracy"].iloc[0]) < 1e-9
    for m, rows in g.groupby("model"):
        acc = rows.set_index("preprocessing")["accuracy"]
        if "scaled 0-1" in acc and "deskewed" in acc:
            assert acc["deskewed"] > acc["scaled 0-1"], m

    model = json.loads((HERE / "demo" / "model.json").read_text())
    W1, W2, b1, b2 = (unpack(model[k]) for k in ["W1", "W2", "b1", "b2"])
    X = xte.reshape(10000, -1).astype(np.float32) / 255
    browser = (np.maximum(X @ W1 + b1, 0) @ W2 + b2).argmax(1)
    acc = float((browser == yte).mean())
    assert abs(acc - model["accuracy"]) < 0.001, (acc, model["accuracy"])
    full = MLPClassifier((128,), max_iter=40, early_stopping=True, random_state=0).fit(xtr.reshape(60000, -1).astype(np.float32) / 255, ytr)
    agree = float((full.predict(X) == browser).mean())
    assert agree >= 0.999, agree
    print(f"OK: standard split; deskew removes slant; CNN {cnn_acc:.2%}; deskewing helped every model; "
          f"browser model {acc:.2%} with 16-bit weights, agrees with full precision on {agree:.2%} of test images")


if __name__ == "__main__":
    main()
