"""Step 3: what the best model gets wrong, how much is noise, and the small model for the browser demo.

    ./venv/bin/python errors.py

1. CNN run-to-run noise: 3 seeds each on scaled and deskewed images (is deskewing's +0.1 point real for the CNN?).
2. Which digits the CNN confuses, and the misclassified images themselves.
3. The demo model: a one-hidden-layer net (128 units) on scaled pixels, small enough to run in a web page.
results/cnn_seeds.json, results/confusions.json, demo/model.json
"""
import base64
import json

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier

from experiment import cnn
from prep import HERE, deskew_all, load


def pack(a):
    """Store an array as 16-bit integers + one scale (base64): 4x smaller than JSON floats; check.py proves it's harmless."""
    scale = float(np.abs(a).max()) / 32767
    q = np.round(a / scale).astype("<i2")
    return {"shape": list(a.shape), "scale": scale, "data": base64.b64encode(q.tobytes()).decode()}


def unpack(p):
    return np.frombuffer(base64.b64decode(p["data"]), dtype="<i2").astype(np.float64).reshape(p["shape"]) * p["scale"]


def main():
    xtr, ytr, xte, yte = load()
    sc_tr, sc_te = xtr.astype(np.float32) / 255, xte.astype(np.float32) / 255
    ds_tr, ds_te = deskew_all(xtr) / 255, deskew_all(xte) / 255

    seeds = {"scaled 0-1": [], "deskewed": []}
    for s in range(3):
        seeds["scaled 0-1"].append(float((cnn(sc_tr, ytr, sc_te, seed=s) == yte).mean()))
        seeds["deskewed"].append(float((cnn(ds_tr, ytr, ds_te, seed=s) == yte).mean()))
    (HERE / "results" / "cnn_seeds.json").write_text(json.dumps(seeds, indent=2) + "\n")
    print({k: [round(v, 4) for v in vals] for k, vals in seeds.items()})

    pred = np.load(HERE / "results" / "cnn_predictions.npy")
    cm = confusion_matrix(yte, pred)
    off = [(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if i != j and cm[i, j] > 0]
    wrong = np.where(pred != yte)[0]
    (HERE / "results" / "confusions.json").write_text(json.dumps({
        "errors": int(len(wrong)), "top_pairs": [{"true": i, "predicted": j, "count": c} for c, i, j in sorted(off, reverse=True)[:8]],
        "per_digit_accuracy": {str(d): round(float(cm[d, d] / cm[d].sum()), 4) for d in range(10)},
        "wrong_indices": wrong[:40].tolist()}, indent=2) + "\n")
    print(f"CNN errors: {len(wrong)}; top pairs: {sorted(off, reverse=True)[:5]}")

    mlp = MLPClassifier((128,), max_iter=40, early_stopping=True, random_state=0).fit(sc_tr.reshape(len(sc_tr), -1), ytr)
    acc = float((mlp.predict(sc_te.reshape(len(sc_te), -1)) == yte).mean())
    model = {"accuracy": acc, **{name: pack(a) for name, a in zip(["W1", "W2", "b1", "b2"], [*mlp.coefs_, *mlp.intercepts_])}}
    (HERE / "demo").mkdir(exist_ok=True)
    (HERE / "demo" / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    print(f"demo model: {acc:.2%} on the test set")


if __name__ == "__main__":
    main()
