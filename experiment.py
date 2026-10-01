"""Step 2: which preprocessing + model recognises handwritten digits best?

    ./venv/bin/python experiment.py

Every model trains on the 60,000 training images and is scored once on the official 10,000 test images.
Preprocessing: raw 0-255 pixels | scaled to 0-1 | deskewed (+ scaled) | deskewed + PCA to 50 dimensions.
Models: logistic regression, k-nearest neighbours (k=3), random forest, SVM (RBF kernel), a neural net (one hidden
layer, 256 units), and a small convolutional net (PyTorch). Settings are common defaults, fixed in advance.
results/grid.csv, results/cnn_predictions.npy
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from prep import HERE, deskew_all, load, scale


def views(xtr, xte):
    raw_tr, raw_te = xtr.reshape(len(xtr), -1).astype(np.float32), xte.reshape(len(xte), -1).astype(np.float32)
    sc_tr, sc_te = raw_tr / 255, raw_te / 255
    ds_tr, ds_te = deskew_all(xtr).reshape(len(xtr), -1) / 255, deskew_all(xte).reshape(len(xte), -1) / 255
    pca = PCA(50, random_state=0).fit(ds_tr)
    return {"raw 0-255": (raw_tr, raw_te), "scaled 0-1": (sc_tr, sc_te), "deskewed": (ds_tr, ds_te),
            "deskewed + PCA 50": (pca.transform(ds_tr), pca.transform(ds_te))}


SKLEARN = {
    "Logistic regression": (lambda: LogisticRegression(max_iter=300), ["raw 0-255", "scaled 0-1", "deskewed"]),
    "k-nearest neighbours (k=3)": (lambda: KNeighborsClassifier(3, n_jobs=-1), ["scaled 0-1", "deskewed", "deskewed + PCA 50"]),
    "Random forest (300 trees)": (lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0), ["scaled 0-1", "deskewed"]),
    "SVM, RBF kernel": (lambda: SVC(C=5, gamma="scale"), ["deskewed + PCA 50"]),
    "Neural net (1 hidden layer)": (lambda: MLPClassifier((256,), max_iter=40, early_stopping=True, random_state=0), ["scaled 0-1", "deskewed"]),
}


class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(64 * 7 * 7, 128), torch.nn.ReLU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(128, 10))

    def forward(self, x):
        return self.f(x)


def cnn(xtr, ytr, xte, epochs=6, seed=0):
    torch.manual_seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = CNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.tensor(xtr.reshape(-1, 1, 28, 28), dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.long)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X)).split(128):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(X[idx].to(dev)), Y[idx].to(dev))
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        T = torch.tensor(xte.reshape(-1, 1, 28, 28), dtype=torch.float32)
        return torch.cat([net(b.to(dev)).argmax(1).cpu() for b in T.split(1000)]).numpy()


def main():
    xtr, ytr, xte, yte = load()
    v = views(xtr, xte)
    rows = []
    for name, (make, preps) in SKLEARN.items():
        for p in preps:
            t = time.time()
            pred = make().fit(v[p][0], ytr).predict(v[p][1])
            rows.append({"model": name, "preprocessing": p, "accuracy": float((pred == yte).mean()), "seconds": round(time.time() - t, 1)})
            print(rows[-1], flush=True)
    for p in ["scaled 0-1", "deskewed"]:
        t = time.time()
        pred = cnn(v[p][0], ytr, v[p][1])
        rows.append({"model": "Convolutional net (PyTorch)", "preprocessing": p, "accuracy": float((pred == yte).mean()), "seconds": round(time.time() - t, 1)})
        print(rows[-1], flush=True)
        if p == "scaled 0-1":
            np.save(HERE / "results" / "cnn_predictions.npy", pred)
    pd.DataFrame(rows).to_csv(HERE / "results" / "grid.csv", index=False)


if __name__ == "__main__":
    (HERE / "results").mkdir(exist_ok=True)
    main()
