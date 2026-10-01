"""Step 4: charts (charts/*.png).

    ./venv/bin/python charts.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from prep import HERE, deskew, load

INK, DIM, GRID, BG = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b"
COLORS = {"raw 0-255": "#5c5c5a", "scaled 0-1": "#8fb8e8", "deskewed": "#3987e5", "deskewed + PCA 50": "#d95926"}
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
    "axes.titlelocation": "left", "axes.titlepad": 12,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "charts" / name, dpi=150)
    plt.close(fig)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    g = pd.read_csv(HERE / "results" / "grid.csv")
    models = list(dict.fromkeys(g["model"]))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, m in enumerate(models):
        rows = g[g["model"] == m]
        ax.plot(rows["accuracy"], [i] * len(rows), color="#2a2a2a", linewidth=1, zorder=1)
        for _, r in rows.iterrows():
            ax.scatter(r["accuracy"], i, s=70, color=COLORS[r["preprocessing"]], zorder=3, edgecolor=BG, linewidth=1.5)
    for p, c in COLORS.items():
        ax.scatter([], [], color=c, s=60, label=p)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, labelcolor=INK, loc="lower left", fontsize=9, ncols=2)
    ax.set_xlabel("accuracy on the 10,000 test images")
    ax.set_title("Same models, different preprocessing: deskewing helps every one")
    save(fig, "01_grid.png")

    xtr, ytr, xte, yte = load()
    pick = [int(np.where(yte == d)[0][k]) for d, k in [(1, 3), (4, 2), (7, 5), (9, 1), (2, 7), (3, 4), (5, 3), (8, 2)]]
    fig, axes = plt.subplots(2, 8, figsize=(10, 3.0))
    for j, i in enumerate(pick):
        for r, img in enumerate([xte[i], deskew(xte[i])]):
            axes[r, j].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([]); axes[r, j].grid(False)
    axes[0, 0].set_ylabel("original", color=DIM)
    axes[1, 0].set_ylabel("deskewed", color=DIM)
    fig.suptitle("Deskewing straightens each digit (shear from its ink's slant)", x=0.01, ha="left", color=INK, fontsize=13)
    save(fig, "02_deskew.png")

    conf = json.loads((HERE / "results" / "confusions.json").read_text())
    pred = np.load(HERE / "results" / "cnn_predictions.npy")
    wrong = conf["wrong_indices"][:24]
    fig, axes = plt.subplots(3, 8, figsize=(10, 4.2))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(xte[i], cmap="gray")
        ax.set_title(f"{yte[i]} → {pred[i]}", fontsize=10, color=INK, loc="center", pad=3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"Some of the CNN's {conf['errors']} mistakes (true → predicted): many are hard for people too",
                 x=0.01, ha="left", color=INK, fontsize=13)
    save(fig, "03_mistakes.png")
    print("charts/01_grid.png, 02_deskew.png, 03_mistakes.png")


if __name__ == "__main__":
    main()
