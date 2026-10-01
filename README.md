# Handwritten digits: preprocessing matters more than the model

The classic MNIST project, focused on preprocessing. The same six models (logistic regression to a convolutional
network) are trained on raw, scaled, deskewed and deskewed + PCA images to see what each step buys. Ends with a
**[draw-a-digit page](https://mrrishit909.github.io/projects/mnist-digits/demo/)** where a small network reads your
handwriting in the browser.

Build log: https://mrrishit909.github.io/projects/mnist-digits/

## Data

MNIST: 60,000 training and 10,000 test images of handwritten digits, 28 × 28 grayscale (Yann LeCun, Corinna Cortes,
Christopher Burges; CC BY-SA 3.0), from the copy Keras hosts (`prep.py` downloads it). Kaggle's "Digit Recognizer" is
the same data as CSV.

## Steps

| Step | File | What it does |
|---|---|---|
| 1 | `prep.py` | scaling to 0–1; **deskewing**: measure each digit's slant from its ink (image moments) and shear it upright |
| 2 | `experiment.py` | 13 preprocessing × model runs, each trained on the 60,000 and scored once on the official 10,000 |
| 3 | `errors.py` | CNN run-to-run noise (3 seeds each), what it confuses, and the small model for the web page |
| 4 | `charts.py`, `demo/`, `check.py` | charts; the drawing page; checks |

## Results (accuracy on the 10,000 test images)

| Model | Raw 0–255 | Scaled 0–1 | Deskewed | Deskewed + PCA 50 |
|---|---:|---:|---:|---:|
| Logistic regression | 92.3% | 92.6% | **95.7%** | |
| k-nearest neighbours (k=3) | | 97.1% | 98.3% | **98.4%** |
| Random forest (300 trees) | | 97.1% | **97.7%** | |
| SVM (RBF kernel) | | | | **98.9%** |
| Neural net (1 hidden layer) | | 98.2% | **98.5%** | |
| Convolutional net (PyTorch) | | 99.07% | **99.21%** | |

- **Deskewing helped every model**, most for the simplest one (+3.1 points for logistic regression). Straightening a slanted
  digit is something a linear model can't learn for itself.
- **PCA to 50 dimensions** kept k-NN's accuracy (98.4%) while making it 14× faster (0.3 s vs 4.5 s).
- **The CNN gains least (+0.1 points), but the gain is real.** Over 3 random seeds each, every deskewed run
  (99.17–99.26%) beat every plain run (99.03–99.13%).
- **What the CNN gets wrong:** 93 of 10,000. Its most common confusions are 7 → 2 (7 times), 9 → 5 and 4 → 9 (5 each), and many
  of those digits are ambiguous to people too.

## The drawing page

A one-hidden-layer network (784 → 128 → 10, 97.9% on the test set) runs in plain JavaScript. The key is preparing
your drawing the way MNIST prepared its digits:
- crop the ink;
- scale it to fit a 20 × 20 box;
- place it in a 28 × 28 frame centred on its centre of mass.

Without that, a good model misreads browser drawings. Weights are stored as 16-bit integers (272 KB instead of
1.9 MB). `check.py` shows the stored model gives 97.93% and agrees with the full-precision model on every test image.
Tested in Chrome by drawing a 1, a 7 and a 4 with the mouse: all read correctly.

## Run it

```
python3 -m venv venv && ./venv/bin/pip install numpy pandas scikit-learn matplotlib torch
./venv/bin/python experiment.py && ./venv/bin/python errors.py && ./venv/bin/python charts.py && ./venv/bin/python check.py
```
About 5 minutes on an M3 Pro (the CNN uses the Apple GPU via MPS).

## Not done

- Settings are common defaults fixed in advance, not tuned. Tuning or data augmentation would add a little, especially
  to the CNN (~99.5%+ is typical).
- The drawing page uses the small network, not the CNN, to keep it light; mouse handwriting differs from 1990s pen on paper.
