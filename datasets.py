"""Datasets. Offline: Iris, Wine, Digits, Digits-MV (three handcrafted views of
the 8x8 digits). UCI loaders are provided for the authors' own runs."""
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_digits


def _spec_single(d):
    return [("rbf", 1.0 / d, None), ("lin", None, None), ("poly", 1.0 / d, None)]


def iris():
    X, y = load_iris(return_X_y=True); return X, y, _spec_single(X.shape[1])


def wine():
    X, y = load_wine(return_X_y=True); return X, y, _spec_single(X.shape[1])


def digits():
    X, y = load_digits(return_X_y=True); X = X[:, X.std(0) > 0]
    return X, y, _spec_single(X.shape[1])


def digits_views():
    """Three representations: raw pixels, gradient-orientation histograms
    (4 cells x 8 bins) and row/column/diagonal intensity profiles."""
    X, y = load_digits(return_X_y=True)
    img = X.reshape(-1, 8, 8)
    gy, gx = np.gradient(img, axis=(1, 2))
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % (2 * np.pi))
    b = np.minimum((ang / (2 * np.pi) * 8).astype(int), 7)
    hog = np.zeros((len(X), 4, 8))
    for ci, (r, c) in enumerate([(0, 0), (0, 4), (4, 0), (4, 4)]):
        mb, bb = mag[:, r:r + 4, c:c + 4].reshape(len(X), -1), b[:, r:r + 4, c:c + 4].reshape(len(X), -1)
        for k in range(8):
            hog[:, ci, k] = (mb * (bb == k)).sum(1)
    hog = hog.reshape(len(X), -1)
    prof = np.hstack([img.sum(2), img.sum(1),
                      np.stack([np.trace(img, k, axis1=1, axis2=2) for k in range(-3, 4)], 1)])
    pix = X[:, X.std(0) > 0]
    Xall = np.hstack([pix, hog, prof])
    i0, i1 = pix.shape[1], pix.shape[1] + hog.shape[1]
    views = [np.arange(0, i0), np.arange(i0, i1), np.arange(i1, Xall.shape[1])]
    spec = [("rbf", 1.0 / len(v), v) for v in views]
    return Xall, y, spec


def uci_csv(path, label_col=-1, sep=",", drop_cols=()):
    """Generic loader for UCI files (e.g. glass.data, pendigits.tra/.tes,
    letter-recognition.data, segment, satimage, vehicle, yeast)."""
    raw = np.genfromtxt(path, delimiter=None if sep == " " else sep, dtype=str)
    lab = raw[:, label_col]
    keep = [j for j in range(raw.shape[1]) if j not in drop_cols and j != (label_col % raw.shape[1])]
    X = raw[:, keep].astype(float)
    _, y = np.unique(lab, return_inverse=True)
    return X, y, _spec_single(X.shape[1])


REAL = dict(Iris=iris, Wine=wine, Digits=digits, **{"Digits-MV": digits_views})
