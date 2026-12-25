"""Controlled mechanism studies on synthetic data."""
import sys, numpy as np
from sklearn.datasets import make_classification
from datasets import _spec_single
from run import run

def s1():   # number of classes
    for q in (4, 8, 12, 16, 20):
        X, y = make_classification(n_samples=40 * q, n_features=16, n_informative=8, n_redundant=4,
                                   n_classes=q, n_clusters_per_class=1, class_sep=1.2, random_state=q)
        run(f"S1-q{q}", X, y, _spec_single(16), n_splits=5, out="results_synth.jsonl",
            methods=["Shared-MVK", "Indep-LR", "Random-CLR", "DCLR", "DCLR-J"])

def s2():   # class imbalance
    q = 8
    for rho in (1, 4, 16):
        w = rho ** (-np.arange(q) / (q - 1)); w = w / w.sum()
        X, y = make_classification(n_samples=600, n_features=16, n_informative=8, n_redundant=4,
                                   n_classes=q, n_clusters_per_class=1, class_sep=1.2,
                                   weights=list(w), flip_y=0, random_state=7)
        run(f"S2-rho{rho}", X, y, _spec_single(16), n_splits=10, out="results_synth.jsonl",
            methods=["AvgMKL-SVC", "Shared-MVK", "DCLR", "DCLR-B", "DCLR-J"])

def hetero(delta, n_per=30, seed=0, d=6):
    """q=9 classes in 3 groups; view v separates only the classes of group v."""
    rng = np.random.default_rng(seed)
    q, G = 9, 3
    y = np.repeat(np.arange(q), n_per)
    X = rng.normal(size=(len(y), G * d))
    for v in range(G):
        mu = rng.normal(size=(G, d)); mu = delta * mu / np.linalg.norm(mu, axis=1, keepdims=True)
        for k in range(G):
            X[y == v * G + k, v * d:(v + 1) * d] += mu[k]
    spec = [("rbf", 1.0 / d, np.arange(v * d, (v + 1) * d)) for v in range(G)]
    return X, y, spec

def s3():   # heterogeneous views
    for delta in (1.5, 2.0, 3.0):
        X, y, spec = hetero(delta)
        run(f"S3-delta{delta}", X, y, spec, n_splits=10, out="results_synth.jsonl",
            methods=["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "Random-CLR", "DCLR", "DCLR-A", "DCLR-S", "DCLR-J"])

if __name__ == "__main__":
    for f in sys.argv[1:]:
        globals()[f]()
