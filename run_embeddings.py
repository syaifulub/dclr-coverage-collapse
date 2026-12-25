"""Deep-embedding experiment (to be run by the authors on their own embeddings).

Each view is the embedding of the same images by a different pretrained network (for example ResNet-50,
ViT-B/16 and CLIP image features of CIFAR-100). One RBF kernel per view (gamma = 1 / d_view, features
standardised), so that each kernel is sufficient on its own, the regime in which complementary allocation is
meant to operate (Supplementary Section S3).

Input folder layout (all .npy, same row order):
    <folder>/labels.npy                 integer class labels 0..q-1, shape (n,)
    <folder>/view_<name>.npy            one file per network, shape (n, d_view), float32/float64
Optional: <folder>/test_idx.npy to fix a test set; otherwise the main protocol's stratified 70/30 splits.

Methods: RBF-SVC (on the concatenated views), Avg-MKL-SVC, Align-MKL-SVC, Shared-MVK, Indep-LR, DCLR-J, and the
neural multi-branch variants of run_neural.py with one branch per view. Large data sets use the main
protocol's subsampling (2000 observations per split) and 400 Nystroem landmarks per kernel.

  python run_embeddings.py <folder> [n_splits]
Writes results_embeddings.jsonl (one line per split and method) and prints mean macro-F1 and coverage.
"""
import sys, os, glob, json
import numpy as np
from run import run
import run_neural as RN


def load(folder):
    y = np.load(os.path.join(folder, "labels.npy")).astype(int)
    files = sorted(glob.glob(os.path.join(folder, "view_*.npy")))
    if len(files) < 2:
        raise SystemExit("need at least two view_*.npy files")
    Xs = [np.load(f).astype(float) for f in files]
    if any(len(X) != len(y) for X in Xs):
        raise SystemExit("every view must have one row per label")
    names = [os.path.basename(f)[5:-4] for f in files]
    X = np.hstack(Xs); cols, start = [], 0
    for V in Xs:
        cols.append(np.arange(start, start + V.shape[1])); start += V.shape[1]
    return X, y, cols, names


if __name__ == "__main__":
    folder = sys.argv[1]; n_splits = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    X, y, cols, names = load(folder)
    spec = [("rbf", 1.0 / len(c), c) for c in cols]
    out = os.path.join(os.getcwd(), "results_embeddings.jsonl")
    print(f"{len(y)} observations, {y.max() + 1} classes, views: {', '.join(names)}")
    run("Embeddings", X, y, spec, n_splits=n_splits, nyst=400 if len(y) > 800 else None,
        methods=["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR", "DCLR-J"],
        out=out, seed0=0, max_n=2000)
    # neural multi-branch variants, one ReLU branch per view
    RN.get_data = lambda name, root: (X, y, spec, 2000, None)
    RN.NSPLIT = n_splits
    RN.run_ds("Embeddings", None, os.path.join(os.getcwd(), "results_embeddings_neural.jsonl"))
    rows = [json.loads(l) for f in ("results_embeddings.jsonl", "results_embeddings_neural.jsonl") for l in open(f)]
    import pandas as pd
    D = pd.DataFrame(rows)
    T = (D.groupby("method")["f1"].mean() * 100).round(2).to_frame("macro-F1 (%)")
    if "coverage" in D:
        T["coverage"] = D.groupby("method")["coverage"].mean().round(2)
    print(T.to_string())
