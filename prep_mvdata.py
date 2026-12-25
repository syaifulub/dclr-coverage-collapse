"""Convert two multi-view benchmarks of the mvdata collection (Li et al., AAAI 2015; github.com/yeqinglee/mvdata)
to the folder format of run_embeddings.load (labels.npy, view_<name>.npy):
  Caltech101-all.mat: 9144 images, 102 classes, six hand-crafted views (Gabor, wavelet moments, CENTRIST, HOG, GIST, LBP)
  NUSWIDEOBJ.mat:     30000 web images, 31 classes, five views (CH, CM, CORR, EDH, WT)
  python prep_mvdata.py <folder with the .mat files> <output root>
"""
import sys, os, numpy as np, scipy.io as sio

SETS = {"Caltech101-all.mat": ("mv_caltech101", ["gabor", "wm", "centrist", "hog", "gist", "lbp"]),
        "NUSWIDEOBJ.mat": ("mv_nuswide", ["ch", "cm", "corr", "edh", "wt"])}
src, root = sys.argv[1], sys.argv[2]
for f, (name, views) in SETS.items():
    m = sio.loadmat(os.path.join(src, f)); X = np.ravel(m["X"]); Y = np.ravel(m["Y"])
    _, y = np.unique(Y, return_inverse=True)
    out = os.path.join(root, name); os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "labels.npy"), y.astype(np.int64))
    for k, (v, nm) in enumerate(zip(X, views)):
        v = np.asarray(v.toarray() if hasattr(v, "toarray") else v, dtype=np.float32)
        np.save(os.path.join(out, f"view_{k}{nm}.npy"), v)
    print(name, len(y), "classes", y.max() + 1, "views", [np.load(os.path.join(out, f"view_{k}{nm}.npy")).shape[1] for k, nm in enumerate(views)])
