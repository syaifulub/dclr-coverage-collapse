"""Loaders for the eight UCI datasets in their original file formats, as produced
by download_uci_8_datasets.py (folder uci_8_datasets/<Name>/...)."""
import numpy as np
from pathlib import Path
from datasets import _spec_single

def _num(path, sep=None):
    return [l.replace(",", " ").split() if sep is None else l.strip().split(sep)
            for l in open(path) if l.strip()]

def _finish(X, lab):
    X = np.asarray(X, float)
    X = X[:, X.std(0) > 0]                         # drop constant features (e.g. Segment col. 3)
    _, y = np.unique(np.asarray(lab), return_inverse=True)
    return X, y, _spec_single(X.shape[1])

def glass(r):      # Id, 9 features, class in {1,2,3,5,6,7}
    R = _num(r / "Glass/glass.data"); return _finish([x[1:10] for x in R], [x[10] for x in R])
def pendigits(r):  # 16 features, class 0-9; training + test files
    R = _num(r / "Pendigits/pendigits.tra") + _num(r / "Pendigits/pendigits.tes")
    return _finish([x[:16] for x in R], [x[16] for x in R])
def letter(r):     # class letter first, 16 features
    R = _num(r / "Letter/letter-recognition.data"); return _finish([x[1:] for x in R], [x[0] for x in R])
def vowel(r):      # train/test flag, speaker, sex, 10 features, class 0-10
    R = _num(r / "Vowel/vowel-context.data"); return _finish([x[3:13] for x in R], [x[13] for x in R])
def segment(r):    # 19 features, class 1-7
    R = _num(r / "Segment/segment.dat"); return _finish([x[:19] for x in R], [x[19] for x in R])
def satimage(r):   # 36 features, class in {1,2,3,4,5,7}; training + test files
    R = _num(r / "Satimage/sat.trn") + _num(r / "Satimage/sat.tst")
    return _finish([x[:36] for x in R], [x[36] for x in R])
def vehicle(r):    # 18 features, class name; nine files xaa..xai
    R = sum((_num(p) for p in sorted((r / "Vehicle").glob("xa?.dat"))), [])
    return _finish([x[:18] for x in R], [x[18] for x in R])
def yeast(r):      # sequence name, 8 features, class (10 localisation sites)
    R = _num(r / "Yeast/yeast.data"); return _finish([x[1:9] for x in R], [x[9] for x in R])

UCI8 = dict(Glass=glass, Pendigits=pendigits, Letter=letter, Vowel=vowel,
            Segment=segment, Satimage=satimage, Vehicle=vehicle, Yeast=yeast)

def load(name, root="uci_8_datasets"):
    return UCI8[name](Path(root))
