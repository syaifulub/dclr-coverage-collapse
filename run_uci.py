"""Eight UCI datasets. Usage: python run_uci.py <root of uci_8_datasets> Glass Vowel ...
Protocol: 10 stratified 70/30 outer splits. Datasets with more than MAX_N samples are
evaluated on a fresh stratified subsample of MAX_N observations in every outer split.
Exact empirical kernel maps are used when the (outer) training set has at most
EXACT_MAX observations; otherwise a Nystroem map with N_LANDMARKS landmarks per kernel
is used for all kernel-based methods (RBF-SVC always uses the exact RBF kernel)."""
import sys
from uci8 import load
from run import run
MAX_N, EXACT_MAX, N_LANDMARKS = 2000, 800, 400
METHODS = ["RBF-SVC", "AvgMKL-SVC", "AlignMKL-SVC", "Shared-MVK", "Indep-LR",
           "Random-CLR", "DCLR", "DCLR-B", "DCLR-J"]
root = sys.argv[1]
for name in sys.argv[2:]:
    X, y, spec = load(name, root)
    n_tr = 0.7 * min(len(y), MAX_N)
    run(name, X, y, spec, n_splits=10, methods=METHODS, out="results_uci.jsonl", max_n=MAX_N,
        nyst=None if n_tr <= EXACT_MAX else N_LANDMARKS)
