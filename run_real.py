import sys
from datasets import REAL
from run import run
for name in sys.argv[2:]:
    X, y, spec = REAL[name]()
    run(name, X, y, spec, n_splits=int(sys.argv[1]), out="results_real.jsonl")
