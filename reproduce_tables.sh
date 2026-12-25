#!/usr/bin/env bash
# Rebuild every table, figure and statistic of the article and its supplement from the split-level results
# stored in this repository. No data download and no training: about one minute on two CPU cores.
# Outputs: LaTeX tables (tab*.tex, table*.tex) and JSON statistics in the repository root, figures and
# summaries in out/, one log per step in out/logs/.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_NUM_THREADS=1
mkdir -p out/logs

step() {   # step <label> <script> [arguments...]
    local label=$1; shift
    printf '%-58s' "$label"
    if python "$@" > "out/logs/$1.log" 2>&1; then echo ok; else echo "FAILED (see out/logs/$1.log)"; exit 1; fi
}

# Article (main text)
step "Tables 4-5: diagnostics and macro-F1, kernel models"      tables2.py
step "Figure 3 (Digits-MV bases) and Figure S4 (mechanisms)"    figures.py
step "Statistics S4.4 / Table S7: network comparisons"          stats_networks.py
step "Tables S23, S30: Caltech101 and NUS-WIDE-Object"          analyze_mv.py
step "Table 6: all multi-branch networks, five settings"        make_net_main_table.py
step "Figure 4: forest plot of the main comparisons"            make_forest_figure.py

# Supplement
step "Table S1: numerical check of the theory"                  verify.py
step "Proposition 1: check of the margin bound"                 verify_margin_bound.py
step "Tables S2-S5, Figures S1-S2: kernel statistics"           stats_tables.py
step "Tables S9-S11, Figure S3: allocation objective, cost"     make_outputs.py
step "Table S6: coverage at other thresholds"                   make_covsens_table.py
step "Table S12: shared-landmark size (printed summary)"        e4_analyze.py
step "Table S13: losses and kernel weights (printed summary)"   analyze_new.py
step "Table S14: few observations, label noise (summary)"       analyze_lc.py
step "Table S15: choice of base kernels (summary)"              analyze_ks.py
step "Table S16: strong kernels, one-vs-one (summary)"          analyze_imp.py
step "Table S17: kernel models on CIFAR-100 embeddings"         analyze_embeddings.py emb_fine emb_coarse
step "Table S18: two hidden layers, tuned"                      analyze_neural2.py
step "Table S19: few observations, networks"                    make_lc_table.py
step "Table S20: separate versus joint training, tuned"         analyze_emb_tuned.py emb_tuned/tuned_fine.jsonl emb_tuned/tuned_coarse.jsonl
step "Table S22: depth versus tuning"                           analyze_depth.py
step "Table S28: networks on the twelve benchmarks"              make_neural_tables.py
step "Tables S24, S29: networks, coverage and embeddings"       analyze_ext.py
if [ -f sens/sens_fine.jsonl ]; then
step "Table S25: hidden width and training length"              analyze_sens.py
fi
echo "Done. Compare the generated tab*.tex with the tables of the article."
