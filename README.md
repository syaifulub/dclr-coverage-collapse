# Coverage collapse of low-rank output heads: code and results

Code, seeds and split-level results for

> S. Anam, A. Zarkasi, N. E. Zamri, D. M. Mahanani, Z. Md Rodzi, S. A. Mohamed Yusoff. *Coverage Collapse of Low-Rank Output Heads in
> Multiple-Kernel and Multi-Branch Neural Classifiers and Its Remedy by Complementary Output Subspaces.*
> Submitted to Neurocomputing.

Table, figure and section numbers below are those of the submitted article and of its supplementary material
(prefix S). Table numbers inside the docstrings of some scripts refer to earlier drafts; this file gives the
current ones.

## 1. Install

```bash
git clone https://github.com/syaifulub/dclr-coverage-collapse.git && cd dclr-coverage-collapse
python -m venv .venv && source .venv/bin/activate      # Python 3.10 or later; tested with 3.13
pip install -r requirements.txt
```

A CPU is enough. The networks are implemented in NumPy; PyTorch is needed only to extract the CIFAR-100
embeddings (Section 3 below).

## 2. Rebuild every table and figure from the stored results (no download, no training)

```bash
bash reproduce_tables.sh
```

This regenerates the LaTeX tables, the JSON statistics and the data figures from the split-level results in
this repository, one command per item (about one minute on two CPU cores; logs in `out/logs/`). We checked that
every regenerated LaTeX table reproduces the numbers of the submitted article and supplement.

| Article item | Command (run from the repository root) | Reads |
|---|---|---|
| Table 4 (structural diagnostics), Table 5 (macro-F1, kernel models) | `python tables2.py` → `table4.tex`, `table3.tex` | `results_real.jsonl`, `results_uci.jsonl` |
| Figure 3 (Digits-MV output bases); Figure S4 (mechanisms) | `python figures.py` → `out/Figure_3_digitsmv_bases.pdf`, `out/Figure_S4_mechanisms.pdf` | Digits-MV (offline), `results_synth.jsonl` |
| Table 6 (all multi-branch networks, five settings) | `python stats_networks.py && python analyze_mv.py && python make_net_main_table.py` → `tabNetMain.tex` | `uci_all/`, `emb_ext/`, `mv_ext/`, `ogm/` |
| Figure 4 (forest plot) | `python make_forest_figure.py` → `Figure_forest.pdf` | `net_stats.json`, `mv_stats.json` |
| Proposition 1 (coverage bounds the margin): numerical check | `python verify_margin_bound.py` | none |
| Table S1 (numerical check of the theory) | `python verify.py` | none |
| Tables S2-S5, Figures S1-S2 (statistics of the kernel models) | `python stats_tables.py` → `tabC1-4.tex`, `out/Figure_S1.pdf`, `out/Figure_S2.pdf` | `stats_per_setting.json`, `stats_across.json` |
| Table S6 (coverage at other thresholds) | `python make_covsens_table.py` → `tabCovSens.tex` | `uci_all/cov_sens.json` |
| Table S7 (tests for all network comparisons) | `python stats_networks.py` → `tabNetStats.tex`, `net_stats.json` | as Table 6 |
| Tables S9-S11, Figure S3 (allocation objective, validation-driven allocation, deployment cost) | `python make_outputs.py` → `tabE1-3.tex`, `fig_link.png` | `results_link_*.jsonl`, `results_eff_*.jsonl` |
| Table S12 (shared landmarks) | `python e4_analyze.py` → `e4_summary.csv` | `results_e4_*.jsonl` |
| Table S13 (squared loss, learned kernel weights) | `python analyze_new.py` | `results_ls_*.jsonl` |
| Table S14 (few observations, label noise; kernels) | `python analyze_lc.py` → `lc_summary.csv` | `results_lc_*.jsonl` |
| Table S15 (choice of base kernels) | `python analyze_ks.py` → `ks_summary.csv` | `results_ks_*.jsonl` |
| Table S16 (strong kernels, one-vs-one) | `python analyze_imp.py` → `imp_summary_*.csv` | `results_imp_*.jsonl` |
| Table S17 (kernel models on CIFAR-100 embeddings) | `python analyze_embeddings.py emb_fine emb_coarse` → `tabEmb.tex` | `emb_fine/`, `emb_coarse/` |
| Table S18 (two hidden layers, tuned) | `python analyze_neural2.py` → `tabNeural2.tex` | `results_neural2_*.jsonl` |
| Table S19 (few observations; networks) | `python make_lc_table.py` → `tabNeuralLC.tex` | `uci_all/lc_all_*.jsonl` |
| Table S20 (separate versus joint training, tuned) | `python analyze_emb_tuned.py emb_tuned/tuned_fine.jsonl emb_tuned/tuned_coarse.jsonl` → `tabEmbTuned.tex` | `emb_tuned/` |
| Table S21 (branch read-outs) | values in `emb_tuned/util_fine.json`, `util_coarse.json` | |
| Table S22 (depth versus tuning) | `python analyze_depth.py` → `tabDepthTuning.tex` | `emb_tuned/fixed_*.jsonl` |
| Table S23, Table S30 (Caltech101, NUS-WIDE-Object) | `python analyze_mv.py` → `tabMVStats.tex`, `tabMV.tex`, `mv_stats.json` | `mv_ext/`, `ogm/` |
| Table S24 (network coverage), Table S29 (embedding networks) | `python analyze_ext.py` → `tabUciCos.tex`, `tabExt.tex` | `emb_ext/`, `ogm/`, `results_neural_*.jsonl` |
| Table S28 (networks on the twelve benchmarks) | `python make_neural_tables.py` → `tabNeural.tex` | `uci_all/` |
| Table S25 (hidden width and training length) | `python analyze_sens.py` → `tabSens.tex` | `sens/` |

Tables S12-S16 and S21 were typed from the printed summaries and CSV files that these commands write. Figures 1,
2 and 5 are schematics and contain no data.

## 3. Data

The twelve benchmarks, the CIFAR-100 embeddings and the two multi-view collections are public. Check each
download against the SHA-256 sums in `checksums/` (`sha256sum -c checksums/<file>.sha256`).

**Iris, Wine, Digits, Digits-MV** ship with scikit-learn (`datasets.py`); nothing to download.

**Eight UCI datasets** (Glass, Vehicle, Vowel, Yeast, Segment, Satimage, Pendigits, Letter):

```bash
python download_uci_8_datasets.py           # creates uci_8_datasets/ from the UCI repository
(cd . && sha256sum -c checksums/uci_8_datasets.sha256)
```

**CIFAR-100 embeddings** (100 fine classes and 20 superclasses, 50 training images per class, four ImageNet
networks): download `cifar-100-binary.tar.gz` from https://www.cs.toronto.edu/~kriz/cifar.html and the four
torchvision weight files listed in `README_embeddings.txt`, then

```bash
pip install torch torchvision pillow
python extract_embeddings_local.py --cifar cifar-100-binary.tar.gz --out cifar100_emb --per-class 50 \
    --weights resnet50=resnet50-11ad3fa6.pth convnext_t=convnext_tiny-983f1562.pth \
              swin_t=swin_t-704ceda3.pth vit_b16=vit_b_16-c867db91.pth
python make_cifar20_folder.py cifar-100-binary.tar.gz cifar100_emb cifar20_emb
```

Extraction takes about 35 minutes on two CPU cores. `make_cifar20_folder.py` writes the superclass labels of the
same images; we checked that it reproduces the labels used in the article exactly.

**Caltech101 (102 classes) and NUS-WIDE-Object (31 classes)**: the multi-view collection of Li et al. (AAAI 2015),
https://github.com/yeqinglee/mvdata (files `Caltech101-all.mat` and `NUSWIDEOBJ.mat`), then

```bash
python prep_mvdata.py <folder with the .mat files> .      # writes mv_caltech101/ and mv_nuswide/
```

## 4. Re-run the experiments

Every run writes one JSON line per split and method and resumes from the last completed split. The stored
results were produced on two CPU cores, with the datasets or splits divided into two halves (`_A`, `_B`) run in
parallel; the analysis scripts read both halves, and a single file named `..._A.jsonl` works as well. Use
`OMP_NUM_THREADS=1` (required for the timing comparison).

**Kernel instantiation (Sections 5.1-5.4; Supplementary S5)**

| Results | Command |
|---|---|
| `results_real.jsonl` | `python run_real.py 20 Iris Wine` and `python run_real.py 10 Digits Digits-MV` |
| `results_uci.jsonl` | `python run_uci.py uci_8_datasets Glass Vowel Vehicle Yeast Segment Satimage Pendigits Letter` |
| `results_synth.jsonl` (Section S7, Tables S26-S27) | `python run_synth.py s1 s2 s3` |
| `results_link_*`, `results_eff_*` (S9-S11) | `SUF=_A python run_new.py link uci_8_datasets <datasets>`, `SUF=_A python run_new.py eff uci_8_datasets <datasets>` |
| `results_e4_*` (S12) | `SUF=_A python run_e4.py uci_8_datasets <datasets>` |
| `results_ls_*` (S13) | `SUF=_A python run_ls.py uci_8_datasets <datasets>` |
| `results_lc_*` (S14) | `SUF=_A python run_lc.py uci_8_datasets <datasets>` |
| `results_ks_*` (S15) | `python run_ks.py MS uci_8_datasets <datasets>`, `python run_ks.py FG uci_8_datasets <datasets>` |
| `results_imp_*` (S16) | `python run_imp.py MS uci_8_datasets <datasets>`, `python run_imp.py MSL uci_8_datasets <datasets>` |
| `complexity_check.csv` (Theorem 3, Table S1) | `python complexity_check.py` (needs `uci_8_datasets/`) |

`<datasets>`: any of the twelve names `Iris Wine Digits Digits-MV Glass Vehicle Vowel Yeast Segment Satimage
Pendigits Letter`.

**Network instantiation (Sections 3.8, 5.5; Supplementary S6)**. `mb_train.py` is the single trainer of all
network variants (free, independent, complementary one- and two-stage, random, full-rank heads; soft
orthogonality; modality dropout; Gradient Blending; OGM-GE extended to M branches).

| Results | Command |
|---|---|
| `uci_all/uci_all_*.jsonl` (twelve benchmarks, seven variants, three seeds) | `python run_uci_all.py uci_8_datasets uci_all/uci_all_A.jsonl <datasets>` |
| `uci_all/lc_all_*.jsonl` (few observations) | `python run_lc_all.py uci_8_datasets uci_all/lc_all_A.jsonl <datasets>` |
| `uci_all/uci_orth.jsonl` (N-Orth) | `python run_orth.py uci uci_8_datasets uci_all/uci_orth.jsonl <datasets>` |
| `uci_all/cov_sens.json` (Table S6) | `python cov_sens.py uci_8_datasets uci_all/cov_sens.json <datasets> CIFAR100 CIFAR20` (set `EMB_DIR` to the folder holding `cifar100_emb/`, `cifar20_emb/`) |
| `emb_ext/ext_{fine,coarse}.jsonl` (20 splits) | `NSPLIT=20 python run_emb_ext.py cifar100_emb emb_ext/ext_fine.jsonl` (and `cifar20_emb`) |
| `emb_ext/orth_*.jsonl` | `python run_orth.py emb cifar100_emb emb_ext/orth_fine.jsonl 20` |
| `mv_ext/ext_*`, `mv_ext/orth_*` | `NSPLIT=20 python run_emb_ext.py mv_caltech101 mv_ext/ext_caltech_A.jsonl` (`NSPLIT=10` for `mv_nuswide`; `SPLIT_LO`/`SPLIT_HI` select splits), and `run_orth.py emb` likewise |
| `ogm/ogm_*.jsonl` (N-OGM) | `python run_ogm.py cifar100_emb ogm/ogm_fine.jsonl 20`; `python run_ogm.py mv_caltech101 ogm/ogm_caltech_A.jsonl 20` |
| `emb_fine/`, `emb_coarse/` (kernel models and first networks on the embeddings) | `python run_embeddings.py cifar100_emb 10` (about 55 minutes per task) |
| `emb_tuned/tuned_*.jsonl` (tuned, separate versus joint) | `NSPLIT=10 python run_emb_tuned.py cifar100_emb emb_tuned/tuned_fine.jsonl` (6-7 hours) |
| `emb_tuned/fixed_d{1,2}_*.jsonl` | `NSPLIT=5 python run_emb_fixed.py cifar100_emb 1 emb_tuned/fixed_d1_fine.jsonl` (and depth 2) |
| `emb_tuned/util_*.json` | `NSPLIT=5 python branch_utilisation.py cifar100_emb emb_tuned/util_fine.json` |
| `results_neural2_*` (S18) | `SUF=_A python run_neural2.py uci_8_datasets <datasets>` |
| `sens/sens_*.jsonl` (hidden width and epochs) | `SPLIT_LO=0 SPLIT_HI=10 python run_sens.py cifar100_emb sens/sens_fine.jsonl` (and `mv_caltech101`) |

`run_neural.py`, `run_neural_lc.py` and `run_uci_cos.py` are earlier single-seed versions, superseded by the rows
above and kept because `results_neural_*.jsonl` enters Table S24.

## 5. Layout

```
dclr.py                 kernel features, discriminative matrices, all output bases, exact assignment, DCLR-J,
                        squared-hinge solver, coverage diagnostics
run.py, datasets.py,    main protocol (stratified outer splits, inner three-fold selection, Nystroem rule),
uci8.py                 offline datasets and UCI parsers
mb_train.py             multi-branch network trainer (NumPy)
stats.py                corrected resampled t-test, TOST, Bayesian correlated t-test, Holm, signed-rank tests
run_*.py                experiments (Section 4)        analyze_*.py, make_*.py, tables2.py   tables and figures
results_*.jsonl         split-level results of the kernel experiments and of the first network runs
uci_all/ emb_ext/ emb_fine/ emb_coarse/ emb_tuned/ mv_ext/ ogm/ sens/    split-level results of the networks
checksums/              SHA-256 of the external data files
exploratory/            studies not reported in the article (PSO and Bat Algorithm tuning of a scalar MKL-SVC)
```

## 6. Citation and contact

Please cite the article above. Questions: Syaiful Anam, Universitas Brawijaya.
