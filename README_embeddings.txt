Deep-embedding experiment (Section "Deep embeddings of natural images", Table tab:emb)

Inputs (download once, no other network access needed)
  CIFAR-100, binary version:  https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
                              (MD5 03b5dce01913d631647c71ecec9e9cb8)
  torchvision ImageNet weights:
    ResNet-50 (IMAGENET1K_V2)     https://download.pytorch.org/models/resnet50-11ad3fa6.pth
    ConvNeXt-Tiny (IMAGENET1K_V1) https://download.pytorch.org/models/convnext_tiny-983f1562.pth
    Swin-T (IMAGENET1K_V1)        https://download.pytorch.org/models/swin_t-704ceda3.pth
    ViT-B/16 (IMAGENET1K_V1)      https://download.pytorch.org/models/vit_b_16-c867db91.pth

Step 1 - extract embeddings (CPU is enough: about 35 min on two cores)
    pip install torch torchvision numpy pillow
    python extract_embeddings_local.py --cifar cifar-100-binary.tar.gz --out cifar100_emb --per-class 50 \
        --weights resnet50=resnet50-11ad3fa6.pth convnext_t=convnext_tiny-983f1562.pth \
                  swin_t=swin_t-704ceda3.pth vit_b16=vit_b_16-c867db91.pth
  50 training images per class (seeded selection, numpy default_rng(0)), penultimate-layer features;
  weights are loaded with torch.load(weights_only=True). Writes labels.npy and view_<network>.npy.
  For the 20-superclass task, use the coarse label byte of the same records (see the paper's code).

Step 2 - run all methods (about 55 min for both tasks in parallel on two cores)
    PYTHONPATH=. python run_embeddings.py cifar100_emb 10
  10 outer splits, 2000 images per split, one RBF kernel per network (400 Nystroem landmarks),
  the kernel methods and the multi-branch neural variants (one branch per network).

Step 3 - summary, corrected paired tests and Table tab:emb
    python analyze_embeddings.py emb_fine emb_coarse

Split-level results used in the paper: results_embeddings/emb_{fine,coarse}_{kernel,neural}.jsonl
(coverage is stored as the number of covered contrast directions out of q-1).

extract_embeddings.py is an online variant that downloads the data and weights through torchvision.

Follow-up on separate versus joint training (Table tab:emb_tuned, Supplementary Sections on branch utilisation
and depth versus tuning):
    PYTHONPATH=. NSPLIT=10 python run_emb_tuned.py cifar100_emb tuned_fine.jsonl      (about 6-7 h on two cores)
    PYTHONPATH=. NSPLIT=5 python run_emb_fixed.py cifar100_emb 1 fixed_d1_fine.jsonl  (and depth 2)
    PYTHONPATH=. NSPLIT=5 python branch_utilisation.py cifar100_emb util_fine.json
    python analyze_emb_tuned.py emb_tuned/tuned_fine.jsonl emb_tuned/tuned_coarse.jsonl ; python analyze_depth.py
Split-level results: results_embeddings/tuned_*.jsonl, fixed_d*_*.jsonl, util_*.json.
