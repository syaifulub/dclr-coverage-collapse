"""Extract deep embeddings of CIFAR-100 with several ImageNet-pretrained networks, for run_embeddings.py.

Run this on your own computer or in Google Colab (a GPU is recommended; it also runs on a CPU, more slowly).
It downloads CIFAR-100 (about 170 MB) and the pretrained weights of each network through torchvision.

    pip install torch torchvision          # if not installed
    python extract_embeddings.py --out cifar100_emb --per-class 100

Output folder (the layout that run_embeddings.py expects):
    labels.npy              class labels 0..99
    view_resnet50.npy       ResNet-50 (IMAGENET1K_V2), 2048-d penultimate features
    view_vit_b16.npy        ViT-B/16 (IMAGENET1K_V1), 768-d class-token features
    view_convnext_t.npy     ConvNeXt-Tiny (IMAGENET1K_V1), 768-d pooled features
--per-class n keeps n images per class from the CIFAR-100 training set (stratified, seed 0); the default 100
gives 10,000 images, enough for the protocol of the paper (2000 observations per outer split).
--test-run builds the networks without pretrained weights and uses random images, only to check the pipeline.
"""
import argparse, os
import numpy as np
import torch
import torchvision
from torchvision import models


def networks(pretrained):
    """name -> (model with its classification head removed, preprocessing transform)."""
    W = dict(resnet50=models.ResNet50_Weights.IMAGENET1K_V2, vit_b16=models.ViT_B_16_Weights.IMAGENET1K_V1,
             convnext_t=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    out = {}
    m = models.resnet50(weights=W["resnet50"] if pretrained else None); m.fc = torch.nn.Identity()
    out["resnet50"] = (m, W["resnet50"].transforms())
    m = models.vit_b_16(weights=W["vit_b16"] if pretrained else None); m.heads = torch.nn.Identity()
    out["vit_b16"] = (m, W["vit_b16"].transforms())
    m = models.convnext_tiny(weights=W["convnext_t"] if pretrained else None); m.classifier[2] = torch.nn.Identity()
    out["convnext_t"] = (m, W["convnext_t"].transforms())
    return out


class Subset(torch.utils.data.Dataset):
    def __init__(self, base, idx, transform):
        self.base, self.idx, self.t = base, idx, transform

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base[self.idx[i]]
        return self.t(img), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cifar100_emb"); ap.add_argument("--root", default="data")
    ap.add_argument("--per-class", type=int, default=100); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--test-run", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    if a.test_run:
        base = torchvision.datasets.FakeData(size=60, image_size=(3, 32, 32), num_classes=6, random_offset=0)
        labels = np.array([int(base[i][1]) for i in range(len(base))])
    else:
        base = torchvision.datasets.CIFAR100(a.root, train=True, download=True)
        labels = np.array(base.targets)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), min(a.per_class, int((labels == c).sum())), replace=False)
                                  for c in np.unique(labels)]))
    np.save(os.path.join(a.out, "labels.npy"), labels[idx])
    for name, (model, tf) in networks(not a.test_run).items():
        model.eval().to(dev)
        loader = torch.utils.data.DataLoader(Subset(base, idx, tf), batch_size=a.batch, shuffle=False, num_workers=2)
        feats = []
        with torch.no_grad():
            for x, _ in loader:
                feats.append(model(x.to(dev)).float().cpu().numpy())
        F = np.concatenate(feats)
        assert F.shape[0] == len(idx) and np.isfinite(F).all()
        np.save(os.path.join(a.out, f"view_{name}.npy"), F)
        print(name, F.shape, flush=True)
    print("saved to", a.out, "- next: python run_embeddings.py", a.out, "10")


if __name__ == "__main__":
    main()
