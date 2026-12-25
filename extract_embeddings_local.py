"""Extract deep embeddings of CIFAR-100 from local files (no internet needed), for run_embeddings.py.

Inputs (uploaded by the user):
  --cifar   cifar-100-binary.tar.gz   (the *binary* version: raw bytes, no pickle; each record is
                                       1 byte coarse label, 1 byte fine label, 3072 bytes RGB 32x32)
  --weights name=path ...             torchvision state-dict files, e.g.
                                       resnet50=resnet50-11ad3fa6.pth convnext_t=convnext_tiny-983f1562.pth
                                       vit_b16=vit_b_16-c867db91.pth   (or swin_t=swin_t-704ceda3.pth)
Weights are read with torch.load(weights_only=True), which refuses arbitrary pickled objects.
--per-class n keeps n training images per class (stratified, seed 0); default 50 (5000 images).

  python extract_embeddings_local.py --cifar cifar-100-binary.tar.gz --out cifar100_emb \
         --weights resnet50=... convnext_t=... vit_b16=...
"""
import argparse, os, tarfile, io
import numpy as np
import torch
from PIL import Image
from torchvision import models

ARCH = {  # name -> (constructor, weights enum used only for its preprocessing transform, head remover)
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, lambda m: setattr(m, "fc", torch.nn.Identity())),
    "vit_b16": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1, lambda m: setattr(m, "heads", torch.nn.Identity())),
    "convnext_t": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
                   lambda m: m.classifier.__setitem__(2, torch.nn.Identity())),
    "swin_t": (models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1, lambda m: setattr(m, "head", torch.nn.Identity())),
}


def read_cifar_binary(path):
    """Return (images uint8 n x 32 x 32 x 3, fine labels) of the training set from the binary tarball."""
    with tarfile.open(path, "r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.isfile() and os.path.basename(m.name) == "train.bin")
        raw = np.frombuffer(tf.extractfile(member).read(), dtype=np.uint8)
    if raw.size % 3074:
        raise SystemExit("train.bin has an unexpected size; is this the CIFAR-100 binary version?")
    rec = raw.reshape(-1, 3074)
    labels = rec[:, 1].astype(int)
    imgs = rec[:, 2:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return imgs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True); ap.add_argument("--out", default="cifar100_emb")
    ap.add_argument("--weights", nargs="+", required=True); ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    imgs, labels = read_cifar_binary(a.cifar)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), min(a.per_class, int((labels == c).sum())), replace=False)
                                  for c in np.unique(labels)]))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), labels[idx])
    print(f"{len(idx)} images, {len(np.unique(labels[idx]))} classes", flush=True)
    for spec in a.weights:
        name, path = spec.split("=", 1)
        ctor, wenum, strip = ARCH[name]
        model = ctor(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        strip(model); model.eval()
        tf = wenum.transforms()
        feats = []
        with torch.no_grad():
            for i in range(0, len(idx), a.batch):
                x = torch.stack([tf(Image.fromarray(imgs[j])) for j in idx[i:i + a.batch]])
                feats.append(model(x).float().numpy())
        F = np.concatenate(feats)
        assert F.shape[0] == len(idx) and np.isfinite(F).all()
        np.save(os.path.join(a.out, f"view_{name}.npy"), F)
        print(name, F.shape, flush=True)
    print("done; next: python run_embeddings.py", a.out, "10")


if __name__ == "__main__":
    main()
