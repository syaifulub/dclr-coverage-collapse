"""Make the 20-superclass embedding folder from the 100-class one.

The 20-superclass task uses the same 5000 images and the same embeddings as the 100-class task; only the labels
change, to the coarse label byte of the same CIFAR-100 records. The images are selected exactly as in
extract_embeddings_local.py (50 per fine class, numpy default_rng(0)).

  python make_cifar20_folder.py <cifar-100-binary.tar.gz> <cifar100_emb> <cifar20_emb>
"""
import os, sys, shutil, tarfile
import numpy as np


def read_labels(path):
    """Return (coarse, fine) labels of the training records of the binary tarball."""
    with tarfile.open(path, "r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("train.bin"))
        rec = np.frombuffer(tf.extractfile(member).read(), dtype=np.uint8).reshape(-1, 3074)
    return rec[:, 0].astype(int), rec[:, 1].astype(int)


def main(tar, src, out):
    coarse, fine = read_labels(tar)
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(fine == c), min(50, int((fine == c).sum())), replace=False)
                                  for c in np.unique(fine)]))
    if not np.array_equal(fine[idx], np.load(os.path.join(src, "labels.npy"))):
        sys.exit("the selected images do not match labels.npy of the 100-class folder")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "labels.npy"), coarse[idx])
    for f in sorted(os.listdir(src)):
        if f.startswith("view_") and f.endswith(".npy"):
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
    print(f"{len(idx)} images, {len(np.unique(coarse[idx]))} superclasses")


if __name__ == "__main__":
    main(*sys.argv[1:4])
