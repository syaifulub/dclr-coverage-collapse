"""Numerical verification of the theoretical results (Appendix A)."""
import numpy as np
from dclr import discriminative_matrices, output_bases, KernelFeatures
rng = np.random.default_rng(2026)
stats = dict(psd=0, rank_pt=0, rank_blk=0, emb=0.0, share=0.0, mono=0, orth=0.0, minev=0.0, dJ=[])
N = 100
for t in range(N):
    q = int(rng.integers(4, 9)); n = int(rng.integers(3 * q, 8 * q)); d = int(rng.integers(3, 8))
    X = rng.normal(size=(n, d)); y = np.r_[np.arange(q), rng.integers(0, q, n - q)]
    spec = [("rbf", 1 / d), ("lin", None), ("poly", 1 / d)]
    fs = [KernelFeatures(k, g).fit(X) for k, g in spec]; Z = [f.transform(X) for f in fs]
    G = [z @ z.T for z in Z]; M = 3
    Cs = discriminative_matrices(Z, y, q)
    R = q - 1; ranks = [R // 3 + (1 if m < R % 3 else 0) for m in range(3)]
    # embedding identity for the linear kernel (features = standardized-free raw X scaled)
    Y = np.eye(q)[y]; H = np.eye(n) - 1 / n
    stats["emb"] = max(stats["emb"], np.abs(Y.T @ H @ G[1] @ H @ Y - Cs[1]).max() / np.abs(Cs[1]).max())
    for mode in ("dclr", "joint"):
        Us, info = output_bases(Cs, q, mode, ranks)
        U = np.hstack([u for u in Us if u.shape[1]])
        stats["orth"] = max(stats["orth"], np.abs(U.T @ U - np.eye(U.shape[1])).max(), np.abs(np.ones(q) @ U).max())
        K = sum(np.kron(g, u @ u.T) for g, u in zip(G, Us)) / M
        ev = np.linalg.eigvalsh(K); stats["minev"] = min(stats["minev"], ev.min() / ev.max())
        stats["psd"] += ev.min() > -1e-8 * ev.max()
        pred = sum(np.linalg.matrix_rank(g) * u.shape[1] for g, u in zip(G, Us))
        stats["rank_blk"] += np.linalg.matrix_rank(K, tol=1e-8 * ev.max()) == pred
        i, j = rng.integers(0, n, 2); Kp = sum(g[i, j] * u @ u.T for g, u in zip(G, Us))
        stats["rank_pt"] += np.linalg.matrix_rank(Kp) == sum(u.shape[1] for g, u in zip(G, Us) if abs(g[i, j]) > 1e-12)
        if mode == "dclr":
            stats["share"] = max(stats["share"], np.abs(info["S"].sum(1) - info["lam"]).max() / info["lam"].max())
        else:
            h = np.array(info["J_hist"]); stats["mono"] += bool(np.all(np.diff(h) >= -1e-9 * h[-1]))
            stats["dJ"].append(h[-1] / h[0] - 1)
print({k: (v if k != "dJ" else (np.mean(v), np.max(v))) for k, v in stats.items()})
