"""General trainer for multi-branch networks with low-rank or full-rank output heads.

Branch b: DEPTH trained hidden layers (width H, activation act_b) -> h_b(x); class scores
    f(x) = c + sum_b s_b(x) * h_b(x) W_b V_b^T,
where V_b (q x r_b) is one of
    'free'   a free low-rank head (learned),
    'fixed'  a fixed basis passed by the caller (DCLR, random complementary, identity for full rank),
    'cos'    complementary output subspaces learned end to end: the stacked bases V = [V_1 ... V_M]
             (q x R) are updated with the other parameters and retracted after every step onto an
             orthonormal basis of the contrast space 1^perp (QR of P V with P = I - 11^T/q), so the
             heads stay mutually orthogonal throughout training,
and s_b(x) is 1 except under modality dropout ('drop' > 0: each branch is dropped per observation with
probability 'drop', at least one branch kept, inverted-dropout scaling).
Optional auxiliary unimodal heads (Gradient-Blending-style training): each branch also feeds its own
full-rank classifier c_b + h_b A_b, and the loss is w_0 CE(f) + sum_b w_b CE(aux_b); prediction uses f.

Full-batch Adam, softmax cross-entropy, weight decay on all weights.
"""
import numpy as np

H = 64
ACT = {"relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
       "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
       "linear": (lambda z: z, lambda z: np.ones_like(z))}


def contrast_orth(V, q):
    P = np.eye(q) - 1.0 / q
    Q, Rr = np.linalg.qr(P @ V)
    return Q * np.sign(np.sign(np.diag(Rr)) + 0.5)


def init_params(dims, q, ranks, head, rng, depth, aux):
    p = {"c": np.zeros(q)}
    for b, (d, r) in enumerate(zip(dims, ranks)):
        din = d
        for l in range(depth):
            p[f"A{b}_{l}"] = rng.normal(0, np.sqrt(2.0 / din), (din, H)); p[f"a{b}_{l}"] = np.zeros(H); din = H
        p[f"W{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, r))
        if head == "free":
            p[f"V{b}"] = rng.normal(0, 1 / np.sqrt(r), (q, r))
        if aux:
            p[f"X{b}"] = rng.normal(0, 1 / np.sqrt(H), (H, q)); p[f"x{b}"] = np.zeros(q)
    if head == "cos":
        R = sum(ranks)
        p["V"] = contrast_orth(rng.normal(size=(q, R)), q)
    return p


def bases(p, head, ranks, Vfix):
    if head == "fixed":
        return Vfix
    if head == "free":
        return [p[f"V{b}"] for b in range(len(ranks))]
    off = np.cumsum([0] + list(ranks))
    return [p["V"][:, off[b]:off[b + 1]] for b in range(len(ranks))]


def branch(p, b, X, act, depth):
    cache, Hc = [], X
    for l in range(depth):
        Z = Hc @ p[f"A{b}_{l}"] + p[f"a{b}_{l}"]; cache.append((Hc, Z)); Hc = ACT[act][0](Z)
    return Hc, cache


def softmax_grad(F, Y):
    F = F - F.max(1, keepdims=True); P = np.exp(F); P /= P.sum(1, keepdims=True)
    return P, -np.mean(np.log(np.clip((P * Y).sum(1), 1e-300, None)))


def logits(p, Xs, acts, ranks, head, Vfix, depth, masks=None, return_parts=False):
    Vs = bases(p, head, ranks, Vfix)
    F = np.tile(p["c"], (Xs[0].shape[0], 1)); outs = []
    for b, (X, act) in enumerate(zip(Xs, acts)):
        Hb, cache = branch(p, b, X, act, depth)
        Fb = Hb @ p[f"W{b}"] @ Vs[b].T
        F = F + (Fb if masks is None else masks[:, b:b + 1] * Fb)
        outs.append((Hb, cache))
    return (F, outs, Vs) if return_parts else F


def loss_grad(p, Xs, Y, acts, ranks, head, Vfix, depth, wd, masks=None, aux_w=None):
    """Total loss (fused CE weighted by w_0, plus weighted auxiliary CEs; weight decay excluded) and gradients."""
    n = Y.shape[0]; aux = aux_w is not None
    w0, wb = (1.0, None) if not aux else aux_w
    F, outs, Vs = logits(p, Xs, acts, ranks, head, Vfix, depth, masks, True)
    P, loss = softmax_grad(F, Y); total = w0 * loss
    dF = w0 * (P - Y) / n
    g = {"c": dF.sum(0)}; gV = []
    for b, (Hb, cache) in enumerate(outs):
        Gb = dF if masks is None else masks[:, b:b + 1] * dF
        V, W = Vs[b], p[f"W{b}"]
        g[f"W{b}"] = Hb.T @ (Gb @ V) + wd * W
        if head == "free":
            g[f"V{b}"] = Gb.T @ (Hb @ W) + wd * p[f"V{b}"]
        elif head == "cos":
            gV.append(Gb.T @ (Hb @ W))
        dH = Gb @ V @ W.T
        if aux:
            Pb, lb = softmax_grad(Hb @ p[f"X{b}"] + p[f"x{b}"], Y); total += wb[b] * lb
            dZ = wb[b] * (Pb - Y) / n
            g[f"X{b}"] = Hb.T @ dZ + wd * p[f"X{b}"]; g[f"x{b}"] = dZ.sum(0); dH = dH + dZ @ p[f"X{b}"].T
        for l in reversed(range(depth)):
            Hin, Z = cache[l]; dZl = dH * ACT[acts[b]][1](Z)
            g[f"A{b}_{l}"] = Hin.T @ dZl + wd * p[f"A{b}_{l}"]; g[f"a{b}_{l}"] = dZl.sum(0)
            dH = dZl @ p[f"A{b}_{l}"].T
    if head == "cos":
        g["V"] = np.hstack(gV)
    return total, g


def orth_penalty(p, ranks, q, lam):
    """Soft orthogonality of free heads (N-Orth): lam * ||G^T G - I||_F^2 with G = P [V_1 ... V_M] the stacked heads
    projected on the contrast space (P = I - 11^T/q). Returns the penalty and its gradient for each V_b."""
    P = np.eye(q) - 1.0 / q
    V = np.hstack([p[f"V{b}"] for b in range(len(ranks))]); G = P @ V; E = G.T @ G - np.eye(V.shape[1])
    dV = 4 * lam * P @ (G @ E); off = np.cumsum([0] + list(ranks))
    return lam * float((E ** 2).sum()), {f"V{b}": dV[:, off[b]:off[b + 1]] for b in range(len(ranks))}


def ogm_scores(p, Xs, Y, acts, ranks, head, Vfix, depth):
    """Per-branch confidence s_b = sum_i softmax(F_b + c/M)_i[y_i] of each branch's own logits (Peng et al., 2022)."""
    Vs = bases(p, head, ranks, Vfix); M = len(Xs); s = []
    for b, (X, act) in enumerate(zip(Xs, acts)):
        Fb = branch(p, b, X, act, depth)[0] @ p[f"W{b}"] @ Vs[b].T + p["c"] / M
        Fb = Fb - Fb.max(1, keepdims=True); P = np.exp(Fb); P /= P.sum(1, keepdims=True)
        s.append(float((P * Y).sum()))
    return np.array(s)


def ogm_modulate(p, g, Xs, Y, acts, ranks, head, Vfix, depth, alpha, rng):
    """OGM-GE (Peng et al., CVPR 2022), extended from two to M branches: the discrepancy ratio of branch b is its
    confidence over the mean confidence of the other branches, rho_b = s_b / mean_{j != b} s_j; the encoder
    gradients of branch b are scaled by k_b = 1 - tanh(alpha * relu(rho_b - 1)) (only branches ahead of the others
    are slowed) and Gaussian noise with the standard deviation of each gradient is added (generalization
    enhancement), as in the authors' implementation. Changes g in place and returns the coefficients."""
    s = ogm_scores(p, Xs, Y, acts, ranks, head, Vfix, depth); M = len(s)
    rho = np.array([s[b] / max(np.mean(np.delete(s, b)), 1e-12) for b in range(M)])
    k = 1 - np.tanh(alpha * np.maximum(rho - 1, 0))
    for b in range(M):
        for key in [kk for kk in g if kk.startswith(f"A{b}_") or kk.startswith(f"a{b}_")]:
            gb = g[key]; g[key] = gb * k[b] + rng.normal(0, gb.std() + 1e-8, gb.shape)
    return k


def train(Xs, y, q, acts, ranks, head="free", Vfix=None, lr=0.01, wd=1e-4, epochs=300, depth=1, rng=None,
          p=None, drop=0.0, aux_w=None, history=None, orth=0.0, ogm=None):
    """Return the parameters. aux_w = (w_fused, [w_b]) enables auxiliary unimodal heads.
    orth > 0 (free heads only) adds the soft-orthogonality penalty of orth_penalty with weight orth.
    ogm = (alpha, last_epoch) applies OGM-GE (ogm_modulate) to the branch encoders up to last_epoch.
    history: optional dict with 'Xv','yv' to record (train loss, val loss) of the fused output per epoch."""
    rng = np.random.default_rng(0) if rng is None else rng
    M = len(Xs); n = len(y); Y = np.eye(q)[y]
    if p is None:
        p = init_params([X.shape[1] for X in Xs], q, ranks, head, rng, depth, aux_w is not None)
    m = {k: np.zeros_like(v) for k, v in p.items()}; v = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, epochs + 1):
        masks = None
        if drop > 0:
            keep = rng.random((n, M)) >= drop
            none = ~keep.any(1); keep[none, rng.integers(0, M, none.sum())] = True
            masks = keep / (1 - drop)
        if history is not None:
            history.setdefault("tr", []).append(softmax_grad(logits(p, Xs, acts, ranks, head, Vfix, depth), Y)[1])
            history.setdefault("va", []).append(softmax_grad(logits(p, history["Xv"], acts, ranks, head, Vfix, depth),
                                                             np.eye(q)[history["yv"]])[1])
        _, g = loss_grad(p, Xs, Y, acts, ranks, head, Vfix, depth, wd, masks, aux_w)
        if ogm is not None and t <= ogm[1]:
            ogm_modulate(p, g, Xs, Y, acts, ranks, head, Vfix, depth, ogm[0], rng)
        if orth > 0 and head == "free":
            for k, d in orth_penalty(p, ranks, q, orth)[1].items():
                g[k] = g[k] + d
        for k in g:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if head == "cos":
            p["V"] = contrast_orth(p["V"], q)
    if history is not None:
        history["tr"].append(softmax_grad(logits(p, Xs, acts, ranks, head, Vfix, depth), Y)[1])
        history["va"].append(softmax_grad(logits(p, history["Xv"], acts, ranks, head, Vfix, depth), np.eye(q)[history["yv"]])[1])
    return p


def gblend_weights(Xs, y, q, acts, ranks, lr, wd, epochs, depth, rng, frac=0.8):
    """Offline Gradient-Blending weights (Wang et al., CVPR 2020): for the fused full-rank network and each
    branch alone, train on a frac split of the training data and measure on the rest the generalization
    gain dG = L_val(0) - L_val(N) and the change in overfitting dO = O(N) - O(0), O = L_val - L_train;
    weights proportional to dG / dO^2, normalized to sum to one (negative gains set to zero)."""
    n = len(y); idx = rng.permutation(n); cut = int(frac * n); tr, va = idx[:cut], idx[cut:]
    def score(Xa, Xv, acts_, ranks_):
        h = {"Xv": Xv, "yv": y[va]}
        train(Xa, y[tr], q, acts_, ranks_, head="fixed", Vfix=[np.eye(q)] * len(Xa), lr=lr, wd=wd, epochs=epochs,
              depth=depth, rng=rng, history=h)
        tr_l, va_l = np.array(h["tr"]), np.array(h["va"])
        dG = va_l[0] - va_l[-1]; dO = (va_l[-1] - tr_l[-1]) - (va_l[0] - tr_l[0])
        return max(dG, 0.0) / max(dO, 1e-6) ** 2
    s0 = score([X[tr] for X in Xs], [X[va] for X in Xs], acts, [q] * len(Xs))
    sb = [score([Xs[b][tr]], [Xs[b][va]], [acts[b]], [q]) for b in range(len(Xs))]
    w = np.array([s0] + sb); w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    return float(w[0]), [float(x) for x in w[1:]]
