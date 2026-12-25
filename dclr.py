"""
Reference implementation of DCLR-MVK-SVC and the matrix-valued baselines.

All matrix-valued models share one solver: the Weston-Watkins squared-hinge
objective of Eq. (12), optimized with L-BFGS-B over explicit finite-dimensional
kernel features. They differ only in how the output bases U_m are formed:

    shared      : U_m = P  (orthonormal basis of the contrast space 1^perp) for all m
    independent : U_m = r_m leading eigenvectors of its own C_m
    random      : random partition of the leading R eigenvectors of C_Sigma
    dclr        : exact capacity-constrained assignment (proposed)
    dclr_a      : adaptive capacities, direction j -> argmax_m s_jm
Any of them can use the class-balanced discriminative matrices (balanced=True).
"""
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# scalar kernels and finite-dimensional features
# ---------------------------------------------------------------------------
def kernel(A, B, kind, gamma):
    if kind == "rbf":
        sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(sq, 0.0))
    if kind == "lin":
        return A @ B.T
    if kind == "poly":
        return (gamma * A @ B.T + 1.0) ** 2
    if kind == "lap":
        from scipy.spatial.distance import cdist
        return np.exp(-gamma * cdist(A, B, "cityblock"))
    raise ValueError(kind)


class KernelFeatures:
    """Exact (or Nystroem) empirical kernel map for one normalized scalar kernel."""

    def __init__(self, kind, gamma, view=None, n_landmarks=None, tol=1e-10, seed=0):
        self.kind, self.gamma, self.view = kind, gamma, view
        self.n_landmarks, self.tol, self.seed = n_landmarks, tol, seed

    def _v(self, X):
        return X if self.view is None else X[:, self.view]

    def fit(self, X):
        Xv = self._v(X)
        n = Xv.shape[0]
        if self.n_landmarks is not None and self.n_landmarks < n:
            rng = np.random.default_rng(self.seed)
            self.L = Xv[rng.choice(n, self.n_landmarks, replace=False)]
        else:
            self.L = Xv
        diag = np.array([kernel(x[None], x[None], self.kind, self.gamma)[0, 0] for x in Xv])
        self.scale = diag.mean()                       # mean-diagonal normalization
        W = kernel(self.L, self.L, self.kind, self.gamma) / self.scale
        lam, V = eigh(W)
        keep = lam > self.tol * lam.max()
        self.proj = V[:, keep] / np.sqrt(lam[keep])    # Lambda^{-1/2} V^T
        return self

    def transform(self, X):
        Kx = kernel(self._v(X), self.L, self.kind, self.gamma) / self.scale
        return Kx @ self.proj

    def gram(self, X, Y=None):
        Y = X if Y is None else Y
        return kernel(self._v(X), self._v(Y), self.kind, self.gamma) / self.scale


# ---------------------------------------------------------------------------
# discriminative matrices and output bases
# ---------------------------------------------------------------------------
def contrast_basis(q):
    """Orthonormal basis of the contrast space {a : 1^T a = 0} (Helmert)."""
    P = np.linalg.qr(np.eye(q) - 1.0 / q)[0][:, : q - 1]
    return P


def discriminative_matrices(Zs, y, q, balanced=False):
    """C_m = Y_c^T G_m Y_c computed from features (G_m = Z_m Z_m^T).
    balanced=True uses C_m = J D^{-1} Y^T G_m Y D^{-1} J (equal class weights)."""
    Y = np.eye(q)[y]
    Cs = []
    for Z in Zs:
        if balanced:
            M = (Y / Y.sum(0)).T @ Z                  # q x p class means
            M = M - M.mean(0)                         # unweighted centering
        else:
            M = Y.T @ (Z - Z.mean(0))                 # n_c (mu_c - mu_bar)
        Cs.append(M @ M.T)
    return Cs


def ranks_even(q, M):
    a, b = divmod(q - 1, M)
    return [a + 1 if m < b else a for m in range(M)]


def soft_weights(S, tau):
    """Direction-wise kernel weights alpha_jm proportional to s_jm^tau
    (tau=0: uniform; tau=inf: one-hot argmax). Rows sum to one."""
    if np.isinf(tau):
        A = np.zeros_like(S); A[np.arange(len(S)), S.argmax(1)] = 1.0
        return A
    Sn = np.maximum(S / S.max(1, keepdims=True), 1e-300)
    A = Sn ** tau
    return A / A.sum(1, keepdims=True)


def joint_ascent(Cs, Us, q, max_sweeps=200, tol=1e-10):
    """Monotone pairwise ascent on J(U) = sum_m tr(U_m^T C_m U_m) subject to
    [U_1 ... U_M] orthonormal. For a pair (m, l), the span S = span[U_m U_l] is
    re-split exactly: with B an orthonormal basis of S, the optimal U_m is B times
    the r_m leading eigenvectors of B^T (C_m - C_l) B and U_l is the complement
    within S. Each update is optimal for its subproblem, so J is nondecreasing."""
    M = len(Cs)
    Us = [U.copy() for U in Us]
    J = lambda: sum(np.trace(U.T @ C @ U) for U, C in zip(Us, Cs) if U.shape[1])
    hist = [J()]
    act = [m for m in range(M) if Us[m].shape[1]]
    for _ in range(max_sweeps):
        for i, m in enumerate(act):
            for l in act[i + 1:]:
                B = np.hstack([Us[m], Us[l]])
                w, W = eigh(B.T @ (Cs[m] - Cs[l]) @ B)
                W = W[:, ::-1]
                r = Us[m].shape[1]
                Us[m], Us[l] = B @ W[:, :r], B @ W[:, r:]
        hist.append(J())
        if hist[-1] - hist[-2] <= tol * max(abs(hist[-1]), 1.0):
            break
    return Us, hist


def output_bases(Cs, q, mode, ranks=None, seed=0, tau=None):
    M = len(Cs)
    if mode == "joint":
        U0, info = output_bases(Cs, q, "dclr", ranks, seed)
        Us, hist = joint_ascent(Cs, U0, q)
        info = dict(info); info["J_hist"] = hist
        return Us, info
    if mode == "shared":
        P = contrast_basis(q)
        return [P.copy() for _ in range(M)], None
    if mode == "independent":
        Us = []
        for C, r in zip(Cs, ranks):
            lam, V = eigh(C)
            Us.append(V[:, ::-1][:, :r])
        return Us, None
    CS = sum(Cs)
    lam, V = eigh(CS)
    lam, V = lam[::-1], V[:, ::-1]
    R = q - 1 if ranks is None else sum(ranks)
    QR = V[:, :R]
    S = np.array([[QR[:, j] @ C @ QR[:, j] for C in Cs] for j in range(R)])  # R x M
    if mode == "dclr":
        slots = np.repeat(np.arange(M), ranks)
        rows, cols = linear_sum_assignment(-S[:, slots])
        owner = np.empty(R, int)
        owner[rows] = slots[cols]
    elif mode == "random":
        owner = np.random.default_rng(seed).permutation(np.repeat(np.arange(M), ranks))
    elif mode == "dclr_a":
        owner = S.argmax(1)
    elif mode == "soft":
        # partition of unity of the contrast projector: B_m = Q A_m Q^T, sum_m A_m = I
        QR, S = V[:, :q - 1], np.array([[V[:, j] @ C @ V[:, j] for C in Cs] for j in range(q - 1)])
        A = soft_weights(S, tau)
        Us = [QR[:, A[:, m] > 1e-12] * np.sqrt(A[A[:, m] > 1e-12, m]) for m in range(M)]
        return Us, dict(S=S, lam=lam[:q - 1], owner=S.argmax(1), Q=QR, A=A)
    else:
        raise ValueError(mode)
    Us = [QR[:, owner == m] for m in range(M)]
    return Us, dict(S=S, lam=lam[:R], owner=owner, Q=QR)


# ---------------------------------------------------------------------------
# Weston-Watkins squared-hinge solver
# ---------------------------------------------------------------------------
class MVKClassifier:
    def __init__(self, C=100.0, maxiter=500):
        self.C, self.maxiter = C, maxiter

    def fit(self, Zs, Us, y, q, beta=None):
        n = len(y)
        M = len(Zs)
        beta = np.full(M, 1.0 / M) if beta is None else beta
        self.act = [m for m in range(M) if Us[m].shape[1] > 0]
        self.Us, self.sb, self.q = Us, np.sqrt(beta), q
        shapes = [(Zs[m].shape[1], Us[m].shape[1]) for m in self.act]
        sizes = [a * b for a, b in shapes]
        C, rows = self.C, np.arange(n)

        def unpack(theta):
            Ws, k = [], 0
            for (a, b), s in zip(shapes, sizes):
                Ws.append(theta[k:k + s].reshape(a, b)); k += s
            return Ws, theta[k:]

        def fun(theta):
            Ws, b = unpack(theta)
            F = np.tile(b, (n, 1))
            for m, W in zip(self.act, Ws):
                F += self.sb[m] * (Zs[m] @ W) @ Us[m].T
            marg = 1.0 + F - F[rows, y][:, None]
            marg[rows, y] = 0.0
            h = np.maximum(marg, 0.0)
            loss = 0.5 * sum((W * W).sum() for W in Ws) + C / n * (h * h).sum()
            dF = 2 * C / n * h
            dF[rows, y] = -dF.sum(1)
            grads = [W + self.sb[m] * Zs[m].T @ (dF @ Us[m]) for m, W in zip(self.act, Ws)]
            grads.append(dF.sum(0))
            return loss, np.concatenate([g.ravel() for g in grads])

        theta0 = np.zeros(sum(sizes) + q)
        res = minimize(fun, theta0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.maxiter, ftol=1e-10, gtol=1e-6))
        self.Ws, self.b = unpack(res.x)
        self.n_params = sum(sizes) + q
        self.niter = res.nit
        return self

    def decision(self, Zs):
        F = np.tile(self.b, (Zs[self.act[0]].shape[0], 1)) if self.act else None
        for m, W in zip(self.act, self.Ws):
            F = F + self.sb[m] * (Zs[m] @ W) @ self.Us[m].T
        return F

    def predict(self, Zs):
        return self.decision(Zs).argmax(1)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def mean_overlap(Us):
    act = [U for U in Us if U.shape[1] > 0]
    vals = [np.linalg.norm(a.T @ b) ** 2 / min(a.shape[1], b.shape[1])
            for i, a in enumerate(act) for b in act[i + 1:]]
    return float(np.mean(vals)) if vals else np.nan


def coverage(Us, thresh=0.5):
    """Number of well-conditioned output directions spanned by the union of the
    bases: singular values of [U_1 ... U_M] larger than `thresh`. Equals R for
    mutually orthogonal bases of total rank R, and r when M bases coincide."""
    act = [U for U in Us if U.shape[1] > 0]
    s = np.linalg.svd(np.hstack(act), compute_uv=False)
    return int((s > thresh).sum())
