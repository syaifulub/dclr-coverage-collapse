"""Numerical check of Proposition (coverage bounds the margin): for random d-dimensional subspaces V of 1-perp
(q = 5, 10; 30 per d; zero bias; B = 1), the largest worst-class margin attainable with scores in V is computed
class by class as a second-order cone problem (SLSQP, four starts) and compared with sqrt(q d)/(q - 1)."""
import numpy as np
from scipy.optimize import minimize


def best_margin(Q, c, q):
    D = np.array([np.eye(q)[c] - np.eye(q)[j] for j in range(q) if j != c]) @ Q
    d = Q.shape[1]
    cons = [{"type": "ineq", "fun": lambda x: D @ x[:d] - x[d]}, {"type": "ineq", "fun": lambda x: 1 - x[:d] @ x[:d]}]
    best = -np.inf
    for s in range(4):
        x0 = np.r_[np.random.default_rng(s).normal(size=d) / np.sqrt(d) * 0.5, -1.0]
        r = minimize(lambda x: -x[d], x0, constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
        if r.success and np.all(D @ r.x[:d] - r.x[d] >= -1e-6) and r.x[:d] @ r.x[:d] <= 1 + 1e-6:
            best = max(best, r.x[d])
    return best


rng = np.random.default_rng(0)
for q in (5, 10):
    Bq = np.linalg.svd(np.eye(q) - 1.0 / q)[0][:, :q - 1]
    for d in range(1, q):
        g = max(min(best_margin(Bq @ np.linalg.qr(rng.normal(size=(q - 1, d)))[0], c, q) for c in range(q)) for _ in range(30))
        print(f"q={q} d={d}: largest worst-class margin {g:.4f}, bound {np.sqrt(q * d) / (q - 1):.4f}")
