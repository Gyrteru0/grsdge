"""
Corrections to verify_v6_claims after reviewer's 8-point audit.

Fixes:
  C1'  Micchelli sanity check must use N > d + 1.
  C2'  Correct interpretation of break-even, both directions.
  (C3 unchanged — Hessian scan was correct.)
"""
from __future__ import annotations

import math
import numpy as np


def verify_cpd2_r2logr_fixed(d_list=(2, 3, 5, 10, 20, 50), factor_over_dplus1=3,
                              seed=0, trials=5):
    """N > d + 1 so null(P^T) is nonempty."""
    print(f"{'d':>4} {'N':>6} {'trials':>8} {'min_form':>15} {'max_form':>15}"
          f" {'all_nonneg':>12}")
    print("-" * 70)
    rng = np.random.default_rng(seed)
    for d in d_list:
        N = max(15, factor_over_dplus1 * (d + 1))  # ensure meaningful quotient
        min_val, max_val = math.inf, -math.inf
        all_ok = True
        for _ in range(trials):
            C = rng.standard_normal((N, d))
            r = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
            K = np.where(r > 0, r * r * np.log(np.clip(r, 1e-300, None)), 0.0)
            P = np.hstack([np.ones((N, 1)), C])
            _, s, Vt = np.linalg.svd(P.T, full_matrices=True)
            tol = max(P.shape) * np.finfo(float).eps * s[0]
            rank = int((s > tol).sum())
            Q = Vt[rank:].T  # (N, N - rank), nonempty when N > d + 1
            for _ in range(50):
                z = rng.standard_normal(Q.shape[1])
                z /= np.linalg.norm(z)
                lam = Q @ z
                form = float(lam @ K @ lam)
                min_val = min(min_val, form)
                max_val = max(max_val, form)
                if form < -1e-9 * abs(max_val + 1):
                    all_ok = False
        print(f"{d:>4} {N:>6} {trials:>8} {min_val:>15.4e} {max_val:>15.4e}"
              f" {str(all_ok):>12}")


def break_even_interpretation():
    """Correct meaning of N_CG* = C_dense / C_Wv."""
    print(f"{'config':>32} {'B':>6} {'q':>3} {'k':>5} {'n':>5}"
          f" {'C_Wv':>12} {'C_dense':>12} {'N_CG*':>10} {'interpretation':>30}")
    print("-" * 130)
    configs = [
        ("HIGGS-like (audit)",         3000, 20,   57,   28),
        ("HIGGS-like (published)",    14000, 20,  401,  200),
        ("small toy",                    100,  5,   21,   10),
        ("MNIST-flat",                   500, 10, 1569,  784),
        ("Epsilon",                      500, 10, 4001, 2000),
    ]
    for name, B, q, k, n in configs:
        C_Wv = 4 * B * q * k * n
        C_dense = 2 * B * B * q * (k + n) + B ** 3 / 3.0
        N_star = C_dense / C_Wv
        if N_star < 1:
            interp = "MF worse than dense on iter 1"
        elif N_star < 10:
            interp = f"MF worthwhile if CG < {N_star:.1f}"
        else:
            interp = f"MF worthwhile if CG < {N_star:.0f}"
        print(f"{name:>32} {B:>6} {q:>3} {k:>5} {n:>5}"
              f" {C_Wv:>12.3e} {C_dense:>12.3e} {N_star:>10.2f}"
              f" {interp:>30}")


if __name__ == "__main__":
    print("=" * 78)
    print("Fixed verification of v6 quantitative claims")
    print("=" * 78)
    print("\n[C1'] Micchelli-CPD, N > d+1 for meaningful null(P^T)")
    print("-" * 78)
    verify_cpd2_r2logr_fixed()
    print("\n[C2'] Matrix-free break-even, correct interpretation")
    print("-" * 78)
    break_even_interpretation()
