"""
Проверка трёх количественных утверждений критика v6.

C1. Micchelli-CPD для r^2 log r как CPD order 2 на всех R^d.
    Достаточный критерий: если f''(t) completely monotone (или -f'(t) CM),
    то phi(r) = f(r^2) даёт CPD kernel.  Проверим численно на образцах точек
    в разных d, что (K - constant terms) restricted to nullspace of P = [1, C]
    даёт положительно определённую (после квоциентирования) форму.

C2. Matrix-free break-even.
    Точное FLOP-подсчёт по формулам критика:
        C_Wv       = 4 B q k n
        C_build    = 2 B^2 q (k + n)
        C_chol     = B^3 / 3
        N_CG*      = (C_build + C_chol) / C_Wv
    Для HIGGS-подобной конфигурации.

C3. Softened kernel Hessian для eps > 0.
    Явно вычислим ||nabla^2 phi_eps(x)||_op как функцию r = ||x|| и eps,
    посмотрим, ограничен ли он глобально или только на компактах.
"""
from __future__ import annotations

import math
import numpy as np


# ---------------------------------------------------------------------------
# C1. Micchelli CPD-2 for r^2 log r in R^d for various d
# ---------------------------------------------------------------------------

def verify_cpd2_r2logr(d_list=(2, 3, 5, 10, 20, 50), N=15, seed=0, trials=5):
    """
    Numerical CPD-2 verification: for random point sets in R^d, the augmented
    kernel matrix with polynomial null-space P_2 = [1, C] must give:
        lambda^T K lambda >= 0  for all lambda with P^T lambda = 0.

    We sample random lambda in null(P^T) and check sign.  If phi is CPD-2,
    all quadratic forms should be non-negative.
    """
    print(f"{'d':>4} {'trials':>8} {'min_form':>15} {'max_form':>15} {'all_nonneg':>12}")
    print("-" * 60)
    rng = np.random.default_rng(seed)
    for d in d_list:
        min_val, max_val = math.inf, -math.inf
        all_ok = True
        for _ in range(trials):
            C = rng.standard_normal((N, d))
            r = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
            K = np.where(r > 0, r * r * np.log(np.clip(r, 1e-300, None)), 0.0)
            P = np.hstack([np.ones((N, 1)), C])  # constants + linear
            # basis of null(P^T)
            _, s, Vt = np.linalg.svd(P.T, full_matrices=True)
            tol = max(P.shape) * np.finfo(float).eps * s[0]
            rank = int((s > tol).sum())
            Q = Vt[rank:].T  # (N, N - rank)
            for _ in range(20):
                z = rng.standard_normal(Q.shape[1])
                z /= np.linalg.norm(z)
                lam = Q @ z
                form = float(lam @ K @ lam)
                min_val = min(min_val, form)
                max_val = max(max_val, form)
                if form < -1e-9 * abs(max_val + 1):
                    all_ok = False
        print(f"{d:>4} {trials:>8} {min_val:>15.4e} {max_val:>15.4e} {str(all_ok):>12}")


# ---------------------------------------------------------------------------
# C2. Matrix-free break-even N_CG* per reviewer's own formulas
# ---------------------------------------------------------------------------

def matfree_break_even(B, q, k, n):
    C_Wv = 4 * B * q * k * n
    C_build = 2 * B * B * q * (k + n)
    C_chol = B ** 3 / 3.0
    N_star = (C_build + C_chol) / C_Wv
    return N_star, C_Wv, C_build, C_chol


def scan_break_even():
    print(f"{'config':>30} {'B':>6} {'q':>4} {'k':>6} {'n':>4} {'N_CG*':>12}"
          f" {'C_Wv/it':>14} {'C_build':>14} {'C_chol':>14}")
    print("-" * 120)
    configs = [
        ("HIGGS-like (reviewer)",      3000, 20,  57, 28),
        ("small (n=10, q=5, B=100)",   100,  5,   21, 10),
        ("MNIST-flat n=784",           500, 10, 1569, 784),
        ("Epsilon n=2000",             500, 10, 4001, 2000),
    ]
    for name, B, q, k, n in configs:
        N_star, C_Wv, C_build, C_chol = matfree_break_even(B, q, k, n)
        print(f"{name:>30} {B:>6} {q:>4} {k:>6} {n:>4}"
              f" {N_star:>12.1f} {C_Wv:>14.3e} {C_build:>14.3e} {C_chol:>14.3e}")


# ---------------------------------------------------------------------------
# C3. Softened kernel Hessian
# ---------------------------------------------------------------------------

def hessian_softened_kernel_norm(r, eps):
    """
    phi_eps(x) = 0.5 (r^2 + eps^2) log(r^2 + eps^2),  r = ||x||.
    Hessian eigenvalues (see Micchelli-style computation):
        H = alpha I + beta x x^T / r^2   (for r > 0)
    where
        alpha = log(r^2 + eps^2) + 1
        beta  = 2 r^2 / (r^2 + eps^2)
    So H is rotationally symmetric around x with eigenvalues (alpha + beta)
    (one, along x) and alpha (d-1 times).
    ||H||_op = max(|alpha|, |alpha + beta|).
    """
    t = r * r + eps * eps
    alpha = math.log(t) + 1.0
    beta = 2.0 * r * r / t
    return max(abs(alpha), abs(alpha + beta))


def scan_hessian_norm():
    print(f"{'eps':>10} {'r':>10} {'||H||_op':>14} {'note':>28}")
    print("-" * 65)
    for eps in [0.0, 0.01, 1.0, 10.0]:
        for r in [0.01, 1.0, 100.0, 10000.0, 1e10]:
            if eps == 0.0 and r == 0.0:
                continue
            hn = hessian_softened_kernel_norm(r, eps)
            note = "log-grow with r" if r > 1 else ""
            print(f"{eps:>10.2e} {r:>10.2e} {hn:>14.4e} {note:>28}")


if __name__ == "__main__":
    print("=" * 78)
    print("Verification of three quantitative claims in reviewer's v6 critique")
    print("=" * 78)

    print("\n[C1] Micchelli CPD-2 check for r^2 log r in R^d")
    print("-" * 78)
    verify_cpd2_r2logr()

    print("\n[C2] Matrix-free break-even (reviewer's own FLOP formulas)")
    print("-" * 78)
    scan_break_even()

    print("\n[C3] Softened-kernel Hessian operator norm scan")
    print("-" * 78)
    scan_hessian_norm()
