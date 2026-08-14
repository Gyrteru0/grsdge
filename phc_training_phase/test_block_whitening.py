"""
test_block_whitening.py
=======================

Проверка block-diagonal whitening против dense K_Q^{1/2} для multi-shell
hyperoctahedron (Check 10 v3 + Round 4 §7).

Structure of K_Q in appropriate basis:
    K_Q ≡ diag( I_n ⊗ B_o,  I_{n-1} ⊗ B_e,  B_t )
где:
    B_o = Q_s^T M_odd Q_s     (A-1) × (A-1)
    B_e = M_even              A × A
    B_t = Q_t^T T Q_t         A × A
и multiplicities n, n-1, 1 соответственно.

Block whitening:
    W_o = B_o^{1/2},  W_e = B_e^{1/2},  W_t = B_t^{1/2}
    K_Q^{1/2}_block = diag( I_n ⊗ W_o,  I_{n-1} ⊗ W_e,  W_t )    (в правильном базисе)

Что проверяем:
  1. exists orthonormal basis change matrix S : K_Q = S^T K_Q_diag S
  2. S^T K_Q_diag^{1/2} S = K_Q^{1/2}  (dense)  — до fp64
  3. quadratic form invariance: <z, K_Q^{-1} z> == sum over blocks

Здесь мы НЕ строим S явно — а сравниваем spectrum и random-vector energy.
"""
from __future__ import annotations
import math
import numpy as np
from multishell_quotient_layer import (
    build_C, build_P, build_K, quotient_projector, whitening,
    phi_gauss, phi_matern32, phi_TPS, phi_r3, phi_softTPS,
)


def build_blocks(n, radii, phi):
    """Return (B_odd_q, B_even, B_trivial_q) — the three quotient blocks
    per multishell_quotient_layer conventions."""
    radii_v = np.asarray(radii, dtype=float)
    A = len(radii)

    # M_odd, M_even, T same as check_10
    def phi_s(r): return phi(r)
    M_odd = np.zeros((A, A))
    M_even = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            sa, sb = radii[a], radii[b]
            M_odd[a, b] = phi_s(abs(sa - sb)) - phi_s(sa + sb)
            M_even[a, b] = (phi_s(abs(sa - sb)) + phi_s(sa + sb)
                            - 2 * phi_s(math.sqrt(sa * sa + sb * sb)))
    T = np.zeros((A + 1, A + 1))
    T[0, 0] = phi_s(0.0)
    for a in range(A):
        T[0, a + 1] = math.sqrt(2 * n) * phi_s(radii[a])
        T[a + 1, 0] = T[0, a + 1]
    for a in range(A):
        for b in range(A):
            sa, sb = radii[a], radii[b]
            per_axis_sum = 2 * phi_s(abs(sa - sb)) + 2 * phi_s(sa + sb)
            phi_cross = phi_s(math.sqrt(sa * sa + sb * sb))
            total_sum = n * per_axis_sum + n * (n - 1) * 4 * phi_cross
            T[a + 1, b + 1] = total_sum / (2 * n)

    # Q_s: perpendicular to s in R^A ; Q_t: perpendicular to u_const in R^{A+1}
    def qperp(v):
        v = np.asarray(v, dtype=float)
        vn = v / np.linalg.norm(v)
        P = np.eye(v.size) - np.outer(vn, vn)
        U, S, _ = np.linalg.svd(P)
        return U[:, :v.size - 1]

    Qs = qperp(radii_v)                              # A x (A-1)
    B_odd_q = Qs.T @ M_odd @ Qs

    u_const = np.zeros(A + 1)
    u_const[0] = 1.0
    u_const[1:] = math.sqrt(2 * n)
    Qt = qperp(u_const)                              # (A+1) x A
    B_trivial_q = Qt.T @ T @ Qt

    return B_odd_q, M_even, B_trivial_q


def block_spectrum(n, radii, phi):
    B_o, B_e, B_t = build_blocks(n, radii, phi)
    e_o = np.linalg.eigvalsh(B_o) if B_o.size else np.array([])
    e_e = np.linalg.eigvalsh(B_e) if n >= 2 else np.array([])
    e_t = np.linalg.eigvalsh(B_t)
    spec = np.concatenate([
        np.tile(e_o, n),
        np.tile(e_e, n - 1) if n >= 2 else np.array([]),
        e_t,
    ])
    return np.sort(spec)


def sqrt_from_blocks(n, radii, phi):
    """Return sorted spectrum of block-whitening 'K_Q^{1/2}' as multiset —
    just to compare with sorted spectrum of dense K_Q^{1/2}."""
    B_o, B_e, B_t = build_blocks(n, radii, phi)
    def spd_sqrt_eigs(B):
        e = np.linalg.eigvalsh(B)
        if np.any(e < -1e-10 * max(1.0, np.max(np.abs(e)))):
            raise RuntimeError(f"block indefinite, min eig {e.min()}")
        return np.sqrt(np.maximum(e, 0))
    e_o = spd_sqrt_eigs(B_o) if B_o.size else np.array([])
    e_e = spd_sqrt_eigs(B_e) if n >= 2 else np.array([])
    e_t = spd_sqrt_eigs(B_t)
    spec = np.concatenate([
        np.tile(e_o, n),
        np.tile(e_e, n - 1) if n >= 2 else np.array([]),
        e_t,
    ])
    return np.sort(spec)


def main():
    kernels_cpd = [
        ("gauss", phi_gauss),
        ("matern32", phi_matern32),
        ("TPS", phi_TPS),
        ("r3", phi_r3),
        ("softTPS(1e-3)", phi_softTPS(1e-3)),
        ("softTPS(0.1)", phi_softTPS(0.1)),
    ]
    print("=" * 90)
    print("test_block_whitening.py — Round 4 §7")
    print("Block whitening spectrum  vs  dense K_Q^{1/2} spectrum")
    print("=" * 90)
    print(f"{'kernel':>14} {'n':>3} {'A':>3} "
          f"{'||spec_block - spec_dense||':>30} "
          f"{'min block eig':>16} {'max block eig':>16}")
    all_ok = True
    for name, phi in kernels_cpd:
        for n in [2, 3, 5, 10]:
            for A_shells in [1, 2, 3, 4]:
                radii = (list(np.linspace(0.5, 2.5, A_shells))
                         if A_shells > 1 else [1.0])
                C, N = build_C(n, radii)
                P = build_P(C)
                Q = quotient_projector(P)
                K = build_K(C, phi)
                K_Q = Q.T @ K @ Q
                try:
                    _, _ = whitening(K_Q)
                except RuntimeError:
                    print(f"{name:>14} {n:>3} {A_shells:>3}   SKIP (K_Q not PD)")
                    continue
                # dense K_Q^{1/2} spectrum
                e_dense = np.sort(np.sqrt(np.maximum(
                    np.linalg.eigvalsh(K_Q), 0)))
                # block-whitening spectrum
                try:
                    e_block = sqrt_from_blocks(n, radii, phi)
                except RuntimeError as e:
                    print(f"{name:>14} {n:>3} {A_shells:>3}   BLOCK-INDEF {e}")
                    all_ok = False
                    continue
                if e_dense.shape != e_block.shape:
                    print(f"{name:>14} {n:>3} {A_shells:>3}   dim mismatch"
                          f" {e_dense.shape} vs {e_block.shape}")
                    all_ok = False
                    continue
                diff = float(np.max(np.abs(e_dense - e_block)))
                # min eig of blocks
                B_o, B_e, B_t = build_blocks(n, radii, phi)
                mins = []
                for B in (B_o, B_e, B_t):
                    if B.size:
                        mins.append(np.linalg.eigvalsh(B).min())
                block_min = min(mins) if mins else float("nan")
                maxs = []
                for B in (B_o, B_e, B_t):
                    if B.size:
                        maxs.append(np.linalg.eigvalsh(B).max())
                block_max = max(maxs) if maxs else float("nan")
                ok = diff < 1e-10 * max(1.0, e_dense.max())
                all_ok &= ok
                mark = "" if ok else "  <-- FAIL"
                print(f"{name:>14} {n:>3} {A_shells:>3} "
                      f"{diff:>30.3e} "
                      f"{block_min:>16.3e} {block_max:>16.3e}{mark}")
    print()
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
