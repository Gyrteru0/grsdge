"""
test_metric_parity.py
=====================

Проверка ДВУХ metric parity pairs согласно уточнению меты-рецензии Round 4:

  Pair A (representation parity):
      (Y, M0=I_Y)  ≡  ((A_aff, Z_quot), M1 = diag(P^T P, I_Z))

    То есть смена базиса Y -> (A_aff, Z_quot) — линейный изоморфизм,
    сохраняющий Euclidean-quadratic на Y ↔ block-diagonal metric на
    (A_aff, Z_quot) с блоком (P^T P) на affine канале и I на quotient.

  Pair B (native whitening parity):
      ((A_aff, Z_quot), M2 = diag(η_A P^T P, K_Q^{-1}))
        ≡  ((A_aff_w, w), M = diag(η_A P^T P, I_w)),   Z = K_Q^{1/2} w

    То есть whitening Z -> w меняет только Z-block metric с K_Q^{-1} на I;
    affine канал (A_aff, метрика η_A P^T P) не трогается.

Что проверяем численно (для случайных r, J):
  1. Energy invariance: ||y||_M0^2 = <(a,z), M1 (a,z)> up to fp64
  2. Damped GN step на Pair A даёт одинаковое ΔY и P Δa + Q Δz
  3. Damped GN step на Pair B (native metric vs Euclidean-w) даёт одинаковое
     ΔZ и K_Q^{1/2} Δw

Точность: ожидаем ~1e-10 fp64 после сборки нормальных уравнений.
"""
from __future__ import annotations
import numpy as np
from multishell_quotient_layer import (
    build_C, build_P, build_K, quotient_projector, whitening,
    phi_gauss, phi_matern32, phi_TPS, phi_r3, phi_softTPS,
)


def gn_step(J, r, M, alpha):
    """Damped GN: minimize ||r - J d||^2 + alpha d^T M d.
    Normal equations: (J^T J + alpha M) d = J^T r
    """
    A = J.T @ J + alpha * M
    b = J.T @ r
    return np.linalg.solve(A, b)


def parity_A(n, radii, phi, seed=0, alpha=1e-3):
    """Pair A: augmented Y (M0=I) vs quotient (A_aff, Z_quot) (M1 = diag(P^TP, I_Z))."""
    rng = np.random.default_rng(seed)
    C, N = build_C(n, list(radii))
    P = build_P(C)
    Q = quotient_projector(P)                       # N x (N-n-1)
    npoly = P.shape[1]
    qdim = Q.shape[1]

    # Change-of-basis matrix U: Y = P a + Q z = U [a; z], U = [P | Q]
    U = np.hstack([P, Q])                            # N x (n+1+q); square (N x N)
    # sanity: rank
    assert U.shape[0] == U.shape[1] == N

    # Random forward: J_Y (m, N), r (m,), Y (N,)
    m = 3 * N
    J_Y = rng.standard_normal((m, N))
    r = rng.standard_normal(m)
    Y = rng.standard_normal(N)

    # Pair A quantities:
    # In (a, z)-coords, forward mapping y = U [a; z], hence J_(a,z) = J_Y @ U
    J_az = J_Y @ U

    # M1 metric matrix in (a, z)-basis:
    PtP = P.T @ P
    M1 = np.zeros((N, N))
    M1[:npoly, :npoly] = PtP
    M1[npoly:, npoly:] = np.eye(qdim)                # I_Z

    # M0 (in Y) = I_N
    M0 = np.eye(N)

    # ---- energy invariance ------------------------------------------
    # Decompose Y: a = (P^T P)^-1 P^T Y, z = Q^T Y  (Q^T P = 0, Q orthonormal)
    a = np.linalg.solve(PtP, P.T @ Y)
    z = Q.T @ Y
    Y_recon = P @ a + Q @ z
    err_recon = float(np.max(np.abs(Y - Y_recon)))

    energy_Y = float(Y @ Y)
    coord = np.concatenate([a, z])
    energy_az = float(coord @ M1 @ coord)
    err_energy = abs(energy_Y - energy_az)

    # ---- GN step parity ---------------------------------------------
    d_Y = gn_step(J_Y, r, M0, alpha)                 # in Y-space
    d_az = gn_step(J_az, r, M1, alpha)               # in (a, z)-space
    # Compare: d_Y should equal U @ d_az
    d_Y_from_az = U @ d_az
    err_step = float(np.max(np.abs(d_Y - d_Y_from_az)))

    return dict(err_recon=err_recon, err_energy=err_energy, err_step=err_step,
                N=N, npoly=npoly, qdim=qdim)


def parity_B(n, radii, phi, seed=0, alpha=1e-3, eta_A=1.0):
    """Pair B: quotient (A_aff, Z_quot) with M2 = diag(η_A P^TP, K_Q^{-1})
              vs         (A_aff, w)     with M  = diag(η_A P^TP, I_w),
              Z = K_Q^{1/2} w
    """
    rng = np.random.default_rng(seed)
    C, N = build_C(n, list(radii))
    P = build_P(C)
    Q = quotient_projector(P)
    npoly = P.shape[1]
    qdim = Q.shape[1]
    U = np.hstack([P, Q])

    K = build_K(C, phi)
    K_Q = Q.T @ K @ Q
    try:
        KQ_half, KQ_neg_half = whitening(K_Q)
    except RuntimeError:
        # softened non-CPD or ill-conditioned: skip
        return None

    # Random J, r
    m = 3 * N
    J_Y = rng.standard_normal((m, N))
    r = rng.standard_normal(m)

    # In (a, z)-coords: J_az = J_Y @ U;  block metric M2
    J_az = J_Y @ U
    PtP = P.T @ P
    K_Q_inv = np.linalg.inv(K_Q)
    M2 = np.zeros((N, N))
    M2[:npoly, :npoly] = eta_A * PtP
    M2[npoly:, npoly:] = K_Q_inv

    # In whitened (a, w)-coords: z = KQ_half w, so J_aw = J_az @ diag(I_a, KQ_half)
    T_ztw = np.eye(N)
    T_ztw[npoly:, npoly:] = KQ_half                  # (a, w) -> (a, z)
    J_aw = J_az @ T_ztw

    # Metric in (a, w)-coords: diag(η_A P^TP, I)
    M_aw = np.zeros((N, N))
    M_aw[:npoly, :npoly] = eta_A * PtP
    M_aw[npoly:, npoly:] = np.eye(qdim)

    # ---- energy identity: <coord, M2 coord> == <coord_w, M_aw coord_w> --
    Z_test = rng.standard_normal(qdim)
    a_test = rng.standard_normal(npoly)
    w_test = KQ_neg_half @ Z_test
    e_native = eta_A * (a_test @ PtP @ a_test) + Z_test @ K_Q_inv @ Z_test
    e_white = eta_A * (a_test @ PtP @ a_test) + w_test @ w_test
    err_energy = abs(e_native - e_white)

    # ---- GN parity: d in (a, z) vs (a, w) --------------------------------
    d_az = gn_step(J_az, r, M2, alpha)
    d_aw = gn_step(J_aw, r, M_aw, alpha)
    # Recover d_az from d_aw:  d_az_expected = T_ztw @ d_aw
    d_az_from_aw = T_ztw @ d_aw
    err_step = float(np.max(np.abs(d_az - d_az_from_aw)))

    return dict(err_energy=err_energy, err_step=err_step,
                N=N, npoly=npoly, qdim=qdim)


def main():
    kernels = [
        ("gauss", phi_gauss),
        ("matern32", phi_matern32),
        ("TPS", phi_TPS),
        ("r3", phi_r3),
        ("softTPS(1e-3)", phi_softTPS(1e-3)),
    ]
    print("=" * 96)
    print("test_metric_parity.py — Round 4 metric labels")
    print("  Pair A: (Y, M0=I) ≡ ((a,z), M1=diag(P^TP, I))")
    print("  Pair B: ((a,z), M2=diag(η_A P^TP, K_Q^{-1})) ≡ ((a,w), diag(η_A P^TP, I)),")
    print("                                                                Z = K_Q^{1/2} w")
    print("=" * 96)

    # ------- Pair A ---------
    print("\n[Pair A] (kernel-independent — только Y/(a,z) reparam)")
    print(f"{'kernel':>14} {'n':>3} {'A':>3} "
          f"{'err_recon':>12} {'err_energy':>13} {'err_gn_step':>14}")
    all_ok_A = True
    for name, phi in kernels:
        for n in [2, 5, 10]:
            for A_shells in [1, 3]:
                radii = list(np.linspace(0.5, 2.5, A_shells)) if A_shells > 1 else [1.0]
                out = parity_A(n=n, radii=radii, phi=phi)
                ok = (out['err_recon'] < 1e-10 and out['err_energy'] < 1e-8
                      and out['err_step'] < 1e-6)
                all_ok_A &= ok
                mark = "" if ok else "  <-- FAIL"
                print(f"{name:>14} {n:>3} {A_shells:>3} "
                      f"{out['err_recon']:>12.3e} {out['err_energy']:>13.3e} "
                      f"{out['err_step']:>14.3e}{mark}")

    # ------- Pair B ---------
    print("\n[Pair B] (kernel-dependent — требует K_Q ≻ 0; skip если non-CPD)")
    print(f"{'kernel':>14} {'n':>3} {'A':>3} "
          f"{'err_energy':>13} {'err_gn_step':>14}")
    all_ok_B = True
    for name, phi in kernels:
        for n in [2, 5, 10]:
            for A_shells in [1, 3]:
                radii = list(np.linspace(0.5, 2.5, A_shells)) if A_shells > 1 else [1.0]
                out = parity_B(n=n, radii=radii, phi=phi)
                if out is None:
                    print(f"{name:>14} {n:>3} {A_shells:>3}   SKIP (K_Q not PD)")
                    continue
                ok = (out['err_energy'] < 1e-6 and out['err_step'] < 1e-4)
                all_ok_B &= ok
                mark = "" if ok else "  <-- FAIL"
                print(f"{name:>14} {n:>3} {A_shells:>3} "
                      f"{out['err_energy']:>13.3e} {out['err_step']:>14.3e}{mark}")

    print()
    print(f"[Pair A] {'PASS' if all_ok_A else 'FAIL'}")
    print(f"[Pair B] {'PASS' if all_ok_B else 'FAIL'}")


if __name__ == "__main__":
    main()
