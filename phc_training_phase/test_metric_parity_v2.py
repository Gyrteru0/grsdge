"""
test_metric_parity_v2.py
========================

Per Round 5 §9: use FOUR distinct labels, verify only meaningful pairs.

  A0  : augmented Y, metric M0 = I_Y
  Q1  : quotient (a, z), metric M1 = diag(P^T P, I_Z)
  Q2  : quotient (a, z), metric M2 = diag(η_A P^T P, K_Q^{-1})
  QW  : quotient whitened (a, w), Euclidean = diag(η_A P^T P, I_w), Z = K_Q^{1/2} w

Acceptance:
  A0 ≡ Q1            (kernel-independent reparam)
  Q2 ≡ QW            (kernel-dependent, requires K_Q ≻ 0)

MUST NOT expect:
  A0 ≡ Q2
  A0 ≡ QW
  Q1 ≡ Q2
  Q1 ≡ QW

We also demonstrate NON-equivalence numerically:
  |d_A0 - reparam(d_Q2)| > 0    strictly.
"""
from __future__ import annotations
import numpy as np

from multishell_quotient_geometry import (
    build_C, build_P, build_K, quotient_projector, whitening,
    phi_gauss, phi_matern32, phi_TPS, phi_r3, phi_softTPS,
)


def gn_step(J, r, M, alpha):
    A = J.T @ J + alpha * M
    b = J.T @ r
    return np.linalg.solve(A, b)


def run_four_metrics(n, radii, phi, seed=0, alpha=1e-3, eta_A=1.0):
    rng = np.random.default_rng(seed)
    C, N = build_C(n, list(radii))
    P = build_P(C)
    Q = quotient_projector(P)
    npoly = P.shape[1]
    qdim = Q.shape[1]
    U = np.hstack([P, Q])                                   # N x N: (a,z) -> Y

    K = build_K(C, phi)
    K_Q = Q.T @ K @ Q
    try:
        KQ_half, KQ_neg_half = whitening(K_Q)
        cpd_ok = True
    except RuntimeError:
        cpd_ok = False

    # Random forward
    m = 3 * N
    J_Y = rng.standard_normal((m, N))
    r = rng.standard_normal(m)

    # Jacobians:
    J_az = J_Y @ U                                          # (m, N): (a,z)-space
    T_ztw = np.eye(N)
    if cpd_ok:
        T_ztw[npoly:, npoly:] = KQ_half                    # (a,w)->(a,z)
    J_aw = J_az @ T_ztw

    # Metric matrices
    PtP = P.T @ P
    M_A0 = np.eye(N)                                       # in Y-space
    M_Q1 = np.zeros((N, N))
    M_Q1[:npoly, :npoly] = PtP
    M_Q1[npoly:, npoly:] = np.eye(qdim)
    M_Q2 = np.zeros((N, N))
    M_Q2[:npoly, :npoly] = eta_A * PtP
    if cpd_ok:
        M_Q2[npoly:, npoly:] = np.linalg.inv(K_Q)
    M_QW = np.zeros((N, N))
    M_QW[:npoly, :npoly] = eta_A * PtP
    M_QW[npoly:, npoly:] = np.eye(qdim)

    # GN steps
    d_A0 = gn_step(J_Y, r, M_A0, alpha)                    # in Y
    d_Q1 = gn_step(J_az, r, M_Q1, alpha)                   # in (a,z)
    d_Q2 = gn_step(J_az, r, M_Q2, alpha) if cpd_ok else None
    d_QW = gn_step(J_aw, r, M_QW, alpha) if cpd_ok else None

    # Reparam: (a,z) -> Y is Y = U @ [a; z]
    d_A0_via_Q1 = U @ d_Q1
    err_A0_Q1 = float(np.max(np.abs(d_A0 - d_A0_via_Q1)))

    # (a,w) -> (a,z) is [a; z] = T_ztw @ [a; w]
    if cpd_ok:
        d_Q2_via_QW = T_ztw @ d_QW
        err_Q2_QW = float(np.max(np.abs(d_Q2 - d_Q2_via_QW)))
        # Demonstrate NON-equivalence between A0 and Q2/QW:
        # transform d_Q2 back to Y-space via U:
        d_A0_via_Q2 = U @ d_Q2
        gap_A0_Q2 = float(np.max(np.abs(d_A0 - d_A0_via_Q2)))
    else:
        err_Q2_QW = float("nan")
        gap_A0_Q2 = float("nan")

    return dict(cpd_ok=cpd_ok,
                err_A0_Q1=err_A0_Q1,
                err_Q2_QW=err_Q2_QW,
                gap_A0_Q2=gap_A0_Q2)


def main():
    kernels = [
        ("gauss", phi_gauss),
        ("matern32", phi_matern32),
        ("TPS", phi_TPS),
        ("r3", phi_r3),
        ("softTPS(1e-3)", phi_softTPS(1e-3)),
        ("softTPS(0.1)", phi_softTPS(0.1)),
    ]
    print("=" * 100)
    print("test_metric_parity_v2.py — Round 5 §9: FOUR-label parity")
    print("Expected equivalences:  A0 ≡ Q1   and   Q2 ≡ QW")
    print("Expected non-equivalences (should be > 0): A0 vs Q2/QW")
    print("=" * 100)
    hdr = (f"{'kernel':>14} {'n':>3} {'A':>3} {'CPD':>4}"
           f" {'err_A0=Q1':>12} {'err_Q2=QW':>12}"
           f" {'gap_A0-Q2':>13}")
    print(hdr)
    all_ok = True
    for name, phi in kernels:
        for n in [2, 5, 10]:
            for A in [1, 3]:
                radii = list(np.linspace(0.5, 2.5, A)) if A > 1 else [1.0]
                out = run_four_metrics(n=n, radii=radii, phi=phi)
                ok_A0_Q1 = out['err_A0_Q1'] < 1e-8
                ok_Q2_QW = (not out['cpd_ok']) or out['err_Q2_QW'] < 1e-6
                # The gap A0 vs Q2 must NOT be tiny (metrics differ):
                gap_nontrivial = (not out['cpd_ok']) or out['gap_A0_Q2'] > 1e-6
                ok = ok_A0_Q1 and ok_Q2_QW and gap_nontrivial
                all_ok &= ok
                mark = "" if ok else "  <-- FAIL"
                cpd_str = "yes" if out['cpd_ok'] else "no"
                print(f"{name:>14} {n:>3} {A:>3} {cpd_str:>4}"
                      f" {out['err_A0_Q1']:>12.3e}"
                      f" {out['err_Q2_QW']:>12.3e}"
                      f" {out['gap_A0_Q2']:>13.3e}{mark}")
    print()
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
