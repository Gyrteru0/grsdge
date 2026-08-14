"""
PHC verification package (Tests A/G, B, E).

Falsifying tests for the three central claims of PHC_Research_Roadmap_v5:

    Test A/G  Gauge cancellation  Q^T K_{b,c} Q = Q^T K_pure Q
              Three-branch precision study:
                (1) legacy solve on K_{b,c}
                (2) post-hoc quotient: build K_{b,c} then project
                (3) native quotient:    build K_pure directly then project
              Prediction (v5): identity holds exactly in fp64.
              Reviewer's refinement: in fp32, branch (2) suffers a floor
              c * u_fp32 ~ 0.1 at c=1e6, branch (3) has no such floor and
              behaves as kappa * u_fp32 ~ 2e-7 independent of c.

    Test B    Asymptotic b(omega_0) vs exact quadrature.
              v5 uses  b_asy(w) = 1 - gamma - ln(w).
              Reviewer flagged this is only the small-arg asymptotic.
              We compute b(w) via a spectral-mean quadrature and compare.

    Test E    Identity initialisation as functional residual path.
              For q identical packages with Y_tau = C_tau:
                (a) all X_tau coincide;
                (b) all Omega_tau coincide;
                (c) three-mode spectral analysis of W = (q-1) Omega_int + Omega_L
                    (reviewer's correction over the naive alpha/(q-1) formula).
              We measure alignment(Omega_ell, Omega_m), the spectrum of W,
              and the effective damping ratio actually experienced on each
              eigen-subspace.

All experiments are on toy scales (n in {2,5,10,50}, q in {1,2,5,50,500})
so the entire suite runs on CPU in seconds.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
from scipy import integrate

# ---------------------------------------------------------------------------
# Basic PHC kernel building blocks
# ---------------------------------------------------------------------------

EULER_GAMMA = 0.5772156649015329


def hyperoct(n: int) -> np.ndarray:
    """Constellation {0, +/- e_i} in R^n as ((2n+1), n) matrix."""
    C = np.zeros((2 * n + 1, n))
    C[1 : n + 1] = np.eye(n)
    C[n + 1 :] = -np.eye(n)
    return C


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances |a_i - b_j|^2."""
    return (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T


def K_pure(C: np.ndarray, dtype=np.float64) -> np.ndarray:
    """K_pure[i,j] = r_ij^2 * ln(r_ij);  0 at r=0.

    Uses the m ln m form directly:  r^2 ln r = 0.5 * m * ln m  with m = r^2,
    so we set  0.5 * m * ln(m + eps_of_zero) with the diagonal zeroed.
    """
    C = C.astype(dtype, copy=False)
    m = sqdist(C, C).astype(dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = 0.5 * m * np.log(np.where(m > 0, m, 1.0))
    np.fill_diagonal(K, 0)
    return K.astype(dtype)


def K_bc(C: np.ndarray, b: float, c: float, dtype=np.float64) -> np.ndarray:
    """K_{b,c}[i,j] = 0.5 * m * (ln m - 2b) + c   with the diagonal set to c.

    This matches statements 1/2/4 kernel convention  (statement 3 uses
    m(ln m - b) + c which differs only in the factor of 1/2 and a
    redefinition of b, algebraically identical).
    """
    C = C.astype(dtype, copy=False)
    m = sqdist(C, C).astype(dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = 0.5 * m * (np.log(np.where(m > 0, m, 1.0)) - 2.0 * b) + c
    # r=0 -> phi(0) = c (mollifying value)
    idx = m == 0
    K[idx] = c
    return K.astype(dtype)


def poly_basis(C: np.ndarray) -> np.ndarray:
    """P = [1, C]  giving the affine null-space of a CPD-1 kernel."""
    N = C.shape[0]
    return np.hstack([np.ones((N, 1)), C])


def quotient_Q(C: np.ndarray) -> np.ndarray:
    """Orthonormal basis of  null(P^T),  P = [1, C].

    Returns Q of shape (N, N - (n+1))  with  P^T Q = 0.
    For the hyperoctahedron in R^n we have N = 2n+1, dim null = n.
    """
    P = poly_basis(C)
    # QR of P^T gives complement basis directly, but SVD is cleanest
    _, s, Vt = np.linalg.svd(P.T, full_matrices=True)
    # tolerance based on top sv
    tol = max(P.shape) * np.finfo(P.dtype).eps * s[0]
    rank = int((s > tol).sum())
    Q = Vt[rank:].T  # (N, N-rank)
    return Q


# ---------------------------------------------------------------------------
# Test A/G:  gauge cancellation, three-branch precision study
# ---------------------------------------------------------------------------


@dataclass
class GaugeRow:
    n: int
    b: float
    c: float
    dtype: str
    branch: str  # 'legacy', 'posthoc', 'native'
    err_relF: float
    kappa_pure: float


def _relF(A: np.ndarray, ref: np.ndarray) -> float:
    denom = np.linalg.norm(ref, ord="fro")
    if denom == 0:
        return float(np.linalg.norm(A, ord="fro"))
    return float(np.linalg.norm(A - ref, ord="fro") / denom)


def test_A_gauge_cancellation() -> list[GaugeRow]:
    """
    Verify  Q^T K_{b,c} Q == Q^T K_pure Q  identity, and study three branches
    in fp32/fp16 to test the reviewer's refinement of Test G.
    """
    rows: list[GaugeRow] = []

    # (b, c) grid: teoretic (7.33, 1e6), working (5, 400), stress (10, 1000)
    settings = [
        (0.0, 0.0),      # trivial
        (5.0, 400.0),    # working (code)
        (7.33, 1.0e6),   # theoretical
        (10.0, 1000.0),  # statement 3
        (100.0, 1.0e6),  # stress
    ]
    ns = [2, 5, 10, 50]

    for n in ns:
        C = hyperoct(n)
        # Reference computation always in fp64
        Kp64 = K_pure(C, dtype=np.float64)
        Q64 = quotient_Q(C.astype(np.float64))
        ref = Q64.T @ Kp64 @ Q64
        s = np.linalg.svd(ref, compute_uv=False)
        kappa_pure = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")

        for b, c in settings:
            # -------- fp64 sanity: identity should hold exactly -----------
            Kbc64 = K_bc(C, b, c, dtype=np.float64)
            proj_bc64 = Q64.T @ Kbc64 @ Q64
            rows.append(GaugeRow(
                n=n, b=b, c=c, dtype="fp64",
                branch="posthoc_identity_check",
                err_relF=_relF(proj_bc64, ref),
                kappa_pure=kappa_pure,
            ))

            # -------- fp32 tests: three branches --------------------------
            for dtype_name, dtype in [("fp32", np.float32), ("fp16", np.float16)]:
                Cf = C.astype(dtype)
                Qf = quotient_Q(Cf).astype(dtype)

                # (2) post-hoc: materialise K_{b,c} in low precision first
                Kbc_lp = K_bc(Cf, b, c, dtype=dtype)
                proj_posthoc = (Qf.T.astype(np.float64)
                                @ Kbc_lp.astype(np.float64)
                                @ Qf.astype(np.float64))
                rows.append(GaugeRow(
                    n=n, b=b, c=c, dtype=dtype_name,
                    branch="posthoc",
                    err_relF=_relF(proj_posthoc, ref),
                    kappa_pure=kappa_pure,
                ))

                # (3) native: never form K_{b,c}
                Kp_lp = K_pure(Cf, dtype=dtype)
                proj_native = (Qf.T.astype(np.float64)
                               @ Kp_lp.astype(np.float64)
                               @ Qf.astype(np.float64))
                rows.append(GaugeRow(
                    n=n, b=b, c=c, dtype=dtype_name,
                    branch="native",
                    err_relF=_relF(proj_native, ref),
                    kappa_pure=kappa_pure,
                ))

                # (1) legacy: solve K_{b,c} x = y in low precision, measure
                #     residual after mapping back through quotient.
                #     We only report it once per (n,b,c,dtype).
                y = np.random.default_rng(0).standard_normal(2 * n + 1).astype(dtype)
                try:
                    x_lp = np.linalg.solve(Kbc_lp.astype(np.float64), y.astype(np.float64))
                    resid_bc = float(np.linalg.norm(Kbc_lp.astype(np.float64) @ x_lp - y.astype(np.float64))
                                     / np.linalg.norm(y.astype(np.float64)))
                except np.linalg.LinAlgError:
                    resid_bc = float("inf")
                rows.append(GaugeRow(
                    n=n, b=b, c=c, dtype=dtype_name,
                    branch="legacy_solve_residual",
                    err_relF=resid_bc,
                    kappa_pure=kappa_pure,
                ))

    return rows


# ---------------------------------------------------------------------------
# Test B:  b(omega_0) asymptotic vs exact quadrature
# ---------------------------------------------------------------------------
# The indifference derivation gives a spectral integral for the kernel:
#     phi(r) = int_0^{1/omega_0}  [1 - J_0(k r)] / k^3  k dk   (up to normalisation)
# For small omega_0 * r one recovers  r^2 ( ln r - b(omega_0) ) + O(...).
# The precise b(omega_0) is obtained by matching the r^2 coefficient.
#
# Here we take the concrete Wieler / Bakhvalov form of a scale-invariant
# generalised covariance for the 2D case:
#     phi_w(r) = int_0^{infty}  W(omega * omega_0) * (1 - J_0(omega r)) / omega^3  domega
# where W is a top-hat cutoff at omega_0, and match against a * r^2 ln r + b'* r^2.
#
# Rather than committing to a particular window shape, we use the algebraic
# fact (Wieler 2022 eq. 12; Matheron 1973):
#     phi(r) = r^2 ln r - b_asy(omega_0) r^2 + o(1)   as omega_0 * r -> 0
# with  b_asy(w) = 1 - gamma - ln w.
# For the FINITE cutoff and finite r we compute b_num(omega_0, r) by
#     b_num = (r^2 ln r - phi_num(r)) / r^2
# and study the departure from the asymptotic as omega_0 * r grows.

def phi_num(r: float, omega_0: float) -> float:
    """
    Numerical evaluation of the scale-invariant generalised covariance
    with a hard low-frequency cutoff at omega_0.  We use the 2D radial form:

        phi(r) = int_{omega_0}^{infty}  (1 - J_0(omega r)) / omega^3  domega

    which is finite for omega_0 > 0 and reproduces r^2 ln r in the limit
    omega_0 -> 0 up to affine terms.
    """
    from scipy.special import j0

    def integrand(omega: float) -> float:
        return (1.0 - j0(omega * r)) / (omega ** 3)

    # split the integration to help the quadrature
    val, _ = integrate.quad(
        integrand, omega_0, np.inf, limit=200, epsabs=1e-12, epsrel=1e-10
    )
    return float(val)


def test_B_b_asymptotic() -> list[dict]:
    """
    Compare  b_num(omega_0, r)  against the small-argument asymptotic
        b_asy(omega_0) = 1 - gamma - ln(omega_0).
    """
    out: list[dict] = []
    for omega_0 in [1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]:
        b_asy = 1.0 - EULER_GAMMA - math.log(omega_0)
        for r in [0.1, 1.0, 3.0]:
            # subtract the analytical r^2 ln r part and normalise
            phi = phi_num(r, omega_0)
            # phi ~ A * (r^2 ln r - b_num * r^2)  for some normalisation A.
            # We remove A by comparing ratios at two r's; simpler: use one
            # reference r_ref that fixes A = phi_ref / (r_ref^2 ln r_ref -
            # b_asy * r_ref^2), which is exact in the asymptotic limit.
            r_ref = 0.01
            phi_ref = phi_num(r_ref, omega_0)
            A = phi_ref / (r_ref ** 2 * math.log(r_ref) - b_asy * r_ref ** 2)
            phi_norm = phi / A
            b_num = (r * r * math.log(r) - phi_norm) / (r * r)
            out.append(dict(
                omega_0=omega_0,
                r=r,
                omega0_times_r=omega_0 * r,
                b_asy=b_asy,
                b_num=b_num,
                rel_err=(b_num - b_asy) / b_asy if b_asy != 0 else float("inf"),
            ))
    return out


# ---------------------------------------------------------------------------
# Test E:  identity initialisation, alignment and W spectrum
# ---------------------------------------------------------------------------
# We build a minimal PHC package model:
#     Given input x of dimension d, constellation C (2d+1 pts), coefficients
#     Lambda solve K(C,C) Lambda = Y (nodal values).  Then
#         F(x) = K(x, C) Lambda .
#     For identity initialisation we set Y_tau = C_tau so that the interpolant
#     is F(x) = x on all constellation points.
#
# For a cascade of q identical packages with layer width d we then look at:
#     H_ell(x) = feature vector of layer ell used in Khatri-Rao factorisation
#     G_ell   = residual back-signal at layer ell
#     Omega_ell = (H_ell H_ell^T) o (G_ell G_ell^T)  (Hadamard product)
#
# We evaluate alignment(Omega_i, Omega_j) = <O_i, O_j>_F / (||O_i|| ||O_j||)
# and the spectrum of  W = sum_ell Omega_ell,  comparing to the naive
# scalar prediction alpha/(q-1) and to the true three-mode decomposition
# from the reviewer's refinement.


def solve_lambda(C: np.ndarray, Y: np.ndarray, alpha_ridge: float = 1e-8) -> np.ndarray:
    """Solve (K(C,C) + alpha I) Lambda = Y."""
    K = K_bc(C, b=5.0, c=400.0, dtype=np.float64)
    K = K + alpha_ridge * np.eye(K.shape[0])
    return np.linalg.solve(K, Y)


def package_forward(x: np.ndarray, C: np.ndarray, Lambda: np.ndarray) -> np.ndarray:
    """Evaluate one PHC package at input rows of x."""
    # k(x, c) with the same kernel convention
    K_xc = np.zeros((x.shape[0], C.shape[0]))
    m = sqdist(x, C)
    b, c = 5.0, 400.0
    with np.errstate(divide="ignore", invalid="ignore"):
        K_xc = 0.5 * m * (np.log(np.where(m > 0, m, 1.0)) - 2.0 * b) + c
    K_xc[m == 0] = c
    return K_xc @ Lambda  # (batch, out_dim)


def build_identity_cascade(d: int, q: int, batch: int = 64, seed: int = 0):
    """
    Build q identical PHC packages initialised to identity, run forward on
    a random batch, collect per-layer H and G factors, form Omega matrices,
    return alignment table and the exact spectrum of W = sum Omega_ell.

    Simplification: we drop the last-layer dimensionality change and take
    all layers the same width d, then also inject a "readout" Omega_L that
    has a different G to model the reviewer's Omega_int != Omega_L point.
    """
    rng = np.random.default_rng(seed)
    C = hyperoct(d)
    Y_id = C.copy()  # identity Y

    # Lambda for identity
    Lam = solve_lambda(C, Y_id)

    # Random batch of inputs
    x = rng.standard_normal((batch, d)) * 0.5

    # Forward through q identical packages
    H_list = []
    activations = [x]
    for _ in range(q):
        # H = K(X, C) is the "feature" side of the Khatri-Rao factor
        m = sqdist(activations[-1], C)
        H = 0.5 * m * (np.log(np.where(m > 0, m, 1.0)) - 10.0) + 400.0
        H[m == 0] = 400.0
        H_list.append(H)
        activations.append(H @ Lam)

    # Residual back-signal: pretend readout is identity, target = activations[0]
    # and residual = activations[-1] - activations[0]
    R = activations[-1] - activations[0]  # (batch, d)

    # G_ell at each layer: gradient of loss = 0.5 |R|^2 wrt layer output.
    # With identity linearisation, dR/dh_ell = I for all ell, so G_ell = R.
    G_list = [R for _ in range(q)]

    # For the "different last layer" scenario, replace G_L with a projected
    # version (readout with different width, mimicking Bakhvalov's models).
    P_readout = rng.standard_normal((d, max(1, d // 2)))
    G_last = R @ P_readout @ P_readout.T  # rank d//2

    # Omega_ell = (H H^T) hadamard (G G^T),  shape (batch, batch)
    def omega(H: np.ndarray, G: np.ndarray) -> np.ndarray:
        return (H @ H.T) * (G @ G.T)

    Omegas_int = [omega(H_list[ell], G_list[ell]) for ell in range(q - 1)]
    Omega_L = omega(H_list[-1], G_last)

    # Alignment matrix on the intermediate layers only
    def align(A, B):
        na = np.linalg.norm(A, ord="fro")
        nb = np.linalg.norm(B, ord="fro")
        return float((A * B).sum() / (na * nb))

    m = len(Omegas_int)
    A_mat = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            A_mat[i, j] = align(Omegas_int[i], Omegas_int[j])

    # Full W and its spectrum
    W = sum(Omegas_int, np.zeros_like(Omega_L)) + Omega_L
    eig_W = np.linalg.eigvalsh(W)

    # For the reviewer's three-mode picture: project onto range(Omega_int)
    # via the first Omega (all Omegas_int identical up to numerical error)
    Om_int = Omegas_int[0] if Omegas_int else np.zeros_like(Omega_L)
    # Spectrum of Omega_int and Omega_L separately
    eig_int = np.linalg.eigvalsh(Om_int)
    eig_L = np.linalg.eigvalsh(Omega_L)

    return dict(
        d=d, q=q, batch=batch,
        alignment_matrix=A_mat,
        min_off_diag_alignment=float(A_mat[np.triu_indices(m, k=1)].min()) if m >= 2 else float("nan"),
        mean_off_diag_alignment=float(A_mat[np.triu_indices(m, k=1)].mean()) if m >= 2 else float("nan"),
        eig_W_top=float(eig_W[-1]),
        eig_W_bot=float(eig_W[eig_W > 1e-14].min()) if (eig_W > 1e-14).any() else 0.0,
        eig_int_top=float(eig_int[-1]),
        eig_L_top=float(eig_L[-1]),
        # Reviewer's three-mode analysis: effective damping alpha/(rank ratio)
        # is only exact when Omega_int and Omega_L commute
        commutator_norm=float(np.linalg.norm(Om_int @ Omega_L - Omega_L @ Om_int, ord="fro")
                              / max(1e-16, np.linalg.norm(Om_int, ord="fro") * np.linalg.norm(Omega_L, ord="fro"))),
    )


def test_E_identity_symmetry() -> list[dict]:
    """Sweep q in {2, 5, 50, 500} at d = 3 (small hyperoct)."""
    results = []
    for q in [2, 5, 10, 50, 100, 500]:
        r = build_identity_cascade(d=3, q=q, batch=32, seed=1)
        # do not dump the full alignment matrix; keep summary
        r.pop("alignment_matrix", None)
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Runner + reporting
# ---------------------------------------------------------------------------

def _fmt(x, w=10):
    if isinstance(x, float):
        if math.isinf(x) or math.isnan(x):
            return f"{str(x):>{w}}"
        if abs(x) >= 1e-3 and abs(x) < 1e5:
            return f"{x:>{w}.4g}"
        return f"{x:>{w}.3e}"
    return f"{str(x):>{w}}"


def report_gauge(rows: list[GaugeRow]) -> str:
    hdr = f"{'n':>3} {'b':>7} {'c':>10} {'dtype':>6} {'branch':>22} {'err_relF':>12} {'kappa':>10}"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r.n:>3} {r.b:>7.3g} {r.c:>10.3g} {r.dtype:>6} {r.branch:>22} {r.err_relF:>12.3e} {r.kappa_pure:>10.3g}"
        )
    return "\n".join(lines)


def report_B(rows: list[dict]) -> str:
    hdr = f"{'omega_0':>10} {'r':>7} {'w*r':>10} {'b_asy':>10} {'b_num':>10} {'rel_err':>12}"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r['omega_0']:>10.3g} {r['r']:>7.3g} {r['omega0_times_r']:>10.3g}"
            f" {r['b_asy']:>10.4f} {r['b_num']:>10.4f} {r['rel_err']:>12.3e}"
        )
    return "\n".join(lines)


def report_E(rows: list[dict]) -> str:
    hdr = (f"{'q':>4} {'min_align':>10} {'mean_align':>11} {'commut':>10}"
           f" {'eig_W_top':>12} {'eig_W_bot':>12} {'eig_int_top':>12} {'eig_L_top':>12}")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r['q']:>4} {r['min_off_diag_alignment']:>10.4f} {r['mean_off_diag_alignment']:>11.4f}"
            f" {r['commutator_norm']:>10.3e}"
            f" {r['eig_W_top']:>12.3e} {r['eig_W_bot']:>12.3e}"
            f" {r['eig_int_top']:>12.3e} {r['eig_L_top']:>12.3e}"
        )
    return "\n".join(lines)


def main() -> None:
    print("=" * 78)
    print("PHC verification suite: Tests A/G, B, E")
    print("=" * 78)

    print("\n[Test A/G]  Gauge cancellation, three-branch precision study")
    print("-" * 78)
    rows_A = test_A_gauge_cancellation()
    print(report_gauge(rows_A))

    print("\n[Test B]  b(omega_0) asymptotic vs numerical quadrature")
    print("-" * 78)
    rows_B = test_B_b_asymptotic()
    print(report_B(rows_B))

    print("\n[Test E]  Identity initialisation: alignment, commutator, W spectrum")
    print("-" * 78)
    rows_E = test_E_identity_symmetry()
    print(report_E(rows_E))

    # dump raw JSON alongside for the roadmap appendix
    out = {
        "test_A_gauge": [asdict(r) for r in rows_A],
        "test_B_omega": rows_B,
        "test_E_identity": rows_E,
    }
    with open("/home/user/phc_tests/results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nWrote /home/user/phc_tests/results.json")


if __name__ == "__main__":
    main()
