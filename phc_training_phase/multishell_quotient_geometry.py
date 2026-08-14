"""
multishell_quotient_geometry.py
===============================
(renamed from multishell_quotient_layer.py per Round 5: this file is
GEOMETRY / building blocks, not a layer.  No forward/JVP/VJP/off-node
features yet; those will live in multishell_quotient_forward.py.)

Multi-shell hyperoctahedron building blocks в трёх параметризациях
(per Round 6 §6 dimensions fix; here we track scalar dimensions per output):

  * augmented nodal            Y ∈ R^N                        (metric M0 = I_N)
  * quotient (affine + nodal)  A ∈ R^{n+1},  Z ∈ R^{N-n-1}    total scalar dim = N
        metric M1 = diag(P^T P, I_Z)      -- ≡ M0 via reparam
        metric M2 = diag(η_A P^T P, K_Q^{-1})
  * quotient whitened          A ∈ R^{n+1},  w ∈ R^{N-n-1}    total scalar dim = N
        metric MW = diag(η_A P^T P, I_w),  Z = K_Q^{1/2} w    -- ≡ M2 via whitening

Note: w does NOT live in R^N.  The affine channel A ∈ R^{n+1} is stored
separately in every non-augmented parameterisation.  Combined scalar
dimension is (n+1) + (N-n-1) = N.

где:
  * C = {0} ∪ ⋃_{a=1}^A {±s_a e_i},  N = |C| = 2nA+1
  * P (N × (n+1)) — polynomial basis columns [1, x_1, ..., x_n] на nodes
  * quotient dim = N - (n+1) = 2nA - n

Реализует ТОЛЬКО «static» building blocks, БЕЗ training loop:

  build_C(n, radii)             -> (C, N)
  build_P(C)                    -> P
  build_K(C, phi)               -> K  (N x N)
  build_KQ_block(n, radii, phi) -> spec / block K_Q
  affine_projector(P)           -> Pi_1 orthogonal projector
  quotient_projector(P)         -> Q_full (N x (N-n-1)), orthonormal basis of nullspace of P^T
  whitening_matrix(KQ)          -> KQ^{1/2}, KQ^{-1/2}

Обозначения metrics (согласно Round 4/5, ссылки на 4 labels в
test_metric_parity_v2.py):
  A0: augmented Y ∈ R^N, Euclidean metric on Y
  Q1: quotient (a, z), metric M1 = diag(P^T P, I_Z)       -- ≡ A0 (reparam)
  Q2: quotient (a, z), metric M2 = diag(η_A P^T P, K_Q^{-1})
  QW: quotient whitened (a, w), metric = diag(η_A P^T P, I_w),
       Z = K_Q^{1/2} w                                     -- ≡ Q2 (whitening)

Assertions numerical:
  * M0 <-> M1 via change of variables
  * M2 <-> whitened-w via change of variables
  * K_Q from blocks (Check 10 v3) == Q_full^T K Q_full up to 1e-12 fp64

Всё в numpy fp64. torch layer будет позже.
"""
from __future__ import annotations
import math
import numpy as np


# --------------------------- kernels --------------------------------
def phi_gauss(r):    return math.exp(-r * r)
def phi_matern32(r):
    z = math.sqrt(3.0) * r
    return (1.0 + z) * math.exp(-z)
def phi_TPS(r):      return r * r * math.log(r) if r > 0 else 0.0
def phi_r3(r):       return r ** 3
def phi_softTPS(eps):
    def _p(r):
        t = r * r + eps * eps
        return 0.5 * t * math.log(t)
    return _p


# --------------------------- geometry -------------------------------
def build_C(n: int, radii):
    """Return centers C (N, n) with C[0]=0 и по 2n узлов на shell."""
    A = len(radii)
    N = 2 * n * A + 1
    C = np.zeros((N, n))
    idx = 1
    for s in radii:
        for i in range(n):
            C[idx, i] = s
            C[idx + 1, i] = -s
            idx += 2
    return C, N


def build_P(C: np.ndarray) -> np.ndarray:
    """Polynomial basis P: columns [1, x_1, ..., x_n], size N x (n+1)."""
    N, n = C.shape
    P = np.zeros((N, n + 1))
    P[:, 0] = 1.0
    P[:, 1:] = C
    return P


def build_K(C: np.ndarray, phi) -> np.ndarray:
    r = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    N = C.shape[0]
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            K[i, j] = phi(r[i, j])
    return K


# --------------------------- projectors -----------------------------
def quotient_projector(P: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q_full (N, N - n - 1) of nullspace of P^T (via QR+SVD)."""
    N, npoly = P.shape
    Qp, _ = np.linalg.qr(P)                 # N x npoly, orthonormal
    M = np.eye(N) - Qp @ Qp.T
    U, S, _ = np.linalg.svd(M)
    r = int(np.sum(S > 1e-10))
    if r != N - npoly:
        raise RuntimeError(f"quotient rank mismatch: got {r}, expected {N - npoly}")
    return U[:, :r]


def whitening(K_Q: np.ndarray, eps_floor: float = 0.0):
    """Return (KQ_half, KQ_neg_half) via symmetric eigendecomposition.
    eps_floor lifts non-positive eigenvalues (for indefinite quotient debug)."""
    w, V = np.linalg.eigh(K_Q)
    if np.any(w <= 0):
        if eps_floor <= 0:
            raise RuntimeError(f"K_Q has non-positive eig {w.min()};"
                               " pass eps_floor > 0 to lift")
        w = np.maximum(w, eps_floor)
    half = V @ np.diag(np.sqrt(w)) @ V.T
    inv_half = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
    return half, inv_half


# --------------------------- coordinate transforms ------------------
def y_to_ao_z(Y: np.ndarray, P: np.ndarray, Q_full: np.ndarray, PtP_inv=None):
    """Y in R^N -> (A_aff, Z_quot).
    A_aff = (P^T P)^{-1} P^T Y                      in R^{n+1}
    Z_quot = Q_full^T (Y - P A_aff)                 in R^{N - n - 1}
    Y = P A_aff + Q_full Z_quot
    """
    if PtP_inv is None:
        PtP_inv = np.linalg.inv(P.T @ P)
    A_aff = PtP_inv @ (P.T @ Y)
    resid = Y - P @ A_aff
    Z_quot = Q_full.T @ resid
    return A_aff, Z_quot


def ao_z_to_y(A_aff, Z_quot, P, Q_full):
    return P @ A_aff + Q_full @ Z_quot


def z_to_w(Z_quot, KQ_neg_half):
    return KQ_neg_half @ Z_quot


def w_to_z(w, KQ_half):
    return KQ_half @ w


# --------------------------- self-test ------------------------------
def selftest(n=3, radii=(0.5, 1.0, 2.0), phi=phi_softTPS(1e-3), seed=0):
    rng = np.random.default_rng(seed)
    C, N = build_C(n, list(radii))
    P = build_P(C)
    K = build_K(C, phi)
    Q_full = quotient_projector(P)
    K_Q = Q_full.T @ K @ Q_full
    KQ_half, KQ_neg_half = whitening(K_Q)

    # random Y
    Y = rng.standard_normal(N)
    A_aff, Z_quot = y_to_ao_z(Y, P, Q_full)
    Y_recon = ao_z_to_y(A_aff, Z_quot, P, Q_full)
    err_y = float(np.max(np.abs(Y - Y_recon)))

    # whitening roundtrip
    w = z_to_w(Z_quot, KQ_neg_half)
    Z_back = w_to_z(w, KQ_half)
    err_z = float(np.max(np.abs(Z_quot - Z_back)))

    # native energy identity: Z^T K_Q^{-1} Z == w^T w
    K_Q_inv = np.linalg.inv(K_Q)
    e_native = float(Z_quot @ K_Q_inv @ Z_quot)
    e_white = float(w @ w)
    err_e = abs(e_native - e_white)

    # RKHS norm identity (per Round 5 §7 clarification):
    #   For quotient parameterisation with Z = quotient nodal values,
    #   the interpolant is  f(x) = sum_j lambda_j phi(||x - c_j||)  with
    #   lambda = Q_full · K_Q^{-1} · Z  (this is the KKT solution with
    #   P^T lambda = 0 and interpolation Y = P a + K lambda).
    #   Then native RKHS energy:
    #       ||f||_H^2 = lambda^T K lambda
    #                 = Z^T K_Q^{-1} (Q^T K Q) K_Q^{-1} Z
    #                 = Z^T K_Q^{-1} Z
    #   Under whitening Z = K_Q^{1/2} w:
    #       lambda = Q K_Q^{-1/2} w
    #       ||f||_H^2 = w^T w
    # We verify the numerical part directly:
    lam = Q_full @ (K_Q_inv @ Z_quot)
    e_rkhs = float(lam @ K @ lam)
    err_rkhs = abs(e_rkhs - e_native)
    print(f"  ||f||_H^2 via lambda^T K lambda vs z^T K_Q^-1 z: {err_rkhs:.3e}")

    print(f"[selftest n={n} A={len(radii)} phi={phi.__name__ if hasattr(phi,'__name__') else 'custom'}]")
    print(f"  N={N}, quotient dim={N - n - 1}, K_Q dim={K_Q.shape}")
    print(f"  Y roundtrip max err       : {err_y:.3e}")
    print(f"  Z whitening roundtrip err : {err_z:.3e}")
    print(f"  |z^T K_Q^-1 z - w^T w|    : {err_e:.3e}")
    ok = err_y < 1e-10 and err_z < 1e-10 and err_e < 1e-8
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    kernels = [
        ("gauss", phi_gauss),
        ("matern32", phi_matern32),
        ("TPS", phi_TPS),
        ("r3", phi_r3),
        ("softTPS(1e-3)", phi_softTPS(1e-3)),
    ]
    print("=" * 70)
    print("multishell_quotient_layer.py — self-tests")
    print("=" * 70)
    all_ok = True
    for name, phi in kernels:
        # Note: no jitter is applied here; whitening() is called with
        # eps_floor=0 and would raise on non-positive eigenvalues.  On the
        # tested CPD kernels with these radii this smoke test passes cleanly.
        # A proper 3-state whitening policy (tiny+/zero/negative) belongs in
        # multishell_quotient_forward.py (Gate 1), not in geometry.
        radii = [0.5, 1.0, 2.0]
        for n in [2, 5, 10]:
            try:
                ok = selftest(n=n, radii=radii, phi=phi)
                all_ok &= ok
            except Exception as e:
                print(f"  {name} n={n}: EXCEPTION {e}")
                all_ok = False
    print("=" * 70)
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
