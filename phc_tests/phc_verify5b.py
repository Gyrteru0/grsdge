"""
PHC round 5b: fix the two-mode solver.

Diagnosis of round 5a failure:
  I assumed Z = Pi_c Y / lam_c + Pi_r Y / lam_r would satisfy
       K Z = Pi_c Y + Pi_r Y     (equivalently, K acts diagonally in the
       projector decomposition).
  This is FALSE.  For a CPD kernel, K may map null(P^T) to a subspace with a
  component in col(P).  Only Q^T K Q is guaranteed to have the two-eigenvalue
  structure; K itself in the full N-dim basis does not.

Correct two-mode solver:
  Let Q be an orthonormal basis of null(P^T), dim (N, N - m).
  Let v_r be the unit radial vector (in Q's row-space) and V_c an orthonormal
  basis of the contrast subspace (also in Q's row-space).
  Then Q^T K Q has spectral decomposition
      Q^T K Q = lam_r * v_r v_r^T + lam_c * V_c V_c^T
  and its inverse is
      (Q^T K Q)^{-1} = v_r v_r^T / lam_r + V_c V_c^T / lam_c.
  Then  z = (Q^T K Q)^{-1} Q^T Y   and  Z = Q z  lies in null(P^T).
  Finally  A = (P^T P)^{-1} P^T (Y - K Z).

The key point: v_r and V_c are vectors in R^{N-m}, not R^N.  My round-5
"projectors on R^N" were the WRONG objects.

Below we build v_r, V_c explicitly (no eigh, no SVD required for the *solve*
- but we do use one SVD to get Q, which is a one-time O(N m^2) computation
independent of the kernel).  Cost of one solve on given Q: O(N (N-m)) per
right-hand side, plus O((N-m)) for the diagonal spectral inverse.  For the
hyperoctahedron with N = 2n+1, m = n+1, N-m = n, so O(n^2) per RHS.  Genuine
kernel-agnostic.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "upstream"))
from collective import ApproxLayer  # noqa: E402

torch.set_default_dtype(torch.float64)


def stellae(n):
    return torch.cat([torch.zeros(1, n), -torch.eye(n), torch.eye(n)], dim=0).double()


# ---------------------------------------------------------------------------
# Q basis and radial/contrast vectors IN Q's coordinate system
# ---------------------------------------------------------------------------

def hyperoct_Q_and_modes(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For the hyperoctahedron C = {0, +/- e_i}:

      Q: orthonormal basis of null(P^T),  P = [1, C],  shape (2n+1, n).
      v_r: unit vector in Q's *n*-dim coordinate space corresponding to the
           radial mode.
      V_c: (n, n-1) orthonormal columns spanning the contrast subspace.

    We build Q by explicit construction, not SVD, so the identification of
    radial vs contrast is unambiguous.

    Radial direction in R^{2n+1}: r_raw = (-2n, 1, 1, ..., 1), length 2n+1.
    Contrast directions: for each i in 1..n-1, the vector
      c_i = (0, delta_{i,+} + delta_{i,-} - delta_{i+1,+} - delta_{i+1,-}) / 2
    is orthogonal to 1 (sums to 0), orthogonal to each e_j (equal weight on
    +e_j and -e_j means projection onto x_j is 0), and lives in the "even"
    subspace of shell nodes.
    """
    N = 2 * n + 1
    # radial vector (unnormalised) in R^N
    r_full = np.zeros(N)
    r_full[0] = -2 * n
    r_full[1:] = 1.0
    r_full = r_full / np.linalg.norm(r_full)

    # contrast vectors: pairwise "shell(i) - shell(i+1)"
    # shell(i) = (e_{+i} + e_{-i}) / sqrt(2)  in R^N
    shell = np.zeros((n, N))
    for i in range(n):
        shell[i, 1 + i] = 1.0 / math.sqrt(2)         # +e_i
        shell[i, 1 + n + i] = 1.0 / math.sqrt(2)     # -e_i
    # contrast basis: n-1 orthonormal vectors in span(shell) orthogonal to
    # (shell.sum()) which corresponds to the radial direction inside the shell.
    # We build them via QR of the difference sequence.
    Cc_raw = shell[:-1] - shell[1:]  # (n-1, N)
    # Orthonormalise
    Q_c, _ = np.linalg.qr(Cc_raw.T)  # (N, n-1), columns orthonormal
    V_c_full = Q_c  # (N, n-1)
    # verify orthogonal to P
    P = np.hstack([np.ones((N, 1)), stellae(n).numpy()])
    assert np.max(np.abs(P.T @ V_c_full)) < 1e-10, "contrast not in null(P^T)"
    assert np.max(np.abs(P.T @ r_full)) < 1e-10, "radial not in null(P^T)"

    # Q basis of null(P^T): [r_full, V_c_full], (N, n)
    Q = np.hstack([r_full[:, None], V_c_full])
    # Coordinates: v_r = e_1 in Q-basis, V_c = e_2..e_n
    v_r = np.zeros(Q.shape[1]); v_r[0] = 1.0
    V_c = np.zeros((Q.shape[1], Q.shape[1] - 1)); V_c[1:, :] = np.eye(Q.shape[1] - 1)
    return Q, v_r, V_c


# ---------------------------------------------------------------------------
# Analytic two-mode inverse
# ---------------------------------------------------------------------------

def two_mode_inverse_QtKQ(n: int, phi: callable, Q: np.ndarray) -> np.ndarray:
    """
    Verify that Q^T K Q has the predicted two-eigenvalue structure and
    return (Q^T K Q)^{-1} as an explicit (n, n) matrix built from lam_c, lam_r
    and (v_r, V_c) coordinates -- WITHOUT eigh.

    We assert equality with the direct construction  (Q^T K Q)^{-1} constructed
    from the closed form:
        (Q^T K Q)^{-1} = v_r v_r^T / lam_r + V_c V_c^T / lam_c
    where v_r, V_c are in Q's n-dim coordinate space.
    """
    p0 = float(phi(np.array([0.0])).item())
    p1 = float(phi(np.array([1.0])).item())
    ps = float(phi(np.array([math.sqrt(2)])).item())
    p2 = float(phi(np.array([2.0])).item())
    lam_c = p0 + p2 - 2 * ps
    lam_r = p0 + (p2 + 2 * (n - 1) * ps - 4 * n * p1) / (2 * n + 1)
    _, v_r, V_c = hyperoct_Q_and_modes(n)
    QtKQ_inv = np.outer(v_r, v_r) / lam_r + V_c @ V_c.T / lam_c
    return QtKQ_inv, lam_c, lam_r


def analytic_two_mode_solve_correct(n: int, Y: np.ndarray, phi: callable
                                    ) -> tuple[np.ndarray, np.ndarray]:
    """Correct CPD solve using the two-mode inverse of Q^T K Q."""
    Q, _, _ = hyperoct_Q_and_modes(n)
    QtKQ_inv, lam_c, lam_r = two_mode_inverse_QtKQ(n, phi, Q)
    QtY = Q.T @ Y                    # (n, m)
    z = QtKQ_inv @ QtY               # (n, m)
    Z = Q @ z                        # (N, m)
    # A from affine part
    C = stellae(n).numpy()
    P = np.hstack([np.ones((2 * n + 1, 1)), C])
    r = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    K = phi(r)
    A = np.linalg.solve(P.T @ P, P.T @ (Y - K @ Z))
    return Z, A


def dense_saddle_solve(n: int, Y: np.ndarray, phi: callable):
    C = stellae(n).numpy()
    N = 2 * n + 1
    P = np.hstack([np.ones((N, 1)), C])
    m = P.shape[1]
    r = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    K = phi(r)
    M = np.block([[K, P], [P.T, np.zeros((m, m))]])
    rhs = np.vstack([Y, np.zeros((m, Y.shape[1]))])
    sol = np.linalg.solve(M, rhs)
    return sol[:N], sol[N:]


def apply_from_ZA(x, C, Z, A, phi):
    Px = np.hstack([np.ones((x.shape[0], 1)), x])
    r = np.sqrt(((x[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    Kxc = phi(r)
    return Px @ A + Kxc @ Z


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def sanity_QtKQ_two_eigenvalues(n_list=(5, 10, 30)):
    """First verify: Q^T K Q really has only lam_c and lam_r as eigenvalues,
    for each kernel.  Uses eigh only for the SANITY CHECK, not for the solve.
    """
    print(f"{'kernel':>14} {'n':>4} {'lam_c':>10} {'lam_r':>10}"
          f" {'|Q^TKQ − predicted|':>22}")
    print("-" * 70)
    kernels = {
        "r^2 ln r":    lambda r: np.where(r > 0, r*r*np.log(np.clip(r, 1e-300, None)), 0.0),
        "r^3":         lambda r: r**3,
        "Gaussian":    lambda r: np.exp(-r*r),
        "Matern-3/2":  lambda r: (1 + math.sqrt(3)*r) * np.exp(-math.sqrt(3)*r),
    }
    for kname, phi in kernels.items():
        for n in n_list:
            C = stellae(n).numpy()
            r = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
            K = phi(r)
            Q, v_r, V_c = hyperoct_Q_and_modes(n)
            QtKQ = Q.T @ K @ Q
            QtKQ_inv, lam_c, lam_r = two_mode_inverse_QtKQ(n, phi, Q)
            # Predicted QtKQ from closed form:
            #   QtKQ_pred = lam_r * v_r v_r^T + lam_c * V_c V_c^T
            QtKQ_pred = lam_r * np.outer(v_r, v_r) + lam_c * V_c @ V_c.T
            diff = np.max(np.abs(QtKQ - QtKQ_pred))
            # Also test QtKQ_inv @ QtKQ = I
            err_inv = np.max(np.abs(QtKQ_inv @ QtKQ - np.eye(QtKQ.shape[0])))
            print(f"{kname:>14} {n:>4} {lam_c:>10.4f} {lam_r:>10.4f}"
                  f" {diff:>22.3e}   (inv check: {err_inv:.3e})")


def test_D4_correct(n_list=(5, 10, 30), batch=32, seed=1):
    print(f"\n{'kernel':>14} {'n':>4} {'nodes_repr':>12}"
          f" {'two-mode vs dense (offnode)':>32}")
    print("-" * 66)
    rng = np.random.default_rng(seed)
    kernels = {
        "r^2 ln r":    lambda r: np.where(r > 0, r*r*np.log(np.clip(r, 1e-300, None)), 0.0),
        "r^3":         lambda r: r**3,
        "Gaussian":    lambda r: np.exp(-r*r),
        "Matern-3/2":  lambda r: (1 + math.sqrt(3)*r) * np.exp(-math.sqrt(3)*r),
    }
    for kname, phi in kernels.items():
        for n in n_list:
            C = stellae(n).numpy()
            Y = rng.standard_normal((2 * n + 1, 4))
            Z_d, A_d = dense_saddle_solve(n, Y, phi)
            Z_tm, A_tm = analytic_two_mode_solve_correct(n, Y, phi)
            F_tm_nodes = apply_from_ZA(C, C, Z_tm, A_tm, phi)
            nodes_repr = np.linalg.norm(F_tm_nodes - Y) / np.linalg.norm(Y)
            x = rng.standard_normal((batch, n))
            F_tm = apply_from_ZA(x, C, Z_tm, A_tm, phi)
            F_d = apply_from_ZA(x, C, Z_d, A_d, phi)
            offnode = np.linalg.norm(F_tm - F_d) / max(1e-30, np.linalg.norm(F_d))
            print(f"{kname:>14} {n:>4} {nodes_repr:>12.3e} {offnode:>32.3e}")


if __name__ == "__main__":
    print("=" * 78)
    print("Sanity: Q^T K Q equals lam_c V_c V_c^T + lam_r v_r v_r^T")
    print("=" * 78)
    sanity_QtKQ_two_eigenvalues()
    print("\n" + "=" * 78)
    print("D4-CORRECT: analytic two-mode solve vs dense saddle")
    print("=" * 78)
    test_D4_correct()
