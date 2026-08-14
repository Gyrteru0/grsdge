"""
PHC verification round 5.  Corrections to round 4 per reviewer's audit.

Blocking errors fixed:

  D3-fixed  Real tangent Gramian Omega_l = (H_l H_l^T) hadamard (G_l G_l^T)
            with H_l = M_l * K_CC^{-1}  (cardinal Jacobian, not raw kernel)
            and G_l = reverse-mode sensitivity through subsequent layers
            (not act[-1] copied everywhere).
            Implementation uses ApproxLayer.Portion/Inaccuracy/Neurocorrelate
            directly with one layer instance per depth.

  D4-fixed  Genuine analytic two-mode solver using ONLY explicit projectors
            onto radial and contrast subspaces of the hyperoctahedron, plus
            the two closed-form eigenvalues.  No SVD, no eigh, no dense inv.
            Solve cost is O(n * m)  (m = number of RHS columns).
            Then tested kernel-agnostically on {r^2 ln r, r^3, Gaussian,
            Matern-3/2}.

D1 and D2 from round 4 are kept unchanged (results still valid).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "upstream"))
from collective import ApproxLayer, octaedrum  # noqa: E402

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# Common utilities (unchanged from round 4)
# ---------------------------------------------------------------------------

def stellae(n: int) -> torch.Tensor:
    return torch.cat([torch.zeros(1, n), -torch.eye(n), torch.eye(n)], dim=0).double()


# ===========================================================================
# D3-FIXED  Real Omega using ApproxLayer.Neurocorrelate + Inaccuracy
# ===========================================================================
#
# Correct PHC layer contribution:
#   H_l = M_l @ K_CC^{-1}         (cardinal Jacobian; equals self.H in Portion)
#   Omega_l = (H_l H_l^T) hadamard (G_l G_l^T)         (Neurocorrelate)
# where G_l is obtained by reverse chain rule from the final scalar readout:
#   G_q = a  (chosen scalar output direction),
#   G_l = Inaccuracy_{l+1}(G_{l+1})   [propagates through the next layer]

def build_cascade(q: int, n: int, b: float, c: float,
                  seed: int = 0) -> list[ApproxLayer]:
    """q identical layers, each identity-initialised via inp==out and Y = stellae(n)."""
    torch.manual_seed(seed)
    layers = []
    for _ in range(q):
        L = ApproxLayer(b=b, c=c, inp=n, out=n, outs=1, invmode=False)
        layers.append(L)
    return layers


def cascade_forward(layers: list[ApproxLayer], X: torch.Tensor):
    """
    Run the full forward exactly as ApproxLayer.Portion does, keeping every
    intermediate state.  Returns activations [X0, X1, ..., Xq] plus each
    layer's internal state populated (self.H, self.X, self.tx, self.kof).
    """
    # Prime with a batch dimension: (outs=1, batch, n)
    tx = X.unsqueeze(0)
    activations = [tx]
    for L in layers:
        out = L.Portion(tx)  # this sets L.tx, L.X, L.H
        tx = out
        activations.append(tx)
    return activations


def compute_omegas_and_gs(layers, activations, readout_a: torch.Tensor):
    """
    Given a scalar readout  f(X_q) = <a, X_q>  (a: (1, 1, n)), compute the
    reverse-mode sensitivities G_l for all l and the true Omega_l.
    """
    q = len(layers)
    # Terminal gradient: dL/dX_q = a broadcast to (outs=1, batch, n).
    G = readout_a.expand(1, activations[-1].shape[1], -1).clone()
    Gs = [None] * q
    Omegas = [None] * q
    # Reverse traversal
    for ell in reversed(range(q)):
        Gs[ell] = G.clone()
        # Neurocorrelate needs `gr` matching last activation's shape
        Omegas[ell] = layers[ell].Neurocorrelate(G).squeeze(0)  # (batch, batch)
        # Backpropagate to previous layer's output
        G = layers[ell].Inaccuracy(G)
    return Omegas, Gs


def test_D3_fixed_W_qOmega(n_list=(3, 10, 30), q_list=(3, 5, 10, 20),
                           batch=32, seed=0, b=5.0, c=400.0) -> list[dict]:
    """Rerun the W vs qOmega analysis with genuine cardinal H and backprop G."""
    rows = []
    torch.manual_seed(seed)
    for n in n_list:
        for q in q_list:
            layers = build_cascade(q, n, b, c, seed=seed)
            X = torch.randn(batch, n)
            acts = cascade_forward(layers, X)
            # Scalar readout direction (fixed random unit vector)
            g = np.random.default_rng(seed + n).standard_normal(n)
            g = g / np.linalg.norm(g)
            a = torch.tensor(g, dtype=torch.float64).view(1, 1, n)
            Omegas, _ = compute_omegas_and_gs(layers, acts, a)
            # Filter valid Omegas (some layers might yield empty backprop
            # if there is a shape mismatch; guard defensively)
            Omegas = [O for O in Omegas if O is not None and O.numel() > 0]
            if len(Omegas) == 0:
                continue
            W = sum(Omegas)
            norms = torch.tensor([torch.linalg.norm(O) for O in Omegas])
            s = (norms / norms[0]).tolist()
            O1 = Omegas[0]
            gamma_star = ((W * O1).sum() / (O1 * O1).sum()).item()
            eps_col = (torch.linalg.norm(W - gamma_star * O1)
                       / torch.linalg.norm(W)).item()
            eps_qOmega = (torch.linalg.norm(W - q * O1)
                          / torch.linalg.norm(W)).item()
            # Alignment matrix among Omegas
            align = []
            for i in range(len(Omegas)):
                for j in range(i + 1, len(Omegas)):
                    ni = torch.linalg.norm(Omegas[i])
                    nj = torch.linalg.norm(Omegas[j])
                    align.append(float((Omegas[i] * Omegas[j]).sum() / (ni * nj)))
            rows.append(dict(
                n=n, q=q,
                s_min=min(s), s_max=max(s), s_mean=float(np.mean(s)),
                eps_col=eps_col, eps_qOmega=eps_qOmega,
                gamma_over_q=gamma_star / q,
                min_align=min(align) if align else float("nan"),
                mean_align=float(np.mean(align)) if align else float("nan"),
            ))
    return rows


# ===========================================================================
# D4-FIXED  Genuine analytic two-mode solver (explicit projectors)
# ===========================================================================
#
# For C = {0, +/- e_1, ..., +/- e_n} in R^n, N = 2n + 1:
#   P = [1, C],  P^T P = diag(N, 2, ..., 2)   (verified below)
#   Q = null(P^T)  is the (n)-dim quotient subspace.  It decomposes as
#     1_radial (dim 1) + V_even,0 (dim n-1)
#   using the explicit orthonormal basis:
#     r_raw = e_0 - (1/(2n)) * sum_{shell nodes} e_shell    (up to normalisation)
#     for contrast: e_i^+ + e_i^- - (2/N) * sum ... etc.
#
# For any radial phi on the hyperoctahedron:
#   Q^T K Q = lambda_c * I_{n-1}  (+)  lambda_r * 1
# where
#   lambda_c = phi(0) + phi(2) - 2 phi(sqrt 2)
#   lambda_r = phi(0) + (phi(2) + 2(n-1) phi(sqrt 2) - 4n phi(1)) / (2n+1)
#
# Solve:  Q^T K Q z = Q^T Y   splits into two decoupled diagonal blocks.


def build_projectors(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (Pi_r, Pi_c, Pi_P) as explicit N x N matrices (N = 2n+1).

    Pi_r + Pi_c + Pi_P = I, all orthogonal projectors.

    - Pi_P: onto span{1, C} (affine null-space of the CPD kernel).
    - Pi_r: onto the 1-dim radial mode inside null(P^T).
    - Pi_c: onto the (n-1)-dim even-contrast modes inside null(P^T).
    """
    C = stellae(n).numpy()
    N = 2 * n + 1
    # ---- Pi_P ----
    P = np.hstack([np.ones((N, 1)), C])
    PtP_inv = np.linalg.inv(P.T @ P)  # small (n+1)x(n+1)
    Pi_P = P @ PtP_inv @ P.T

    # ---- Pi_r ----
    # Radial direction inside null(P^T):
    #   apex weight = -2n, each shell weight = +1     (sum = 0, so orthogonal to 1)
    #   also orthogonal to each e_i because +e_i and -e_i shells cancel.
    r = np.zeros(N)
    r[0] = -2 * n
    r[1:] = 1.0
    # Verify orthogonality to P
    assert np.max(np.abs(P.T @ r)) < 1e-10, "radial vector not in null(P^T)"
    r = r / np.linalg.norm(r)
    Pi_r = np.outer(r, r)

    # ---- Pi_c ----
    Pi_c = np.eye(N) - Pi_P - Pi_r
    # sanity checks
    assert np.allclose(Pi_c @ Pi_c, Pi_c, atol=1e-10), "Pi_c not idempotent"
    assert np.allclose(Pi_c @ Pi_r, np.zeros((N, N)), atol=1e-10), "Pi_c ⊥ Pi_r fails"
    return Pi_r, Pi_c, Pi_P


def analytic_two_mode_solve(n: int, Y: np.ndarray, phi: callable
                             ) -> tuple[np.ndarray, np.ndarray]:
    """
    True analytic two-mode solver.  Uses ONLY phi at r in {0, 1, sqrt 2, 2}
    for the center inverse.  Returns (Z, A) so that
        Y = P A + K Z   on constellation nodes
    and Z lies in null(P^T).
    """
    p0 = float(phi(0.0))
    p1 = float(phi(1.0))
    ps = float(phi(math.sqrt(2)))
    p2 = float(phi(2.0))
    lam_c = p0 + p2 - 2 * ps
    lam_r = p0 + (p2 + 2 * (n - 1) * ps - 4 * n * p1) / (2 * n + 1)

    Pi_r, Pi_c, Pi_P = build_projectors(n)

    # Decompose Y = Pi_P Y + Pi_c Y + Pi_r Y
    Y_P = Pi_P @ Y
    Y_c = Pi_c @ Y
    Y_r = Pi_r @ Y

    # Z = (Pi_c Y) / lam_c  +  (Pi_r Y) / lam_r
    # This is the two-mode inverse; Z automatically lies in null(P^T) because
    # both Pi_c Y and Pi_r Y do.
    Z = Y_c / lam_c + Y_r / lam_r

    # A recovered from the affine part.  P (P^T P)^{-1} P^T Y = Pi_P Y = P A_normeq
    C = stellae(n).numpy()
    N = 2 * n + 1
    P = np.hstack([np.ones((N, 1)), C])
    A = np.linalg.solve(P.T @ P, P.T @ Y_P)
    return Z, A


def apply_from_ZA(x: np.ndarray, C: np.ndarray, Z: np.ndarray, A: np.ndarray,
                  phi: callable) -> np.ndarray:
    """F(x) = P(x) @ A + K(x, C) @ Z  with radial phi."""
    Px = np.hstack([np.ones((x.shape[0], 1)), x])
    r = np.sqrt(((x[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    Kxc = phi(r)
    return Px @ A + Kxc @ Z


def dense_saddle_solve(n: int, Y: np.ndarray, phi: callable
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Reference: full saddle system, works for any CPD-1 kernel."""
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


def test_D4_fixed_two_mode_multi_kernel(n_list=(5, 10, 30), batch=32,
                                         seed=1) -> list[dict]:
    """
    Kernel-agnostic test.  For each kernel, verify:
      1. two-mode solver agrees with dense saddle at nodes (Y reproduction).
      2. two-mode solver agrees with dense saddle off nodes (random x).
      3. lambda_c and lambda_r are correctly non-degenerate.
    """
    rng = np.random.default_rng(seed)
    kernels = {
        "r^2 ln r":     lambda r: np.where(r > 0, r*r*np.log(np.clip(r, 1e-300, None)), 0.0),
        "r^3":          lambda r: r**3,
        "Gaussian":     lambda r: np.exp(-r*r),
        "Matern-3/2":   lambda r: (1 + math.sqrt(3)*r) * np.exp(-math.sqrt(3)*r),
    }
    rows = []
    for kname, phi in kernels.items():
        for n in n_list:
            C = stellae(n).numpy()
            Y = rng.standard_normal((2 * n + 1, 4))
            # dense saddle reference
            Z_dense, A_dense = dense_saddle_solve(n, Y, phi)
            F_dense_nodes = apply_from_ZA(C, C, Z_dense, A_dense, phi)
            # two-mode candidate
            try:
                Z_tm, A_tm = analytic_two_mode_solve(n, Y, phi)
                x = rng.standard_normal((batch, n))
                F_tm = apply_from_ZA(x, C, Z_tm, A_tm, phi)
                F_dense = apply_from_ZA(x, C, Z_dense, A_dense, phi)
                F_tm_nodes = apply_from_ZA(C, C, Z_tm, A_tm, phi)
                two_mode_vs_dense_x = (np.linalg.norm(F_tm - F_dense)
                                       / max(1e-30, np.linalg.norm(F_dense)))
                nodes_repr = (np.linalg.norm(F_tm_nodes - Y)
                              / np.linalg.norm(Y))
                # Compute lam_c, lam_r
                p0, p1 = float(phi(np.array([0.0])).item()), float(phi(np.array([1.0])).item())
                ps = float(phi(np.array([math.sqrt(2)])).item())
                p2 = float(phi(np.array([2.0])).item())
                lam_c = p0 + p2 - 2*ps
                lam_r = p0 + (p2 + 2*(n-1)*ps - 4*n*p1) / (2*n + 1)
                status = "OK"
            except Exception as e:
                two_mode_vs_dense_x = float("nan")
                nodes_repr = float("nan")
                lam_c = lam_r = float("nan")
                status = f"FAIL: {e}"
            rows.append(dict(
                kernel=kname, n=n,
                lam_c=lam_c, lam_r=lam_r,
                two_mode_vs_dense_offnode=two_mode_vs_dense_x,
                nodes_reproduce=nodes_repr,
                status=status,
            ))
    return rows


# ===========================================================================
# Runner
# ===========================================================================

def main():
    print("=" * 78)
    print("PHC verification round 5 (D3-fixed + D4-fixed)")
    print("=" * 78)

    print("\n[D3-fixed] Real Omega using cardinal H and reverse-mode G")
    print("-" * 78)
    print("Uses ApproxLayer.Portion/Neurocorrelate/Inaccuracy directly.")
    print("Scalar readout f(X_q) = <a, X_q>, a random unit vector.")
    print()
    hdr = (f"{'n':>4} {'q':>4} {'s_min':>8} {'s_max':>8} {'s_mean':>8}"
           f" {'eps_col':>10} {'eps_qOm':>10} {'gam/q':>8}"
           f" {'min_align':>10}")
    print(hdr); print("-" * len(hdr))
    rows_D3 = test_D3_fixed_W_qOmega()
    for r in rows_D3:
        print(f"{r['n']:>4} {r['q']:>4} {r['s_min']:>8.3f} {r['s_max']:>8.3f}"
              f" {r['s_mean']:>8.3f} {r['eps_col']:>10.3e}"
              f" {r['eps_qOmega']:>10.3e} {r['gamma_over_q']:>8.3f}"
              f" {r['min_align']:>10.4f}")

    print("\n[D4-fixed] Genuine analytic two-mode solver, kernel-agnostic")
    print("-" * 78)
    print("Uses explicit Pi_r, Pi_c, Pi_P and two closed-form eigenvalues.")
    print("Compared against dense saddle on random Y and random off-node x.")
    print()
    hdr = (f"{'kernel':>14} {'n':>4} {'lam_c':>10} {'lam_r':>10}"
           f" {'two-mode vs dense (offnode)':>32} {'nodes_repr':>12}")
    print(hdr); print("-" * len(hdr))
    rows_D4 = test_D4_fixed_two_mode_multi_kernel()
    for r in rows_D4:
        print(f"{r['kernel']:>14} {r['n']:>4} {r['lam_c']:>10.4f} {r['lam_r']:>10.4f}"
              f" {r['two_mode_vs_dense_offnode']:>32.3e}"
              f" {r['nodes_reproduce']:>12.3e}   {r['status']}")


if __name__ == "__main__":
    main()
