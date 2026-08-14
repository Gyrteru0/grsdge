"""
Additional PHC verification (round 2).

Two claims from v5-new that need independent check:

    Claim 1 (§2.2, "12-35% identity error in the code"):
        In the current finite (b,c) implementation, initialising Y_tau = C_tau
        does NOT produce F(x) = x.  The claimed relative error is 12-35% for
        n in {5..60}.
        We reproduce collective.py's forward path faithfully (no polynomial
        block, working (b,c)=(5,400)), initialise Y = C, evaluate F on a
        random batch, measure ||F(x) - x|| / ||x||.

    Claim 2 (§2.2, kernel-agnostic quotient spectrum):
        For any radial kernel  phi(r)  on the hyperoctahedron the quotient
        Gramian has at most two distinct eigenvalues:
            lambda_contrast = phi(0) + phi(2) - 2 phi(sqrt(2))     (mult n-1)
            lambda_radial   = phi(0)
                            + [phi(2) + 2(n-1) phi(sqrt(2)) - 4n phi(1)]
                              / (2n+1)                             (mult 1)
        We verify by direct diagonalisation of Q^T K(C,C) Q for a range of
        kernels and n's, comparing the eigenvalues to the formulas.
"""
import math
import numpy as np

# ---------- constellation / helpers -----------------------------------------

def hyperoct(n: int) -> np.ndarray:
    C = np.zeros((2 * n + 1, n))
    C[1:n+1] = np.eye(n)
    C[n+1:] = -np.eye(n)
    return C


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A*A).sum(1)[:, None] + (B*B).sum(1)[None, :] - 2.0 * A @ B.T


def K_bc(X: np.ndarray, Y: np.ndarray, b: float, c: float) -> np.ndarray:
    """Kernel matrix K(X, Y) with the code convention 0.5 m (ln m - 2b) + c."""
    m = sqdist(X, Y)
    K = np.zeros_like(m)
    mask = m > 0
    K[mask] = 0.5 * m[mask] * (np.log(m[mask]) - 2*b) + c
    K[~mask] = c  # phi(0) = c
    return K


def K_radial(X: np.ndarray, Y: np.ndarray, phi) -> np.ndarray:
    """K_ij = phi(||x_i - y_j||) for arbitrary radial phi."""
    m = sqdist(X, Y)
    m = np.clip(m, 0.0, None)
    r = np.sqrt(m)
    return phi(r)


def quotient_Q(C: np.ndarray) -> np.ndarray:
    """Orthonormal basis of null(P^T),  P = [1, C].  For hyperoct (2n+1, n)."""
    P = np.hstack([np.ones((C.shape[0], 1)), C])
    _, s, Vt = np.linalg.svd(P.T, full_matrices=True)
    tol = max(P.shape) * np.finfo(P.dtype).eps * s[0]
    rank = int((s > tol).sum())
    return Vt[rank:].T


# ---------- Claim 1: identity error in the finite (b,c) code ---------------

def identity_error_finite(n: int, b: float = 5.0, c: float = 400.0,
                          batch: int = 128, seed: int = 0,
                          x_scale: float = 0.5) -> dict:
    """
    Reproduce collective.py forward: single package, K + sigma^2 I inverse
    with sigma = 0 (i.e. only the c-mollification), no polynomial block.

        Lambda = K(C,C)^{-1} Y     with Y = C
        F(x)   = K(x, C) @ Lambda

    Measure ||F(x) - x|| / ||x|| on a random Gaussian batch.
    """
    rng = np.random.default_rng(seed)
    C = hyperoct(n)
    K_CC = K_bc(C, C, b, c)
    # code does not add sigma^2 I in the K_CC of forward; only b,c mollify
    Lam = np.linalg.solve(K_CC, C)  # nodal values Y = C
    x = rng.standard_normal((batch, n)) * x_scale
    K_xC = K_bc(x, C, b, c)
    Fx = K_xC @ Lam
    rel = np.linalg.norm(Fx - x, axis=1) / np.linalg.norm(x, axis=1)
    return dict(
        n=n, x_scale=x_scale, batch=batch,
        rel_err_mean=float(rel.mean()),
        rel_err_med=float(np.median(rel)),
        rel_err_min=float(rel.min()),
        rel_err_max=float(rel.max()),
        cond_K=float(np.linalg.cond(K_CC)),
    )


def identity_error_quotient(n: int, batch: int = 128, seed: int = 0,
                             x_scale: float = 0.5) -> dict:
    """
    Augmented quotient forward: F(x) = affine part exactly reproduces x
    when the constellation supports the affine null-space.  Concretely
    we fit  F(x) = P(x) A + [K_pure(x,C) - P(x)(P'P)^{-1} P'K_pure] Z
    on data Y = C, so the affine block reads A = [0; I] and Z solves
    the quotient system.  Identity should be exact up to fp64 noise.
    """
    rng = np.random.default_rng(seed)
    C = hyperoct(n)
    P = np.hstack([np.ones((C.shape[0], 1)), C])       # (2n+1, n+1)
    # pure kernel r^2 ln r
    def phi(r): return np.where(r > 0, r*r*np.log(np.clip(r, 1e-30, None)), 0.0)
    K = K_radial(C, C, phi)
    # solve  [K  P] [Z]   [Y]
    #        [P' 0] [A] = [0]
    N = C.shape[0]; m = P.shape[1]
    M = np.block([[K, P], [P.T, np.zeros((m, m))]])
    rhs = np.vstack([C, np.zeros((m, C.shape[1]))])   # target Y = C, moment cond
    sol = np.linalg.solve(M, rhs)
    Z, A = sol[:N], sol[N:]
    x = rng.standard_normal((batch, n)) * x_scale
    Px = np.hstack([np.ones((batch, 1)), x])
    Kx = K_radial(x, C, phi)
    Fx = Px @ A + Kx @ Z
    rel = np.linalg.norm(Fx - x, axis=1) / np.linalg.norm(x, axis=1)
    return dict(
        n=n, x_scale=x_scale, batch=batch,
        rel_err_mean=float(rel.mean()),
        rel_err_med=float(np.median(rel)),
        rel_err_max=float(rel.max()),
    )


# ---------- Claim 2: kernel-agnostic quotient spectrum ---------------------

def predicted_eigs(n: int, phi) -> tuple[float, float]:
    """Formula from v5-new §2.2."""
    p0 = float(phi(np.array([0.0])))
    p1 = float(phi(np.array([1.0])))
    ps = float(phi(np.array([math.sqrt(2)])))
    p2 = float(phi(np.array([2.0])))
    lam_contrast = p0 + p2 - 2*ps
    lam_radial   = p0 + (p2 + 2*(n-1)*ps - 4*n*p1) / (2*n + 1)
    return lam_contrast, lam_radial


def measured_eigs(n: int, phi) -> np.ndarray:
    C = hyperoct(n)
    K = K_radial(C, C, phi)
    Q = quotient_Q(C)
    G = Q.T @ K @ Q
    # symmetrise numerically
    G = 0.5 * (G + G.T)
    w = np.linalg.eigvalsh(G)
    return w


def check_spectrum(kernels: dict, ns: list[int]) -> list[dict]:
    rows = []
    for name, phi in kernels.items():
        for n in ns:
            eigs = measured_eigs(n, phi)
            # distinct eigenvalues (tolerance)
            eigs_sorted = np.sort(eigs)
            tol = max(1e-10, 1e-8 * abs(eigs_sorted).max())
            distinct = []
            for e in eigs_sorted:
                if not distinct or abs(e - distinct[-1]) > tol:
                    distinct.append(e)
            n_distinct = len(distinct)
            lc_pred, lr_pred = predicted_eigs(n, phi)
            # find measured multiplicities near predicted
            def mult_near(target):
                return int(np.sum(np.abs(eigs - target) < tol))
            m_contrast = mult_near(lc_pred)
            m_radial   = mult_near(lr_pred)
            # relative error of prediction
            def rel(a, b):
                d = max(abs(a), abs(b), 1e-30)
                return abs(a - b) / d
            # find closest measured to each predicted
            close_c = float(min(abs(eigs - lc_pred)))
            close_r = float(min(abs(eigs - lr_pred)))
            rows.append(dict(
                kernel=name, n=n,
                n_distinct=n_distinct,
                lam_contrast_pred=lc_pred,
                lam_radial_pred=lr_pred,
                closest_to_contrast=close_c,
                closest_to_radial=close_r,
                mult_contrast_measured=m_contrast,
                mult_radial_measured=m_radial,
                expected_dim_quotient=eigs.size,
                expected_mult_contrast=n - 1,
                expected_mult_radial=1,
            ))
    return rows


# ---------- main -----------------------------------------------------------

def main():
    print("=" * 78)
    print("PHC verification round 2")
    print("=" * 78)

    # ---- Claim 1: identity error in finite code -------------------------
    print("\n[Claim 1]  Identity error in the finite (b=5, c=400) forward")
    print("           (no polynomial block, exactly what collective.py does)")
    print("-" * 78)
    print(f"{'n':>4} {'x_scale':>8} {'rel_med':>10} {'rel_mean':>10}"
          f" {'rel_min':>10} {'rel_max':>10} {'cond(K)':>12}")
    for n in [5, 10, 20, 30, 60, 100]:
        for xs in [0.5, 1.0, 2.0]:
            r = identity_error_finite(n=n, x_scale=xs)
            print(f"{r['n']:>4} {r['x_scale']:>8.2f} {r['rel_err_med']:>10.3f}"
                  f" {r['rel_err_mean']:>10.3f} {r['rel_err_min']:>10.3f}"
                  f" {r['rel_err_max']:>10.3f} {r['cond_K']:>12.3e}")

    print("\n[Claim 1b] Same measurement in the AUGMENTED QUOTIENT forward")
    print("           (correct polynomial block; identity should be exact)")
    print("-" * 78)
    print(f"{'n':>4} {'x_scale':>8} {'rel_med':>10} {'rel_mean':>10}"
          f" {'rel_max':>10}")
    for n in [5, 10, 20, 60]:
        for xs in [0.5, 1.0, 2.0]:
            r = identity_error_quotient(n=n, x_scale=xs)
            print(f"{r['n']:>4} {r['x_scale']:>8.2f} {r['rel_err_med']:>10.3e}"
                  f" {r['rel_err_mean']:>10.3e} {r['rel_err_max']:>10.3e}")

    # ---- Claim 2: kernel-agnostic spectrum ------------------------------
    print("\n[Claim 2]  Two-eigenvalue quotient spectrum, kernel-agnostic")
    print("-" * 78)
    kernels = {
        "r^2 ln r": lambda r: np.where(r > 0, r*r*np.log(np.clip(r, 1e-30, None)), 0.0),
        "r^3": lambda r: r**3,
        "exp(-r^2)": lambda r: np.exp(-r*r),
        "Matern-3/2": lambda r: (1 + math.sqrt(3)*r) * np.exp(-math.sqrt(3)*r),
        "inv-multiquad": lambda r: 1.0/np.sqrt(1 + r*r),
        "r^4 ln r": lambda r: np.where(r > 0, r**4 * np.log(np.clip(r, 1e-30, None)), 0.0),
    }
    rows = check_spectrum(kernels, ns=[2, 5, 10, 30])
    hdr = (f"{'kernel':>14} {'n':>4} {'#distinct':>10} {'|meas-pred|_c':>15}"
           f" {'|meas-pred|_r':>15} {'mult_c':>7} {'mult_r':>7}"
           f" {'exp c':>7} {'exp r':>7}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['kernel']:>14} {r['n']:>4} {r['n_distinct']:>10}"
              f" {r['closest_to_contrast']:>15.3e} {r['closest_to_radial']:>15.3e}"
              f" {r['mult_contrast_measured']:>7} {r['mult_radial_measured']:>7}"
              f" {r['expected_mult_contrast']:>7} {r['expected_mult_radial']:>7}")


if __name__ == "__main__":
    main()
