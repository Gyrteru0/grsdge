"""
multishell_block_basis.py
=========================

Explicit change-of-basis U_block for multi-shell hyperoctahedron.

Per Round 5 §5 review: block spectrum equality was verified in Round 4, but
NOT operator equality.  Different symmetric matrices can share a spectrum.
To make block whitening a real production backend, we need an EXPLICIT
orthonormal U_block that intertwines the dense quotient operator K_Q and
the block-diagonal K_block:

    U_block^T K_Q U_block  =  K_block
    U_block K_block^{1/2} U_block^T  =  K_Q^{1/2}
    U_block K_block^{-1/2} U_block^T =  K_Q^{-1/2}

Construction (nodal-space representation, then projected to Q_full basis).

Notation:
  * n = ambient dim
  * A = number of shells, radii s_1 < ... < s_A
  * Nodes:
      index 0     -> origin (apex)
      index 1 + 2n*(a) + 2*(i)     -> +s_{a+1} e_{i+1}
      index 1 + 2n*(a) + 2*(i) + 1 -> -s_{a+1} e_{i+1}
    Total N = 2nA + 1.

Sectors in nodal space (before dividing out Π_1):

  ODD SECTOR (per coordinate i, per shell a):
    e_odd_{i, a}[node k]:
        +1/sqrt(2)  if node k is (+s_a e_i)
        -1/sqrt(2)  if node k is (-s_a e_i)
         0          otherwise
    Total: n * A orthonormal vectors.
    On these vectors K acts as I_n ⊗ M_odd.
    Removing Π_1: for each fixed i, kill direction with shell-weights
    ∝ s = (s_1,...,s_A).  Result: n * (A-1)-dim subspace, and the
    restricted operator is I_n ⊗ (Q_s^T M_odd Q_s) = I_n ⊗ B_o.

  EVEN SECTOR (per shell a, per contrast v of shape n-1):
    e_even_{a, v}[node k]:
        v[j] / sqrt(2)  if node k is (±s_a e_{j+1}) (both signs get +)
        0               otherwise
    We fix an orthonormal basis of null(all_ones) in R^n:
        columns of V_even in R^{n x (n-1)}.
    Total: A * (n-1) orthonormal vectors.
    On these vectors K acts as I_{n-1} ⊗ M_even (after basis choice).

  TRIVIAL SECTOR (apex + radial):
    e_t_apex[node k]: 1 if k=0, else 0
    e_t_shell_a[node k]: 1/sqrt(2n) for both ±s_a e_j across all j, else 0
    Total: A + 1 orthonormal vectors.
    On these K acts as T (per Check 10 v3 block).
    Removing constant polynomial: kill direction u_const = (1, sqrt(2n),..., sqrt(2n));
    result: A-dim, restricted operator Q_t^T T Q_t = B_t.

Assembly:
    U_block_full ∈ R^{N x (2nA+1)} — orthonormal, corresponds to
        (odd n*A) ⊕ (even A*(n-1)) ⊕ (trivial A+1)
    K acts on this basis as diag(I_n⊗M_odd, I_{n-1}⊗M_even, T).

    U_block_quot ∈ R^{N x (2nA - n)} — orthonormal quotient basis
    obtained by applying (Q_s or Q_t) restrictions to odd/trivial slots.

Verification:
    U_block_quot spans the same subspace as Q_full (columns of Q_full form
    another orthonormal basis of quotient).  So
        U_block_quot^T K U_block_quot  ==  K_block_quot (block-diagonal)
    and eigenvalues match K_Q = Q_full^T K Q_full (which was Round 4 test).
"""
from __future__ import annotations
import math
import numpy as np

from multishell_quotient_geometry import (
    build_C, build_P, build_K, quotient_projector,
    phi_gauss, phi_matern32, phi_TPS, phi_r3, phi_softTPS,
)


# ------------------- helper: null-space basis -----------------------
def _null_basis(v):
    """Orthonormal basis of null(v^T) for vector v (dim v.size - 1)."""
    v = np.asarray(v, dtype=float)
    vn = v / np.linalg.norm(v)
    P = np.eye(v.size) - np.outer(vn, vn)
    U, S, _ = np.linalg.svd(P)
    return U[:, :v.size - 1]


def _even_contrast_basis(n):
    """Orthonormal basis of null(all_ones) in R^n."""
    ones = np.ones(n)
    return _null_basis(ones)                        # (n, n-1)


# ------------------- node indexing ---------------------------------
def node_index(a, i, sign, n):
    """Return nodal index (1-based structure inside array of size 2nA+1)."""
    # sign: +1 -> first, -1 -> second
    s_off = 0 if sign > 0 else 1
    return 1 + 2 * n * a + 2 * i + s_off


# ------------------- odd sector -----------------------------------
def odd_basis_nodal(n, A):
    """Return e_odd (N, n*A) — orthonormal vectors indexed by (i, a).
    e_odd[:, i*A + a]  is the (i, a) basis vector.
    """
    N = 2 * n * A + 1
    B = np.zeros((N, n * A))
    for i in range(n):
        for a in range(A):
            k_plus  = node_index(a, i, +1, n)
            k_minus = node_index(a, i, -1, n)
            col = i * A + a
            B[k_plus, col]  = +1.0 / math.sqrt(2.0)
            B[k_minus, col] = -1.0 / math.sqrt(2.0)
    return B                                        # (N, nA)


# ------------------- even sector ----------------------------------
def even_basis_nodal(n, A):
    """Return e_even (N, (n-1)*A) — orthonormal.
    Column ordering CONTRAST-MAJOR so that acting by K gives (n-1) copies
    of M_even (A x A each), matching K_block_full layout:
        col(r, a) = r * A + a,  r in [0, n-1),  a in [0, A)
    Formula:
        e_even_{r, a}[±s_a e_j] = V[j, r] / sqrt(2)
        else 0.
    where V ∈ R^{n × (n-1)} is orthonormal basis of null(all_ones).
    """
    if n < 2:
        return np.zeros((2 * n * A + 1, 0))
    N = 2 * n * A + 1
    V = _even_contrast_basis(n)                    # (n, n-1)
    B = np.zeros((N, (n - 1) * A))
    for r in range(n - 1):
        for a in range(A):
            for j in range(n):
                k_plus  = node_index(a, j, +1, n)
                k_minus = node_index(a, j, -1, n)
                coef = V[j, r] / math.sqrt(2.0)
                B[k_plus,  r * A + a] = coef
                B[k_minus, r * A + a] = coef
    return B                                        # (N, (n-1)*A)


# ------------------- trivial sector -------------------------------
def trivial_basis_nodal(n, A):
    """Return e_t (N, A+1) — orthonormal apex + radial-sum vectors."""
    N = 2 * n * A + 1
    B = np.zeros((N, A + 1))
    B[0, 0] = 1.0                                   # apex
    for a in range(A):
        col = 1 + a
        for j in range(n):
            k_plus  = node_index(a, j, +1, n)
            k_minus = node_index(a, j, -1, n)
            B[k_plus, col]  = 1.0 / math.sqrt(2.0 * n)
            B[k_minus, col] = 1.0 / math.sqrt(2.0 * n)
    return B                                        # (N, A+1)


# ------------------- full-nodal U_block ---------------------------
def U_block_full_nodal(n, A):
    """Orthonormal basis of full nodal space in block order.
    Total columns = nA + A(n-1) + (A+1) = 2nA + 1 = N.  Should equal I_N
    up to a rotation.
    """
    Bo = odd_basis_nodal(n, A)                     # nA
    Be = even_basis_nodal(n, A)                    # A(n-1)
    Bt = trivial_basis_nodal(n, A)                 # A+1
    return np.hstack([Bo, Be, Bt])                 # (N, N)


# ------------------- quotient U_block ------------------------------
def U_block_quot(n, radii):
    """Orthonormal basis of quotient (nodal / Π_1) space in block order.
    Removes 1 direction per coordinate from odd (mult n), leaves even
    untouched, removes 1 direction from trivial.  Total columns 2nA - n.
    """
    A = len(radii)
    radii_v = np.asarray(radii, dtype=float)

    # Odd: for each coordinate i, kill direction s in R^A
    Qs = _null_basis(radii_v)                      # (A, A-1)
    Bo_full = odd_basis_nodal(n, A)                # (N, nA)
    # apply Qs to each n-block: Bo_full is arranged as (i, a); for each i
    # of size A, multiply on the right by Qs (which mixes shells only).
    N = Bo_full.shape[0]
    Bo_q = np.zeros((N, n * (A - 1)))
    for i in range(n):
        Bo_i = Bo_full[:, i * A:(i + 1) * A]       # (N, A)
        Bo_q[:, i * (A - 1):(i + 1) * (A - 1)] = Bo_i @ Qs

    # Even: full
    Be = even_basis_nodal(n, A)                    # (N, A(n-1))

    # Trivial: kill direction u_const = (1, sqrt(2n),...,sqrt(2n)) in R^{A+1}
    u_const = np.zeros(A + 1)
    u_const[0] = 1.0
    u_const[1:] = math.sqrt(2 * n)
    Qt = _null_basis(u_const)                      # (A+1, A)
    Bt_full = trivial_basis_nodal(n, A)            # (N, A+1)
    Bt_q = Bt_full @ Qt                            # (N, A)

    U = np.hstack([Bo_q, Be, Bt_q])                # (N, 2nA - n)
    return U


# ------------------- block K in block basis -----------------------
def K_block_full(n, radii, phi):
    """Block-diagonal representation of K in FULL (pre-quotient) block basis.
    Returns matrix of size N x N: diag(I_n ⊗ M_odd, I_{n-1} ⊗ M_even, T).
    """
    A = len(radii)
    N = 2 * n * A + 1

    # M_odd, M_even, T same as Check 10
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

    Kb = np.zeros((N, N))
    off = 0
    for i in range(n):
        Kb[off:off + A, off:off + A] = M_odd
        off += A
    for k in range(n - 1):
        Kb[off:off + A, off:off + A] = M_even
        off += A
    Kb[off:off + A + 1, off:off + A + 1] = T
    assert off + A + 1 == N
    return Kb


def K_block_quot(n, radii, phi):
    """Block-diagonal K in QUOTIENT block basis.
    diag(I_n ⊗ B_o, I_{n-1} ⊗ M_even, B_t) with B_o = Q_s^T M_odd Q_s,
    B_t = Q_t^T T Q_t.
    """
    from multishell_quotient_geometry import build_C, build_K  # noqa
    A = len(radii)
    radii_v = np.asarray(radii, dtype=float)

    Kb_full = K_block_full(n, radii, phi)
    # Extract the three raw blocks:
    off = 0
    M_odd = Kb_full[off:off + A, off:off + A]
    off += A * n
    M_even = Kb_full[off:off + A, off:off + A]
    off += A * (n - 1)
    T = Kb_full[off:off + A + 1, off:off + A + 1]

    Qs = _null_basis(radii_v)                      # (A, A-1)
    B_o = Qs.T @ M_odd @ Qs

    u_const = np.zeros(A + 1)
    u_const[0] = 1.0
    u_const[1:] = math.sqrt(2 * n)
    Qt = _null_basis(u_const)                      # (A+1, A)
    B_t = Qt.T @ T @ Qt

    # Assemble diag
    dim_q = n * (A - 1) + (n - 1) * A + A
    Kb = np.zeros((dim_q, dim_q))
    off = 0
    for i in range(n):
        Kb[off:off + (A - 1), off:off + (A - 1)] = B_o
        off += A - 1
    for k in range(n - 1):
        Kb[off:off + A, off:off + A] = M_even
        off += A
    Kb[off:off + A, off:off + A] = B_t
    assert off + A == dim_q
    return Kb


# ------------------- operator equality tests ----------------------
def check_orthonormal(U, name="U"):
    G = U.T @ U
    return float(np.max(np.abs(G - np.eye(U.shape[1]))))


def test_operator_equality(n, radii, phi, verbose=False):
    """Round 5 §5: real operator equality tests (not just spectrum)."""
    A = len(radii)
    C, N = build_C(n, radii)
    P = build_P(C)
    K = build_K(C, phi)

    # ---------- FULL block basis: U_full is orthonormal (square) -----
    U_full = U_block_full_nodal(n, A)
    err_full_ortho = check_orthonormal(U_full)
    K_block_full_actual = U_full.T @ K @ U_full
    K_block_full_target = K_block_full(n, radii, phi)
    err_full_op = float(np.max(np.abs(K_block_full_actual - K_block_full_target)))

    # ---------- QUOTIENT block basis -----------------------------------
    U_q = U_block_quot(n, radii)
    err_q_ortho = check_orthonormal(U_q)

    # Must be orthogonal to P columns (i.e. lies in quotient space):
    err_q_perp_P = float(np.max(np.abs(P.T @ U_q)))

    # Operator equality: U_q^T K U_q  ==  K_block_quot(n, radii, phi)
    K_block_q_actual = U_q.T @ K @ U_q
    K_block_q_target = K_block_quot(n, radii, phi)
    err_q_op = float(np.max(np.abs(K_block_q_actual - K_block_q_target)))

    # ---------- Whitening operator equality ---------------------------
    # For CPD kernels (positive quotient blocks) we can build U^T K_Q^{1/2} U
    # via K_Q^{1/2} = eigh(K_Q).  Since U_q spans same subspace as Q_full,
    # we can build a rotation R = Q_full^T U_q that connects them.
    Q_full = quotient_projector(P)
    R = Q_full.T @ U_q                             # (dim_q, dim_q)
    err_R_ortho = check_orthonormal(R)
    K_Q = Q_full.T @ K @ Q_full
    # verify R rotates K_Q into K_block_q_target
    err_KQ_rotate = float(np.max(np.abs(R.T @ K_Q @ R - K_block_q_target)))
    # whitening spec
    w, V = np.linalg.eigh(K_Q)
    if np.min(w) > 1e-10 * max(1.0, np.max(np.abs(w))):
        KQ_half = V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.T
        KQ_neg_half = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-30))) @ V.T
        # block whitening as U_q * K_block^{1/2}_diag * U_q^T
        wb, Vb = np.linalg.eigh(K_block_q_target)
        if np.min(wb) > 1e-10 * max(1.0, np.max(np.abs(wb))):
            Kb_half = Vb @ np.diag(np.sqrt(np.maximum(wb, 0))) @ Vb.T
            Kb_neg_half = Vb @ np.diag(1.0 / np.sqrt(np.maximum(wb, 1e-30))) @ Vb.T
            # operator: U_q Kb^{1/2} U_q^T should equal K_Q^{1/2} in Q_full basis
            # via the rotation R: R Kb^{1/2} R^T should equal
            # Q_full^T K_Q^{1/2} Q_full = K_Q^{1/2} (Q_full is orthonormal on
            # quotient space)
            err_half_op = float(np.max(np.abs(R @ Kb_half @ R.T - KQ_half)))
            err_neghalf_op = float(np.max(np.abs(
                R @ Kb_neg_half @ R.T - KQ_neg_half)))
            whit_ok = True
        else:
            err_half_op = float("nan"); err_neghalf_op = float("nan")
            whit_ok = False
    else:
        err_half_op = float("nan"); err_neghalf_op = float("nan")
        whit_ok = False

    return dict(
        N=N, dim_q=U_q.shape[1],
        err_full_ortho=err_full_ortho,
        err_full_op=err_full_op,
        err_q_ortho=err_q_ortho,
        err_q_perp_P=err_q_perp_P,
        err_q_op=err_q_op,
        err_R_ortho=err_R_ortho,
        err_KQ_rotate=err_KQ_rotate,
        err_half_op=err_half_op,
        err_neghalf_op=err_neghalf_op,
        whit_ok=whit_ok,
    )


def main():
    kernels = [
        ("gauss", phi_gauss),
        ("matern32", phi_matern32),
        ("TPS", phi_TPS),
        ("r3", phi_r3),
        ("softTPS(1e-3)", phi_softTPS(1e-3)),
        ("softTPS(0.1)", phi_softTPS(0.1)),
    ]
    print("=" * 118)
    print("multishell_block_basis.py — operator equality tests (Round 5 §5)")
    print("  1. U_full orthonormal (square N x N)")
    print("  2. U_full^T K U_full == K_block_full  (block-diag operator, kernel-side)")
    print("  3. U_q orthonormal (N x (2nA-n))")
    print("  4. P^T U_q == 0  (U_q lives in quotient)")
    print("  5. U_q^T K U_q == K_block_quot  (block-diag on quotient)")
    print("  6. R = Q_full^T U_q orthonormal + R^T K_Q R == K_block_quot")
    print("  7. Whitening operator: R K_block^{1/2} R^T == K_Q^{1/2}")
    print("=" * 118)
    hdr = (f"{'kernel':>14} {'n':>3} {'A':>3}"
           f" {'orth_U_f':>9} {'op_full':>9}"
           f" {'orth_U_q':>9} {'q⊥P':>9} {'op_quot':>9}"
           f" {'orth_R':>9} {'KQ_rot':>9}"
           f" {'op_K^1/2':>10} {'op_K^-1/2':>10}")
    print(hdr)
    all_ok = True
    for name, phi in kernels:
        for n in [2, 3, 5]:
            for A in [1, 2, 4]:
                radii = (list(np.linspace(0.5, 2.5, A))
                         if A > 1 else [1.0])
                out = test_operator_equality(n, radii, phi)
                # Tolerances
                tol_ortho = 1e-11
                tol_op = 1e-10 * max(1.0, np.max([1.0]))
                ok = (
                    out['err_full_ortho'] < tol_ortho and
                    out['err_full_op']    < 1e-10 and
                    out['err_q_ortho']    < tol_ortho and
                    out['err_q_perp_P']   < 1e-10 and
                    out['err_q_op']       < 1e-10 and
                    out['err_R_ortho']    < tol_ortho and
                    out['err_KQ_rotate']  < 1e-10 and
                    (not out['whit_ok']
                     or (out['err_half_op']    < 1e-8 and
                         out['err_neghalf_op'] < 1e-6))
                )
                all_ok &= ok
                mark = "" if ok else "  <-- FAIL"
                whith_col_a = (f"{out['err_half_op']:>10.2e}"
                               if out['whit_ok'] else f"{'SKIP':>10}")
                whith_col_b = (f"{out['err_neghalf_op']:>10.2e}"
                               if out['whit_ok'] else f"{'SKIP':>10}")
                print(f"{name:>14} {n:>3} {A:>3}"
                      f" {out['err_full_ortho']:>9.2e}"
                      f" {out['err_full_op']:>9.2e}"
                      f" {out['err_q_ortho']:>9.2e}"
                      f" {out['err_q_perp_P']:>9.2e}"
                      f" {out['err_q_op']:>9.2e}"
                      f" {out['err_R_ortho']:>9.2e}"
                      f" {out['err_KQ_rotate']:>9.2e}"
                      f" {whith_col_a} {whith_col_b}{mark}")
    print()
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")


if __name__ == "__main__":
    main()
