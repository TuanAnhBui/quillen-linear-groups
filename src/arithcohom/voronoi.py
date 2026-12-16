"""Ash's well-rounded retraction and Hermitian Voronoi form utilities over Q(sqrt(-d))."""
import itertools
from sage.all import matrix, vector, QQ, ZZ, pari


def ring_of_integers_basis(K):
    """Return a Z-basis ``(b0, b1)`` of the maximal order ``O_K`` of ``K``.

    Args:
        K: Imaginary quadratic Sage number field.

    Returns:
        Tuple ``(b0, b1)`` of elements in ``K`` spanning ``O_K`` over ``ZZ``.
    """
    basis = list(K.maximal_order().basis())
    if len(basis) != 2:
        raise ValueError(f"Expected quadratic number field, got degree {K.degree()}")
    return basis[0], basis[1]


def herm_to_real6(F, K):
    """Embed a 3x3 Hermitian form F over K = Q(sqrt(-d)) as a 6x6 real symmetric matrix.

    Uses an integral Z-basis ``(b0, b1)`` of ``O_K`` so lattice reduction
    respects ``O_K^3`` even when ``disc(K) == 1 mod 4``.

    Args:
        F: 3x3 positive-definite Hermitian matrix over K.
        K: Imaginary quadratic Sage number field.

    Returns:
        6x6 rational symmetric matrix representing ``Re(u F v^*)`` on ``O_K^3``.
    """
    b0, b1 = ring_of_integers_basis(K)
    basis = [
        vector(K, [b0, 0, 0]), vector(K, [b1, 0, 0]),
        vector(K, [0, b0, 0]), vector(K, [0, b1, 0]),
        vector(K, [0, 0, b0]), vector(K, [0, 0, b1]),
    ]
    M = matrix(QQ, 6, 6)
    for r in range(6):
        for c in range(6):
            val = sum(basis[r][a] * F[a, b] * basis[c][b].conjugate() for a in range(3) for b in range(3))
            M[r, c] = (val + val.conjugate()) / 2
    return M


def min_vectors(F, K, bound=None):
    """Find minimal vectors (or short vectors up to bound) of Hermitian form F over ``O_K^3``.

    Args:
        F: 3x3 positive-definite Hermitian matrix over K.
        K: Imaginary quadratic Sage number field.
        bound: Optional upper bound on F(v); if None, returns only minimal vectors.

    Returns:
        Tuple ``(min_val, vecs)`` where ``min_val`` is the minimum value of ``v F v^*``
        and ``vecs`` is the list of row vectors in ``O_K^3`` within the bound.
    """
    b0, b1 = ring_of_integers_basis(K)
    M = herm_to_real6(F, K)
    den = M.denominator()
    Mint = (M * den).change_ring(ZZ)
    if bound is None:
        res = pari.qfminim(Mint, None, None, 2)
    else:
        b_int = ZZ((bound * den).ceil())
        res = pari.qfminim(Mint, b_int, 5000, 2)
    vecs_raw = res[2]
    vecs = []
    for col in range(vecs_raw.ncols()):
        v6 = [ZZ(vecs_raw[r, col]) for r in range(6)]
        vecs.append(vector(K, [
            v6[0] * b0 + v6[1] * b1,
            v6[2] * b0 + v6[3] * b1,
            v6[4] * b0 + v6[5] * b1,
        ]))
    min_val = min(v * F * v.conjugate() for v in vecs) if bound is not None else (vecs[0] * F * vecs[0].conjugate())
    return min_val, vecs


def retract_well_rounded(F, K):
    """Retract a positive-definite 3x3 Hermitian form F onto the well-rounded locus.

    Iteratively scales the F-orthogonal complement of span(Min(F)) until
    span_C(Min(F)) has dimension 3 (Ash's well-rounded retraction).

    Args:
        F: 3x3 positive-definite Hermitian matrix over K.
        K: Imaginary quadratic Sage number field.

    Returns:
        Tuple `(F_wr, min_vecs)` where `F_wr` is normalized to minimum 1 and
        `min_vecs` is its minimal vector set of rank 3.
    """
    while True:
        mv, vs = min_vectors(F, K)
        W_mat = matrix(K, vs)
        if W_mat.rank() == 3:
            return F / mv, vs
        W_basis = [vector(K, list(b)) for b in W_mat.row_space().basis()]
        G_W = matrix(K, len(W_basis), len(W_basis), lambda a, b: W_basis[a] * F * W_basis[b].conjugate())
        W_B = matrix(K, W_basis)
        P_W = F * W_B.conjugate_transpose() * G_W.inverse() * W_B
        P_perp = matrix(K, 3, 3, 1) - P_W
        _, cand_vs = min_vectors(F, K, bound=4 * mv)
        best_t = QQ(0)
        for u in cand_vs:
            u_perp = u * P_perp
            if u_perp.is_zero():
                continue
            fw = (u * P_W) * F * (u * P_W).conjugate()
            fp = u_perp * F * u_perp.conjugate()
            if fw < mv:
                t = (mv - fw) / fp
                if t > best_t:
                    best_t = t
        max_b = mv + mv / best_t
        if max_b > 4 * mv:
            _, cand_vs2 = min_vectors(F, K, bound=max_b)
            for u in cand_vs2:
                u_perp = u * P_perp
                if u_perp.is_zero():
                    continue
                fw = (u * P_W) * F * (u * P_W).conjugate()
                fp = u_perp * F * u_perp.conjugate()
                if fw < mv:
                    t = (mv - fw) / fp
                    if t > best_t:
                        best_t = t
        F = P_W * F * P_W.conjugate_transpose() + best_t * (P_perp * F * P_perp.conjugate_transpose())


def hermitian_form_automorphisms(F, K):
    """Compute the finite stabilizer ``Aut_{O_K}(F)`` of a Hermitian form in ``GL_3(O_K)``.

    Args:
        F: 3x3 positive-definite Hermitian matrix over ``K`` (preferably well-rounded
            so its minimal vectors span ``K^3``).
        K: Imaginary quadratic Sage number field.

    Returns:
        List of ``3x3`` matrices ``U`` over ``O_K`` satisfying ``U * F * U^* == F``.
    """
    O_K = K.maximal_order()
    unit_elts = [K(u) for u in K.roots_of_unity()]
    _, vs = min_vectors(F, K)
    # Include +-unit multiples of minimal vectors (qfminim returns one per +-pair)
    all_min = []
    for v in vs:
        for u in unit_elts:
            all_min.append(u * v)
    # Deduplicate
    all_min = list({tuple(v): v for v in all_min}.values())

    # Pick 3 K-linearly independent minimal vectors to form a basis matrix B
    basis_vecs = []
    for v in all_min:
        cand = matrix(K, basis_vecs + [v])
        if cand.rank() > len(basis_vecs):
            basis_vecs.append(v)
            if len(basis_vecs) == 3:
                break
    if len(basis_vecs) < 3:
        raise ValueError("Minimal vectors of F do not span K^3; retract F first.")

    B = matrix(K, basis_vecs)
    B_inv = B.inverse()
    G_ref = B * F * B.conjugate_transpose()

    auts = []
    seen = set()
    for v0, v1, v2 in itertools.product(all_min, repeat=3):
        C = matrix(K, [v0, v1, v2])
        if C * F * C.conjugate_transpose() != G_ref:
            continue
        U = B_inv * C
        if all(x in O_K for row in U for x in row):
            key = tuple(K(x) for row in U for x in row)
            if key not in seen:
                seen.add(key)
                auts.append(U)
    return auts
