"""Equivariant free ZG-resolutions, finite-group cohomology, and E_1/E_2 spectral sequences.

Computes explicit free ZG-resolutions for finite matrix stabilizers and
assembles the equivariant spectral sequence

.. math::

   E_1^{p,q} = \\bigoplus_{\\sigma \\in X_p / G} H^q(G_\\sigma; R) \\implies H^{p+q}(G; R)

(and Farrell--Tate cohomology when applied to a reduced :math:`p`-torsion subcomplex).
"""
from sage.all import ZZ, QQ, GF, Matrix, vector
from .gcomplex import inv_key, mul_key


def _group_mult_table(stab_set, n):
    """Order elements of `stab_set` (identity at index 0) and build multiplication table."""
    ident = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
    elts = [ident] + sorted(g for g in stab_set if g != ident)
    idx = {g: i for i, g in enumerate(elts)}
    mt = [[idx[mul_key(g, h, n)] for h in elts] for g in elts]
    return elts, idx, mt


def _orbit_rows(v, rk, m, mt):
    """Return the `m` rows `[g * v for g in G]` in `Z^{rk * m}`."""
    rows = []
    v_list = list(v)
    for g in range(m):
        row = [0] * (rk * m)
        mg = mt[g]
        for blk in range(rk):
            off = blk * m
            for h in range(m):
                val = v_list[off + h]
                if val:
                    row[off + mg[h]] = val
        rows.append(row)
    return rows


def free_zg_resolution(stab_set, n, max_deg=3, ring=ZZ):
    """Build an explicit free RG-resolution of R for a finite matrix group.

    Args:
        stab_set: Finite set of flat ``n^2``-tuples forming a subgroup of ``GL_n(Z)``.
        n: Matrix dimension.
        max_deg: Maximum homological degree ``d`` to construct (builds ``F_0 .. F_{max_deg}``).
        ring: Base ring (``ZZ`` for integral ``ZG``-resolution, or ``GF(p)`` for fast
            mod-``p`` ``F_p G``-resolution).

    Returns:
        Dict with keys ``elts``, ``idx``, ``mt``, ``ranks`` (``[r_0, ..., r_{max_deg}]``),
        and ``diffs`` (``[d_0, d_1, ..., d_{max_deg}]``, where ``d_k`` is the
        ``(r_{k-1}*|G|) x (r_k*|G|)`` matrix of ``F_k -> F_{k-1}`` over ``ring``).
    """
    elts, idx, mt = _group_mult_table(stab_set, n)
    m = len(elts)
    d0 = Matrix(ring, 1, m, [ring(1)] * m)
    diffs = [d0]
    ranks = [1]

    if m == 1:
        for _ in range(max_deg):
            ranks.append(0)
            diffs.append(Matrix(ring, diffs[-1].ncols(), 0))
        return {"elts": elts, "idx": idx, "mt": mt, "ranks": ranks, "diffs": diffs}

    is_field = ring.is_field()
    span_field = ring if is_field else QQ

    for _ in range(max_deg):
        dk = diffs[-1]
        rk = ranks[-1]
        if rk == 0:
            ranks.append(0)
            diffs.append(Matrix(ring, 0, 0))
            continue

        B = dk.right_kernel().matrix()
        dimK = B.nrows()
        if dimK == 0:
            ranks.append(0)
            diffs.append(Matrix(ring, rk * m, 0))
            continue

        pivots = {}  # col -> normalized dict {c: val} over span_field

        def in_span(vec_list):
            row = {c: span_field(v) for c, v in enumerate(vec_list) if v != 0}
            while row:
                lead = min(row)
                piv = pivots.get(lead)
                if piv is None:
                    return False, row
                factor = row[lead]
                for c, pv in piv.items():
                    nv = row.get(c, span_field(0)) - factor * pv
                    if nv == 0:
                        row.pop(c, None)
                    else:
                        row[c] = nv
            return True, None

        def add_vec(vec_list):
            ok, rem = in_span(vec_list)
            if ok:
                return False
            lead = min(rem)
            inv_l = span_field(1) / rem[lead]
            pivots[lead] = {c: v * inv_l for c, v in rem.items()}
            return True

        gens = []
        orb_rows_all = []
        for r_i in range(dimK):
            v = B[r_i]
            ok, _ = in_span(v)
            if ok:
                continue
            gens.append(v)
            orbs = _orbit_rows(v, rk, m, mt)
            orb_rows_all.extend(orbs)
            for orow in orbs:
                add_vec(orow)
            if len(pivots) == dimK:
                break

        if not is_field:
            # Verify exact ZZ-span via HNF once; add any missing torsion-index rows
            span_mat = Matrix(ZZ, orb_rows_all).hermite_form(include_zero_rows=False)
            for r_i in range(dimK):
                v = B[r_i]
                try:
                    coeffs = span_mat.solve_left(v)
                    if all(c in ZZ for c in coeffs):
                        continue
                except ValueError:
                    pass
                gens.append(v)
                orbs = _orbit_rows(v, rk, m, mt)
                orb_rows_all.extend(orbs)
                span_mat = Matrix(ZZ, orb_rows_all).hermite_form(include_zero_rows=False)

        d_next = Matrix(ring, orb_rows_all).transpose()
        diffs.append(d_next)
        ranks.append(len(gens))

    return {"elts": elts, "idx": idx, "mt": mt, "ranks": ranks, "diffs": diffs}


def _cochain_matrices(res, ring=ZZ):
    """Extract Hom_ZG(F_k, ring) cochain matrices ``delta_k: ring^{r_k} -> ring^{r_{k+1}}``."""
    m = len(res["elts"])
    ranks = res["ranks"]
    diffs = res["diffs"]
    deltas = []
    for k in range(len(diffs) - 1):
        dk1 = diffs[k + 1]  # shape (r_k * m) x (r_{k+1} * m)
        rk = ranks[k]
        rk1 = ranks[k + 1]
        M = Matrix(ring, rk1, rk)
        for j in range(rk1):
            col = j * m
            for i in range(rk):
                off = i * m
                M[j, i] = ring(sum(dk1[off + h, col] for h in range(m)))
        deltas.append(M)
    return deltas


def cohomology_of_finite_group(stab_set, n, max_deg=3, ring=ZZ):
    """Compute group cohomology ``H^q(G; ring)`` for ``q = 0..max_deg``.

    Args:
        stab_set: Finite set of flat ``n^2``-tuples forming a subgroup of ``GL_n(Z)``.
        n: Matrix dimension.
        max_deg: Maximum cohomological degree ``q``.
        ring: Coefficient ring (``ZZ`` or ``GF(p)``).

    Returns:
        If ``ring == ZZ``, dict ``{q: tuple_of_smith_invariants}`` (where ``0``
        denotes a ``Z`` summand and ``k > 1`` denotes ``Z/kZ``).
        If ``ring`` is a field (e.g. ``GF(p)``), dict ``{q: dim}``.
    """
    res = free_zg_resolution(stab_set, n, max_deg=max_deg + 1, ring=ring)
    deltas = _cochain_matrices(res, ring=ring)
    out = {}
    is_field = ring.is_field()
    for q in range(max_deg + 1):
        d_cur = deltas[q]
        if q == 0:
            if is_field:
                out[0] = d_cur.ncols() - d_cur.rank()
            else:
                out[0] = tuple(0 for _ in range(d_cur.ncols() - d_cur.rank()))
            continue
        d_prev = deltas[q - 1]
        if is_field:
            ker_dim = d_cur.ncols() - d_cur.rank()
            im_dim = d_prev.rank()
            out[q] = ker_dim - im_dim
        else:
            ker = d_cur.right_kernel()
            K_mat = ker.matrix()
            if K_mat.nrows() == 0:
                out[q] = ()
            else:
                # Express image(d_prev) in basis of K_mat
                im_cols = d_prev.columns()
                rel_rows = []
                for c_vec in im_cols:
                    if not c_vec.is_zero():
                        sol = K_mat.solve_left(c_vec)
                        rel_rows.append(sol)
                R_mat = Matrix(ZZ, rel_rows) if rel_rows else Matrix(ZZ, 0, K_mat.nrows())
                S = R_mat.smith_form()[0]
                diag = [S[i, i] for i in range(min(S.nrows(), S.ncols()))]
                invs = [d for d in diag if d > 1]
                invs.extend(0 for _ in range(K_mat.nrows() - len(diag)))
                out[q] = tuple(sorted(invs))
    return out


def _lift_chain_map(res_src, res_tgt, hom_indices, max_deg, ring=ZZ):
    """Lift a group homomorphism ``G_src -> G_tgt`` (given on element indices)
    to a RG_src-equivariant chain map ``F_*(G_src) -> F_*(G_tgt)`` up to ``max_deg``.

    Returns list ``maps[k]`` of matrices of shape ``(r_tgt[k]*m_tgt) x r_src[k]``
    giving the image of each ``F_k(G_src)`` generator in ``F_k(G_tgt)``.
    """
    m_src = len(res_src["elts"])
    m_tgt = len(res_tgt["elts"])
    mt_tgt = res_tgt["mt"]
    ranks_src = res_src["ranks"]
    ranks_tgt = res_tgt["ranks"]
    diffs_src = res_src["diffs"]
    diffs_tgt = res_tgt["diffs"]

    # k = 0: send generator 0 -> generator 0 (at identity 0)
    phi0 = Matrix(ring, m_tgt, 1)
    phi0[0, 0] = ring(1)
    gen_maps = [phi0]

    def apply_equivariant(phi_k_gens, vec_in_src_k, rk_src_k, rk_tgt_k):
        """Apply R-linear map extended from generators to a vector in (RG_src)^{rk_src_k}."""
        out = vector(ring, rk_tgt_k * m_tgt)
        for blk in range(rk_src_k):
            gen_img = phi_k_gens.column(blk)
            off_s = blk * m_src
            for h in range(m_src):
                coeff = vec_in_src_k[off_s + h]
                if not coeff:
                    continue
                gh = hom_indices[h]
                mg = mt_tgt[gh]
                for tblk in range(rk_tgt_k):
                    off_t = tblk * m_tgt
                    for ht in range(m_tgt):
                        val = gen_img[off_t + ht]
                        if val:
                            out[off_t + mg[ht]] += coeff * val
        return out

    for k in range(1, max_deg + 1):
        rk_s = ranks_src[k]
        rk_t = ranks_tgt[k]
        if rk_s == 0 or rk_t == 0:
            gen_maps.append(Matrix(ring, rk_t * m_tgt, rk_s))
            continue
        dk_src = diffs_src[k]
        dk_tgt = diffs_tgt[k]
        cols = []
        for j in range(rk_s):
            bdry_gen = dk_src.column(j * m_src)
            target_rhs = apply_equivariant(gen_maps[k - 1], bdry_gen, ranks_src[k - 1], ranks_tgt[k - 1])
            sol = dk_tgt.solve_right(target_rhs)
            cols.append(sol)
        gen_maps.append(Matrix(ring, cols).transpose())

    return gen_maps


def equivariant_e1_page(gcomplex, max_q=3, p=None):
    """Compute the equivariant spectral sequence ``E_1^{p,q}`` and ``E_2^{p,q}`` over ``GF(p)``.

    Args:
        gcomplex: Rigid ``GComplex`` (``stab_set == rot_set`` for all cells).
        max_q: Maximum fiber degree ``q``.
        p: Prime integer for field coefficients ``GF(p)``.

    Returns:
        Dict with ``e1_dims`` (``{(col, q): dim}``), ``e2_dims`` (``{(col, q): dim}``),
        and ``total_dims`` (``{n: sum_{col+q=n} e2_dims[(col, q)]}``).
    """
    if p is None:
        raise ValueError("Specify prime `p` for field-coefficient E_1/E_2 computation.")
    F = GF(p)
    n = gcomplex.mat_size
    max_col = gcomplex.max_dim()
    inv_cache = dict(gcomplex._inv_cache)

    res_cache = {}
    cohom_data = {}

    def get_res(stab_set):
        key = frozenset(stab_set)
        if key not in res_cache:
            res = free_zg_resolution(stab_set, n, max_deg=max_q + 1, ring=F)
            deltas = _cochain_matrices(res, ring=F)
            # Build cocycle basis & coboundary quotient basis for each q=0..max_q
            q_info = []
            for q in range(max_q + 1):
                d_cur = deltas[q]
                ker_basis = d_cur.right_kernel().basis_matrix()  # rows are cocycles in F^{r_q}
                if q == 0:
                    im_mat = Matrix(F, 0, d_cur.ncols())
                else:
                    im_mat = deltas[q - 1].column_space().basis_matrix()
                # Complement of im_mat inside ker_basis
                # Stack im_mat on top of ker_basis and pick pivot rows belonging to ker_basis
                rep_rows = []
                if ker_basis.nrows() > im_mat.nrows():
                    # Use echelonization
                    cur = im_mat
                    cur_r = cur.rank()
                    for row in ker_basis.rows():
                        cand = cur.stack(Matrix(F, [row]))
                        if cand.rank() > cur_r:
                            rep_rows.append(row)
                            cur = cand
                            cur_r += 1
                reps = Matrix(F, rep_rows) if rep_rows else Matrix(F, 0, d_cur.ncols())
                # Also store full basis = [im_mat; reps] to project arbitrary cocycles onto H^q!
                full_basis = im_mat.stack(reps)
                q_info.append((im_mat.nrows(), reps, full_basis))
            res_cache[key] = res
            cohom_data[key] = q_info
        return res_cache[key], cohom_data[key]

    # Precompute E_1^{col, q} dimensions and offsets
    e1_dims = {}
    col_offsets = {}
    for q in range(max_q + 1):
        for col in range(max_col + 1):
            off = 0
            offsets = []
            for idx_c, cell in enumerate(gcomplex.levels[col]):
                _, q_info = get_res(cell["stab_set"])
                dim_c = q_info[q][1].nrows()
                offsets.append((off, dim_c))
                off += dim_c
            col_offsets[(col, q)] = offsets
            e1_dims[(col, q)] = off

    # Assemble d_1^{col, q}: E_1^{col, q} -> E_1^{col+1, q}
    d1_mats = {}
    for col in range(max_col):
        for q in range(max_q + 1):
            nrows = e1_dims[(col + 1, q)]
            ncols = e1_dims[(col, q)]
            M = Matrix(F, nrows, ncols)
            if nrows == 0 or ncols == 0:
                d1_mats[(col, q)] = M
                continue
            for tau_idx, tau in enumerate(gcomplex.levels[col + 1]):
                row_off, tau_dim = col_offsets[(col + 1, q)][tau_idx]
                if tau_dim == 0:
                    continue
                res_tau, q_info_tau = get_res(tau["stab_set"])
                im_dim_t, _, full_t = q_info_tau[q]
                for iface, sgn, g_elt in zip(tau["ifaces"], tau["signs"], tau["elts"]):
                    col_off, sig_dim = col_offsets[(col, q)][iface]
                    if sig_dim == 0:
                        continue
                    sigma = gcomplex.levels[col][iface]
                    res_sig, q_info_sig = get_res(sigma["stab_set"])
                    ginv = inv_key(g_elt, n, inv_cache)
                    # Inclusion tau -> sigma: h -> g_elt^-1 * h * g_elt
                    hom_idx = [res_sig["idx"][mul_key(mul_key(ginv, h, n), g_elt, n)] for h in res_tau["elts"]]
                    gen_maps = _lift_chain_map(res_tau, res_sig, hom_idx, q, ring=F)
                    # Pullback on Hom_ZG(-, F): (r_tau[q]) x (r_sig[q])
                    r_t = res_tau["ranks"][q]
                    r_s = res_sig["ranks"][q]
                    m_s = len(res_sig["elts"])
                    phi_q = gen_maps[q]
                    pull = Matrix(F, r_t, r_s)
                    for jt in range(r_t):
                        col_vec = phi_q.column(jt)
                        for isig in range(r_s):
                            off_s = isig * m_s
                            pull[jt, isig] = F(sum(col_vec[off_s + h] for h in range(m_s)))
                    # Apply pullback to sig_reps (rows in F^{r_s}) -> rows in F^{r_t}
                    sig_reps = q_info_sig[q][1]
                    img_cocycles = sig_reps * pull.transpose()  # sig_dim x r_t
                    # Express each row in full_t = [im_t; reps_t]
                    coords = full_t.solve_left(img_cocycles)  # sig_dim x (im_dim_t + tau_dim)
                    block = F(sgn) * coords.matrix_from_columns(range(im_dim_t, im_dim_t + tau_dim)).transpose()
                    M[row_off:row_off + tau_dim, col_off:col_off + sig_dim] += block
            d1_mats[(col, q)] = M

    e2_dims = {}
    for q in range(max_q + 1):
        for col in range(max_col + 1):
            ker = e1_dims[(col, q)] - (d1_mats[(col, q)].rank() if col < max_col else 0)
            im = d1_mats[(col - 1, q)].rank() if col > 0 else 0
            e2_dims[(col, q)] = ker - im

    total_dims = {}
    for tot in range(max_col + max_q + 1):
        total_dims[tot] = sum(
            e2_dims.get((col, tot - col), 0)
            for col in range(max_col + 1)
            if 0 <= tot - col <= max_q
        )

    return {
        "e1_dims": e1_dims,
        "e2_dims": e2_dims,
        "total_dims": total_dims,
    }


class FreeGResolution:
    """Free ZG-resolution of Z constructed from a rigid ``GComplex`` via Wall's perturbation.

    Each degree ``n`` has free ZG-generators indexed by ``(p, cell_idx, fib_gen)``
    with ``p + q = n``, where ``fib_gen`` ranges over the generators of ``F_q(G_{p, cell_idx})``.
    """

    def __init__(self, mat_size, gens_by_deg, boundaries):
        self.mat_size = mat_size
        self.gens_by_deg = gens_by_deg
        self.boundaries = boundaries  # boundaries[n][k] = list of (gen_idx_in_n_minus_1, coeff, g_key)

    def max_deg(self):
        """Return the maximum resolution degree constructed."""
        return len(self.gens_by_deg) - 1

    def dimension(self, n):
        """Return the rank of the free ZG-module in degree ``n``."""
        if n < 0 or n >= len(self.gens_by_deg):
            return 0
        return len(self.gens_by_deg[n])

    def cochain_sage_matrix(self, n, ring=ZZ):
        """Return the ``Hom_ZG(F_n, ring) -> Hom_ZG(F_{n+1}, ring)`` cochain matrix."""
        nrows = self.dimension(n + 1)
        ncols = self.dimension(n)
        M = Matrix(ring, nrows, ncols)
        for r_idx, terms in enumerate(self.boundaries[n + 1]):
            for c_idx, coeff, _ in terms:
                M[r_idx, c_idx] += ring(coeff)
        return M

    def group_cohomology(self, max_deg=None, ring=ZZ):
        """Compute group cohomology ``H^n(G; ring)`` for ``n = 0..max_deg``.

        Args:
            max_deg: Maximum cohomological degree (defaults to ``self.max_deg() - 1``).
            ring: Coefficient ring (``ZZ`` or ``GF(p)``).

        Returns:
            Dict ``{n: invariants}`` (Smith invariants tuple over ``ZZ``, or
            dimension over ``GF(p)``).
        """
        if max_deg is None:
            max_deg = self.max_deg() - 1
        out = {}
        is_field = ring.is_field()
        prev_d = None
        for n in range(max_deg + 1):
            d_cur = self.cochain_sage_matrix(n, ring=ring)
            if n == 0:
                if is_field:
                    out[0] = d_cur.ncols() - d_cur.rank()
                else:
                    out[0] = tuple(0 for _ in range(d_cur.ncols() - d_cur.rank()))
                prev_d = d_cur
                continue
            if is_field:
                out[n] = (d_cur.ncols() - d_cur.rank()) - prev_d.rank()
            else:
                ker = d_cur.right_kernel()
                K_mat = ker.matrix()
                if K_mat.nrows() == 0:
                    out[n] = ()
                else:
                    rel_rows = []
                    for c_vec in prev_d.columns():
                        if not c_vec.is_zero():
                            rel_rows.append(K_mat.solve_left(c_vec))
                    R_mat = Matrix(ZZ, rel_rows) if rel_rows else Matrix(ZZ, 0, K_mat.nrows())
                    S = R_mat.smith_form()[0]
                    diag = [S[i, i] for i in range(min(S.nrows(), S.ncols()))]
                    invs = [d for d in diag if d > 1]
                    invs.extend(0 for _ in range(K_mat.nrows() - len(diag)))
                    out[n] = tuple(sorted(invs))
            prev_d = d_cur
        return out


def free_g_resolution(gcomplex, max_deg=3):
    """Turn a rigid ``GComplex`` into a free ZG-resolution of Z (Wall's perturbation).

    Args:
        gcomplex: Rigid ``GComplex`` (``stab_set == rot_set`` for all cells).
        max_deg: Maximum homological degree to construct (use ``n + 1`` when
            computing group cohomology up to degree ``n``).

    Returns:
        A :class:`FreeGResolution` instance.
    """
    n = gcomplex.mat_size
    max_p = gcomplex.max_dim()
    ident = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
    inv_cache = dict(gcomplex._inv_cache)
    mul_cache = {}

    def fmul(a, b):
        key = (a, b)
        res = mul_cache.get(key)
        if res is None:
            res = mul_key(a, b, n)
            mul_cache[key] = res
        return res

    res_cache = {}

    def get_res(stab_set):
        key = frozenset(stab_set)
        res = res_cache.get(key)
        if res is None:
            res = free_zg_resolution(stab_set, n, max_deg=max_deg, ring=ZZ)
            res_cache[key] = res
        return res

    # Index generators by degree: gens_by_deg[deg] = [(p, cell_idx, fib_gen), ...]
    gens_by_deg = []
    gen_lookup = {}  # (p, cell_idx, fib_q, fib_gen) -> (deg, gen_idx)
    for deg in range(max_deg + 1):
        glist = []
        for p in range(min(deg, max_p) + 1):
            q = deg - p
            for cell_idx, cell in enumerate(gcomplex.levels[p]):
                res = get_res(cell["stab_set"])
                rq = res["ranks"][q]
                for fj in range(rq):
                    gen_lookup[(p, cell_idx, q, fj)] = (deg, len(glist))
                    glist.append((p, cell_idx, fj))
        gens_by_deg.append(glist)

    # Sparse algebra helpers on ZG-modules: dict {(p, cell_idx, fib_q, fj, g_key): coeff}
    def add_terms(acc, terms, left_g=ident, mult_sgn=1):
        for p, ci, q, fj, coeff, g_elt in terms:
            val = mult_sgn * coeff
            if val == 0:
                continue
            ng = g_elt if left_g == ident else fmul(left_g, g_elt)
            key = (p, ci, q, fj, ng)
            nv = acc.get(key, 0) + val
            if nv == 0:
                acc.pop(key, None)
            else:
                acc[key] = nv

    def apply_partial(part_map, state_dict):
        out = {}
        for (p, ci, q, fj, g_elt), coeff in state_dict.items():
            img = part_map.get((p, ci, q, fj))
            if img:
                add_terms(out, img, left_g=g_elt, mult_sgn=coeff)
        return out

    coset_cache = {}

    def left_coset(p, ci, g_key):
        ck = (p, ci, g_key)
        res = coset_cache.get(ck)
        if res is not None:
            return res
        stab = gcomplex.levels[p][ci]["stab_set"]
        best = None
        for s in stab:
            cand = fmul(g_key, s)
            if best is None or cand < best:
                best = cand
        coset_cache[ck] = best
        return best

    smith_cache = {}

    def solve_zz(stab_key, q_deg, dk, rhs_vec):
        ck = (stab_key, q_deg)
        res_s = smith_cache.get(ck)
        if res_s is None:
            S, U, V = dk.smith_form()
            diag = [S[i, i] for i in range(min(S.nrows(), S.ncols()))]
            res_s = (diag, U, V)
            smith_cache[ck] = res_s
        diag, U, V = res_s
        y = U * rhs_vec
        z = vector(ZZ, dk.ncols())
        for i, d_val in enumerate(diag):
            if d_val == 0:
                if y[i] != 0:
                    raise ValueError("No integer solution in fiber lift (y[i] != 0)")
            else:
                if y[i] % d_val != 0:
                    raise ValueError("No integer solution in fiber lift (divisibility)")
                z[i] = y[i] // d_val
        for i in range(len(diag), len(y)):
            if y[i] != 0:
                raise ValueError("No integer solution in fiber lift (tail)")
        return V * z

    def lift_fiber(rhs_dict, target_fib_q):
        """Solve d_0(x) = rhs_dict for x in fiber degree `target_fib_q`."""
        # Group rhs_dict by (p, ci, coset_rep)
        grouped = {}
        for (p, ci, q_rhs, fj, g_elt), coeff in rhs_dict.items():
            rep = left_coset(p, ci, g_elt)
            grouped.setdefault((p, ci, rep), []).append((fj, g_elt, coeff))

        sol_dict = {}
        for (p, ci, rep), items in grouped.items():
            cell = gcomplex.levels[p][ci]
            stab_key = frozenset(cell["stab_set"])
            res = get_res(cell["stab_set"])
            m = len(res["elts"])
            rq_rhs = res["ranks"][target_fib_q - 1]
            rk_sol = res["ranks"][target_fib_q]
            if rk_sol == 0:
                continue
            rep_inv = inv_key(rep, n, inv_cache)
            rhs_vec = vector(ZZ, rq_rhs * m)
            for fj, g_elt, coeff in items:
                h_elt = fmul(rep_inv, g_elt)
                h_idx = res["idx"][h_elt]
                rhs_vec[fj * m + h_idx] += coeff
            if rhs_vec.is_zero():
                continue
            dk = res["diffs"][target_fib_q]
            sol_vec = solve_zz(stab_key, target_fib_q, dk, rhs_vec)
            for fj_sol in range(rk_sol):
                off = fj_sol * m
                for h_idx in range(m):
                    val = sol_vec[off + h_idx]
                    if val != 0:
                        ng = fmul(rep, res["elts"][h_idx])
                        key = (p, ci, target_fib_q, fj_sol, ng)
                        nv = sol_dict.get(key, 0) + int(val)
                        if nv == 0:
                            sol_dict.pop(key, None)
                        else:
                            sol_dict[key] = nv
        return sol_dict

    # Build perturbation maps D_r: (p, ci, q, fj) -> list of (p-r, ci', q+r-1, fj', coeff, g_elt)
    # D_0: vertical fiber differential (-1)^p * d^fib_q
    D_parts = {0: {}}
    for deg in range(1, max_deg + 1):
        for p, ci, fj in gens_by_deg[deg]:
            q = deg - p
            if q == 0:
                continue
            res = get_res(gcomplex.levels[p][ci]["stab_set"])
            m = len(res["elts"])
            col = res["diffs"][q].column(fj * m)
            rk_prev = res["ranks"][q - 1]
            sgn_p = (-1) ** p
            terms = []
            for fj_p in range(rk_prev):
                off = fj_p * m
                for h_idx in range(m):
                    val = col[off + h_idx]
                    if val != 0:
                        terms.append((p, ci, q - 1, fj_p, sgn_p * int(val), res["elts"][h_idx]))
            D_parts[0][(p, ci, q, fj)] = terms

    # Build D_r for r = 1..max_deg
    for r in range(1, max_deg + 1):
        Dr = {}
        D_parts[r] = Dr
        for deg in range(r, max_deg + 1):
            for p, ci, fj in gens_by_deg[deg]:
                q = deg - p
                if p < r:
                    continue
                if r == 1 and q == 0:
                    # Horizontal boundary of the G-complex itself
                    cell = gcomplex.levels[p][ci]
                    terms = [
                        (p - 1, iface, 0, 0, sgn, g_elt)
                        for iface, sgn, g_elt in zip(cell["ifaces"], cell["signs"], cell["elts"])
                    ]
                    Dr[(p, ci, 0, fj)] = terms
                    continue
                # Solve D_0(Dr(e)) = - sum_{a=1..r} D_a(D_{r-a}(e))
                rhs = {}
                e_state = {(p, ci, q, fj, ident): 1}
                for a in range(1, r + 1):
                    inner = apply_partial(D_parts[r - a], e_state)
                    if inner:
                        outer = apply_partial(D_parts[a], inner)
                        for k_t, v_t in outer.items():
                            nv = rhs.get(k_t, 0) - v_t
                            if nv == 0:
                                rhs.pop(k_t, None)
                            else:
                                rhs[k_t] = nv
                if rhs:
                    # Multiply rhs by (-1)^(p - r) because D_0 on (p - r) has sign (-1)^(p - r)
                    sgn_adj = (-1) ** (p - r)
                    if sgn_adj == -1:
                        rhs = {k_t: -v_t for k_t, v_t in rhs.items()}
                    sol = lift_fiber(rhs, q + r - 1)
                    if sol:
                        Dr[(p, ci, q, fj)] = [
                            (sp, sci, sq, sfj, coeff, sg)
                            for (sp, sci, sq, sfj, sg), coeff in sol.items()
                        ]
        D_parts[r] = Dr

    # Assemble total boundaries in degree-indexed form
    boundaries = [[] for _ in range(max_deg + 1)]
    for deg in range(1, max_deg + 1):
        for p, ci, fj in gens_by_deg[deg]:
            q = deg - p
            terms_out = []
            for r in range(p + 1):
                for sp, sci, sq, sfj, coeff, sg in D_parts.get(r, {}).get((p, ci, q, fj), ()):
                    tdeg, tidx = gen_lookup[(sp, sci, sq, sfj)]
                    assert tdeg == deg - 1
                    terms_out.append((tidx, coeff, sg))
            boundaries[deg].append(terms_out)

    return FreeGResolution(n, gens_by_deg, boundaries)
