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


def _find_normal_subgroup_mt(m, mt):
    """Find a proper non-trivial normal subgroup of a finite group given by `mt`,
    preferring size closest to sqrt(m)."""
    import math
    inv = [0] * m
    for g in range(m):
        for h in range(m):
            if mt[g][h] == 0:
                inv[g] = h
                break

    target = math.sqrt(m)
    best = None
    best_score = float("inf")
    seen_seeds = set()

    for seed in range(1, m):
        if seed in seen_seeds:
            continue
        # Conjugacy class of seed
        cclass = {mt[mt[x][seed]][inv[x]] for x in range(m)}
        seen_seeds |= cclass
        sub = {0} | cclass
        queue = list(cclass)
        while queue and len(sub) < m:
            cur = queue.pop()
            for x in list(sub):
                for prod in (mt[cur][x], mt[x][cur]):
                    if prod not in sub:
                        sub.add(prod)
                        queue.append(prod)
                        if len(sub) >= m:
                            break
                if len(sub) >= m:
                    break
        if 1 < len(sub) < m:
            score = abs(len(sub) - target)
            if score < best_score:
                best = sorted(sub)
                best_score = score
                if len(sub) >= 4 and m // len(sub) >= 4 and score <= target * 0.5:
                    break
    return best, inv


def _extension_rg_resolution_mt(m, mt, max_deg, ring, normal_elts, inv):
    """Build a free RG-resolution for G via Wall's perturbation on 1 -> N -> G -> Q -> 1."""
    N_list = normal_elts
    m_N = len(N_list)
    N_idx = {g: i for i, g in enumerate(N_list)}
    mt_N = [[N_idx[mt[a][b]] for b in N_list] for a in N_list]

    # Partition G into left cosets rep[q] * N (rep[0] = 0 = id)
    coset_of = [-1] * m
    in_N = [-1] * m
    reps = []
    for g in range(m):
        if coset_of[g] != -1:
            continue
        q_id = len(reps)
        reps.append(g)
        for n_i, n_elt in enumerate(N_list):
            gn = mt[g][n_elt]
            coset_of[gn] = q_id
            in_N[gn] = n_i

    m_Q = len(reps)
    mt_Q = [[coset_of[mt[reps[q1]][reps[q2]]] for q2 in range(m_Q)] for q1 in range(m_Q)]

    res_N = _free_rg_resolution_mt(m_N, mt_N, max_deg, ring=ring)
    res_Q = _free_rg_resolution_mt(m_Q, mt_Q, max_deg, ring=ring)

    is_field = ring.is_field()
    smith_cache = {}

    def solve_N(k_N, rhs_vec):
        if is_field:
            return res_N["diffs"][k_N].solve_right(rhs_vec)
        ck = k_N
        res_s = smith_cache.get(ck)
        if res_s is None:
            S, U, V = res_N["diffs"][k_N].smith_form()
            diag = [S[i, i] for i in range(min(S.nrows(), S.ncols()))]
            res_s = (diag, U, V)
            smith_cache[ck] = res_s
        diag, U, V = res_s
        y = U * rhs_vec
        z = vector(ZZ, res_N["diffs"][k_N].ncols())
        for i, d_val in enumerate(diag):
            if d_val != 0:
                z[i] = y[i] // d_val
        return V * z

    # Index generators in degree deg = p + k: (p, iQ, k, jN)
    gens_by_deg = []
    gen_lookup = {}
    for deg in range(max_deg + 1):
        glist = []
        for p in range(deg + 1):
            k = deg - p
            rQ = res_Q["ranks"][p]
            rN = res_N["ranks"][k]
            for iQ in range(rQ):
                for jN in range(rN):
                    gen_lookup[(p, iQ, k, jN)] = (deg, len(glist))
                    glist.append((p, iQ, k, jN))
        gens_by_deg.append(glist)

    def add_terms(acc, terms, left_g=0, mult_sgn=1):
        for p, iQ, k, jN, coeff, g_elt in terms:
            val = ring(mult_sgn) * ring(coeff)
            if val == 0:
                continue
            ng = g_elt if left_g == 0 else mt[left_g][g_elt]
            key = (p, iQ, k, jN, ng)
            nv = acc.get(key, ring(0)) + val
            if nv == 0:
                acc.pop(key, None)
            else:
                acc[key] = nv

    def apply_partial(part_map, state_dict):
        out = {}
        for (p, iQ, k, jN, g_elt), coeff in state_dict.items():
            img = part_map.get((p, iQ, k, jN))
            if img:
                add_terms(out, img, left_g=g_elt, mult_sgn=coeff)
        return out

    def lift_N(rhs_dict, target_kN):
        grouped = {}
        for (p, iQ, _, jN, g_elt), coeff in rhs_dict.items():
            q_id = coset_of[g_elt]
            grouped.setdefault((p, iQ, q_id), []).append((jN, in_N[g_elt], coeff))

        sol_dict = {}
        rk_rhs = res_N["ranks"][target_kN - 1]
        rk_sol = res_N["ranks"][target_kN]
        if rk_sol == 0:
            return sol_dict
        for (p, iQ, q_id), items in grouped.items():
            rep_g = reps[q_id]
            rhs_vec = vector(ring, rk_rhs * m_N)
            for jN, n_i, coeff in items:
                rhs_vec[jN * m_N + n_i] += coeff
            if rhs_vec.is_zero():
                continue
            sol_vec = solve_N(target_kN, rhs_vec)
            for jN_sol in range(rk_sol):
                off = jN_sol * m_N
                for n_i in range(m_N):
                    val = sol_vec[off + n_i]
                    if val != 0:
                        ng = mt[rep_g][N_list[n_i]]
                        key = (p, iQ, target_kN, jN_sol, ng)
                        nv = sol_dict.get(key, ring(0)) + val
                        if nv == 0:
                            sol_dict.pop(key, None)
                        else:
                            sol_dict[key] = nv
        return sol_dict

    D_parts = {0: {}}
    for deg in range(1, max_deg + 1):
        for p, iQ, k, jN in gens_by_deg[deg]:
            if k == 0:
                continue
            col = res_N["diffs"][k].column(jN * m_N)
            rk_prev = res_N["ranks"][k - 1]
            sgn_p = (-1) ** p
            terms = []
            for jN_p in range(rk_prev):
                off = jN_p * m_N
                for n_i in range(m_N):
                    val = col[off + n_i]
                    if val != 0:
                        terms.append((p, iQ, k - 1, jN_p, ring(sgn_p) * ring(val), N_list[n_i]))
            D_parts[0][(p, iQ, k, jN)] = terms

    for r in range(1, max_deg + 1):
        Dr = {}
        D_parts[r] = Dr
        for deg in range(r, max_deg + 1):
            for p, iQ, k, jN in gens_by_deg[deg]:
                if p < r:
                    continue
                if r == 1 and k == 0:
                    col = res_Q["diffs"][p].column(iQ * m_Q)
                    rk_Q_prev = res_Q["ranks"][p - 1]
                    terms = []
                    for iQ_p in range(rk_Q_prev):
                        off = iQ_p * m_Q
                        for q_id in range(m_Q):
                            val = col[off + q_id]
                            if val != 0:
                                terms.append((p - 1, iQ_p, 0, 0, val, reps[q_id]))
                    Dr[(p, iQ, 0, jN)] = terms
                    continue
                rhs = {}
                e_state = {(p, iQ, k, jN, 0): ring(1)}
                for a in range(1, r + 1):
                    inner = apply_partial(D_parts[r - a], e_state)
                    if inner:
                        outer = apply_partial(D_parts[a], inner)
                        for k_t, v_t in outer.items():
                            nv = rhs.get(k_t, ring(0)) - v_t
                            if nv == 0:
                                rhs.pop(k_t, None)
                            else:
                                rhs[k_t] = nv
                if rhs:
                    if (-1) ** (p - r) == -1:
                        rhs = {k_t: -v_t for k_t, v_t in rhs.items()}
                    sol = lift_N(rhs, k + r - 1)
                    if sol:
                        Dr[(p, iQ, k, jN)] = [
                            (sp, siQ, sk, sjN, coeff, sg)
                            for (sp, siQ, sk, sjN, sg), coeff in sol.items()
                        ]

    # Assemble G-equivariant differential matrices sparsely (avoids 28s dense list allocation!)
    ranks = [len(glist) for glist in gens_by_deg]
    d0 = Matrix(ring, 1, m, [ring(1)] * m)
    diffs = [d0]
    for deg in range(1, max_deg + 1):
        rk_prev = ranks[deg - 1]
        rk_cur = ranks[deg]
        if rk_cur == 0 or rk_prev == 0:
            diffs.append(Matrix(ring, rk_prev * m, rk_cur * m, sparse=True))
            continue
        entries = {}
        for gen_i, (p, iQ, k, jN) in enumerate(gens_by_deg[deg]):
            col0 = {}
            for r in range(p + 1):
                for sp, siQ, sk, sjN, coeff, sg in D_parts.get(r, {}).get((p, iQ, k, jN), ()):
                    _, tidx = gen_lookup[(sp, siQ, sk, sjN)]
                    key_0 = (tidx, sg)
                    nv = col0.get(key_0, ring(0)) + coeff
                    if nv == 0:
                        col0.pop(key_0, None)
                    else:
                        col0[key_0] = nv
            base_c = gen_i * m
            for g in range(m):
                mg = mt[g]
                c_idx = base_c + g
                for (tidx, sg), val in col0.items():
                    entries[(tidx * m + mg[sg], c_idx)] = val
        diffs.append(Matrix(ring, rk_prev * m, rk_cur * m, entries, sparse=True))
    return {"ranks": ranks, "diffs": diffs}


def _sparse_zz_kernel(dk):
    """Compute a Z-basis matrix of ``ker(dk)`` using sparse +-1 column elimination
    before falling back to Sage's ``right_kernel`` only on any tiny non-unit core.
    """
    nrows, ncols = dk.nrows(), dk.ncols()
    if ncols == 0:
        return Matrix(ZZ, 0, 0)
    if nrows == 0:
        return Matrix(ZZ, ncols, ncols, 1)

    # Sparse columns of dk (col -> {row: val}) and transformation V (col -> {orig_col: val})
    cols = {}
    row_cols = {}
    V = {c: {c: 1} for c in range(ncols)}
    for (r, c), val in dk.dict().items():
        iv = int(val)
        if iv != 0:
            cols.setdefault(c, {})[r] = iv
            row_cols.setdefault(r, set()).add(c)

    zero_cols = [c for c in range(ncols) if c not in cols]
    piv_cols = set()
    piv_rows = set()

    while True:
        best = None
        best_score = None
        for c, cd in cols.items():
            if c in piv_cols:
                continue
            for r, val in cd.items():
                if r not in piv_rows and (val == 1 or val == -1):
                    score = len(cd) * len(row_cols.get(r, ()))
                    if best_score is None or score < best_score:
                        best_score = score
                        best = (r, c, val)
                        if score <= 2:
                            break
            if best_score is not None and best_score <= 2:
                break
        if best is None:
            break
        r, c, sgn = best
        piv_rows.add(r)
        piv_cols.add(c)
        cd = cols[c]
        vc = V[c]
        targets = [c2 for c2 in list(row_cols.get(r, ())) if c2 != c and c2 not in piv_cols and c2 in cols]
        for c2 in targets:
            cd2 = cols[c2]
            v2 = cd2.get(r, 0)
            if v2 == 0:
                continue
            fac = v2 * sgn
            for rr, vv in cd.items():
                nv = cd2.get(rr, 0) - fac * vv
                if nv == 0:
                    if rr in cd2:
                        del cd2[rr]
                        row_cols[rr].discard(c2)
                else:
                    if rr not in cd2:
                        row_cols.setdefault(rr, set()).add(c2)
                    cd2[rr] = nv
            vc2 = V[c2]
            for oc, ov in vc.items():
                nv = vc2.get(oc, 0) - fac * ov
                if nv == 0:
                    vc2.pop(oc, None)
                else:
                    vc2[oc] = nv
            if not cd2:
                del cols[c2]
                zero_cols.append(c2)

    basis_rows = [V[c] for c in zero_cols]
    rem_cols = sorted(c for c in cols if c not in piv_cols)
    rem_rows = sorted(r for r in range(nrows) if r not in piv_rows and row_cols.get(r))
    if rem_cols:
        if not rem_rows:
            for c in rem_cols:
                basis_rows.append(V[c])
        else:
            core = Matrix(
                ZZ,
                len(rem_rows),
                len(rem_cols),
                {(ri, ci): cols[c][r] for ri, r in enumerate(rem_rows) for ci, c in enumerate(rem_cols) if r in cols[c]},
            )
            K_core = core.right_kernel().matrix()
            for r_i in range(K_core.nrows()):
                comb = {}
                for ci, coeff in K_core.row(r_i).dict().items():
                    iv = int(coeff)
                    if iv == 0:
                        continue
                    for oc, ov in V[rem_cols[ci]].items():
                        nv = comb.get(oc, 0) + iv * ov
                        if nv == 0:
                            comb.pop(oc, None)
                        else:
                            comb[oc] = nv
                if comb:
                    basis_rows.append(comb)

    if not basis_rows:
        return Matrix(ZZ, 0, ncols)
    return Matrix(
        ZZ,
        len(basis_rows),
        ncols,
        {(ri, c): v for ri, row in enumerate(basis_rows) for c, v in row.items()},
    )


def _free_rg_resolution_mt(m, mt, max_deg, ring=ZZ):
    """Internal RG-resolution builder from an abstract multiplication table `mt`."""
    d0 = Matrix(ring, 1, m, [ring(1)] * m)
    diffs = [d0]
    ranks = [1]

    if m == 1:
        for _ in range(max_deg):
            ranks.append(0)
            diffs.append(Matrix(ring, diffs[-1].ncols(), 0))
        return {"ranks": ranks, "diffs": diffs}

    # For finite groups of order >= 12, split via a proper normal subgroup 1 -> N -> G -> Q -> 1
    if m >= 12:
        norm, inv = _find_normal_subgroup_mt(m, mt)
        if norm is not None:
            return _extension_rg_resolution_mt(m, mt, max_deg, ring, norm, inv)

    is_field = ring.is_field()
    span_field = ring if is_field else QQ

    for _ in range(max_deg):
        dk = diffs[-1]
        rk = ranks[-1]
        if rk == 0:
            ranks.append(0)
            diffs.append(Matrix(ring, 0, 0))
            continue

        B = dk.right_kernel().matrix() if is_field else _sparse_zz_kernel(dk)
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
            # Verify exact ZZ-span via HNF once; if all HNF pivots are 1 and nrows == dimK, span is already full ZZ!
            span_mat = Matrix(ZZ, orb_rows_all).hermite_form(include_zero_rows=False)
            pivs_h = span_mat.pivots()
            need_check = not (
                span_mat.nrows() == dimK
                and all(span_mat[r_idx, pcol] == 1 for r_idx, pcol in enumerate(pivs_h))
            )
            if need_check:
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

    return {"ranks": ranks, "diffs": diffs}


def free_zg_resolution(stab_set, n, max_deg=3, ring=ZZ):
    """Build an explicit free RG-resolution of R for a finite matrix group.

    Uses Wall's extension perturbation recursively across normal subgroups
    ``1 -> N -> G -> Q -> 1`` when ``|G| >= 32``.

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
    res = _free_rg_resolution_mt(len(elts), mt, max_deg, ring=ring)
    res["elts"] = elts
    res["idx"] = idx
    res["mt"] = mt
    return res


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


def _pullback_cell_block(res_tgt, q_info_tgt, res_src, q_info_src, hom_idx, q, ring, sign=1):
    """Compute the pullback block on `H^q` induced by `hom_idx: G_tgt -> G_src`."""
    im_dim_t, _, full_t = q_info_tgt[q]
    tau_dim = q_info_tgt[q][1].nrows()
    sig_reps = q_info_src[q][1]
    gen_maps = _lift_chain_map(res_tgt, res_src, hom_idx, q, ring=ring)
    r_t = res_tgt["ranks"][q]
    r_s = res_src["ranks"][q]
    m_s = len(res_src["elts"])
    phi_q = gen_maps[q]
    pull = Matrix(ring, r_t, r_s)
    for jt in range(r_t):
        col_vec = phi_q.column(jt)
        for isig in range(r_s):
            off_s = isig * m_s
            pull[jt, isig] = ring(sum(col_vec[off_s + h] for h in range(m_s)))
    img_cocycles = sig_reps * pull.transpose()
    coords = full_t.solve_left(img_cocycles)
    return ring(sign) * coords.matrix_from_columns(range(im_dim_t, im_dim_t + tau_dim)).transpose()


def _equivariant_e1_data(gcomplex, max_q, p):
    """Build cached finite-group resolutions, E_1 offsets, and d_1 matrices over GF(p)."""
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
            q_info = []
            for q in range(max_q + 1):
                d_cur = deltas[q]
                ker_basis = d_cur.right_kernel().basis_matrix()
                if q == 0:
                    im_mat = Matrix(F, 0, d_cur.ncols())
                else:
                    im_mat = deltas[q - 1].column_space().basis_matrix()
                rep_rows = []
                if ker_basis.nrows() > im_mat.nrows():
                    cur = im_mat
                    cur_r = cur.rank()
                    for row in ker_basis.rows():
                        cand = cur.stack(Matrix(F, [row]))
                        if cand.rank() > cur_r:
                            rep_rows.append(row)
                            cur = cand
                            cur_r += 1
                reps = Matrix(F, rep_rows) if rep_rows else Matrix(F, 0, d_cur.ncols())
                full_basis = im_mat.stack(reps)
                q_info.append((im_mat.nrows(), reps, full_basis))
            res_cache[key] = res
            cohom_data[key] = q_info
        return res_cache[key], cohom_data[key]

    e1_dims = {}
    col_offsets = {}
    for q in range(max_q + 1):
        for col in range(max_col + 1):
            off = 0
            offsets = []
            for cell in gcomplex.levels[col]:
                _, q_info = get_res(cell["stab_set"])
                dim_c = q_info[q][1].nrows()
                offsets.append((off, dim_c))
                off += dim_c
            col_offsets[(col, q)] = offsets
            e1_dims[(col, q)] = off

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
                for iface, sgn, g_elt in zip(tau["ifaces"], tau["signs"], tau["elts"]):
                    col_off, sig_dim = col_offsets[(col, q)][iface]
                    if sig_dim == 0:
                        continue
                    sigma = gcomplex.levels[col][iface]
                    res_sig, q_info_sig = get_res(sigma["stab_set"])
                    ginv = inv_key(g_elt, n, inv_cache)
                    hom_idx = [res_sig["idx"][mul_key(mul_key(ginv, h, n), g_elt, n)] for h in res_tau["elts"]]
                    block = _pullback_cell_block(res_tau, q_info_tau, res_sig, q_info_sig, hom_idx, q, F, sign=sgn)
                    M[row_off:row_off + tau_dim, col_off:col_off + sig_dim] += block
            d1_mats[(col, q)] = M

    return {
        "field": F,
        "max_col": max_col,
        "get_res": get_res,
        "e1_dims": e1_dims,
        "col_offsets": col_offsets,
        "d1_mats": d1_mats,
        "inv_cache": inv_cache,
    }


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
    data = _equivariant_e1_data(gcomplex, max_q, p)
    max_col = data["max_col"]
    e1_dims = data["e1_dims"]
    d1_mats = data["d1_mats"]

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


def induced_map_equivariant_e1(source_complex, target_complex, induced_map, rep_keys_by_level, max_q=3, p=2):
    """Compute induced maps on the equivariant ``E_2^{col, q}`` page over ``GF(p)``.

    Given a subgroup inclusion ``H <= G`` with cellular projection
    ``source_complex -> target_complex``, computes the chain map on ``E_1^{col, q}``
    via stabilizer conjugation ``h -> r_0^-1 * h * r_0`` and projects to
    ``E_2^{col, q}(target) -> E_2^{col, q}(source)``.

    Args:
        source_complex: Rigid ``GComplex`` for subgroup ``H`` (or its ``p``-torsion subcomplex).
        target_complex: Rigid ``GComplex`` for parent ``G`` (or its ``p``-torsion subcomplex).
        induced_map: Mapping ``induced_map[col][src_idx] = tgt_idx``.
        rep_keys_by_level: Right coset representative tuples ``rep_keys_by_level[col][src_idx] = r_0``
            such that ``H_{src} = H cap r_0 G_{tgt} r_0^-1`` (embedding ``h -> r_0^-1 * h * r_0``).
        max_q: Maximum fiber degree ``q``.
        p: Prime integer for ``GF(p)``.

    Returns:
        Dict mapping ``(col, q)`` to ``{"dim_tgt": int, "dim_src": int, "rank": int, "matrix": Matrix}``,
        where ``matrix`` is ``dim_src x dim_tgt`` over ``GF(p)`` (acting on column vectors).
    """
    F = GF(p)
    n = source_complex.mat_size
    src_data = _equivariant_e1_data(source_complex, max_q, p)
    tgt_data = _equivariant_e1_data(target_complex, max_q, p)
    max_col = min(src_data["max_col"], tgt_data["max_col"])
    inv_cache = dict(tgt_data["inv_cache"])

    def e2_basis(data, col, q):
        d_cur = data["d1_mats"][(col, q)] if col < data["max_col"] else Matrix(F, 0, data["e1_dims"][(col, q)])
        ker_basis = d_cur.right_kernel().basis_matrix()
        im_mat = data["d1_mats"][(col - 1, q)].column_space().basis_matrix() if col > 0 else Matrix(F, 0, data["e1_dims"][(col, q)])
        rep_rows = []
        if ker_basis.nrows() > im_mat.nrows():
            cur = im_mat
            cur_r = cur.rank()
            for row in ker_basis.rows():
                cand = cur.stack(Matrix(F, [row]))
                if cand.rank() > cur_r:
                    rep_rows.append(row)
                    cur = cand
                    cur_r += 1
        reps = Matrix(F, rep_rows) if rep_rows else Matrix(F, 0, data["e1_dims"][(col, q)])
        return im_mat, reps, im_mat.stack(reps)

    e1_maps = {}
    for col in range(max_col + 1):
        for q in range(max_q + 1):
            nrows = src_data["e1_dims"][(col, q)]
            ncols = tgt_data["e1_dims"][(col, q)]
            M = Matrix(F, nrows, ncols)
            if nrows == 0 or ncols == 0:
                e1_maps[(col, q)] = M
                continue
            for h_idx, h_cell in enumerate(source_complex.levels[col]):
                row_off, h_dim = src_data["col_offsets"][(col, q)][h_idx]
                if h_dim == 0:
                    continue
                g_idx = induced_map[col][h_idx]
                col_off, g_dim = tgt_data["col_offsets"][(col, q)][g_idx]
                if g_dim == 0:
                    continue
                g_cell = target_complex.levels[col][g_idx]
                res_h, q_info_h = src_data["get_res"](h_cell["stab_set"])
                res_g, q_info_g = tgt_data["get_res"](g_cell["stab_set"])
                r0 = rep_keys_by_level[col][h_idx]
                r0_inv = inv_key(r0, n, inv_cache)
                hom_idx = [res_g["idx"][mul_key(mul_key(r0_inv, h, n), r0, n)] for h in res_h["elts"]]
                block = _pullback_cell_block(res_h, q_info_h, res_g, q_info_g, hom_idx, q, F, sign=1)
                M[row_off:row_off + h_dim, col_off:col_off + g_dim] += block
            e1_maps[(col, q)] = M

    # Verify chain-map commutativity: F^{col+1} * d_1^{tgt} == d_1^{src} * F^{col}
    for col in range(max_col):
        for q in range(max_q + 1):
            lhs = e1_maps[(col + 1, q)] * tgt_data["d1_mats"][(col, q)]
            rhs = src_data["d1_mats"][(col, q)] * e1_maps[(col, q)]
            if lhs != rhs:
                raise AssertionError(f"Equivariant E1 chain map failed commutativity at (col={col}, q={q})")

    results = {}
    for col in range(max_col + 1):
        for q in range(max_q + 1):
            _, reps_t, _ = e2_basis(tgt_data, col, q)
            im_s, reps_s, full_s = e2_basis(src_data, col, q)
            dim_t = reps_t.nrows()
            dim_s = reps_s.nrows()
            if dim_t == 0 or dim_s == 0:
                mat = Matrix(F, dim_s, dim_t)
            else:
                # reps_t rows are E_1(tgt) cocycle reps; map via e1_maps[(col, q)].transpose()
                mapped_rows = reps_t * e1_maps[(col, q)].transpose()
                coords = full_s.solve_left(mapped_rows)  # dim_t x (im_s.nrows() + dim_s)
                mat = coords.matrix_from_columns(range(im_s.nrows(), im_s.nrows() + dim_s)).transpose()
            results[(col, q)] = {
                "dim_tgt": dim_t,
                "dim_src": dim_s,
                "rank": int(mat.rank()),
                "matrix": mat,
            }
    return results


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


class _SparseZZSolver:
    """Cached sparse ZZ solver for ``dk * x = rhs`` via greedy +-1 pivots + tiny HNF core."""

    def __init__(self, dk):
        nrows, ncols = dk.nrows(), dk.ncols()
        self.ncols = ncols
        # Build sparse row dicts in a single pass
        rows = {}
        col_rows = {}
        for (r, c), val in dk.dict().items():
            iv = int(val)
            if iv != 0:
                rows.setdefault(r, {})[c] = iv
                col_rows.setdefault(c, set()).add(r)

        # Greedily eliminate +-1 pivots (row r -> col c)
        self.piv_steps = []  # (r, c, sgn, row_dict_after_elim, row_ops)
        piv_rows = set()
        piv_cols = set()
        self.row_ops = []  # (src_r, dst_r, factor) to apply to rhs

        # Sort candidate rows by length for minimal fill-in
        while True:
            best = None
            best_score = None
            for r, rd in rows.items():
                if r in piv_rows:
                    continue
                for c, val in rd.items():
                    if c not in piv_cols and (val == 1 or val == -1):
                        score = len(rd) * len(col_rows.get(c, ()))
                        if best_score is None or score < best_score:
                            best_score = score
                            best = (r, c, val)
                            if score <= 2:
                                break
                if best_score is not None and best_score <= 2:
                    break
            if best is None:
                break
            r, c, sgn = best
            piv_rows.add(r)
            piv_cols.add(c)
            rd = rows[r]
            targets = [r2 for r2 in list(col_rows.get(c, ())) if r2 != r and r2 not in piv_rows and r2 in rows]
            for r2 in targets:
                rd2 = rows[r2]
                v2 = rd2.get(c, 0)
                if v2 == 0:
                    continue
                fac = v2 * sgn  # subtract fac * row[r] from row[r2]
                self.row_ops.append((r, r2, fac))
                for cc, vv in rd.items():
                    nv = rd2.get(cc, 0) - fac * vv
                    if nv == 0:
                        if cc in rd2:
                            del rd2[cc]
                            col_rows[cc].discard(r2)
                    else:
                        if cc not in rd2:
                            col_rows.setdefault(cc, set()).add(r2)
                        rd2[cc] = nv
                if not rd2:
                    del rows[r2]
            self.piv_steps.append((r, c, sgn, dict(rd)))

        self.rem_rows = sorted(r for r in rows if r not in piv_rows)
        self.rem_cols = sorted(c for c in range(ncols) if c not in piv_cols)
        if self.rem_rows and self.rem_cols:
            core = Matrix(
                ZZ,
                len(self.rem_rows),
                len(self.rem_cols),
                {(ri, ci): rows[r].get(c, 0) for ri, r in enumerate(self.rem_rows) for ci, c in enumerate(self.rem_cols) if c in rows[r]},
            )
            H, U = core.transpose().hermite_form(transformation=True, include_zero_rows=False)
            self.H = H
            self.Ut = U.transpose()
            self.H_pivs = H.pivots()
        else:
            self.H = None

    def solve(self, rhs_vec):
        rem = [int(x) for x in rhs_vec]
        for src_r, dst_r, fac in self.row_ops:
            if rem[src_r]:
                rem[dst_r] -= fac * rem[src_r]

        x = [0] * self.ncols
        if self.H is not None:
            core_rhs = [rem[r] for r in self.rem_rows]
            y = vector(ZZ, self.H.nrows())
            for r_idx, pcol in enumerate(self.H_pivs):
                val = core_rhs[pcol]
                if val != 0:
                    h_pp = int(self.H[r_idx, pcol])
                    q_val = val // h_pp
                    y[r_idx] = q_val
                    for c_idx in range(pcol, len(core_rhs)):
                        hv = int(self.H[r_idx, c_idx])
                        if hv:
                            core_rhs[c_idx] -= q_val * hv
            x_core = self.Ut * y
            for ci, c in enumerate(self.rem_cols):
                x[c] = int(x_core[ci])
        elif self.rem_rows:
            for r in self.rem_rows:
                if rem[r] != 0:
                    raise ValueError("No integer solution in sparse ZZ solve")

        for r, c, sgn, rd in reversed(self.piv_steps):
            s = rem[r]
            for cc, vv in rd.items():
                if cc != c and x[cc]:
                    s -= vv * x[cc]
            x[c] = sgn * s
        return vector(ZZ, x)


def free_g_resolution(gcomplex, max_deg=3, ring=ZZ):
    """Turn a rigid ``GComplex`` into a free RG-resolution of R (Wall's perturbation).

    Args:
        gcomplex: Rigid ``GComplex`` (``stab_set == rot_set`` for all cells).
        max_deg: Maximum homological degree to construct (use ``n + 1`` when
            computing group cohomology up to degree ``n``).
        ring: Base ring (default ``ZZ``; pass ``GF(p)`` for much faster mod-``p``
            resolutions).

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

    def get_res(stab_set, req_deg=max_deg):
        key = frozenset(stab_set)
        res = res_cache.get(key)
        if res is None or len(res["ranks"]) - 1 < req_deg:
            res = free_zg_resolution(stab_set, n, max_deg=req_deg, ring=ring)
            res_cache[key] = res
        return res

    # Pre-scan max fiber degree needed per stabilizer
    req_deg_map = {}
    for p in range(min(max_deg, max_p) + 1):
        q = max_deg - p
        for cell in gcomplex.levels[p]:
            sk = frozenset(cell["stab_set"])
            if q > req_deg_map.get(sk, -1):
                req_deg_map[sk] = q

    # Index generators by degree: gens_by_deg[deg] = [(p, cell_idx, fib_gen), ...]
    gens_by_deg = []
    gen_lookup = {}  # (p, cell_idx, fib_q, fib_gen) -> (deg, gen_idx)
    for deg in range(max_deg + 1):
        glist = []
        for p in range(min(deg, max_p) + 1):
            q = deg - p
            for cell_idx, cell in enumerate(gcomplex.levels[p]):
                sk = frozenset(cell["stab_set"])
                res = get_res(cell["stab_set"], req_deg_map[sk])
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

    solver_cache = {}
    is_field = ring.is_field()

    def solve_fiber(stab_key, q_deg, dk, rhs_vec):
        if is_field:
            return dk.solve_right(rhs_vec)
        ck = (stab_key, q_deg)
        solver = solver_cache.get(ck)
        if solver is None:
            solver = _SparseZZSolver(dk)
            solver_cache[ck] = solver
        return solver.solve(rhs_vec)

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
            rhs_vec = vector(ring, rq_rhs * m)
            for fj, g_elt, coeff in items:
                h_elt = fmul(rep_inv, g_elt)
                h_idx = res["idx"][h_elt]
                rhs_vec[fj * m + h_idx] += ring(coeff)
            if rhs_vec.is_zero():
                continue
            dk = res["diffs"][target_fib_q]
            sol_vec = solve_fiber(stab_key, target_fib_q, dk, rhs_vec)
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
