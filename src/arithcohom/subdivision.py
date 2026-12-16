"""Equivariant rigid-facets subdivision for non-rigid G-complexes.

Pure SageMath/Python port of HAP's `RigidFacetsSubdivision`
(`TorsionSubcomplexes/subdivision.gi`), replacing orientation-reversing or
non-rigid cells with rigid cones over contractible facet fundamental domains.
"""
import collections
import operator
from .gcomplex import GComplex, inv_key, mul_key


def _algebraic_reduction(terms):
    """Cancel duplicate `(iface, sgn, g)` terms with opposite signs."""
    counts = {}
    for iface, sgn, g in terms:
        key = (iface, g)
        counts[key] = counts.get(key, 0) + sgn
    return [(iface, val, g) for (iface, g), val in counts.items() if val != 0]


def _morse_critical_counts(max_d, cells_by_d, bdry_by_d, fail_on_crit=False):
    """Run unsigned regular-CW discrete Morse coreduction and return critical cells by dim.

    When `fail_on_crit=True`, returns `True` iff the complex collapses to a single
    0-cell with zero critical cells in dimensions `1..max_d` (exiting early on the
    first higher-dimensional critical cell).
    """
    active = {d: set(range(len(cells_by_d[d]))) for d in range(max_d + 1)}
    crit = None if fail_on_crit else {d: [] for d in range(max_d + 1)}
    for d in range(max_d, 0, -1):
        bd_d = {}
        active_d = active[d]
        active_prev = active[d - 1]
        cobd_prev = {u: set() for u in active_prev}
        for v in active_d:
            cnt = {}
            for u in bdry_by_d[d][v]:
                if u in active_prev:
                    cnt[u] = cnt.get(u, 0) + 1
            bd_d[v] = cnt
            for u in cnt:
                cobd_prev[u].add(v)

        q_v = collections.deque([v for v in active_d if len(bd_d[v]) == 1])
        q_u = collections.deque([u for u in active_prev if len(cobd_prev[u]) == 1])
        while active_d:
            if q_v:
                v = q_v.popleft()
                if v not in active_d or len(bd_d[v]) != 1:
                    continue
                u, cnt_val = next(iter(bd_d[v].items()))
                if cnt_val != 1 or u not in active_prev:
                    continue
                active_d.remove(v)
                active_prev.remove(u)
                for v2 in list(cobd_prev[u]):
                    if v2 in active_d:
                        del bd_d[v2][u]
                        if len(bd_d[v2]) == 1:
                            q_v.append(v2)
                for u2 in bd_d[v]:
                    if u2 in active_prev:
                        cobd_prev[u2].discard(v)
                        if len(cobd_prev[u2]) == 1:
                            q_u.append(u2)
            elif q_u:
                u = q_u.popleft()
                if u not in active_prev or len(cobd_prev[u]) != 1:
                    continue
                v = next(iter(cobd_prev[u]))
                if v not in active_d or bd_d[v].get(u, 0) != 1:
                    continue
                active_d.remove(v)
                active_prev.remove(u)
                for v2 in list(cobd_prev[u]):
                    if v2 in active_d:
                        del bd_d[v2][u]
                        if len(bd_d[v2]) == 1:
                            q_v.append(v2)
                for u2 in bd_d[v]:
                    if u2 in active_prev:
                        cobd_prev[u2].discard(v)
                        if len(cobd_prev[u2]) == 1:
                            q_u.append(u2)
            else:
                if fail_on_crit:
                    return False
                v = next(iter(active_d))
                crit[d].append(v)
                active_d.remove(v)
                for u2 in bd_d[v]:
                    if u2 in active_prev:
                        cobd_prev[u2].discard(v)
                        if len(cobd_prev[u2]) == 1:
                            q_u.append(u2)
    if fail_on_crit:
        return len(active[0]) == 1
    crit[0].extend(active[0])
    return crit


def _is_cw_1_skeleton_simply_connected(cells_by_d, bdry_by_d):
    """Test whether the 2-skeleton of a regular CW complex has trivial fundamental group.

    Args:
        cells_by_d: List of cell lists indexed by dimension `0..max_d`.
        bdry_by_d: List of boundary-index lists where `bdry_by_d[d][i]` gives the
            `(d-1)`-cell indices in the boundary of the `i`-th `d`-cell.

    Returns:
        `True` if the 2-skeleton is connected and its fundamental group is trivial.
    """
    n_v = len(cells_by_d[0])
    if n_v == 0:
        return False
    if len(bdry_by_d) < 2:
        return n_v == 1

    edges = bdry_by_d[1]
    n_e = len(edges)
    adj = [[] for _ in range(n_v)]
    for e_idx, verts in enumerate(edges):
        u, v = verts[0], verts[1]
        adj[u].append((v, e_idx))
        adj[v].append((u, e_idx))

    visited = {0}
    tree_edges = set()
    queue = collections.deque([0])
    while queue:
        u = queue.popleft()
        for v, e_idx in adj[u]:
            if v not in visited:
                visited.add(v)
                tree_edges.add(e_idx)
                queue.append(v)

    if len(visited) != n_v:
        return False

    non_tree = [e for e in range(n_e) if e not in tree_edges]
    if not non_tree:
        return True
    if len(bdry_by_d) < 3 or len(bdry_by_d[2]) == 0:
        return False

    from sage.all import FreeGroup

    gen_idx = {e: i for i, e in enumerate(non_tree)}
    F = FreeGroup(len(non_tree))
    gens = F.gens()
    rels = []

    for f_edges in bdry_by_d[2]:
        if not f_edges:
            continue
        f_adj = {}
        for e in f_edges:
            u, v = edges[e][0], edges[e][1]
            f_adj.setdefault(u, []).append(e)
            f_adj.setdefault(v, []).append(e)

        e0 = f_edges[0]
        start_v, curr_v = edges[e0][0], edges[e0][1]
        used = {e0}
        word = gens[gen_idx[e0]] if e0 in gen_idx else F.one()

        while curr_v != start_v:
            nxt_e = None
            for cand in f_adj.get(curr_v, ()):
                if cand not in used:
                    nxt_e = cand
                    break
            if nxt_e is None:
                break
            used.add(nxt_e)
            u, v = edges[nxt_e][0], edges[nxt_e][1]
            if u == curr_v:
                if nxt_e in gen_idx:
                    word *= gens[gen_idx[nxt_e]]
                curr_v = v
            else:
                if nxt_e in gen_idx:
                    word *= gens[gen_idx[nxt_e]] ** (-1)
                curr_v = u
        rels.append(word)

    return bool((F / rels).is_trivial())


def rigid_facets_subdivision(gcomplex, max_dim=None, verbose=False):
    """Subdivide non-rigid cells of a G-complex into rigid cones (`RigidFacetsSubdivision`).

    Args:
        gcomplex: Input `GComplex` (possibly with orientation-reversing or non-rigid
            cell stabilizers).
        max_dim: Optional upper bound on cell dimensions to subdivide (defaults to `gcomplex.max_dim()`).
        verbose: If `True`, print progress for each subdivided dimension and high-dimensional cell.

    Returns:
        A rigid `GComplex` (with `stab_set == rot_set` for all cells and identical
        `G`-equivariant homotopy type).

    Notes:
        Optimized beyond a direct port of HAP's `RigidFacetsSubdivision` using:
        (1) cached/unrolled matrix multiplication (`fast_mul`),
        (2) early-exit discrete Morse collapsibility (`fail_on_crit=True`),
        (3) max-shared-facets shelling order in the fundamental-domain search, and
        (4) lazy integer-ID local boundary closures (`ensure_sub_cells`),
        plus a hybrid `FreeGroup` $\pi_1(Y) = 1$ fallback when Morse leaves critical 1-cells.
    """
    n = gcomplex.mat_size
    N = gcomplex.max_dim()
    M = N if max_dim is None else min(N, max_dim)
    ident = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
    inv_cache = dict(gcomplex._inv_cache)
    mul_cache = {}
    _map = map
    _mul = operator.mul

    if n == 6:
        def fast_mul(a, b):
            key = (a, b)
            res = mul_cache.get(key)
            if res is not None:
                return res
            a0,a1,a2,a3,a4,a5, a6,a7,a8,a9,a10,a11, a12,a13,a14,a15,a16,a17, a18,a19,a20,a21,a22,a23, a24,a25,a26,a27,a28,a29, a30,a31,a32,a33,a34,a35 = a
            b0,b1,b2,b3,b4,b5, b6,b7,b8,b9,b10,b11, b12,b13,b14,b15,b16,b17, b18,b19,b20,b21,b22,b23, b24,b25,b26,b27,b28,b29, b30,b31,b32,b33,b34,b35 = b
            res = (
                a0*b0+a1*b6+a2*b12+a3*b18+a4*b24+a5*b30, a0*b1+a1*b7+a2*b13+a3*b19+a4*b25+a5*b31, a0*b2+a1*b8+a2*b14+a3*b20+a4*b26+a5*b32, a0*b3+a1*b9+a2*b15+a3*b21+a4*b27+a5*b33, a0*b4+a1*b10+a2*b16+a3*b22+a4*b28+a5*b34, a0*b5+a1*b11+a2*b17+a3*b23+a4*b29+a5*b35,
                a6*b0+a7*b6+a8*b12+a9*b18+a10*b24+a11*b30, a6*b1+a7*b7+a8*b13+a9*b19+a10*b25+a11*b31, a6*b2+a7*b8+a8*b14+a9*b20+a10*b26+a11*b32, a6*b3+a7*b9+a8*b15+a9*b21+a10*b27+a11*b33, a6*b4+a7*b10+a8*b16+a9*b22+a10*b28+a11*b34, a6*b5+a7*b11+a8*b17+a9*b23+a10*b29+a11*b35,
                a12*b0+a13*b6+a14*b12+a15*b18+a16*b24+a17*b30, a12*b1+a13*b7+a14*b13+a15*b19+a16*b25+a17*b31, a12*b2+a13*b8+a14*b14+a15*b20+a16*b26+a17*b32, a12*b3+a13*b9+a14*b15+a15*b21+a16*b27+a17*b33, a12*b4+a13*b10+a14*b16+a15*b22+a16*b28+a17*b34, a12*b5+a13*b11+a14*b17+a15*b23+a16*b29+a17*b35,
                a18*b0+a19*b6+a20*b12+a21*b18+a22*b24+a23*b30, a18*b1+a19*b7+a20*b13+a21*b19+a22*b25+a23*b31, a18*b2+a19*b8+a20*b14+a21*b20+a22*b26+a23*b32, a18*b3+a19*b9+a20*b15+a21*b21+a22*b27+a23*b33, a18*b4+a19*b10+a20*b16+a21*b22+a22*b28+a23*b34, a18*b5+a19*b11+a20*b17+a21*b23+a22*b29+a23*b35,
                a24*b0+a25*b6+a26*b12+a27*b18+a28*b24+a29*b30, a24*b1+a25*b7+a26*b13+a27*b19+a28*b25+a29*b31, a24*b2+a25*b8+a26*b14+a27*b20+a28*b26+a29*b32, a24*b3+a25*b9+a26*b15+a27*b21+a28*b27+a29*b33, a24*b4+a25*b10+a26*b16+a27*b22+a28*b28+a29*b34, a24*b5+a25*b11+a26*b17+a27*b23+a28*b29+a29*b35,
                a30*b0+a31*b6+a32*b12+a33*b18+a34*b24+a35*b30, a30*b1+a31*b7+a32*b13+a33*b19+a34*b25+a35*b31, a30*b2+a31*b8+a32*b14+a33*b20+a34*b26+a35*b32, a30*b3+a31*b9+a32*b15+a33*b21+a34*b27+a35*b33, a30*b4+a31*b10+a32*b16+a33*b22+a34*b28+a35*b34, a30*b5+a31*b11+a32*b17+a33*b23+a34*b29+a35*b35,
            )
            mul_cache[key] = res
            return res
    else:
        def fast_mul(a, b):
            key = (a, b)
            res = mul_cache.get(key)
            if res is not None:
                return res
            cols = [b[c::n] for c in range(n)]
            res = tuple(sum(_map(_mul, a[r * n:(r + 1) * n], col)) for r in range(n) for col in cols)
            mul_cache[key] = res
            return res

    stabs = [[set(c["stab_set"]) for c in lvl] for lvl in gcomplex.levels[:N + 1]]
    rots = [[set(c["rot_set"]) for c in lvl] for lvl in gcomplex.levels[:N + 1]]
    coset_cache = {}

    def left_coset(d, idx, g_key):
        ck = (d, idx, g_key)
        res = coset_cache.get(ck)
        if res is not None:
            return res
        stab = stabs[d][idx]
        rot = rots[d][idx]
        best_g = None
        best_s = None
        for s in stab:
            cand = fast_mul(g_key, s)
            if best_g is None or cand < best_g:
                best_g = cand
                best_s = s
        sgn_s = 1 if best_s in rot else -1
        coset_cache[ck] = (best_g, sgn_s)
        return best_g, sgn_s

    # Canonicalize initial boundary records
    bdry = [[]]
    for d in range(1, N + 1):
        lvl_b = []
        for idx, cell in enumerate(gcomplex.levels[d]):
            b_list = []
            for iface, sgn, g_elt in zip(cell["ifaces"], cell["signs"], cell["elts"]):
                cg, sgn_s = left_coset(d - 1, iface, g_elt)
                b_list.append((iface, sgn * sgn_s, cg))
            lvl_b.append(b_list)
        bdry.append(lvl_b)

    bdry_mult_cache = {}

    def bdry_mult(d, idx, g_key):
        ck = (d, idx, g_key)
        res = bdry_mult_cache.get(ck)
        if res is not None:
            return res
        out = []
        for iface, sgn, g_elt in bdry[d][idx]:
            cg, sgn_s = left_coset(d - 1, iface, fast_mul(g_key, g_elt))
            out.append((iface, sgn * sgn_s, cg))
        bdry_mult_cache[ck] = out
        return out

    def is_rigid_cell(d, idx):
        if len(stabs[d][idx]) != len(rots[d][idx]):
            return False
        inter = set(stabs[d][idx])
        for iface, _, g_elt in bdry[d][idx]:
            ginv = inv_key(g_elt, n, inv_cache)
            conj = {fast_mul(fast_mul(g_elt, s), ginv) for s in stabs[d - 1][iface]}
            inter &= conj
            if len(inter) < len(stabs[d][idx]):
                return False
        return inter == stabs[d][idx]

    def build_subcomplex(k, L):
        cells_by_d = [None] * (k + 1)
        cells_by_d[k] = list(dict.fromkeys((iface, g) for iface, _, g in L))
        bdry_by_d = [None] * (k + 1)
        for j in range(k, 0, -1):
            next_set = {}
            bd_j = []
            for iface, g in cells_by_d[j]:
                w = bdry_mult(j, iface, g)
                row = []
                for wi, _, wg in w:
                    key = (wi, wg)
                    if key not in next_set:
                        next_set[key] = len(next_set)
                    row.append(next_set[key])
                bd_j.append(row)
            bdry_by_d[j] = bd_j
            cells_by_d[j - 1] = list(next_set.keys())
        return cells_by_d, bdry_by_d

    def is_contractible(k, L, sub_cells_cache=None):
        if sub_cells_cache is not None:
            union_d = [set() for _ in range(k + 1)]
            for iface, _, g in L:
                sc = sub_cells_cache[(iface, g)]
                for d in range(k + 1):
                    union_d[d] |= sc[d]
            euler = sum(((-1) ** d) * len(union_d[d]) for d in range(k + 1))
            if euler != 1:
                return False
        cells_by_d, bdry_by_d = build_subcomplex(k, L)
        euler = sum(((-1) ** d) * len(cells_by_d[d]) for d in range(k + 1))
        if euler != 1:
            return False
        crit = _morse_critical_counts(k, cells_by_d, bdry_by_d)
        return len(crit[0]) == 1 and all(len(crit[d]) == 0 for d in range(1, k + 1))

    def is_simply_connected(k, L, check_pi1):
        cells_by_d, bdry_by_d = build_subcomplex(k, L)
        euler = sum(((-1) ** d) * len(cells_by_d[d]) for d in range(k + 1))
        if euler != 1 + ((-1) ** k):
            return False
        if not check_pi1:
            return True
        crit = _morse_critical_counts(k, cells_by_d, bdry_by_d)
        if len(crit[1]) == 0:
            return True
        return _is_cw_1_skeleton_simply_connected(cells_by_d, bdry_by_d)

    def subdivide_cell(k, i):
        S_sigma = stabs[k][i]
        b_sigma = list(bdry[k][i])

        # Add barycenter vertex of sigma
        v_sigma = len(stabs[0])
        stabs[0].append(set(S_sigma))
        rots[0].append(set(S_sigma))

        # Partition boundary facets into S_sigma-orbits
        orbs = []
        orb_elms = []
        for f_iface, f_sgn, f_g in b_sigma:
            placed = False
            f_ginv = inv_key(f_g, n, inv_cache)
            for o_idx, o_list in enumerate(orbs):
                r_iface, r_sgn, r_g = o_list[0]
                if f_iface != r_iface:
                    continue
                stab_f = stabs[k - 1][r_iface]
                rot_f = rots[k - 1][r_iface]
                for x in S_sigma:
                    s_face = fast_mul(fast_mul(f_ginv, x), r_g)
                    if s_face in stab_f:
                        sgn_face = 1 if s_face in rot_f else -1
                        o_list.append((f_iface, f_sgn, f_g))
                        orb_elms[o_idx].append((f_sgn * r_sgn * sgn_face, x))
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                orbs.append([(f_iface, f_sgn, f_g)])
                orb_elms.append([(1, ident)])

        # Backtracking search for a contractible fundamental domain T of S_sigma on bdry(sigma)
        if verbose and k >= 5:
            print(f"  subdividing cell ({k}, {i}): bdry={len(b_sigma)}, orbs={len(orbs)}", flush=True)
        T = [orbs[0][0]]
        if len(orbs) > 1:
            if k >= 2:
                # Lazy integer-ID cell closure of b_sigma for dimensions 0..k-1:
                # upfront we only compute 1-step boundaries of (k-1)-cells in `orbs`
                # (needed for facet-adjacency), and expand lower dimensions lazily
                # only for cells actually tested by the search.
                local_id = [{} for _ in range(k)]
                local_keys = [[] for _ in range(k)]
                local_bdry = [{} for _ in range(k)]
                local_bdry_sgn = []
                sub_cells_local = [{} for _ in range(k)]

                for o in orbs:
                    for ti, _, tg in o:
                        key = (ti, tg)
                        if key not in local_id[k - 1]:
                            local_id[k - 1][key] = len(local_keys[k - 1])
                            local_keys[k - 1].append(key)

                id_k2 = local_id[k - 2]
                keys_k2 = local_keys[k - 2]
                for cid, (iface, g) in enumerate(local_keys[k - 1]):
                    row = []
                    row_sgn = []
                    for wi, ws, wg in bdry_mult(k - 1, iface, g):
                        wkey = (wi, wg)
                        wid = id_k2.get(wkey)
                        if wid is None:
                            wid = len(keys_k2)
                            id_k2[wkey] = wid
                            keys_k2.append(wkey)
                        row.append(wid)
                        row_sgn.append((wid, ws))
                    local_bdry[k - 1][cid] = tuple(row)
                    local_bdry_sgn.append(tuple(row_sgn))

                def ensure_sub_cells(j, cid):
                    sc_dict = sub_cells_local[j]
                    res = sc_dict.get(cid)
                    if res is not None:
                        return res
                    if j == 0:
                        res = [{cid}]
                        sc_dict[cid] = res
                        return res
                    row = local_bdry[j].get(cid)
                    if row is None:
                        iface, g = local_keys[j][cid]
                        id_prev = local_id[j - 1]
                        keys_prev = local_keys[j - 1]
                        r_list = []
                        for wi, _, wg in bdry_mult(j, iface, g):
                            wkey = (wi, wg)
                            wid = id_prev.get(wkey)
                            if wid is None:
                                wid = len(keys_prev)
                                id_prev[wkey] = wid
                                keys_prev.append(wkey)
                            r_list.append(wid)
                        row = tuple(r_list)
                        local_bdry[j][cid] = row
                    sets_j = [set() for _ in range(j)] + [{cid}]
                    for pid in row:
                        psc = ensure_sub_cells(j - 1, pid)
                        for d_sub in range(j):
                            sets_j[d_sub] |= psc[d_sub]
                    sc_dict[cid] = sets_j
                    return sets_j

                def build_local_subcomplex(top_d, top_cids):
                    c_by_d = [None] * (top_d + 1)
                    b_by_d = [None] * (top_d + 1)
                    c_by_d[top_d] = list(dict.fromkeys(top_cids))
                    for j in range(top_d, 0, -1):
                        next_map = {}
                        bd_j = []
                        bd_src = local_bdry[j]
                        for cid in c_by_d[j]:
                            row = []
                            for wid in bd_src[cid]:
                                idx_w = next_map.get(wid)
                                if idx_w is None:
                                    idx_w = len(next_map)
                                    next_map[wid] = idx_w
                                row.append(idx_w)
                            bd_j.append(row)
                        b_by_d[j] = bd_j
                        c_by_d[j - 1] = list(next_map.keys())
                    return c_by_d, b_by_d

                orb_cids = [[local_id[k - 1][(ti, tg)] for ti, _, tg in o] for o in orbs]
                facets_of_id = [set(local_bdry[k - 1][cid]) for cid in range(len(local_keys[k - 1]))]
                init_cid = orb_cids[0][0]
                T_cids = [init_cid]
                T_facets_stack = [set(facets_of_id[init_cid])]
                T_union_stack = [[set(s) for s in ensure_sub_cells(k - 1, init_cid)]]
            else:
                T_cids = None
                T_facets_stack = [set()]
                T_union_stack = None

            orb_used = [False] * len(orbs)
            orb_used[0] = True
            stack = []
            target_euler_bdry = 1 + ((-1) ** (k - 2)) if k >= 2 else 0

            def next_candidates():
                cur_T_facets = T_facets_stack[-1]
                cands = []
                if k >= 2:
                    for j in range(1, len(orbs)):
                        if not orb_used[j]:
                            for j1, cid in enumerate(orb_cids[j]):
                                shared = len(facets_of_id[cid] & cur_T_facets)
                                if shared > 0:
                                    cands.append((-shared, j, j1))
                    cands.sort()
                else:
                    for j in range(1, len(orbs)):
                        if not orb_used[j]:
                            for j1 in range(len(orbs[j])):
                                cands.append((0, j, j1))
                return cands

            cand_list = next_candidates()
            cand_pos = 0
            while len(T) < len(orbs):
                found = False
                cur_T_facets = T_facets_stack[-1]
                while cand_pos < len(cand_list):
                    _, j, j1 = cand_list[cand_pos]
                    cand_pos += 1
                    cand = orbs[j][j1]
                    if k >= 2:
                        cand_cid = orb_cids[j][j1]
                        cur_u = T_union_stack[-1]
                        sc = ensure_sub_cells(k - 1, cand_cid)
                        euler = sum(
                            ((-1) ** d) * (len(cur_u[d]) + len(sc[d] - cur_u[d]))
                            for d in range(k)
                        )
                        if euler != 1:
                            continue
                        c_d, b_d = build_local_subcomplex(k - 1, T_cids + [cand_cid])
                        if not _morse_critical_counts(k - 1, c_d, b_d, fail_on_crit=True):
                            continue
                        TT = T + [cand]
                        TT_cids = T_cids + [cand_cid]
                        S_counts = {}
                        for (_, t_sgn, _), cid in zip(TT, TT_cids):
                            for wid, bs in local_bdry_sgn[cid]:
                                S_counts[wid] = S_counts.get(wid, 0) + t_sgn * bs
                        S_red_ids = [wid for wid, val in S_counts.items() if val != 0]
                        check_pi1 = (len(T) == len(orbs) - 1) and (k >= 4)
                        if not check_pi1:
                            u_bd = [set() for _ in range(k - 1)]
                            for wid in S_red_ids:
                                wsc = ensure_sub_cells(k - 2, wid)
                                for d in range(k - 1):
                                    u_bd[d] |= wsc[d]
                            ok = sum(((-1) ** d) * len(u_bd[d]) for d in range(k - 1)) == target_euler_bdry
                        else:
                            bd_cd, bd_bd = build_local_subcomplex(k - 2, S_red_ids)
                            bd_euler = sum(((-1) ** d) * len(bd_cd[d]) for d in range(k - 1))
                            if bd_euler != target_euler_bdry:
                                ok = False
                            else:
                                crit = _morse_critical_counts(k - 2, bd_cd, bd_bd)
                                ok = True if len(crit[1]) == 0 else _is_cw_1_skeleton_simply_connected(bd_cd, bd_bd)
                    else:
                        TT = T + [cand]
                        ok = is_contractible(k - 1, TT)
                    if ok:
                        T.append(cand)
                        if k >= 2:
                            T_cids.append(cand_cid)
                            T_facets_stack.append(cur_T_facets | facets_of_id[cand_cid])
                            T_union_stack.append([cur_u[d] | sc[d] for d in range(k)])
                        orb_used[j] = True
                        stack.append((j, cand_list, cand_pos))
                        cand_list = next_candidates()
                        cand_pos = 0
                        found = True
                        break
                if not found:
                    if not stack:
                        raise RuntimeError(f"Could not find contractible fundamental domain for cell ({k}, {i})")
                    T.pop()
                    if k >= 2:
                        T_cids.pop()
                        T_facets_stack.pop()
                        T_union_stack.pop()
                    j, cand_list, cand_pos = stack.pop()
                    orb_used[j] = False

        # Cone T to v_sigma recursively
        bdry_temp = [[] for _ in range(k + 1)]
        t_cells = [{} for _ in range(k)]
        cone_cache = {}

        def add_cone_cell(m, stab_m, bdry_m, base_key):
            if m < k:
                for u_idx, u_key in enumerate(bdry_temp[m + 1]):
                    # Compare base_key and u_key under S_sigma
                    if u_key[0] == base_key[0]:
                        u_ginv = inv_key(u_key[1], n, inv_cache)
                        for v in stabs[m - 1][u_key[0]]:
                            g = fast_mul(fast_mul(base_key[1], v), u_ginv)
                            if g in S_sigma:
                                cell_idx = len(stabs[m]) - len(bdry_temp[m + 1]) + u_idx
                                cg, _ = left_coset(m, cell_idx, g)
                                return (cell_idx, 1, cg)
                bdry_temp[m + 1].append(base_key)
            new_idx = len(stabs[m])
            stabs[m].append(set(stab_m))
            rots[m].append(set(stab_m))
            bdry[m].append(bdry_m)
            cg, _ = left_coset(m, new_idx, ident)
            return (new_idx, 1, cg)

        def connect_to_center(dim_e, L_e):
            if dim_e == 0:
                ei, es, eg = L_e[0]
                ck = (0, ei, eg)
                if ck in cone_cache:
                    return cone_cache[ck]
                cg_v, _ = left_coset(0, v_sigma, ident)
                b_new = [(v_sigma, -es, cg_v), (ei, es, eg)]
                eginv = inv_key(eg, n, inv_cache)
                conj_stab = {fast_mul(fast_mul(eg, s), eginv) for s in stabs[0][ei]}
                w = add_cone_cell(1, conj_stab & S_sigma, b_new, (ei, eg))
                cone_cache[ck] = w
                return w

            b_new = list(L_e)
            b_terms = []
            stab_inter = set(S_sigma)
            for ti, ts, tg in L_e:
                for bi, bs, bg in bdry_mult(dim_e, ti, tg):
                    b_terms.append((bi, ts * bs, bg))
                tginv = inv_key(tg, n, inv_cache)
                conj_t = {fast_mul(fast_mul(tg, s), tginv) for s in stabs[dim_e][ti]}
                stab_inter &= conj_t

            bdry_e = _algebraic_reduction(b_terms)
            for xi, xs, xg in bdry_e:
                ck = (dim_e - 1, xi, xg)
                if ck in cone_cache:
                    wi, _, wg = cone_cache[ck]
                else:
                    wi, _, wg = connect_to_center(dim_e - 1, [(xi, 1, xg)])
                    cone_cache[ck] = (wi, 1, wg)
                b_new.append((wi, -xs, wg))

            base_key = (L_e[0][0], L_e[0][2])
            return add_cone_cell(dim_e + 1, stab_inter, b_new, base_key)

        di, ds, dg = connect_to_center(k - 1, T)
        w_out = []
        for o_sgn, o_elt in orb_elms[0]:
            cg, _ = left_coset(k, di, fast_mul(o_elt, dg))
            w_out.append((di, o_sgn * ds, cg))
        return w_out

    # Identify all non-rigid cells in dimensions 1..M
    non_rigid = []
    orig_dims = [len(stabs[d]) for d in range(N + 1)]
    for k in range(1, M + 1):
        for i in range(orig_dims[k]):
            if not is_rigid_cell(k, i):
                non_rigid.append((k, i))

    deleted = set()
    cur_k = None
    for k, i in non_rigid:
        if verbose and k != cur_k:
            print(f"[rigid_facets_subdivision] subdividing dim {k}...", flush=True)
            cur_k = k
        w_sub = subdivide_cell(k, i)
        if k < N:
            for j in range(len(bdry[k + 1])):
                if (k + 1, j) in deleted:
                    continue
                new_b = []
                for bi, bs, bg in bdry[k + 1][j]:
                    if bi == i:
                        for wi, ws, wg in w_sub:
                            cg, sgn_s = left_coset(k, wi, mul_key(bg, wg, n))
                            new_b.append((wi, bs * ws * sgn_s, cg))
                    else:
                        new_b.append((bi, bs, bg))
                bdry[k + 1][j] = new_b
            bdry_mult_cache.clear()
        deleted.add((k, i))

    # Compact out deleted cells and build rigid GComplex
    index_maps = []
    new_levels = []
    for d in range(N + 1):
        imap = {}
        cells_d = []
        for idx in range(len(stabs[d])):
            if (d, idx) in deleted:
                continue
            imap[idx] = len(cells_d)
            if d == 0:
                ifaces, signs, elts = [], [], []
            else:
                ifaces = [index_maps[d - 1][bi] for bi, _, _ in bdry[d][idx]]
                signs = [bs for _, bs, _ in bdry[d][idx]]
                elts = [bg for _, _, bg in bdry[d][idx]]
            stab_list = sorted(stabs[d][idx])
            stab_set = set(stab_list)
            cells_d.append({
                "stab": stab_list,
                "stab_set": stab_set,
                "rot_set": set(rots[d][idx]),
                "ifaces": ifaces,
                "signs": signs,
                "elts": elts,
            })
        index_maps.append(imap)
        new_levels.append(cells_d)

    return GComplex(n, new_levels)
