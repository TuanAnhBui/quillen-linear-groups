"""Torsion subcomplex extraction and reduction (Rahm / HAP ``ReduceTorsionSubcomplex``).

Reduces the :math:`p`-torsion subcomplex :math:`X_s(p)` of a rigid ``GComplex``
by collapsing terminal facets and fusing bifurcation-free cell pairs whose
stabilizers have isomorphic :math:`p`-primary quotients :math:`G / O_{p'}(G)`.
"""
from sage.all import ZZ, Matrix, libgap
from .gcomplex import GComplex, inv_key, mul_key


def _matrix_group_gap(stab_set, n):
    """Build a GAP matrix group from a set of flat n^2-tuples."""
    mats = [
        [[int(g[r * n + c]) for c in range(n)] for r in range(n)]
        for g in stab_set
    ]
    return libgap.Group(mats)


def _mod_p_quotient_gap(G_gap, p):
    """Return Q_p(G) = G / O_{p'}(G), quotienting by the maximal normal p'-subgroup."""
    if G_gap.Size() == 1:
        return G_gap
    normals = libgap.NormalSubgroups(G_gap)
    best = None
    best_size = 1
    for H in normals:
        sz = int(H.Size())
        if sz > best_size and sz % p != 0:
            best = H
            best_size = sz
    if best is None:
        return G_gap
    hom = libgap.NaturalHomomorphismByNormalSubgroup(G_gap, best)
    return libgap.Image(hom)


def _same_mod_p_type(G1_gap, G2_gap, p, cache=None):
    """Check whether Q_p(G1) and Q_p(G2) are isomorphic."""
    Q1 = _mod_p_quotient_gap(G1_gap, p)
    Q2 = _mod_p_quotient_gap(G2_gap, p)
    s1, s2 = int(Q1.Size()), int(Q2.Size())
    if s1 != s2:
        return False
    if s1 == 1:
        return True
    if s1 < 2000 and s1 not in (512, 1024, 1536):
        return libgap.IdSmallGroup(Q1) == libgap.IdSmallGroup(Q2)
    return libgap.IsomorphismGroups(Q1, Q2) != libgap.fail


def reduce_torsion_subcomplex(gcomplex, p, verbose=False):
    """Extract and reduce the p-torsion subcomplex of a rigid ``GComplex``.

    Implements terminal-facet collapse (``cutOffCells``) and bifurcation-free
    cell fusion (``mergeCells``) following Rahm (2014) and Bui--Rahm--Wendt (2019).

    Args:
        gcomplex: Rigid ``GComplex`` (``stab_set == rot_set`` for all cells).
        p: Prime integer.
        verbose: If ``True``, print reduction steps and cell-count changes.

    Returns:
        Tuple ``(reduced_complex, stats)`` where ``reduced_complex`` is the
        reduced ``GComplex`` and ``stats`` is a dict with ``orig_dims``,
        ``reduced_dims``, ``collapsed``, and ``merged`` counts.
    """
    tors, _ = gcomplex.torsion_subcomplex(p)
    n = tors.mat_size
    N = tors.max_dim()
    orig_dims = [tors.dimension(d) for d in range(N + 1)]

    # Mutable working copy of cells per dimension:
    # each entry is None (removed) or a cell dict.
    levels = [
        [
            {
                "stab": list(c["stab"]),
                "stab_set": set(c["stab_set"]),
                "rot_set": set(c["rot_set"]),
                "ifaces": list(c["ifaces"]),
                "signs": list(c["signs"]),
                "elts": list(c["elts"]),
            }
            for c in tors.levels[d]
        ]
        for d in range(N + 1)
    ]

    gap_cache = {}

    def get_q_info(stab_set):
        key = frozenset(stab_set)
        res = gap_cache.get(key)
        if res is not None:
            return res
        G_gap = _matrix_group_gap(stab_set, n)
        Q_gap = _mod_p_quotient_gap(G_gap, p)
        sz = int(Q_gap.Size())
        if sz < 2000 and sz not in (512, 1024, 1536):
            sig = ("id", tuple(int(x) for x in libgap.IdSmallGroup(Q_gap)))
        else:
            sig = ("grp", Q_gap)
        gap_cache[key] = (G_gap, Q_gap, sig)
        return gap_cache[key]

    def same_q_type(stab_a, stab_b):
        _, Qa, sig_a = get_q_info(stab_a)
        _, Qb, sig_b = get_q_info(stab_b)
        if sig_a[0] == "id" and sig_b[0] == "id":
            return sig_a[1] == sig_b[1]
        if int(Qa.Size()) != int(Qb.Size()):
            return False
        return libgap.IsomorphismGroups(Qa, Qb) != libgap.fail

    collapsed = 0
    merged = 0
    inv_cache = dict(gcomplex._inv_cache)

    changed = True
    while changed:
        changed = False

        # 1. Terminal-facet collapse (top-down from dim N to 1)
        for d in range(N, 0, -1):
            while True:
                # Count incidences of each active (d-1)-cell in active d-cells
                inc = {}
                for c_idx, cell in enumerate(levels[d]):
                    if cell is None:
                        continue
                    for pos, iface in enumerate(cell["ifaces"]):
                        if levels[d - 1][iface] is not None:
                            inc.setdefault(iface, []).append((c_idx, pos))

                did_step = False
                for f_idx, hits in inc.items():
                    if len(hits) != 1:
                        continue
                    c_idx, pos = hits[0]
                    cell = levels[d][c_idx]
                    f_cell = levels[d - 1][f_idx]
                    if cell is None or f_cell is None:
                        continue
                    if same_q_type(cell["stab_set"], f_cell["stab_set"]):
                        levels[d][c_idx] = None
                        levels[d - 1][f_idx] = None
                        collapsed += 1
                        did_step = True
                        changed = True
                        if verbose:
                            print(f"  [collapse] dim {d} cell {c_idx} <-> dim {d-1} facet {f_idx}")
                        break
                if not did_step:
                    break

        # 2. Bifurcation-free pair fusion (dim 1..N)
        for d in range(1, N + 1):
            while True:
                inc = {}
                for c_idx, cell in enumerate(levels[d]):
                    if cell is None:
                        continue
                    for iface in cell["ifaces"]:
                        if levels[d - 1][iface] is not None:
                            inc.setdefault(iface, []).append(c_idx)

                did_merge = False
                for b_idx, hits in inc.items():
                    if len(hits) != 2 or hits[0] == hits[1]:
                        continue
                    c1_idx, c2_idx = hits[0], hits[1]
                    c1, c2 = levels[d][c1_idx], levels[d][c2_idx]
                    b_cell = levels[d - 1][b_idx]
                    if c1 is None or c2 is None or b_cell is None:
                        continue
                    # Require unique shared boundary facet b_idx and degree-2 cells (e.g. edges)
                    if len(c1["ifaces"]) != 2 or len(c2["ifaces"]) != 2:
                        continue
                    common = set(c1["ifaces"]) & set(c2["ifaces"])
                    if common != {b_idx}:
                        continue
                    if not (
                        same_q_type(c1["stab_set"], c2["stab_set"])
                        and same_q_type(c1["stab_set"], b_cell["stab_set"])
                    ):
                        continue

                    # Merge c2 into c1 along b_idx
                    p1_b = c1["ifaces"].index(b_idx)
                    p1_o = 1 - p1_b
                    p2_b = c2["ifaces"].index(b_idx)
                    p2_o = 1 - p2_b

                    g1_b = c1["elts"][p1_b]
                    g2_b = c2["elts"][p2_b]
                    # Adjust c2's other boundary element so shared b_idx aligns and stabilizers match
                    g2_b_inv = inv_key(g2_b, n, inv_cache)
                    x = mul_key(g1_b, g2_b_inv, n)
                    x_inv = inv_key(x, n, inv_cache)
                    U = {mul_key(mul_key(x, s, n), x_inv, n) for s in c2["stab_set"]}
                    V = c1["stab_set"]
                    y_align = None
                    if U == V:
                        y_align = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
                    else:
                        g1_b_inv = inv_key(g1_b, n, inv_cache)
                        X = [mul_key(mul_key(g1_b, s, n), g1_b_inv, n) for s in b_cell["stab_set"]]
                        for cand_y in X:
                            cy_inv = inv_key(cand_y, n, inv_cache)
                            if {mul_key(mul_key(cand_y, u, n), cy_inv, n) for u in U} == V:
                                y_align = cand_y
                                break
                    if y_align is None:
                        continue
                    new_elt2 = mul_key(mul_key(y_align, x, n), c2["elts"][p2_o], n)

                    c1["ifaces"] = [c1["ifaces"][p1_o], c2["ifaces"][p2_o]]
                    c1["signs"] = [c1["signs"][p1_o], -c2["signs"][p2_o] if c1["signs"][p1_b] == c2["signs"][p2_b] else c2["signs"][p2_o]]
                    c1["elts"] = [c1["elts"][p1_o], new_elt2]

                    levels[d][c2_idx] = None
                    levels[d - 1][b_idx] = None
                    merged += 1
                    did_merge = True
                    changed = True
                    if verbose:
                        print(f"  [merge] dim {d} cells ({c1_idx}, {c2_idx}) along facet {b_idx}")
                    break
                if not did_merge:
                    break

    # Compact active cells and re-index boundaries
    idx_maps = [{} for _ in range(N + 1)]
    new_levels = [[] for _ in range(N + 1)]
    for d in range(N + 1):
        for old_i, cell in enumerate(levels[d]):
            if cell is not None:
                idx_maps[d][old_i] = len(new_levels[d])
                new_levels[d].append(cell)

    for d in range(1, N + 1):
        pmap = idx_maps[d - 1]
        for cell in new_levels[d]:
            new_ifaces, new_signs, new_elts = [], [], []
            for iface, sgn, elt in zip(cell["ifaces"], cell["signs"], cell["elts"]):
                if iface in pmap:
                    new_ifaces.append(pmap[iface])
                    new_signs.append(sgn)
                    new_elts.append(elt)
            cell["ifaces"] = new_ifaces
            cell["signs"] = new_signs
            cell["elts"] = new_elts

    red = GComplex(n, new_levels)
    red_dims = [red.dimension(d) for d in range(N + 1)]
    stats = {
        "orig_dims": orig_dims,
        "reduced_dims": red_dims,
        "collapsed": collapsed,
        "merged": merged,
    }
    return red, stats
