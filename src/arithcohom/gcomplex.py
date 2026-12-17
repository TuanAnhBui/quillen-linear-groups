"""Pure SageMath/Python equivariant G-complexes, subgroup induction, and cohomology assembly.

Replaces the legacy GAP/HAP pipeline (`loader.gi`, `inducemap.gi`, `cohomology.gi`)
with an in-memory SageMath implementation supporting arbitrary finite-index
subgroups, p-torsion subcomplexes, and quotient complexes.
"""
import gzip
import os
import pickle
import re
from sage.all import ZZ, GF, Matrix


def _open_text(path):
    """Open a plain or gzip-compressed text file."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


class _GapMat:
    """Lightweight matrix wrapper for evaluating GAP preamble expressions (`*`, `^-1`)."""

    def __init__(self, rows):
        self._mat = Matrix(ZZ, rows)

    def __mul__(self, other):
        return _GapMat(self._mat * other._mat)

    def __neg__(self):
        return _GapMat(-self._mat)

    def __pow__(self, exp):
        return _GapMat(self._mat ** int(exp))

    def list(self):
        return [int(x) for x in self._mat.list()]

    def __len__(self):
        return self._mat.nrows()


def _conjugate_group(gens, g):
    """Evaluate GAP `ConjugateGroup(gens, g)` as `[g^-1 * x * g for x in gens]`."""
    ginv = g ** -1
    return [ginv * x * g for x in gens]


def _gap_to_py_expr(expr):
    """Translate GAP record/group/operator syntax into valid Python."""
    py_expr = re.sub(r"\bGroup\s*\(", "(", expr)
    py_expr = re.sub(r"\brec\s*\(", "dict(", py_expr)
    py_expr = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\s*:=", r"\1=", py_expr)
    py_expr = re.sub(r"\btrue\b", "True", py_expr)
    py_expr = re.sub(r"\bfalse\b", "False", py_expr)
    py_expr = py_expr.replace("^", "**")
    return py_expr


def _parse_hap_gcomplex_text(text):
    """Parse a GAP/HAP `HAP_GCOMPLEX_LIST` file into Python dicts and lists.

    Supports `#` comments, `var := ...;` matrix preambles, `ConjugateGroup`,
    and matrix `^-1` / `*` expressions.

    Args:
        text: Raw contents of a HAP `Gcomplex` file.

    Returns:
        Tuple `(invert_elts, raw_levels)` where `invert_elts` is a bool from
        `HAP_GCOMPLEX_SETUP[1]` and `raw_levels` is a list over dimensions `0..D`
        of cell records.
    """
    if "#" in text:
        text = re.sub(r"#.*", "", text)

    setup_m = re.search(r"HAP_GCOMPLEX_SETUP\s*:=\s*\[\s*(true|false)\s*\]", text)
    invert_elts = (setup_m.group(1) == "true") if setup_m else False

    list_idx = text.find("HAP_GCOMPLEX_LIST")
    if list_idx == -1:
        raise ValueError("Missing HAP_GCOMPLEX_LIST in Gcomplex file")

    env = {
        "dict": dict,
        "E": lambda n: 0,
        "ConjugateGroup": _conjugate_group,
        "IdentityMat": lambda k: _GapMat([[1 if r == c else 0 for c in range(k)] for r in range(k)]),
    }
    preamble = text[:list_idx]
    for stmt in preamble.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith("HAP_GCOMPLEX_SETUP"):
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*(.+)$", stmt, re.DOTALL)
        if m:
            var_name, rhs = m.group(1), m.group(2).strip()
            val = eval(_gap_to_py_expr(rhs), {"__builtins__": {}}, env)
            if isinstance(val, list) and val and isinstance(val[0], list):
                val = _GapMat(val)
            env[var_name] = val

    eq_idx = text.find(":=", list_idx)
    body = text[eq_idx + 2:].strip()
    if body.endswith(";"):
        body = body[:-1]

    raw_levels = eval(_gap_to_py_expr(body), {"__builtins__": {}}, env)
    return invert_elts, raw_levels


def mat_to_key(M):
    """Convert a nested-list or Sage integer matrix into a flat tuple key.

    Args:
        M: Square matrix as a nested list or Sage matrix.

    Returns:
        Flat tuple of Python ints in row-major order.
    """
    if isinstance(M, tuple):
        return M
    if hasattr(M, "list"):
        return tuple(int(x) for x in M.list())
    return tuple(int(x) for row in M for x in row)


def mul_key(A, B, n):
    """Multiply two n x n integer matrices stored as flat row-major tuples.

    Args:
        A: Flat n^2-tuple for left matrix.
        B: Flat n^2-tuple for right matrix.
        n: Matrix dimension.

    Returns:
        Flat n^2-tuple for the matrix product A * B.
    """
    out = [0] * (n * n)
    for r in range(n):
        rn = r * n
        for c in range(n):
            s = 0
            for k in range(n):
                s += A[rn + k] * B[k * n + c]
            out[rn + c] = s
    return tuple(out)


def inv_key(A, n, cache=None):
    """Invert an n x n unimodular integer matrix stored as a flat tuple.

    Args:
        A: Flat n^2-tuple for an invertible matrix in GL_n(Z).
        n: Matrix dimension.
        cache: Optional dict caching `A -> A^-1`.

    Returns:
        Flat n^2-tuple for A^-1.
    """
    if cache is not None and A in cache:
        return cache[A]
    inv = mat_to_key(Matrix(ZZ, n, n, A).inverse())
    if cache is not None:
        cache[A] = inv
    return inv


def _gen_group_closure(gens, mat_size):
    """Generate the finite group closure of matrix generators stored as flat tuples.

    Args:
        gens: List of flat n^2-tuples (or nested lists) generating a finite group.
        mat_size: Matrix dimension n.

    Returns:
        Tuple `(elements_list, elements_set)` including the identity matrix.
    """
    ident = tuple(1 if r == c else 0 for r in range(mat_size) for c in range(mat_size))
    seen = {ident}
    elts = [ident]
    q = [ident]
    g_keys = [mat_to_key(g) for g in gens]
    while q:
        cur = q.pop()
        for g in g_keys:
            nxt = mul_key(cur, g, mat_size)
            if nxt not in seen:
                seen.add(nxt)
                elts.append(nxt)
                q.append(nxt)
    return elts, seen


class GComplex:
    """Equivariant G-CW complex with finite stabilizers and cellular boundary maps.

    Attributes:
        mat_size: Matrix dimension n for embedded group elements in GL_n(Z).
        levels: List over dimensions `0..max_dim` of cell lists; each cell is a dict
            with keys `stab`, `stab_set`, `rot_set`, `ifaces` (0-based), `signs`, `elts`.
    """

    def __init__(self, mat_size, levels):
        """Initialize a GComplex.

        Args:
            mat_size: Matrix dimension n of the group elements.
            levels: List of cell-record lists for dimensions `0..max_dim`.
        """
        self.mat_size = mat_size
        self.levels = levels
        self._inv_cache = {}

    def max_dim(self):
        """Return the maximum cell dimension with at least one cell.

        Args:
            None.

        Returns:
            Non-negative integer dimension (or -1 if empty).
        """
        for d in range(len(self.levels) - 1, -1, -1):
            if self.levels[d]:
                return d
        return -1

    def dimension(self, d):
        """Return the number of G-orbits of cells in dimension d.

        Args:
            d: Non-negative cell dimension.

        Returns:
            Integer cell count in dimension d.
        """
        if d < 0 or d >= len(self.levels):
            return 0
        return len(self.levels[d])

    def stabilizer(self, d, idx):
        """Return the stabilizer elements (as flat tuples) of cell (d, idx).

        Args:
            d: Cell dimension.
            idx: 0-based cell index in dimension d.

        Returns:
            List of flat n^2-tuples in the stabilizer of cell (d, idx).
        """
        return self.levels[d][idx]["stab"]

    def boundary(self, d, idx):
        """Return the boundary of cell (d, idx) as `(iface, sign, g_tuple)` triples.

        Args:
            d: Cell dimension (`d >= 1`).
            idx: 0-based cell index in dimension d.

        Returns:
            List of `(0_based_iface, sign, flat_mat_tuple)` tuples.
        """
        cell = self.levels[d][idx]
        return list(zip(cell["ifaces"], cell["signs"], cell["elts"]))

    def orientable_indices(self, d):
        """Return 0-based indices of orientable d-cells (`stab_set == rot_set`).

        Args:
            d: Cell dimension.

        Returns:
            List of 0-based cell indices in dimension `d`.
        """
        if d < 0 or d >= len(self.levels):
            return []
        return [
            idx for idx, c in enumerate(self.levels[d])
            if len(c["stab_set"]) == len(c["rot_set"])
        ]

    def cochain_boundary_dict(self, d, orientable_only=False):
        """Assemble the integral cellular boundary matrix d_{d+1}: C_{d+1} -> C_d.

        Rows correspond to d-cells and columns to (d+1)-cells, matching
        GAP/HAP `Boundary(C, d)` so `H^d = ker_left(M_d) / im_left(M_{d-1})`.

        Args:
            d: Target cochain degree (`0 <= d < max_dim`).
            orientable_only: If True, restrict to orientable cells (`stab_set == rot_set`)
                as required for `Hom_{ZG}(C_*, Z)` on non-rigid G-complexes.

        Returns:
            Tuple `(nrows, ncols, rows_dict)` where `rows_dict` maps
            `row_idx -> {col_idx: int_coeff}` for nonzero entries.
        """
        if not orientable_only:
            nrows = self.dimension(d)
            ncols = self.dimension(d + 1)
            rows = {}
            for col in range(ncols):
                cell = self.levels[d + 1][col]
                acc = {}
                for iface, sgn in zip(cell["ifaces"], cell["signs"]):
                    acc[iface] = acc.get(iface, 0) + sgn
                for row, val in acc.items():
                    if val:
                        rows.setdefault(row, {})[col] = val
            return nrows, ncols, rows

        orient_d = self.orientable_indices(d)
        orient_d1 = self.orientable_indices(d + 1)
        row_map = {orig: i for i, orig in enumerate(orient_d)}
        rows = {}
        for col_idx, orig_col in enumerate(orient_d1):
            cell = self.levels[d + 1][orig_col]
            acc = {}
            for iface, sgn in zip(cell["ifaces"], cell["signs"]):
                r = row_map.get(iface)
                if r is not None:
                    acc[r] = acc.get(r, 0) + sgn
            for r, val in acc.items():
                if val:
                    rows.setdefault(r, {})[col_idx] = val
        return len(orient_d), len(orient_d1), rows

    def cochain_sage_matrix(self, d, ring=ZZ):
        """Return the sparse Sage matrix for the cellular boundary d_{d+1}.

        Args:
            d: Cochain degree.
            ring: Base ring (`ZZ` or `GF(p)`).

        Returns:
            Sparse Sage `Matrix(ring, nrows, ncols)`.
        """
        nrows, ncols, rows = self.cochain_boundary_dict(d)
        entries = {(r, c): v for r, cols in rows.items() for c, v in cols.items()}
        return Matrix(ring, nrows, ncols, entries, sparse=True)

    def induce_subgroup(self, reps, in_subgroup_fn, coset_id_fn=None, return_rep_indices=False):
        """Restrict this G-complex to a finite-index subgroup H <= G.

        Mirrors `InducedMapFromComplexOfFiniteIndexSubgroup` from GAP/HAP:
        partitions right cosets `H \\ G` under the right action of each cell
        stabilizer and constructs the induced H-complex together with the
        canonical projection chain map `H \\ X -> G \\ X`.

        Args:
            reps: List of right coset representatives `[r_0, ..., r_{m-1}]` in GL_n(Z)
                (either nested lists or flat n^2-tuples) such that `G = U_i H r_i`.
            in_subgroup_fn: Callable `fn(g_tuple) -> bool` testing `g in H`.
            coset_id_fn: Optional fast callable `fn(g_tuple) -> int` returning the
                index `i` in `0..m-1` such that `g * reps[i]^-1 in H`.
            return_rep_indices: If True, also return `rep_indices` where
                `rep_indices[d][h_idx]` is the index in `reps` for that H-cell.

        Returns:
            Tuple `(h_complex, induced_map)` (or `(h_complex, induced_map, rep_indices)`
            if `return_rep_indices=True`) where `h_complex` is a `GComplex` for H
            and `induced_map[d]` maps each 0-based H-cell index in dim d to its
            parent G-cell index in `self`.
        """
        n = self.mat_size
        rep_keys = [mat_to_key(r) for r in reps]
        rep_invs = [inv_key(rk, n, self._inv_cache) for rk in rep_keys]
        num_reps = len(rep_keys)

        g2h_cache = {}

        def g2h(g_key):
            res = g2h_cache.get(g_key)
            if res is not None:
                return res
            if coset_id_fn is not None:
                p = coset_id_fn(g_key)
                h_key = mul_key(g_key, rep_invs[p], n)
                g2h_cache[g_key] = (h_key, p)
                return h_key, p
            for p, rinv in enumerate(rep_invs):
                cand = mul_key(g_key, rinv, n)
                if in_subgroup_fn(cand):
                    g2h_cache[g_key] = (cand, p)
                    return cand, p
            raise ValueError("Incomplete coset representative list for subgroup H")

        # Step 1: Orbit tessellation of cosets for every (d, k)
        orbits_by_level = []
        reps_pos = []
        triple_to_pair_prefix = []
        h_levels = []
        induced_map = []

        for d, level in enumerate(self.levels):
            orb_d = []
            rpos_d = []
            prefix_d = [0]
            h_cells_d = []
            imap_d = []

            for k, cell in enumerate(level):
                stab = cell["stab"]
                seen = [False] * num_reps
                cell_orbs = []
                cell_rpos = [None] * num_reps
                for i0 in range(num_reps):
                    if seen[i0]:
                        continue
                    r0 = rep_keys[i0]
                    orb_idx = len(cell_orbs)
                    orb_cosets = []
                    h_stab = []
                    h_stab_set = set()
                    h_rot_set = set()
                    rot_set = cell["rot_set"]
                    for s in stab:
                        r0s = mul_key(r0, s, n)
                        h_elt, j = g2h(r0s)
                        if not seen[j]:
                            seen[j] = True
                            orb_cosets.append(j)
                            # r0 * s = h_elt * reps[j] => reps[j] = h_elt^-1 * r0 * s
                            orb_sgn = 1 if s in rot_set else -1
                            cell_rpos[j] = (orb_idx, inv_key(h_elt, n, self._inv_cache), orb_sgn)
                        if j == i0:
                            if h_elt not in h_stab_set:
                                h_stab_set.add(h_elt)
                                h_stab.append(h_elt)
                            if s in rot_set:
                                h_rot_set.add(h_elt)
                    cell_orbs.append(i0)
                    h_cells_d.append({
                        "stab": h_stab,
                        "stab_set": h_stab_set,
                        "rot_set": h_rot_set,
                        "ifaces": [],
                        "signs": [],
                        "elts": [],
                        "_parent_k": k,
                        "_rep_idx": i0,
                    })
                    imap_d.append(k)
                orb_d.append(cell_orbs)
                rpos_d.append(cell_rpos)
                prefix_d.append(prefix_d[-1] + len(cell_orbs))

            orbits_by_level.append(orb_d)
            reps_pos.append(rpos_d)
            triple_to_pair_prefix.append(prefix_d)
            h_levels.append(h_cells_d)
            induced_map.append(imap_d)

        # Step 2: Construct induced boundary maps for dimensions >= 1
        for d in range(1, len(self.levels)):
            pref_prev = triple_to_pair_prefix[d - 1]
            rpos_prev = reps_pos[d - 1]
            for h_cell in h_levels[d]:
                parent = self.levels[d][h_cell["_parent_k"]]
                rf = rep_keys[h_cell["_rep_idx"]]
                ifaces_h, signs_h, elts_h = [], [], []
                for iface, sgn, g_elt in zip(parent["ifaces"], parent["signs"], parent["elts"]):
                    h_part, p = g2h(mul_key(rf, g_elt, n))
                    orb_idx, orb_elm, orb_sgn = rpos_prev[iface][p]
                    ifaces_h.append(pref_prev[iface] + orb_idx)
                    signs_h.append(sgn * orb_sgn)
                    elts_h.append(mul_key(h_part, orb_elm, n))
                h_cell["ifaces"] = ifaces_h
                h_cell["signs"] = signs_h
                h_cell["elts"] = elts_h

        rep_indices = [
            [h_cell["_rep_idx"] for h_cell in level]
            for level in h_levels
        ]
        for level in h_levels:
            for h_cell in level:
                h_cell.pop("_parent_k", None)
                h_cell.pop("_rep_idx", None)

        h_complex = GComplex(n, h_levels)
        if return_rep_indices:
            return h_complex, induced_map, rep_indices
        return h_complex, induced_map

    def subgroup_inclusion_map(
        self,
        map_sub0,
        rep_idx_sub,
        reps_sub,
        map_mid0,
        rep_idx_mid,
        reps_mid,
        in_mid_fn,
        return_conjugators=False,
    ):
        """Build the cellular map between two subgroups ``H <= M <= G`` induced from ``self``.

        Uses a precomputed coset lookup so it runs in O(cells(H)) time regardless of
        the size of ``H`` or ``M``.

        Args:
            map_sub0: ``induced_map`` returned by ``self.induce_subgroup`` for ``H``.
            rep_idx_sub: ``rep_indices`` for ``H``.
            reps_sub: Right coset representatives for ``H \\ G`` (flat tuples or matrices).
            map_mid0: ``induced_map`` returned by ``self.induce_subgroup`` for ``M``.
            rep_idx_mid: ``rep_indices`` for ``M``.
            reps_mid: Right coset representatives for ``M \\ G``.
            in_mid_fn: Membership predicate ``fn(g_tuple) -> bool`` for ``M``.
            return_conjugators: If True, also return ``conj_keys[d][h_idx] = g_m`` in ``M``
                such that ``H_{h_idx} <= g_m M_{m_idx} g_m^-1``.

        Returns:
            ``map_sub_to_mid`` (or ``(map_sub_to_mid, conj_keys)`` if
            ``return_conjugators=True``).
        """
        n = self.mat_size
        inv_cache = dict(self._inv_cache)
        reps_sub_k = [mat_to_key(r) for r in reps_sub]
        reps_mid_k = [mat_to_key(r) for r in reps_mid]
        reps_mid_inv = [inv_key(rk, n, inv_cache) for rk in reps_mid_k]

        coset_cache = {}

        def mid_coset(g_key):
            res = coset_cache.get(g_key)
            if res is None:
                for j, r_inv in enumerate(reps_mid_inv):
                    g_m = mul_key(g_key, r_inv, n)
                    if in_mid_fn(g_m):
                        res = (j, g_m)
                        coset_cache[g_key] = res
                        break
                if res is None:
                    raise ValueError("Coset lookup failed for intermediate subgroup M")
            return res

        sub_coset_to_mid = [mid_coset(r_sub)[0] for r_sub in reps_sub_k]
        map_sub_to_mid = []
        conj_keys = []

        for d in range(len(self.levels)):
            mid_by_k = {}
            for m_idx, k in enumerate(map_mid0[d]):
                mid_by_k.setdefault(k, []).append(m_idx)

            k_coset_to_mid = {}
            for k, m_list in mid_by_k.items():
                stab = self.levels[d][k]["stab"]
                cmap_k = {}
                for m_idx in m_list:
                    r_m = reps_mid_k[rep_idx_mid[d][m_idx]]
                    for s in stab:
                        r_ms = mul_key(r_m, s, n)
                        j, _ = mid_coset(r_ms)
                        if j not in cmap_k:
                            cmap_k[j] = (m_idx, r_ms)
                k_coset_to_mid[k] = cmap_k

            m_col = []
            c_col = []
            for h_idx, k in enumerate(map_sub0[d]):
                r_idx = rep_idx_sub[d][h_idx]
                j = sub_coset_to_mid[r_idx]
                m_idx, r_ms = k_coset_to_mid[k][j]
                m_col.append(m_idx)
                if return_conjugators:
                    g_m = mul_key(reps_sub_k[r_idx], inv_key(r_ms, n, inv_cache), n)
                    c_col.append(g_m)
            map_sub_to_mid.append(m_col)
            if return_conjugators:
                conj_keys.append(c_col)

        if return_conjugators:
            return map_sub_to_mid, conj_keys
        return map_sub_to_mid

    @staticmethod
    def restrict_map_to_torsion(incl_sub, incl_par, cmap, rep_idx=None, rep_keys=None):
        """Restrict a cellular map (and optional coset reps) to ``p``-torsion subcomplexes.

        Args:
            incl_sub: Inclusion map returned by ``sub_complex.torsion_subcomplex(p)``.
            incl_par: Inclusion map returned by ``par_complex.torsion_subcomplex(p)``.
            cmap: Cellular map ``sub_complex -> par_complex``.
            rep_idx: Optional ``rep_indices[col][full_idx]`` for ``sub_complex``.
            rep_keys: Optional coset representative keys indexed by ``rep_idx``.

        Returns:
            ``t_map`` (or ``(t_map, t_reps)`` if ``rep_idx`` and ``rep_keys`` are given).
        """
        t_map = []
        t_reps = []
        for col in range(len(incl_sub)):
            inv_par = {g_idx: t_idx for t_idx, g_idx in enumerate(incl_par[col])}
            m_col = []
            r_col = []
            for h_full in incl_sub[col]:
                m_col.append(inv_par[cmap[col][h_full]])
                if rep_idx is not None and rep_keys is not None:
                    r_col.append(rep_keys[rep_idx[col][h_full]])
            t_map.append(m_col)
            if rep_idx is not None and rep_keys is not None:
                t_reps.append(r_col)
        if rep_idx is not None and rep_keys is not None:
            return t_map, t_reps
        return t_map

    def induced_map_dict(self, induced_map, d, target_complex, orientable_only=False):
        """Assemble the sparse chain-map matrix `f_d: D_d -> C_d` for `H \\ X -> G \\ X`.

        Matches `cohomology.gi` (`target_dim x source_dim`) so that a target cocycle
        row `v` pulls back via `v * f_d`.

        Args:
            induced_map: Mapping returned by `induce_subgroup`.
            d: Cohomological degree.
            target_complex: Target `GComplex` (G \\ X).
            orientable_only: If True, restrict both complexes to orientable cells.

        Returns:
            Tuple `(nrows, ncols, rows_dict)` with `nrows = target_complex.dimension(d)`
            and `ncols = self.dimension(d)`.
        """
        if not orientable_only:
            nrows = target_complex.dimension(d)
            ncols = self.dimension(d)
            rows = {}
            for col, target_row in enumerate(induced_map[d]):
                rows.setdefault(target_row, {})[col] = 1
            return nrows, ncols, rows

        orient_t = target_complex.orientable_indices(d)
        orient_s = self.orientable_indices(d)
        t_map = {orig: i for i, orig in enumerate(orient_t)}
        rows = {}
        for col_idx, orig_s in enumerate(orient_s):
            tr = t_map.get(induced_map[d][orig_s])
            if tr is not None:
                rows.setdefault(tr, {})[col_idx] = 1
        return len(orient_t), len(orient_s), rows

    def torsion_subcomplex(self, p):
        """Extract the p-torsion subcomplex X_s(p) of cells with ``p | |Stab(e)|``.

        Args:
            p: Prime integer.

        Returns:
            Tuple `(tors_complex, incl_map)` where `incl_map[d]` maps each cell index
            in `tors_complex` to its cell index in `self`.
        """
        t_levels = []
        incl_map = []
        index_maps = []
        for d, level in enumerate(self.levels):
            t_cells = []
            imap = []
            idx_map = {}
            for k, cell in enumerate(level):
                if len(cell["stab"]) % p == 0:
                    idx_map[k] = len(t_cells)
                    t_cells.append({
                        "stab": cell["stab"],
                        "stab_set": cell["stab_set"],
                        "rot_set": cell["rot_set"],
                        "ifaces": [],
                        "signs": [],
                        "elts": [],
                        "_orig_k": k,
                    })
                    imap.append(k)
            t_levels.append(t_cells)
            incl_map.append(imap)
            index_maps.append(idx_map)

        for d in range(1, len(t_levels)):
            prev_map = index_maps[d - 1]
            for t_cell in t_levels[d]:
                orig = self.levels[d][t_cell.pop("_orig_k")]
                for iface, sgn, g_elt in zip(orig["ifaces"], orig["signs"], orig["elts"]):
                    if iface in prev_map:
                        t_cell["ifaces"].append(prev_map[iface])
                        t_cell["signs"].append(sgn)
                        t_cell["elts"].append(g_elt)
        for t_cell in t_levels[0]:
            t_cell.pop("_orig_k", None)

        return GComplex(self.mat_size, t_levels), incl_map

    def quotient_by_torsion(self, p):
        """Extract the relative quotient complex (X, X_s(p)) of cells with p not dividing ``|Stab(e)|``.

        Args:
            p: Prime integer.

        Returns:
            Tuple `(quot_complex, quot_map)` where `quot_map[d]` maps each cell index
            in `self` to its index in `quot_complex` (or `None` if in X_s(p)).
        """
        q_levels = []
        quot_map = []
        for d, level in enumerate(self.levels):
            q_cells = []
            qmap = [None] * len(level)
            for k, cell in enumerate(level):
                if len(cell["stab"]) % p != 0:
                    qmap[k] = len(q_cells)
                    q_cells.append({
                        "stab": cell["stab"],
                        "stab_set": cell["stab_set"],
                        "rot_set": cell["rot_set"],
                        "ifaces": [],
                        "signs": [],
                        "elts": [],
                        "_orig_k": k,
                    })
            q_levels.append(q_cells)
            quot_map.append(qmap)

        for d in range(1, len(q_levels)):
            prev_qmap = quot_map[d - 1]
            for q_cell in q_levels[d]:
                orig = self.levels[d][q_cell.pop("_orig_k")]
                for iface, sgn, g_elt in zip(orig["ifaces"], orig["signs"], orig["elts"]):
                    qi = prev_qmap[iface]
                    if qi is not None:
                        q_cell["ifaces"].append(qi)
                        q_cell["signs"].append(sgn)
                        q_cell["elts"].append(g_elt)
        for q_cell in q_levels[0]:
            q_cell.pop("_orig_k", None)

        return GComplex(self.mat_size, q_levels), quot_map

    def collect_2_torsion_subgroups(self):
        """Collect distinct order-2 elements and Klein four-subgroups from 2-torsion stabilizers.

        Extracts the 2-torsion subcomplex `X_s(2)` and inspects every cell stabilizer
        for involutions (`C_2`) and commuting pairs of distinct involutions (`V_4 = C_2 x C_2`).

        Args:
            None.

        Returns:
            Tuple `(c2_reps, v4_pairs)` where `c2_reps` is a list of distinct order-2
            matrix keys (deduplicated up to stabilizer conjugacy and matrix equality)
            and `v4_pairs` is a list of `(a_key, b_key)` pairs generating distinct
            `C_2 x C_2` subgroups.
        """
        n = self.mat_size
        ident = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
        T, _ = self.torsion_subcomplex(2)

        c2_set = set()
        c2_reps = []
        v4_seen = set()
        v4_pairs = []

        for level in T.levels:
            for cell in level:
                stab = cell["stab"]
                invols = [e for e in stab if e != ident and mul_key(e, e, n) == ident]
                if not invols:
                    continue

                # Deduplicate involutions up to conjugacy inside this stabilizer
                local_reps = []
                for e in invols:
                    conj_found = False
                    for r in local_reps:
                        for s in stab:
                            sinv = inv_key(s, n, self._inv_cache)
                            if mul_key(mul_key(s, e, n), sinv, n) == r:
                                conj_found = True
                                break
                        if conj_found:
                            break
                    if not conj_found:
                        local_reps.append(e)
                        if e not in c2_set:
                            c2_set.add(e)
                            c2_reps.append(e)

                # Collect distinct V_4 = C_2 x C_2 subgroups
                for idx_a in range(len(invols)):
                    a = invols[idx_a]
                    for idx_b in range(idx_a + 1, len(invols)):
                        b = invols[idx_b]
                        ab = mul_key(a, b, n)
                        if ab == mul_key(b, a, n) and ab != ident:
                            grp_key = frozenset((ident, a, b, ab))
                            if grp_key not in v4_seen:
                                v4_seen.add(grp_key)
                                v4_pairs.append((a, b))

        return c2_reps, v4_pairs

    def save(self, path):
        """Serialize this ``GComplex`` to a gzip-compressed pickle file.

        Args:
            path: Output file path (e.g., ``SL3O-2_RFS.pkl.gz``).
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with gzip.open(path, "wb") as fh:
            pickle.dump((self.mat_size, self.levels), fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Load a ``GComplex`` previously saved with :meth:`save`.

        Args:
            path: Path to a ``.pkl.gz`` file created by :meth:`save`.

        Returns:
            Reconstructed ``GComplex`` instance.
        """
        with gzip.open(path, "rb") as fh:
            mat_size, levels = pickle.load(fh)
        return cls(mat_size, levels)


def unembed_quadratic_matrix(mat_key, field, omega=None):
    """Convert a 2m x 2m integer matrix key into an m x m matrix over a quadratic field.

    Reverses the regular-representation embedding with respect to the Z-basis
    ``{1, omega}`` of ``O_K`` (defaulting to ``field.maximal_order().basis()[1]``),
    where ``a + b*omega`` occupies the top row ``[a, b]`` of each 2 x 2 block.

    Args:
        mat_key: Flat ``(2m)^2``-tuple (or nested list) of integers.
        field: Sage quadratic field ``K``.
        omega: Optional second Z-basis generator of ``O_K``.

    Returns:
        Sage ``Matrix(field, m, m)``.
    """
    k = mat_to_key(mat_key)
    n2 = len(k)
    two_m = int(round(n2 ** 0.5))
    if two_m * two_m != n2 or two_m % 2 != 0:
        raise ValueError(f"Expected even-dimensional square matrix key, got length {n2}")
    m = two_m // 2
    if omega is None:
        basis = field.maximal_order().basis()
        omega = basis[1] if len(basis) > 1 else field.gen()
    entries = []
    for r in range(m):
        for c in range(m):
            a_part = k[(2 * r) * two_m + (2 * c)]
            b_part = k[(2 * r) * two_m + (2 * c + 1)]
            entries.append(a_part + b_part * omega)
    return Matrix(field, m, m, entries)


unembed_gaussian_matrix = unembed_quadratic_matrix


def load_hap_gcomplex(path):
    """Load a GAP/HAP `Gcomplex` file (plain or `.gz`) into a `GComplex` object.

    Args:
        path: Path to a HAP `Gcomplex` file (e.g., `SL3ON` or `GL3O-2HAP.gz`).

    Returns:
        `GComplex` instance populated with stabilizers and boundary maps.
    """
    with _open_text(path) as fh:
        text = fh.read()
    invert_elts, raw_levels = _parse_hap_gcomplex_text(text)

    # Detect matrix dimension from first available stabilizer or boundary element
    mat_size = None
    for lvl in raw_levels:
        for rec in lvl:
            if rec["TheMatrixStab"]:
                mat_size = len(rec["TheMatrixStab"][0])
                break
            if rec["BoundaryImage"]["ListElt"]:
                mat_size = len(rec["BoundaryImage"]["ListElt"][0])
                break
        if mat_size is not None:
            break
    if mat_size is None:
        raise ValueError("Could not determine matrix dimension from Gcomplex file")

    inv_cache = {}
    levels = []
    for lvl in raw_levels:
        cells = []
        for rec in lvl:
            stab, stab_set = _gen_group_closure(rec["TheMatrixStab"], mat_size)
            rot_raw = rec.get("TheRotSubgroup", rec["TheMatrixStab"])
            _, rot_set = _gen_group_closure(rot_raw, mat_size)
            bi = rec["BoundaryImage"]
            ifaces = [int(x) - 1 for x in bi["ListIFace"]]
            signs = [int(x) for x in bi["ListSign"]]
            elts = []
            for m in bi["ListElt"]:
                k = mat_to_key(m)
                if invert_elts:
                    k = inv_key(k, mat_size, inv_cache)
                elts.append(k)
            cells.append({
                "stab": stab,
                "stab_set": stab_set,
                "rot_set": rot_set,
                "ifaces": ifaces,
                "signs": signs,
                "elts": elts,
            })
        levels.append(cells)

    return GComplex(mat_size, levels)
