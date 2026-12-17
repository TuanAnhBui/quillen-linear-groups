"""Centralizer intersection Hilbert series for SL_3(R) and GL_3(R) over F_2."""
from sage.all import GF, PolynomialRing, matrix, vector


def _mul_rep(d1, d2):
    """Multiply two graded polynomial-exterior algebra elements over F_2.

    Args:
        d1: Dict mapping `(poly_exps..., ext_mask)` -> mod-2 coeff.
        d2: Dict mapping `(poly_exps..., ext_mask)` -> mod-2 coeff.

    Returns:
        Product dict with nonzero mod-2 coefficients.
    """
    out = {}
    for k1, v1 in d1.items():
        m1 = k1[-1]
        p1 = k1[:-1]
        for k2, v2 in d2.items():
            m2 = k2[-1]
            if not (m1 & m2):
                p2 = k2[:-1]
                k = tuple(a + b for a, b in zip(p1, p2)) + (m1 | m2,)
                out[k] = (out.get(k, 0) + v1 * v2) % 2
    return {k: v for k, v in out.items() if v}


def sl3_centralizer_intersection(max_deg=12):
    """Compute dim_{F_2} H*(GL_2(R); F_2) cap H*(T_3(R); F_2)^{S_3} for deg 0..max_deg
    when R^* ~= C_4 x Z.

    Args:
        max_deg: Maximum cohomological degree to compute.

    Returns:
        List of F_2-dimensions for degrees `0..max_deg`.
    """
    R = PolynomialRing(GF(2), "y1,y2")
    y1, y2 = R.gens()

    def ext_act_123(mask):
        res = {0: 1}
        gens_img = [
            [(0, 1), (1, 1)],  # e1 -> e1+e2
            [(0, 1)],          # e2 -> e1
            [(2, 1), (3, 1)],  # f1 -> f1+f2
            [(2, 1)],          # f2 -> f1
        ]
        for bit in range(4):
            if (mask >> bit) & 1:
                new_res = {}
                for m, c in res.items():
                    for gbit, gc in gens_img[bit]:
                        if not ((m >> gbit) & 1):
                            nm = m | (1 << gbit)
                            new_res[nm] = (new_res.get(nm, 0) + c * gc) % 2
                res = {k: v for k, v in new_res.items() if v}
        return res

    ext_gens = [
        (1, {(0, 0, 0b0001): 1, (0, 0, 0b0010): 1}),
        (1, {(0, 0, 0b0100): 1, (0, 0, 0b1000): 1}),
        (3, {(1, 0, 0b0010): 1, (0, 1, 0b0001): 1}),
        (3, {(1, 0, 0b1000): 1, (0, 1, 0b0100): 1}),
    ]

    dims = []
    for d in range(max_deg + 1):
        basis, idx_map = [], {}
        for k in range(5):
            if d - k < 0 or (d - k) % 2 != 0:
                continue
            pdeg = (d - k) // 2
            for mask in range(16):
                if bin(mask).count("1") != k:
                    continue
                for a in range(pdeg + 1):
                    key = (a, pdeg - a, mask)
                    idx_map[key] = len(basis)
                    basis.append(key)
        dim = len(basis)
        M123 = matrix(GF(2), dim, dim)
        M12 = matrix(GF(2), dim, dim)
        for col, (a, b, mask) in enumerate(basis):
            b0, b1, b2, b3 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1
            nmask = (b1 << 0) | (b0 << 1) | (b3 << 2) | (b2 << 3)
            M12[idx_map[(b, a, nmask)], col] += 1
            M12[col, col] += 1
            poly = (y1 + y2) ** a * y1 ** b
            ext_dict = ext_act_123(mask)
            for (na, nb), pc in poly.dict().items():
                for nmask2, ec in ext_dict.items():
                    if (pc * ec) % 2:
                        M123[idx_map[(na, nb, nmask2)], col] += 1
            M123[col, col] += 1
        inv_S3 = M12.stack(M123).right_kernel()

        gl_vecs = []
        for emask in range(16):
            edeg = sum(ext_gens[bit][0] for bit in range(4) if (emask >> bit) & 1)
            if edeg > d or (d - edeg) % 2 != 0:
                continue
            rem = (d - edeg) // 2
            e_rep = {(0, 0, 0): 1}
            for bit in range(4):
                if (emask >> bit) & 1:
                    e_rep = _mul_rep(e_rep, ext_gens[bit][1])
            for j in range(rem // 2 + 1):
                i_deg = rem - 2 * j
                poly = (y1 + y2) ** i_deg * (y1 * y2) ** j
                full_rep = _mul_rep({(m[0], m[1], 0): int(pc) % 2 for m, pc in poly.dict().items()}, e_rep)
                vec = vector(GF(2), dim)
                for k, v in full_rep.items():
                    vec[idx_map[k]] = v
                gl_vecs.append(vec)
        gl_space = matrix(GF(2), gl_vecs).row_space() if gl_vecs else inv_S3.ambient_space().subspace([])
        dims.append(inv_S3.intersection(gl_space).dimension())
    return dims


def gl3_centralizer_intersection(max_deg=8):
    """Compute dim_{F_2} H*(GL_1(R) x GL_2(R); F_2) cap H*(D_3(R); F_2)^{S_3} for deg 0..max_deg
    when R^* ~= C_4 x Z.

    Args:
        max_deg: Maximum cohomological degree to compute.

    Returns:
        List of F_2-dimensions for degrees `0..max_deg`.
    """
    R = PolynomialRing(GF(2), "y1,y2,y3")
    y1, y2, y3 = R.gens()

    ext_gens = [
        (1, {(0, 0, 0, 1 << 0): 1}),
        (1, {(0, 0, 0, 1 << 3): 1}),
        (1, {(0, 0, 0, 1 << 1): 1, (0, 0, 0, 1 << 2): 1}),
        (1, {(0, 0, 0, 1 << 4): 1, (0, 0, 0, 1 << 5): 1}),
        (3, {(0, 1, 0, 1 << 2): 1, (0, 0, 1, 1 << 1): 1}),
        (3, {(0, 1, 0, 1 << 5): 1, (0, 0, 1, 1 << 4): 1}),
    ]

    def perm_mask(mask, p):
        nm = 0
        for idx in range(3):
            if (mask >> idx) & 1:
                nm |= (1 << p[idx])
            if (mask >> (idx + 3)) & 1:
                nm |= (1 << (p[idx] + 3))
        return nm

    dims = []
    for d in range(max_deg + 1):
        basis, idx_map = [], {}
        for k in range(7):
            if d - k < 0 or (d - k) % 2 != 0:
                continue
            pdeg = (d - k) // 2
            for mask in range(64):
                if bin(mask).count("1") != k:
                    continue
                for a in range(pdeg + 1):
                    for b in range(pdeg - a + 1):
                        key = (a, b, pdeg - a - b, mask)
                        idx_map[key] = len(basis)
                        basis.append(key)
        dim = len(basis)
        M12 = matrix(GF(2), dim, dim)
        M123 = matrix(GF(2), dim, dim)
        for col, (a, b, c, mask) in enumerate(basis):
            M12[idx_map[(b, a, c, perm_mask(mask, (1, 0, 2)))], col] += 1
            M12[col, col] += 1
            M123[idx_map[(c, a, b, perm_mask(mask, (1, 2, 0)))], col] += 1
            M123[col, col] += 1
        inv_S3 = M12.stack(M123).right_kernel()

        gl_vecs = []
        for emask in range(64):
            edeg = sum(ext_gens[bit][0] for bit in range(6) if (emask >> bit) & 1)
            if edeg > d or (d - edeg) % 2 != 0:
                continue
            rem = (d - edeg) // 2
            e_rep = {(0, 0, 0, 0): 1}
            for bit in range(6):
                if (emask >> bit) & 1:
                    e_rep = _mul_rep(e_rep, ext_gens[bit][1])
            for p1 in range(rem + 1):
                rem2 = rem - p1
                for j in range(rem2 // 2 + 1):
                    i_deg = rem2 - 2 * j
                    poly = y1 ** p1 * (y2 + y3) ** i_deg * (y2 * y3) ** j
                    full_rep = _mul_rep({(m[0], m[1], m[2], 0): int(pc) % 2 for m, pc in poly.dict().items()}, e_rep)
                    vec = vector(GF(2), dim)
                    for k, v in full_rep.items():
                        vec[idx_map[k]] = v
                    gl_vecs.append(vec)
        gl_space = matrix(GF(2), gl_vecs).row_space() if gl_vecs else inv_S3.ambient_space().subspace([])
        dims.append(inv_S3.intersection(gl_space).dimension())
    return dims


def t3_s3_invariants_z2_x_z(max_deg=10):
    """Compute ``dim_{F_2} H^n(T_3(R); F_2)^{S_3}`` for ``n = 0..max_deg`` when ``R^* ~= Z/2 x Z``.

    Here ``H^*(R^*; F_2) = F_2[x] tensor Lambda(e)`` with ``deg(x) = deg(e) = 1``.

    Args:
        max_deg: Maximum cohomological degree to compute.

    Returns:
        List of ``F_2``-dimensions for degrees ``0..max_deg``.
    """
    F = GF(2)
    R = PolynomialRing(F, "x1,x2")
    x1, x2 = R.gens()

    def apply_ext(mask, sub1_mask, sub2_mask):
        res = {0: 1}
        subs = [sub1_mask, sub2_mask]
        for bit in range(2):
            if (mask >> bit) & 1:
                new_res = {}
                for m, c in res.items():
                    for gbit in range(2):
                        if (subs[bit] >> gbit) & 1 and not ((m >> gbit) & 1):
                            nm = m | (1 << gbit)
                            new_res[nm] = (new_res.get(nm, 0) + c) % 2
                res = {k: v for k, v in new_res.items() if v}
        return res

    dims = []
    gens = [
        (x2, x1, 0b10, 0b01),
        (x1 + x2, x2, 0b11, 0b10),
    ]
    for d in range(max_deg + 1):
        basis, idx = [], {}
        for k in range(3):
            pdeg = d - k
            if pdeg < 0:
                continue
            for mask in range(4):
                if bin(mask).count("1") != k:
                    continue
                for a in range(pdeg + 1):
                    key = (a, pdeg - a, mask)
                    idx[key] = len(basis)
                    basis.append(key)
        dim = len(basis)
        if dim == 0:
            dims.append(0)
            continue

        rows = []
        for s_x1, s_x2, s_e1, s_e2 in gens:
            for col_i, (a, b, mask) in enumerate(basis):
                row = [F(0)] * dim
                row[col_i] += F(1)
                p_img = (x1 ** a * x2 ** b).subs({x1: s_x1, x2: s_x2})
                e_img = apply_ext(mask, s_e1, s_e2)
                for exp, coeff in p_img.dict().items():
                    if int(coeff) % 2 == 0:
                        continue
                    na, nb = exp[0], exp[1]
                    for nm, ec in e_img.items():
                        if ec % 2:
                            row[idx[(na, nb, nm)]] += F(1)
                rows.append(row)
        dims.append(dim - matrix(F, rows).rank())
    return dims
