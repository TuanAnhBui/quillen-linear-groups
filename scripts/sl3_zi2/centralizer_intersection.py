#!/usr/bin/env python3
"""Compute dimensions of H*(GL2(R); F2) cap H*(T3(R); F2)^S3 in degrees 0..12.
Run with: sage -python scripts/centralizer_intersection.py
"""
from sage.all import GF, PolynomialRing, matrix, vector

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
    (1, {(0, 0, 0b0001): 1, (0, 0, 0b0010): 1}),  # e1+e2
    (1, {(0, 0, 0b0100): 1, (0, 0, 0b1000): 1}),  # f1+f2
    (3, {(1, 0, 0b0010): 1, (0, 1, 0b0001): 1}),  # y1*e2+y2*e1
    (3, {(1, 0, 0b1000): 1, (0, 1, 0b0100): 1}),  # y1*f2+y2*f1
]

def mul_rep(d1, d2):
    out = {}
    for (a1, b1, m1), c1v in d1.items():
        for (a2, b2, m2), c2v in d2.items():
            if not (m1 & m2):
                k = (a1 + a2, b1 + b2, m1 | m2)
                out[k] = (out.get(k, 0) + c1v * c2v) % 2
    return {k: v for k, v in out.items() if v}

dims_inter = []
for d in range(13):
    basis = []
    idx_map = {}
    for k in range(5):
        if (d - k) < 0 or (d - k) % 2 != 0:
            continue
        pdeg = (d - k) // 2
        for mask in range(16):
            if bin(mask).count("1") != k:
                continue
            for a in range(pdeg + 1):
                b = pdeg - a
                key = (a, b, mask)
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
        for mon, pc in poly.dict().items():
            na, nb = mon
            for nmask, ec in ext_dict.items():
                if (pc * ec) % 2:
                    M123[idx_map[(na, nb, nmask)], col] += 1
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
                e_rep = mul_rep(e_rep, ext_gens[bit][1])
        for j in range(rem // 2 + 1):
            i = rem - 2 * j
            poly = (y1 + y2) ** i * (y1 * y2) ** j
            full_rep = mul_rep({(mon[0], mon[1], 0): int(pc) % 2 for mon, pc in poly.dict().items()}, e_rep)
            vec = vector(GF(2), dim)
            for k, v in full_rep.items():
                vec[idx_map[k]] = v
            gl_vecs.append(vec)
    gl_space = matrix(GF(2), gl_vecs).row_space() if gl_vecs else inv_S3.ambient_space().subspace([])
    inter = inv_S3.intersection(gl_space)
    dims_inter.append(inter.dimension())
    print(f"deg {d:2d}: dim(T3^S3)={inv_S3.dimension():3d}, dim(GL2)={gl_space.dimension():3d}, dim(GL2 cap T3^S3)={inter.dimension():3d}")

print("Intersection Hilbert coeffs (0..12):", dims_inter)
