#!/usr/bin/env python3
"""Compute dimensions of H*(GL1(R) x GL2(R); F2) cap H*(D3(R); F2)^S3 in degrees 0..8.
Run with: sage -python scripts/sl3_zi2/centralizer_intersection_gl3.py
"""
from sage.all import GF, PolynomialRing, matrix, vector

R = PolynomialRing(GF(2), "y1,y2,y3")
y1, y2, y3 = R.gens()

# D3(R) = (R^*)^3 has H*(D3(R); F2) = F2[y1, y2, y3] \otimes \Lambda(e1, e2, e3, f1, f2, f3)
# where deg(y_i) = 2, deg(e_i) = 1 (from C_4), deg(f_i) = 1 (from Z).
# S3 permutes indices {1, 2, 3}.

# GL1(R) x GL2(R) has H*(GL1(R) x GL2(R); F2) = H*(GL1(R); F2) \otimes H*(GL2(R); F2)
# embedded in H*(D3(R); F2) on coordinate 1 and coordinates {2, 3}.
# H*(GL1(R); F2) = F2[y1] \otimes \Lambda(e1, f1)
# H*(GL2(R); F2) = F2[y2+y3, y2*y3] \otimes \Lambda(e2+e3, f2+f3, y2*e3+y3*e2, y2*f3+y3*f2)

ext_gens = [
    (1, {(0, 0, 0, 1 << 0): 1}),                                   # e1
    (1, {(0, 0, 0, 1 << 3): 1}),                                   # f1
    (1, {(0, 0, 0, 1 << 1): 1, (0, 0, 0, 1 << 2): 1}),             # e2+e3
    (1, {(0, 0, 0, 1 << 4): 1, (0, 0, 0, 1 << 5): 1}),             # f2+f3
    (3, {(0, 1, 0, 1 << 2): 1, (0, 0, 1, 1 << 1): 1}),             # y2*e3+y3*e2
    (3, {(0, 1, 0, 1 << 5): 1, (0, 0, 1, 1 << 4): 1}),             # y2*f3+y3*f2
]

def mul_rep(d1, d2):
    out = {}
    for (a1, b1, c1, m1), v1 in d1.items():
        for (a2, b2, c2, m2), v2 in d2.items():
            if not (m1 & m2):
                k = (a1 + a2, b1 + b2, c1 + c2, m1 | m2)
                out[k] = (out.get(k, 0) + v1 * v2) % 2
    return {k: v for k, v in out.items() if v}

def perm_mask(mask, p):
    # p is a 3-tuple e.g. (1, 0, 2) for (12), (1, 2, 0) for (123)
    nm = 0
    for i in range(3):
        if (mask >> i) & 1:
            nm |= (1 << p[i])
        if (mask >> (i + 3)) & 1:
            nm |= (1 << (p[i] + 3))
    return nm

dims_inter = []
for d in range(9):
    basis = []
    idx_map = {}
    for k in range(7):
        if (d - k) < 0 or (d - k) % 2 != 0:
            continue
        pdeg = (d - k) // 2
        for mask in range(64):
            if bin(mask).count("1") != k:
                continue
            for a in range(pdeg + 1):
                for b in range(pdeg - a + 1):
                    c = pdeg - a - b
                    key = (a, b, c, mask)
                    idx_map[key] = len(basis)
                    basis.append(key)
    dim = len(basis)
    M12 = matrix(GF(2), dim, dim)
    M123 = matrix(GF(2), dim, dim)
    for col, (a, b, c, mask) in enumerate(basis):
        # (12): (a,b,c) -> (b,a,c)
        M12[idx_map[(b, a, c, perm_mask(mask, (1, 0, 2)))], col] += 1
        M12[col, col] += 1
        # (123): y1->y2->y3->y1 => (a,b,c) -> (c,a,b)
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
                e_rep = mul_rep(e_rep, ext_gens[bit][1])
        for p1 in range(rem + 1):
            rem2 = rem - p1
            for j in range(rem2 // 2 + 1):
                i = rem2 - 2 * j
                poly = y1 ** p1 * (y2 + y3) ** i * (y2 * y3) ** j
                full_rep = mul_rep({(mon[0], mon[1], mon[2], 0): int(pc) % 2 for mon, pc in poly.dict().items()}, e_rep)
                vec = vector(GF(2), dim)
                for k, v in full_rep.items():
                    vec[idx_map[k]] = v
                gl_vecs.append(vec)
    gl_space = matrix(GF(2), gl_vecs).row_space() if gl_vecs else inv_S3.ambient_space().subspace([])
    inter = inv_S3.intersection(gl_space)
    dims_inter.append(inter.dimension())
    print(f"deg {d:2d}: dim(D3^S3)={inv_S3.dimension():4d}, dim(GL1xGL2)={gl_space.dimension():4d}, dim(inter)={inter.dimension():3d}")

print("GL3(R) Centralizer Intersection Hilbert coeffs (0..8):", dims_inter)
