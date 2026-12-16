#!/usr/bin/env python3
"""Check H^0(C^*_free) for GL3(R)/C4 at s=4 using SL3O-1F rational complex and T4_on_H4."""
from sage.all import QuadraticField, matrix, vector, QQ, GF, GL
from sage.misc.sage_eval import sage_eval

K = QuadraticField(-1, "i")
i = K.gen()
F2 = GF(2)

def mod_1pi(M):
    return matrix(F2, 3, 3, [F2(int(x[0] + x[1])) for x in M.list()])

txt = open("./tmp/sl3o1f_full.py").read()
setup = sage_eval(txt.split("setup = ")[1].split("\ncells = ")[0])
cells = sage_eval(txt.split("cells = ")[1], locals={"i": i})
by_dim = {d: [c for c in cells if c["dim"] == d] for d in range(7)}

def gen_group(gens):
    I = matrix(K, 3, 3, 1)
    grp = {tuple(I.list()): I}
    queue = [I]
    gs = [matrix(K, g) for g in gens]
    while queue:
        cur = queue.pop()
        for g in gs:
            nxt = cur * g
            k = tuple(nxt.list())
            if k not in grp:
                grp[k] = nxt
                queue.append(nxt)
    return grp

stabs = {(d, c["idx"]): gen_group(c["stab"]) for d in range(7) for c in by_dim[d]}
rots = {(d, c["idx"]): gen_group(c["rot"]) for d in range(7) for c in by_dim[d]}

# Compute Gamma0 rational complex (1 coset)
g0_basis = {d: [] for d in range(7)}
for d in range(7):
    for c in by_dim[d]:
        S = stabs[(d, c["idx"])]
        R = rots[(d, c["idx"])]
        if all(sk in R for sk in S):
            g0_basis[d].append(c["idx"])
print("Gamma0 rational cell counts:", [len(g0_basis[d]) for d in range(7)])

# Boundary matrices for Gamma0
g0_bd = {}
for d in range(1, 7):
    M = matrix(QQ, len(g0_basis[d-1]), len(g0_basis[d]))
    idx_map = {cidx: r for r, cidx in enumerate(g0_basis[d-1])}
    for col, cidx in enumerate(g0_basis[d]):
        c = by_dim[d][cidx - 1]
        for iface, sgn in zip(c["ifaces"], c["signs"]):
            if iface in idx_map:
                M[idx_map[iface], col] += sgn
    g0_bd[d] = M
ranks = {0: 0, 7: 0}
for d in range(1, 7):
    ranks[d] = g0_bd[d].rank()
print("Gamma0 Betti:", [len(g0_basis[d]) - ranks[d] - ranks[d+1] for d in range(7)])

# Build Gamma2 rational complex (same as compute_gl3_r0.py)
G_F2 = GL(3, F2)
B_F2 = [g.matrix() for g in G_F2 if g.matrix()[1,0]==0 and g.matrix()[2,0]==0 and g.matrix()[2,1]==0]
cosets = []
coset_reps_f2 = {}
for g in G_F2:
    m = g.matrix()
    canon = tuple(sorted(tuple((b * m).list()) for b in B_F2)[0])
    if canon not in coset_reps_f2:
        coset_reps_f2[canon] = len(cosets)
        cosets.append(canon)
def right_coset_id(M_F2):
    return coset_reps_f2[tuple(sorted(tuple((b * M_F2).list()) for b in B_F2)[0])]

g2_basis = {d: [] for d in range(7)}
g2_map = {d: {} for d in range(7)}
for d in range(7):
    for c in by_dim[d]:
        S = stabs[(d, c["idx"])]
        R = rots[(d, c["idx"])]
        seen = set()
        for x in range(21):
            if x in seen: continue
            m_x = matrix(F2, 3, 3, cosets[x])
            orb = {}
            orient_ok = True
            for sk, s in S.items():
                y = right_coset_id(m_x * mod_1pi(s))
                sgn = 1 if sk in R else -1
                if y in orb:
                    if orb[y] != sgn: orient_ok = False
                else:
                    orb[y] = sgn
            seen.update(orb.keys())
            if orient_ok:
                bidx = len(g2_basis[d])
                g2_basis[d].append((c["idx"], x))
                for y, sgn in orb.items():
                    g2_map[d][(c["idx"], y)] = (bidx, sgn)

# Transfer map tr: H_4(Gamma0; Q) -> H_4(Gamma2; Q) (dual of res: H^4(Gamma0) -> H^4(Gamma2))!
# In rational homology, tr(c_0) = sum_{x in Gamma2 \ Gamma0} [x * c_0]!
g2_bd = {}
for d in range(1, 7):
    M = matrix(QQ, len(g2_basis[d-1]), len(g2_basis[d]))
    for col, (cidx, x) in enumerate(g2_basis[d]):
        c = by_dim[d][cidx - 1]
        m_x = matrix(F2, 3, 3, cosets[x])
        for iface, sgn, elt_raw in zip(c["ifaces"], c["signs"], c["elts"]):
            g = matrix(K, elt_raw)
            if setup: g = g.inverse()
            y = right_coset_id(m_x * mod_1pi(g))
            if (iface, y) in g2_map[d-1]:
                row, osgn = g2_map[d-1][(iface, y)]
                M[row, col] += sgn * osgn
    g2_bd[d] = M

# Basis of H_4(Gamma0; Q) (1-dim)
ker0 = g0_bd[4].right_kernel()
im0 = g0_bd[5].column_space()
h0_vec = [b for b in ker0.basis() if b not in im0][0]
# Lift to Gamma2:
tr_vec = [QQ(0)] * len(g2_basis[4])
for i0, coeff in enumerate(h0_vec):
    if coeff == 0: continue
    cidx = g0_basis[4][i0]
    for x in range(21):
        if (cidx, x) in g2_map[4]:
            bidx, sgn = g2_map[4][(cidx, x)]
            tr_vec[bidx] += coeff * sgn
from sage.all import vector
tr_v = vector(QQ, tr_vec)
print("Transfer tr(H_4(Gamma0)) in ker(d4)?", (g2_bd[4] * tr_v).is_zero())

# Express tr_v in H_4(Gamma2; Q) basis:
ker2 = g2_bd[4].right_kernel()
im2 = g2_bd[5].column_space()
H4_basis = []
cur_sp = im2
for b in ker2.basis():
    if b not in cur_sp:
        H4_basis.append(b)
        cur_sp = cur_sp + ker2.ambient_module().subspace([b])
M_full = matrix(QQ, list(im2.basis()) + H4_basis).transpose()
coords = M_full.solve_right(tr_v)[im2.dimension():]
print("tr(gen) in H_4(Gamma2; Q) =", coords)
T4_on_H4 = matrix(QQ, [[-2,-1,0,0,0],[3,1,0,0,0],[0,0,0,0,1],[QQ(1)/4,QQ(1)/8,1,0,0],[QQ(1)/8,0,0,1,0]])
print("tau_*(tr(gen)) =", T4_on_H4 * coords)
print("Equal?", coords == T4_on_H4 * coords)
