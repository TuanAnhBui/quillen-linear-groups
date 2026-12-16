#!/usr/bin/env python3
"""Compute tau^* on H^4(Gamma2 \ X; Q) = Q^5 and exact r_0 = dim H^4(Gamma2; Q)^{C_3}
using the 90-cell rational complex from SL3O-1F and Ash's well-rounded retraction.
Run with: sage -python scripts/sl3_zi2/compute_gl3_r0.py
"""
from sage.all import QuadraticField, matrix, vector, QQ, ZZ, GF, GL, pari
from sage.misc.sage_eval import sage_eval
import itertools, time

t_start = time.time()
K = QuadraticField(-1, "i")
i = K.gen()
F2 = GF(2)

def mod_1pi(M):
    return matrix(F2, 3, 3, [F2(int(x[0] + x[1])) for x in M.list()])

def herm_to_real6(F):
    basis = [
        vector(K, [1,0,0]), vector(K, [i,0,0]),
        vector(K, [0,1,0]), vector(K, [0,i,0]),
        vector(K, [0,0,1]), vector(K, [0,0,i]),
    ]
    M = matrix(QQ, 6, 6)
    for r in range(6):
        for c in range(6):
            val = sum(basis[r][a] * F[a,b] * basis[c][b].conjugate() for a in range(3) for b in range(3))
            M[r, c] = (val + val.conjugate()) / 2
    return M

def min_vectors(F):
    M = herm_to_real6(F)
    den = M.denominator()
    Mint = (M * den).change_ring(ZZ)
    res = pari.qfminim(Mint, None, None, 2)
    vecs_raw = res[2]
    vecs = []
    for col in range(vecs_raw.ncols()):
        v6 = [ZZ(vecs_raw[r, col]) for r in range(6)]
        v = vector(K, [v6[0]+i*v6[1], v6[2]+i*v6[3], v6[4]+i*v6[5]])
        vecs.append(v)
    return vecs[0] * F * vecs[0].conjugate(), vecs

def canon_v(v):
    for c in v:
        if c != 0:
            for u in [1, -1, i, -i]:
                cu = c * u
                if cu[0] > 0 and cu[1] >= 0:
                    return tuple(v * u)
    return tuple(v)

txt = open("./tmp/sl3o1f_full.py").read()
setup = sage_eval(txt.split("setup = ")[1].split("\ncells = ")[0])
cells = sage_eval(txt.split("cells = ")[1], locals={"i": i})
by_dim = {d: [c for c in cells if c["dim"] == d] for d in range(7)}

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
    canon = tuple(sorted(tuple((b * M_F2).list()) for b in B_F2)[0])
    return coset_reps_f2[canon]

E_gens = []
for r in range(3):
    for c in range(3):
        if r != c:
            E = matrix(K, 3, 3, 1)
            E[r, c] = 1
            E_gens.append(E)
rep_mats = {right_coset_id(matrix(F2, 3, 3, 1)): matrix(K, 3, 3, 1)}
q_bfs = [matrix(K, 3, 3, 1)]
while len(rep_mats) < 21:
    cur = q_bfs.pop(0)
    for E in E_gens:
        nxt = cur * E
        cid = right_coset_id(mod_1pi(nxt))
        if cid not in rep_mats:
            rep_mats[cid] = nxt
            q_bfs.append(nxt)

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

stabs = {}
rots = {}
for d in range(7):
    for c in by_dim[d]:
        stabs[(d, c["idx"])] = gen_group(c["stab"])
        rots[(d, c["idx"])] = gen_group(c["rot"])

# Fast pure-Python Z[i] 3x3 matrix 18-tuple arithmetic + caching
def to_t18(M):
    return tuple(v for x in M.list() for v in (int(x[0]), int(x[1])))

def mul_t18(A, B):
    # A, B are 18-tuples: (a00, b00, a01, b01, ..., a22, b22)
    out = [0] * 18
    for r in range(3):
        r6 = r * 6
        for c in range(3):
            c2 = c * 2
            ra = rb = 0
            for k in range(3):
                a = A[r6 + k*2]; b = A[r6 + k*2 + 1]
                x = B[k*6 + c2]; y = B[k*6 + c2 + 1]
                ra += a*x - b*y
                rb += a*y + b*x
            out[r6 + c2] = ra
            out[r6 + c2 + 1] = rb
    return tuple(out)

stabs_t18 = {}
for (d, idx), S in stabs.items():
    R = rots[(d, idx)]
    stabs_t18[(d, idx)] = [(to_t18(s), 1 if sk in R else -1) for sk, s in S.items()]

canon_cache = {}
def canon_cell_t18(d, idx, M18):
    key = (d, idx, M18)
    res = canon_cache.get(key)
    if res is not None:
        return res
    best_k = None
    best_sgn = 1
    for s18, sgn in stabs_t18[(d, idx)]:
        ms = mul_t18(M18, s18)
        if best_k is None or ms < best_k:
            best_k = ms
            best_sgn = sgn
    res = ((d, idx, best_k), best_k, best_sgn)
    canon_cache[key] = res
    return res

def canon_cell(d, idx, M):
    ck, k18, sgn = canon_cell_t18(d, idx, to_t18(M))
    best_M = matrix(K, 3, 3, [k18[j*2] + i*k18[j*2+1] for j in range(9)])
    return ck, best_M, sgn

# Build rational cell complex for Gamma2 \ X (and all_basis/all_map for all Gamma2-orbits in X)
cell_basis = {d: [] for d in range(7)}
cell_map = {d: {} for d in range(7)}
all_basis = {d: [] for d in range(7)}
all_map = {d: {} for d in range(7)}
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
            oidx = len(all_basis[d])
            all_basis[d].append((c["idx"], x))
            for y in orb:
                all_map[d][(c["idx"], y)] = oidx
            if orient_ok:
                bidx = len(cell_basis[d])
                cell_basis[d].append((c["idx"], x))
                for y, sgn in orb.items():
                    cell_map[d][(c["idx"], y)] = (bidx, sgn)

# Precompute boundary elements as 18-tuples
bd_elts_t18 = {}
for d in range(1, 7):
    for c in by_dim[d]:
        lst = []
        for iface, sgn, elt_raw in zip(c["ifaces"], c["signs"], c["elts"]):
            g = matrix(K, elt_raw)
            if setup: g = g.inverse()
            lst.append((iface, sgn, to_t18(g)))
        bd_elts_t18[(d, c["idx"])] = lst

def boundary_X_t18(d, idx, M18):
    out = {}
    for iface, sgn, g18 in bd_elts_t18[(d, idx)]:
        ck, cM18, csgn = canon_cell_t18(d - 1, iface, mul_t18(M18, g18))
        if ck in out:
            out[ck] = (out[ck][0] + sgn * csgn, out[ck][1])
        else:
            out[ck] = (sgn * csgn, cM18)
    return {k: v for k, v in out.items() if v[0] != 0}

def boundary_X(d, idx, M):
    M18 = M if isinstance(M, tuple) else to_t18(M)
    bd18 = boundary_X_t18(d, idx, M18)
    return {k: (v[0], matrix(K, 3, 3, [v[1][j*2] + i*v[1][j*2+1] for j in range(9)])) for k, v in bd18.items()}

# Coboundary in X: all d-cells whose boundary contains (d-1, idx, M)
cobd_lookup = {}
for d in range(1, 7):
    for c in by_dim[d]:
        for iface, sgn, elt_raw in zip(c["ifaces"], c["signs"], c["elts"]):
            g = matrix(K, elt_raw)
            if setup: g = g.inverse()
            cobd_lookup.setdefault((d - 1, iface), []).append((c["idx"], to_t18(g.inverse())))

def coboundary_cells_X(d_minus_1, idx, M):
    M18 = M if isinstance(M, tuple) else to_t18(M)
    out = {}
    for cidx, ginv18 in cobd_lookup[(d_minus_1, idx)]:
        for s18, _ in stabs_t18[(d_minus_1, idx)]:
            ck, cM18, _ = canon_cell_t18(d_minus_1 + 1, cidx, mul_t18(mul_t18(M18, s18), ginv18))
            out[ck] = cM18
    return out

# Match P * F_x * P^* -> (d, idx, g) -> vertex 0-cell in X
P = matrix(K, [[0, 1, 0], [0, 0, 1], [1+i, 0, 0]])
P_inv = P.inverse()
F0 = matrix(K, by_dim[0][0]["form"])

def alpha(g):
    return P * g * P_inv

def match_form_to_sl3o1f(F_wr):
    _, vsP = min_vectors(F_wr)
    setP = sorted(set(canon_v(v) for v in vsP))
    U_P = None
    for a, b, c_v in itertools.combinations(setP, 3):
        M = matrix(K, [a, b, c_v])
        if M.det() in [1, -1, i, -i]:
            U_P = M
            break
    units = [1, -1, i, -i]
    for c in cells:
        if len(c["minvecs"]) != len(setP): continue
        setC = set(canon_v(vector(K, v)) for v in c["minvecs"])
        listC = list(setC)
        for a, b, cv in itertools.permutations(listC, 3):
            M_C = matrix(K, [a, b, cv])
            if M_C.det() not in units: continue
            for u2 in units:
                for u3 in units:
                    M_C2 = matrix(K, [a, vector(K, b)*u2, vector(K, cv)*u3])
                    g = U_P.inverse() * M_C2
                    if g.det() == -1: g = -g
                    elif g.det() in [i, -i]: continue
                    img = set(canon_v(vector(K, v) * g) for v in setP)
                    if img == setC:
                        return c["dim"], c["idx"], g
    return None

def get_a_vertex(d, idx, M):
    cur_d, cur_idx, cur_M = d, idx, M
    while cur_d > 0:
        c = by_dim[cur_d][cur_idx - 1]
        g = matrix(K, c["elts"][0])
        if setup: g = g.inverse()
        cur_d -= 1
        cur_idx = c["ifaces"][0]
        cur_M = cur_M * g
    return cur_idx, cur_M

# Helper: act by alpha(h) on a chain {ck: (coeff, M)} -> {ck2: (coeff2, M2)}
def apply_mat_to_chain(A, chain):
    out = {}
    for ck, (coeff, M) in chain.items():
        d, idx, _ = ck
        ck2, M2, sgn2 = canon_cell(d, idx, A * M)
        val = coeff * sgn2
        if ck2 in out:
            out[ck2] = (out[ck2][0] + val, out[ck2][1])
        else:
            out[ck2] = (val, M2)
    return {k: v for k, v in out.items() if v[0] != 0}

def average_over_stab(d_cell, idx_cell, M_cell, chain):
    # Average chain over alpha(S_{d_cell, idx_cell} \cap M_cell^-1 Gamma2 M_cell)?
    # Wait: the stabilizer of (d_cell, idx_cell, M_cell) in Gamma2 is Gamma2 \cap (M_cell * S * M_cell^-1)
    S = stabs[(d_cell, idx_cell)]
    R = rots[(d_cell, idx_cell)]
    H_elts = []
    for sk, s in S.items():
        g = M_cell * s * M_cell.inverse()
        # check if g in Gamma2:
        g_f2 = mod_1pi(g)
        if g_f2[1,0]==0 and g_f2[2,0]==0 and g_f2[2,1]==0:
            sgn = 1 if sk in R else -1
            H_elts.append((alpha(g), sgn))
    out = {}
    fac = QQ(1) / len(H_elts)
    for A, sgn in H_elts:
        c2 = apply_mat_to_chain(A, chain)
        for ck, (v, M) in c2.items():
            if ck in out:
                out[ck] = (out[ck][0] + fac * sgn * v, out[ck][1])
            else:
                out[ck] = (fac * sgn * v, M)
    return {k: v for k, v in out.items() if v[0] != 0}

# Step 1: tau_0 on the 3 rational 0-cells
tau_imgs = {d: {} for d in range(5)}
for bidx, (cidx, x) in enumerate(cell_basis[0]):
    gx = rep_mats[x]
    PFx = P * gx * F0 * gx.conjugate_transpose() * P_inv
    # Wait: PFx = P * F_x * P^*!
    PFx = P * gx * F0 * gx.conjugate_transpose() * P.conjugate_transpose()
    d_m, idx_m, g_m = match_form_to_sl3o1f(PFx)
    v_idx, v_M = get_a_vertex(d_m, idx_m, g_m)
    ck, cM, csgn = canon_cell(0, v_idx, v_M)
    tau_imgs[0][bidx] = average_over_stab(0, cidx, gx, {ck: (QQ(csgn), cM)})
print("tau_0 computed on 3 0-cells in", round(time.time()-t_start, 2), "s")

# Map any cell (d, idx, M) in X to tau_d(d, idx, M) via Gamma2-equivariance:
# M = g2 * rep_mats[x] * s (for some g2 in Gamma2, x in coset, s in S)
def eval_tau_on_X(d, idx, M):
    x = right_coset_id(mod_1pi(M))
    oidx = all_map[d][(idx, x)]
    base_cidx, base_x = all_basis[d][oidx]
    assert base_cidx == idx
    S = stabs[(d, idx)]
    R = rots[(d, idx)]
    for sk, s in S.items():
        if right_coset_id(mod_1pi(M * s.inverse())) == base_x:
            sgn_s = 1 if sk in R else -1
            g2 = M * s.inverse() * rep_mats[base_x].inverse()
            return apply_mat_to_chain(alpha(g2), {k: (sgn_s * v, m) for k, (v, m) in tau_imgs[d][oidx].items()})
    raise RuntimeError("Coset match failed!")

def boundary_of_chain(d, chain):
    out = {}
    for ck, (coeff, M) in chain.items():
        _, idx, _ = ck
        bd = boundary_X(d, idx, M)
        for bk, (bcoeff, bM) in bd.items():
            if bk in out:
                out[bk] = (out[bk][0] + coeff * bcoeff, out[bk][1])
            else:
                out[bk] = (coeff * bcoeff, bM)
    return {k: v for k, v in out.items() if v[0] != 0}

# Step 2: Build tau_1, tau_2, tau_3, tau_4 by local ball BFS in X!
for d in range(1, 5):
    t_d = time.time()
    for bidx, (cidx, x) in enumerate(all_basis[d]):
        gx = rep_mats[x]
        # Compute z = tau_{d-1}(boundary(cidx, gx))
        bd = boundary_X(d, cidx, gx)
        z = {}
        for bk, (bcoeff, bM) in bd.items():
            _, b_idx, _ = bk
            t_b = eval_tau_on_X(d - 1, b_idx, bM)
            for tk, (tcoeff, tM) in t_b.items():
                if tk in z:
                    z[tk] = (z[tk][0] + bcoeff * tcoeff, z[tk][1])
                else:
                    z[tk] = (bcoeff * tcoeff, tM)
        z = {k: v for k, v in z.items() if v[0] != 0}
        if not z:
            tau_imgs[d][bidx] = {}
            continue
        # Local ball expansion in X around supp(z):
        # Collect d-cells incident to supp(z), then expand by 1-hop if needed
        d_cells = {}
        for zk, (_, zM) in z.items():
            d_cells.update(coboundary_cells_X(d - 1, zk[1], zM))
        for radius in range(4):
            # Build matrix A: rows = (d-1)-cells in bd(d_cells) U supp(z), cols = d_cells
            d_list = list(d_cells.items())
            row_idx = {zk: r for r, zk in enumerate(z.keys())}
            row_M = {zk: to_t18(zM) for zk, (_, zM) in z.items()}
            bds = []
            for ck, cM18 in d_list:
                bd_c = boundary_X_t18(d, ck[1], cM18)
                bds.append(bd_c)
                for bk, (_, bM18) in bd_c.items():
                    if bk not in row_idx:
                        row_idx[bk] = len(row_idx)
                        row_M[bk] = bM18
            # Fast sparse unit-pivot solver for A * x = rhs over QQ!
            # Convert A (rows x cols) to sparse dict of rows:
            rows_dict = [{} for _ in range(len(row_idx))]
            for col, bd_c in enumerate(bds):
                for bk, (bcoeff, _) in bd_c.items():
                    if bcoeff != 0:
                        rows_dict[row_idx[bk]][col] = QQ(bcoeff)
            rhs_vec = [QQ(0)] * len(row_idx)
            for zk, (zcoeff, _) in z.items():
                rhs_vec[row_idx[zk]] = QQ(zcoeff)
            # Greedy unit-pivot / Markowitz elimination on rows_dict * x = rhs_vec
            ncols = len(d_list)
            col_to_rows = [set() for _ in range(ncols)]
            for r_i, rd in enumerate(rows_dict):
                for c_j in rd:
                    col_to_rows[c_j].add(r_i)
            pivots = [] # (r_i, c_j, piv_val, rd_copy)
            used_rows = set()
            used_cols = set()
            # Priority: rows with len 1, then unit entries in short rows
            import heapq
            heap = [(len(rd), r_i) for r_i, rd in enumerate(rows_dict) if rd]
            heapq.heapify(heap)
            inconsistent = False
            while heap:
                l_est, r_i = heapq.heappop(heap)
                if r_i in used_rows: continue
                rd = rows_dict[r_i]
                if not rd:
                    if rhs_vec[r_i] != 0:
                        inconsistent = True
                        break
                    used_rows.add(r_i)
                    continue
                if len(rd) != l_est:
                    heapq.heappush(heap, (len(rd), r_i))
                    continue
                # Pick pivot col with smallest col_to_rows degree (prefer +-1)
                c_j = min(rd.keys(), key=lambda c: (0 if abs(rd[c]) == 1 else 1, len(col_to_rows[c])))
                piv_val = rd[c_j]
                used_rows.add(r_i)
                used_cols.add(c_j)
                pivots.append((r_i, c_j, piv_val, dict(rd), rhs_vec[r_i]))
                # Eliminate c_j from all other active rows
                for r2 in list(col_to_rows[c_j]):
                    if r2 == r_i or r2 in used_rows: continue
                    rd2 = rows_dict[r2]
                    fac = rd2.pop(c_j) / piv_val
                    col_to_rows[c_j].discard(r2)
                    rhs_vec[r2] -= fac * rhs_vec[r_i]
                    for ck2, cv2 in rd.items():
                        if ck2 == c_j: continue
                        nv = rd2.get(ck2, QQ(0)) - fac * cv2
                        if nv == 0:
                            if ck2 in rd2:
                                del rd2[ck2]
                                col_to_rows[ck2].discard(r2)
                        else:
                            rd2[ck2] = nv
                            col_to_rows[ck2].add(r2)
                    if rd2:
                        heapq.heappush(heap, (len(rd2), r2))
                    elif rhs_vec[r2] != 0:
                        inconsistent = True
                        break
                if inconsistent: break
            if not inconsistent:
                # Check any remaining zero rows
                for r_i, rd in enumerate(rows_dict):
                    if not rd and rhs_vec[r_i] != 0:
                        inconsistent = True
                        break
            if not inconsistent:
                sol_vec = [QQ(0)] * ncols
                for r_i, c_j, piv_val, rd_saved, r_rhs in reversed(pivots):
                    s_val = r_rhs
                    for ck2, cv2 in rd_saved.items():
                        if ck2 != c_j:
                            s_val -= cv2 * sol_vec[ck2]
                    sol_vec[c_j] = s_val / piv_val
                def t18_to_mat(t):
                    return matrix(K, 3, 3, [t[j*2] + i*t[j*2+1] for j in range(9)])
                raw_chain = {d_list[col][0]: (sol_vec[col], t18_to_mat(d_list[col][1])) for col in range(ncols) if sol_vec[col] != 0}
                tau_imgs[d][bidx] = average_over_stab(d, cidx, gx, raw_chain)
                print(f"  d={d} cell {bidx+1}/{len(cell_basis[d])}: r={radius}, A={len(row_idx)}x{ncols}, nnz_out={len(tau_imgs[d][bidx])}", flush=True)
                break
            else:
                print(f"  d={d} cell {bidx+1}: r={radius} ({len(row_idx)}x{ncols}) no sol, expanding...", flush=True)
                new_d = dict(d_cells)
                for bk, bM in row_M.items():
                    new_d.update(coboundary_cells_X(d - 1, bk[1], bM))
                d_cells = new_d
        else:
            raise RuntimeError(f"Ball radius exceeded at d={d}, bidx={bidx} (nnz={len(z)})")
    print(f"tau_{d} computed on {len(cell_basis[d])} cells in {time.time()-t_d:.2f}s", flush=True)

def project_chain(d, chain):
    v = vector(QQ, len(cell_basis[d]))
    for ck, (coeff, M) in chain.items():
        _, idx, _ = ck
        x = right_coset_id(mod_1pi(M))
        if (idx, x) in cell_map[d]:
            bidx, sgn = cell_map[d][(idx, x)]
            v[bidx] += coeff * sgn
    return v

bd_mats = {}
for d in range(1, 7):
    M = matrix(QQ, len(cell_basis[d-1]), len(cell_basis[d]))
    for col, (cidx, x) in enumerate(cell_basis[d]):
        c = by_dim[d][cidx - 1]
        m_x = matrix(F2, 3, 3, cosets[x])
        for iface, sgn, elt_raw in zip(c["ifaces"], c["signs"], c["elts"]):
            g = matrix(K, elt_raw)
            if setup: g = g.inverse()
            y = right_coset_id(m_x * mod_1pi(g))
            if (iface, y) in cell_map[d-1]:
                row, osgn = cell_map[d-1][(iface, y)]
                M[row, col] += sgn * osgn
    bd_mats[d] = M

T4 = matrix(QQ, len(cell_basis[4]), len(cell_basis[4]))
for col, (cidx, x) in enumerate(cell_basis[4]):
    oidx = all_map[4][(cidx, x)]
    T4.set_column(col, project_chain(4, tau_imgs[4][oidx]))
T3 = matrix(QQ, len(cell_basis[3]), len(cell_basis[3]))
for col, (cidx, x) in enumerate(cell_basis[3]):
    oidx = all_map[3][(cidx, x)]
    T3.set_column(col, project_chain(3, tau_imgs[3][oidx]))
print("Chain map check bd_4 * T4 == T3 * bd_4?", bd_mats[4] * T4 == T3 * bd_mats[4])

with open("./tmp/gl3_t4_cache.py", "w") as f_out:
    f_out.write(f"T4_rows = {T4.rows()}\nT3_rows = {T3.rows()}\n")

ker4 = bd_mats[4].right_kernel()
im5 = bd_mats[5].column_space()
H4_basis = []
cur_sp = im5
for b in ker4.basis():
    if b not in cur_sp:
        H4_basis.append(b)
        cur_sp = cur_sp + ker4.ambient_module().subspace([b])
assert len(H4_basis) == 5
M_full = matrix(QQ, list(im5.basis()) + H4_basis).transpose()
T4_on_H4 = matrix(QQ, 5, 5)
for col, b in enumerate(H4_basis):
    coords = M_full.solve_right(T4 * b)
    T4_on_H4.set_column(col, coords[im5.dimension():])

print("tau_* on H_4(Gamma2; Q) (5x5):\n", T4_on_H4)
print("(tau_*)^3 == I?", T4_on_H4**3 == matrix(QQ, 5, 5, 1))
print("Trace of tau_* on H_4:", T4_on_H4.trace())
r0 = (T4_on_H4 - matrix(QQ, 5, 5, 1)).right_kernel().dimension()
print("EXACT r_0 = dim H^4(Gamma2; Q)^{C_3} =", r0)
