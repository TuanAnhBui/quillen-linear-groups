#!/usr/bin/env python3
"""Compute exact r_8 in {1, 3, 5} for GL3(Z[i, 1/2]) at l=2 using:
1. Geometric integral tau_0 on all 126 0-cells of SL3ON (from tau0_sl3on_cache.py),
2. Z[Gamma0]-equivariant coreduction Morse complex M_*(X) ([19, 86, 133, 76, 23, 14]),
3. Local-ball sparse unit/odd-pivot lifting of tau_1..tau_4 mod 8 (with alpha(H_e)-orbits),
4. Projection onto H^4(M_*(Gamma2); Z) = Z/4 + (Z/8)^5 + Z^5.
Run with: sage -python scripts/sl3_zi2/compute_gl3_r8.py
"""
import collections, heapq, time
from sage.all import QuadraticField, matrix, ZZ, GF, GL
from sage.misc.sage_eval import sage_eval

t0 = time.time()
K = QuadraticField(-1, "i")
i = K.gen()
F2 = GF(2)

def to_t18(M):
    return tuple(v for row in M for x in row for v in (int(complex(x).real), int(complex(x).imag)))

def mat_to_t18(M):
    return tuple(v for x in M.list() for v in (int(x[0]), int(x[1])))

def mul_t18(A, B):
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

inv_cache = {}
def inv_t18(A):
    res = inv_cache.get(A)
    if res is not None: return res
    M = matrix(K, 3, 3, [A[j*2] + i*A[j*2+1] for j in range(9)]).inverse()
    res = mat_to_t18(M)
    inv_cache[A] = res
    return res

def mod_1pi_t18(A):
    return matrix(F2, 3, 3, [F2((A[j*2] + A[j*2+1]) & 1) for j in range(9)])

P_mat = matrix(K, [[0, 1, 0], [0, 0, 1], [1+i, 0, 0]])
P_inv_mat = P_mat.inverse()
alpha_cache = {}
def alpha_t18(g18):
    res = alpha_cache.get(g18)
    if res is not None: return res
    M = matrix(K, 3, 3, [g18[j*2] + i*g18[j*2+1] for j in range(9)])
    res = mat_to_t18(P_mat * M * P_inv_mat)
    alpha_cache[g18] = res
    return res

# Load SL3ON & tau0 cache
txt = open("./tmp/sl3on_export.py").read().replace("E(4)", "1j")
ns = {}
exec(txt, ns)
cells_raw = ns["cells"]

ns_t0 = {}
exec(open("./tmp/tau0_sl3on_cache.py").read(), ns_t0)
tau0_data = ns_t0["tau0_data"]
print(f"Loaded SL3ON and tau0_cache ({len(tau0_data)} 0-cells) in {time.time()-t0:.2f}s", flush=True)

# Stabilizer groups in t18
def gen_group_t18(gens):
    I18 = (1,0, 0,0, 0,0, 0,0, 1,0, 0,0, 0,0, 0,0, 1,0)
    grp = [I18]
    seen = {I18}
    q = [I18]
    gs = [to_t18(g) for g in gens]
    while q:
        cur = q.pop()
        for g in gs:
            nxt = mul_t18(cur, g)
            if nxt not in seen:
                seen.add(nxt)
                grp.append(nxt)
                q.append(nxt)
    return grp

stabs_t18 = {}
is_free = {}
for d in range(6):
    is_free[d] = []
    for v, (stab, *_) in enumerate(cells_raw[d]):
        S = gen_group_t18(stab)
        stabs_t18[(d, v)] = S
        is_free[d].append(len(S) == 1)

# Coreduction Morse matching on SL3ON (identical to test_morse_sl3on.py)
active = {d: set(range(len(cells_raw[d]))) for d in range(6)}
critical = {d: [] for d in range(6)}
pairs = {d: [] for d in range(1, 6)}
for d in [5, 4, 3, 2, 1]:
    bd_counts = {}
    cofaces = {u: set() for u in active[d-1]}
    for v in active[d]:
        _, ifaces, _, _ = cells_raw[d][v]
        cnt = {}
        for u0 in ifaces:
            u = u0 - 1
            if u in active[d-1]:
                cnt[u] = cnt.get(u, 0) + 1
        bd_counts[v] = cnt
        for u in cnt:
            cofaces[u].add(v)
    q_v = collections.deque([v for v in active[d] if len(bd_counts[v]) == 1])
    q_u = collections.deque([u for u in active[d-1] if len(cofaces[u]) == 1])
    while active[d]:
        if q_v:
            v = q_v.popleft()
            if v not in active[d] or len(bd_counts[v]) != 1: continue
            u, cnt = next(iter(bd_counts[v].items()))
            if cnt != 1 or u not in active[d-1] or not is_free[d][v] or not is_free[d-1][u]: continue
            pairs[d].append((v, u))
            active[d].remove(v); active[d-1].remove(u)
            for v2 in list(cofaces[u]):
                if v2 in active[d]:
                    del bd_counts[v2][u]
                    if len(bd_counts[v2]) == 1: q_v.append(v2)
            for u2 in bd_counts[v]:
                if u2 in active[d-1]:
                    cofaces[u2].discard(v)
                    if len(cofaces[u2]) == 1: q_u.append(u2)
        elif q_u:
            u = q_u.popleft()
            if u not in active[d-1] or len(cofaces[u]) != 1: continue
            v = next(iter(cofaces[u]))
            if v not in active[d] or bd_counts[v].get(u, 0) != 1 or not is_free[d][v] or not is_free[d-1][u]: continue
            pairs[d].append((v, u))
            active[d].remove(v); active[d-1].remove(u)
            for v2 in list(cofaces[u]):
                if v2 in active[d]:
                    del bd_counts[v2][u]
                    if len(bd_counts[v2]) == 1: q_v.append(v2)
            for u2 in bd_counts[v]:
                if u2 in active[d-1]:
                    cofaces[u2].discard(v)
                    if len(cofaces[u2]) == 1: q_u.append(u2)
        else:
            free_vs = [v for v in active[d] if is_free[d][v]]
            if not free_vs:
                critical[d].extend(active[d]); active[d].clear(); break
            v = free_vs[0]
            critical[d].append(v); active[d].remove(v)
            for u2 in bd_counts[v]:
                if u2 in active[d-1]:
                    cofaces[u2].discard(v)
                    if len(cofaces[u2]) == 1: q_u.append(u2)
critical[0].extend(active[0])
crit_set = {d: set(critical[d]) for d in range(6)}

# Build canonicalization in M_*(X) (SL3ON is rigid, so sgn == +1 always!)
canon_cache = {}
def canon_cell_t18(d, v, M18):
    if is_free[d][v]:
        return (d, v, M18), M18
    key = (d, v, M18)
    res = canon_cache.get(key)
    if res is not None: return res
    best = min(mul_t18(M18, s18) for s18 in stabs_t18[(d, v)])
    res = ((d, v, best), best)
    canon_cache[key] = res
    return res

# Build equivariant Pi_d: (d, v, I) -> list of (u_crit, g18, coeff) in M_d(X)
upper_pair = {d: {} for d in range(1, 6)}
lower_pair = {d: {} for d in range(5)}
bd_raw_t18 = {d: [] for d in range(1, 6)}
for d in range(1, 6):
    for v in range(len(cells_raw[d])):
        _, ifaces, signs, elts = cells_raw[d][v]
        bd_raw_t18[d].append([(u0 - 1, sgn, to_t18(elt)) for u0, sgn, elt in zip(ifaces, signs, elts)])
    for v, u in pairs[d]:
        upper_pair[d][v] = u
        pos = [j for j, x in enumerate(bd_raw_t18[d][v]) if x[0] == u][0]
        _, sgn_u, g_u = bd_raw_t18[d][v][pos]
        lower_pair[d-1][u] = (v, sgn_u, g_u)

I18 = (1,0, 0,0, 0,0, 0,0, 1,0, 0,0, 0,0, 0,0, 1,0)
pi_base_cache = {d: {} for d in range(6)} # v -> dict {(u_crit, g18): coeff}
def compute_pi_base(d, v):
    if v in crit_set[d]:
        return {(v, I18): 1}
    if v in upper_pair[d]:
        return {}
    res = pi_base_cache[d].get(v)
    if res is not None: return res
    v_up, sgn_u, g_u = lower_pair[d][v]
    g_u_inv = inv_t18(g_u)
    out = {}
    skipped = False
    for u2, s2, g2 in bd_raw_t18[d+1][v_up]:
        if u2 == v and not skipped:
            skipped = True
            continue
        g_rel = mul_t18(g_u_inv, g2)
        sub = compute_pi_base(d, u2)
        fac = -sgn_u * s2
        for (uc, gc), cv in sub.items():
            ck, cM = canon_cell_t18(d, uc, mul_t18(g_rel, gc))
            k = (uc, cM)
            out[k] = out.get(k, 0) + fac * cv
    out = {k: val for k, val in out.items() if val != 0}
    pi_base_cache[d][v] = out
    return out

# Precompute Morse boundary of each critical Gamma0 cell (d, v, I) -> list of (u_crit, g18, coeff)
morse_bd_base = {d: {} for d in range(1, 5)}
morse_cobd_lookup = {d: collections.defaultdict(list) for d in range(4)} # u_crit -> list of (v_crit, g_rel_inv)
t_mb = time.time()
for d in range(1, 5):
    for v in critical[d]:
        out = {}
        for u, sgn, g18 in bd_raw_t18[d][v]:
            sub = compute_pi_base(d - 1, u)
            for (uc, gc), cv in sub.items():
                ck, cM = canon_cell_t18(d - 1, uc, mul_t18(g18, gc))
                k = (uc, cM)
                out[k] = out.get(k, 0) + sgn * cv
        lst = [(uc, cM, val) for (uc, cM), val in out.items() if val != 0]
        morse_bd_base[d][v] = lst
        for uc, cM, _ in lst:
            morse_cobd_lookup[d - 1][uc].append((v, inv_t18(cM)))
print(f"Precomputed Z[Gamma0] Morse boundaries for crit[1..4] in {time.time()-t_mb:.2f}s", flush=True)

def morse_bd_X(d, v, M18):
    out = {}
    for uc, cM, val in morse_bd_base[d][v]:
        ck, cM2 = canon_cell_t18(d - 1, uc, mul_t18(M18, cM))
        out[ck] = out.get(ck, 0) + val
    return {k: val for k, val in out.items() if val != 0}

def morse_cobd_X(d_minus_1, uc, M18):
    out = set()
    for v_crit, ginv in morse_cobd_lookup[d_minus_1][uc]:
        for s18 in stabs_t18[(d_minus_1, uc)]:
            ck, _ = canon_cell_t18(d_minus_1 + 1, v_crit, mul_t18(mul_t18(M18, s18), ginv))
            out.add(ck)
    return out

# Build Gamma2 \ Gamma0 cosets & reps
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

E_gens = []
for r in range(3):
    for c in range(3):
        if r != c:
            E = matrix(K, 3, 3, 1); E[r, c] = 1
            E_gens.append(mat_to_t18(E))
rep_t18 = {right_coset_id(matrix(F2, 3, 3, 1)): I18}
q_bfs = [I18]
while len(rep_t18) < 21:
    cur = q_bfs.pop(0)
    for E18 in E_gens:
        nxt = mul_t18(cur, E18)
        cid = right_coset_id(mod_1pi_t18(nxt))
        if cid not in rep_t18:
            rep_t18[cid] = nxt
            q_bfs.append(nxt)

crit_basis = {d: [] for d in range(5)}
crit_map = {d: {} for d in range(5)}
for d in range(5):
    for v in critical[d]:
        if is_free[d][v]:
            for x in range(21):
                crit_map[d][(v, x)] = len(crit_basis[d])
                crit_basis[d].append((v, x))
        else:
            seen = set()
            for x in range(21):
                if x in seen: continue
                m_x = matrix(F2, 3, 3, cosets[x])
                orb = {right_coset_id(m_x * mod_1pi_t18(s18)) for s18 in stabs_t18[(d, v)]}
                seen.update(orb)
                bidx = len(crit_basis[d])
                crit_basis[d].append((v, x))
                for y in orb:
                    crit_map[d][(v, y)] = bidx

# Initialize tau_0 from tau0_sl3on_cache.py
tau_imgs = {d: {} for d in range(5)}
for bidx, j, x, k_prime, gm18 in tau0_data:
    ck, _ = canon_cell_t18(0, k_prime, gm18)
    tau_imgs[0][bidx] = {ck: 1}

def apply_mat_mod8(A18, chain):
    out = {}
    for (d, v, M18), coeff in chain.items():
        ck, _ = canon_cell_t18(d, v, mul_t18(A18, M18))
        nv = (out.get(ck, 0) + coeff) % 8
        if nv: out[ck] = nv
        elif ck in out: del out[ck]
    return out

def eval_tau_mod8(d, v, M18):
    x = right_coset_id(mod_1pi_t18(M18))
    bidx = crit_map[d][(v, x)]
    base_v, base_x = crit_basis[d][bidx]
    assert base_v == v
    for s18 in stabs_t18[(d, v)]:
        Ms_inv = mul_t18(M18, inv_t18(s18))
        if right_coset_id(mod_1pi_t18(Ms_inv)) == base_x:
            g2 = mul_t18(Ms_inv, inv_t18(rep_t18[base_x]))
            return apply_mat_mod8(alpha_t18(g2), tau_imgs[d][bidx])
    raise RuntimeError("Coset match failed!")

# Mod-8 sparse solver for A * x = rhs (mod 8)
# Units in Z/8Z are {1, 3, 5, 7}, with self-inverse x^-1 == x mod 8!
def solve_mod8(rows_dict, rhs_vec, ncols):
    col_to_rows = [set() for _ in range(ncols)]
    for r_i, rd in enumerate(rows_dict):
        for c_j in rd:
            col_to_rows[c_j].add(r_i)
    pivots = []
    used_rows = set()
    heap = [(len(rd), r_i) for r_i, rd in enumerate(rows_dict) if rd]
    heapq.heapify(heap)
    rem_rows = []
    while heap:
        l_est, r_i = heapq.heappop(heap)
        if r_i in used_rows: continue
        rd = rows_dict[r_i]
        if not rd:
            if rhs_vec[r_i] % 8 != 0: return None
            used_rows.add(r_i)
            continue
        if len(rd) != l_est:
            heapq.heappush(heap, (len(rd), r_i))
            continue
        odd_cols = [c for c, val in rd.items() if val & 1]
        if not odd_cols:
            used_rows.add(r_i)
            rem_rows.append((dict(rd), rhs_vec[r_i] % 8))
            continue
        c_j = min(odd_cols, key=lambda c: (0 if rd[c] in (1, 7) else 1, len(col_to_rows[c])))
        piv_val = rd[c_j] # odd => inv mod 8 is piv_val itself!
        used_rows.add(r_i)
        pivots.append((c_j, piv_val, dict(rd), rhs_vec[r_i]))
        for r2 in list(col_to_rows[c_j]):
            if r2 == r_i or r2 in used_rows: continue
            rd2 = rows_dict[r2]
            fac = (rd2.pop(c_j) * piv_val) % 8
            col_to_rows[c_j].discard(r2)
            rhs_vec[r2] = (rhs_vec[r2] - fac * rhs_vec[r_i]) % 8
            for ck2, cv2 in rd.items():
                if ck2 == c_j: continue
                nv = (rd2.get(ck2, 0) - fac * cv2) % 8
                if nv == 0:
                    if ck2 in rd2:
                        del rd2[ck2]
                        col_to_rows[ck2].discard(r2)
                else:
                    rd2[ck2] = nv
                    col_to_rows[ck2].add(r2)
            if rd2:
                heapq.heappush(heap, (len(rd2), r2))
            elif rhs_vec[r2] % 8 != 0:
                return None
    if rem_rows:
        # Check if all rem_rows are 0 (or solve small system mod 8):
        for rd, rv in rem_rows:
            if rv % 8 != 0:
                # Try simple fallback or report
                # Actually let us use Sage over Zmod(8) or ZZ if small!
                return "FALLBACK"
    sol = [0] * ncols
    for c_j, piv_val, rd_saved, r_rhs in reversed(pivots):
        s_val = r_rhs
        for ck2, cv2 in rd_saved.items():
            if ck2 != c_j:
                s_val = (s_val - cv2 * sol[ck2]) % 8
        sol[c_j] = (s_val * piv_val) % 8
    return sol

# Lift tau_1..tau_4 mod 8 on crit_basis[1..4]
for d in range(1, 5):
    t_d = time.time()
    for bidx, (v, x) in enumerate(crit_basis[d]):
        gx = rep_t18[x]
        # Stabilizer H_e in Gamma2:
        H_alpha = []
        for s18 in stabs_t18[(d, v)]:
            g = mul_t18(mul_t18(gx, s18), inv_t18(gx))
            gf2 = mod_1pi_t18(g)
            if gf2[1,0]==0 and gf2[2,0]==0 and gf2[2,1]==0:
                H_alpha.append(alpha_t18(g))
        # z = tau_{d-1}(morse_bd(d, v, gx)) mod 8
        bd = morse_bd_X(d, v, gx)
        z = {}
        for (_, uc, uM18), bcoeff in bd.items():
            t_b = eval_tau_mod8(d - 1, uc, uM18)
            for tk, tcoeff in t_b.items():
                nv = (z.get(tk, 0) + bcoeff * tcoeff) % 8
                if nv: z[tk] = nv
                elif tk in z: del z[tk]
        if not z:
            tau_imgs[d][bidx] = {}
            continue
        # Local ball in M_*(X) around supp(z), closed under H_alpha!
        d_cells = set()
        for (_, uc, uM18) in z:
            d_cells.update(morse_cobd_X(d - 1, uc, uM18))
        for radius in range(5):
            # Close d_cells under H_alpha if |H_alpha| > 1
            if len(H_alpha) > 1:
                closed = set(d_cells)
                for ck in d_cells:
                    for ah in H_alpha:
                        ck2, _ = canon_cell_t18(ck[0], ck[1], mul_t18(ah, ck[2]))
                        closed.add(ck2)
                d_cells = closed
                # Partition into H_alpha-orbits
                orbs = []
                seen_ck = set()
                for ck in d_cells:
                    if ck in seen_ck: continue
                    orb = set()
                    for ah in H_alpha:
                        ck2, _ = canon_cell_t18(ck[0], ck[1], mul_t18(ah, ck[2]))
                        orb.add(ck2)
                    seen_ck.update(orb)
                    orbs.append(list(orb))
            else:
                orbs = [[ck] for ck in d_cells]

            row_idx = {zk: r for r, zk in enumerate(z.keys())}
            row_M = {zk: zk[2] for zk in z.keys()}
            orb_bds = []
            for orb in orbs:
                obd = {}
                for ck in orb:
                    bd_c = morse_bd_X(d, ck[1], ck[2])
                    for bk, bcoeff in bd_c.items():
                        if bk not in row_idx:
                            row_idx[bk] = len(row_idx)
                            row_M[bk] = bk[2]
                        obd[bk] = (obd.get(bk, 0) + bcoeff) % 8
                orb_bds.append({k: val for k, val in obd.items() if val != 0})

            rows_dict = [{} for _ in range(len(row_idx))]
            for col, obd in enumerate(orb_bds):
                for bk, bcoeff in obd.items():
                    rows_dict[row_idx[bk]][col] = bcoeff
            rhs_vec = [0] * len(row_idx)
            for zk, zcoeff in z.items():
                rhs_vec[row_idx[zk]] = zcoeff

            sol = solve_mod8(rows_dict, rhs_vec, len(orbs))
            if sol == "FALLBACK":
                # Expand ball or use Sage Zmod(8)
                sol = None
            if sol is not None:
                chain_out = {}
                for col, cval in enumerate(sol):
                    if cval % 8 != 0:
                        for ck in orbs[col]:
                            chain_out[ck] = cval % 8
                tau_imgs[d][bidx] = chain_out
                break
            else:
                new_d = set(d_cells)
                for bk, bM18 in row_M.items():
                    new_d.update(morse_cobd_X(d - 1, bk[1], bM18))
                d_cells = new_d
        else:
            raise RuntimeError(f"Ball exceeded at d={d}, bidx={bidx}, |H|={len(H_alpha)}")
        if (bidx + 1) % 100 == 0 or bidx + 1 == len(crit_basis[d]):
            print(f"  d={d}: {bidx+1}/{len(crit_basis[d])} ({time.time()-t_d:.1f}s)", flush=True)
    print(f"tau_{d} mod 8 finished in {time.time()-t_d:.2f}s", flush=True)

# Save T4_mod8 and T3_mod8 on crit_basis[4] and crit_basis[3]!
def project_mod8(d, chain):
    vec = [0] * len(crit_basis[d])
    for (_, v, M18), coeff in chain.items():
        x = right_coset_id(mod_1pi_t18(M18))
        bidx = crit_map[d][(v, x)]
        vec[bidx] = (vec[bidx] + coeff) % 8
    return vec

T4_rows = [project_mod8(4, tau_imgs[4][bidx]) for bidx in range(len(crit_basis[4]))]
T3_rows = [project_mod8(3, tau_imgs[3][bidx]) for bidx in range(len(crit_basis[3]))]
with open("./tmp/gl3_t4_mod8_cache.py", "w") as f_out:
    f_out.write(f"T4_cols_mod8 = {T4_rows}\nT3_cols_mod8 = {T3_rows}\n")
print("Saved ./tmp/gl3_t4_mod8_cache.py! Total time:", round(time.time()-t0, 2), "s")
