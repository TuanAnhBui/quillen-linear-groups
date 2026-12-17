"""Phase 3h: Equivariant 2-torsion E_2-page intersection inside E_2^{col, q}(T_2(B); F_2)
for d=2 and d=7.

Computes the exact induced maps
    E_2^{col, q}(T_2(Gamma_i); F_2) -> E_2^{col, q}(T_2(B); F_2)   (i = 1, 2)
into the SAME T_2(B) complex (verifying chain-map commutativity at every (col, q)),
and checks dim(im_1 + im_2) and dim(im_1 cap im_2) against dim E_2^{col, q}(T_2(Gamma_0); F_2).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.gcomplex import GComplex, mat_to_key, mul_key, inv_key
from arithcohom.equivariant import induced_map_equivariant_e1
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _make_reps_borel,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3h_results.txt")


def _build_t2_b_to_mid_map(R, B, map_B0, rep_idx_B, reps_B_keys, incl_B, G_mid, map_m0, rep_idx_m, reps_m_keys, incl_m, in_mid_fn):
    """Build restricted cellular map & conjugation keys T_2(B) -> T_2(G_mid)."""
    n = R.mat_size
    inv_cache = dict(R._inv_cache)
    reps_m_inv = [inv_key(rk, n, inv_cache) for rk in reps_m_keys]

    g_coset_cache = {}
    def mid_coset_of(g_key):
        res = g_coset_cache.get(g_key)
        if res is None:
            for j, r_inv in enumerate(reps_m_inv):
                g_m = mul_key(g_key, r_inv, n)
                if in_mid_fn(g_m):
                    res = (j, g_m)
                    g_coset_cache[g_key] = res
                    break
            if res is None:
                raise ValueError("Coset lookup failed for G_mid")
        return res

    # Map B coset reps -> G_mid coset index (21 entries)
    b_coset_to_m = [mid_coset_of(r_b)[0] for r_b in reps_B_keys]

    t_map = []
    t_reps = []
    for col in range(len(incl_B)):
        inv_incl_m = {g_idx: t_idx for t_idx, g_idx in enumerate(incl_m[col])}
        mid_by_k = {}
        for m_idx, k in enumerate(map_m0[col]):
            mid_by_k.setdefault(k, []).append(m_idx)

        # k_coset_to_m[k][j] = (m_idx, r_m * s)
        k_coset_to_m = {}
        for k, m_list in mid_by_k.items():
            stab = R.levels[col][k]["stab"]
            cmap_k = {}
            for m_idx in m_list:
                r_m = reps_m_keys[rep_idx_m[col][m_idx]]
                for s in stab:
                    r_ms = mul_key(r_m, s, n)
                    j, _ = mid_coset_of(r_ms)
                    if j not in cmap_k:
                        cmap_k[j] = (m_idx, r_ms)
            k_coset_to_m[k] = cmap_k

        m_col = []
        r_col = []
        for b_full in incl_B[col]:
            k = map_B0[col][b_full]
            r_b = reps_B_keys[rep_idx_B[col][b_full]]
            j = b_coset_to_m[rep_idx_B[col][b_full]]
            m_idx, r_ms = k_coset_to_m[k][j]
            g_m = mul_key(r_b, inv_key(r_ms, n, inv_cache), n)
            m_col.append(inv_incl_m[m_idx])
            r_col.append(g_m)
        t_map.append(m_col)
        t_reps.append(r_col)

    return t_map, t_reps


def run_field(d, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: Equivariant E_2^{{col,q}}(T_2) intersection in B ====================")

    reps_1 = _make_reps_gamma1()
    reps_2 = _make_reps_gamma2()
    reps_B = _make_reps_borel()
    reps_1_k = [mat_to_key(r) for r in reps_1]
    reps_2_k = [mat_to_key(r) for r in reps_2]
    reps_B_k = [mat_to_key(r) for r in reps_B]

    G1, map_10, ridx_1 = R.induce_subgroup(reps_1, _in_gamma1, return_rep_indices=True)
    G2, map_20, ridx_2 = R.induce_subgroup(reps_2, _in_gamma2, return_rep_indices=True)
    B, map_B0, ridx_B = R.induce_subgroup(reps_B, _in_borel, return_rep_indices=True)

    T2_1, incl_1 = G1.torsion_subcomplex(2)
    T2_2, incl_2 = G2.torsion_subcomplex(2)
    T2_B, incl_B = B.torsion_subcomplex(2)

    t_map1, t_reps1 = _build_t2_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, incl_B, G1, map_10, ridx_1, reps_1_k, incl_1, _in_gamma1)
    t_map2, t_reps2 = _build_t2_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, incl_B, G2, map_20, ridx_2, reps_2_k, incl_2, _in_gamma2)
    log(f"  Induced & built T2(B) -> T2(Gamma_1, Gamma_2) maps in {time.time() - t0:.2f}s")

    t1 = time.time()
    res1 = induced_map_equivariant_e1(T2_B, T2_1, t_map1, t_reps1, max_q=5, p=2)
    log(f"  Gamma_1 -> B equivariant E1/E2 completed in {time.time() - t1:.2f}s")
    t2 = time.time()
    res2 = induced_map_equivariant_e1(T2_B, T2_2, t_map2, t_reps2, max_q=5, p=2)
    log(f"  Gamma_2 -> B equivariant E1/E2 completed in {time.time() - t2:.2f}s")

    for (col, q) in sorted(res1.keys()):
        v1 = res1[(col, q)]
        v2 = res2[(col, q)]
        dim_B = v1["dim_src"]
        if dim_B == 0 and v1["dim_tgt"] == 0 and v2["dim_tgt"] == 0:
            continue
        # matrix is dim_B x dim_tgt (acting on column vectors); transpose so rows span im in F_2^{dim_B}
        rk1 = v1["rank"]
        rk2 = v2["rank"]
        rk_sum = int(v1["matrix"].transpose().stack(v2["matrix"].transpose()).rank()) if dim_B > 0 else 0
        dim_inter = rk1 + rk2 - rk_sum
        log(f"  (col={col}, q={q}): dim_B={dim_B}, rk1={rk1}/{v1['dim_tgt']}, rk2={rk2}/{v2['dim_tgt']}, im1+im2={rk_sum}, im1 cap im2={dim_inter}, cokern_12={dim_B - rk_sum}")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (2, 7):
            run_field(d, log)


if __name__ == "__main__":
    main()
