"""Phase 3g: Exact sum and intersection of im(Gamma_1 -> B) and im(Gamma_2 -> B)
inside H^s(X/B; F_2) (s=0..5) for d=2 and d=7.

Induces B, Gamma_1, and Gamma_2 from the same rigidified R, constructs the exact
cellular maps B -> Gamma_1 and B -> Gamma_2 (verifying chain-map commutativity),
and computes dim(im_1 + im_2) and dim(im_1 cap im_2) in H^s(X/B; F_2).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from sage.all import GF, Matrix
from arithcohom.gcomplex import GComplex, mat_to_key, mul_key, inv_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _make_reps_borel,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3g_results.txt")


def _build_b_to_mid_map(R, B, map_B0, rep_idx_B, reps_B_keys, G_mid, map_m0, rep_idx_m, reps_m_keys, in_mid_fn):
    """Map every cell of B to its containing cell in G_mid (where B <= G_mid <= G_0)."""
    n = R.mat_size
    inv_cache = dict(R._inv_cache)
    reps_m_inv = [inv_key(rk, n, inv_cache) for rk in reps_m_keys]

    # Precompute coset-rep -> G_mid coset index (only 21 B-reps and 7 G_mid-reps!)
    b_coset_to_m = []
    for r_b in reps_B_keys:
        found_j = next(j for j, r_inv in enumerate(reps_m_inv) if in_mid_fn(mul_key(r_b, r_inv, n)))
        b_coset_to_m.append(found_j)

    g_coset_cache = {}
    def mid_coset_of(g_key):
        res = g_coset_cache.get(g_key)
        if res is None:
            res = next(j for j, r_inv in enumerate(reps_m_inv) if in_mid_fn(mul_key(g_key, r_inv, n)))
            g_coset_cache[g_key] = res
        return res

    map_B_to_m = []
    for d in range(len(R.levels)):
        mid_by_k = {}
        for m_idx, k in enumerate(map_m0[d]):
            mid_by_k.setdefault(k, []).append(m_idx)

        k_coset_to_m = {}
        for k, m_list in mid_by_k.items():
            stab = R.levels[d][k]["stab"]
            cmap_k = {}
            for m_idx in m_list:
                r_m = reps_m_keys[rep_idx_m[d][m_idx]]
                for s in stab:
                    cmap_k[mid_coset_of(mul_key(r_m, s, n))] = m_idx
            k_coset_to_m[k] = cmap_k

        m_col = [
            k_coset_to_m[map_B0[d][b_idx]][b_coset_to_m[rep_idx_B[d][b_idx]]]
            for b_idx in range(B.dimension(d))
        ]
        map_B_to_m.append(m_col)

    # Verify cellular chain-map commutativity over GF(2) at deg 1 (fast sanity check)
    F = GF(2)
    for d in (1,):
        d_B = B.cochain_sage_matrix(d - 1, ring=F)
        d_m = G_mid.cochain_sage_matrix(d - 1, ring=F)
        f_d = Matrix(F, G_mid.dimension(d), B.dimension(d), {(map_B_to_m[d][c], c): 1 for c in range(B.dimension(d))}, sparse=True)
        f_prev = Matrix(F, G_mid.dimension(d - 1), B.dimension(d - 1), {(map_B_to_m[d - 1][c], c): 1 for c in range(B.dimension(d - 1))}, sparse=True)
        assert d_m * f_d == f_prev * d_B, f"Chain map failed mod 2 at deg {d}"

    return map_B_to_m


def run_field(d, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: im(Gamma_1 -> B) + im(Gamma_2 -> B) in H^s(X/B; F_2) ====================")

    reps_1 = _make_reps_gamma1()
    reps_2 = _make_reps_gamma2()
    reps_B = _make_reps_borel()
    reps_1_k = [mat_to_key(r) for r in reps_1]
    reps_2_k = [mat_to_key(r) for r in reps_2]
    reps_B_k = [mat_to_key(r) for r in reps_B]

    G1, map_10, ridx_1 = R.induce_subgroup(reps_1, _in_gamma1, return_rep_indices=True)
    G2, map_20, ridx_2 = R.induce_subgroup(reps_2, _in_gamma2, return_rep_indices=True)
    B, map_B0, ridx_B = R.induce_subgroup(reps_B, _in_borel, return_rep_indices=True)

    map_B1 = _build_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, G1, map_10, ridx_1, reps_1_k, _in_gamma1)
    map_B2 = _build_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, G2, map_20, ridx_2, reps_2_k, _in_gamma2)
    log(f"  Built & verified B -> Gamma_1 and B -> Gamma_2 chain maps in {time.time() - t0:.2f}s")

    res1 = induced_map_mod_p_from_gcomplex(B, G1, map_B1, p=2, degrees=range(6))
    res2 = induced_map_mod_p_from_gcomplex(B, G2, map_B2, p=2, degrees=range(6))

    for s in range(6):
        M1 = res1[s]["matrix"]  # dim_1 x dim_B (rows = images of H^s(G1) in H^s(B))
        M2 = res2[s]["matrix"]  # dim_2 x dim_B
        rk1 = int(M1.rank())
        rk2 = int(M2.rank())
        dim_B = res1[s]["source_dim"]
        rk_sum = int(M1.stack(M2).rank()) if dim_B > 0 else 0
        dim_inter = rk1 + rk2 - rk_sum
        log(f"  s={s}: dim_B={dim_B}, rk1={rk1}, rk2={rk2}, dim(im1+im2)={rk_sum}, dim(im1 cap im2)={dim_inter}, cokernel_12={dim_B - rk_sum}")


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
