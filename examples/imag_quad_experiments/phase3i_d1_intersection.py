"""Phase 3i: Check Conjecture 5 (Parahoric Intersection) on d=1: SL_3(Z[i, 1/(1+i)])
inside H^s(X/B; F_2) for s = 0..5.
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.gcomplex import GComplex, mat_to_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from phase2_bruhat_tits import _make_reps_gamma1, _make_reps_gamma2, _make_reps_borel
from phase3_d1_check import _in_gamma1_d1, _in_gamma2_d1, _in_borel_d1
from phase3g_borel_intersection import _build_b_to_mid_map

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3i_d1_results.txt")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        t0 = time.time()
        R = GComplex.load(os.path.join(DATA_DIR, "SL3O-1_RFS.pkl.gz"))
        log(f"=== d=1: im(Gamma_1 -> B) + im(Gamma_2 -> B) in H^s(X/B; F_2) ===")

        reps_1 = _make_reps_gamma1()
        reps_2 = _make_reps_gamma2()
        reps_B = _make_reps_borel()
        reps_1_k = [mat_to_key(r) for r in reps_1]
        reps_2_k = [mat_to_key(r) for r in reps_2]
        reps_B_k = [mat_to_key(r) for r in reps_B]

        G1, map_10, ridx_1 = R.induce_subgroup(reps_1, _in_gamma1_d1, return_rep_indices=True)
        G2, map_20, ridx_2 = R.induce_subgroup(reps_2, _in_gamma2_d1, return_rep_indices=True)
        B, map_B0, ridx_B = R.induce_subgroup(reps_B, _in_borel_d1, return_rep_indices=True)

        map_B1 = _build_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, G1, map_10, ridx_1, reps_1_k, _in_gamma1_d1)
        map_B2 = _build_b_to_mid_map(R, B, map_B0, ridx_B, reps_B_k, G2, map_20, ridx_2, reps_2_k, _in_gamma2_d1)
        log(f"  Built & verified B -> Gamma_1 and B -> Gamma_2 chain maps in {time.time() - t0:.2f}s")

        res1 = induced_map_mod_p_from_gcomplex(B, G1, map_B1, p=2, degrees=range(6))
        res2 = induced_map_mod_p_from_gcomplex(B, G2, map_B2, p=2, degrees=range(6))

        for s in range(6):
            M1 = res1[s]["matrix"]
            M2 = res2[s]["matrix"]
            rk1 = int(M1.rank())
            rk2 = int(M2.rank())
            dim_B = res1[s]["source_dim"]
            rk_sum = int(M1.stack(M2).rank()) if dim_B > 0 else 0
            dim_inter = rk1 + rk2 - rk_sum
            log(f"  s={s}: dim_B={dim_B}, rk1={rk1}/{res1[s]['target_dim']}, rk2={rk2}/{res2[s]['target_dim']}, im1+im2={rk_sum}, im1 cap im2={dim_inter}, cokernel_12={dim_B - rk_sum}")


if __name__ == "__main__":
    main()
