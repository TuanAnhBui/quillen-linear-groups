"""Phase 3e: Induced maps Gamma_1 -> B and Gamma_2 -> B on mod-2 quotient cohomology
for d=2 and d=7, testing surjectivity onto H^s(X/B; F_2) and Bruhat-Tits d_1^{1->2}.
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from sage.all import GF, Matrix, ZZ
from arithcohom.gcomplex import GComplex, mat_to_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
    _sl3_f2_lifts,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3e_results.txt")


def _right_reps_subgroup(super_pred, sub_pred, sl3_lifts):
    """Find right coset reps of H in G inside SL_3(Z) (both defined mod 2)."""
    g_elts = [M for M in sl3_lifts if super_pred(mat_to_key(Matrix(ZZ, M).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))))]
    reps = []
    seen = set()
    for M in g_elts:
        k = mat_to_key(Matrix(ZZ, M).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1])))
        # Check if M * r^-1 in H for any existing r
        found = False
        for R in reps:
            prod = M * R.inverse()
            pk = mat_to_key(Matrix(ZZ, prod).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1])))
            if sub_pred(pk):
                found = True
                break
        if not found:
            reps.append(M)
    assert len(reps) == 3, f"Expected index 3, got {len(reps)}"
    return [Matrix(ZZ, M).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1])) for M in reps]


def run_field(d, sl3_lifts, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: Gamma_1, Gamma_2 -> B (loaded in {time.time() - t0:.2f}s) ====================")

    G1, _ = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
    G2, _ = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)

    reps_1B = _right_reps_subgroup(_in_gamma1, _in_borel, sl3_lifts)
    reps_2B = _right_reps_subgroup(_in_gamma2, _in_borel, sl3_lifts)

    B_from_1, map_B1 = G1.induce_subgroup(reps_1B, _in_borel)
    B_from_2, map_B2 = G2.induce_subgroup(reps_2B, _in_borel)

    res_1B = induced_map_mod_p_from_gcomplex(B_from_1, G1, map_B1, p=2, degrees=range(6))
    res_2B = induced_map_mod_p_from_gcomplex(B_from_2, G2, map_B2, p=2, degrees=range(6))

    sum_1 = {
        s: (v["target_dim"], v["source_dim"], int(v["matrix"].rank()))
        for s, v in res_1B.items()
    }
    sum_2 = {
        s: (v["target_dim"], v["source_dim"], int(v["matrix"].rank()))
        for s, v in res_2B.items()
    }
    log(f"  Gamma_1 -> B (deg 0..5) (dim_1, dim_B, rank): {sum_1}")
    log(f"  Gamma_2 -> B (deg 0..5) (dim_2, dim_B, rank): {sum_2}")


def main():
    sl3_lifts = _sl3_f2_lifts()
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (2, 7):
            run_field(d, sl3_lifts, log)


if __name__ == "__main__":
    main()
