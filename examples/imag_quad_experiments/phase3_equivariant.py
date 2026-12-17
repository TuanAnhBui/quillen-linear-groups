"""Phase 3: Equivariant mod-2 cohomology and 2-torsion subcomplex analysis for d=2 and d=7.

Computes for Gamma in {Gamma_0, Gamma_1(p_2), Gamma_2(p_2), B(p_2)}:
1. Raw and reduced 2-torsion subcomplexes T_2(Gamma) (testing Conjecture 4).
2. Equivariant E_1/E_2 pages E_2^{col, q}(T_2; F_2) for q = 1..5 and Farrell-Tate
   cohomology dimensions H_hat^n(Gamma; F_2) for n = 0..5.
3. Combined E_2-page upper bounds for H^n(Gamma; F_2) (pairing Phase 2 quotient
   cohomology E_2^{col, 0} with q >= 1 torsion rows).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.gcomplex import GComplex
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import equivariant_e1_page
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _make_reps_borel,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3_results.txt")


def run_field(d, log):
    rfs_path = os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz")
    t0 = time.time()
    R = GComplex.load(rfs_path)
    log(f"\n==================== d={d}: SL_3(O_{{-{d}}}[1/p_2]) (RFS loaded in {time.time() - t0:.2f}s) ====================")

    t1 = time.time()
    G1, _ = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
    G2, _ = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)
    B, _ = R.induce_subgroup(_make_reps_borel(), _in_borel)
    log(f"  Induced Gamma_1, Gamma_2, B in {time.time() - t1:.2f}s")

    for name, C in (("Gamma_0", R), ("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
        t_c = time.time()
        T2, _ = C.torsion_subcomplex(2)
        T2_dims = [T2.dimension(k) for k in range(T2.max_dim() + 1)]
        T2_red, _ = reduce_torsion_subcomplex(T2, p=2)
        T2_red_dims = [T2_red.dimension(k) for k in range(T2_red.max_dim() + 1)]
        t_red = time.time() - t_c

        t_e = time.time()
        eq = equivariant_e1_page(T2_red, max_q=5, p=2)
        t_eq = time.time() - t_e

        e2_q_ge_1 = {
            (col, q): dim
            for (col, q), dim in sorted(eq["e2_dims"].items())
            if q >= 1 and dim > 0
        }
        hat_h = {n: eq["total_dims"].get(n, 0) for n in range(6)}

        log(f"  [{name}] T2={T2_dims} -> T2_red={T2_red_dims} ({t_red:.2f}s)")
        log(f"  [{name}] H_hat^0..5(Gamma; F_2) = {hat_h} (equivariant E1/E2 in {t_eq:.2f}s)")
        log(f"  [{name}] Nonzero E_2^{{col, q>=1}} = {e2_q_ge_1}")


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
