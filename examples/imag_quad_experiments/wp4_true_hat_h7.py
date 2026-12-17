"""WP4: True Farrell-Tate / group cohomology H_hat^0..7(Gamma; F_2) via
free_g_resolution(T2_red, max_deg=8) (including all d_2 differentials)
for d = 2 and d = 7.

Since vcd(Gamma) = 6, for n = 7 this computes the EXACT dimension of
H^7(Gamma; F_2) for Gamma in {Gamma_0, Gamma_1(p_2), Gamma_2(p_2), B(p_2)}
and the exact Bruhat-Tits Euler characteristic chi_BT(H^7(Gamma; F_2)).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from sage.all import GF
from arithcohom.gcomplex import GComplex
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import free_g_resolution
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _make_reps_borel,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "wp4_true_hat_h7_results.txt")


def run_field(d, log):
    rfs_path = os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz")
    t0 = time.time()
    R = GComplex.load(rfs_path)
    log(f"\n==================== d={d}: True H_hat^0..7 via free_g_resolution(T2_red, max_deg=8) ({time.time() - t0:.2f}s) ====================")

    t1 = time.time()
    G1, _ = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
    G2, _ = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)
    B, _ = R.induce_subgroup(_make_reps_borel(), _in_borel)
    log(f"  Induced Gamma_1, Gamma_2, B in {time.time() - t1:.2f}s")

    results = {}
    for name, C in (("Gamma_0", R), ("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
        t_c = time.time()
        T2, _ = C.torsion_subcomplex(2)
        T2_red, _ = reduce_torsion_subcomplex(T2, p=2)
        res = free_g_resolution(T2_red, max_deg=8)
        h = res.group_cohomology(max_deg=7, ring=GF(2))
        results[name] = h
        log(f"  [{name}] T2_red={[T2_red.dimension(k) for k in range(T2_red.max_dim() + 1)]} -> H^0..7(Tot(T2_red); F_2) = {h} ({time.time() - t_c:.2f}s)")

    log(f"\n  --- d={d}: Exact chi_BT(H_hat^n) for n=0..7 (n=7 is actual H^7) ---")
    for n in range(8):
        d0 = results["Gamma_0"][n]
        d1 = results["Gamma_1"][n]
        d2 = results["Gamma_2"][n]
        dB = results["B"][n]
        chi = 3 * d0 - (2 * d1 + d2) + dB
        tag = "  [n=7 > vcd=6 => EXACT H^7(Gamma; F_2)]" if n == 7 else ""
        log(f"  n={n}: dim(G0, G1, G2, B)=({d0}, {d1}, {d2}, {dB}) -> chi_BT = {chi}{tag}")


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
