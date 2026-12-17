"""WP4: High-degree (max_q = 8) Farrell-Tate cohomology and vcd-bridge chi_BT test
for d = 2 and d = 7.

Since vcd(Gamma_0) = vcd(Gamma_i) = vcd(B) = 6, for all n >= 7 we have
    H_hat^n(Gamma; F_2) == H^n(Gamma; F_2),
so computing H_hat^n for n = 7, 8 directly evaluates chi_BT(H^n(Gamma; F_2))
on actual group cohomology above the vcd.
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
OUT_PATH = os.path.join(os.path.dirname(__file__), "wp4_vcd_bridge_results.txt")
MAX_Q = 8


def run_field(d, log):
    rfs_path = os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz")
    t0 = time.time()
    R = GComplex.load(rfs_path)
    log(f"\n==================== d={d}: SL_3(O_{{-{d}}}[1/p_2]) (max_q={MAX_Q}, loaded in {time.time() - t0:.2f}s) ====================")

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
        t_red = time.time() - t_c

        t_e = time.time()
        eq = equivariant_e1_page(T2_red, max_q=MAX_Q, p=2)
        t_eq = time.time() - t_e

        e2_q_ge_1 = {
            (col, q): dim
            for (col, q), dim in sorted(eq["e2_dims"].items())
            if q >= 1 and dim > 0
        }
        hat_h = {n: eq["total_dims"].get(n, 0) for n in range(MAX_Q + 1)}
        results[name] = (hat_h, e2_q_ge_1)

        log(f"  [{name}] T2_red={[T2_red.dimension(k) for k in range(T2_red.max_dim() + 1)]} ({t_red:.2f}s)")
        log(f"  [{name}] H_hat^0..{MAX_Q}(Gamma; F_2) = {hat_h} (equivariant E1/E2 in {t_eq:.2f}s)")
        log(f"  [{name}] Nonzero E_2^{{col, q>=1}} = {e2_q_ge_1}")

    log(f"\n  --- d={d}: Bruhat-Tits Euler characteristic chi_BT(H_hat^n) for n=0..{MAX_Q} ---")
    for n in range(MAX_Q + 1):
        d0 = results["Gamma_0"][0][n]
        d1 = results["Gamma_1"][0][n]
        d2 = results["Gamma_2"][0][n]
        dB = results["B"][0][n]
        chi = 3 * d0 - (2 * d1 + d2) + dB
        tag = "  [n > vcd=6 => H_hat^n == H^n]" if n >= 7 else ""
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
