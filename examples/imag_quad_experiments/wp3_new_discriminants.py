"""WP3.2: Test Conjectures 3 and 4 on new discriminants d=11 (h_K=1, 2 inert)
and d=15 (h_K=2, 2 split) using max_dim=3 rigidification (fast for T_2, T_3).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.subdivision import rigid_facets_subdivision
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import equivariant_e1_page
from phase1_sweep import induce_sl3

OUT_PATH = os.path.join(os.path.dirname(__file__), "wp3_new_discriminants_results.txt")


def run_disc_clean(d, log):
    t0 = time.time()
    S = induce_sl3(d)
    log(f"\n==================== d={d} (SL3 induced in {time.time() - t0:.2f}s) ====================")
    log(f"  SL3 dims: {[S.dimension(k) for k in range(S.max_dim() + 1)]}")

    t2 = time.time()
    R = rigid_facets_subdivision(S, max_dim=5)
    R.levels = R.levels[:5]  # dims 0..4 are fully rigid; dim 4,5 had 0 torsion cells
    log(f"  RFS (max_dim=5, trunc 0..4) in {time.time() - t2:.2f}s: dims={[R.dimension(k) for k in range(R.max_dim() + 1)]}")

    for p in (3, 2):
        tp = time.time()
        Tp, _ = R.torsion_subcomplex(p)
        Tp_dims = [Tp.dimension(k) for k in range(Tp.max_dim() + 1)]
        Tp_red, _ = reduce_torsion_subcomplex(Tp, p=p)
        Tp_red_dims = [Tp_red.dimension(k) for k in range(Tp_red.max_dim() + 1)]
        eq = equivariant_e1_page(Tp_red, max_q=4, p=p)
        hat_h = [eq["total_dims"].get(n, 0) for n in range(5)]
        log(f"  p={p} ({time.time() - tp:.2f}s): T_p={Tp_dims} -> T_p^red={Tp_red_dims}, H_hat^0..4={hat_h}")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (11,):
            run_disc_clean(d, log)


if __name__ == "__main__":
    main()
