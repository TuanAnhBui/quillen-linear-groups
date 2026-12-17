"""Phase 3d: Induced maps on equivariant E_2^{col, q}(T_2; F_2) for d=2 and d=7.

Computes the exact induced maps
    E_2^{col, q}(T_2(Gamma_0); F_2) -> E_2^{col, q}(T_2(P); F_2)
for P in {Gamma_1(p_2), Gamma_2(p_2), B(p_2)} and q = 0..5, verifying chain-map
commutativity F * d_1^{Gamma_0} == d_1^{P} * F at every (col, q).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.gcomplex import GComplex, mat_to_key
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
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3d_results.txt")


def _restrict_map_to_torsion(incl_sub, incl_par, cmap, rep_idx, rep_keys):
    """Restrict cellular map & coset rep keys from full complexes to T_2 subcomplexes."""
    inv_par = [
        {g_idx: t_idx for t_idx, g_idx in enumerate(incl_par[col])}
        for col in range(len(incl_par))
    ]
    t_map = []
    t_reps = []
    for col in range(len(incl_sub)):
        m_col = []
        r_col = []
        for h_full in incl_sub[col]:
            g_full = cmap[col][h_full]
            m_col.append(inv_par[col][g_full])
            r_col.append(rep_keys[rep_idx[col][h_full]])
        t_map.append(m_col)
        t_reps.append(r_col)
    return t_map, t_reps


def run_field(d, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: SL_3(O_{{-{d}}}[1/p_2]) (RFS loaded in {time.time() - t0:.2f}s) ====================")

    T2_0, incl_0 = R.torsion_subcomplex(2)
    log(f"  T2(Gamma_0) dims: {[T2_0.dimension(k) for k in range(T2_0.max_dim() + 1)]}")

    reps_1 = _make_reps_gamma1()
    reps_2 = _make_reps_gamma2()
    reps_B = _make_reps_borel()

    for name, reps, in_fn in (
        ("Gamma_1", reps_1, _in_gamma1),
        ("Gamma_2", reps_2, _in_gamma2),
        ("B", reps_B, _in_borel),
    ):
        t_s = time.time()
        rep_keys = [mat_to_key(r) for r in reps]
        C_sub, cmap, rep_idx = R.induce_subgroup(reps, in_fn, return_rep_indices=True)
        T2_sub, incl_sub = C_sub.torsion_subcomplex(2)
        t_map, t_reps = _restrict_map_to_torsion(incl_sub, incl_0, cmap, rep_idx, rep_keys)
        res = induced_map_equivariant_e1(T2_sub, T2_0, t_map, t_reps, max_q=5, p=2)
        elapsed = time.time() - t_s

        nonzero = {
            (col, q): (v["dim_tgt"], v["dim_src"], v["rank"])
            for (col, q), v in sorted(res.items())
            if v["dim_tgt"] > 0 or v["dim_src"] > 0
        }
        # Summarize injectivity / kernel per (col, q) where dim_tgt > 0
        ker_summary = {
            (col, q): v["dim_tgt"] - v["rank"]
            for (col, q), v in sorted(res.items())
            if v["dim_tgt"] > 0
        }
        log(f"  Gamma_0 -> {name} ({elapsed:.2f}s): T2_sub={[T2_sub.dimension(k) for k in range(T2_sub.max_dim() + 1)]}")
        log(f"    (col,q) -> (dim_0, dim_{name}, rank): {nonzero}")
        log(f"    Kernel dims on E_2^{{col,q}}(T_2(Gamma_0)): {ker_summary}")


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
