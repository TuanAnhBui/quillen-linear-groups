"""Phase 3c: Run Phase 2 (quotient cohomology + induced maps) and Phase 3
(2-torsion reduction + equivariant E1/E2) on d=1: SL_3(Z[i, 1/(1+i)]).

Tests Conjectures 1, 2, and 4 on Q(i) and cross-checks against SL_3(Z[i, 1/2]).
Note: for d=1, p_2 = (1+i) has residue map a + b*i |-> (a + b) mod 2.
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from arithcohom.gcomplex import GComplex
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import equivariant_e1_page
from phase2_bruhat_tits import _make_reps_gamma1, _make_reps_gamma2, _make_reps_borel

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3_d1_results.txt")


def _entry_mod_1pi(k, r, c):
    """Residue of (r, c) entry a + b*i mod (1+i) is (a + b) mod 2."""
    return (k[2 * r * 6 + 2 * c] + k[2 * r * 6 + 2 * c + 1]) % 2


def _in_gamma1_d1(k):
    return _entry_mod_1pi(k, 1, 0) == 0 and _entry_mod_1pi(k, 2, 0) == 0


def _in_gamma2_d1(k):
    return _entry_mod_1pi(k, 2, 0) == 0 and _entry_mod_1pi(k, 2, 1) == 0


def _in_borel_d1(k):
    return (
        _entry_mod_1pi(k, 1, 0) == 0
        and _entry_mod_1pi(k, 2, 0) == 0
        and _entry_mod_1pi(k, 2, 1) == 0
    )


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        t0 = time.time()
        R = GComplex.load(os.path.join(DATA_DIR, "SL3O-1_RFS.pkl.gz"))
        log(f"=== d=1: SL_3(Z[i, 1/(1+i)]) (RFS loaded in {time.time() - t0:.2f}s) ===")
        log(f"  Gamma_0 dims: {[R.dimension(k) for k in range(R.max_dim() + 1)]}")

        t1 = time.time()
        G1, map_1_to_0 = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1_d1)
        G2, map_2_to_0 = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2_d1)
        B, map_B_to_0 = R.induce_subgroup(_make_reps_borel(), _in_borel_d1)
        log(f"  Induced Gamma_1, Gamma_2, B in {time.time() - t1:.2f}s:")
        log(f"    Gamma_1 dims: {[G1.dimension(k) for k in range(G1.max_dim() + 1)]}")
        log(f"    Gamma_2 dims: {[G2.dimension(k) for k in range(G2.max_dim() + 1)]}")
        log(f"    Borel B dims: {[B.dimension(k) for k in range(B.max_dim() + 1)]}")

        for name, C in (("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
            for deg in range(C.max_dim() + 1):
                for c in C.levels[deg]:
                    assert c["stab_set"] == c["rot_set"], f"{name} non-rigid at deg {deg}"

        # 1. Integral quotient cohomology H^0..5(X/G; Z)
        for name, C in (("Gamma_0", R), ("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
            invs = {}
            for s in range(6):
                nr_p, nc_p, r_p = C.cochain_boundary_dict(s - 1) if s > 0 else (0, C.dimension(0), {})
                nr_c, nc_c, r_c = C.cochain_boundary_dict(s)
                _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"d1_{name}_H{s}")
                invs[s] = tuple(Qs.invariants())
            log(f"  {name} H^0..5(X/G; Z) = {invs}")

        # 2. Mod-2 induced maps on quotient cohomology
        p2_q0 = {}
        for tgt_name, C_tgt, cmap in (("Gamma_1", G1, map_1_to_0), ("Gamma_2", G2, map_2_to_0), ("B", B, map_B_to_0)):
            res = induced_map_mod_p_from_gcomplex(C_tgt, R, cmap, p=2, degrees=range(6))
            summary = {
                s: {"dim_0": v["target_dim"], "dim_tgt": v["source_dim"], "rank": int(v["matrix"].rank())}
                for s, v in res.items()
            }
            p2_q0.setdefault("Gamma_0", {s: res[s]["target_dim"] for s in res})
            p2_q0[tgt_name] = {s: res[s]["source_dim"] for s in res}
            log(f"  Mod-2 induced Gamma_0 -> {tgt_name} (deg 0..5): {summary}")

        # 3. 2-torsion reduction & equivariant E1/E2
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

            hat_h = {n: eq["total_dims"].get(n, 0) for n in range(6)}
            e2_q_ge_1 = {
                (col, q): dim
                for (col, q), dim in sorted(eq["e2_dims"].items())
                if q >= 1 and dim > 0
            }
            bounds = {}
            for n in range(6):
                tot = p2_q0[name].get(n, 0)
                for q in range(1, n + 1):
                    tot += e2_q_ge_1.get((n - q, q), 0)
                bounds[n] = tot

            log(f"  [{name}] T2={T2_dims} -> T2_red={T2_red_dims} ({t_red:.2f}s)")
            log(f"  [{name}] H_hat^0..5 = {hat_h} | E2_bound = {bounds} ({t_eq:.2f}s)")
            log(f"  [{name}] Nonzero E_2^{{col, q>=1}} = {e2_q_ge_1}")


if __name__ == "__main__":
    main()
