"""Phase 3f: Integral induced maps Gamma_1 -> B and Gamma_2 -> B at s=3, 4, 5
for d=2 and d=7, checking 2-adic torsion preservation/obstructions in H^4(X/B; Z).
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from sage.all import ZZ, Matrix, vector
from arithcohom.gcomplex import GComplex
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts, lift_to_full
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
    _sl3_f2_lifts,
)
from phase3e_parahoric_to_borel import _right_reps_subgroup

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase3f_results.txt")


def _integral_induced_map(C_sub, C_par, cmap, s, label_prefix):
    """Compute exact integral induced map H^s(C_par; Z) -> H^s(C_sub; Z)."""
    nr_pt, nc_pt, r_pt = C_par.cochain_boundary_dict(s - 1) if s > 0 else (0, C_par.dimension(0), {})
    nr_ct, nc_ct, r_ct = C_par.cochain_boundary_dict(s)
    fc_t, piv_t, fcT_t, pivT_t, Q_t = compute_cohom_basis_from_dicts(
        nr_pt, nc_pt, r_pt, nr_ct, nc_ct, r_ct, label=f"{label_prefix}_par_H{s}"
    )

    nr_ps, nc_ps, r_ps = C_sub.cochain_boundary_dict(s - 1) if s > 0 else (0, C_sub.dimension(0), {})
    nr_cs, nc_cs, r_cs = C_sub.cochain_boundary_dict(s)
    fc_s, piv_s, fcT_s, pivT_s, Q_s = compute_cohom_basis_from_dicts(
        nr_ps, nc_ps, r_ps, nr_cs, nc_cs, r_cs, label=f"{label_prefix}_sub_H{s}"
    )

    nr_f, nc_f, rows_f = C_sub.induced_map_dict(cmap, s, C_par)
    f_mat = Matrix(ZZ, nr_f, nc_f, {(r, c): v for r, cols in rows_f.items() for c, v in cols.items()}, sparse=True)

    inv_par = tuple(Q_t.invariants())
    inv_sub = tuple(Q_s.invariants())
    rows_out = []
    for idx, g in enumerate(Q_t.gens()):
        v_full = lift_to_full(g.lift(), fcT_t, pivT_t, fc_t, nr_f)
        img_full = v_full * f_mat
        w = list(img_full)
        for pc, pv, pcols in piv_s:
            if w[pc] != 0:
                fac = w[pc] * pv
                for c, v in pcols.items():
                    w[c] -= fac * v
        w_free_cT = vector(ZZ, [w[fc_s[c]] for c in fcT_s])
        coords = Q_s.coordinate_vector(Q_s(w_free_cT))
        rows_out.append((int(inv_par[idx]), [int(x) for x in coords]))

    return inv_par, inv_sub, rows_out


def run_field(d, sl3_lifts, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: Integral Gamma_1,2 -> B (loaded in {time.time() - t0:.2f}s) ====================")

    G1, _ = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
    G2, _ = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)

    reps_1B = _right_reps_subgroup(_in_gamma1, _in_borel, sl3_lifts)
    reps_2B = _right_reps_subgroup(_in_gamma2, _in_borel, sl3_lifts)

    B_from_1, map_B1 = G1.induce_subgroup(reps_1B, _in_borel)
    B_from_2, map_B2 = G2.induce_subgroup(reps_2B, _in_borel)

    for name, C_sub, C_par, cmap in (
        ("Gamma_1 -> B", B_from_1, G1, map_B1),
        ("Gamma_2 -> B", B_from_2, G2, map_B2),
    ):
        for s in (3, 4, 5):
            inv_par, inv_sub, rows_out = _integral_induced_map(C_sub, C_par, cmap, s, f"d{d}_{name[:7]}")
            log(f"  [{name}] H^{s}: {inv_par} -> {inv_sub}")
            # Summarize 2-primary / torsion images and free rank
            n_tors_sub = sum(1 for x in inv_sub if x > 0)
            tors_cols_even = []
            for j in range(n_tors_sub):
                if inv_sub[j] % 2 == 0:
                    vals = [row[j] % 2 for _, row in rows_out]
                    if all(v == 0 for v in vals):
                        tors_cols_even.append((j, inv_sub[j]))
            free_rows = [row[n_tors_sub:] for order, row in rows_out if order == 0]
            free_rk = Matrix(ZZ, free_rows).rank() if free_rows else 0
            log(f"    free_rk={free_rk}/{len(free_rows)}, even-torsion target coords all 0 mod 2: {tors_cols_even}")
            for idx, (order, row) in enumerate(rows_out):
                log(f"    gen {idx} (ord={order}): {row}")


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
