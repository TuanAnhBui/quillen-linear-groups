"""Phase 1 sweep: 6D rigidification, torsion reduction, and Farrell-Tate E_1/E_2
for SL_3(O_{-d}) across d in {1, 2, 3, 7, 11}.
"""
import os
import signal
import sys
import time

from sage.all import ZZ, Matrix, QuadraticField

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import GComplex, load_hap_gcomplex, mat_to_key
from arithcohom.subdivision import rigid_facets_subdivision
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import equivariant_e1_page


GDIR = "/opt/homebrew/Cellar/gap/4.13.0/libexec/pkg/hap/lib/Perturbations/Gcomplexes"
SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/sl3_imag_quad"))
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase1_results.txt")


class StepTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise StepTimeout("Step timed out")


def induce_sl3(d):
    """Load GL3O-dHAP.gz and induce SL_3(O_{-d})."""
    path = os.path.join(GDIR, f"GL3O-{d}HAP.gz")
    G = load_hap_gcomplex(path)
    K = QuadraticField(-d, "w")
    w = K.gen()
    I6 = Matrix(ZZ, 6, 6, 1)

    if d == 1:
        B_u = Matrix(ZZ, 2, 2, [0, -1, 1, 0])
        reps = [mat_to_key(I6)]
        for k_pow in range(1, 4):
            U = Matrix(ZZ, 6, 6, 1)
            U[0:2, 0:2] = B_u ** k_pow
            reps.append(mat_to_key(U))
        om = w
    elif d == 3:
        # Order-6 unit -(1+sqrt(-3))/2 or (1-sqrt(-3))/2: [0, 1, -1, 1] has charpoly x^2 - x + 1
        B_u = Matrix(ZZ, 2, 2, [0, 1, -1, 1])
        reps = [mat_to_key(I6)]
        for k_pow in range(1, 6):
            U = Matrix(ZZ, 6, 6, 1)
            U[0:2, 0:2] = B_u ** k_pow
            reps.append(mat_to_key(U))
        om = (1 + w) / 2
    else:
        D6 = Matrix(ZZ, 3, 3, [-1, 0, 0, 0, 1, 0, 0, 0, 1]).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))
        reps = [mat_to_key(I6), mat_to_key(D6)]
        om = (1 + w) / 2 if d % 4 == 3 else w

    def in_SL(k):
        M = Matrix(K, 3, 3, [k[2 * r * 6 + 2 * c] + k[2 * r * 6 + 2 * c + 1] * om for r in range(3) for c in range(3)])
        return M.det() == 1

    try:
        S, _ = G.induce_subgroup(reps, in_SL)
    except Exception:
        om2 = w if om != w else (-1 + w) / 2
        S, _ = G.induce_subgroup(
            reps,
            lambda k: Matrix(K, 3, 3, [k[2 * r * 6 + 2 * c] + k[2 * r * 6 + 2 * c + 1] * om2 for r in range(3) for c in range(3)]).det() == 1,
        )
    return S


def main():
    signal.signal(signal.SIGALRM, _alarm_handler)
    args = sys.argv[1:]
    save_only = "--save-only" in args
    if save_only:
        args.remove("--save-only")
    mode = "a" if args and args[0] == "--append" else "w"
    if args and args[0] == "--append":
        args = args[1:]
    d_list = [int(x) for x in args] if args else [1, 2, 3, 7, 11]
    with open(OUT_PATH, mode) as out_f:
        def log(msg):
            print(msg, flush=True)
            if not save_only:
                out_f.write(msg + "\n")
                out_f.flush()

        for d in d_list:
            save_path = os.path.join(SAVE_DIR, f"SL3O-{d}_RFS.pkl.gz")
            if os.path.exists(save_path):
                t0 = time.time()
                R = GComplex.load(save_path)
                log(f"\n=== d={d}: Loaded cached {os.path.basename(save_path)} in {time.time() - t0:.2f}s: dims={[R.dimension(k) for k in range(R.max_dim() + 1)]} ===")
            else:
                t_load = time.time()
                S = induce_sl3(d)
                log(f"\n=== d={d}: SL_3(O_{{-{d}}}) orig dims={[S.dimension(k) for k in range(S.max_dim() + 1)]} (loaded in {time.time() - t_load:.2f}s) ===")

                signal.alarm(1800)  # 30 minutes per field for RFS
                t0 = time.time()
                try:
                    R = rigid_facets_subdivision(S)
                    signal.alarm(0)
                    dt = time.time() - t0
                    R.save(save_path)
                    log(f"  RFS DONE in {dt:.2f}s (saved to {os.path.basename(save_path)}): dims={[R.dimension(k) for k in range(R.max_dim() + 1)]}")
                except StepTimeout:
                    signal.alarm(0)
                    log(f"  RFS TIMED OUT at {time.time() - t0:.2f}s (1800s limit)")
                    continue

            if save_only:
                continue

            for p in (2, 3, 5, 7):
                signal.alarm(600)
                tp = time.time()
                try:
                    T, st = reduce_torsion_subcomplex(R, p)
                    if not any(st["reduced_dims"]):
                        signal.alarm(0)
                        continue
                    ss = equivariant_e1_page(T, max_q=4, p=p)
                    signal.alarm(0)
                    ft = [ss["total_dims"][q] for q in range(5)]
                    log(f"  p={p}: {st['orig_dims']} -> {st['reduced_dims']} (collapsed={st['collapsed']}, merged={st['merged']}), FT deg 0..4={ft} in {time.time() - tp:.2f}s")
                except StepTimeout:
                    signal.alarm(0)
                    log(f"  p={p}: TIMED OUT at {time.time() - tp:.2f}s (600s limit)")


if __name__ == "__main__":
    main()
