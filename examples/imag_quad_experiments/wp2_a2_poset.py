"""WP2/WP3: Extract the A_2(Gamma_0) poset (conjugacy classes of C_2 and V_4)
from the rigidified 2-torsion subcomplex T_2(Gamma_0) for d = 1, 2, 7.
"""
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from sage.all import libgap
from arithcohom.gcomplex import GComplex

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "wp2_a2_poset_results.txt")


def _analyze_a2(d, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    T2, _ = R.torsion_subcomplex(2)
    n = T2.mat_size

    # Collect all unique vertex stabilizers in T2 (0-cells)
    # By Bruhat-Tits / fixed-point property, every finite 2-subgroup of Gamma_0
    # fixes a vertex of X, hence is conjugate into some 0-cell stabilizer of T2.
    c2_reps = []
    v4_reps = []
    seen_stabs = set()
    for cell in T2.levels[0]:
        key = frozenset(cell["stab_set"])
        if key in seen_stabs:
            continue
        seen_stabs.add(key)
        mats = [
            [[int(g[r * n + c]) for c in range(n)] for r in range(n)]
            for g in cell["stab_set"]
        ]
        G = libgap.Group(mats)
        for cc in libgap.ConjugacyClassesSubgroups(G):
            H = libgap.Representative(cc)
            sz = int(H.Size())
            if sz == 2:
                c2_reps.append(H)
            elif sz == 4 and bool(H.IsElementaryAbelian()):
                v4_reps.append(H)

    # Note: reps from different 0-cell stabilizers may be conjugate in Gamma_0;
    # here we report local counts across distinct 0-cell stabilizers and traces.
    c2_traces = {}
    for H in c2_reps:
        elts = [e for e in H.Elements() if int(e.Order()) == 2]
        tr = int(libgap.TraceMat(elts[0]))
        c2_traces[tr] = c2_traces.get(tr, 0) + 1

    log(f"d={d} ({time.time() - t0:.2f}s): distinct T2 vertex stabs={len(seen_stabs)}, local C2 classes={len(c2_reps)} (traces={c2_traces}), local V4 classes={len(v4_reps)}")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (1, 2, 7):
            _analyze_a2(d, log)


if __name__ == "__main__":
    main()
