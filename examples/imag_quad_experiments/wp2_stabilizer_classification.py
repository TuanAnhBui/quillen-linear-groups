"""WP2: Classify finite 2-torsion stabilizer types in T_2^{red}(Gamma) for d=1, 2, 7.

Inspects the GAP group IDs / orders of all cells in T_2^{red}(Gamma) for
Gamma in {Gamma_0, Gamma_1(p_2), Gamma_2(p_2), B(p_2)} (d=2, 7) and Gamma_0 (d=1),
to explain the universal dimension collapse dim(T_2^{red}) <= 2 and the
field-independent 2-cell stabilization E_2^{2,q}(T_2) = 5, 20, 45.
"""
import os
import sys
import time
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from sage.all import libgap
from arithcohom.gcomplex import GComplex
from arithcohom.torsion import reduce_torsion_subcomplex
from phase2_bruhat_tits import (
    _make_reps_gamma1,
    _make_reps_gamma2,
    _make_reps_borel,
    _in_gamma1,
    _in_gamma2,
    _in_borel,
)

DATA_DIR = os.path.join(REPO_ROOT, "data", "sl3_imag_quad")
OUT_PATH = os.path.join(os.path.dirname(__file__), "wp2_results.txt")


def _stab_signature(stab_set, n, cache):
    key = frozenset(stab_set)
    if key in cache:
        return cache[key]
    mats = [
        [[int(g[r * n + c]) for c in range(n)] for r in range(n)]
        for g in stab_set
    ]
    G = libgap.Group(mats)
    sz = int(G.Size())
    if sz < 2000 and sz not in (512, 1024, 1536):
        gid = tuple(int(x) for x in libgap.IdSmallGroup(G))
        desc = libgap.StructureDescription(G).sage()
        sig = (sz, gid, str(desc))
    else:
        sig = (sz, None, "large")
    cache[key] = sig
    return sig


def inspect_complex(name, C, cache, log):
    T2, _ = C.torsion_subcomplex(2)
    T2_red, _ = reduce_torsion_subcomplex(T2, p=2)
    n = T2_red.mat_size
    summary = []
    for col in range(T2_red.max_dim() + 1):
        cnt = Counter(_stab_signature(cell["stab_set"], n, cache) for cell in T2_red.levels[col])
        summary.append((col, dict(sorted(cnt.items()))))
    log(f"  [{name}] T2_red dims={[T2_red.dimension(k) for k in range(T2_red.max_dim() + 1)]}")
    for col, cnt in summary:
        log(f"    col={col}: {cnt}")


def main():
    cache = {}
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (1, 2, 7):
            t0 = time.time()
            R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
            log(f"\n==================== d={d} (loaded in {time.time() - t0:.2f}s) ====================")
            inspect_complex("Gamma_0", R, cache, log)
            if d in (2, 7):
                G1, _ = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
                G2, _ = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)
                B, _ = R.induce_subgroup(_make_reps_borel(), _in_borel)
                inspect_complex("Gamma_1", G1, cache, log)
                inspect_complex("Gamma_2", G2, cache, log)
                inspect_complex("B", B, cache, log)


if __name__ == "__main__":
    main()
