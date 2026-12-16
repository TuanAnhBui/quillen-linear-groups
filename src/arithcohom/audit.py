#!/usr/bin/env python3
"""Audit shapes and GF(2) ranks of all d*.g differential matrices."""
import glob
import os

def gf2_rank(rows):
    """Compute the exact GF(2) rank of a 2D list of integer entries.

    Args:
        rows: Sequence of equal-length integer rows.

    Returns:
        Integer rank over GF(2).
    """
    if not rows or not rows[0]:
        return 0
    pivots = {}
    rank = 0
    for row in rows:
        r = 0
        for j, val in enumerate(row):
            if val & 1:
                r |= (1 << j)
        while r:
            b = r.bit_length() - 1
            if b in pivots:
                r ^= pivots[b]
            else:
                pivots[b] = r
                rank += 1
                break
    return rank

if __name__ == "__main__":
    REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    base_archive = os.path.join(REPO_ROOT, "archive", "Results", "Logfiles")
    folders = [
        "FullG0_G1", "FullG0_G1_Conj", "FullG1_G2",
        "TorsionG0_G1", "TorsionG0_G1_Conj", "TorsionG1_G2",
        "QuotientG0_G1", "QuotientG0_G1_Conj", "QuotientG1_G2",
    ]

    if os.path.isdir(base_archive):
        for folder in folders:
            print(f"=== archive: {folder} ===")
            for path in sorted(glob.glob(f"{base_archive}/{folder}/d*.g")):
                txt = open(path).read().strip().replace("return ", "").rstrip(";").strip()
                mat = eval(txt)
                nrows = len(mat)
                ncols = len(mat[0]) if nrows > 0 else 0
                print(f"  {os.path.basename(path)}: {nrows}x{ncols}, GF(2) rank = {gf2_rank(mat)}")

    print("=== results/ ===")
    for path in sorted(glob.glob("./results/d*.g") + glob.glob("./results/*/d*.g")):
        txt = open(path).read().strip().replace("return ", "").rstrip(";").strip()
        mat = eval(txt)
        nrows = len(mat)
        ncols = len(mat[0]) if nrows > 0 else 0
        print(f"  {os.path.basename(path)}: {nrows}x{ncols}, GF(2) rank = {gf2_rank(mat)}")
