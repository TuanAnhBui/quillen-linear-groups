"""Phase 3b: Combined equivariant E_2-page bounds and R^* = Z/2 x Z centralizer bounds.

Combines Phase 2 (q = 0 quotient cohomology E_2^{col, 0}) and Phase 3 (q >= 1
equivariant torsion E_2^{col, q}) for Gamma in {Gamma_0, Gamma_1, Gamma_2, B}
over d = 2 and d = 7, and computes the S_3-invariant centralizer intersection
Hilbert series for T_3(R) when R^* = Z/2 x Z (no i in R^*).
"""
import ast
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from sage.all import GF, Matrix, PolynomialRing

PHASE2_TXT = os.path.join(os.path.dirname(__file__), "phase2_results.txt")
PHASE3_TXT = os.path.join(os.path.dirname(__file__), "phase3_results.txt")


def parse_phase2(path):
    """Return {d: {group_name: {s: dim_F2}}} for s=0..5."""
    data = {}
    cur_d = None
    with open(path) as f:
        for line in f:
            m = re.search(r"d=(\d+):", line)
            if m:
                cur_d = int(m.group(1))
                data[cur_d] = {}
            elif "Mod-2 induced Gamma_0 ->" in line and cur_d is not None:
                tgt = re.search(r"-> (\S+)", line).group(1)
                dct = ast.literal_eval(line.split(": ", 1)[1].strip())
                data[cur_d].setdefault("Gamma_0", {s: dct[s]["dim_0"] for s in dct})
                data[cur_d][tgt] = {s: dct[s]["dim_tgt"] for s in dct}
    return data


def parse_phase3(path):
    """Return {d: {group_name: {'hat': {...}, 'e2': {...}}}}."""
    data = {}
    cur_d = None
    with open(path) as f:
        for line in f:
            m = re.search(r"d=(\d+):", line)
            if m:
                cur_d = int(m.group(1))
                data[cur_d] = {}
            elif "H_hat^0..5(Gamma; F_2) =" in line and cur_d is not None:
                grp = re.search(r"\[([^\]]+)\]", line).group(1)
                hat_str = line.split("= ", 1)[1].split(" (equivariant")[0].strip()
                data[cur_d].setdefault(grp, {})["hat"] = ast.literal_eval(hat_str)
            elif "Nonzero E_2^{col, q>=1} =" in line and cur_d is not None:
                grp = re.search(r"\[([^\]]+)\]", line).group(1)
                e2_str = line.split("= ", 1)[1].strip()
                data[cur_d].setdefault(grp, {})["e2"] = ast.literal_eval(e2_str)
    return data


def t3_s3_invariants_z2_x_z(max_deg=10):
    """Compute dim_{F_2} H^*(T_3(R); F_2)^{S_3} for R^* = Z/2 x Z.

    Here H^*(R^*; F_2) = F_2[x] tensor Lambda(e) with deg(x) = 1, deg(e) = 1.
    For T_3(R) = (R^*)^2 (det=1), H^*(T_3(R); F_2) = F_2[x_1, x_2] tensor Lambda(e_1, e_2)
    with S_3 acting by standard 2D representation over F_2:
      s_1 (12): v_1 <-> v_2
      s_2 (23): v_1 -> v_1 + v_2, v_2 -> v_2 (since v_1 + v_2 + v_3 = 0).
    """
    F = GF(2)
    R = PolynomialRing(F, "x1,x2")
    x1, x2 = R.gens()

    def apply_poly(poly, sub1, sub2):
        return poly.subs({x1: sub1, x2: sub2})

    def apply_ext(mask, sub1_mask, sub2_mask):
        # mask in 0..3: bit 0 = e1, bit 1 = e2
        res = {0: 1}
        subs = [sub1_mask, sub2_mask]
        for bit in range(2):
            if (mask >> bit) & 1:
                new_res = {}
                for m, c in res.items():
                    for gbit in range(2):
                        if (subs[bit] >> gbit) & 1:
                            if not ((m >> gbit) & 1):
                                nm = m | (1 << gbit)
                                new_res[nm] = (new_res.get(nm, 0) + c) % 2
                res = {k: v for k, v in new_res.items() if v}
        return res

    dims = []
    for d in range(max_deg + 1):
        basis = []
        idx = {}
        for k in range(3):
            pdeg = d - k
            if pdeg < 0:
                continue
            for mask in range(4):
                if bin(mask).count("1") != k:
                    continue
                for a in range(pdeg + 1):
                    key = (a, pdeg - a, mask)
                    idx[key] = len(basis)
                    basis.append(key)
        dim = len(basis)
        if dim == 0:
            dims.append(0)
            continue

        # Build (g - I) for s1 = (12) and s2 = (23)
        rows = []
        gens = [
            # s1: (x1, x2) -> (x2, x1), (e1, e2) -> (e2, e1)
            (x2, x1, 0b10, 0b01),
            # s2: (x1, x2) -> (x1 + x2, x2), (e1, e2) -> (e1 + e2, e2)
            (x1 + x2, x2, 0b11, 0b10),
        ]
        for s_x1, s_x2, s_e1, s_e2 in gens:
            for col_i, (a, b, mask) in enumerate(basis):
                row = [F(0)] * dim
                row[col_i] += F(1)  # -I over GF(2)
                p_img = apply_poly(x1**a * x2**b, s_x1, s_x2)
                e_img = apply_ext(mask, s_e1, s_e2)
                for exp, coeff in p_img.dict().items():
                    if int(coeff) % 2 == 0:
                        continue
                    na, nb = exp[0], exp[1]
                    for nm, ec in e_img.items():
                        if ec % 2:
                            r_i = idx[(na, nb, nm)]
                            row[r_i] += F(1)
                rows.append(row)
        M = Matrix(F, rows)
        dims.append(dim - M.rank())
    return dims


def main():
    p2 = parse_phase2(PHASE2_TXT)
    p3 = parse_phase3(PHASE3_TXT)

    for d in (2, 7):
        print(f"\n=== d={d}: Equivariant E_2 Upper Bounds for H^n(Gamma; F_2) (n=0..5) ===")
        for grp in ("Gamma_0", "Gamma_1", "Gamma_2", "B"):
            q0 = p2[d][grp]
            e2 = p3[d][grp]["e2"]
            hat = p3[d][grp]["hat"]
            bounds = {}
            for n in range(6):
                tot = q0.get(n, 0)
                for q in range(1, n + 1):
                    col = n - q
                    tot += e2.get((col, q), 0)
                bounds[n] = tot
            print(f"  {grp:7s}: E2_bound={bounds}  |  H_hat={hat}")

    print("\n=== T_3(R)^{S_3} Mod-2 Cohomology Hilbert Series for R^* = Z/2 x Z (deg 0..10) ===")
    t3_dims = t3_s3_invariants_z2_x_z(max_deg=10)
    print(f"  dim H^n(T_3(R); F_2)^{{S_3}} (n=0..10) = {t3_dims}")


if __name__ == "__main__":
    main()
