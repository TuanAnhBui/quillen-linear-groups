#!/usr/bin/env python3
"""Compute E2^{0,q} = ker(d1^{0->1}) and check im(CA) + im(CB) over GF(2)."""
import os
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BASE = os.path.join(REPO_ROOT, "archive", "Results", "Logfiles")

def load_g(path):
    """Load a GAP-formatted matrix file (`return [[...]];`) as a mod-2 NumPy array.

    Args:
        path: Path to a GAP `.g` file returning a nested list of integers.

    Returns:
        2D NumPy integer array reduced modulo 2.
    """
    txt = open(path).read().strip().replace("return ", "").rstrip(";").strip()
    m = eval(txt)
    return np.array(m, dtype=int) % 2 if m else np.zeros((0, 0), dtype=int)

def gf2_rank(mat):
    """Compute the exact GF(2) rank of a 0/1 matrix using bitset elimination.

    Args:
        mat: 2D NumPy integer array (entries reduced mod 2).

    Returns:
        Integer rank over GF(2).
    """
    if mat.size == 0:
        return 0
    pivots = {}
    rank = 0
    for row in mat:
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

def build_d1_01(A, B):
    """Assemble the 3x3 cyclic block differential d_1^{0->1} from vertex-to-edge maps A, B.

    Args:
        A: 2D NumPy array for the first vertex-to-edge induced map.
        B: 2D NumPy array for the conjugate vertex-to-edge induced map.

    Returns:
        Block matrix `[[A, B, 0], [0, A, B], [B, 0, A]]` reduced modulo 2.
    """
    r, c = A.shape
    Z = np.zeros((r, c), dtype=int)
    return np.vstack([
        np.hstack([A, B, Z]),
        np.hstack([Z, A, B]),
        np.hstack([B, Z, A]),
    ]) % 2


def verify_2torsion_eigenspaces(c2_mats, v4_pairs):
    """Verify eigenspace splitting of 3x3 involutions and Klein four-subgroups.

    Checks that every `C_2` matrix `M` satisfies `M^2 = I`, `det(M) = 1`, and has
    (+1, -1)-eigenspace dimensions `(1, 2)`, and that every commuting `V_4` pair
    `(A, B)` has three 1-dimensional simultaneous eigenspaces.

    Args:
        c2_mats: Iterable of 3x3 Sage matrices representing `C_2` involutions.
        v4_pairs: Iterable of `(A, B)` pairs of 3x3 Sage matrices generating `C_2 x C_2`.

    Returns:
        Tuple `(len(c2_mats), len(v4_pairs))` upon successful verification.
    """
    c2_list = list(c2_mats)
    v4_list = list(v4_pairs)
    for M in c2_list:
        assert M ** 2 == 1 and M.det() == 1, f"Invalid involution: M^2={M**2}, det={M.det()}"
        lp = (M - 1).right_kernel_matrix()
        lm = (M + 1).right_kernel_matrix()
        assert lp.nrows() == 1 and lm.nrows() == 2, (
            f"Unexpected C_2 eigenspace ranks: ({lp.nrows()}, {lm.nrows()})"
        )
    for A, B in v4_list:
        assert A ** 2 == 1 and B ** 2 == 1 and A * B == B * A and A != B, "Invalid V_4 pair"
        e1 = ((1 + A) * (1 - B)).column_space().basis_matrix()
        e2 = ((1 - A) * (1 + B)).column_space().basis_matrix()
        e3 = ((1 - A) * (1 - B)).column_space().basis_matrix()
        assert e1.nrows() == 1 and e2.nrows() == 1 and e3.nrows() == 1, (
            f"Unexpected V_4 eigenspace ranks: ({e1.nrows()}, {e2.nrows()}, {e3.nrows()})"
        )
    return len(c2_list), len(v4_list)


def _reduce_gf_p(vec_dict, pivots, p):
    """Reduce a sparse GF(p) vector in-place against an echelonized pivot dict."""
    while vec_dict:
        col = min(vec_dict)
        val = vec_dict[col] % p
        if val == 0:
            del vec_dict[col]
            continue
        if col not in pivots:
            return col, val
        piv_row = pivots[col]
        for pc, pv in piv_row.items():
            nv = (vec_dict.get(pc, 0) - val * pv) % p
            if nv:
                vec_dict[pc] = nv
            else:
                vec_dict.pop(pc, None)
    return None, 0


def twisted_mod_p_cohomology(group_order, mul_table, action_mats, p, max_deg):
    """Compute dim H^n(G; V) for n = 0..max_deg via a minimal free GF(p)[G]-resolution.

    Builds a minimal free GF(p)[G]-resolution `P_* -> GF(p)` of the trivial
    module by iteratively finding minimal GF(p)[G]-generators of `ker(d_{k-1})`,
    then evaluates `Hom_{GF(p)[G]}(P_*, V)` using `action_mats`.

    Args:
        group_order: Order `N` of finite group `G` (elements indexed `0..N-1`,
            with `0` as the identity).
        mul_table: `N x N` nested list where `mul_table[g][h]` is `g * h`.
        action_mats: List of `N` Sage matrices over `GF(p)` of shape `d_V x d_V`
            giving the left action of each group element on `V`.
        p: Prime modulus.
        max_deg: Maximum cohomological degree `n` to compute.

    Returns:
        List `[dim H^0(G; V), ..., dim H^{max_deg}(G; V)]` of integers.
    """
    from sage.all import GF, Matrix

    F = GF(p)
    N = group_order
    d_v = action_mats[0].nrows()

    # Step 1: Build minimal free GF(p)[G]-resolution P_0 <- P_1 <- ... <- P_{max_deg+1}
    # d_0 = augmentation epsilon: GF(p)[G] -> GF(p)
    ranks = [1]
    res_gens = []  # res_gens[k] = list of generator vectors in P_k (for d_{k+1}: P_{k+1} -> P_k)
    d_curr = Matrix(F, 1, N, [1] * N)

    for _deg in range(max_deg + 1):
        r_prev = ranks[-1]
        ker_rows = d_curr.right_kernel_matrix().rows()
        ker_dim = len(ker_rows)
        if ker_dim == 0:
            ranks.append(0)
            res_gens.append([])
            d_curr = Matrix(F, 0, 0)
            continue

        pivots = {}
        span_dim = 0
        gens = []
        for row in ker_rows:
            if span_dim == ker_dim:
                break
            vec = {idx: int(val) % p for idx, val in enumerate(row) if int(val) % p != 0}
            col, val = _reduce_gf_p(vec, pivots, p)
            if col is None:
                continue

            # New GF(p)[G]-generator: save its sparse coordinates in P_{deg}
            gen_sparse = [(idx, int(v) % p) for idx, v in enumerate(row) if int(v) % p != 0]
            gens.append(gen_sparse)

            # Saturate pivots with the G-orbit {g * gen : g in G}
            for g in range(N):
                g_vec = {}
                mul_g = mul_table[g]
                for idx, coeff in gen_sparse:
                    b, h = divmod(idx, N)
                    g_vec[b * N + mul_g[h]] = coeff
                pcol, pval = _reduce_gf_p(g_vec, pivots, p)
                if pcol is not None:
                    inv_pval = pow(pval, -1, p)
                    pivots[pcol] = {c: (v * inv_pval) % p for c, v in g_vec.items()}
                    span_dim += 1

        r_next = len(gens)
        ranks.append(r_next)
        res_gens.append(gens)

        # Assemble d_{deg+1}: P_{deg+1} -> P_{deg} of size (r_prev * N) x (r_next * N)
        entries = {}
        for j, gen_sparse in enumerate(gens):
            for g in range(N):
                mul_g = mul_table[g]
                col_idx = j * N + g
                for idx, coeff in gen_sparse:
                    b, h = divmod(idx, N)
                    entries[(b * N + mul_g[h], col_idx)] = coeff
        d_curr = Matrix(F, r_prev * N, r_next * N, entries, sparse=False)

    # Step 2: Assemble coboundary matrices delta^k: V^{r_k} -> V^{r_{k+1}} and compute ranks
    delta_ranks = []
    for k in range(max_deg + 1):
        r_k = ranks[k]
        r_kp1 = ranks[k + 1]
        if r_k == 0 or r_kp1 == 0 or d_v == 0:
            delta_ranks.append(0)
            continue
        delta = Matrix(F, r_kp1 * d_v, r_k * d_v, sparse=False)
        for j, gen_sparse in enumerate(res_gens[k]):
            # Sum c_{j, b, g} * act[g] into block (j, b)
            block_mats = {}
            for idx, coeff in gen_sparse:
                b, g = divmod(idx, N)
                if b not in block_mats:
                    block_mats[b] = coeff * action_mats[g]
                else:
                    block_mats[b] = block_mats[b] + coeff * action_mats[g]
            for b, bm in block_mats.items():
                delta[j * d_v:(j + 1) * d_v, b * d_v:(b + 1) * d_v] = bm
        delta_ranks.append(delta.rank())

    cohom_dims = []
    for n in range(max_deg + 1):
        rk_prev = delta_ranks[n - 1] if n > 0 else 0
        cohom_dims.append(ranks[n] * d_v - delta_ranks[n] - rk_prev)
    return cohom_dims


if __name__ == "__main__":
    print("=== E2^{0, q} = ker(d1^{0->1}) ===")
    for name, d0, d1, degs in [
        ("Full (X)", "FullG0_G1", "FullG0_G1_Conj", [0, 3, 4]),
        ("Torsion (Xs)", "TorsionG0_G1", "TorsionG0_G1_Conj", [0, 1, 2]),
        ("Quotient (X, Xs)", "QuotientG0_G1", "QuotientG0_G1_Conj", [2, 3, 4]),
    ]:
        print(f"-- {name} --")
        for deg in degs:
            A = load_g(f"{BASE}/{d0}/d{deg}.g").T
            B = load_g(f"{BASE}/{d1}/d{deg}.g").T
            D01 = build_d1_01(A, B)
            rk = gf2_rank(D01)
            ker = D01.shape[1] - rk
            print(f"  deg {deg}: D01 shape={D01.shape}, rank={rk}, dim E2^(0,{deg})={ker}")

    print("\n=== Compatibility check: im(CA) vs im(CB) ===")
    for deg in [0, 1, 2]:
        A = load_g(f"{BASE}/TorsionG0_G1/d{deg}.g").T
        B = load_g(f"{BASE}/TorsionG0_G1_Conj/d{deg}.g").T
        C = load_g(f"{BASE}/TorsionG1_G2/d{deg}.g").T
        CA, CB = (C @ A) % 2, (C @ B) % 2
        print(f"  Torsion deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")

    for deg in [2, 3, 4, 5]:
        A = load_g(f"{BASE}/QuotientG0_G1/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
        B = load_g(f"{BASE}/QuotientG0_G1_Conj/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
        C = load_g(f"{BASE}/QuotientG1_G2/d{deg}.g").T
        CA, CB = (C @ A) % 2, (C @ B) % 2
        print(f"  Quotient deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")

    for deg in [3, 4, 5]:
        A = load_g(f"{BASE}/FullG0_G1/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
        B = load_g(f"{BASE}/FullG0_G1_Conj/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
        C = load_g(f"./results/sl3_zi2/d{deg}.g").T
        CA, CB = (C @ A) % 2, (C @ B) % 2
        print(f"  Full deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")
