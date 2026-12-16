"""Reproduce 2-torsion stabilizer classification and torus LHS cohomology for SL_3(Z[i, 1/2]).

Uses only `arithcohom.gcomplex` and `arithcohom.e2_analysis` in pure SageMath (no GAP).
"""
import os
import sys
import time
from sage.all import GF, ZZ, Matrix, QuadraticField

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.e2_analysis import twisted_mod_p_cohomology, verify_2torsion_eigenspaces
from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key, unembed_gaussian_matrix


def _embed_3x3_to_6x6_key(mat3):
    M3 = Matrix(ZZ, mat3).inverse()
    M6 = Matrix(ZZ, 6, 6, 0)
    for r in range(3):
        for c in range(3):
            v = int(M3[r, c])
            M6[2 * r, 2 * c] = v
            M6[2 * r + 1, 2 * c + 1] = v
    return mat_to_key(M6)


def in_gamma1(k):
    return ((k[0] + k[1]) & 1) == 1 and ((k[12] + k[13]) & 1) == 0 and ((k[24] + k[25]) & 1) == 0


def in_gamma2(k):
    return in_gamma1(k) and ((k[26] + k[27]) & 1) == 0


def build_gs3_and_f2_module():
    """Construct G_{S_3} = (C_4 x C_4) rtimes S_3 (order 96) and its F_2^2 action."""
    F2 = GF(2)
    # S_3 elements as 2x2 integer matrices acting on Z^2 (and mod 2 on F_2^2)
    # Using right-to-left composition matching standard permutation action
    I2 = ((1, 0), (0, 1))
    s12 = ((0, 1), (1, 0))       # (1, 2): (a, b) -> (b, a)
    c123 = ((-1, 1), (-1, 0))    # (1, 2, 3): a -> -a-b, b -> a

    def mul2(A, B):
        return (
            (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
            (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
        )

    s3 = [I2]
    queue = [I2]
    while queue:
        cur = queue.pop()
        for gen in (s12, c123):
            nxt = mul2(cur, gen)
            if nxt not in s3:
                s3.append(nxt)
                queue.append(nxt)
    assert len(s3) == 6

    elts = []
    idx_map = {}
    for p_mat in s3:
        for a in range(4):
            for b in range(4):
                e = (a, b, p_mat)
                idx_map[e] = len(elts)
                elts.append(e)

    # Semidirect product: (v1, p1) * (v2, p2) = (v1 + p1 * v2, p1 * p2)
    N = len(elts)
    mul_table = [[0] * N for _ in range(N)]
    for i, (a1, b1, p1) in enumerate(elts):
        for j, (a2, b2, p2) in enumerate(elts):
            na = (a1 + p1[0][0] * a2 + p1[0][1] * b2) % 4
            nb = (b1 + p1[1][0] * a2 + p1[1][1] * b2) % 4
            np_mat = mul2(p1, p2)
            mul_table[i][j] = idx_map[(na, nb, np_mat)]

    action_mats = [
        Matrix(F2, 2, 2, [p_mat[0][0] % 2, p_mat[0][1] % 2, p_mat[1][0] % 2, p_mat[1][1] % 2])
        for (_, _, p_mat) in elts
    ]
    return N, mul_table, action_mats


def main():
    t0 = time.time()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    C0 = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_zi2", "SL3ON"))

    reps1 = [_embed_3x3_to_6x6_key(m) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [1, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, 1], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    ]]
    reps2 = [_embed_3x3_to_6x6_key(m) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 1, 1]],
    ]]

    C1, _ = C0.induce_subgroup(reps1, in_gamma1)
    C2, _ = C1.induce_subgroup(reps2, in_gamma2)

    K = QuadraticField(-1, "i")
    for name, C in [("Gamma_0", C0), ("Gamma_1", C1), ("Gamma_2", C2)]:
        c2_keys, v4_keys = C.collect_2_torsion_subgroups()
        c2_mats = [unembed_gaussian_matrix(k, K) for k in c2_keys]
        v4_mats = [(unembed_gaussian_matrix(a, K), unembed_gaussian_matrix(b, K)) for a, b in v4_keys]
        nc2, nv4 = verify_2torsion_eigenspaces(c2_mats, v4_mats)
        print(f"{name}: verified {nc2} C_2 involutions (1,2)-split, {nv4} V_4 pairs (1,1,1)-split", flush=True)

    N, mul_table, action_mats = build_gs3_and_f2_module()
    triv_mats = [Matrix(GF(2), 1, 1, [1])] * N
    dims_q02 = twisted_mod_p_cohomology(N, mul_table, triv_mats, p=2, max_deg=4)
    dims_q1 = twisted_mod_p_cohomology(N, mul_table, action_mats, p=2, max_deg=4)
    dims_lhs = [
        dims_q02[n] + (dims_q1[n - 1] if n >= 1 else 0) + (dims_q02[n - 2] if n >= 2 else 0)
        for n in range(5)
    ]
    print(f"\nH^n(G_{{S_3}}; F_2) for n=0..4: {dims_q02}", flush=True)
    print(f"H^n(G_{{S_3}}; F_2^2) for n=0..4: {dims_q1}", flush=True)
    print(f"E_2-collapse sum H^n(T_3(R) rtimes S_3; F_2) for n=0..4: {dims_lhs}", flush=True)
    print(f"PASSED in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
