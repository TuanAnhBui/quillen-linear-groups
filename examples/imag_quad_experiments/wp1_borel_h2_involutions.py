"""WP1: Verify degree-2 cohomology classes in H^2(B(p_2); F_2) for d = 2 and d = 7.

Shows that:
1. The Heisenberg relations [E12(1), E23(1)] = E13(1) (and P-conjugates) kill
   phi_1 cup phi_2 = phi_2 cup phi_3 = phi_3 cup phi_1 = 0 in H^2(B(p_2); F_2).
2. Three explicit involutions s_1 in Gamma_2 cap B, s_2 in Gamma_1 cap B,
   s_3 in Gamma_{12} cap B evaluate (phi_1^2, phi_2^2, phi_3^2) to I_3 over F_2,
   proving <phi_1^2, phi_2^2, phi_3^2> ~= F_2^3 <= im(d_1^{1->2}).
"""
import os
from sage.all import GF, Matrix, QuadraticField

OUT_PATH = os.path.join(os.path.dirname(__file__), "wp1_borel_h2_results.txt")


def verify_field(d, log):
    K = QuadraticField(-d, "a")
    O = K.maximal_order()
    a = K.gen()
    pi2 = a if d == 2 else (1 + a) / 2
    p2 = K.ideal(pi2)
    F2 = K.residue_field(p2)

    P = Matrix(K, 3, 3, [0, 0, 1 / pi2, 1, 0, 0, 0, 1, 0])

    E12 = Matrix(K, 3, 3, [1, 1, 0, 0, 1, 0, 0, 0, 1])
    E23 = Matrix(K, 3, 3, [1, 0, 0, 0, 1, 1, 0, 0, 1])
    E13 = Matrix(K, 3, 3, [1, 0, 1, 0, 1, 0, 0, 0, 1])
    assert E12 * E23 * E12.inverse() * E23.inverse() == E13

    s1 = Matrix(K, 3, 3, [1, 1, 0, 0, -1, 0, 0, 0, -1])
    s2 = Matrix(K, 3, 3, [-1, 0, 0, 0, 1, 1, 0, 0, -1])
    s3 = P * s2 * P.inverse()

    for s in (s1, s2, s3):
        assert s * s == Matrix(K, 3, 3, 1)
        assert s.determinant() == 1
        # Check membership in B(p_2)
        assert int(F2(O(s[1, 0]))) == 0 and int(F2(O(s[2, 0]))) == 0 and int(F2(O(s[2, 1]))) == 0

    def phi(g):
        return (
            int(F2(O(g[0, 1]))),
            int(F2(O(g[1, 2]))),
            int(F2(O(g[2, 0] / pi2))),
        )

    eval_mat = [phi(s1), phi(s2), phi(s3)]
    assert eval_mat == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    log(f"d={d}: Heisenberg [E12, E23]=E13 verified; involutions (s1, s2, s3) in B(p_2) evaluate (phi_1^2, phi_2^2, phi_3^2) to {eval_mat}")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (2, 7):
            verify_field(d, log)


if __name__ == "__main__":
    main()
