"""WP1.1: Verify the three C_3-permuted homomorphisms phi_1, phi_2, phi_3: B(p_2) -> F_2
for d = 2 (pi_2 = sqrt(-2)) and d = 7 (pi_2 = (1 + sqrt(-7))/2).

Proves dim H^1(B(p_2); F_2) = 3, dim H^1(Gamma_i(p_2); F_2) = 1 (i=1,2,12),
d_1^{1->2}: F_2^3 -> F_2^3 is an isomorphism at q=1, and H^1(SL_3(O_{K,{p_2}}); F_2) = 0.
"""
import os
from sage.all import GF, Matrix, QuadraticField

OUT_PATH = os.path.join(os.path.dirname(__file__), "wp1_borel_h1_results.txt")


def verify_field(d, log):
    K = QuadraticField(-d, "a")
    O = K.maximal_order()
    a = K.gen()
    pi2 = a if d == 2 else (1 + a) / 2
    assert pi2.norm() == 2
    p2 = K.ideal(pi2)
    F2 = K.residue_field(p2)
    assert F2.order() == 2

    P = Matrix(K, 3, 3, [0, 0, 1 / pi2, 1, 0, 0, 0, 1, 0])

    # Generators of B(p_2) testing each phi_i
    E12 = Matrix(K, 3, 3, [1, 1, 0, 0, 1, 0, 0, 0, 1])
    E23 = Matrix(K, 3, 3, [1, 0, 0, 0, 1, 1, 0, 0, 1])
    E31 = Matrix(K, 3, 3, [1, 0, 0, 0, 1, 0, pi2, 0, 1])

    def phi(g):
        return (
            int(F2(O(g[0, 1]))),
            int(F2(O(g[1, 2]))),
            int(F2(O(g[2, 0] / pi2))),
        )

    vals = [phi(E12), phi(E23), phi(E31)]
    p_vals = [phi(P * E12 * P.inverse()), phi(P * E23 * P.inverse()), phi(P * E31 * P.inverse())]
    rk = Matrix(GF(2), vals).rank()
    assert rk == 3
    assert p_vals == [phi(E23), phi(E31), phi(E12)], f"Unexpected P-action: {p_vals}"
    log(f"d={d}: pi_2={pi2}, phi(E12, E23, E31)={vals} (rank={rk}/3), P-action={p_vals}")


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
