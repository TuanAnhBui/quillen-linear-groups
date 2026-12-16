#!/usr/bin/env python3
"""Verify GL3(Z[i, 1/2]) s=4 structural bounds and centralizer intersection identities."""
import numpy as np

# Computed H^4 induced maps from tmp_int_conj and tmp_int_g1g2:
# A4: H^4(Gamma0; Z) -> H^4(Gamma1; Z), natural
A4_tors = np.array([[3, 3, 20]], dtype=int)          # mod (8, 8, 24)
A4_free = np.array([[1, 19, -4]], dtype=int)         # in Z^3

# B4: H^4(Gamma0; Z) -> H^4(Gamma1'; Z), conjugate
B4_tors = np.array([[5, 1, 2]], dtype=int)           # mod (8, 8, 24)
B4_free = np.array([[-25, 3, 4]], dtype=int)         # in Z^3

# C4: H^4(Gamma1; Z) -> H^4(Gamma2; Z) = Z/4 + (Z/8)^5 + Z^5
C4_tors = np.array([
    [0, 1, 0, 1, 1, 0],
    [2, 6, 5, 0, 6, 7],
    [0, 0, -3, 0, 0, 0],
], dtype=int)
C4_free = np.array([
    [3, -14, -7, 22, -27],
    [0, -2, -1, 3, -1],
    [0, -16, -8, 25, -7],
], dtype=int)

print("=== 1. GL3(R) s=4 Free-Part Checks ===")
print("A4_free =", A4_free[0], "gcd =", np.gcd.reduce(A4_free[0]))
print("B4_free =", B4_free[0], "gcd =", np.gcd.reduce(B4_free[0]))
print("C4_free rank over Q:", np.linalg.matrix_rank(C4_free), "/ 3")

print("\n=== 2. GL3(R) s=4 Torsion Z/4-Preservation Check ===")
z4_coords = C4_tors[:, 0] % 4
print("Z/4-coordinates of C4_tors:", z4_coords, "-> all even?", np.all(z4_coords % 2 == 0))

print("\n=== 3. GL3(R) Euler Characteristic Table for (r8, r0) in {1,3,5}^2 ===")
for r8 in [1, 3, 5]:
    chi2 = 3 - 9 + (2 + 3 * r8)
    print(f"r8={r8}: chi_2(C_tors) = {chi2:+d}, min |H^1(C_tors)| >= 2^{max(0, 1 - chi2)}")

print("\n=== 4. Centralizer Intersection Hilbert Series Identity ===")
sl3_inter = [1, 0, 0, 2, 1, 2, 2, 2, 5]
# Multiply by (1+t)/(1-t) = 1 + 2t + 2t^2 + ...
r_units = [1] + [2] * 8
prod = [sum(sl3_inter[i] * r_units[d - i] for i in range(d + 1)) for d in range(9)]
gl3_inter = [1, 2, 2, 4, 7, 10, 14, 18, 25]
print("SL3 * (1+t)/(1-t) =", prod)
print("GL3 intersection  =", gl3_inter)
print("Exact match?      =", prod == gl3_inter)
