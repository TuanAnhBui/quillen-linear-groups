# Run from work/CIM/ with: sage -python scripts/verify_e2_3x3.py
from sage.all import QuadraticField, matrix

K = QuadraticField(-1, "i")
i = K.gen()

txt = open("./tmp/e2_3x3.g").read().replace("\\\n", "")
txt_py = txt.replace(":=\n", "=").replace(":=", "=").replace("E(4)", "i").replace(";", "\n")
ns = {"i": i}
exec(txt_py, ns)
c2_list, v4_list = ns["c2_list"], ns["v4_list"]

for m in c2_list:
    M = matrix(K, m)
    assert M**2 == 1 and M.det() == 1
    Lp = (M - 1).right_kernel_matrix()
    Lm = (M + 1).right_kernel_matrix()
    assert Lp.nrows() == 1 and Lm.nrows() == 2
print("All", len(c2_list), "C2 matrices verified: M^2=1, det=1, eigenspace ranks (1, 2).")

for pair in v4_list:
    A, B = matrix(K, pair[0]), matrix(K, pair[1])
    assert A**2 == 1 and B**2 == 1 and A*B == B*A and A != B
    E1 = ((1+A)*(1-B)).column_space().basis_matrix()
    E2 = ((1-A)*(1+B)).column_space().basis_matrix()
    E3 = ((1-A)*(1-B)).column_space().basis_matrix()
    assert E1.nrows() == 1 and E2.nrows() == 1 and E3.nrows() == 1
print("All", len(v4_list), "V4 pairs verified: rank-(1,1,1) eigenspaces over Q(i), hence split over Z[i, 1/2].")
