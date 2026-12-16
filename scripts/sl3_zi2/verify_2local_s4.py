#!/usr/bin/env python3
"""Verify the 2-local obstruction at s=4 using the exact integral matrices
computed by scripts/compute_int_s4_fast.py.
"""
import numpy as np

# Free part at s=4: Z -> Z^3 (from compute_int_s4_fast.py)
A_free = np.array([[1], [19], [-4]])
B_free = np.array([[-25], [3], [4]])
Z31 = np.zeros((3, 1), dtype=int)
D01_free = np.block([
    [A_free, B_free, Z31],
    [Z31, A_free, B_free],
    [B_free, Z31, A_free],
])
rk_free = np.linalg.matrix_rank(D01_free)
print(f"D01_free rank over Q: {rk_free} / 3 (injective: {rk_free == 3})")

# Torsion part at s=4: (Z/8)^3 -> (Z/8)^9
A_t = np.array([[3], [3], [4]]) % 8
B_t = np.array([[5], [1], [2]]) % 8
D01_t = np.block([
    [A_t, B_t, Z31],
    [Z31, A_t, B_t],
    [B_t, Z31, A_t],
]) % 8
rk_t_mod2 = np.linalg.matrix_rank(D01_t % 2)
print(f"D01_t mod 2 rank: {rk_t_mod2} / 3 (injective on (Z/8)^3: {rk_t_mod2 == 3})")
