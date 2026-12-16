#!/usr/bin/env python3
"""Compute centralizer intersection Hilbert coefficients for GL_3(Z[i, 1/2]) in deg 0..8."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.centralizers import gl3_centralizer_intersection

dims = gl3_centralizer_intersection(max_deg=8)
print("GL3(R) Centralizer Intersection Hilbert coeffs (0..8):", dims)
