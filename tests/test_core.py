#!/usr/bin/env python3
"""Fast unit tests for arithcohom core modules (centralizers, local_obstruction, morse)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from arithcohom.centralizers import gl3_centralizer_intersection, sl3_centralizer_intersection
from arithcohom.local_obstruction import check_2local_s4_obstruction
from arithcohom.morse import coreduction_matching

# 1. Centralizer intersection
assert sl3_centralizer_intersection(4) == [1, 0, 0, 2, 1]
assert gl3_centralizer_intersection(4) == [1, 2, 2, 4, 7]

# 2. Local obstruction
res = check_2local_s4_obstruction(np.eye(2, dtype=int), np.array([[1, 0], [0, 3]], dtype=int))
assert res["free_injective"] and res["tors_injective"]

# 3. Morse matching on a 2-simplex (1 face, 3 edges, 3 vertices; all free)
cells = {
    0: [([], [], [], []) for _ in range(3)],
    1: [([], [1, 2], [-1, 1], []), ([], [2, 3], [-1, 1], []), ([], [1, 3], [-1, 1], [])],
    2: [([], [1, 2, 3], [1, 1, -1], [])],
}
is_free = {d: [True] * len(cells[d]) for d in range(3)}
crit, pairs = coreduction_matching(cells, is_free, max_dim=2)
assert [len(crit[d]) for d in range(3)] == [1, 0, 0]
print("test_core: PASSED")
