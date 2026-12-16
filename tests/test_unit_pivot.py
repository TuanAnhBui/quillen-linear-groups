#!/usr/bin/env python3
"""Fast unit tests for arithcohom.unit_pivot."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from arithcohom.unit_pivot import reduce_image_unit_pivots

# Test 1: Unimodular + non-unit torsion quotient Z^4 / im(A)
# Row 0: [1, 0, 1, 0] (unit pivot on col 0)
# Row 1: [0, 1, 0, 2] (unit pivot on col 1)
# Row 2: [0, 0, 4, 0] (residual 4*x2)
rows = {
    0: {0: 1, 2: 1},
    1: {1: 1, 3: 2},
    2: {2: 4},
}
pivs, rem = reduce_image_unit_pivots(3, 4, rows)
assert len(pivs) == 2, f"Expected 2 unit pivots, got {len(pivs)}"
assert len(rem) == 1 and rem[2] == {2: 4}, f"Unexpected residual: {rem}"
print("test_unit_pivot: PASSED")
