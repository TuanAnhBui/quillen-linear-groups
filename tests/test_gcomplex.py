"""Unit tests for arithcohom.gcomplex and in-memory unit-pivot cohomology."""
import os
import sys
import tempfile
from sage.all import ZZ, Matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts


SYNTHETIC_HAP_COMPLEX = """
HAP_GCOMPLEX_SETUP:=[false];
HAP_GCOMPLEX_LIST:=[
  [
    rec(
      TheMatrixStab:=Group([]),
      TheRotSubgroup:=Group([]),
      BoundaryImage:=rec(ListIFace:=[], ListSign:=[], ListElt:=[])
    ),
    rec(
      TheMatrixStab:=Group([[[-1,0],[0,-1]]]),
      TheRotSubgroup:=Group([[[-1,0],[0,-1]]]),
      BoundaryImage:=rec(ListIFace:=[], ListSign:=[], ListElt:=[])
    )
  ],
  [
    rec(
      TheMatrixStab:=Group([]),
      TheRotSubgroup:=Group([]),
      BoundaryImage:=rec(
        ListIFace:=[1, 1],
        ListSign:=[-1, 1],
        ListElt:=[[[1,0],[0,1]], [[-1,0],[0,-1]]]
      )
    ),
    rec(
      TheMatrixStab:=Group([]),
      TheRotSubgroup:=Group([]),
      BoundaryImage:=rec(
        ListIFace:=[2, 1],
        ListSign:=[-1, 1],
        ListElt:=[[[1,0],[0,1]], [[1,0],[0,1]]]
      )
    )
  ]
];
"""


def _dict_to_dense(nrows, ncols, rows):
    return Matrix(
        ZZ,
        nrows,
        ncols,
        {(r, c): v for r, cols in rows.items() for c, v in cols.items()},
        sparse=False,
    )


def test_load_and_cohomology():
    with tempfile.NamedTemporaryFile("w", suffix=".gi", delete=False) as tmp:
        tmp.write(SYNTHETIC_HAP_COMPLEX)
        path = tmp.name

    try:
        C = load_hap_gcomplex(path)
        assert C.max_dim() == 1
        assert C.dimension(0) == 2
        assert C.dimension(1) == 2
        assert len(C.stabilizer(0, 0)) == 1
        assert len(C.stabilizer(0, 1)) == 2

        nr0, nc0, rows0 = C.cochain_boundary_dict(0)
        assert (nr0, nc0) == (2, 2)
        # Edge 0 is a loop at v0 (boundary 0 in C/G), Edge 1 goes from v1 to v0.
        d0 = _dict_to_dense(nr0, nc0, rows0)
        assert d0 == Matrix(ZZ, [[0, 1], [0, -1]])

        # H^1(C/G; Z) = Z
        _, _, _, _, Q1 = compute_cohom_basis_from_dicts(nr0, nc0, rows0, 2, 0, {}, label="TestG_H1")
        assert tuple(Q1.invariants()) == (0,)

        # Induce to trivial subgroup H = {I} of index 2 in C_2
        I2 = mat_to_key([[1, 0], [0, 1]])
        g = mat_to_key([[-1, 0], [0, -1]])
        D, f_map = C.induce_subgroup(
            reps=[I2, g],
            in_subgroup_fn=lambda k: k == I2,
            coset_id_fn=lambda k: 0 if k == I2 else 1,
        )
        # v0 splits into 2 orbits; v1 (stab=C_2) stays 1 orbit -> 3 vertices; 2*2=4 edges
        assert D.dimension(0) == 3
        assert D.dimension(1) == 4

        nr0_D, nc0_D, rows0_D = D.cochain_boundary_dict(0)
        d0_D = _dict_to_dense(nr0_D, nc0_D, rows0_D)
        # H^1(D/H; Z) = Z^2 (3 vertices, 4 edges, connected)
        _, _, _, _, Q1_D = compute_cohom_basis_from_dicts(nr0_D, nc0_D, rows0_D, 4, 0, {}, label="TestH_H1")
        assert tuple(Q1_D.invariants()) == (0, 0)

        # Verify chain map compatibility: f0 * d0_D == d0 * f1 (left-multiplication convention)
        nr_f0, nc_f0, rows_f0 = D.induced_map_dict(f_map, 0, C)
        nr_f1, nc_f1, rows_f1 = D.induced_map_dict(f_map, 1, C)
        f0 = _dict_to_dense(nr_f0, nc_f0, rows_f0)
        f1 = _dict_to_dense(nr_f1, nc_f1, rows_f1)
        assert f0 * d0_D == d0 * f1

        # 2-torsion subcomplex: only vertex v1 has 2-torsion stabilizer
        T2, incl = C.torsion_subcomplex(2)
        assert T2.dimension(0) == 1
        assert T2.dimension(1) == 0
        assert incl[0] == [1]

        # Quotient by 2-torsion: only vertex v0 and both edges remain
        Q2, quot = C.quotient_by_torsion(2)
        assert Q2.dimension(0) == 1
        assert Q2.dimension(1) == 2
        assert quot[0] == [0, None]
    finally:
        os.unlink(path)


if __name__ == "__main__":
    test_load_and_cohomology()
    print("PASSED")
