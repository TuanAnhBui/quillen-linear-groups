Cohomology Solvers & Compression
================================

Sparse Unit-Pivot (:math:`\pm 1`) Integral Solver
-------------------------------------------------

``arithcohom.unit_pivot`` computes integral cohomology :math:`H^s(C^\bullet; \mathbb{Z})`
and induced maps :math:`H^s(f)` directly from sparse boundary dictionaries without
running Smith Normal Form on full-size matrices:

1. Greedily extracts unimodular (:math:`\pm 1`) pivot rows from :math:`d^{s-1}`
   and quotients :math:`\mathbb{Z}^{n_s}` directly onto the non-pivot coordinates
   (eliminating the unimodular part of :math:`\mathrm{im}(d^{s-1})` in
   :math:`O(\mathrm{nnz})` time).
2. Projects :math:`d^s` onto the reduced basis and extracts :math:`\pm 1` pivots
   again.
3. Solves Smith Normal Form only on the tiny remaining core matrix
   ``R_proj_small``.

Mod-:math:`p` M4RI & Equivariant Discrete Morse
-----------------------------------------------

- ``arithcohom.mod_p`` converts sparse boundary dictionaries into dense
  ``GF(p)`` matrices (using Sage's M4RI backend over :math:`\mathbb{F}_2`) to
  compute Betti numbers and induced-map ranks on large equivariant complexes.
- ``arithcohom.morse`` performs equivariant discrete Morse coreduction on
  ``GComplex`` instances to shrink cell counts before homology/cohomology
  assembly while preserving equivariant homotopy type.
