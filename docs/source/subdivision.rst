Rigid-Facets Subdivision & Optimizations
========================================

``arithcohom.subdivision.rigid_facets_subdivision`` is a pure-SageMath port of
GAP/HAP's ``RigidFacetsSubdivision`` (from the *Torsion Subcomplexes*
subpackage), converting a non-rigid :math:`G`-complex into an equivariantly
homotopy-equivalent rigid :math:`G`-complex where every cell stabilizer fixes
its cell pointwise (``stab_set == rot_set``).

Algorithmic Optimizations
-------------------------

A direct translation of HAP's ``RigidFacetsSubdivision`` stalls in dimensions
5--6 on high-degree arithmetic complexes (such as :math:`\mathrm{SL}_3(\mathbb{Z}[\sqrt{-2}])`
with 288 boundary 4-cells in 24 orbits, or :math:`\mathrm{PSL}_4(\mathbb{Z})` with
1,152 boundary 5-cells in 12 orbits). ``arithcohom`` introduces four
optimizations that preserve exactness while delivering **187x--530x** speedups:

1. **Memoized & Unrolled Matrix Multiplication (``fast_mul``):**
   Caches ``(A, B) -> A * B`` matrix products and unrolls :math:`6 \times 6`
   multiplication, eliminating pure-Python loop overhead inside ``bdry_mult``
   and ``left_coset``.

2. **Early-Exit Discrete Morse Collapsibility (``_morse_critical_counts(..., fail_on_crit=True)``):**
   Replaces ``collections.Counter`` with plain ``dict`` incidence counting and
   returns ``False`` immediately upon encountering the first critical cell in
   dimensions :math:`\ge 1`.

3. **Max-Shared-Facets Shelling Order (``next_candidates``):**
   At each search depth, unused-orbit candidates are ranked by decreasing number
   of shared :math:`(k-2)`-facets with the partial fundamental domain :math:`T`.
   This avoids backtracking blowups and greedily builds a more compact
   fundamental domain :math:`T` with a smaller boundary :math:`\partial T`.

4. **Lazy Integer-ID Local Boundary Closure (``ensure_sub_cells``, ``build_local_subcomplex``):**
   Upfront computes only the 1-step :math:`(k-1)`-cell boundaries needed for
   facet adjacency, and expands lower-dimensional closures lazily with integer
   IDs only for cells actually tested by the search.

5. **Hybrid :math:`\pi_1(\partial T) = 1` Check (``is_simply_connected``):**
   Uses discrete Morse coreduction (``len(crit[1]) == 0``) as the fast path, and
   falls back to exact ``FreeGroup`` quotient triviality
   (``_is_cw_1_skeleton_simply_connected``) via a spanning tree and 2-cell
   boundary relators whenever Morse leaves critical 1-cells.

Why ``arithcohom`` Produces Fewer Cells than HAP
------------------------------------------------

A contractible fundamental domain :math:`T` on :math:`\partial \sigma` is not
unique. When :math:`T` is coned to the barycenter of an :math:`m`-cell
:math:`\sigma` to form a single :math:`m`-cell :math:`F`, its boundary is

.. math::

   \partial F = \bigcup_{\tau \in T} \tau \;\cup\; \bigcup_{s \in \partial T} e(s),

where :math:`\partial T` consists of the :math:`(m-2)`-faces belonging to
**only one** cell in :math:`T`. Each :math:`s \in \partial T` generates a new
:math:`(m-1)`-cell :math:`e(s) = \mathrm{cone}(s, \mathrm{barycenter}(\sigma))`
and lower-dimensional cones over its subfaces. Because ``next_candidates``
prioritizes candidates sharing the most :math:`(k-2)`-facets with :math:`T`,
internal faces cancel out of :math:`\partial T` more often, yielding the same
top-dimensional orbit count with significantly fewer intermediate cone cells.

Comparison with Bui--Rahm--Wendt (*JPAA* 2019)
----------------------------------------------

Benchmarked on the same non-rigid HAP ``Gcomplexes`` against the
single-processor GAP/HAP timings and orbit counts reported in Bui, Rahm, and
Wendt (*J. Pure Appl. Algebra* **223** (2019), 2872--2888, Tables 1--3 & 5):

.. list-table::
   :header-rows: 1
   :widths: 18 16 18 18 10 10 10

   * - Group (HAP file)
     - Orig. orbits :math:`X`
     - HAP RFS orbits
     - ``arithcohom`` RFS orbits
     - HAP time
     - ``arithcohom`` time
     - Speedup
   * - :math:`\mathrm{SL}_3(\mathbb{Z})` (``SL3Z.gz``)
     - ``[1, 1, 2, 1]``
     - ``[5, 11, 8, 1]``
     - ``[5, 11, 8, 1]``
     - 8 s
     - 0.015 s
     - **~530x**
   * - :math:`\mathrm{Sp}_4(\mathbb{Z})` (``Sp4Z.gz``)
     - ``[2, 2, 3, 3, 1]``
     - ``[8, 31, 54, 30, 1]``
     - ``[8, 30, 51, 28, 1]``
     - 24 s
     - 0.101 s
     - **~238x**
   * - :math:`\mathrm{PSL}_4(\mathbb{Z})` (``PSL4Z.gz``)
     - ``[2, 2, 2, 4, 4, 3, 1]``
     - ``[17, 213, 1234, 3025, 3103, 1117, 1]``
     - ``[17, 204, 1049, 2065, 1636, 434, 1]``
     - 69 min (4140 s)
     - 22.1 s
     - **~187x**

Additional Consistency Checks against *JPAA* 2019
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Rigidity & chain condition:** All subdivided complexes satisfy
  ``stab_set == rot_set`` in every dimension and :math:`d^k d^{k+1} = 0` over
  :math:`\mathbb{Z}`.
- **Table 4 (unreduced 2-torsion subcomplex of :math:`\mathrm{PSL}_4(\mathbb{Z})`):**
  Summing the stabilizer rows of Table 4 gives ``[17, 140, 357, 348, 116]``
  cells in dimensions ``0..4``. Filtering ``arithcohom``'s RFS of
  ``PSL4Z.gz`` by even stabilizer order yields the exact same vector
  ``[17, 140, 357, 348, 116, 0, 0]``.
- **Equivariant Euler characteristic** :math:`\chi_{\mathrm{eq}} = \sum_d (-1)^d \sum_\sigma |\mathrm{Stab}(\sigma)|^{-1}`:
  Invariantly preserved before and after subdivision:
  ``0`` for :math:`\mathrm{SL}_3(\mathbb{Z})`,
  ``-1/1440`` for :math:`\mathrm{Sp}_4(\mathbb{Z})`, and
  ``0`` for :math:`\mathrm{PSL}_4(\mathbb{Z})`.
- **Odd-torsion subcomplexes:**
  For :math:`\mathrm{Sp}_4(\mathbb{Z})`, the 5-torsion subcomplex is a single
  vertex of stabilizer order 10 (:math:`C_{10}`), and the 3-torsion subcomplex
  ``[4, 4, 1, 0, 0]`` contains the vertex of stabilizer order 72 (``[72, 30]``).
  For :math:`\mathrm{PSL}_4(\mathbb{Z})`, the 5-torsion subcomplex has
  ``[2, 2, 0, 0, 0, 0, 0]`` cells (two order-60 vertices and two edges).
- **Quotient cohomology :math:`H^*(X/G; \mathbb{Z})`:**
  On :math:`\mathrm{PSL}_4(\mathbb{Z})`, ``unit_pivot`` gives
  :math:`H^0 = \mathbb{Z}`, :math:`H^3 = \mathbb{Z}`, and :math:`H^{1,2,4,5} = 0`,
  consistent with the rational :math:`\mathbb{Q}`-summand in
  :math:`H_3(\mathrm{PSL}_4(\mathbb{Z}); \mathbb{Z})`.
- **6D imaginary quadratic benchmark (``GL3O-2HAP.gz``, :math:`\mathrm{SL}_3(\mathbb{Z}[\sqrt{-2}])`):**
  Full 6D rigid subdivision completes in **17.2 s** with cell counts
  ``[56, 1233, 6583, 12030, 8657, 2038, 5]``.
