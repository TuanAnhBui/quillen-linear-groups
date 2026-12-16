Equivariant Resolutions & Spectral Sequences
============================================

``arithcohom.equivariant`` and ``arithcohom.torsion`` provide pure-SageMath
implementations of:

- **Finite-group free :math:`RG`-resolutions** (``free_zg_resolution``) over
  :math:`\mathbb{Z}` and :math:`\mathbb{F}_p`.
- **Wall's perturbation (``free_g_resolution``):** turns any rigid non-free
  ``GComplex`` into a single free :math:`\mathbb{Z}G`-resolution of
  :math:`\mathbb{Z}`, enabling full integral group cohomology
  :math:`H^n(G; \mathbb{Z})` including extension problems.
- **Torsion subcomplex reduction (``reduce_torsion_subcomplex``)** and
  **equivariant spectral sequence assembly (``equivariant_e1_page``):**
  computes :math:`E_1^{p,q} \xrightarrow{d_1} E_1^{p+1,q}` and :math:`E_2^{p,q}`
  (e.g. Farrell--Tate cohomology over :math:`\mathbb{F}_p`).

Generic Performance Optimizations
---------------------------------

Naive dense linear algebra over :math:`\mathbb{Z}G` scales poorly once finite
stabilizers reach order :math:`|G| \ge 24`. ``arithcohom.equivariant``
combines four generic, problem-independent optimizations:

1. **Recursive Normal-Subgroup Extension Perturbation (``_find_normal_subgroup_mt``, ``_extension_rg_resolution_mt``):**
   For any finite group of order :math:`m \ge 12` admitting a proper
   normal subgroup :math:`1 \to N \to G \to Q \to 1` (selecting :math:`|N|`
   closest to :math:`\sqrt{m}`), ``free_zg_resolution`` recursively builds
   smaller resolutions for :math:`N` and :math:`Q` and lifts them via Wall's
   perturbation.
   On ``GL2O-1.gz`` (``max_deg=4``), this reduced the order-24 vertex
   resolution from **55.11 s** to **< 0.5 s**, while order-32 and order-96
   vertices build in **0.29 s** and **0.86 s**, respectively.

2. **Sparse :math:`\pm 1` Unit-Pivot :math:`\mathbb{Z}`-Solver (``_SparseZZSolver``) & Kernel (``_sparse_zz_kernel``):**
   Instead of running dense ``hermite_form(transformation=True)`` or
   ``right_kernel()`` / ``saturation()`` on full :math:`(r_{k-1}|G|) \times (r_k|G|)`
   fiber differentials, both fiber lifting and kernel extraction greedily
   eliminate sparse :math:`\pm 1` pivots in Python dicts first and fall back
   to Sage HNF / ``right_kernel`` only on any remaining non-unit core.

   - ``GL2O-1.gz`` (``free_g_resolution(max_deg=4)``): dropped from
     **> 300 s** (with 51.8 s in dense HNF) to **7.05 s**, matching GAP/HAP's
     :math:`H^{0..3}(\mathrm{GL}_2(\mathbb{Z}[i]); \mathbb{Z}) = (\mathbb{Z}, 0, \mathbb{Z}/2 \oplus \mathbb{Z}/4, \mathbb{Z}/2 \oplus \mathbb{Z}/6)`.
   - :math:`A_5` (simple group of order 60, ``max_deg=4``): dropped from
     **39.43 s** to **7.36 s** (``ranks = [1, 2, 3, 4, 5]``).

3. **Demand-Driven Fiber Degree Capping (``req_deg_map``) & Sparse Matrix Assembly:**
   ``free_g_resolution`` pre-scans ``req_deg = max_deg - p`` per stabilizer so
   higher-dimensional cells only construct resolutions up to the needed fiber
   degree (e.g. :math:`p = \text{max\_deg}` cells only need :math:`F_0`), and
   assembles ``diffs`` via ``Matrix(..., sparse=True)`` and single-pass
   ``dk.dict()`` extraction.

4. **Direct :math:`\mathbb{F}_p` Resolution Path in ``equivariant_e1_page``:**
   When computing mod-:math:`p` spectral sequences, ``free_zg_resolution(..., ring=GF(p))``
   bypasses integral HNF/saturation entirely and uses Sage's fast ``GF(p)``
   linear algebra.

Verified Benchmarks
-------------------

.. list-table::
   :header-rows: 1
   :widths: 28 24 22 26

   * - Computation
     - ``arithcohom`` time
     - Dimensions / Ranks
     - Verified Output
   * - ``SL2Z.gz`` ``free_g_resolution(4)``
     - 0.012 s
     - ``[2, 3, 3, 3, 3]``
     - :math:`H^{0..3} = (\mathbb{Z}, 0, \mathbb{Z}/12, 0)`
   * - ``SL3Z.gz`` ``free_g_resolution(4)``
     - 6.90 s
     - ``[5, 24, 47, 61, 77]``
     - :math:`H^{0..3} = (\mathbb{Z}, 0, 0, (\mathbb{Z}/2)^2)`
   * - ``GL2O-1.gz`` ``free_g_resolution(4)``
     - 7.05 s
     - ``[3, 15, 35, 64, 105]``
     - :math:`H^{0..3} = (\mathbb{Z}, 0, \mathbb{Z}/2 \oplus \mathbb{Z}/4, \mathbb{Z}/2 \oplus \mathbb{Z}/6)`
   * - ``PSL4Z.gz`` ``free_g_resolution(2)``
     - 16.76 s
     - ``[17, 264, 1409]``
     - :math:`H^{0..1} = (\mathbb{Z}, 0)`
   * - ``SL3Z.gz`` :math:`p=2` Farrell--Tate
     - 0.96 s
     - reduced ``[3, 2, 0]``
     - ``total_dims = {0:1, 1:0, 2:2, 3:4, 4:3}``
   * - ``PSL4Z.gz`` :math:`p=5` Farrell--Tate
     - 1.88 s
     - ``[2, 2]``
     - Matches *JPAA* 2019 Prop. 14
