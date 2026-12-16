# `arithcohom`

A SageMath package for equivariant cellular cohomology, sparse unit-pivot ($\pm 1$) integral reduction, discrete Morse compression, and Bruhat–Tits spectral sequences of arithmetic and linear groups.

## Installation

Requires **SageMath** (tested with 10.5) and `numpy`. From the repository root:

```bash
sage -pip install -e . --no-build-isolation
```

Or run scripts directly with `PYTHONPATH=src`.

## Package Structure

```text
.
├── pyproject.toml             # Package configuration (`arithcohom`)
├── src/arithcohom/            # Core SageMath/Python package
│   ├── __init__.py
│   ├── gcomplex.py            # Pure-Sage equivariant G-complexes, subgroup induction & cohomology assembly
│   ├── subdivision.py         # Equivariant rigid-facets subdivision (optimized RigidFacetsSubdivision port)
│   ├── torsion.py             # p-torsion subcomplex reduction (terminal-facet collapse & cell fusion)
│   ├── equivariant.py         # Free ZG-resolutions, finite-group cohomology & E_1/E_2 spectral sequences
│   ├── unit_pivot.py          # Sparse unit-pivot (+/-1) integral cohomology & induced-map solver
│   ├── mod_p.py               # Mod-p M4RI differential solver
│   ├── morse.py               # Equivariant discrete Morse coreduction
│   ├── centralizers.py        # A_2 centralizer intersection Hilbert series (SL_3 & GL_3)
│   ├── voronoi.py             # Ash well-rounded retraction & Hermitian form utilities
│   ├── local_obstruction.py   # 2-local torsion obstruction checker
│   ├── e2_analysis.py         # E_2^{0,q} & image-sum dimension checker
│   └── audit.py               # Differential matrix shape & GF(p) rank auditor
├── examples/                  # Reproducible paper/case examples using `arithcohom`
│   ├── sl3_zi2_paper/         # Self-contained pure-Sage reproduction suite for SL_3(Z[i, 1/2]) paper
│   └── gl3_zi2/               # GL_3(Z[i, 1/2]) analysis & centralizer scripts
├── tests/                     # Automated verification tests
├── data/                      # Input cell-complex data (by case)
├── results/                   # Output results (by case)
└── legacy/                    # Legacy GAP/HAP modules & runners (archived fallback)
```

## Quick Verification

Run the package unit tests and the `gl3_zi2` verification script from the repository root:

```bash
sage -python tests/test_unit_pivot.py
sage -python tests/test_gcomplex.py
sage -python tests/test_core.py
sage -python tests/test_subdivision.py
sage -python tests/test_extensions.py
sage -python tests/test_published_benchmarks.py
python3 examples/gl3_zi2/verify_gl3_analysis.py
```

---

## Paper Reproduction: $\mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ at $\ell = 2$ (`examples/sl3_zi2_paper/`)

All computational results in the $\mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ paper are reproduced purely in SageMath using `arithcohom` (zero GAP/HAP dependencies):

```bash
sage -python examples/sl3_zi2_paper/01_integral_s4_and_obstruction.py   # Integral E_1 (s=0..6), Henn's s=3 check, s=4 maps & 2-local obstruction
sage -python examples/sl3_zi2_paper/02_mod2_spectral_sequence.py        # Mod-2 cohomology, induced-map ranks & X_s(2) cell counts
sage -python examples/sl3_zi2_paper/03_2torsion_and_torus_lhs.py        # C_2/V_4 eigenspace splittings & torus-normalizer LHS cohomology
sage -python examples/sl3_zi2_paper/04_centralizers_and_morse.py        # A_2 centralizer intersection series & Morse coreduction
```

See [examples/sl3_zi2_paper/README.md](examples/sl3_zi2_paper/README.md) for expected outputs.

---

## $\mathrm{GL}_3(\mathbb{Z}[i, 1/2])$ Analysis (`examples/gl3_zi2/`)

- $\mathrm{GL}_3(\mathbb{Z}[i, 1/2])$ centralizer intersection (deg `0..8`) & exact rational $C_3$-invariant rank $r_0 = 1$:
  ```bash
  sage -python examples/gl3_zi2/centralizer_intersection_gl3.py
  python3 examples/gl3_zi2/verify_gl3_analysis.py
  ```
  Expected intersection: `[1, 2, 2, 4, 7, 10, 14, 18, 25]`.

---

## Documentation

Online HTML documentation (API reference, subdivision optimizations, and benchmarks against Bui–Rahm–Wendt *JPAA* 2019) is published via GitHub Pages at:

- https://tuananhbui.github.io/quillen-linear-groups/

To build and view it locally:

```bash
make -C docs html
open docs/build/html/index.html
```
