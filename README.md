# Quillen's Conjecture for Linear Groups (`quillen-linear-groups`)

Reproducible code, data, scripts, and output results for testing Quillen's conjecture across linear and $S$-arithmetic groups $\Gamma$ and primes $\ell$.

## Repository Structure

All code, data, scripts, and results are organized in unified top-level folders with matching `<case>` subfolders. Writeups (`papers/`, `archive/`) are kept strictly separate and excluded via `.gitignore`.

```text
.
├── README.md                  # Repository overview and reproduction instructions
├── .gitignore                 # Excludes papers/, archive/, tmp/, logs/, and LaTeX/PDF files
├── code/                      # Shared GAP/HAP library & reusable solvers
│   ├── gap/                   # Core cellular cohomology & induced-map modules
│   │   ├── cohomology.gi
│   │   ├── inducemap.gi
│   │   ├── latex.gi
│   │   ├── loader.gi
│   │   └── various.gi
│   └── solvers/               # Shared SageMath / Python solvers
│       ├── compute_int_s4_fast.py  # Sparse unit-pivot (+/-1) integral solver
│       ├── compute_int_s4.py       # Baseline integral solver
│       ├── fast_sage_d.py          # Mod-2 differential matrix solver
│       ├── compute_e2_0q.py        # Mod-2 E_2^{0,q} & image-sum checker
│       └── audit_d_ranks.py        # Differential matrix shape & GF(2) rank auditor
├── data/                      # Input cell-complex data, organized by case
│   └── sl3_zi2/               # SL3ON (22.2 MB), SL3Zh (6.5 KB)
├── scripts/                   # Case-specific runners & verification scripts, organized by case
│   └── sl3_zi2/               # Scripts for SL_3(Z[i, 1/2]) at l = 2
└── results/                   # Output differential matrices & results, organized by case
    └── sl3_zi2/
```

## Prerequisites

- **GAP** (tested with 4.13.0) with the **HAP** package installed
- **SageMath** (tested with 10.5)
- **Python 3** with `numpy`

All commands below must be executed from the **repository root**.

---

## Case 1: $\mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ at $\ell = 2$ (`sl3_zi2`)

**Result:** Quillen's conjecture **fails** for $\Gamma = \mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ at $\ell = 2$ via a $2$-local torsion obstruction at $s = 4$, while Henn's $s = 3$ prediction and the $\mathcal{A}_2(\Gamma)$ classification are verified.

### 0. Smoke Test (Optional)

Verifies GAP/HAP setup and reproduces the `Gamma1 -> Gamma0` induced map on $X_s$ in degrees $0$–$1$ (~1m41s):

```bash
gap -q -b scripts/sl3_zi2/smoke_test.g
```

Expected output: `[[1]]` in degree $0$ and an `11x2` matrix in degree $1$.

### 1. Mod-2 Spectral Sequence ($E_1 \Rightarrow E_2$, $s = 3$ Verification)

1. Export the mod-2 `FullG1_G2` system from GAP:
   ```bash
   gap -q -b scripts/sl3_zi2/run_full_g1_g2.g
   ```
2. Compute the differential matrices in `results/sl3_zi2/`:
   ```bash
   sage -python code/solvers/fast_sage_d.py ./results/sl3_zi2
   ```
   Expected ranks & timings:
   - `results/sl3_zi2/d2.g`: `0x0` (2.62s)
   - `results/sl3_zi2/d3.g`: `4x7`, rank `4` (453.91s)
   - `results/sl3_zi2/d4.g`: `8x17`, rank `8` (608.18s)
   - `results/sl3_zi2/d5.g`: `2x6`, rank `2` (51.03s)
3. Audit differential ranks:
   ```bash
   python3 code/solvers/audit_d_ranks.py
   ```

### 2. Integral $s = 4$ Computation & $2$-Local Obstruction (Disproving Quillen's Conjecture)

1. Export integral ($\mathbb{Z}$) cochain complexes and induced maps for $\Gamma_0, \Gamma_1, \Gamma_2$ (~6m27s):
   ```bash
   gap -q -b scripts/sl3_zi2/run_int_all.g
   ```
   *(To export only `Gamma1 -> Gamma0` to `./tmp/` in ~2m5s, run `gap -q -b scripts/sl3_zi2/run_int_g0_g1.g`.)*
2. Solve the integral $H^4$ invariants and induced maps using the sparse unit-pivot ($\pm 1$) quotient solver:
   ```bash
   sage -python code/solvers/compute_int_s4_fast.py ./tmp_int_conj
   sage -python code/solvers/compute_int_s4_fast.py ./tmp_int_g1g2
   ```
   Expected invariant orders & timings:
   - `Gamma0`: `(24, 0)` (0.17s)
   - `Gamma1`: `(8, 8, 24, 0, 0, 0)` (5.32s)
   - `Gamma2`: `(4, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0)` (65.34s)
3. Verify the $2$-local $s = 4$ torsion obstruction ($|H^1(C^*_{\mathrm{tors}})| \ge 4$ injecting into $E_2^{1,4}(\mathbb{Z}_{(2)})$):
   ```bash
   python3 scripts/sl3_zi2/verify_2local_s4.py
   ```
   Expected output: `D01_free` rank `3/3` and `D01_t` mod 2 rank `3/3`.

### 3. $\mathcal{A}_2(\Gamma)$ Classification & Centralizer Intersection

1. Classify elementary abelian $2$-subgroups in cell stabilizers (~3m7s) and verify conjugacy classes:
   ```bash
   gap -q -b scripts/sl3_zi2/classify_e2.g
   sage -python scripts/sl3_zi2/verify_e2_3x3.py
   ```
   Expected output: 62 `C_2` and 23 `V_4` stabilizers collapsing to 1 class of `C_2` and 1 class of `V_4`.
2. Compute centralizer group cohomologies and torus LHS spectral sequence terms (~20s):
   ```bash
   gap -q -b scripts/sl3_zi2/centralizer_cohom.g
   gap -q -b scripts/sl3_zi2/torus_lhs.g
   ```
   Expected $\mathbb{F}_2$-dimensions:
   - `H*(G_C2; F2)` (deg `1..8`): `[1..8]`
   - `H*(G_S3; F2)` (deg `0..4`): `[1, 1, 2, 3, 3]`
   - `H*(G_S3; F2^2)` (deg `0..4`): `[0, 1, 1, 1, 2]`
3. Compute the centralizer intersection prediction for degrees `0..12`:
   ```bash
   sage -python scripts/sl3_zi2/centralizer_intersection.py
   ```
   Expected dimensions for deg `0..12`: `[1, 0, 0, 2, 1, 2, 2, 2, 5, 4, 3, 6, 7]`.

### 4. $\mathrm{GL}_3(\mathbb{Z}[i, 1/2])$ Reduction & Centralizer Intersection

1. Verify the $\mathrm{GL}_3(R)$ $s=4$ structural bounds and Hilbert series identity:
   ```bash
   python3 scripts/sl3_zi2/verify_gl3_analysis.py
   ```
2. Compute the $\mathcal{A}_2(\mathrm{GL}_3(R))$ centralizer intersection Hilbert series for degrees `0..8`:
   ```bash
   sage -python scripts/sl3_zi2/centralizer_intersection_gl3.py
   ```
   Expected dimensions for deg `0..8`: `[1, 2, 2, 4, 7, 10, 14, 18, 25]`.

---

## Adding a New Case

1. Place cell-complex data in `data/<case>/`.
2. Place case-specific runners and verification scripts in `scripts/<case>/` (loading shared GAP modules via `Read("./code/gap/...")`).
3. Store output results in `results/<case>/`.
4. Add a new section to this `README.md` with exact reproduction commands and expected outputs.
