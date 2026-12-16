# $\mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ Paper Reproduction Suite

Self-contained pure-SageMath scripts reproducing all computational results for $\mathrm{SL}_3(\mathbb{Z}[i, 1/2])$ at $\ell = 2$ using **only** the core `arithcohom` package (zero GAP/HAP dependencies).

## Scripts

Run from the repository root with `sage -python`:

1. **Integral $s = 4$ cohomology, induced maps & $2$-local obstruction** (~2.5 min):
   ```bash
   sage -python examples/sl3_zi2_paper/01_integral_s4_and_obstruction.py
   ```
   Reproduces $H^4(\Gamma_0; \mathbb{Z}) \cong \mathbb{Z}/24 \oplus \mathbb{Z}$, $H^4(\Gamma_1; \mathbb{Z}) \cong (\mathbb{Z}/8)^2 \oplus \mathbb{Z}/24 \oplus \mathbb{Z}^3$, $H^4(\Gamma_2; \mathbb{Z}) \cong \mathbb{Z}/4 \oplus (\mathbb{Z}/8)^5 \oplus \mathbb{Z}^5$, the induced restriction maps, and the $2$-local $s=4$ torsion obstruction.

2. **Mod-$2$ $s = 3$ spectral sequence & $2$-torsion subcomplex** (~2 min):
   ```bash
   sage -python examples/sl3_zi2_paper/02_mod2_spectral_sequence.py
   ```
   Computes $H^n(\Gamma_i; \mathbb{F}_2)$ and induced-map ranks for $\Gamma_0 \supset \Gamma_1 \supset \Gamma_2$ on $X$ and $X_s(2)$.

3. **$2$-Torsion stabilizer splitting & torus LHS cohomology** (~1.5 min):
   ```bash
   sage -python examples/sl3_zi2_paper/03_2torsion_and_torus_lhs.py
   ```
   Verifies $(1, 2)$ and $(1, 1, 1)$ eigenspace splittings over $\mathbb{Q}(i)$ for all $C_2$ and $V_4$ stabilizer classes in $\Gamma_0, \Gamma_1, \Gamma_2$, and computes $\dim_{\mathbb{F}_2} H^n((C_4 \times C_4) \rtimes S_3; \mathbb{F}_2^2)$ for $n = 0..4$.

4. **$\mathcal{A}_2(\Gamma)$ centralizer intersection & Morse coreduction** (~1.5 min):
   ```bash
   sage -python examples/sl3_zi2_paper/04_centralizers_and_morse.py
   ```
   Reproduces the $\mathrm{SL}_3(\mathbb{R})$ centralizer intersection Hilbert coefficients `[1, 0, 0, 2, 1, 2, 2, 2, 5, 4, 3, 6, 7]` and equivariant discrete Morse cell-count reductions on $\Gamma_0, \Gamma_1, \Gamma_2$.
