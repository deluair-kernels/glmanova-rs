# glmanova-rs

Zero-dependency Rust implementation of the General Linear Model (GLM) targeting exact numerical parity with **IBM SPSS Base & Advanced Statistics** (`UNIANOVA`, `GLM` Multivariate / MANOVA, and `GLM` Repeated Measures).

## Implemented Methods

- **Unbalanced Factorial ANOVA & ANCOVA** (`Type I`, `Type II`, `Type III`, and `Type IV` Sums of Squares):
  - Overparameterized design matrix with rank-revealing sequential Cholesky generalized inverse $(X^\top X)^-$ and canonical row-space basis $H = \text{RREF}(X^\top X)$.
  - **Type I (Sequential):** Single-pass Forward-Doolittle pivoted-zero Cholesky orthogonal projection $H_{\text{I}}(T_t) = \sum_{i \in C_t} z_i z_i^\top$.
  - **Type II (Hierarchical):** Block Cholesky increment $H_{\text{II}}(T_t) = H_{\text{reg}}(C_{\text{base}} \cup C_t) - H_{\text{reg}}(C_{\text{base}})$ where $C_{\text{base}}$ excludes all effects containing $T_t$.
  - **Type III (Partial / Goodnight 1980):** Exact estimable-function matrix $L_{\text{III}}$ constructed by permuting columns into $[B \mid E \mid A]$ (non-containing, target, containing effects), reducing to RREF, and orthogonalizing the $A$-block of $R^{(E)}$ against $\text{row}(R^{(A)})$:
    $$L_{\text{III}}(E) = R^{(E)} - R^{(E)}_A \left(R^{(A)}_A\right)^+ R^{(A)}, \qquad H = (L\hat{B})^\top \left[L (X^\top X)^- L^\top\right]^+ (L\hat{B}).$$
  - **Type IV (Empty-Cell Balanced Comparisons / Goodnight 1980):** Projects non-participating interaction columns to zero via $R^{(A)}$ and orthogonalizes within the residual nullspace so comparisons remain balanced across available cells when empty cells exist; reduces identically to Type III when all cells are observed.
  - **Effect sizes:** $\eta_p^2 = \frac{SS_E}{SS_E + SS_{\text{err}}}$, $\eta^2 = \frac{SS_E}{SS_{\text{tot}}}$, $\omega_p^2 = \frac{SS_E - df_E MS_{\text{err}}}{SS_E + (N - df_E) MS_{\text{err}}}$, $\omega^2 = \frac{SS_E - df_E MS_{\text{err}}}{SS_{\text{tot}} + MS_{\text{err}}}$, and Cohen's $f$.

- **MANOVA (`H * E^-1` Generalized Eigenproblem):**
  - Cholesky whitening $E = L_E L_E^\top \implies M = L_E^{-1} H L_E^{-\top}$ followed by Householder tridiagonalization + implicit QL with Wilkinson shifts (symmetric eigendecomposition fallback for semi-definite $E$).
  - All four criteria with SPSS/R exact and Rao $F$-approximations and partial $\eta_p^2$:
    - **Pillai's Trace:** $V = \sum_{i=1}^s \frac{\lambda_i}{1 + \lambda_i}$
    - **Wilks' Lambda:** $\Lambda = \prod_{i=1}^s \frac{1}{1 + \lambda_i}$ (Rao's $F$)
    - **Hotelling-Lawley Trace:** $T = \sum_{i=1}^s \lambda_i$
    - **Roy's Largest Root:** $\Theta = \lambda_1$ (upper-bound $F$)
  - Fused single-pass `FittedGlm::fit_manova_with_box_m` accumulates GLM Gram matrices and per-cell covariances in one linear scan.

- **Within-Subjects & Mixed Split-Plot Repeated-Measures ANOVA:**
  - Arbitrary between-subjects factors/covariates crossed with arbitrary multi-way within-subjects factors via orthonormal Helmert/Kronecker contrast matrices $M_W$ ($M_W^\top M_W = I_{m_W}$).
  - **Mauchly's Test of Sphericity:** $W = \frac{\det(E_W)}{(\text{tr}(E_W)/m)^m}$, $\chi^2 = -df_E \left(1 - \frac{2m^2 + m + 2}{6 m \, df_E}\right) \ln W$, $df = \frac{m(m+1)}{2} - 1$.
  - **df Corrections:** Greenhouse-Geisser $\hat{\varepsilon}_{GG} = \frac{(\text{tr}(E_W))^2}{m\,\text{tr}(E_W^2)}$, Huynh-Feldt $\tilde{\varepsilon}_{HF} = \min\!\left(1, \frac{N m \hat{\varepsilon}_{GG} - 2}{m (df_E - m \hat{\varepsilon}_{GG})}\right)$, and Lower-Bound $\varepsilon_{LB} = 1/m$, plus full within-subjects multivariate tests.

- **Homogeneity Diagnostics:**
  - **Levene's Test** (mean-centered, zero-bucketing two-pass O(N)), **Brown-Forsythe Test** (median-centered via O(n) quickselect, standard df and SPSS Welch-Satterthwaite adjusted df), trimmed-mean Levene, and **Box's M Test** (exact $F$ and $\chi^2$ approximations via Cholesky log-determinant).

- **Estimated Marginal Means (EMMEANS) & Post-Hoc Contrasts:**
  - Unweighted marginal least-squares means with estimability checking (`estimable: false` when empty cells prevent estimation) and covariate evaluation at sample grand means or custom values.
  - All six multiple comparison procedures: **Tukey HSD / Tukey-Kramer** (cancellation-free Studentized Range survival quadrature), **Games-Howell** (unequal variances & Welch-Satterthwaite df), **Bonferroni**, **Sidak**, **Dunnett** (exact unbalanced rank-1 multivariate-$t$ 2D Gauss-Legendre integral with $\rho_j = \frac{n_j}{n_j + n_c}$), and **Scheffe**.

## Benchmarks

Measured in-process on the same host (**Apple M4, arm64, Darwin 25.6.0**, `rustc 1.101.0`, `Apple clang 21.0.0`, Python `3.13.3` / NumPy `2.2.6` / SciPy `1.15.3`), 15 timed runs after 3 warmups, with bit-identical SplitMix64 datasets and asserted numerical checksum parity across Rust, Clang `-O3` (`benchmarks/reference.c`), and Python/NumPy/SciPy (`benchmarks/check.py`). Source data: [`benchmarks/results.json`](benchmarks/results.json).

| Workload | Rust Median | Clang `-O3` Median | Python/SciPy Median | vs Python/SciPy | vs Clang `-O3` | Max Rel Err (vs SciPy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unbalanced 3-Way ANCOVA** ($N=12{,}000$, $3\times 4\times 2$ + 2 covs, Type I/II/III + Levene + BF + EMMEANS + Games-Howell) | **2.0161 ms** | 2.1040 ms | 463.1992 ms | **229.75x** | **1.04x** | `8.80e-11` (43 metrics) |
| **2-Way MANOVA + Box's M** ($N=10{,}000$, $3\times 4$, $p=8$ DVs, Type III $H E^{-1}$ + Pillai/Wilks/HL/Roy) | **0.0760 ms** | 0.1430 ms | 1.4337 ms | **18.85x** | **1.88x** | `4.52e-13` (17 metrics) |
| **Mixed Split-Plot RM-ANOVA** ($N=4{,}000$, $2\times 3$ between $\times$ $6$ within, Mauchly + GG/HF/LB + multivariate) | **0.0265 ms** | 0.0220 ms | 0.6993 ms | **26.43x** | **0.83x** | `1.93e-12` (17 metrics) |

*Note on C reference scope:* In `factorial_ancova`, Rust also computes all 6 exact 2D Studentized Range $p$-values and 95% confidence intervals (and in `mixed_rm_anova`, Rust additionally computes all 17 exact regularized-beta/gamma $F$ and $\chi^2$ $p$-values), which `benchmarks/reference.c` omits.

## Usage

### Library (`glmanova-core`)

Zero external crate dependencies (`std` only).

```rust
use glmanova_core::{
    DesignLayout, FactorSpec, FactorialDataset, FittedGlm,
    PostHocMethod, SsType, WithinFactorSpec, repeated_measures_anova,
};

// Unbalanced 2-way ANCOVA with Type III SS, EMMEANS, and Tukey HSD
let factors = vec![FactorSpec::new("Drug", 3)?, FactorSpec::new("Sex", 2)?];
let data = FactorialDataset::new(
    n_obs, factors.clone(), factor_codes,
    vec!["Age".into()], covariates,
    vec!["Score".into()], responses,
)?;
let layout = DesignLayout::full_factorial(factors, vec!["Age".into()], true)?;
let glm = FittedGlm::fit(&data, layout)?;

let anova = glm.anova_table(0, SsType::TypeIII)?;
let emm = glm.emmeans(0, &[0], None, 0.05)?;
let tukey = glm.posthoc_emmeans(0, &emm, PostHocMethod::TukeyHsd, 0.05)?;
```

### CLI (`glmanova`)

```bash
cargo build --release --bins

# Factorial ANOVA / ANCOVA (Type I, II, III, or IV) with EMMEANS & Post-Hoc
./target/release/glmanova anova --csv data.csv --factors A,B --covariates X1 --dv Y --ss III --emmeans A --posthoc tukey

# MANOVA + Box's M
./target/release/glmanova manova --csv data.csv --factors A,B --dvs Y1,Y2,Y3 --ss III

# Mixed Split-Plot Repeated-Measures ANOVA
./target/release/glmanova rm-anova --csv data.csv --factors Group --within Time:4 --dvs T0,T1,T2,T3 --ss III

# Direct Post-Hoc (Tukey HSD, Games-Howell, Bonferroni, Sidak, Dunnett, Scheffe)
./target/release/glmanova posthoc --csv data.csv --group Drug --dv Score --method games-howell --alpha 0.05
```

## Local Verification & Benchmarks

All CI runs locally via [`scripts/verify.sh`](scripts/verify.sh) (zero hosted GitHub Actions):

```bash
./scripts/verify.sh
```

This runs `cargo test --release`, compiles the release binaries and Clang `-O3` C reference, verifies cross-implementation numerical parity against Python/NumPy/SciPy and C, and regenerates `benchmarks/results.json`.

## Limitations

- **Fixed-effects GLM only:** Random effects, mixed-effects REML/ML (`MIXED`), and nested random slopes are outside scope.
- **Repeated-measures missingness:** Subjects with missing repeated-measures cells must be imputed or filtered prior to `repeated_measures_anova` (matching SPSS GLM listwise deletion).
- **Type IV level-ordering sensitivity:** Consistent with SAS/SPSS PROC GLM, when empty cells exist in multi-way designs, Type IV estimable contrast selection depends on factor level ordering.
- **Single-threaded execution:** All kernels execute single-threaded; multi-core parallelism is unnecessary for standard experimental tables ($N \le 10^5$) where single-pass execution finishes in sub-millisecond to low-millisecond time.

## License

MIT — see [`LICENSE`](LICENSE).
