# glmanova-rs

Fixed-effects ANOVA, ANCOVA, MANOVA and repeated measures in Rust. The library exposes model matrices, estimable contrasts and residual SSCPs. The CLI reads CSV or JSON records and emits tables or JSON.

## Empirical results

The [input manifest](data/MANIFEST.md) identifies the sources, files and checksums verified on 2026-12-31. Both analyses use every observation once.

* **SIPP 1991.** Does the association between 401(k) eligibility (`e401`) and income (`inc`) differ by marital status (`marr`)? Cell means below use the recorded income units. The fit divides income by 1,000, so its residual mean square is in squared thousands. This unweighted comparison is descriptive. Eligibility was not randomly assigned.
* **FF49.** Do changes in mean daily returns across the 2020-01-01 split differ by industry? Each of 6,748 trading dates contributes 49 value-weighted returns as decimals. The split defines a computational workload. Common market shocks and serial dependence make the ordinary independent-error F reference distribution unsuitable for financial inference.

<!-- empirical -->
| marr | e401 | Records | Mean inc |
|---:|---:|---:|---:|
| 0 | 0 | 2,713 | 22,167.41 |
| 0 | 1 | 1,205 | 32,552.60 |
| 1 | 0 | 3,520 | 38,681.64 |
| 1 | 1 | 2,477 | 53,822.67 |

The eligibility gap in mean income is 10,385.19 for `marr=0` and 15,141.03 for `marr=1`. The difference between those gaps is **4,755.84** in the original income units. The calculation uses unrounded cell means.

| Interaction | N | df | Error df | F | Residual MS | Partial η² |
|---|---:|---:|---:|---:|---:|---:|
| SIPP | 9,915 | 1 | 9911 | 25.000209157 | 479.6295445 | 0.0025161241 |
| FF49 | 330,652 | 48 | 330554 | 0.622236495 | 0.0002860359917 | 9.0347275e-05 |

## Same-host timings

Each entry is the median of 9 samples on Apple M4. Times are milliseconds per fit. Ratios divide each engine’s time by Rust’s time. The final column gives the maximum absolute difference from Rust across F, residual MS and both degrees of freedom.

| Input | Engine | Compute ms | Wall ms | Compute ratio | Wall ratio | Max abs. diff |
|---|---|---:|---:|---:|---:|---:|
| SIPP | Rust | 0.001121 | 2.628 | 1.00× | 1.00× | 0 |
| SIPP | Clang | 0.001010 | 2.563 | 0.90× | 0.98× | 0 |
| SIPP | NumPy | 0.016548 | 51.854 | 14.77× | 19.73× | 1.49e-13 |
| SIPP | R | 0.066667 | 125.044 | 59.49× | 47.58× | 1.14e-13 |
| SIPP | Stata | 4.250000 | 690.192 | 3792.78× | 262.61× | 8.99e-13 |
| FF49 | Rust | 0.034406 | 12.088 | 1.00× | 1.00× | 0 |
| FF49 | Clang | 0.038438 | 19.350 | 1.12× | 1.60× | 2.22e-16 |
| FF49 | NumPy | 0.220934 | 69.079 | 6.42× | 5.71× | 2.33e-15 |
| FF49 | R | 1.600000 | 178.407 | 46.50× | 14.76× | 1.55e-15 |
| FF49 | Stata | 671.000000 | 1344.532 | 19502.13× | 111.23× | 2.33e-15 |
<!-- empirical -->

[Raw samples, versions, checksums and absolute errors](benchmarks/results.json) cover Rust 1.101.0, Apple Clang 21.0.0, Python 3.12.13 with NumPy 2.6.0, R 4.6.2 and StataNow 19.5 SE. Rust was faster than Clang on FF49 and slower on SIPP. FF49 fell short of a 10× compute advantage over NumPy.

### What was timed

All engines estimate the same complete K × 2 interaction. For stratum i, let dᵢ be the difference of its two cell means and wᵢ = 1 / (1/nᵢ₀ + 1/nᵢ₁). The interaction SS is the weighted sum of squared deviations of dᵢ from their weighted mean. Dividing by K − 1 and by the pooled within-cell mean square gives F. The [validation script](benchmarks/validate.py) also fits the full Type III model and checks the interaction against this calculation.

* [Rust](crates/glmanova-core/src/grouped.rs) and [C](benchmarks/interaction.c) use blocked, shifted sums and sums of squares on contiguous cells with a second pass for cancellation. Both run on one thread with native CPU optimization. Rust uses release level 3, fat LTO and one codegen unit. Clang uses `-O3 -mcpu=native` and explicit vector pairs.
* [NumPy](benchmarks/bench_numpy.py) uses grouped reductions and a residual dot product. [R](benchmarks/bench.R) uses cell means and sample variances. [Stata](benchmarks/bench_stata.do) runs `anova y a##b` and `testparm i.a#i.b`. Stata fits the full model and computes further statistics. Its ratios include that extra work. These timings apply only to this interaction, with no speed claim for general MANOVA, post-hoc tests or SPSS.
* [Measurement](benchmarks/measure.py) prepares the same sorted three-column CSV for all engines before timing. Compute samples follow one warmup fit and exclude import, grouping for the specialized kernels, process launch and output. Each sample averages the recorded number of repetitions to resolve short durations. Stata uses `timer on 1` and `timer off 1`. Wall samples independently launch a fresh process, import the CSV, fit once and exit. They include any runtime and package startup. No warmup or batch time is divided into wall measurements.

## Usage

```bash
cargo build --locked --release --bins
glm=target/release/glmanova
sipp=data/sipp1991_401k.csv

"$glm" anova --csv "$sipp" --dv inc --factors marr,e401 --ss III
"$glm" anova --csv "$sipp" --dv inc --factors marr,e401 --covariates age,educ \
  --emmeans e401 --se hc3 --posthoc bonferroni --json
"$glm" posthoc --csv "$sipp" --group marr --dv inc --method games-howell --json
"$glm" manova --csv "$sipp" --factors marr,e401 --dvs inc,net_tfa --json

# Each trading date is one row with three matched returns.
gzip -dc data/ff49_daily_2000_2026.csv.gz > target/ff49.csv
"$glm" rm-anova --csv target/ff49.csv --within Industry:3 --dvs Agric,Food,Soda --json
```

Replace `--csv PATH` with `--input-json PATH` for a JSON array of objects. Use scalar values and JSON null for missing fields. CSV supports quoted delimiters, embedded newlines and escaped quotes. Empty fields, absent JSON keys, dots, NA, N/A, NaN and null in selected columns cause listwise deletion, reported on stderr. Other malformed numeric values and infinities fail. Factor levels follow first appearance after deletion. Dunnett's `--control` is zero-based. JSON renders undefined or infinite statistics as null.

### Statistical scope

* `FittedGlm::fit` accepts a `FactorialDataset` and `DesignLayout`. Type I follows term order, Type II excludes containing terms, and Types III and IV construct estimable hypotheses. Type IV depends on level order with empty cells. Inspect zero df and EMMEANS estimability before interpreting a contrast. The CLI orders covariates before factorial terms. ANOVA reports η², partial η², ω² and partial ω² in JSON.
* MANOVA uses Cholesky whitening and symmetric eigenvalues for Pillai, Wilks, Hotelling–Lawley and Roy. The output distinguishes exact F cases and approximations, including Rao's transformation and Roy's upper bound. Singular residual SSCPs are rejected. Diagnostics include Levene, median-centered Brown–Forsythe and Box's M when defined.
* Repeated measures use orthonormal Helmert contrasts and support crossed within factors and between-subject effects. List DVs with the last within factor varying fastest. JSON includes Mauchly's W, assumed sphericity, Greenhouse–Geisser, Huynh–Feldt and lower-bound tests.
* EMMEANS average equally over other factor levels at the sample covariate means. The library also accepts custom covariate values. Post-hoc options include Tukey–Kramer, Bonferroni, Sidak, Dunnett and Scheffé. Games–Howell uses raw group variances via `posthoc`. Dunnett's common-control integral assumes independent group means. For correlated adjusted means with more than two treatment contrasts its correlation model is approximate.
* `ContrastInference::standard_error` accepts any estimable coefficient contrast. For EMMEANS use `--se hc0` through `hc3`, `--se crv1` through `crv3` with `--cluster COLUMN`, `--se hac --lags L` or `--se wild --draws B --seed S`. These return additional standard errors. Classical F tests, intervals and post-hoc adjustments retain their original covariance assumptions. HAC uses Bartlett weights in retained row order. The fixed-design wild bootstrap uses Rademacher multipliers on OLS residuals.

### Limits

Fixed effects only. Complex survey weights, random effects, likelihood-based missing-data models and cross-classified clustering are outside this implementation. The full factorial builder limits expanded designs to 4,096 columns. Robust inference constructs a dense observation design. Direct IBM SPSS output parity remains unverified.

## Local verification

```bash
./scripts/verify.sh
./scripts/verify.sh --measure
```

The first command runs locked release tests, the original generated regression cases, real-data checks, and validation of the saved timings and Markdown tables. It requires Rust, Clang and Python with NumPy, SciPy, pandas and statsmodels. Set `PYTHON` to select an interpreter. The second command regenerates the timing receipt and tables on macOS and requires R with data.table and licensed StataNow SE. Set `RSCRIPT` or `STATA` to override their executable paths. Verification is entirely local.

[Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license for code](LICENSE)
