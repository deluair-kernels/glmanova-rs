# Codebase Ledger — `glmanova-rs`

Authoritative module map, numerical algorithms, verified invariants, and local verification receipts.

## Workspace Layout

```
glmanova-rs/
├── Cargo.toml                            # Workspace manifest (opt-level=3, lto="fat", codegen-units=1)
├── crates/
│   ├── glmanova-core/                    # Pure Rust library (zero external crate dependencies)
│   │   ├── src/
│   │   │   ├── lib.rs                    # Public API re-exports
│   │   │   ├── error.rs                  # GlmError enum & Result alias
│   │   │   ├── special.rs                # Lanczos ln_gamma, Lentz beta/gamma CF, Cody erfc, F/t/chi2/Q/Dunnett
│   │   │   ├── linalg.rs                 # Row-major Matrix, Cholesky, ginv_psd_cholesky, Householder QL eigen, RREF
│   │   │   ├── design.rs                 # FactorSpec, ModelTerm containment, single-pass cell sufficient stats
│   │   │   ├── glm.rs                    # FittedGlm, Type I/II/III/IV SS (Goodnight 1980), effect sizes
│   │   │   ├── manova.rs                 # Generalized H*E^-1 MANOVA (Pillai, Wilks, HL, Roy), fused Box's M
│   │   │   ├── repeated.rs               # Within/mixed RM-ANOVA, Helmert/Kronecker M_W, Mauchly W, GG/HF/LB
│   │   │   ├── diagnostics.rs            # Levene, Brown-Forsythe (+ Welch df), trimmed Levene, Box's M
│   │   │   └── posthoc.rs                # EMMEANS + Tukey HSD, Games-Howell, Bonferroni, Sidak, Dunnett, Scheffe
│   │   └── tests/
│   │       └── comprehensive_tests.rs    # 9 end-to-end integration tests covering all modules
│   └── glmanova-cli/                     # Zero-dependency CLI & in-process benchmark runner
│       └── src/
│           ├── main.rs                   # `glmanova` CLI (CSV input, SPSS tables & JSON output)
│           └── bench.rs                  # `glmanova-bench` in-process benchmark binary (SplitMix64)
├── benchmarks/
│   ├── reference.c                       # Equivalent Clang -O3 C reference for all 3 workloads
│   ├── check.py                          # Python/NumPy/SciPy parity verifier & results.json generator
│   └── results.json                      # Measured 15-run same-host benchmarks & numerical checksums
└── scripts/
    └── verify.sh                         # 100% local CI gate (zero hosted GitHub Actions)
```

## Key Algorithms & Invariants

1. **Single-Pass Shift-Centered Sufficient Statistics (`design.rs`):**
   - Shifts responses by `y[0]` during one linear $O(N)$ pass, then applies the exact parallel shift $Y_c^\top Y_c = Y_{\text{sh}}^\top Y_{\text{sh}} - N \delta \delta^\top$ to prevent catastrophic cancellation without a second pass over DRAM.
   - Const-generic scanners (`scan_no_cov_const::<D>`, `scan_fused_cell_sscp_const::<D>`) monomorphize for $D \in [1, 12]$ with general fallback for arbitrary $D$.
2. **Reflexive Cholesky Generalized Inverse & Sequential Type I/II (`linalg.rs`, `glm.rs`):**
   - `ginv_psd_cholesky` builds $(X^\top X)^-$ on independent pivot columns in $O(P^3/6)$ satisfying $G G^- G = G$ and $G^- G G^- = G^-$, guaranteeing exact invariance of every estimable contrast $L\hat{\beta}$ and $L G^- L^\top$.
   - Type I runs all terms in one Forward-Doolittle pivoted-zero Cholesky pass; Type II computes $H_{\text{reg}}(C_{\text{base}} \cup C_t) - H_{\text{reg}}(C_{\text{base}})$ via one block Cholesky pass per term.
3. **Goodnight (1980) Estimable Functions for Type III & Type IV (`glm.rs`):**
   - Permutes canonical RREF basis of $X^\top X$ into $[B \mid E \mid A]$.
   - Type III orthogonalizes $R^{(E)}_A$ against $\text{row}(R^{(A)}_A)$.
   - Type IV eliminates non-participating interaction columns using $R^{(A)}$ and orthogonalizes within the residual nullspace $N_i$; reduces identically to Type III when all cells are observed.
4. **Cancellation-Free Studentized Range & Exact Unbalanced Dunnett (`special.rs`, `posthoc.rs`):**
   - Studentized range survival $P(Q_{k, df} \ge q)$ integrates the positive identity $a^{k-1} - (a-b)^{k-1} = b \sum_{j=0}^{k-2} a^j (a-b)^{k-2-j}$ using Cody (1969) `erfc` and adaptive Gauss-Legendre quadrature.
   - Dunnett evaluates the exact 2D rank-1 multivariate-$t$ integral with $\rho_j = n_j / (n_j + n_c)$ for arbitrary unbalanced group sizes.

## Verification Receipts

- **Local Gate Command:** `./scripts/verify.sh`
- **Cargo Tests:** 9/9 passed (`test_special_functions_exact`, `test_balanced_2way_all_ss_types_identical`, `test_unbalanced_2way_exact_type_iii_vs_analytical_cell_means`, `test_empty_cell_2x3_type_iii_vs_type_iv_analytical`, `test_manova_and_box_m`, `test_repeated_measures_sphericity_and_mixed_split_plot`, `test_levene_and_all_six_posthoc_methods`, `test_ancova_emmeans_posthoc_and_fused_manova`, `test_two_way_crossed_within_subjects_rm_anova`).
- **Cross-Implementation Parity (`benchmarks/check.py`):**
  - `factorial_ancova`: 43 metrics verified vs Python/NumPy/SciPy (`max_rel_err = 8.80e-11`), checksum vs C (`rel_err = 1.41e-14`).
  - `manova_multivariate`: 17 metrics verified vs Python/NumPy/SciPy (`max_rel_err = 4.52e-13`), checksum vs C (`rel_err = 3.96e-15`).
  - `mixed_rm_anova`: 17 metrics verified vs Python/NumPy/SciPy (`max_rel_err = 1.93e-12`), checksum vs C (`rel_err = 1.04e-15`).
  - CLI end-to-end JSON verified on empty-cell $2 \times 3$ dataset across Type I, II, III, and IV.
- **Hosted CI Gate:** Zero `.github/workflows/*.yml` files.
