//! Within-Subjects and Mixed Split-Plot Repeated-Measures ANOVA:
//! - Multi-way crossed within-subjects factors + arbitrary between-subjects factors & covariates
//! - Exact orthonormal Helmert/Kronecker contrast matrices M_W
//! - Mauchly's W Test of Sphericity (exact Box chi-square approximation)
//! - Greenhouse-Geisser (1959), Huynh-Feldt (1976), and Lower-Bound df corrections
//! - Exact SPSS Between-Subjects, Within-Subjects Univariate, and Within-Subjects Multivariate tables

use crate::design::{DesignLayout, FactorialDataset};
use crate::error::{GlmError, Result};
use crate::glm::{FittedGlm, SsType};
use crate::linalg::{sym_eigen, Matrix};
use crate::manova::{multivariate_tests_from_he, ManovaEffect};
use crate::special::{chi2_sf, f_sf};

/// Specification of a single within-subjects repeated-measures factor.
#[derive(serde::Serialize, Debug, Clone)]
pub struct WithinFactorSpec {
    pub name: String,
    pub num_levels: usize,
    pub level_names: Vec<String>,
}

impl WithinFactorSpec {
    pub fn new(name: impl Into<String>, num_levels: usize) -> Result<Self> {
        if num_levels < 2 {
            return Err(GlmError::InvalidInput(
                "within-subjects factor must have at least 2 levels".into(),
            ));
        }
        let name = name.into();
        let level_names = (0..num_levels).map(|i| format!("{name}_{i}")).collect();
        Ok(Self {
            name,
            num_levels,
            level_names,
        })
    }
}

/// Mauchly's Test of Sphericity and Epsilon corrections for one within-subjects effect.
#[derive(serde::Serialize, Debug, Clone)]
pub struct SphericityResult {
    pub within_effect: String,
    pub contrast_df: usize,
    pub mauchly_w: f64,
    pub approx_chi2: f64,
    pub mauchly_df: usize,
    pub p_value: f64,
    pub greenhouse_geisser: f64,
    pub huynh_feldt: f64,
    pub lower_bound: f64,
}

/// Single correction variant (Sphericity Assumed, GG, HF, or Lower-Bound).
#[derive(serde::Serialize, Debug, Clone)]
pub struct AdjustedFTest {
    pub correction: &'static str,
    pub epsilon: f64,
    pub df1: f64,
    pub df2: f64,
    pub ms_effect: f64,
    pub ms_error: f64,
    pub f_value: f64,
    pub p_value: f64,
}

/// One within-subjects or mixed (within x between) ANOVA effect.
#[derive(serde::Serialize, Debug, Clone)]
pub struct WithinEffectRow {
    pub source: String,
    pub within_effect: String,
    pub between_effect: String,
    pub ss_effect: f64,
    pub ss_error: f64,
    pub df_effect_uncorrected: usize,
    pub df_error_uncorrected: usize,
    pub partial_eta_sq: f64,
    pub partial_omega_sq: f64,
    pub sphericity_assumed: AdjustedFTest,
    pub greenhouse_geisser: AdjustedFTest,
    pub huynh_feldt: AdjustedFTest,
    pub lower_bound: AdjustedFTest,
    pub multivariate: ManovaEffect,
}

/// One row of the Between-Subjects Effects table in Repeated-Measures ANOVA.
#[derive(serde::Serialize, Debug, Clone)]
pub struct BetweenEffectRow {
    pub source: String,
    pub ss: f64,
    pub df: usize,
    pub ms: f64,
    pub f_value: f64,
    pub p_value: f64,
    pub partial_eta_sq: f64,
    pub partial_omega_sq: f64,
}

/// Complete Repeated-Measures ANOVA result (pure within-subjects or mixed split-plot).
#[derive(serde::Serialize, Debug, Clone)]
pub struct RepeatedMeasuresResult {
    pub ss_type: SsType,
    pub n_subjects: usize,
    pub n_measures: usize,
    pub between_error_ss: f64,
    pub between_error_df: usize,
    pub between_error_ms: f64,
    pub between_effects: Vec<BetweenEffectRow>,
    pub sphericity: Vec<SphericityResult>,
    pub within_effects: Vec<WithinEffectRow>,
}

/// Build 1D unit averaging vector u_k = (1/sqrt(k)) * 1_k (shape k x 1).
fn unit_mean_col(k: usize) -> Matrix {
    let val = 1.0 / (k as f64).sqrt();
    Matrix {
        rows: k,
        cols: 1,
        data: vec![val; k],
    }
}

/// Build 1D orthonormal Helmert contrast matrix C_k (shape k x (k-1))
/// satisfying C_k^T C_k = I_{k-1} and C_k^T 1_k = 0.
fn orthonormal_helmert(k: usize) -> Matrix {
    let cols = k - 1;
    let mut m = Matrix::zeros(k, cols);
    for j in 0..cols {
        let jf = (j + 1) as f64;
        let norm = (jf * (jf + 1.0)).sqrt();
        let pos = 1.0 / norm;
        for r in 0..=j {
            m.set(r, j, pos);
        }
        m.set(j + 1, j, -jf / norm);
    }
    m
}

/// Kronecker product A (x) B.
fn kronecker(a: &Matrix, b: &Matrix) -> Matrix {
    let rows = a.rows * b.rows;
    let cols = a.cols * b.cols;
    let mut out = Matrix::zeros(rows, cols);
    for i in 0..a.rows {
        for j in 0..a.cols {
            let a_ij = a.get(i, j);
            if a_ij != 0.0 {
                for r in 0..b.rows {
                    for c in 0..b.cols {
                        out.set(i * b.rows + r, j * b.cols + c, a_ij * b.get(r, c));
                    }
                }
            }
        }
    }
    out
}

/// Compute M^T * S * M for symmetric S (K x K) and transformation M (K x m).
fn sandwich_mt_s_m(m: &Matrix, s: &Matrix) -> Result<Matrix> {
    let sm = s.matmul(m)?;
    m.xty(&sm)
}

fn generate_nonempty_subsets(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for order in 1..=n {
        let mut cur = Vec::with_capacity(order);
        fn rec(n: usize, k: usize, start: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if cur.len() == k {
                out.push(cur.clone());
                return;
            }
            let rem = k - cur.len();
            for i in start..=(n - rem) {
                cur.push(i);
                rec(n, k, i + 1, cur, out);
                cur.pop();
            }
        }
        rec(n, order, 0, &mut cur, &mut out);
    }
    out
}

/// Compute Mauchly's W sphericity test and GG/HF/Lower-Bound epsilons from the
/// transformed error SSCP matrix E_W (m x m), total subjects N, and error df_e.
pub fn compute_sphericity(
    within_effect: impl Into<String>,
    e_w: &Matrix,
    n_subjects: usize,
    df_e: usize,
) -> Result<SphericityResult> {
    let within_effect = within_effect.into();
    let m = e_w.rows;
    if m == 0 || m != e_w.cols || df_e < m || df_e >= n_subjects {
        return Err(GlmError::InvalidInput(
            "invalid contrast dimensions or residual df".into(),
        ));
    }
    if m == 1 {
        return Ok(SphericityResult {
            within_effect,
            contrast_df: m,
            mauchly_w: 1.0,
            approx_chi2: 0.0,
            mauchly_df: 0,
            p_value: f64::NAN,
            greenhouse_geisser: 1.0,
            huynh_feldt: 1.0,
            lower_bound: 1.0,
        });
    }

    let eig = sym_eigen(e_w)?;
    let mf = m as f64;
    let trace_e: f64 = eig.eigenvalues.iter().map(|&v| v.max(0.0)).sum();
    let trace_e2: f64 = eig.eigenvalues.iter().map(|&v| {
        let vp = v.max(0.0);
        vp * vp
    }).sum();

    let lower_bound = 1.0 / mf;
    let gg = if trace_e2 > 0.0 {
        ((trace_e * trace_e) / (mf * trace_e2)).clamp(lower_bound, 1.0)
    } else {
        lower_bound
    };

    // Huynh-Feldt (1976) exact SPSS GLM formula:
    // eps_HF = (N * m * eps_GG - 2) / (m * (df_E - m * eps_GG)), clamped to [lower_bound, 1.0]
    let df_ef = df_e as f64;
    let n_f = n_subjects as f64;
    let hf_denom = mf * (df_ef - mf * gg);
    let hf = if hf_denom > 1e-12 {
        ((n_f * mf * gg - 2.0) / hf_denom).clamp(lower_bound, 1.0)
    } else {
        1.0
    };

    // Mauchly's W = det(E_W) / (tr(E_W) / m)^m
    let mean_ev = trace_e / mf;
    let min_ev = eig.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let (w, chi2, mauchly_df, p_val) = if mean_ev <= 0.0 || min_ev <= 1e-15 * mean_ev {
        let mdf = m * (m + 1) / 2 - 1;
        (0.0, f64::INFINITY, mdf, 0.0)
    } else {
        let log_det: f64 = eig.eigenvalues.iter().map(|&v| v.ln()).sum();
        let log_w = (log_det - mf * mean_ev.ln()).min(0.0);
        let w_val = log_w.exp().clamp(0.0, 1.0);
        let mdf = m * (m + 1) / 2 - 1;
        // Exact Box chi-square correction factor (Anderson 1958 / SPSS GLM Algorithms)
        let d_factor = 1.0 - (2.0 * mf * mf + mf + 2.0) / (6.0 * mf * df_ef);
        let chi2_val = (-df_ef * d_factor * log_w).max(0.0);
        let p = chi2_sf(chi2_val, mdf as f64);
        (w_val, chi2_val, mdf, p)
    };

    Ok(SphericityResult {
        within_effect,
        contrast_df: m,
        mauchly_w: w,
        approx_chi2: chi2,
        mauchly_df,
        p_value: p_val,
        greenhouse_geisser: gg,
        huynh_feldt: hf,
        lower_bound,
    })
}

/// Run a complete Within-Subjects or Mixed Split-Plot Repeated-Measures ANOVA.
///
/// - `data`: rows are subjects; `data.responses` has `K = prod(within_factors.num_levels)` columns
///   ordered in row-major Cartesian product of `within_factors`.
/// - `between_layout`: between-subjects design (must include Intercept; may have 0+ between factors and covariates).
/// - `within_factors`: one or more crossed within-subjects factors.
pub fn repeated_measures_anova(
    data: &FactorialDataset,
    between_layout: DesignLayout,
    within_factors: &[WithinFactorSpec],
    ss_type: SsType,
) -> Result<RepeatedMeasuresResult> {
    if within_factors.is_empty() {
        return Err(GlmError::InvalidInput(
            "at least one within-subjects factor is required".into(),
        ));
    }
    let expected_k = within_factors
        .iter()
        .try_fold(1usize, |n, w| n.checked_mul(w.num_levels))
        .ok_or_else(|| GlmError::InvalidInput("within-factor size overflow".into()))?;
    if data.n_responses() != expected_k {
        return Err(GlmError::DimensionMismatch(format!(
            "dataset has {} response columns, but within-subjects factors require {}",
            data.n_responses(),
            expected_k
        )));
    }

    let glm = FittedGlm::fit(data, between_layout)?;

    // Precompute H_B and df_B for every between-subjects term once
    let n_between_terms = glm.layout.terms.len();
    let mut between_h = Vec::with_capacity(n_between_terms);
    for t_idx in 0..n_between_terms {
        between_h.push(glm.term_hypothesis_sscp(t_idx, ss_type)?);
    }

    // 1. Between-Subjects Effects Table via M_avg = kron(u_{k_0}, ..., u_{k_{r-1}})
    let mut m_avg = unit_mean_col(within_factors[0].num_levels);
    for wf in &within_factors[1..] {
        m_avg = kronecker(&m_avg, &unit_mean_col(wf.num_levels));
    }
    let e_between_mat = sandwich_mt_s_m(&m_avg, &glm.error_sscp)?;
    let between_error_ss = e_between_mat.get(0, 0).max(0.0);
    let between_error_df = glm.error_df;
    let between_error_ms = between_error_ss / between_error_df as f64;
    let n_f = glm.n_obs as f64;

    let mut between_effects = Vec::with_capacity(n_between_terms);
    for (t_idx, term) in glm.layout.terms.iter().enumerate() {
        let (ref h_mat, df_b) = between_h[t_idx];
        let h_b_mat = sandwich_mt_s_m(&m_avg, h_mat)?;
        let ss = h_b_mat.get(0, 0).max(0.0);
        let ms = if df_b > 0 { ss / df_b as f64 } else { 0.0 };
        let f_val = if df_b > 0 { ms / between_error_ms } else { 0.0 };
        let p_val = if df_b > 0 {
            f_sf(f_val, df_b as f64, between_error_df as f64)
        } else {
            1.0
        };
        let partial_eta_sq = if ss + between_error_ss > 0.0 {
            ss / (ss + between_error_ss)
        } else {
            0.0
        };
        let p_omega_den = ss + (n_f - df_b as f64) * between_error_ms;
        let partial_omega_sq = if p_omega_den > 0.0 {
            (ss - df_b as f64 * between_error_ms) / p_omega_den
        } else {
            0.0
        };
        between_effects.push(BetweenEffectRow {
            source: term.name.clone(),
            ss,
            df: df_b,
            ms,
            f_value: f_val,
            p_value: p_val,
            partial_eta_sq,
            partial_omega_sq,
        });
    }

    // 2. Within-Subjects Effects & Mixed Between x Within Interactions
    let subsets = generate_nonempty_subsets(within_factors.len());
    let mut sphericity_list = Vec::with_capacity(subsets.len());
    let mut within_effects = Vec::new();

    for subset in &subsets {
        let within_name = subset
            .iter()
            .map(|&i| within_factors[i].name.as_str())
            .collect::<Vec<_>>()
            .join(":");

        // Build M_W via Kronecker product
        let mut m_w = if subset.contains(&0) {
            orthonormal_helmert(within_factors[0].num_levels)
        } else {
            unit_mean_col(within_factors[0].num_levels)
        };
        for (f_idx, wf) in within_factors.iter().enumerate().skip(1) {
            let factor_m = if subset.contains(&f_idx) {
                orthonormal_helmert(wf.num_levels)
            } else {
                unit_mean_col(wf.num_levels)
            };
            m_w = kronecker(&m_w, &factor_m);
        }

        let m_df = m_w.cols;
        let e_w = sandwich_mt_s_m(&m_w, &glm.error_sscp)?;
        let sph = compute_sphericity(within_name.clone(), &e_w, glm.n_obs, glm.error_df)?;

        let ss_error_w = e_w.trace().max(0.0);
        let df_error_w = glm.error_df * m_df;

        for (t_idx, b_term) in glm.layout.terms.iter().enumerate() {
            let (ref h_b, df_b) = between_h[t_idx];
            let h_bw = sandwich_mt_s_m(&m_w, h_b)?;
            let ss_eff = h_bw.trace().max(0.0);
            let df_eff = df_b * m_df;

            let source = if b_term.is_intercept() {
                within_name.clone()
            } else {
                format!("{within_name}:{}", b_term.name)
            };

            let make_adj = |correction: &'static str, eps: f64| -> AdjustedFTest {
                let df1 = (df_eff as f64) * eps;
                let df2 = (df_error_w as f64) * eps;
                let ms_eff = if df1 > 0.0 { ss_eff / df1 } else { 0.0 };
                let ms_err = if df2 > 0.0 { ss_error_w / df2 } else { 0.0 };
                let f_val = if df1 > 0.0 { ms_eff / ms_err } else { 0.0 };
                let p_val = if df1 > 0.0 && df2 > 0.0 {
                    f_sf(f_val, df1, df2)
                } else {
                    1.0
                };
                AdjustedFTest {
                    correction,
                    epsilon: eps,
                    df1,
                    df2,
                    ms_effect: ms_eff,
                    ms_error: ms_err,
                    f_value: f_val,
                    p_value: p_val,
                }
            };

            let partial_eta_sq = if ss_eff + ss_error_w > 0.0 {
                ss_eff / (ss_eff + ss_error_w)
            } else {
                0.0
            };
            let ms_err_uncorr = if df_error_w > 0 {
                ss_error_w / df_error_w as f64
            } else {
                0.0
            };
            let total_within_n = (glm.n_obs * m_df) as f64;
            let p_omega_den = ss_eff + (total_within_n - df_eff as f64) * ms_err_uncorr;
            let partial_omega_sq = if p_omega_den > 0.0 {
                (ss_eff - df_eff as f64 * ms_err_uncorr) / p_omega_den
            } else {
                0.0
            };

            let multivariate = multivariate_tests_from_he(
                source.clone(),
                &h_bw,
                &e_w,
                df_b,
                glm.error_df,
            )?;

            within_effects.push(WithinEffectRow {
                source,
                within_effect: within_name.clone(),
                between_effect: b_term.name.clone(),
                ss_effect: ss_eff,
                ss_error: ss_error_w,
                df_effect_uncorrected: df_eff,
                df_error_uncorrected: df_error_w,
                partial_eta_sq,
                partial_omega_sq,
                sphericity_assumed: make_adj("Sphericity Assumed", 1.0),
                greenhouse_geisser: make_adj("Greenhouse-Geisser", sph.greenhouse_geisser),
                huynh_feldt: make_adj("Huynh-Feldt", sph.huynh_feldt),
                lower_bound: make_adj("Lower-Bound", sph.lower_bound),
                multivariate,
            });
        }

        sphericity_list.push(sph);
    }

    Ok(RepeatedMeasuresResult {
        ss_type,
        n_subjects: glm.n_obs,
        n_measures: expected_k,
        between_error_ss,
        between_error_df,
        between_error_ms,
        between_effects,
        sphericity: sphericity_list,
        within_effects,
    })
}
