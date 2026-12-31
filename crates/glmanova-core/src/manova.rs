//! Multivariate Analysis of Variance (MANOVA) via the generalized eigenproblem H * E^{-1}.
//! Implements Pillai's Trace, Wilks' Lambda (Rao's F), Hotelling-Lawley Trace, and Roy's Largest Root
//! matching IBM SPSS GLM Multivariate Algorithms.

use crate::design::{build_gram_and_cell_sscp, DesignLayout, FactorialDataset};
use crate::diagnostics::{box_m_from_cell_sscps, box_m_test, BoxMResult};
use crate::error::Result;
use crate::glm::{AnovaTable, FittedGlm, SsType};
use crate::linalg::{generalized_eigen_he, Matrix};
use crate::special::f_sf;

/// One multivariate test criterion (Pillai, Wilks, Hotelling-Lawley, or Roy).
#[derive(serde::Serialize, Debug, Clone)]
pub struct MultivariateCriterion {
    pub name: &'static str,
    pub value: f64,
    pub f_value: f64,
    pub hypothesis_df: f64,
    pub error_df: f64,
    pub p_value: f64,
    pub partial_eta_sq: f64,
    pub is_exact_f: bool,
}

/// Complete multivariate test results for one model effect.
#[derive(serde::Serialize, Debug, Clone)]
pub struct ManovaEffect {
    pub source: String,
    pub hypothesis_df: usize,
    pub error_df: usize,
    pub n_dvs: usize,
    pub eigenvalues: Vec<f64>,
    pub pillai: MultivariateCriterion,
    pub wilks: MultivariateCriterion,
    pub hotelling_lawley: MultivariateCriterion,
    pub roy: MultivariateCriterion,
}

/// Full MANOVA result across all model effects plus optional univariate follow-ups.
#[derive(serde::Serialize, Debug, Clone)]
pub struct ManovaResult {
    pub ss_type: SsType,
    pub response_names: Vec<String>,
    pub effects: Vec<ManovaEffect>,
    pub error_sscp: Matrix,
    pub error_df: usize,
    pub n_obs: usize,
}

/// Compute all four MANOVA criteria (Pillai, Wilks, Hotelling-Lawley, Roy) from
/// hypothesis SSCP matrix H (p x p) and error SSCP matrix E (p x p).
pub fn multivariate_tests_from_he(
    source: impl Into<String>,
    h: &Matrix,
    e: &Matrix,
    df_h: usize,
    df_e: usize,
) -> Result<ManovaEffect> {
    let source = source.into();
    let p = h.rows;
    let q = df_h;
    let s = p.min(q);

    if s == 0 || df_e == 0 {
        let empty = |name: &'static str, val: f64| MultivariateCriterion {
            name,
            value: val,
            f_value: 0.0,
            hypothesis_df: 0.0,
            error_df: 0.0,
            p_value: 1.0,
            partial_eta_sq: 0.0,
            is_exact_f: true,
        };
        return Ok(ManovaEffect {
            source,
            hypothesis_df: df_h,
            error_df: df_e,
            n_dvs: p,
            eigenvalues: vec![],
            pillai: empty("Pillai's Trace", 0.0),
            wilks: empty("Wilks' Lambda", 1.0),
            hotelling_lawley: empty("Hotelling-Lawley Trace", 0.0),
            roy: empty("Roy's Largest Root", 0.0),
        });
    }

    if df_e < p || crate::linalg::cholesky(e).is_err() {
        return Err(crate::GlmError::SingularMatrix("MANOVA requires positive definite residual SSCP; check redundant responses and residual df".into()));
    }
    let all_eigs = generalized_eigen_he(h, e)?;
    let eigs: Vec<f64> = all_eigs.into_iter().take(s).collect();

    let pf = p as f64;
    let qf = q as f64;
    let sf = s as f64;
    let v_e = df_e as f64;
    let m = ((pf - qf).abs() - 1.0) * 0.5;
    let n = (v_e - pf - 1.0) * 0.5;

    // 1. Pillai's Trace: V = sum lambda_i / (1 + lambda_i)
    let pillai_v: f64 = eigs.iter().map(|&lam| lam / (1.0 + lam)).sum();
    let pillai_df1 = sf * (2.0 * m + sf + 1.0);
    let pillai_df2 = sf * (2.0 * n + sf + 1.0);
    let pillai_f = if (sf - pillai_v) > 1e-15 && pillai_df1 > 0.0 && pillai_df2 > 0.0 {
        ((2.0 * n + sf + 1.0) / (2.0 * m + sf + 1.0)) * (pillai_v / (sf - pillai_v))
    } else if pillai_v > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let pillai_p = if pillai_df1 > 0.0 && pillai_df2 > 0.0 {
        f_sf(pillai_f, pillai_df1, pillai_df2)
    } else {
        f64::NAN
    };
    let pillai_eta = (pillai_v / sf).clamp(0.0, 1.0);

    // 2. Wilks' Lambda: Lambda = prod 1 / (1 + lambda_i), Rao's F approximation
    let log_lambda = -eigs.iter().map(|x| x.ln_1p()).sum::<f64>();
    let wilks_l = log_lambda.exp();
    let r = v_e - (pf - qf + 1.0) * 0.5;
    let u = (pf * qf - 2.0) * 0.25;
    let denom_t = pf * pf + qf * qf - 5.0;
    let t = if denom_t > 0.0 {
        ((pf * pf * qf * qf - 4.0) / denom_t).sqrt()
    } else {
        1.0
    };
    let wilks_df1 = pf * qf;
    let wilks_df2 = r * t - 2.0 * u;
    let lam_pow = wilks_l.powf(1.0 / t);
    let wilks_f = if lam_pow > 1e-15 && wilks_df1 > 0.0 && wilks_df2 > 0.0 {
        (-log_lambda / t).exp_m1() * (wilks_df2 / wilks_df1)
    } else if wilks_l < 1.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let wilks_p = if wilks_df1 > 0.0 && wilks_df2 > 0.0 {
        f_sf(wilks_f, wilks_df1, wilks_df2)
    } else {
        f64::NAN
    };
    let wilks_eta = (-(log_lambda / sf).exp_m1()).clamp(0.0, 1.0);

    // 3. Hotelling-Lawley Trace: T = sum lambda_i (Pillai / SPSS / R exact F formula)
    let hl_t: f64 = eigs.iter().sum();
    let hl_df1 = sf * (2.0 * m + sf + 1.0);
    let hl_df2 = 2.0 * (sf * n + 1.0);
    let hl_f = if hl_df1 > 0.0 && hl_df2 > 0.0 {
        (hl_df2 * hl_t) / (sf * hl_df1)
    } else {
        f64::NAN
    };
    let hl_p = if hl_df1 > 0.0 && hl_df2 > 0.0 {
        f_sf(hl_f, hl_df1, hl_df2)
    } else {
        f64::NAN
    };
    let hl_eta = (hl_t / (hl_t + sf)).clamp(0.0, 1.0);

    // 4. Roy's Largest Root: Theta = lambda_1 (SPSS convention, upper bound F)
    let roy_val = eigs[0];
    let r_star = pf.max(qf);
    let roy_df1 = r_star;
    let roy_df2 = v_e - r_star + qf;
    let roy_f = if roy_df1 > 0.0 && roy_df2 > 0.0 {
        roy_val * (roy_df2 / roy_df1)
    } else {
        f64::NAN
    };
    let roy_p = if roy_df1 > 0.0 && roy_df2 > 0.0 {
        f_sf(roy_f, roy_df1, roy_df2)
    } else {
        f64::NAN
    };
    let roy_eta = (roy_val / (1.0 + roy_val)).clamp(0.0, 1.0);

    Ok(ManovaEffect {
        source,
        hypothesis_df: df_h,
        error_df: df_e,
        n_dvs: p,
        eigenvalues: eigs,
        pillai: MultivariateCriterion {
            name: "Pillai's Trace",
            value: pillai_v,
            f_value: pillai_f,
            hypothesis_df: pillai_df1,
            error_df: pillai_df2,
            p_value: pillai_p,
            partial_eta_sq: pillai_eta,
            is_exact_f: s == 1,
        },
        wilks: MultivariateCriterion {
            name: "Wilks' Lambda",
            value: wilks_l,
            f_value: wilks_f,
            hypothesis_df: wilks_df1,
            error_df: wilks_df2,
            p_value: wilks_p,
            partial_eta_sq: wilks_eta,
            is_exact_f: s <= 2,
        },
        hotelling_lawley: MultivariateCriterion {
            name: "Hotelling-Lawley Trace",
            value: hl_t,
            f_value: hl_f,
            hypothesis_df: hl_df1,
            error_df: hl_df2,
            p_value: hl_p,
            partial_eta_sq: hl_eta,
            is_exact_f: s == 1,
        },
        roy: MultivariateCriterion {
            name: "Roy's Largest Root",
            value: roy_val,
            f_value: roy_f,
            hypothesis_df: roy_df1,
            error_df: roy_df2,
            p_value: roy_p,
            partial_eta_sq: roy_eta,
            is_exact_f: s == 1,
        },
    })
}

impl FittedGlm {
    /// Run full MANOVA across all model terms for the specified SS type.
    pub fn manova(&self, ss_type: SsType) -> Result<ManovaResult> {
        let mut effects = Vec::with_capacity(self.layout.terms.len());
        for (t_idx, term) in self.layout.terms.iter().enumerate() {
            let (h, df_h) = self.term_hypothesis_sscp(t_idx, ss_type)?;
            let eff = multivariate_tests_from_he(
                term.name.clone(),
                &h,
                &self.error_sscp,
                df_h,
                self.error_df,
            )?;
            effects.push(eff);
        }
        Ok(ManovaResult {
            ss_type,
            response_names: self.response_names.clone(),
            effects,
            error_sscp: self.error_sscp.clone(),
            error_df: self.error_df,
            n_obs: self.n_obs,
        })
    }

    /// Fused single-pass MANOVA + Box's M test of covariance homogeneity.
    /// Accumulates both the GLM Gram matrices and per-cell SSCP matrices in ONE O(N) pass.
    pub fn fit_manova_with_box_m(
        data: &FactorialDataset,
        layout: DesignLayout,
        ss_type: SsType,
    ) -> Result<(Self, ManovaResult, BoxMResult)> {
        layout.validate(data)?;
        let (stats, cell_sscps) = build_gram_and_cell_sscp(data, &layout);
        let box_m = if !cell_sscps.is_empty() {
            box_m_from_cell_sscps(&stats.cell_counts, &cell_sscps)?
        } else {
            let cell_ids: Vec<usize> = (0..data.n_obs)
                .map(|i| layout.cell_index(data.obs_factors(i)))
                .collect();
            box_m_test(&cell_ids, &data.responses, data.n_responses())?
        };
        let glm = if data.n_covariates() > 0 {
            Self::fit_svd(data, layout, stats)?
        } else {
            Self::from_sufficient_stats(data.n_obs, data.response_names.clone(), layout, stats)?
        };
        let manova = glm.manova(ss_type)?;
        Ok((glm, manova, box_m))
    }

    /// Run univariate follow-up ANOVA tables for every dependent variable in a MANOVA model.
    pub fn univariate_followups(&self, ss_type: SsType) -> Result<Vec<AnovaTable>> {
        (0..self.n_responses)
            .map(|dv| self.anova_table(dv, ss_type))
            .collect()
    }
}
