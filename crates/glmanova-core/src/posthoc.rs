//! Estimated Marginal Means (EMMEANS / Least-Squares Means) and Post-Hoc Multiple Comparisons:
//! - Tukey HSD (Tukey-Kramer for unbalanced designs)
//! - Games-Howell (unequal variances & unequal n, Welch-Satterthwaite df)
//! - Bonferroni
//! - Sidak
//! - Dunnett (many-to-one vs control, exact unbalanced multivariate-t integral)
//! - Scheffe (simultaneous all-contrasts F-bound)

use crate::error::{GlmError, Result};
use crate::glm::FittedGlm;
use crate::special::{
    dunnett_quantile, dunnett_sf, f_quantile, f_sf, studentized_range_quantile,
    studentized_range_sf, t_quantile, t_sf_two_sided, SQRT_TWO,
};

/// Single Estimated Marginal Mean (Least-Squares Mean) entry.
#[derive(serde::Serialize, Debug, Clone)]
pub struct EmmeanEntry {
    pub level_indices: Vec<usize>,
    pub label: String,
    pub estimable: bool,
    pub mean: f64,
    pub std_error: f64,
    pub df: usize,
    pub ci_lower: f64,
    pub ci_upper: f64,
    /// Exact parameter-space contrast vector l (length P) defining this marginal mean.
    pub contrast_vec: Vec<f64>,
    pub observed_n: usize,
}

/// Collection of Estimated Marginal Means for a target factor or factor interaction.
#[derive(serde::Serialize, Debug, Clone)]
pub struct EmmeansTable {
    pub response_name: String,
    pub target_factors: Vec<String>,
    pub covariate_values: Vec<(String, f64)>,
    pub alpha: f64,
    pub entries: Vec<EmmeanEntry>,
}

/// Post-hoc multiple comparison procedure.
#[derive(serde::Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostHocMethod {
    TukeyHsd,
    GamesHowell,
    Bonferroni,
    Sidak,
    Dunnett {
        control_index: usize,
        two_sided: bool,
    },
    Scheffe,
}

/// Single pairwise post-hoc contrast result.
#[derive(serde::Serialize, Debug, Clone)]
pub struct PairwiseContrast {
    pub group_i: usize,
    pub group_j: usize,
    pub label_i: String,
    pub label_j: String,
    pub mean_diff: f64,
    pub std_error: f64,
    /// q for Tukey/Games-Howell, t for Bonferroni/Sidak/Dunnett, F for Scheffe.
    pub statistic: f64,
    pub df: f64,
    pub p_value: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub significant: bool,
}

/// Full post-hoc comparison table.
#[derive(serde::Serialize, Debug, Clone)]
pub struct PostHocTable {
    pub method: PostHocMethod,
    pub alpha: f64,
    pub contrasts: Vec<PairwiseContrast>,
}

impl FittedGlm {
    /// Compute Estimated Marginal Means (EMMEANS / LSMEANS) for `target_factors`
    /// evaluated at sample grand means of covariates (or custom `cov_values`).
    pub fn emmeans(
        &self,
        dv_idx: usize,
        target_factors: &[usize],
        cov_values: Option<&[f64]>,
        alpha: f64,
    ) -> Result<EmmeansTable> {
        if dv_idx >= self.n_responses {
            return Err(GlmError::InvalidInput("invalid dv_idx for emmeans".into()));
        }
        if !(alpha > 0. && alpha < 1.)
            || target_factors
                .iter()
                .enumerate()
                .any(|(i, f)| target_factors[..i].contains(f))
        {
            return Err(GlmError::InvalidInput(
                "invalid alpha or duplicate EMMEANS factor".into(),
            ));
        }
        if target_factors.is_empty() {
            return Err(GlmError::InvalidInput(
                "emmeans requires at least one target factor".into(),
            ));
        }
        for &f in target_factors {
            if f >= self.layout.factors.len() {
                return Err(GlmError::InvalidInput(format!(
                    "invalid factor index {f} in emmeans"
                )));
            }
        }
        let cov_vals: Vec<f64> = match cov_values {
            Some(v) => {
                if v.len() != self.layout.covariate_names.len() {
                    return Err(GlmError::DimensionMismatch(
                        "cov_values length mismatch".into(),
                    ));
                }
                v.to_vec()
            }
            None => self.cov_grand_mean.clone(),
        };

        let nf = self.layout.factors.len();
        let p = self.layout.total_cols;
        let mse = self.error_sscp.get(dv_idx, dv_idx).max(0.0) / self.error_df as f64;
        let t_crit = t_quantile(1.0 - 0.5 * alpha, self.error_df as f64);

        let other_factors: Vec<usize> = (0..nf)
            .filter(|f| !target_factors.contains(f))
            .collect();
        let n_target_combos: usize = target_factors
            .iter()
            .map(|&f| self.layout.factors[f].num_levels)
            .product();
        let n_other_combos: usize = other_factors
            .iter()
            .map(|&f| self.layout.factors[f].num_levels)
            .product::<usize>()
            .max(1);

        let mut entries = Vec::with_capacity(n_target_combos);
        let beta_col: Vec<f64> = (0..p).map(|r| self.beta_raw.get(r, dv_idx)).collect();

        for combo_idx in 0..n_target_combos {
            // Decode target factor levels
            let mut rem = combo_idx;
            let mut t_levels = vec![0usize; target_factors.len()];
            for i in (0..target_factors.len()).rev() {
                let nl = self.layout.factors[target_factors[i]].num_levels;
                t_levels[i] = rem % nl;
                rem /= nl;
            }
            let label = target_factors
                .iter()
                .enumerate()
                .map(|(i, &f)| self.layout.factors[f].level_names[t_levels[i]].as_str())
                .collect::<Vec<_>>()
                .join(":");

            // Build balanced marginal contrast vector averaging equally over all other factor combos
            let mut l_vec = vec![0.0_f64; p];
            let weight = 1.0 / n_other_combos as f64;
            let mut obs_n = 0usize;

            let mut full_levels = vec![0usize; nf];
            for other_idx in 0..n_other_combos {
                for (i, &f) in target_factors.iter().enumerate() {
                    full_levels[f] = t_levels[i];
                }
                let mut orem = other_idx;
                for i in (0..other_factors.len()).rev() {
                    let f = other_factors[i];
                    let nl = self.layout.factors[f].num_levels;
                    full_levels[f] = orem % nl;
                    orem /= nl;
                }

                if !self.cell_counts.is_empty() {
                    let cid = self.layout.cell_index(&full_levels);
                    if cid < self.cell_counts.len() {
                        obs_n += self.cell_counts[cid];
                    }
                }

                for (t_idx, term) in self.layout.terms.iter().enumerate() {
                    let (start, _) = self.layout.term_ranges[t_idx];
                    let local = term.local_col_index(&full_levels, &self.layout.factors);
                    let mut val = weight;
                    for &c in &term.covariates {
                        val *= cov_vals[c];
                    }
                    l_vec[start + local] += val;
                }
            }

            let estimable = self.is_estimable(&l_vec);
            if estimable {
                let mean: f64 = l_vec.iter().zip(beta_col.iter()).map(|(a, b)| a * b).sum();
                let g_l = self.xtx_pinv.matvec(&l_vec)?;
                let quad: f64 = l_vec.iter().zip(g_l.iter()).map(|(a, b)| a * b).sum();
                let se = (mse * quad.max(0.0)).sqrt();
                entries.push(EmmeanEntry {
                    level_indices: t_levels,
                    label,
                    estimable: true,
                    mean,
                    std_error: se,
                    df: self.error_df,
                    ci_lower: mean - t_crit * se,
                    ci_upper: mean + t_crit * se,
                    contrast_vec: l_vec,
                    observed_n: obs_n,
                });
            } else {
                entries.push(EmmeanEntry {
                    level_indices: t_levels,
                    label,
                    estimable: false,
                    mean: f64::NAN,
                    std_error: f64::NAN,
                    df: self.error_df,
                    ci_lower: f64::NAN,
                    ci_upper: f64::NAN,
                    contrast_vec: l_vec,
                    observed_n: obs_n,
                });
            }
        }

        Ok(EmmeansTable {
            response_name: self.response_names[dv_idx].clone(),
            target_factors: target_factors
                .iter()
                .map(|&f| self.layout.factors[f].name.clone())
                .collect(),
            covariate_values: self
                .layout
                .covariate_names
                .iter()
                .cloned()
                .zip(cov_vals)
                .collect(),
            alpha,
            entries,
        })
    }

    /// Pairwise post-hoc comparisons on Estimated Marginal Means (Tukey HSD, Bonferroni,
    /// Sidak, Dunnett, or Scheffe; note Games-Howell requires raw group variances via `posthoc_groups`).
    pub fn posthoc_emmeans(
        &self,
        dv_idx: usize,
        emmeans: &EmmeansTable,
        method: PostHocMethod,
        alpha: f64,
    ) -> Result<PostHocTable> {
        if dv_idx >= self.n_responses
            || !(alpha > 0. && alpha < 1.)
            || emmeans
                .entries
                .iter()
                .any(|e| e.contrast_vec.len() != self.layout.total_cols)
        {
            return Err(GlmError::InvalidInput("invalid post-hoc input".into()));
        }
        if matches!(method, PostHocMethod::GamesHowell) {
            return Err(GlmError::InvalidInput(
                "Games-Howell requires unpooled per-group sample variances; use posthoc_groups()"
                    .into(),
            ));
        }
        let entries = &emmeans.entries;
        let k = entries.len();
        if k < 2 {
            return Err(GlmError::InvalidInput(
                "post-hoc requires at least 2 groups".into(),
            ));
        }
        let mse = self.error_sscp.get(dv_idx, dv_idx).max(0.0) / self.error_df as f64;
        let df_e = self.error_df as f64;
        let p = self.layout.total_cols;

        // Helper to compute exact SE(l_i - l_j) = sqrt(MSE * (l_i - l_j)^T G^+ (l_i - l_j))
        let pair_se = |i: usize, j: usize| -> Result<f64> {
            let mut c = vec![0.0_f64; p];
            for idx in 0..p {
                c[idx] = entries[i].contrast_vec[idx] - entries[j].contrast_vec[idx];
            }
            let gc = self.xtx_pinv.matvec(&c)?;
            let quad: f64 = c.iter().zip(gc.iter()).map(|(a, b)| a * b).sum();
            Ok((mse * quad.max(0.0)).sqrt())
        };

        let mut contrasts = Vec::new();
        match method {
            PostHocMethod::Dunnett {
                control_index,
                two_sided,
            } => {
                if control_index >= k {
                    return Err(GlmError::InvalidInput(
                        "Dunnett control_index out of range".into(),
                    ));
                }
                if !entries[control_index].estimable {
                    return Err(GlmError::NonEstimable("Dunnett control".into()));
                }
                let control_var = entries[control_index].std_error.powi(2);
                let treat_indices: Vec<usize> = (0..k)
                    .filter(|&i| i != control_index && entries[i].estimable)
                    .collect();
                if treat_indices.is_empty() {
                    return Err(GlmError::NonEstimable(
                        "no estimable Dunnett comparisons".into(),
                    ));
                }
                let mut rhos: Vec<f64> = treat_indices
                    .iter()
                    .map(|&i| Ok((control_var / pair_se(i, control_index)?.powi(2)).clamp(0., 1.)))
                    .collect::<Result<_>>()?;
                if treat_indices.len() == 2 {
                    // With two differences their correlation is determined by three pair variances.
                    let (i, j) = (treat_indices[0], treat_indices[1]);
                    let (a, b) = (pair_se(i, control_index)?, pair_se(j, control_index)?);
                    let corr = (a * a + b * b - pair_se(i, j)?.powi(2)) / (2. * a * b);
                    if two_sided || corr >= 0. {
                        rhos.fill(corr.abs().min(1.));
                    }
                }
                let d_crit = dunnett_quantile(1.0 - alpha, &rhos, df_e, two_sided);

                for &i in &treat_indices {
                    if !entries[i].estimable || !entries[control_index].estimable {
                        continue;
                    }
                    let diff = entries[i].mean - entries[control_index].mean;
                    let se = pair_se(i, control_index)?;
                    let t_stat = if se > 0.0 { diff / se } else { 0.0 };
                    let stat_for_p = if two_sided { t_stat.abs() } else { t_stat };
                    let p_val = dunnett_sf(stat_for_p, &rhos, df_e, two_sided);
                    let half = d_crit * se;
                    contrasts.push(PairwiseContrast {
                        group_i: i,
                        group_j: control_index,
                        label_i: entries[i].label.clone(),
                        label_j: entries[control_index].label.clone(),
                        mean_diff: diff,
                        std_error: se,
                        statistic: t_stat,
                        df: df_e,
                        p_value: p_val,
                        ci_lower: diff - half,
                        ci_upper: if two_sided { diff + half } else { f64::INFINITY },
                        significant: p_val < alpha,
                    });
                }
            }
            _ => {
                let n_pairs = k * (k - 1) / 2;
                let crit_mult = match method {
                    PostHocMethod::TukeyHsd => {
                        studentized_range_quantile(1.0 - alpha, k, df_e) / SQRT_TWO
                    }
                    PostHocMethod::Bonferroni => {
                        t_quantile(1.0 - alpha / (2.0 * n_pairs as f64), df_e)
                    }
                    PostHocMethod::Sidak => {
                        let a_adj = 1.0 - (1.0 - alpha).powf(1.0 / n_pairs as f64);
                        t_quantile(1.0 - 0.5 * a_adj, df_e)
                    }
                    PostHocMethod::Scheffe => {
                        ((k - 1) as f64 * f_quantile(1.0 - alpha, (k - 1) as f64, df_e)).sqrt()
                    }
                    _ => unreachable!(),
                };

                for i in 0..k {
                    for j in (i + 1)..k {
                        if !entries[i].estimable || !entries[j].estimable {
                            continue;
                        }
                        let diff = entries[i].mean - entries[j].mean;
                        let se = pair_se(i, j)?;
                        let (stat, p_val) = match method {
                            PostHocMethod::TukeyHsd => {
                                let q = if se > 0.0 {
                                    SQRT_TWO * diff.abs() / se
                                } else {
                                    0.0
                                };
                                (q, studentized_range_sf(q, k, df_e))
                            }
                            PostHocMethod::Bonferroni => {
                                let t = if se > 0.0 { diff / se } else { 0.0 };
                                let p_raw = t_sf_two_sided(t, df_e);
                                (t, (p_raw * n_pairs as f64).min(1.0))
                            }
                            PostHocMethod::Sidak => {
                                let t = if se > 0.0 { diff / se } else { 0.0 };
                                let p_raw = t_sf_two_sided(t, df_e);
                                let p_adj = 1.0 - (1.0 - p_raw).powi(n_pairs as i32);
                                (t, p_adj.clamp(0.0, 1.0))
                            }
                            PostHocMethod::Scheffe => {
                                let f_obs = if se > 0.0 {
                                    (diff * diff) / ((k - 1) as f64 * se * se)
                                } else {
                                    0.0
                                };
                                (f_obs, f_sf(f_obs, (k - 1) as f64, df_e))
                            }
                            _ => unreachable!(),
                        };
                        let half = crit_mult * se;
                        contrasts.push(PairwiseContrast {
                            group_i: i,
                            group_j: j,
                            label_i: entries[i].label.clone(),
                            label_j: entries[j].label.clone(),
                            mean_diff: diff,
                            std_error: se,
                            statistic: stat,
                            df: df_e,
                            p_value: p_val,
                            ci_lower: diff - half,
                            ci_upper: diff + half,
                            significant: p_val < alpha,
                        });
                    }
                }
            }
        }

        Ok(PostHocTable {
            method,
            alpha,
            contrasts,
        })
    }
}

/// Group-level summary statistics for direct one-way / cell-level post-hoc procedures
/// (supports ALL 6 methods including Games-Howell unequal-variance contrasts).
#[derive(serde::Serialize, Debug, Clone)]
pub struct GroupSummary {
    pub label: String,
    pub n: usize,
    pub mean: f64,
    pub variance: f64,
}

/// Compute per-group summaries from group labels and scalar observations in O(N).
pub fn summarize_groups(
    groups: &[usize],
    y: &[f64],
    level_names: Option<&[String]>,
) -> Result<Vec<GroupSummary>> {
    if groups.len() != y.len() || groups.is_empty() {
        return Err(GlmError::DimensionMismatch(
            "groups and y must have identical non-zero length".into(),
        ));
    }
    let k = groups.iter().copied().max().unwrap_or(0) + 1;
    let mut counts = vec![0usize; k];
    let mut sums = vec![0.0_f64; k];
    for (&g, &val) in groups.iter().zip(y.iter()) {
        counts[g] += 1;
        sums[g] += val;
    }
    let mut means = vec![0.0_f64; k];
    for g in 0..k {
        if counts[g] > 0 {
            means[g] = sums[g] / counts[g] as f64;
        }
    }
    let mut ss = vec![0.0_f64; k];
    for (&g, &val) in groups.iter().zip(y.iter()) {
        let d = val - means[g];
        ss[g] += d * d;
    }
    let mut out = Vec::new();
    for g in 0..k {
        if counts[g] > 0 {
            let label = level_names
                .and_then(|ln| ln.get(g))
                .cloned()
                .unwrap_or_else(|| format!("Group_{g}"));
            let var = if counts[g] > 1 {
                ss[g] / (counts[g] - 1) as f64
            } else {
                0.0
            };
            out.push(GroupSummary {
                label,
                n: counts[g],
                mean: means[g],
                variance: var,
            });
        }
    }
    Ok(out)
}

/// Run any of the 6 post-hoc procedures (Tukey HSD, Games-Howell, Bonferroni, Sidak, Dunnett, Scheffe)
/// directly on raw grouped observations.
pub fn posthoc_groups(
    groups: &[usize],
    y: &[f64],
    level_names: Option<&[String]>,
    method: PostHocMethod,
    alpha: f64,
) -> Result<PostHocTable> {
    let summaries = summarize_groups(groups, y, level_names)?;
    posthoc_from_summaries(&summaries, method, alpha)
}

/// Run any of the 6 post-hoc procedures from precomputed `GroupSummary` statistics.
pub fn posthoc_from_summaries(
    summaries: &[GroupSummary],
    method: PostHocMethod,
    alpha: f64,
) -> Result<PostHocTable> {
    let k = summaries.len();
    if k < 2 {
        return Err(GlmError::InvalidInput(
            "post-hoc requires at least 2 non-empty groups".into(),
        ));
    }
    if !(alpha > 0. && alpha < 1.)
        || summaries.iter().any(|s| {
            s.n == 0
                || !s.mean.is_finite()
                || (s.n > 1 && (!s.variance.is_finite() || s.variance < 0.))
        })
    {
        return Err(GlmError::InvalidInput(
            "invalid group summary or alpha".into(),
        ));
    }
    let total_n: usize = summaries.iter().map(|s| s.n).sum();
    if total_n <= k {
        return Err(GlmError::InsufficientDegreesOfFreedom(
            "total observations must exceed number of groups".into(),
        ));
    }
    let df_e = (total_n - k) as f64;
    let ss_within: f64 = summaries
        .iter()
        .map(|s| {
            if s.n > 1 {
                s.variance * (s.n - 1) as f64
            } else {
                0.0
            }
        })
        .sum();
    let mse = ss_within / df_e;

    let mut contrasts = Vec::new();
    match method {
        PostHocMethod::GamesHowell => {
            for i in 0..k {
                for j in (i + 1)..k {
                    let si = &summaries[i];
                    let sj = &summaries[j];
                    if si.n < 2 || sj.n < 2 {
                        return Err(GlmError::InsufficientDegreesOfFreedom(
                            "Games-Howell requires at least 2 observations per group".into(),
                        ));
                    }
                    let vi = si.variance / si.n as f64;
                    let vj = sj.variance / sj.n as f64;
                    let v_sum = vi + vj;
                    let se = v_sum.sqrt();
                    // Welch-Satterthwaite degrees of freedom
                    let df_ij = if v_sum > 0.0 {
                        (v_sum * v_sum)
                            / ((vi * vi) / (si.n - 1) as f64 + (vj * vj) / (sj.n - 1) as f64)
                    } else {
                        (si.n + sj.n - 2) as f64
                    };
                    let diff = si.mean - sj.mean;
                    let q_stat = if se > 0.0 {
                        SQRT_TWO * diff.abs() / se
                    } else {
                        0.0
                    };
                    let p_val = studentized_range_sf(q_stat, k, df_ij);
                    let q_crit = studentized_range_quantile(1.0 - alpha, k, df_ij);
                    let half = (q_crit / SQRT_TWO) * se;
                    contrasts.push(PairwiseContrast {
                        group_i: i,
                        group_j: j,
                        label_i: si.label.clone(),
                        label_j: sj.label.clone(),
                        mean_diff: diff,
                        std_error: se,
                        statistic: q_stat,
                        df: df_ij,
                        p_value: p_val,
                        ci_lower: diff - half,
                        ci_upper: diff + half,
                        significant: p_val < alpha,
                    });
                }
            }
        }
        PostHocMethod::Dunnett {
            control_index,
            two_sided,
        } => {
            if control_index >= k {
                return Err(GlmError::InvalidInput(
                    "Dunnett control_index out of range".into(),
                ));
            }
            let sc = &summaries[control_index];
            let nc = sc.n as f64;
            let treat_indices: Vec<usize> = (0..k).filter(|&i| i != control_index).collect();
            let rhos: Vec<f64> = treat_indices
                .iter()
                .map(|&i| {
                    let ni = summaries[i].n as f64;
                    ni / (ni + nc)
                })
                .collect();
            let d_crit = dunnett_quantile(1.0 - alpha, &rhos, df_e, two_sided);

            for &i in &treat_indices {
                let si = &summaries[i];
                let diff = si.mean - sc.mean;
                let se = (mse * (1.0 / si.n as f64 + 1.0 / nc)).sqrt();
                let t_stat = if se > 0.0 { diff / se } else { 0.0 };
                let stat_for_p = if two_sided { t_stat.abs() } else { t_stat };
                let p_val = dunnett_sf(stat_for_p, &rhos, df_e, two_sided);
                let half = d_crit * se;
                contrasts.push(PairwiseContrast {
                    group_i: i,
                    group_j: control_index,
                    label_i: si.label.clone(),
                    label_j: sc.label.clone(),
                    mean_diff: diff,
                    std_error: se,
                    statistic: t_stat,
                    df: df_e,
                    p_value: p_val,
                    ci_lower: diff - half,
                    ci_upper: if two_sided { diff + half } else { f64::INFINITY },
                    significant: p_val < alpha,
                });
            }
        }
        _ => {
            let n_pairs = k * (k - 1) / 2;
            let crit_mult = match method {
                PostHocMethod::TukeyHsd => {
                    studentized_range_quantile(1.0 - alpha, k, df_e) / SQRT_TWO
                }
                PostHocMethod::Bonferroni => {
                    t_quantile(1.0 - alpha / (2.0 * n_pairs as f64), df_e)
                }
                PostHocMethod::Sidak => {
                    let a_adj = 1.0 - (1.0 - alpha).powf(1.0 / n_pairs as f64);
                    t_quantile(1.0 - 0.5 * a_adj, df_e)
                }
                PostHocMethod::Scheffe => {
                    ((k - 1) as f64 * f_quantile(1.0 - alpha, (k - 1) as f64, df_e)).sqrt()
                }
                _ => unreachable!(),
            };

            for i in 0..k {
                for j in (i + 1)..k {
                    let si = &summaries[i];
                    let sj = &summaries[j];
                    let diff = si.mean - sj.mean;
                    let se = (mse * (1.0 / si.n as f64 + 1.0 / sj.n as f64)).sqrt();
                    let (stat, p_val) = match method {
                        PostHocMethod::TukeyHsd => {
                            let q = if se > 0.0 {
                                SQRT_TWO * diff.abs() / se
                            } else {
                                0.0
                            };
                            (q, studentized_range_sf(q, k, df_e))
                        }
                        PostHocMethod::Bonferroni => {
                            let t = if se > 0.0 { diff / se } else { 0.0 };
                            let p_raw = t_sf_two_sided(t, df_e);
                            (t, (p_raw * n_pairs as f64).min(1.0))
                        }
                        PostHocMethod::Sidak => {
                            let t = if se > 0.0 { diff / se } else { 0.0 };
                            let p_raw = t_sf_two_sided(t, df_e);
                            let p_adj = 1.0 - (1.0 - p_raw).powi(n_pairs as i32);
                            (t, p_adj.clamp(0.0, 1.0))
                        }
                        PostHocMethod::Scheffe => {
                            let f_obs = if se > 0.0 {
                                (diff * diff) / ((k - 1) as f64 * se * se)
                            } else {
                                0.0
                            };
                            (f_obs, f_sf(f_obs, (k - 1) as f64, df_e))
                        }
                        _ => unreachable!(),
                    };
                    let half = crit_mult * se;
                    contrasts.push(PairwiseContrast {
                        group_i: i,
                        group_j: j,
                        label_i: si.label.clone(),
                        label_j: sj.label.clone(),
                        mean_diff: diff,
                        std_error: se,
                        statistic: stat,
                        df: df_e,
                        p_value: p_val,
                        ci_lower: diff - half,
                        ci_upper: diff + half,
                        significant: p_val < alpha,
                    });
                }
            }
        }
    }

    Ok(PostHocTable {
        method,
        alpha,
        contrasts,
    })
}
