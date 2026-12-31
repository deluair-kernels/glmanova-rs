//! Homogeneity of variance & covariance diagnostics:
//! - Levene's Test (mean-centered)
//! - Brown-Forsythe Test (median-centered, standard df and SPSS Welch-adjusted df)
//! - Trimmed-mean Levene Test
//! - Box's M Test of Equality of Covariance Matrices (exact F and chi-square approximations)

use crate::error::{GlmError, Result};
use crate::linalg::{accum_outer_upper, log_det_spd, Matrix};
use crate::special::{chi2_sf, f_sf};

/// Centering strategy for Levene / Brown-Forsythe test.
#[derive(serde::Serialize, Debug, Clone, Copy, PartialEq)]
pub enum LeveneCenter {
    /// Classic Levene (1960): group mean.
    Mean,
    /// Brown-Forsythe (1974): group median.
    Median,
    /// Trimmed mean (proportion trimmed from each tail, e.g. 0.05 for SPSS 5% trimmed mean).
    TrimmedMean(f64),
}

/// Result of a Levene or Brown-Forsythe test of homogeneity of variances.
#[derive(serde::Serialize, Debug, Clone)]
pub struct LeveneResult {
    pub center: LeveneCenter,
    pub f_value: f64,
    pub df1: f64,
    pub df2: f64,
    pub p_value: f64,
    /// SPSS median-based Welch-Satterthwaite adjusted df2 and corresponding p-value.
    pub adjusted_df2: f64,
    pub adjusted_p_value: f64,
    pub n_groups: usize,
    pub n_obs: usize,
}

/// Result of Box's M test of equality of covariance matrices across groups.
#[derive(serde::Serialize, Debug, Clone)]
pub struct BoxMResult {
    pub box_m: f64,
    pub f_value: f64,
    pub df1: f64,
    pub df2: f64,
    pub p_value: f64,
    pub chi2_value: f64,
    pub chi2_df: f64,
    pub chi2_p_value: f64,
    pub n_groups: usize,
    pub n_dvs: usize,
}

/// Exact O(n) average median using `select_nth_unstable_by` on a scratch slice.
#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    let mid = n / 2;
    buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        buf[mid]
    } else {
        let upper = buf[mid];
        let lower = buf[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lower + upper)
    }
}

fn trimmed_mean_in_place(buf: &mut [f64], trim: f64) -> f64 {
    buf.sort_by(|a, b| a.total_cmp(b));
    let n = buf.len();
    let k = ((n as f64) * trim.clamp(0.0, 0.49)).floor() as usize;
    let slice = if 2 * k < n { &buf[k..n - k] } else { buf };
    slice.iter().sum::<f64>() / slice.len() as f64
}

/// Compute Levene's or Brown-Forsythe test across arbitrary non-empty group labels `groups[i]`
/// and scalar responses `y[i]`.
pub fn levene_test(groups: &[usize], y: &[f64], center: LeveneCenter) -> Result<LeveneResult> {
    if groups.len() != y.len() || groups.is_empty() {
        return Err(GlmError::DimensionMismatch(
            "groups and y must have identical non-zero length".into(),
        ));
    }
    let n = y.len();
    let max_g = groups.iter().copied().max().unwrap_or(0);
    let mut counts = vec![0usize; max_g + 1];
    for &g in groups {
        counts[g] += 1;
    }

    // Compact non-empty groups into contiguous bucket arrays
    let mut map = vec![usize::MAX; max_g + 1];
    let mut g_sizes = Vec::new();
    for (g, &c) in counts.iter().enumerate() {
        if c > 0 {
            map[g] = g_sizes.len();
            g_sizes.push(c);
        }
    }
    let k = g_sizes.len();
    if k < 2 {
        return Err(GlmError::InvalidInput(
            "Levene/Brown-Forsythe test requires at least 2 non-empty groups".into(),
        ));
    }
    if n <= k {
        return Err(GlmError::InsufficientDegreesOfFreedom(
            "n_obs must exceed number of groups for Levene test".into(),
        ));
    }

    // Zero-allocation fast path for Mean-centered Levene (avoids N-element scatter/gather)
    if matches!(center, LeveneCenter::Mean) {
        let mut g_sums = vec![0.0_f64; k];
        for i in 0..n {
            g_sums[map[groups[i]]] += y[i];
        }
        for g in 0..k {
            g_sums[g] /= g_sizes[g] as f64;
        }
        let mut z_sums = vec![0.0_f64; k];
        let mut z_sum_sq = vec![0.0_f64; k];
        let mut grand_z_sum = 0.0;
        for i in 0..n {
            let idx = map[groups[i]];
            let z = (y[i] - g_sums[idx]).abs();
            z_sums[idx] += z;
            z_sum_sq[idx] += z * z;
            grand_z_sum += z;
        }
        let grand_z_mean = grand_z_sum / n as f64;
        let mut ss_between = 0.0;
        let mut ss_within = 0.0;
        let mut denom_adj = 0.0;
        for g in 0..k {
            let ng = g_sizes[g] as f64;
            let z_bar = z_sums[g] / ng;
            let d = z_bar - grand_z_mean;
            ss_between += ng * d * d;
            let ss_g = (z_sum_sq[g] - z_sums[g] * z_bar).max(0.0);
            ss_within += ss_g;
            if g_sizes[g] > 1 {
                denom_adj += (ss_g * ss_g) / (ng - 1.0);
            }
        }
        let df1 = (k - 1) as f64;
        let df2 = (n - k) as f64;
        let f_val = if ss_within > 0.0 {
            (ss_between / df1) / (ss_within / df2)
        } else if ss_between > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let p_val = f_sf(f_val, df1, df2);
        let adjusted_df2 = if denom_adj > 0.0 {
            (ss_within * ss_within) / denom_adj
        } else {
            df2
        };
        let adjusted_p_value = f_sf(f_val, df1, adjusted_df2);
        return Ok(LeveneResult {
            center,
            f_value: f_val,
            df1,
            df2,
            p_value: p_val,
            adjusted_df2,
            adjusted_p_value,
            n_groups: k,
            n_obs: n,
        });
    }

    // Bucket observations in one linear pass (single flat buffer + offsets for cache locality)
    let mut offsets = vec![0usize; k + 1];
    for g in 0..k {
        offsets[g + 1] = offsets[g] + g_sizes[g];
    }
    let mut cursor = offsets[..k].to_vec();
    let mut buckets = vec![0.0_f64; n];
    for i in 0..n {
        let idx = map[groups[i]];
        buckets[cursor[idx]] = y[i];
        cursor[idx] += 1;
    }

    // Compute per-group centers and absolute deviations z_ij = |y_ij - c_i|
    let mut z_means = vec![0.0_f64; k];
    let mut z_ss_within = vec![0.0_f64; k];
    let mut grand_z_sum = 0.0;

    for g in 0..k {
        let slice = &mut buckets[offsets[g]..offsets[g + 1]];
        let ng = slice.len() as f64;
        let c_g = match center {
            LeveneCenter::Mean => slice.iter().sum::<f64>() / ng,
            LeveneCenter::Median => median_in_place(slice),
            LeveneCenter::TrimmedMean(prop) => trimmed_mean_in_place(slice, prop),
        };
        let mut z_sum = 0.0;
        for v in slice.iter_mut() {
            *v = (*v - c_g).abs();
            z_sum += *v;
        }
        let z_bar = z_sum / ng;
        z_means[g] = z_bar;
        grand_z_sum += z_sum;

        let mut ss_g = 0.0;
        for &zv in slice.iter() {
            let d = zv - z_bar;
            ss_g += d * d;
        }
        z_ss_within[g] = ss_g;
    }

    let grand_z_mean = grand_z_sum / n as f64;
    let mut ss_between = 0.0;
    let mut ss_within = 0.0;
    let mut denom_adj = 0.0;
    for g in 0..k {
        let ng = g_sizes[g] as f64;
        let d = z_means[g] - grand_z_mean;
        ss_between += ng * d * d;
        ss_within += z_ss_within[g];
        if g_sizes[g] > 1 {
            denom_adj += (z_ss_within[g] * z_ss_within[g]) / (ng - 1.0);
        }
    }

    let df1 = (k - 1) as f64;
    let df2 = (n - k) as f64;
    let f_val = if ss_within > 0.0 {
        (ss_between / df1) / (ss_within / df2)
    } else if ss_between > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_val = f_sf(f_val, df1, df2);

    // SPSS Welch-Satterthwaite adjusted df2 for Brown-Forsythe median test
    let adjusted_df2 = if denom_adj > 0.0 {
        (ss_within * ss_within) / denom_adj
    } else {
        df2
    };
    let adjusted_p_value = f_sf(f_val, df1, adjusted_df2);

    Ok(LeveneResult {
        center,
        f_value: f_val,
        df1,
        df2,
        p_value: p_val,
        adjusted_df2,
        adjusted_p_value,
        n_groups: k,
        n_obs: n,
    })
}

/// Compute Box's M directly from pre-accumulated per-cell centered SSCP matrices and counts
/// (zero extra passes over observations when fused with MANOVA).
pub fn box_m_from_cell_sscps(cell_counts: &[usize], cell_sscps: &[Matrix]) -> Result<BoxMResult> {
    if cell_counts.len() != cell_sscps.len() || cell_sscps.is_empty() {
        return Err(GlmError::DimensionMismatch(
            "cell_counts and cell_sscps must have matching non-zero length".into(),
        ));
    }
    let p = cell_sscps[0].rows;
    let mut valid = Vec::new();
    for (g, &c) in cell_counts.iter().enumerate() {
        if c > p {
            valid.push((c, &cell_sscps[g]));
        }
    }
    let k = valid.len();
    if k < 2 {
        return Err(GlmError::InsufficientDegreesOfFreedom(format!(
            "Box's M requires at least 2 groups with n_g > n_dvs ({p}); found {k}"
        )));
    }

    let mut s_pool = Matrix::zeros(p, p);
    let mut s_g_mat = Matrix::zeros(p, p);
    let mut total_v = 0.0;
    let mut sum_v_logdet = 0.0;
    let mut sum_inv_v = 0.0;
    let mut sum_inv_v2 = 0.0;

    for (cnt, sscp) in valid {
        let vg = (cnt - 1) as f64;
        let inv_vg = 1.0 / vg;
        total_v += vg;
        sum_inv_v += 1.0 / vg;
        sum_inv_v2 += 1.0 / (vg * vg);
        for r in 0..p {
            for c in r..p {
                let val = sscp.data[r * p + c];
                s_pool.data[r * p + c] += val;
                let cov_val = val * inv_vg;
                s_g_mat.data[r * p + c] = cov_val;
                s_g_mat.data[c * p + r] = cov_val;
            }
        }
        sum_v_logdet += vg * log_det_spd(&s_g_mat)?;
    }

    let inv_total_v = 1.0 / total_v;
    for r in 0..p {
        for c in r..p {
            let cov_val = s_pool.data[r * p + c] * inv_total_v;
            s_pool.data[r * p + c] = cov_val;
            s_pool.data[c * p + r] = cov_val;
        }
    }
    let ld_pool = log_det_spd(&s_pool)?;
    let box_m = (total_v * ld_pool - sum_v_logdet).max(0.0);

    let pf = p as f64;
    let kf = k as f64;
    let df1 = 0.5 * pf * (pf + 1.0) * (kf - 1.0);
    let c1 = (sum_inv_v - 1.0 / total_v) * (2.0 * pf * pf + 3.0 * pf - 1.0)
        / (6.0 * (pf + 1.0) * (kf - 1.0));
    let c2 = (sum_inv_v2 - 1.0 / (total_v * total_v)) * (pf - 1.0) * (pf + 2.0)
        / (6.0 * (kf - 1.0));

    let (f_value, df2) = if c2 > c1 * c1 {
        let df2 = (df1 + 2.0) / (c2 - c1 * c1);
        let b = df1 / (1.0 - c1 - df1 / df2);
        (box_m / b, df2)
    } else if (c1 * c1 - c2).abs() > 1e-15 {
        let df2 = (df1 + 2.0) / (c1 * c1 - c2);
        let b = df2 / (1.0 - c1 + 2.0 / df2);
        let f = if (b - box_m) > 1e-15 {
            (df2 * box_m) / (df1 * (b - box_m))
        } else {
            f64::INFINITY
        };
        (f, df2)
    } else {
        (box_m * (1.0 - c1) / df1, 1e12)
    };

    let p_value = f_sf(f_value, df1, df2);
    let chi2_value = (box_m * (1.0 - c1)).max(0.0);
    let chi2_p_value = chi2_sf(chi2_value, df1);

    Ok(BoxMResult {
        box_m,
        f_value,
        df1,
        df2,
        p_value,
        chi2_value,
        chi2_df: df1,
        chi2_p_value,
        n_groups: k,
        n_dvs: p,
    })
}

/// Box's M Test of Equality of Covariance Matrices across groups.
/// - `groups`: group index for each observation (length `n_obs`)
/// - `y`: flat row-major response matrix (`n_obs * n_dvs`)
/// - `n_dvs`: number of dependent variables $p$
pub fn box_m_test(groups: &[usize], y: &[f64], n_dvs: usize) -> Result<BoxMResult> {
    if n_dvs == 0 {
        return Err(GlmError::InvalidInput("n_dvs must be >= 1".into()));
    }
    let n = groups.len();
    if y.len() != n * n_dvs || n == 0 {
        return Err(GlmError::DimensionMismatch(
            "y length must equal groups.len() * n_dvs".into(),
        ));
    }

    let max_g = groups.iter().copied().max().unwrap_or(0);
    let mut counts = vec![0usize; max_g + 1];
    for &g in groups {
        counts[g] += 1;
    }

    // Only groups with n_g > n_dvs have non-singular covariance matrices
    let mut map = vec![usize::MAX; max_g + 1];
    let mut g_sizes = Vec::new();
    for (g, &c) in counts.iter().enumerate() {
        if c > n_dvs {
            map[g] = g_sizes.len();
            g_sizes.push(c);
        }
    }
    let k = g_sizes.len();
    if k < 2 {
        return Err(GlmError::InsufficientDegreesOfFreedom(format!(
            "Box's M requires at least 2 groups with n_g > n_dvs ({n_dvs}); found {k}"
        )));
    }

    let p = n_dvs;
    let pp = p * p;
    let y0 = &y[0..p];

    // Single-pass shifted covariance accumulation (flat cache-friendly buffer, halves DRAM reads)
    let mut sum_sh = vec![0.0_f64; k * p];
    let mut sscp_sh = vec![0.0_f64; k * pp];
    let mut d_stack = [0.0_f64; 16];
    let mut d_heap = if p > 16 { vec![0.0_f64; p] } else { Vec::new() };

    for i in 0..n {
        let idx = map[groups[i]];
        if idx == usize::MAX {
            continue;
        }
        let y_row = &y[i * p..(i + 1) * p];
        let s_row = &mut sum_sh[idx * p..(idx + 1) * p];
        let mat_base = idx * pp;

        if p <= 16 {
            let dv = &mut d_stack[..p];
            for j in 0..p {
                let v = y_row[j] - y0[j];
                dv[j] = v;
                s_row[j] += v;
            }
            accum_outer_upper(&mut sscp_sh[mat_base..mat_base + pp], dv, p);
        } else {
            for j in 0..p {
                let v = y_row[j] - y0[j];
                d_heap[j] = v;
                s_row[j] += v;
            }
            for r in 0..p {
                let dr = d_heap[r];
                let dst = &mut sscp_sh[mat_base + r * p + r..mat_base + r * p + p];
                for (acc, &dc) in dst.iter_mut().zip(&d_heap[r..p]) {
                    *acc += dr * dc;
                }
            }
        }
    }

    let mut s_pool = Matrix::zeros(p, p);
    let mut s_g_mat = Matrix::zeros(p, p);
    let mut total_v = 0.0;
    let mut sum_v_logdet = 0.0;
    let mut sum_inv_v = 0.0;
    let mut sum_inv_v2 = 0.0;

    for g in 0..k {
        let ng = g_sizes[g] as f64;
        let vg = ng - 1.0;
        let inv_ng = 1.0 / ng;
        let inv_vg = 1.0 / vg;
        total_v += vg;
        sum_inv_v += 1.0 / vg;
        sum_inv_v2 += 1.0 / (vg * vg);

        let sum_g = &sum_sh[g * p..(g + 1) * p];
        let mat_base = g * pp;
        for r in 0..p {
            let sr = sum_g[r];
            for c in r..p {
                let centered = sscp_sh[mat_base + r * p + c] - sr * sum_g[c] * inv_ng;
                s_pool.data[r * p + c] += centered;
                let cov_val = centered * inv_vg;
                s_g_mat.data[r * p + c] = cov_val;
                s_g_mat.data[c * p + r] = cov_val;
            }
        }
        let ld_g = log_det_spd(&s_g_mat)?;
        sum_v_logdet += vg * ld_g;
    }

    let inv_total_v = 1.0 / total_v;
    for r in 0..p {
        for c in r..p {
            let cov_val = s_pool.data[r * p + c] * inv_total_v;
            s_pool.data[r * p + c] = cov_val;
            s_pool.data[c * p + r] = cov_val;
        }
    }
    let ld_pool = log_det_spd(&s_pool)?;
    let box_m = (total_v * ld_pool - sum_v_logdet).max(0.0);

    let pf = p as f64;
    let kf = k as f64;
    let df1 = 0.5 * pf * (pf + 1.0) * (kf - 1.0);

    let c1 = (sum_inv_v - 1.0 / total_v) * (2.0 * pf * pf + 3.0 * pf - 1.0)
        / (6.0 * (pf + 1.0) * (kf - 1.0));
    let c2 = (sum_inv_v2 - 1.0 / (total_v * total_v)) * (pf - 1.0) * (pf + 2.0)
        / (6.0 * (kf - 1.0));

    let (f_value, df2) = if c2 > c1 * c1 {
        let df2 = (df1 + 2.0) / (c2 - c1 * c1);
        let b = df1 / (1.0 - c1 - df1 / df2);
        (box_m / b, df2)
    } else if (c1 * c1 - c2).abs() > 1e-15 {
        let df2 = (df1 + 2.0) / (c1 * c1 - c2);
        let b = df2 / (1.0 - c1 + 2.0 / df2);
        let f = if (b - box_m) > 1e-15 {
            (df2 * box_m) / (df1 * (b - box_m))
        } else {
            f64::INFINITY
        };
        (f, df2)
    } else {
        // Degenerate c2 == c1^2: chi-square limit F = M(1-c1)/df1 with infinite df2
        (box_m * (1.0 - c1) / df1, 1e12)
    };

    let p_value = f_sf(f_value, df1, df2);
    let chi2_value = (box_m * (1.0 - c1)).max(0.0);
    let chi2_p_value = chi2_sf(chi2_value, df1);

    Ok(BoxMResult {
        box_m,
        f_value,
        df1,
        df2,
        p_value,
        chi2_value,
        chi2_df: df1,
        chi2_p_value,
        n_groups: k,
        n_dvs: p,
    })
}
