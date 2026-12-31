//! Factorial & ANCOVA design representation, term containment algebra,
//! and cache-friendly sufficient-statistics Gram matrix construction.

use crate::error::{GlmError, Result};
use crate::linalg::{accum_outer_upper, Matrix};

/// Specification of a single categorical between-subjects factor.
#[derive(Debug, Clone)]
pub struct FactorSpec {
    pub name: String,
    pub num_levels: usize,
    pub level_names: Vec<String>,
}

impl FactorSpec {
    pub fn new(name: impl Into<String>, num_levels: usize) -> Result<Self> {
        if num_levels < 2 {
            return Err(GlmError::InvalidInput(
                "factor must have at least 2 levels".into(),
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

    pub fn with_level_names(
        name: impl Into<String>,
        level_names: Vec<String>,
    ) -> Result<Self> {
        if level_names.len() < 2 {
            return Err(GlmError::InvalidInput(
                "factor must have at least 2 levels".into(),
            ));
        }
        Ok(Self {
            name: name.into(),
            num_levels: level_names.len(),
            level_names,
        })
    }
}

/// A single GLM model term: combination of categorical factors and/or continuous covariates.
/// - Intercept: `factors = []`, `covariates = []`
/// - Main effect A: `factors = [0]`, `covariates = []`
/// - Interaction A:B: `factors = [0, 1]`, `covariates = []`
/// - Covariate X: `factors = []`, `covariates = [0]`
/// - Factor-by-covariate A:X: `factors = [0]`, `covariates = [0]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelTerm {
    pub name: String,
    pub factors: Vec<usize>,
    pub covariates: Vec<usize>,
}

impl ModelTerm {
    pub fn intercept() -> Self {
        Self {
            name: "Intercept".into(),
            factors: vec![],
            covariates: vec![],
        }
    }

    pub fn is_intercept(&self) -> bool {
        self.factors.is_empty() && self.covariates.is_empty()
    }

    /// SAS/SPSS GLM containment relation: returns true iff `other` strictly contains `self`.
    /// Term B contains term A iff A != B, A.covariates == B.covariates, and A.factors is a
    /// strict subset of B.factors.
    pub fn is_contained_in(&self, other: &Self) -> bool {
        if self.covariates != other.covariates {
            return false;
        }
        if self.factors.len() >= other.factors.len() {
            return false;
        }
        self.factors.iter().all(|f| other.factors.contains(f))
    }

    /// Number of overparameterized columns owned by this term.
    pub fn num_cols(&self, factors: &[FactorSpec]) -> usize {
        self.factors
            .iter()
            .map(|&f| factors[f].num_levels)
            .product::<usize>()
            .max(1)
    }

    /// Compute the local column offset (0..num_cols) for a given observation's factor levels.
    #[inline]
    pub fn local_col_index(&self, obs_levels: &[usize], factors: &[FactorSpec]) -> usize {
        let mut idx = 0usize;
        for &f in &self.factors {
            idx = idx * factors[f].num_levels + obs_levels[f];
        }
        idx
    }

    /// Decode a local column offset back into factor level values for each factor in `self.factors`.
    pub fn decode_local_col(&self, mut col: usize, factors: &[FactorSpec]) -> Vec<usize> {
        let k = self.factors.len();
        let mut levels = vec![0usize; k];
        for i in (0..k).rev() {
            let nl = factors[self.factors[i]].num_levels;
            levels[i] = col % nl;
            col /= nl;
        }
        levels
    }
}

/// Column layout for an overparameterized GLM design matrix.
#[derive(Debug, Clone)]
pub struct DesignLayout {
    pub factors: Vec<FactorSpec>,
    pub covariate_names: Vec<String>,
    pub terms: Vec<ModelTerm>,
    /// Start column (inclusive) and end column (exclusive) for each term.
    pub term_ranges: Vec<(usize, usize)>,
    pub total_cols: usize,
    pub has_intercept: bool,
}

impl DesignLayout {
    pub(crate) fn validate(&self, data: &FactorialDataset) -> Result<()> {
        if self.total_cols == 0
            || self.factors.len() != data.n_factors()
            || self.covariate_names != data.covariate_names
            || self.factors.iter().zip(&data.factors).any(|(a, b)| {
                a.name != b.name || a.num_levels != b.num_levels || a.level_names != b.level_names
            })
        {
            return Err(GlmError::InvalidInput(
                "design does not match dataset".into(),
            ));
        }
        Ok(())
    }

    pub fn new(
        factors: Vec<FactorSpec>,
        covariate_names: Vec<String>,
        terms: Vec<ModelTerm>,
    ) -> Result<Self> {
        let mut term_ranges = Vec::with_capacity(terms.len());
        let mut offset = 0usize;
        let mut has_intercept = false;
        for term in &terms {
            for &f in &term.factors {
                if f >= factors.len() {
                    return Err(GlmError::InvalidInput(format!(
                        "term '{}' references invalid factor index {f}",
                        term.name
                    )));
                }
            }
            for &c in &term.covariates {
                if c >= covariate_names.len() {
                    return Err(GlmError::InvalidInput(format!(
                        "term '{}' references invalid covariate index {c}",
                        term.name
                    )));
                }
            }
            if term.is_intercept() {
                has_intercept = true;
            }
            let width = term.num_cols(&factors);
            term_ranges.push((offset, offset + width));
            offset += width;
        }
        Ok(Self {
            factors,
            covariate_names,
            terms,
            term_ranges,
            total_cols: offset,
            has_intercept,
        })
    }

    /// Build a standard full-factorial ANCOVA layout:
    /// Intercept + Covariates + Main Effects + 2-way, 3-way, ..., k-way Factor Interactions.
    pub fn full_factorial(
        factors: Vec<FactorSpec>,
        covariate_names: Vec<String>,
        include_intercept: bool,
    ) -> Result<Self> {
        // The expanded design stores several dense p x p matrices.
        let width = factors
            .iter()
            .try_fold(1usize, |n, f| n.checked_mul(f.num_levels.checked_add(1)?))
            .and_then(|n| n.checked_add(covariate_names.len()));
        if width.is_none_or(|p| p > 4096) {
            return Err(GlmError::InvalidInput(
                "full factorial exceeds 4096 columns".into(),
            ));
        }
        let mut terms = Vec::new();
        if include_intercept {
            terms.push(ModelTerm::intercept());
        }
        for (c_idx, c_name) in covariate_names.iter().enumerate() {
            terms.push(ModelTerm {
                name: c_name.clone(),
                factors: vec![],
                covariates: vec![c_idx],
            });
        }
        let nf = factors.len();
        for order in 1..=nf {
            let mut combo = Vec::with_capacity(order);
            generate_combinations(nf, order, 0, &mut combo, &mut |subset| {
                let name = subset
                    .iter()
                    .map(|&f| factors[f].name.as_str())
                    .collect::<Vec<_>>()
                    .join(":");
                terms.push(ModelTerm {
                    name,
                    factors: subset.to_vec(),
                    covariates: vec![],
                });
            });
        }
        Self::new(factors, covariate_names, terms)
    }

    /// Build a main-effects-only layout (Intercept + Covariates + Main Effects).
    pub fn main_effects(
        factors: Vec<FactorSpec>,
        covariate_names: Vec<String>,
        include_intercept: bool,
    ) -> Result<Self> {
        let mut terms = Vec::new();
        if include_intercept {
            terms.push(ModelTerm::intercept());
        }
        for (c_idx, c_name) in covariate_names.iter().enumerate() {
            terms.push(ModelTerm {
                name: c_name.clone(),
                factors: vec![],
                covariates: vec![c_idx],
            });
        }
        for (f_idx, f) in factors.iter().enumerate() {
            terms.push(ModelTerm {
                name: f.name.clone(),
                factors: vec![f_idx],
                covariates: vec![],
            });
        }
        Self::new(factors, covariate_names, terms)
    }

    /// Total number of Cartesian factor cells.
    pub fn total_cells(&self) -> usize {
        self.factors
            .iter()
            .map(|f| f.num_levels)
            .product::<usize>()
            .max(1)
    }

    /// Compute flat cell index from an observation's factor levels.
    #[inline]
    pub fn cell_index(&self, obs_levels: &[usize]) -> usize {
        let mut idx = 0usize;
        for (f, spec) in self.factors.iter().enumerate() {
            idx = idx * spec.num_levels + obs_levels[f];
        }
        idx
    }

    /// Decode a flat cell index back into factor levels.
    pub fn decode_cell(&self, mut cid: usize) -> Vec<usize> {
        let nf = self.factors.len();
        let mut levels = vec![0usize; nf];
        for f in (0..nf).rev() {
            let nl = self.factors[f].num_levels;
            levels[f] = cid % nl;
            cid /= nl;
        }
        levels
    }
}

fn generate_combinations<F: FnMut(&[usize])>(
    n: usize,
    k: usize,
    start: usize,
    current: &mut Vec<usize>,
    cb: &mut F,
) {
    if current.len() == k {
        cb(current);
        return;
    }
    let remaining = k - current.len();
    for i in start..=(n - remaining) {
        current.push(i);
        generate_combinations(n, k, i + 1, current, cb);
        current.pop();
    }
}

/// Complete dataset for factorial ANOVA, ANCOVA, MANOVA, or Repeated-Measures GLM.
#[derive(Debug, Clone)]
pub struct FactorialDataset {
    pub n_obs: usize,
    pub factors: Vec<FactorSpec>,
    /// Flat row-major factor level codes: length = n_obs * factors.len().
    pub factor_codes: Vec<usize>,
    pub covariate_names: Vec<String>,
    /// Flat row-major covariates: length = n_obs * covariate_names.len().
    pub covariates: Vec<f64>,
    pub response_names: Vec<String>,
    /// Flat row-major responses Y: length = n_obs * response_names.len().
    pub responses: Vec<f64>,
}

impl FactorialDataset {
    pub fn new(
        n_obs: usize,
        factors: Vec<FactorSpec>,
        factor_codes: Vec<usize>,
        covariate_names: Vec<String>,
        covariates: Vec<f64>,
        response_names: Vec<String>,
        responses: Vec<f64>,
    ) -> Result<Self> {
        if n_obs == 0 {
            return Err(GlmError::InvalidInput("dataset cannot be empty".into()));
        }
        let nf = factors.len();
        let nc = covariate_names.len();
        let nd = response_names.len();
        if nd == 0 {
            return Err(GlmError::InvalidInput(
                "at least one response variable is required".into(),
            ));
        }
        if factor_codes.len() != n_obs * nf {
            return Err(GlmError::DimensionMismatch(format!(
                "factor_codes len {} != n_obs({}) * n_factors({})",
                factor_codes.len(),
                n_obs,
                nf
            )));
        }
        if covariates.len() != n_obs * nc {
            return Err(GlmError::DimensionMismatch(format!(
                "covariates len {} != n_obs({}) * n_covs({})",
                covariates.len(),
                n_obs,
                nc
            )));
        }
        if responses.len() != n_obs * nd {
            return Err(GlmError::DimensionMismatch(format!(
                "responses len {} != n_obs({}) * n_dvs({})",
                responses.len(),
                n_obs,
                nd
            )));
        }
        if responses.iter().chain(&covariates).any(|x| !x.is_finite()) {
            return Err(GlmError::InvalidInput("nonfinite numeric input".into()));
        }
        // Validate factor code bounds
        for i in 0..n_obs {
            let row = &factor_codes[i * nf..(i + 1) * nf];
            for (f, &code) in row.iter().enumerate() {
                if code >= factors[f].num_levels {
                    return Err(GlmError::InvalidInput(format!(
                        "obs {i} factor '{}' code {code} >= num_levels {}",
                        factors[f].name, factors[f].num_levels
                    )));
                }
            }
        }
        Ok(Self {
            n_obs,
            factors,
            factor_codes,
            covariate_names,
            covariates,
            response_names,
            responses,
        })
    }

    #[inline]
    pub fn n_factors(&self) -> usize {
        self.factors.len()
    }

    #[inline]
    pub fn n_covariates(&self) -> usize {
        self.covariate_names.len()
    }

    #[inline]
    pub fn n_responses(&self) -> usize {
        self.response_names.len()
    }

    #[inline]
    pub fn obs_factors(&self, i: usize) -> &[usize] {
        let nf = self.factors.len();
        &self.factor_codes[i * nf..(i + 1) * nf]
    }

    #[inline]
    pub fn obs_covariates(&self, i: usize) -> &[f64] {
        let nc = self.covariate_names.len();
        &self.covariates[i * nc..(i + 1) * nc]
    }

    #[inline]
    pub fn obs_responses(&self, i: usize) -> &[f64] {
        let nd = self.response_names.len();
        &self.responses[i * nd..(i + 1) * nd]
    }
}

/// Sufficient statistics extracted in O(N) cache-friendly passes.
pub struct GramSufficientStats {
    pub xtx: Matrix,
    pub xty_raw: Matrix,
    pub xty_centered: Matrix,
    pub yty_centered: Matrix,
    pub y_grand_mean: Vec<f64>,
    pub cov_grand_mean: Vec<f64>,
    pub cell_counts: Vec<usize>,
}

/// Build exact overparameterized Gram matrices X^T X, X^T Y, and centered Y^T Y
/// in O(N) using single-pass shift-centered cell-sufficient-statistics
/// (or sparse active-column streaming for huge cell counts).
pub fn build_gram_sufficient_stats(
    data: &FactorialDataset,
    layout: &DesignLayout,
) -> GramSufficientStats {
    let n = data.n_obs;
    let nf = data.n_factors();
    let nc = data.n_covariates();
    let nd = data.n_responses();
    let p = layout.total_cols;
    let total_cells = layout.total_cells();

    // Fast path: single-pass cell-sufficient statistics when total_cells <= 4096 and cov order <= 1
    let max_cov_order = layout
        .terms
        .iter()
        .map(|t| t.covariates.len())
        .max()
        .unwrap_or(0);

    if total_cells <= 4096 && max_cov_order <= 1 {
        return build_via_cell_stats_single_pass(data, layout);
    }

    // Compute grand means for general sparse streaming fallback
    let mut y_grand_mean = vec![0.0; nd];
    for i in 0..n {
        let y = data.obs_responses(i);
        for d in 0..nd {
            y_grand_mean[d] += y[d];
        }
    }
    let inv_n = 1.0 / n as f64;
    for m in &mut y_grand_mean {
        *m *= inv_n;
    }

    let mut cov_grand_mean = vec![0.0; nc];
    if nc > 0 {
        for i in 0..n {
            let z = data.obs_covariates(i);
            for c in 0..nc {
                cov_grand_mean[c] += z[c];
            }
        }
        for m in &mut cov_grand_mean {
            *m *= inv_n;
        }
    }

    // General sparse active-column streaming path (zero N x P allocation!)
    let mut xtx = Matrix::zeros(p, p);
    let mut xty_raw = Matrix::zeros(p, nd);
    let mut xty_centered = Matrix::zeros(p, nd);
    let mut yty_centered = Matrix::zeros(nd, nd);
    let mut cell_counts = if total_cells <= 65536 {
        vec![0usize; total_cells]
    } else {
        vec![]
    };

    let n_terms = layout.terms.len();
    let mut active_cols = vec![0usize; n_terms];
    let mut active_vals = vec![0.0_f64; n_terms];
    let mut yc = vec![0.0_f64; nd];

    for i in 0..n {
        let fl = &data.factor_codes[i * nf..(i + 1) * nf];
        let z = &data.covariates[i * nc..(i + 1) * nc];
        let y = &data.responses[i * nd..(i + 1) * nd];

        if !cell_counts.is_empty() {
            cell_counts[layout.cell_index(fl)] += 1;
        }

        for d in 0..nd {
            yc[d] = y[d] - y_grand_mean[d];
        }
        for d1 in 0..nd {
            let yd1 = yc[d1];
            for d2 in d1..nd {
                yty_centered.data[d1 * nd + d2] += yd1 * yc[d2];
            }
        }

        for (t_idx, term) in layout.terms.iter().enumerate() {
            let (start, _) = layout.term_ranges[t_idx];
            let local = term.local_col_index(fl, &layout.factors);
            let mut val = 1.0;
            for &c in &term.covariates {
                val *= z[c];
            }
            active_cols[t_idx] = start + local;
            active_vals[t_idx] = val;
        }

        for a in 0..n_terms {
            let ca = active_cols[a];
            let va = active_vals[a];
            for b in a..n_terms {
                let cb = active_cols[b];
                let prod = va * active_vals[b];
                if ca <= cb {
                    xtx.data[ca * p + cb] += prod;
                } else {
                    xtx.data[cb * p + ca] += prod;
                }
            }
            let raw_row = &mut xty_raw.data[ca * nd..(ca + 1) * nd];
            let cen_row = &mut xty_centered.data[ca * nd..(ca + 1) * nd];
            for d in 0..nd {
                raw_row[d] += va * y[d];
                cen_row[d] += va * yc[d];
            }
        }
    }

    // Symmetrize upper triangles
    for i in 0..p {
        for j in (i + 1)..p {
            xtx.data[j * p + i] = xtx.data[i * p + j];
        }
    }
    for d1 in 0..nd {
        for d2 in (d1 + 1)..nd {
            yty_centered.data[d2 * nd + d1] = yty_centered.data[d1 * nd + d2];
        }
    }

    GramSufficientStats {
        xtx,
        xty_raw,
        xty_centered,
        yty_centered,
        y_grand_mean,
        cov_grand_mean,
        cell_counts,
    }
}

/// Monomorphized single-pass row scanner for `nc == 0` and compile-time response dimension `D`.
/// Keeps `y0` and the `D x D` upper-triangular `yty_sh` accumulator in registers/L1 with zero per-row dispatch.
#[inline(never)]
fn scan_no_cov_const<const D: usize>(
    n: usize,
    nf: usize,
    codes: &[usize],
    resps: &[f64],
    strides: &[usize],
    cell_counts: &mut [usize],
    cell_y_sh: &mut [f64],
    yty_sh: &mut [f64],
) {
    let mut y0 = [0.0_f64; D];
    y0.copy_from_slice(&resps[..D]);
    let mut acc_yty = [[0.0_f64; D]; D];
    let s0 = if nf >= 1 { strides[0] } else { 0 };
    let s1 = if nf >= 2 { strides[1] } else { 0 };
    let s2 = if nf >= 3 { strides[2] } else { 0 };

    for i in 0..n {
        let cid = match nf {
            0 => 0,
            1 => codes[i],
            2 => codes[i * 2] * s0 + codes[i * 2 + 1],
            3 => codes[i * 3] * s0 + codes[i * 3 + 1] * s1 + codes[i * 3 + 2] * s2,
            _ => {
                let fl = &codes[i * nf..(i + 1) * nf];
                let mut c = 0;
                for f in 0..nf {
                    c += fl[f] * strides[f];
                }
                c
            }
        };
        cell_counts[cid] += 1;
        let y = &resps[i * D..(i + 1) * D];
        let dst_y = &mut cell_y_sh[cid * D..(cid + 1) * D];
        let mut ys = [0.0_f64; D];
        for d in 0..D {
            let v = y[d] - y0[d];
            ys[d] = v;
            dst_y[d] += v;
        }
        for r in 0..D {
            let vr = ys[r];
            for c in r..D {
                acc_yty[r][c] += vr * ys[c];
            }
        }
    }
    for r in 0..D {
        yty_sh[r * D..(r + 1) * D].copy_from_slice(&acc_yty[r]);
    }
}

/// Fused single-pass scanner accumulating BOTH cell sums and per-cell shifted SSCP matrices
/// for zero-second-pass MANOVA + Box's M!
#[inline(never)]
fn scan_fused_cell_sscp_const<const D: usize>(
    n: usize,
    nf: usize,
    codes: &[usize],
    resps: &[f64],
    strides: &[usize],
    cell_counts: &mut [usize],
    cell_y_sh: &mut [f64],
    cell_sscp_sh: &mut [f64],
) {
    let mut y0 = [0.0_f64; D];
    y0.copy_from_slice(&resps[..D]);
    let s0 = if nf >= 1 { strides[0] } else { 0 };
    let s1 = if nf >= 2 { strides[1] } else { 0 };
    let s2 = if nf >= 3 { strides[2] } else { 0 };
    let dd = D * D;

    for i in 0..n {
        let cid = match nf {
            0 => 0,
            1 => codes[i],
            2 => codes[i * 2] * s0 + codes[i * 2 + 1],
            3 => codes[i * 3] * s0 + codes[i * 3 + 1] * s1 + codes[i * 3 + 2] * s2,
            _ => {
                let fl = &codes[i * nf..(i + 1) * nf];
                let mut c = 0;
                for f in 0..nf {
                    c += fl[f] * strides[f];
                }
                c
            }
        };
        cell_counts[cid] += 1;
        let y = &resps[i * D..(i + 1) * D];
        let dst_y = &mut cell_y_sh[cid * D..(cid + 1) * D];
        let mut ys = [0.0_f64; D];
        for d in 0..D {
            let v = y[d] - y0[d];
            ys[d] = v;
            dst_y[d] += v;
        }
        let sscp = &mut cell_sscp_sh[cid * dd..(cid + 1) * dd];
        for r in 0..D {
            let vr = ys[r];
            let row = &mut sscp[r * D..(r + 1) * D];
            for c in r..D {
                row[c] += vr * ys[c];
            }
        }
    }
}

/// Fused single-pass sufficient statistics + per-cell centered SSCP matrices (for MANOVA + Box's M).
pub fn build_gram_and_cell_sscp(
    data: &FactorialDataset,
    layout: &DesignLayout,
) -> (GramSufficientStats, Vec<Matrix>) {
    let n = data.n_obs;
    let nf = data.n_factors();
    let nc = data.n_covariates();
    let nd = data.n_responses();
    let p = layout.total_cols;
    let total_cells = layout.total_cells();

    if nc > 0 || total_cells > 4096 {
        let stats = build_gram_sufficient_stats(data, layout);
        return (stats, Vec::new());
    }

    let y0 = &data.responses[0..nd];
    let mut cell_counts = vec![0usize; total_cells];
    let mut cell_y_sh = vec![0.0_f64; total_cells * nd];
    let mut cell_sscp_sh = vec![0.0_f64; total_cells * nd * nd];
    let mut strides = vec![1usize; nf];
    for f in (0..nf.saturating_sub(1)).rev() {
        strides[f] = strides[f + 1] * layout.factors[f + 1].num_levels;
    }

    match nd {
        2 => scan_fused_cell_sscp_const::<2>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        3 => scan_fused_cell_sscp_const::<3>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        4 => scan_fused_cell_sscp_const::<4>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        5 => scan_fused_cell_sscp_const::<5>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        6 => scan_fused_cell_sscp_const::<6>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        7 => scan_fused_cell_sscp_const::<7>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        8 => scan_fused_cell_sscp_const::<8>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        9 => scan_fused_cell_sscp_const::<9>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        10 => scan_fused_cell_sscp_const::<10>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        11 => scan_fused_cell_sscp_const::<11>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        12 => scan_fused_cell_sscp_const::<12>(n, nf, &data.factor_codes, &data.responses, &strides, &mut cell_counts, &mut cell_y_sh, &mut cell_sscp_sh),
        _ => {
            let mut ys = vec![0.0_f64; nd];
            let dd = nd * nd;
            for i in 0..n {
                let fl = &data.factor_codes[i * nf..(i + 1) * nf];
                let mut cid = 0;
                for f in 0..nf {
                    cid += fl[f] * strides[f];
                }
                cell_counts[cid] += 1;
                let y = &data.responses[i * nd..(i + 1) * nd];
                let dst_y = &mut cell_y_sh[cid * nd..(cid + 1) * nd];
                for d in 0..nd {
                    let v = y[d] - y0[d];
                    ys[d] = v;
                    dst_y[d] += v;
                }
                accum_outer_upper(&mut cell_sscp_sh[cid * dd..(cid + 1) * dd], &ys, nd);
            }
        }
    }

    // Sum per-cell shifted SSCPs into total yty_sh AND build per-cell centered SSCP matrices in O(C * D^2)
    let dd = nd * nd;
    let mut yty_sh = vec![0.0_f64; dd];
    let mut delta_y = vec![0.0_f64; nd];
    let mut cell_centered_sscps = Vec::with_capacity(total_cells);

    for cid in 0..total_cells {
        let cnt = cell_counts[cid];
        let mut mat = Matrix::zeros(nd, nd);
        if cnt > 0 {
            let inv_cnt = 1.0 / cnt as f64;
            let sy = &cell_y_sh[cid * nd..(cid + 1) * nd];
            for d in 0..nd {
                delta_y[d] += sy[d];
            }
            let src = &cell_sscp_sh[cid * dd..(cid + 1) * dd];
            for r in 0..nd {
                let sr = sy[r];
                for c in r..nd {
                    let s_rc = src[r * nd + c];
                    yty_sh[r * nd + c] += s_rc;
                    let cen = s_rc - sr * sy[c] * inv_cnt;
                    mat.data[r * nd + c] = cen;
                    mat.data[c * nd + r] = cen;
                }
            }
        }
        cell_centered_sscps.push(mat);
    }

    let inv_n = 1.0 / n as f64;
    let mut y_grand_mean = vec![0.0_f64; nd];
    for d in 0..nd {
        delta_y[d] *= inv_n;
        y_grand_mean[d] = y0[d] + delta_y[d];
    }

    let nf_obs = n as f64;
    let mut yty_centered = Matrix::zeros(nd, nd);
    for r in 0..nd {
        for c in r..nd {
            let mut val = yty_sh[r * nd + c] - nf_obs * delta_y[r] * delta_y[c];
            if r == c && val < 0.0 {
                val = 0.0;
            }
            yty_centered.data[r * nd + c] = val;
            yty_centered.data[c * nd + r] = val;
        }
    }

    let mut xtx = Matrix::zeros(p, p);
    let mut xty_raw = Matrix::zeros(p, nd);
    let mut xty_centered = Matrix::zeros(p, nd);
    let n_terms = layout.terms.len();
    let mut active_cols = vec![0usize; n_terms];

    for cid in 0..total_cells {
        let cnt = cell_counts[cid];
        if cnt == 0 {
            continue;
        }
        let cnt_f = cnt as f64;
        let levels = layout.decode_cell(cid);
        for (t_idx, term) in layout.terms.iter().enumerate() {
            let (start, _) = layout.term_ranges[t_idx];
            active_cols[t_idx] = start + term.local_col_index(&levels, &layout.factors);
        }
        let sy = &cell_y_sh[cid * nd..(cid + 1) * nd];
        for a in 0..n_terms {
            let ca = active_cols[a];
            let raw_row = &mut xty_raw.data[ca * nd..(ca + 1) * nd];
            let cen_row = &mut xty_centered.data[ca * nd..(ca + 1) * nd];
            for d in 0..nd {
                raw_row[d] += sy[d] + cnt_f * y0[d];
                cen_row[d] += sy[d] - cnt_f * delta_y[d];
            }
            for b in a..n_terms {
                let cb = active_cols[b];
                if ca <= cb {
                    xtx.data[ca * p + cb] += cnt_f;
                } else {
                    xtx.data[cb * p + ca] += cnt_f;
                }
            }
        }
    }
    for i in 0..p {
        for j in (i + 1)..p {
            xtx.data[j * p + i] = xtx.data[i * p + j];
        }
    }

    (
        GramSufficientStats {
            xtx,
            xty_raw,
            xty_centered,
            yty_centered,
            y_grand_mean,
            cov_grand_mean: vec![],
            cell_counts,
        },
        cell_centered_sscps,
    )
}

/// Ultra-fast SINGLE-PASS O(N) cell-sufficient-statistics Gram matrix builder.
/// Shifts responses by y[0] during the single linear pass to eliminate catastrophic cancellation,
/// then applies the exact parallel shift to grand-mean centering in O(C * D + D^2).
fn build_via_cell_stats_single_pass(
    data: &FactorialDataset,
    layout: &DesignLayout,
) -> GramSufficientStats {
    let n = data.n_obs;
    let nf = data.n_factors();
    let nc = data.n_covariates();
    let nd = data.n_responses();
    let p = layout.total_cols;
    let total_cells = layout.total_cells();

    let y0 = &data.responses[0..nd];

    let mut cell_counts = vec![0usize; total_cells];
    let mut cell_y_sh = vec![0.0_f64; total_cells * nd];
    let mut cell_z_sum = vec![0.0_f64; total_cells * nc];
    let mut cell_zz = vec![0.0_f64; total_cells * nc * nc];
    let mut cell_zy_sh = vec![0.0_f64; total_cells * nc * nd];
    let mut yty_sh = Matrix::zeros(nd, nd);

    let mut strides = vec![1usize; nf];
    for f in (0..nf.saturating_sub(1)).rev() {
        strides[f] = strides[f + 1] * layout.factors[f + 1].num_levels;
    }

    let codes = &data.factor_codes;
    let resps = &data.responses;
    let covs = &data.covariates;

    // Helper macro-like inline indexing specialized for nf = 0, 1, 2, 3
    let s0 = if nf >= 1 { strides[0] } else { 0 };
    let s1 = if nf >= 2 { strides[1] } else { 0 };
    let s2 = if nf >= 3 { strides[2] } else { 0 };

    if nc == 0 {
        match nd {
            1 => scan_no_cov_const::<1>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            2 => scan_no_cov_const::<2>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            3 => scan_no_cov_const::<3>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            4 => scan_no_cov_const::<4>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            5 => scan_no_cov_const::<5>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            6 => scan_no_cov_const::<6>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            7 => scan_no_cov_const::<7>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            8 => scan_no_cov_const::<8>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            9 => scan_no_cov_const::<9>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            10 => scan_no_cov_const::<10>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            11 => scan_no_cov_const::<11>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            12 => scan_no_cov_const::<12>(n, nf, codes, resps, &strides, &mut cell_counts, &mut cell_y_sh, &mut yty_sh.data),
            _ => {
                let mut ys_heap = vec![0.0_f64; nd];
                for i in 0..n {
                    let cid = match nf {
                        0 => 0,
                        1 => codes[i],
                        2 => codes[i * 2] * s0 + codes[i * 2 + 1],
                        3 => codes[i * 3] * s0 + codes[i * 3 + 1] * s1 + codes[i * 3 + 2] * s2,
                        _ => {
                            let fl = &codes[i * nf..(i + 1) * nf];
                            let mut c = 0;
                            for f in 0..nf {
                                c += fl[f] * strides[f];
                            }
                            c
                        }
                    };
                    cell_counts[cid] += 1;
                    let y = &resps[i * nd..(i + 1) * nd];
                    let dst_y = &mut cell_y_sh[cid * nd..(cid + 1) * nd];
                    for d in 0..nd {
                        let v = y[d] - y0[d];
                        ys_heap[d] = v;
                        dst_y[d] += v;
                    }
                    accum_outer_upper(&mut yty_sh.data, &ys_heap, nd);
                }
            }
        }
    } else {
        let mut ys = vec![0.0_f64; nd];
        for i in 0..n {
            let cid = match nf {
                0 => 0,
                1 => codes[i],
                2 => codes[i * 2] * s0 + codes[i * 2 + 1],
                3 => codes[i * 3] * s0 + codes[i * 3 + 1] * s1 + codes[i * 3 + 2] * s2,
                _ => {
                    let fl = &codes[i * nf..(i + 1) * nf];
                    let mut c = 0;
                    for f in 0..nf {
                        c += fl[f] * strides[f];
                    }
                    c
                }
            };
            cell_counts[cid] += 1;
            let y = &resps[i * nd..(i + 1) * nd];
            let z = &covs[i * nc..(i + 1) * nc];

            let dst_y = &mut cell_y_sh[cid * nd..(cid + 1) * nd];
            for d in 0..nd {
                let v = y[d] - y0[d];
                ys[d] = v;
                dst_y[d] += v;
            }
            for d1 in 0..nd {
                let v1 = ys[d1];
                let row = &mut yty_sh.data[d1 * nd + d1..d1 * nd + nd];
                for (acc, &v2) in row.iter_mut().zip(&ys[d1..nd]) {
                    *acc += v1 * v2;
                }
            }

            let base_z = cid * nc;
            let base_zz = cid * nc * nc;
            let base_zy = cid * nc * nd;
            for c1 in 0..nc {
                let z1 = z[c1];
                cell_z_sum[base_z + c1] += z1;
                for c2 in c1..nc {
                    cell_zz[base_zz + c1 * nc + c2] += z1 * z[c2];
                }
                for d in 0..nd {
                    cell_zy_sh[base_zy + c1 * nd + d] += z1 * ys[d];
                }
            }
        }
        for cid in 0..total_cells {
            if cell_counts[cid] == 0 {
                continue;
            }
            let base_zz = cid * nc * nc;
            for c1 in 0..nc {
                for c2 in (c1 + 1)..nc {
                    cell_zz[base_zz + c2 * nc + c1] = cell_zz[base_zz + c1 * nc + c2];
                }
            }
        }
    }

    // Recover exact grand means from cell sums in O(C * (D + Q))
    let inv_n = 1.0 / n as f64;
    let mut delta_y = vec![0.0_f64; nd]; // mean(y - y0) = y_grand_mean - y0
    let mut cov_grand_mean = vec![0.0_f64; nc];
    for cid in 0..total_cells {
        if cell_counts[cid] == 0 {
            continue;
        }
        let base_y = cid * nd;
        for d in 0..nd {
            delta_y[d] += cell_y_sh[base_y + d];
        }
        let base_z = cid * nc;
        for c in 0..nc {
            cov_grand_mean[c] += cell_z_sum[base_z + c];
        }
    }
    let mut y_grand_mean = vec![0.0_f64; nd];
    for d in 0..nd {
        delta_y[d] *= inv_n;
        y_grand_mean[d] = y0[d] + delta_y[d];
    }
    for c in 0..nc {
        cov_grand_mean[c] *= inv_n;
    }

    // Exact parallel shift: Y_c^T Y_c = Y_sh^T Y_sh - N * delta_y * delta_y^T
    let nf_obs = n as f64;
    let mut yty_centered = Matrix::zeros(nd, nd);
    for d1 in 0..nd {
        for d2 in d1..nd {
            let mut val = yty_sh.data[d1 * nd + d2] - nf_obs * delta_y[d1] * delta_y[d2];
            if d1 == d2 && val < 0.0 {
                val = 0.0;
            }
            yty_centered.data[d1 * nd + d2] = val;
            yty_centered.data[d2 * nd + d1] = val;
        }
    }

    // Expand exact cell statistics into P x P X^T X and P x D X^T Y (raw & centered)
    let mut xtx = Matrix::zeros(p, p);
    let mut xty_raw = Matrix::zeros(p, nd);
    let mut xty_centered = Matrix::zeros(p, nd);

    let n_terms = layout.terms.len();
    let mut active_cols = vec![0usize; n_terms];

    for cid in 0..total_cells {
        let cnt = cell_counts[cid];
        if cnt == 0 {
            continue;
        }
        let cnt_f = cnt as f64;
        let levels = layout.decode_cell(cid);

        for (t_idx, term) in layout.terms.iter().enumerate() {
            let (start, _) = layout.term_ranges[t_idx];
            active_cols[t_idx] = start + term.local_col_index(&levels, &layout.factors);
        }

        let base_y = cid * nd;
        let base_z = cid * nc;
        let base_zz = cid * nc * nc;
        let base_zy = cid * nc * nd;

        for a in 0..n_terms {
            let ca = active_cols[a];
            let cov_a = layout.terms[a].covariates.first().copied();

            let raw_row = &mut xty_raw.data[ca * nd..(ca + 1) * nd];
            let cen_row = &mut xty_centered.data[ca * nd..(ca + 1) * nd];
            match cov_a {
                None => {
                    for d in 0..nd {
                        let sh = cell_y_sh[base_y + d];
                        raw_row[d] += sh + cnt_f * y0[d];
                        cen_row[d] += sh - cnt_f * delta_y[d];
                    }
                }
                Some(c1) => {
                    let zs = cell_z_sum[base_z + c1];
                    for d in 0..nd {
                        let zy_s = cell_zy_sh[base_zy + c1 * nd + d];
                        raw_row[d] += zy_s + zs * y0[d];
                        cen_row[d] += zy_s - zs * delta_y[d];
                    }
                }
            }

            for b in a..n_terms {
                let cb = active_cols[b];
                let cov_b = layout.terms[b].covariates.first().copied();
                let contrib = match (cov_a, cov_b) {
                    (None, None) => cnt_f,
                    (Some(c1), None) => cell_z_sum[base_z + c1],
                    (None, Some(c2)) => cell_z_sum[base_z + c2],
                    (Some(c1), Some(c2)) => cell_zz[base_zz + c1 * nc + c2],
                };
                if ca <= cb {
                    xtx.data[ca * p + cb] += contrib;
                } else {
                    xtx.data[cb * p + ca] += contrib;
                }
            }
        }
    }

    for i in 0..p {
        for j in (i + 1)..p {
            xtx.data[j * p + i] = xtx.data[i * p + j];
        }
    }

    GramSufficientStats {
        xtx,
        xty_raw,
        xty_centered,
        yty_centered,
        y_grand_mean,
        cov_grand_mean,
        cell_counts,
    }
}
