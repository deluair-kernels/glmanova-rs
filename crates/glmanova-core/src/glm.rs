//! Core General Linear Model engine:
//! - Exact unbalanced factorial ANOVA & ANCOVA
//! - Type I, Type II, Type III, and Type IV Sums of Squares (Goodnight 1980 / SPSS GLM)
//! - Exact estimable-function L*beta = 0 construction with empty-cell support
//! - Partial eta-squared, eta-squared, partial omega-squared, classical omega-squared, Cohen's f

use crate::design::{build_gram_sufficient_stats, DesignLayout, FactorialDataset, GramSufficientStats};
use crate::error::{GlmError, Result};
use crate::linalg::{
    ginv_psd_cholesky, hypothesis_sscp, orthonormal_row_basis, pinv_sym, rref,
    sequential_cholesky_projection, Matrix,
};
use crate::special::f_sf;

/// Sum-of-Squares type following SAS/SPSS GLM definitions.
#[derive(serde::Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsType {
    /// Sequential (order-dependent) sums of squares.
    TypeI,
    /// Hierarchical / marginal (each effect adjusted for all effects not containing it).
    TypeII,
    /// Partial / orthogonalized estimable functions (Goodnight 1980 / SPSS default).
    TypeIII,
    /// Balanced comparisons across available cells when empty cells exist (Goodnight 1980).
    TypeIV,
}

/// Single row of a univariate ANOVA/ANCOVA table.
#[derive(serde::Serialize, Debug, Clone)]
pub struct AnovaRow {
    pub source: String,
    pub ss: f64,
    pub df: usize,
    pub ms: f64,
    pub f_value: f64,
    pub p_value: f64,
    pub partial_eta_sq: f64,
    pub eta_sq: f64,
    pub partial_omega_sq: f64,
    pub omega_sq: f64,
    pub cohens_f: f64,
}

/// Complete univariate ANOVA / ANCOVA result for one dependent variable.
#[derive(serde::Serialize, Debug, Clone)]
pub struct AnovaTable {
    pub response_name: String,
    pub ss_type: SsType,
    pub rows: Vec<AnovaRow>,
    pub corrected_model_ss: f64,
    pub corrected_model_df: usize,
    pub corrected_model_f: f64,
    pub corrected_model_p: f64,
    pub error_ss: f64,
    pub error_df: usize,
    pub error_ms: f64,
    pub corrected_total_ss: f64,
    pub corrected_total_df: usize,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub n_obs: usize,
}

/// Pre-fitted multivariate/univariate GLM engine holding the Gram matrix, pseudoinverse,
/// parameter estimates, residual SSCP matrix E, and design layout.
#[derive(Debug, Clone)]
pub struct FittedGlm {
    pub(crate) compact: Option<crate::svd::Compact>,
    pub layout: DesignLayout,
    pub n_obs: usize,
    pub n_responses: usize,
    pub response_names: Vec<String>,
    pub xtx: Matrix,
    pub xtx_pinv: Matrix,
    pub xty_raw: Matrix,
    pub xty_centered: Matrix,
    pub model_rank: usize,
    pub error_df: usize,
    /// Parameter estimates B_hat (P x D) on raw Y.
    pub beta_raw: Matrix,
    /// Parameter estimates B_hat (P x D) on grand-mean-centered Y (for cancellation-free H & E).
    pub beta_centered: Matrix,
    /// Residual SSCP matrix E (D x D) = (Y - X*B_hat)^T (Y - X*B_hat).
    pub error_sscp: Matrix,
    /// Corrected total SSCP matrix (D x D) = (Y - Y_bar)^T (Y - Y_bar).
    pub total_sscp: Matrix,
    pub y_grand_mean: Vec<f64>,
    pub cov_grand_mean: Vec<f64>,
    pub cell_counts: Vec<usize>,
    /// Canonical row-space basis of X^T X (r x P), cached for fast Type III/IV L-matrix construction.
    pub row_basis: Matrix,
}

impl FittedGlm {
    /// Fit a GLM from a `FactorialDataset` and `DesignLayout`.
    pub fn fit(data: &FactorialDataset, layout: DesignLayout) -> Result<Self> {
        layout.validate(data)?;
        let stats: GramSufficientStats = build_gram_sufficient_stats(data, &layout);
        if data.n_covariates() > 0 {
            return Self::fit_svd(data, layout, stats);
        }
        let fit =
            Self::from_sufficient_stats(data.n_obs, data.response_names.clone(), layout, stats)?;
        if (0..fit.n_responses).any(|j| {
            fit.total_sscp.get(j, j) > 0.
                && fit.error_sscp.get(j, j) < 1e-9 * fit.total_sscp.get(j, j)
        }) {
            let layout = fit.layout;
            let stats = build_gram_sufficient_stats(data, &layout);
            return Self::fit_svd(data, layout, stats);
        }
        Ok(fit)
    }

    pub(crate) fn from_sufficient_stats(
        n_obs: usize,
        response_names: Vec<String>,
        layout: DesignLayout,
        stats: GramSufficientStats,
    ) -> Result<Self> {
        let n_responses = response_names.len();
        let (xtx_pinv, model_rank) = ginv_psd_cholesky(&stats.xtx, 1e3)?;
        if n_obs <= model_rank {
            return Err(GlmError::InsufficientDegreesOfFreedom(format!(
                "n_obs ({n_obs}) <= model_rank ({model_rank}); error df = 0"
            )));
        }
        let error_df = n_obs - model_rank;

        let beta_raw = xtx_pinv.matmul(&stats.xty_raw)?;
        let beta_centered = xtx_pinv.matmul(&stats.xty_centered)?;

        // Residual SSCP E = Y_c^T Y_c - B_c^T (X^T Y_c) when intercept is present,
        // else E = Y_raw^T Y_raw - B_raw^T (X^T Y_raw).
        let fitted_sscp_centered = beta_centered.xty(&stats.xty_centered)?;
        let mut error_sscp = Matrix::zeros(n_responses, n_responses);
        for i in 0..n_responses {
            for j in 0..=i {
                let mut val = stats.yty_centered.get(i, j) - fitted_sscp_centered.get(i, j);
                if i == j && val < 0.0 {
                    val = 0.0;
                }
                error_sscp.set(i, j, val);
                error_sscp.set(j, i, val);
            }
        }
        if !layout.has_intercept {
            // Adjust for no-intercept raw Y^T Y = Y_c^T Y_c + N * y_bar * y_bar^T
            let fitted_raw = beta_raw.xty(&stats.xty_raw)?;
            let nf = n_obs as f64;
            for i in 0..n_responses {
                for j in 0..=i {
                    let yty_raw = stats.yty_centered.get(i, j)
                        + nf * stats.y_grand_mean[i] * stats.y_grand_mean[j];
                    let mut val = yty_raw - fitted_raw.get(i, j);
                    if i == j && val < 0.0 {
                        val = 0.0;
                    }
                    error_sscp.set(i, j, val);
                    error_sscp.set(j, i, val);
                }
            }
        }

        // Extract compact row-space basis of X^T X via RREF once (r x P)
        let max_diag = (0..stats.xtx.rows)
            .map(|i| stats.xtx.get(i, i).abs())
            .fold(0.0_f64, f64::max);
        let rref_tol = 1e-10 * max_diag.max(1.0);
        let (row_basis, _) = rref(&stats.xtx, rref_tol);

        Ok(Self {
            layout,
            n_obs,
            n_responses,
            response_names,
            xtx: stats.xtx,
            xtx_pinv,
            xty_raw: stats.xty_raw,
            xty_centered: stats.xty_centered,
            model_rank,
            error_df,
            beta_raw,
            beta_centered,
            error_sscp,
            total_sscp: stats.yty_centered,
            y_grand_mean: stats.y_grand_mean,
            cov_grand_mean: stats.cov_grand_mean,
            cell_counts: stats.cell_counts,
            row_basis,
            compact: None,
        })
    }

    /// Check whether a contrast vector `l` (length P) is estimable (lies in row(X)).
    pub fn is_estimable(&self, l: &[f64]) -> bool {
        if l.len() != self.layout.total_cols {
            return false;
        }
        if l.iter().any(|v| !v.is_finite()) {
            return false;
        }
        if self.compact.is_some() {
            let mut remaining = l.to_vec();
            for i in 0..self.row_basis.rows {
                let row = self.row_basis.row(i);
                if let Some(j) = row.iter().position(|&x| x != 0.) {
                    let weight = remaining[j] / row[j];
                    for (v, &a) in remaining.iter_mut().zip(row) {
                        *v -= weight * a;
                    }
                }
            }
            return remaining
                .iter()
                .zip(l)
                .all(|(v, x)| v.abs() <= 1e-8 * x.abs().max(1.));
        }
        // l is estimable iff l^T * (X^T X)^+ * (X^T X) == l^T
        // Compute v = G^+ * l, then w = G * v, check ||w - l|| <= tol * ||l||
        let v = match self.xtx_pinv.matvec(l) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let w = match self.xtx.matvec(&v) {
            Ok(w) => w,
            Err(_) => return false,
        };
        let mut diff_sq = 0.0;
        let mut norm_sq = 0.0;
        for (&wi, &li) in w.iter().zip(l.iter()) {
            let d = wi - li;
            diff_sq += d * d;
            norm_sq += li * li;
        }
        diff_sq.sqrt() <= 1e-8 * norm_sq.sqrt().max(1.0)
    }

    /// Compute the exact estimable hypothesis matrix L (df_h x P) for term `term_idx`
    /// under Type III or Type IV (Goodnight 1980 / SPSS GLM exact algorithm).
    pub fn build_estimable_l(&self, term_idx: usize, ss_type: SsType) -> Result<Matrix> {
        if matches!(ss_type, SsType::TypeI | SsType::TypeII) {
            return Err(GlmError::InvalidInput("L requires Type III or IV".into()));
        }
        let p = self.layout.total_cols;
        let target = self
            .layout
            .terms
            .get(term_idx)
            .ok_or_else(|| GlmError::InvalidInput("term index out of bounds".into()))?;

        // Partition model terms into:
        // - before_cols: effects that do NOT contain `target` and are not `target`
        // - target_cols: columns of `target`
        // - after_cols: effects that strictly contain `target`
        let mut before_cols = Vec::new();
        let mut target_cols = Vec::new();
        let mut after_cols = Vec::new();
        let mut after_term_indices = Vec::new();

        for (j, term) in self.layout.terms.iter().enumerate() {
            let (s, e) = self.layout.term_ranges[j];
            if j == term_idx {
                target_cols.extend(s..e);
            } else if target.is_contained_in(term) {
                after_cols.extend(s..e);
                after_term_indices.push(j);
            } else {
                before_cols.extend(s..e);
            }
        }

        let nb = before_cols.len();
        let ne = target_cols.len();
        let na = after_cols.len();

        let mut perm = Vec::with_capacity(p);
        perm.extend_from_slice(&before_cols);
        perm.extend_from_slice(&target_cols);
        perm.extend_from_slice(&after_cols);

        // Permute columns of the canonical row basis of X^T X and compute RREF
        let perm_basis = self.row_basis.select_cols(&perm);
        let (rref_perm, pivots) = rref(&perm_basis, 1e-10);

        // Partition RREF rows by where their pivot lands
        let mut e_rows_idx = Vec::new();
        let mut a_rows_idx = Vec::new();
        for (r, &piv_col) in pivots.iter().enumerate() {
            if piv_col >= nb && piv_col < nb + ne {
                e_rows_idx.push(r);
            } else if piv_col >= nb + ne {
                a_rows_idx.push(r);
            }
        }

        if e_rows_idx.is_empty() {
            return Ok(Matrix::zeros(0, p));
        }

        let mut l_perm = rref_perm.select_rows(&e_rows_idx); // df_e_rows x p

        if na > 0 && !a_rows_idx.is_empty() {
            let r_a_full = rref_perm.select_rows(&a_rows_idx); // k_a x p (zero in 0..nb+ne)
            // Extract just the A-block columns (nb+ne .. p)
            let a_col_slice: Vec<usize> = (nb + ne..p).collect();
            let r_a_block = r_a_full.select_cols(&a_col_slice); // k_a x na

            match ss_type {
                SsType::TypeIII => {
                    // Goodnight (1980) / SPSS GLM Type III:
                    // Orthogonalize the A-block of each row of L against row(R_A)
                    let (q_a, rank_a) = orthonormal_row_basis(&r_a_block, 1e-10);
                    if rank_a > 0 {
                        for r in 0..l_perm.rows {
                            let a_part = &l_perm.data[r * p + (nb + ne)..(r + 1) * p];
                            // Compute projections onto q_a
                            let mut coeffs = vec![0.0; rank_a];
                            for (q_idx, coeff) in coeffs.iter_mut().enumerate() {
                                let q_row = q_a.row(q_idx);
                                let mut dot = 0.0;
                                for (&av, &qv) in a_part.iter().zip(q_row.iter()) {
                                    dot += av * qv;
                                }
                                *coeff = dot;
                            }
                            let a_mut = &mut l_perm.data[r * p + (nb + ne)..(r + 1) * p];
                            for (q_idx, &coeff) in coeffs.iter().enumerate() {
                                let q_row = q_a.row(q_idx);
                                for (dst, &qv) in a_mut.iter_mut().zip(q_row.iter()) {
                                    *dst -= coeff * qv;
                                }
                            }
                        }
                    }
                }
                SsType::TypeIV => {
                    // Goodnight (1980) / SPSS GLM Type IV (balanced comparisons for empty cells):
                    // Map each column in A-block to which local column of `target` (0..ne) it belongs to.
                    let mut a_col_to_target_level = Vec::with_capacity(na);
                    for &at_idx in &after_term_indices {
                        let a_term = &self.layout.terms[at_idx];
                        let a_width = a_term.num_cols(&self.layout.factors);
                        // Map each factor position of `target` inside `a_term`
                        let f_pos: Vec<usize> = target
                            .factors
                            .iter()
                            .map(|f| a_term.factors.iter().position(|af| af == f).unwrap())
                            .collect();
                        for local_a in 0..a_width {
                            let a_levels = a_term.decode_local_col(local_a, &self.layout.factors);
                            let mut t_local = 0usize;
                            for (tf_i, &pos) in f_pos.iter().enumerate() {
                                let nl = self.layout.factors[target.factors[tf_i]].num_levels;
                                t_local = t_local * nl + a_levels[pos];
                            }
                            a_col_to_target_level.push(t_local);
                        }
                    }

                    for r in 0..l_perm.rows {
                        // Identify which levels of `target` are non-participating (coef == 0 in E-block)
                        let mut non_part_a_cols = Vec::new();
                        for (a_local_c, &t_lvl) in a_col_to_target_level.iter().enumerate() {
                            if l_perm.get(r, nb + t_lvl).abs() <= 1e-10 {
                                non_part_a_cols.push(a_local_c);
                            }
                        }

                        // Step A: subtract linear combination of r_a_block that zeros out non-participating A-cols
                        // Solve min || r_a_sub^T * alpha - row_sub ||^2 using pinv of (r_a_sub * r_a_sub^T)
                        // and simultaneously obtain the nullspace of r_a_sub inside row(r_a_block).
                        let mut row_a: Vec<f64> =
                            l_perm.data[r * p + (nb + ne)..(r + 1) * p].to_vec();

                        if non_part_a_cols.is_empty() {
                            // All levels participate -> same orthogonalization as Type III
                            let (q_a, rank_a) = orthonormal_row_basis(&r_a_block, 1e-10);
                            for q_idx in 0..rank_a {
                                let q_row = q_a.row(q_idx);
                                let dot: f64 =
                                    row_a.iter().zip(q_row.iter()).map(|(x, y)| x * y).sum();
                                for (dst, &qv) in row_a.iter_mut().zip(q_row.iter()) {
                                    *dst -= dot * qv;
                                }
                            }
                        } else {
                            // Build submatrix M = r_a_block[:, non_part_a_cols] (k_a x m_np)
                            let m_sub = r_a_block.select_cols(&non_part_a_cols);
                            let ka = m_sub.rows;
                            let m_np = m_sub.cols;

                            // Minimum-norm least-squares solution to M^T * alpha = row_sub
                            // alpha = (M * M^T)^+ * M * row_sub
                            let mmt = m_sub.matmul_t(&m_sub)?;
                            let (mmt_pinv, _) = pinv_sym(&mmt, 1e3)?;
                            let row_sub: Vec<f64> =
                                non_part_a_cols.iter().map(|&c| row_a[c]).collect();
                            let m_rhs = m_sub.matvec(&row_sub)?;
                            let alpha = mmt_pinv.matvec(&m_rhs)?;

                            // Apply row_a <- row_a - alpha^T * r_a_block
                            for (k, &ak) in alpha.iter().enumerate() {
                                if ak.abs() > 1e-15 {
                                    let ra_row = r_a_block.row(k);
                                    for (dst, &rv) in row_a.iter_mut().zip(ra_row.iter()) {
                                        *dst -= ak * rv;
                                    }
                                }
                            }

                            // Step B: find nullspace of M^T (i.e. vectors u in R^{ka} with u^T M = 0),
                            // equivalently orthogonal complement of row(M^T) = col(M).
                            // Form P_null = I_ka - M * (M^T M)^+ * M^T, or via eigen of M*M^T (zero-eigenvalue eigenvectors!)
                            let eig_mmt = crate::linalg::sym_eigen(&mmt)?;
                            let max_ev = eig_mmt
                                .eigenvalues
                                .iter()
                                .map(|v| v.abs())
                                .fold(0.0_f64, f64::max);
                            let tol_ev = 1e-10 * (ka.max(m_np) as f64) * max_ev.max(1.0);
                            let mut null_rows = Vec::new();
                            for k in 0..ka {
                                if eig_mmt.eigenvalues[k].abs() <= tol_ev {
                                    // u = eigenvector k; corresponding allowed adjustment vector is u^T * r_a_block
                                    let mut v = vec![0.0; na];
                                    for j in 0..ka {
                                        let uj = eig_mmt.eigenvectors.get(j, k);
                                        let ra_row = r_a_block.row(j);
                                        for c in 0..na {
                                            v[c] += uj * ra_row[c];
                                        }
                                    }
                                    null_rows.push(v);
                                }
                            }
                            if !null_rows.is_empty() {
                                let mut null_mat = Matrix::zeros(null_rows.len(), na);
                                for (nr, nv) in null_rows.into_iter().enumerate() {
                                    null_mat.row_mut(nr).copy_from_slice(&nv);
                                }
                                let (q_null, rank_null) = orthonormal_row_basis(&null_mat, 1e-10);
                                for q_idx in 0..rank_null {
                                    let q_row = q_null.row(q_idx);
                                    let dot: f64 =
                                        row_a.iter().zip(q_row.iter()).map(|(x, y)| x * y).sum();
                                    for (dst, &qv) in row_a.iter_mut().zip(q_row.iter()) {
                                        *dst -= dot * qv;
                                    }
                                }
                            }
                        }

                        l_perm.data[r * p + (nb + ne)..(r + 1) * p].copy_from_slice(&row_a);
                    }
                }
                SsType::TypeI | SsType::TypeII => {
                    unreachable!("Type I/II use exact projection differences")
                }
            }
        }

        // Unpermute columns back to original design column order
        let mut l_orig = Matrix::zeros(l_perm.rows, p);
        for r in 0..l_perm.rows {
            for (perm_c, &orig_c) in perm.iter().enumerate() {
                let v = l_perm.get(r, perm_c);
                l_orig.set(r, orig_c, if v.abs() < 1e-13 { 0.0 } else { v });
            }
        }
        Ok(l_orig)
    }

    /// Compute exact increment SSCP matrix H = H_reg(base U added) - H_reg(base)
    /// and rank increment df = rank(base U added) - rank(base) via a SINGLE sequential Cholesky pass.
    fn block_increment_sscp(
        &self,
        base_cols: &[usize],
        added_cols: &[usize],
        use_raw: bool,
    ) -> Result<(Matrix, usize)> {
        let d = self.n_responses;
        if added_cols.is_empty() {
            return Ok((Matrix::zeros(d, d), 0));
        }
        if let Some(c) = &self.compact {
            return Ok(c.increment(base_cols, added_cols, use_raw));
        }
        let nb = base_cols.len();
        let m = nb + added_cols.len();
        let mut all_cols = Vec::with_capacity(m);
        all_cols.extend_from_slice(base_cols);
        all_cols.extend_from_slice(added_cols);

        // Extract compact m x m Gram submatrix and m x d X^T Y submatrix
        let mut g_sub = Matrix::zeros(m, m);
        let p = self.xtx.cols;
        for (i, &ci) in all_cols.iter().enumerate() {
            let src_row = &self.xtx.data[ci * p..(ci + 1) * p];
            let dst_row = &mut g_sub.data[i * m..(i + 1) * m];
            for (j, &cj) in all_cols.iter().enumerate() {
                dst_row[j] = src_row[cj];
            }
        }
        let xty_src = if use_raw {
            &self.xty_raw
        } else {
            &self.xty_centered
        };
        let xty_sub = xty_src.select_rows(&all_cols);

        let (z, is_piv) = sequential_cholesky_projection(&g_sub, &xty_sub, 1e3)?;
        let mut h = Matrix::zeros(d, d);
        let mut df = 0usize;
        for i in nb..m {
            if is_piv[i] {
                df += 1;
                let zi = z.row(i);
                for r in 0..d {
                    let zr = zi[r];
                    for c in r..d {
                        h.data[r * d + c] += zr * zi[c];
                    }
                }
            }
        }
        for r in 0..d {
            for c in (r + 1)..d {
                h.data[c * d + r] = h.data[r * d + c];
            }
        }
        Ok((h, df))
    }

    /// Compute sequential hypotheses by compact projections or a shared Cholesky pass.
    pub fn all_type1_sscp(&self) -> Result<Vec<(Matrix, usize)>> {
        let d = self.n_responses;
        if self.compact.is_some() {
            return (0..self.layout.terms.len())
                .map(|i| self.term_hypothesis_sscp(i, SsType::TypeI))
                .collect();
        }
        let (z_raw, piv_raw) = sequential_cholesky_projection(&self.xtx, &self.xty_raw, 1e3)?;
        let (z_cen, piv_cen) = if self.layout.has_intercept {
            sequential_cholesky_projection(&self.xtx, &self.xty_centered, 1e3)?
        } else {
            (z_raw.clone(), piv_raw.clone())
        };

        let mut out = Vec::with_capacity(self.layout.terms.len());
        for (t_idx, term) in self.layout.terms.iter().enumerate() {
            let use_raw = term.is_intercept() || !self.layout.has_intercept;
            let (z, piv) = if use_raw {
                (&z_raw, &piv_raw)
            } else {
                (&z_cen, &piv_cen)
            };
            let (s, e) = self.layout.term_ranges[t_idx];
            let mut h = Matrix::zeros(d, d);
            let mut df = 0usize;
            for i in s..e {
                if piv[i] {
                    df += 1;
                    let zi = z.row(i);
                    for r in 0..d {
                        let zr = zi[r];
                        for c in r..d {
                            h.data[r * d + c] += zr * zi[c];
                        }
                    }
                }
            }
            for r in 0..d {
                for c in (r + 1)..d {
                    h.data[c * d + r] = h.data[r * d + c];
                }
            }
            out.push((h, df));
        }
        Ok(out)
    }

    /// Compute the exact Hypothesis SSCP matrix H (D x D) and hypothesis df for term `term_idx`
    /// under any of Type I, II, III, or IV SS.
    pub fn term_hypothesis_sscp(
        &self,
        term_idx: usize,
        ss_type: SsType,
    ) -> Result<(Matrix, usize)> {
        let target = self
            .layout
            .terms
            .get(term_idx)
            .ok_or_else(|| GlmError::InvalidInput("term index out of bounds".into()))?;
        let use_raw = target.is_intercept() || !self.layout.has_intercept;

        match ss_type {
            SsType::TypeI => {
                let mut prev_cols = Vec::new();
                for j in 0..term_idx {
                    let (s, e) = self.layout.term_ranges[j];
                    prev_cols.extend(s..e);
                }
                let (s, e) = self.layout.term_ranges[term_idx];
                let added: Vec<usize> = (s..e).collect();
                self.block_increment_sscp(&prev_cols, &added, use_raw)
            }
            SsType::TypeII => {
                let mut base_cols = Vec::new();
                for (j, term) in self.layout.terms.iter().enumerate() {
                    if j != term_idx && !target.is_contained_in(term) {
                        let (s, e) = self.layout.term_ranges[j];
                        base_cols.extend(s..e);
                    }
                }
                let (s, e) = self.layout.term_ranges[term_idx];
                let added: Vec<usize> = (s..e).collect();
                self.block_increment_sscp(&base_cols, &added, use_raw)
            }
            SsType::TypeIII | SsType::TypeIV => {
                let l_mat = self.build_estimable_l(term_idx, ss_type)?;
                let beta = if use_raw {
                    &self.beta_raw
                } else {
                    &self.beta_centered
                };
                hypothesis_sscp(&l_mat, &self.xtx_pinv, beta)
            }
        }
    }

    /// Compute the complete univariate ANOVA / ANCOVA table for response index `dv_idx`
    /// under the requested SS type (Type I, II, III, or IV).
    pub fn anova_table(&self, dv_idx: usize, ss_type: SsType) -> Result<AnovaTable> {
        if dv_idx >= self.n_responses {
            return Err(GlmError::InvalidInput(format!(
                "response index {dv_idx} >= {}",
                self.n_responses
            )));
        }

        let error_ss = self.error_sscp.get(dv_idx, dv_idx).max(0.0);
        let error_df = self.error_df;
        let error_ms = error_ss / error_df as f64;
        let corrected_total_ss = self.total_sscp.get(dv_idx, dv_idx).max(0.0);
        let corrected_total_df = self.n_obs - 1;
        let corrected_model_ss = (corrected_total_ss - error_ss).max(0.0);
        let corrected_model_df = if self.layout.has_intercept {
            self.model_rank.saturating_sub(1)
        } else {
            self.model_rank
        };
        let corrected_model_f = if corrected_model_df > 0 {
            (corrected_model_ss / corrected_model_df as f64) / error_ms
        } else {
            0.0
        };
        let corrected_model_p = if corrected_model_df > 0 {
            f_sf(corrected_model_f, corrected_model_df as f64, error_df as f64)
        } else {
            1.0
        };

        let r_squared = if corrected_total_ss > 0.0 {
            (corrected_model_ss / corrected_total_ss).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let adj_r_squared = if corrected_total_df > 0 && error_df > 0 {
            1.0 - (1.0 - r_squared) * (corrected_total_df as f64 / error_df as f64)
        } else {
            0.0
        };

        let n_f = self.n_obs as f64;
        let mut rows = Vec::with_capacity(self.layout.terms.len());

        let precomputed_t1 = if ss_type == SsType::TypeI {
            Some(self.all_type1_sscp()?)
        } else {
            None
        };

        for (t_idx, term) in self.layout.terms.iter().enumerate() {
            let (h, df) = match &precomputed_t1 {
                Some(list) => list[t_idx].clone(),
                None => self.term_hypothesis_sscp(t_idx, ss_type)?,
            };
            let ss = h.get(dv_idx, dv_idx).max(0.0);
            let ms = if df > 0 { ss / df as f64 } else { 0.0 };
            let f_value = if df > 0 { ms / error_ms } else { 0.0 };
            let p_value = if df > 0 {
                f_sf(f_value, df as f64, error_df as f64)
            } else {
                1.0
            };

            let partial_eta_sq = if ss + error_ss > 0.0 {
                ss / (ss + error_ss)
            } else {
                0.0
            };
            let eta_sq = if !term.is_intercept() && corrected_total_ss > 0.0 {
                ss / corrected_total_ss
            } else {
                0.0
            };
            // Partial omega-squared = (SS_eff - df_eff * MS_err) / (SS_eff + (N - df_eff) * MS_err)
            let p_omega_denom = ss + (n_f - df as f64) * error_ms;
            let partial_omega_sq = if p_omega_denom > 0.0 {
                (ss - df as f64 * error_ms) / p_omega_denom
            } else {
                0.0
            };
            // Classical omega-squared = (SS_eff - df_eff * MS_err) / (SS_total + MS_err)
            let omega_sq = if !term.is_intercept() && corrected_total_ss + error_ms > 0.0 {
                (ss - df as f64 * error_ms) / (corrected_total_ss + error_ms)
            } else {
                0.0
            };
            let cohens_f = if partial_eta_sq < 1.0 && partial_eta_sq > 0.0 {
                (partial_eta_sq / (1.0 - partial_eta_sq)).sqrt()
            } else {
                0.0
            };

            rows.push(AnovaRow {
                source: term.name.clone(),
                ss,
                df,
                ms,
                f_value,
                p_value,
                partial_eta_sq,
                eta_sq,
                partial_omega_sq,
                omega_sq,
                cohens_f,
            });
        }

        Ok(AnovaTable {
            response_name: self.response_names[dv_idx].clone(),
            ss_type,
            rows,
            corrected_model_ss,
            corrected_model_df,
            corrected_model_f,
            corrected_model_p,
            error_ss,
            error_df,
            error_ms,
            corrected_total_ss,
            corrected_total_df,
            r_squared,
            adj_r_squared,
            n_obs: self.n_obs,
        })
    }
}
