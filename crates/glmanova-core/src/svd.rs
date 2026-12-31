//! Thin, column-equilibrated decomposition of the observation design.
use crate::design::GramSufficientStats;
use crate::{DesignLayout, FactorialDataset, FittedGlm, GlmError, Matrix, Result};
use nalgebra::DMatrix;

pub(crate) fn matrix(a: &DMatrix<f64>) -> Matrix {
    Matrix {
        rows: a.nrows(),
        cols: a.ncols(),
        data: a.transpose().as_slice().to_vec(),
    }
}

pub(crate) struct DesignSvd {
    pub u: DMatrix<f64>,
    // X = U R, coefficients = dual U' Y
    pub r: DMatrix<f64>,
    pub dual: DMatrix<f64>,
    scales: Vec<f64>,
}

impl DesignSvd {
    pub fn new(data: &FactorialDataset, layout: &DesignLayout) -> Result<Self> {
        let (n, p) = (data.n_obs, layout.total_cols);
        let mut x = DMatrix::<f64>::zeros(n, p);
        for i in 0..n {
            for (term, &(start, _)) in layout.terms.iter().zip(&layout.term_ranges) {
                let j = start + term.local_col_index(data.obs_factors(i), &layout.factors);
                x[(i, j)] = term
                    .covariates
                    .iter()
                    .map(|&c| data.obs_covariates(i)[c])
                    .product();
            }
        }
        Self::decompose(x, n)
    }

    fn decompose(mut x: DMatrix<f64>, n: usize) -> Result<Self> {
        let p = x.ncols();
        let mut scales = Vec::with_capacity(p);
        for mut col in x.column_iter_mut() {
            let norm = col.norm();
            if !norm.is_finite() {
                return Err(GlmError::InvalidInput("design column overflow".into()));
            }
            let scale = if norm == 0.0 { 1.0 } else { norm };
            col /= scale;
            scales.push(scale);
        }
        let svd = x
            .try_svd(true, true, f64::EPSILON * 5.0, 1000)
            .ok_or_else(|| GlmError::ConvergenceFailure("design SVD".into()))?;
        let s = svd.singular_values;
        let tol = s[0] * n.max(p) as f64 * f64::EPSILON;
        let rank = s.iter().take_while(|&&v| v > tol).count();
        if rank == 0 || rank >= n {
            return Err(GlmError::InsufficientDegreesOfFreedom(format!(
                "design rank {rank}, n={n}"
            )));
        }
        let u = svd.u.unwrap().columns(0, rank).into_owned();
        let vt = svd.v_t.unwrap();
        let r = DMatrix::from_fn(rank, p, |i, j| s[i] * vt[(i, j)] * scales[j]);
        let dual = DMatrix::from_fn(p, rank, |j, i| vt[(i, j)] / s[i] / scales[j]);
        Ok(Self { u, r, dual, scales })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Compact {
    pub r: DMatrix<f64>,
    raw: DMatrix<f64>,
    centered: DMatrix<f64>,
}

impl Compact {
    // Twice-reorthogonalized increments in the rank-dimensional coordinates of U.
    pub fn increment(&self, base: &[usize], added: &[usize], raw: bool) -> (Matrix, usize) {
        let y = if raw { &self.raw } else { &self.centered };
        let mut h = DMatrix::zeros(y.ncols(), y.ncols());
        let mut basis = Vec::<nalgebra::DVector<f64>>::new();
        let mut df = 0;
        for (idx, &j) in base.iter().chain(added).enumerate() {
            let mut v = self.r.column(j).into_owned();
            let scale = v.norm();
            for _ in 0..2 {
                for q in &basis {
                    v.axpy(-q.dot(&v), q, 1.0);
                }
            }
            let norm = v.norm();
            if norm <= 1e-12 * scale {
                continue;
            }
            v /= norm;
            if idx >= base.len() {
                let z = y.transpose() * &v;
                h += &z * z.transpose();
                df += 1;
            }
            basis.push(v);
        }
        (matrix(&h), df)
    }
}

impl FittedGlm {
    pub(crate) fn fit_svd(
        data: &FactorialDataset,
        layout: DesignLayout,
        stats: GramSufficientStats,
    ) -> Result<Self> {
        let (n, d) = (data.n_obs, data.n_responses());
        let (svd, yc, y, project) = if layout.total_cells() <= 4096
            && layout.terms.iter().all(|t| {
                t.covariates.is_empty() || (t.factors.is_empty() && t.covariates.len() == 1)
            }) {
            compressed(data, &layout, &stats.y_grand_mean)?
        } else {
            (
                DesignSvd::new(data, &layout)?,
                DMatrix::from_fn(n, d, |i, j| {
                    data.obs_responses(i)[j] - stats.y_grand_mean[j]
                }),
                DMatrix::from_row_slice(n, d, &data.responses),
                None,
            )
        };
        let DesignSvd { u, r, dual, scales } = svd;
        let model_rank = u.ncols();
        let centered = u.transpose() * &yc;
        let raw = u.transpose() * &y;
        let residual = if layout.has_intercept {
            yc - &u * &centered
        } else {
            y - &u * &raw
        };
        let mut row_basis = matrix(&r);
        for row in row_basis.data.chunks_mut(layout.total_cols) {
            for (v, s) in row.iter_mut().zip(&scales) {
                *v /= s;
            }
        }
        let (mut row_basis, pivots) = crate::linalg::rref(&row_basis, 1e-12);
        if pivots.len() != model_rank {
            return Err(GlmError::SingularMatrix(
                "inconsistent estimable rank".into(),
            ));
        }
        for (i, &pivot) in pivots.iter().enumerate() {
            for (v, s) in row_basis.row_mut(i).iter_mut().zip(&scales) {
                *v *= s / scales[pivot];
            }
        }
        Ok(Self {
            layout,
            n_obs: n,
            n_responses: d,
            response_names: data.response_names.clone(),
            xtx: stats.xtx,
            xtx_pinv: matrix(&(&dual * dual.transpose())),
            xty_raw: stats.xty_raw,
            xty_centered: stats.xty_centered,
            model_rank,
            error_df: n - model_rank,
            beta_raw: matrix(&(&dual * &raw)),
            beta_centered: matrix(&(&dual * &centered)),
            error_sscp: matrix(&(residual.transpose() * residual)),
            total_sscp: stats.yty_centered,
            y_grand_mean: stats.y_grand_mean,
            cov_grand_mean: stats.cov_grand_mean,
            cell_counts: stats.cell_counts,
            row_basis,
            compact: Some(project.unwrap_or(Compact { r, raw, centered })),
        })
    }
}

// Within each cell, recursive Helmert contrasts eliminate every categorical
// column. QR reduces the remaining covariate/response block without squaring
// its condition number. Stacking R under weighted cell means preserves SSCPs.
fn compressed(
    data: &FactorialDataset,
    layout: &DesignLayout,
    grand: &[f64],
) -> Result<(DesignSvd, DMatrix<f64>, DMatrix<f64>, Option<Compact>)> {
    let (n, c, d) = (data.n_obs, data.n_covariates(), data.n_responses());
    let cells = layout.total_cells();
    let mut count = vec![0usize; cells];
    let mut means = Matrix::zeros(cells, c + d);
    let mut within = DMatrix::zeros(n, c + d);
    for i in 0..n {
        let cell = layout.cell_index(data.obs_factors(i));
        count[cell] += 1;
        let k = count[cell] as f64;
        let scale = ((k - 1.) / k).sqrt();
        let row = means.row_mut(cell);
        for (j, &value) in data
            .obs_covariates(i)
            .iter()
            .chain(data.obs_responses(i))
            .enumerate()
        {
            let centered = if j < c { value } else { value - grand[j - c] };
            let delta = centered - row[j];
            row[j] += delta / k;
            within[(i, j)] = scale * delta;
        }
    }
    let r = within.qr().r();
    let size = cells + r.nrows();
    let mut x = DMatrix::zeros(size, layout.total_cols);
    let mut yc = DMatrix::zeros(size, d);
    let mut y = DMatrix::zeros(size, d);
    for (i, &num) in count.iter().enumerate() {
        let levels = layout.decode_cell(i);
        let scale = (num as f64).sqrt();
        for (term, &(start, _)) in layout.terms.iter().zip(&layout.term_ranges) {
            let j = start + term.local_col_index(&levels, &layout.factors);
            x[(i, j)] = scale * term.covariates.first().map_or(1., |&col| means.get(i, col));
        }
        for j in 0..d {
            yc[(i, j)] = scale * means.get(i, c + j);
            y[(i, j)] = scale * (means.get(i, c + j) + grand[j]);
        }
    }
    for (term, &(start, _)) in layout.terms.iter().zip(&layout.term_ranges) {
        if let Some(&col) = term.covariates.first() {
            x.column_mut(start)
                .rows_mut(cells, r.nrows())
                .copy_from(&r.column(col));
        }
    }
    yc.rows_mut(cells, r.nrows()).copy_from(&r.columns(c, d));
    y.rows_mut(cells, r.nrows()).copy_from(&r.columns(c, d));
    let project = Compact {
        r: x.clone(),
        raw: y.clone(),
        centered: yc.clone(),
    };
    Ok((DesignSvd::decompose(x, n)?, yc, y, Some(project)))
}
