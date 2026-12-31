//! Sandwich and fixed-design wild-bootstrap SEs for estimable GLM contrasts.
use crate::{DesignLayout, FactorialDataset, GlmError, Result, svd::DesignSvd};
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum SeMethod<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [usize]),
    Crv2(&'a [usize]),
    Crv3(&'a [usize]),
    Hac(usize),
    Wild { draws: usize, seed: u64 },
}

pub struct ContrastInference {
    design: DesignSvd,
    residual: DVector<f64>,
}

impl ContrastInference {
    pub fn new(data: &FactorialDataset, layout: &DesignLayout, dv: usize) -> Result<Self> {
        layout.validate(data)?;
        if dv >= data.n_responses() {
            return Err(GlmError::InvalidInput("response index".into()));
        }
        let design = DesignSvd::new(data, layout)?;
        let origin = if layout.has_intercept {
            data.obs_responses(0)[dv]
        } else {
            0.
        };
        let y = DVector::from_fn(data.n_obs, |i, _| data.obs_responses(i)[dv] - origin);
        let residual = &y - &design.u * (design.u.transpose() * &y);
        Ok(Self { design, residual })
    }

    pub fn standard_error(&self, contrast: &[f64], method: SeMethod<'_>) -> Result<f64> {
        use SeMethod::*;
        let DesignSvd { u, dual, r, .. } = &self.design;
        let (n, k) = u.shape();
        if contrast.len() != dual.nrows() || contrast.iter().any(|x| !x.is_finite()) {
            return Err(GlmError::InvalidInput("invalid contrast".into()));
        }
        let c = DVector::from_column_slice(contrast);
        let z = dual.transpose() * &c;
        if (r.transpose() * &z - &c).norm() > 1e-8 * c.norm() {
            return Err(GlmError::NonEstimable(
                "contrast outside design row space".into(),
            ));
        }
        let w = u * z;
        let score = w.component_mul(&self.residual);
        let variance = match method {
            Hc0 => score.norm_squared(),
            Hc1 => score.norm_squared() * n as f64 / (n - k) as f64,
            Hc2 | Hc3 => {
                let mut v = 0.;
                for i in 0..n {
                    let denom = 1. - u.row(i).norm_squared();
                    if denom <= 1e-12 {
                        return Err(GlmError::SingularMatrix("unit leverage".into()));
                    }
                    v += score[i].powi(2)
                        / if matches!(method, Hc2) {
                            denom
                        } else {
                            denom * denom
                        };
                }
                v
            }
            Hac(lags) => {
                if lags >= n {
                    return Err(GlmError::InvalidInput("HAC lag must be below N".into()));
                }
                let mut v = score.norm_squared();
                for j in 1..=lags {
                    let weight = 1. - j as f64 / (lags + 1) as f64;
                    v += 2. * weight * score.rows(j, n - j).dot(&score.rows(0, n - j));
                }
                v
            }
            Crv1(ids) | Crv2(ids) | Crv3(ids) => {
                if ids.len() != n {
                    return Err(GlmError::DimensionMismatch(
                        "one cluster ID per row required".into(),
                    ));
                }
                let mut groups = BTreeMap::<usize, Vec<usize>>::new();
                for (i, &id) in ids.iter().enumerate() {
                    groups.entry(id).or_default().push(i);
                }
                let g = groups.len() as f64;
                if g < 2. {
                    return Err(GlmError::InvalidInput("need two or more clusters".into()));
                }
                let mut v = 0.;
                for rows in groups.values() {
                    let mut contribution = rows.iter().map(|&i| score[i]).sum::<f64>();
                    if !matches!(method, Crv1(_)) {
                        // Apply (I-U_g U_g')^-a in rank space, never form an n_g square matrix.
                        let ug = DMatrix::from_fn(rows.len(), k, |i, j| u[(rows[i], j)]);
                        let eig = (ug.transpose() * &ug).symmetric_eigen();
                        let left = ug.transpose() * w.select_rows(rows);
                        let right = ug.transpose() * self.residual.select_rows(rows);
                        for (q, &lambda) in
                            eig.eigenvectors.column_iter().zip(eig.eigenvalues.iter())
                        {
                            let d = 1. - lambda;
                            if d <= 1e-12 {
                                return Err(GlmError::SingularMatrix(
                                    "unit cluster leverage".into(),
                                ));
                            }
                            let factor = if matches!(method, Crv3(_)) {
                                1. / d
                            } else {
                                1. / (d.sqrt() * (1. + d.sqrt()))
                            };
                            contribution += factor * q.dot(&left) * q.dot(&right);
                        }
                    }
                    v += contribution * contribution;
                }
                match method {
                    Crv1(_) => v * g / (g - 1.) * (n - 1) as f64 / (n - k) as f64,
                    Crv3(_) => v * (g - 1.) / g,
                    _ => v,
                }
            }
            Wild { draws, mut seed } => {
                if draws < 2 {
                    return Err(GlmError::InvalidInput("need at least two draws".into()));
                }
                let (mut mean, mut m2) = (0., 0.);
                for b in 1..=draws {
                    // Rademacher multipliers. For fixed X, L beta* - L beta is linear in residuals.
                    let mut replicate = 0.;
                    for &s in score.iter() {
                        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                        let mut x = seed;
                        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                        replicate += if x >> 63 == 0 { s } else { -s };
                    }
                    let delta = replicate - mean;
                    mean += delta / b as f64;
                    m2 += delta * (replicate - mean);
                }
                m2 / (draws - 1) as f64
            }
        };
        if !variance.is_finite() || variance < 0. {
            return Err(GlmError::InvalidInput("invalid contrast variance".into()));
        }
        Ok(variance.sqrt())
    }
}
