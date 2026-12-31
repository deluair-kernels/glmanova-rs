//! Interaction in a complete K by 2 layout without covariates.
use crate::{GlmError, Result};

#[derive(Debug, Clone, Copy)]
pub struct Interaction {
    pub f: f64,
    pub mse: f64,
    pub df: usize,
    pub error_df: usize,
}

fn moments(values: &[f64]) -> (f64, f64) {
    // Independent lanes keep reductions vectorizable without fast-math.
    let origin = values[0];
    let (mut sum, mut squares) = (0., 0.);
    for block in values.chunks(4096) {
        let mut sums = [0.; 16];
        let mut ss = [0.; 16];
        let mut chunks = block.chunks_exact(16);
        for chunk in &mut chunks {
            for j in 0..16 {
                let v = chunk[j] - origin;
                sums[j] += v;
                ss[j] = v.mul_add(v, ss[j]);
            }
        }
        sum += sums.iter().sum::<f64>();
        squares += ss.iter().sum::<f64>();
        for &x in chunks.remainder() {
            let v = x - origin;
            sum += v;
            squares = v.mul_add(v, squares);
        }
    }
    let delta = sum / values.len() as f64;
    let mut sse = squares - sum * delta;
    if sse < 1e-4 * squares {
        sse = values.iter().map(|x| ((x - origin) - delta).powi(2)).sum();
    }
    (origin + delta, sse)
}

/// Each pair holds the two samples for one stratum. The full model permits
/// separate slopes; the additive model fits a common weighted difference.
pub fn grouped_interaction(cells: &[[&[f64]; 2]]) -> Result<Interaction> {
    if cells.len() < 2 || cells.iter().flatten().any(|x| x.is_empty()) {
        return Err(GlmError::InvalidInput(
            "need at least two complete strata".into(),
        ));
    }
    let mut weight = 0.;
    let mut diff = 0.;
    let mut ss = 0.;
    let mut sse = 0.;
    let mut error_df = 0;
    for &[a, b] in cells {
        let (ma, sa) = moments(a);
        let (mb, sb) = moments(b);
        let w = 1. / (1. / a.len() as f64 + 1. / b.len() as f64);
        let delta = (mb - ma) - diff;
        weight += w;
        diff += delta * (w / weight);
        ss += w * delta * ((mb - ma) - diff);
        sse += sa + sb;
        error_df += a.len() + b.len() - 2;
    }
    let df = cells.len() - 1;
    let mse = sse / error_df as f64;
    let f = ss / df as f64 / mse;
    if !f.is_finite() || !mse.is_finite() || mse <= 0. {
        return Err(GlmError::InvalidInput(
            "interaction needs finite values and positive residual variance".into(),
        ));
    }
    Ok(Interaction {
        f,
        mse,
        df,
        error_df,
    })
}
