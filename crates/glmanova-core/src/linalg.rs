//! Cache-friendly dense linear algebra for GLM / ANOVA / MANOVA / Repeated Measures.
//! Flat row-major storage, zero external dependencies, rank-revealing factorizations.

use crate::error::{GlmError, Result};

/// Const-generic symmetric upper-triangular rank-1 update: `dst[r*D + c] += v[r] * v[c]` for `c >= r`.
/// Allows LLVM to unroll and auto-vectorize into NEON/AVX FMA registers with zero bounds checks.
#[inline(always)]
fn accum_upper_const<const D: usize>(dst: &mut [f64], v: &[f64]) {
    debug_assert!(dst.len() >= D * D && v.len() >= D);
    let mut tmp = [0.0_f64; D];
    tmp.copy_from_slice(&v[..D]);
    let dst = &mut dst[..D * D];
    for r in 0..D {
        let vr = tmp[r];
        let row = &mut dst[r * D..(r + 1) * D];
        for c in r..D {
            row[c] += vr * tmp[c];
        }
    }
}

/// Fast upper-triangular symmetric rank-1 update `dst += v * v^T` (flat `d x d` row-major),
/// dispatching to const-generic unrolled kernels for common dimensions `d <= 12`.
#[inline(always)]
pub fn accum_outer_upper(dst: &mut [f64], v: &[f64], d: usize) {
    match d {
        1 => dst[0] += v[0] * v[0],
        2 => accum_upper_const::<2>(dst, v),
        3 => accum_upper_const::<3>(dst, v),
        4 => accum_upper_const::<4>(dst, v),
        5 => accum_upper_const::<5>(dst, v),
        6 => accum_upper_const::<6>(dst, v),
        7 => accum_upper_const::<7>(dst, v),
        8 => accum_upper_const::<8>(dst, v),
        9 => accum_upper_const::<9>(dst, v),
        10 => accum_upper_const::<10>(dst, v),
        11 => accum_upper_const::<11>(dst, v),
        12 => accum_upper_const::<12>(dst, v),
        _ => {
            for r in 0..d {
                let vr = v[r];
                let row = &mut dst[r * d + r..r * d + d];
                for (acc, &vc) in row.iter_mut().zip(&v[r..d]) {
                    *acc += vr * vc;
                }
            }
        }
    }
}

/// Flat row-major dense matrix of `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    #[inline]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    #[inline]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    #[inline]
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(GlmError::DimensionMismatch(format!(
                "expected {} elements for {}x{} matrix, got {}",
                rows * cols,
                rows,
                cols,
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] += val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let src = &self.data[r * self.cols..(r + 1) * self.cols];
            for (c, &v) in src.iter().enumerate() {
                out.data[c * self.rows + r] = v;
            }
        }
        out
    }

    /// Cache-friendly row-major matrix multiplication: C = self * rhs.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(GlmError::DimensionMismatch(format!(
                "matmul mismatch: ({}x{}) * ({}x{})",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        // i-p-j loop order gives unit-stride access on rhs and out (auto-vectorizes with NEON/AVX).
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for (p, &a_ip) in a_row.iter().enumerate() {
                if a_ip != 0.0 {
                    let b_row = &rhs.data[p * n..(p + 1) * n];
                    for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row.iter()) {
                        *c_ij += a_ip * b_pj;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Computes A * B^T without materializing B^T.
    pub fn matmul_t(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.cols {
            return Err(GlmError::DimensionMismatch(format!(
                "matmul_t mismatch: ({}x{}) * ({}x{})^T",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.rows;
        let mut out = Self::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for j in 0..n {
                let b_row = &rhs.data[j * k..(j + 1) * k];
                let mut sum = 0.0;
                for (&a, &b) in a_row.iter().zip(b_row.iter()) {
                    sum += a * b;
                }
                c_row[j] = sum;
            }
        }
        Ok(out)
    }

    /// Computes self^T * self (symmetric Gram matrix) using upper-triangular rank-1 updates.
    pub fn xtx(&self) -> Self {
        let p = self.cols;
        let mut g = Self::zeros(p, p);
        for r in 0..self.rows {
            let row = &self.data[r * p..(r + 1) * p];
            for i in 0..p {
                let xi = row[i];
                if xi != 0.0 {
                    let g_row = &mut g.data[i * p + i..i * p + p];
                    for (dst, &xj) in g_row.iter_mut().zip(&row[i..p]) {
                        *dst += xi * xj;
                    }
                }
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                g.data[j * p + i] = g.data[i * p + j];
            }
        }
        g
    }

    /// Computes self^T * rhs (p x d) in a single cache-friendly row pass.
    pub fn xty(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows {
            return Err(GlmError::DimensionMismatch(format!(
                "xty row mismatch: {} vs {}",
                self.rows, rhs.rows
            )));
        }
        let p = self.cols;
        let d = rhs.cols;
        let mut out = Self::zeros(p, d);
        for r in 0..self.rows {
            let x_row = &self.data[r * p..(r + 1) * p];
            let y_row = &rhs.data[r * d..(r + 1) * d];
            for i in 0..p {
                let xi = x_row[i];
                if xi != 0.0 {
                    let dst = &mut out.data[i * d..(i + 1) * d];
                    for (o, &yj) in dst.iter_mut().zip(y_row.iter()) {
                        *o += xi * yj;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Matrix-vector product y = self * v.
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if self.cols != v.len() {
            return Err(GlmError::DimensionMismatch(format!(
                "matvec mismatch: {} cols vs {} vec len",
                self.cols,
                v.len()
            )));
        }
        let mut out = vec![0.0; self.rows];
        for (i, dst) in out.iter_mut().enumerate() {
            let row = self.row(i);
            let mut sum = 0.0;
            for (&a, &b) in row.iter().zip(v.iter()) {
                sum += a * b;
            }
            *dst = sum;
        }
        Ok(out)
    }

    /// Trace of a square matrix.
    pub fn trace(&self) -> f64 {
        let n = self.rows.min(self.cols);
        let mut t = 0.0;
        for i in 0..n {
            t += self.data[i * self.cols + i];
        }
        t
    }

    /// Select a subset of rows by indices.
    pub fn select_rows(&self, indices: &[usize]) -> Self {
        let mut out = Self::zeros(indices.len(), self.cols);
        for (new_r, &old_r) in indices.iter().enumerate() {
            out.row_mut(new_r).copy_from_slice(self.row(old_r));
        }
        out
    }

    /// Select a subset of columns by indices.
    pub fn select_cols(&self, indices: &[usize]) -> Self {
        let mut out = Self::zeros(self.rows, indices.len());
        for r in 0..self.rows {
            let src = self.row(r);
            let dst = out.row_mut(r);
            for (new_c, &old_c) in indices.iter().enumerate() {
                dst[new_c] = src[old_c];
            }
        }
        out
    }
}

/// Lower-triangular Cholesky decomposition A = L L^T for symmetric positive definite A.
pub fn cholesky(a: &Matrix) -> Result<Matrix> {
    if a.rows != a.cols {
        return Err(GlmError::DimensionMismatch(
            "cholesky requires square matrix".into(),
        ));
    }
    let n = a.rows;
    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a.get(i, j);
            let li = l.row(i);
            let lj = l.row(j);
            for k in 0..j {
                sum -= li[k] * lj[k];
            }
            if i == j {
                if sum <= 1e-14 * a.get(i, i).abs().max(1.0) {
                    return Err(GlmError::SingularMatrix(format!(
                        "matrix not positive definite at pivot {i} (val={sum:.3e})"
                    )));
                }
                l.set(i, j, sum.sqrt());
            } else {
                l.set(i, j, sum / l.get(j, j));
            }
        }
    }
    Ok(l)
}

/// Log-determinant of a symmetric positive-definite matrix via Cholesky: 2 * sum ln(L_ii).
pub fn log_det_spd(a: &Matrix) -> Result<f64> {
    let l = cholesky(a)?;
    let mut ld = 0.0;
    for i in 0..l.rows {
        ld += l.get(i, i).ln();
    }
    Ok(2.0 * ld)
}

/// Solve L * X = B where L is lower-triangular (n x n) and B is (n x d).
pub fn solve_lower(l: &Matrix, b: &Matrix) -> Result<Matrix> {
    let n = l.rows;
    let d = b.cols;
    if l.cols != n || b.rows != n {
        return Err(GlmError::DimensionMismatch("solve_lower mismatch".into()));
    }
    let mut x = b.clone();
    for i in 0..n {
        let diag = l.get(i, i);
        for k in 0..i {
            let lik = l.get(i, k);
            if lik != 0.0 {
                for j in 0..d {
                    let val = x.get(k, j);
                    x.data[i * d + j] -= lik * val;
                }
            }
        }
        let inv_diag = 1.0 / diag;
        for j in 0..d {
            x.data[i * d + j] *= inv_diag;
        }
    }
    Ok(x)
}

/// Solve L^T * X = B where L is lower-triangular (n x n) and B is (n x d).
pub fn solve_lower_t(l: &Matrix, b: &Matrix) -> Result<Matrix> {
    let n = l.rows;
    let d = b.cols;
    if l.cols != n || b.rows != n {
        return Err(GlmError::DimensionMismatch("solve_lower_t mismatch".into()));
    }
    let mut x = b.clone();
    for i in (0..n).rev() {
        let mut diag = l.get(i, i);
        if diag == 0.0 {
            diag = 1e-300;
        }
        for k in (i + 1)..n {
            let lki = l.get(k, i);
            if lki != 0.0 {
                for j in 0..d {
                    let val = x.get(k, j);
                    x.data[i * d + j] -= lki * val;
                }
            }
        }
        let inv_diag = 1.0 / diag;
        for j in 0..d {
            x.data[i * d + j] *= inv_diag;
        }
    }
    Ok(x)
}

/// Solve symmetric positive-definite A * X = B via Cholesky.
pub fn solve_spd(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let l = cholesky(a)?;
    let y = solve_lower(&l, b)?;
    solve_lower_t(&l, &y)
}

/// Invert a symmetric positive-definite matrix via Cholesky.
pub fn inv_spd(a: &Matrix) -> Result<Matrix> {
    solve_spd(a, &Matrix::identity(a.rows))
}

/// Symmetric eigendecomposition result: A = V * diag(eigenvalues) * V^T,
/// with eigenvalues sorted in descending order.
#[derive(Debug, Clone)]
pub struct SymEigen {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Matrix,
}

/// Symmetric eigendecomposition via Householder tridiagonalization + implicit QL with Wilkinson shift.
/// Exact to machine precision for arbitrary symmetric matrices.
pub fn sym_eigen(a: &Matrix) -> Result<SymEigen> {
    if a.rows != a.cols {
        return Err(GlmError::DimensionMismatch(
            "sym_eigen requires square matrix".into(),
        ));
    }
    let n = a.rows;
    if n == 0 {
        return Ok(SymEigen {
            eigenvalues: vec![],
            eigenvectors: Matrix::zeros(0, 0),
        });
    }
    if n == 1 {
        return Ok(SymEigen {
            eigenvalues: vec![a.get(0, 0)],
            eigenvectors: Matrix::identity(1),
        });
    }

    // Symmetrize into working eigenvector matrix z
    let mut z = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (a.get(i, j) + a.get(j, i));
            z.set(i, j, v);
            z.set(j, i, v);
        }
    }

    // Step 1: Householder reduction to symmetric tridiagonal form (tred2)
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l {
                scale += z.get(i, k).abs();
            }
            if scale == 0.0 {
                e[i] = z.get(i, l);
            } else {
                for k in 0..=l {
                    let v = z.get(i, k) / scale;
                    z.set(i, k, v);
                    h += v * v;
                }
                let f = z.get(i, l);
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z.set(i, l, f - g);
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z.set(j, i, z.get(i, j) / h);
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z.get(j, k) * z.get(i, k);
                    }
                    for k in (j + 1)..=l {
                        g_acc += z.get(k, j) * z.get(i, k);
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z.get(i, j);
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z.get(i, j);
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        let upd = z.get(j, k) - (f_j * e[k] + g_j * z.get(i, k));
                        z.set(j, k, upd);
                    }
                }
            }
        } else {
            e[i] = z.get(i, l);
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate transformation matrices
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += z.get(i, k) * z.get(k, j);
                }
                for k in 0..i {
                    let upd = z.get(k, j) - g * z.get(k, i);
                    z.set(k, j, upd);
                }
            }
        }
        d[i] = z.get(i, i);
        z.set(i, i, 1.0);
        for j in 0..i {
            z.set(j, i, 0.0);
            z.set(i, j, 0.0);
        }
    }

    // Step 2: Implicit QL algorithm with Wilkinson shifts (tql2)
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                return Err(GlmError::ConvergenceFailure(
                    "symmetric QL eigensolver did not converge".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut broke = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let fk = z.get(k, i + 1);
                    let zk = z.get(k, i);
                    z.set(k, i + 1, s * zk + c * fk);
                    z.set(k, i, c * zk - s * fk);
                }
            }
            if !broke {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let sorted_vals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut sorted_vecs = Matrix::zeros(n, n);
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            sorted_vecs.set(r, new_c, z.get(r, old_c));
        }
    }
    Ok(SymEigen {
        eigenvalues: sorted_vals,
        eigenvectors: sorted_vecs,
    })
}

/// Rank-revealing sequential Cholesky decomposition of symmetric PSD matrix A (n x n).
/// Redundant (linearly dependent) columns are zeroed cleanly using scaled pivot tolerance.
/// Returns `(L, pivot_cols)` where `L` is lower-triangular (n x n), `L[i, i] > 0` iff `i` is a pivot.
pub fn cholesky_psd(a: &Matrix, tol_scale: f64) -> Result<(Matrix, Vec<usize>)> {
    if a.rows != a.cols {
        return Err(GlmError::DimensionMismatch(
            "cholesky_psd requires square matrix".into(),
        ));
    }
    let n = a.rows;
    let mut l = Matrix::zeros(n, n);
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        let d = a.get(i, i).abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    let tol = tol_scale * (n as f64).max(1.0) * f64::EPSILON * max_diag.max(1.0);
    let mut pivots = Vec::with_capacity(n);

    for i in 0..n {
        let mut diag_rem = a.get(i, i);
        // Compute L[i, j] for j < i (only over prior pivot columns)
        for &j in &pivots {
            let mut sum = a.get(i, j);
            let li = &l.data[i * n..i * n + j];
            let lj = &l.data[j * n..j * n + j];
            for (&a_ik, &a_jk) in li.iter().zip(lj.iter()) {
                sum -= a_ik * a_jk;
            }
            let val = sum / l.data[j * n + j];
            l.data[i * n + j] = val;
            diag_rem -= val * val;
        }
        if diag_rem > tol {
            l.data[i * n + i] = diag_rem.sqrt();
            pivots.push(i);
        }
        // Else column i is linearly dependent on 0..i: leave L[i, i] = 0 (and L[i, ..] encodes its projection)
    }
    Ok((l, pivots))
}

/// Fast reflexive symmetric generalized inverse G^- of symmetric PSD matrix A (n x n)
/// via rank-revealing Cholesky on the independent pivot block A_{PP} (O(n^3/6), ~15x faster than SVD/eigen).
/// Guarantees G * G^- * G = G and G^- * G * G^- = G^-; exact invariance for every estimable contrast L*beta.
pub fn ginv_psd_cholesky(a: &Matrix, tol_scale: f64) -> Result<(Matrix, usize)> {
    let n = a.rows;
    let (l_full, pivots) = cholesky_psd(a, tol_scale)?;
    let r = pivots.len();
    if r == 0 {
        return Ok((Matrix::zeros(n, n), 0));
    }
    // Extract compact lower-triangular L_p (r x r) on pivot indices
    let mut l_p = Matrix::zeros(r, r);
    for (ri, &pi) in pivots.iter().enumerate() {
        for (cj, &pj) in pivots.iter().enumerate().take(ri + 1) {
            l_p.data[ri * r + cj] = l_full.data[pi * n + pj];
        }
    }
    // Invert L_p -> L_p^{-1} (lower triangular), then G^-_{PP} = L_p^{-T} * L_p^{-1}
    let mut l_inv = Matrix::zeros(r, r);
    for i in 0..r {
        let inv_diag = 1.0 / l_p.data[i * r + i];
        l_inv.data[i * r + i] = inv_diag;
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l_p.data[i * r + k] * l_inv.data[k * r + j];
            }
            l_inv.data[i * r + j] = sum * inv_diag;
        }
    }
    let mut ginv = Matrix::zeros(n, n);
    for i in 0..r {
        let pi = pivots[i];
        for j in i..r {
            let pj = pivots[j];
            let mut sum = 0.0;
            for k in j..r {
                sum += l_inv.data[k * r + i] * l_inv.data[k * r + j];
            }
            ginv.data[pi * n + pj] = sum;
            ginv.data[pj * n + pi] = sum;
        }
    }
    Ok((ginv, r))
}

/// Forward-Doolittle sequential orthogonal projection of Y onto ordered columns of symmetric PSD Gram matrix G.
/// Returns `(z_rows, pivots)` where `z_rows` is `n x d` with row `i` equal to `q_i^T Y` if `i` is a pivot
/// (and zero otherwise). For ANY contiguous prefix/block `B`, `sum_{i in B} z_i z_i^T` is the EXACT
/// Type I / sequential increment SSCP matrix in a SINGLE O(n^3/6) pass!
pub fn sequential_cholesky_projection(
    g: &Matrix,
    xty: &Matrix,
    tol_scale: f64,
) -> Result<(Matrix, Vec<bool>)> {
    let n = g.rows;
    let d = xty.cols;
    let (l, pivots) = cholesky_psd(g, tol_scale)?;
    let mut is_pivot = vec![false; n];
    for &p in &pivots {
        is_pivot[p] = true;
    }
    let mut z = Matrix::zeros(n, d);
    for &i in &pivots {
        let diag = l.data[i * n + i];
        let inv_diag = 1.0 / diag;
        let dst = &mut z.data[i * d..(i + 1) * d];
        dst.copy_from_slice(&xty.data[i * d..(i + 1) * d]);
        for &j in &pivots {
            if j >= i {
                break;
            }
            let lij = l.data[i * n + j];
            if lij != 0.0 {
                let (head, tail) = z.data.split_at_mut(i * d);
                let zj = &head[j * d..(j + 1) * d];
                let zi = &mut tail[..d];
                for (dst, &src) in zi.iter_mut().zip(zj.iter()) {
                    *dst -= lij * src;
                }
            }
        }
        for c in 0..d {
            z.data[i * d + c] *= inv_diag;
        }
    }
    Ok((z, is_pivot))
}

/// Exact symmetric Moore-Penrose pseudoinverse A^+ and numerical rank via eigendecomposition.
pub fn pinv_sym(a: &Matrix, tol_scale: f64) -> Result<(Matrix, usize)> {
    let eig = sym_eigen(a)?;
    let n = a.rows;
    let max_ev = eig
        .eigenvalues
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let tol = tol_scale * (n as f64).max(1.0) * f64::EPSILON * max_ev.max(1.0);

    let mut rank = 0usize;
    let mut pinv = Matrix::zeros(n, n);
    for k in 0..n {
        let ev = eig.eigenvalues[k];
        if ev.abs() > tol {
            rank += 1;
            let inv_ev = 1.0 / ev;
            for i in 0..n {
                let vi = eig.eigenvectors.get(i, k) * inv_ev;
                for j in i..n {
                    let vj = eig.eigenvectors.get(j, k);
                    pinv.data[i * n + j] += vi * vj;
                }
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            pinv.data[j * n + i] = pinv.data[i * n + j];
        }
    }
    Ok((pinv, rank))
}

/// Solve generalized symmetric eigenproblem H v = lambda E v (for MANOVA H * E^{-1}).
/// Returns eigenvalues sorted descending (clamped >= 0.0 for numerical roundoff).
pub fn generalized_eigen_he(h: &Matrix, e: &Matrix) -> Result<Vec<f64>> {
    if h.rows != h.cols || e.rows != e.cols || h.rows != e.rows {
        return Err(GlmError::DimensionMismatch(
            "generalized_eigen_he requires matching square H and E matrices".into(),
        ));
    }
    let p = h.rows;
    if p == 0 {
        return Ok(vec![]);
    }
    // Primary path: Cholesky whitening E = L L^T => M = L^{-1} H L^{-T} (symmetric)
    if let Ok(l) = cholesky(e) {
        // Solve L * T = H -> T = L^{-1} H
        let t = solve_lower(&l, h)?;
        // M = T * L^{-T} = (L^{-1} * T^T)^T
        let tt = t.transpose();
        let mt = solve_lower(&l, &tt)?;
        let m = mt.transpose();
        let eig = sym_eigen(&m)?;
        return Ok(eig.eigenvalues.into_iter().map(|v| v.max(0.0)).collect());
    }
    // Fallback for near-singular E: symmetric eigendecomposition whitening E^{-1/2} H E^{-1/2}
    let eig_e = sym_eigen(e)?;
    let max_e = eig_e
        .eigenvalues
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let tol = 1e-12 * max_e.max(1.0);
    let mut e_inv_sqrt = Matrix::zeros(p, p);
    for k in 0..p {
        if eig_e.eigenvalues[k] > tol {
            let s = 1.0 / eig_e.eigenvalues[k].sqrt();
            for i in 0..p {
                let vi = eig_e.eigenvectors.get(i, k) * s;
                for j in 0..p {
                    e_inv_sqrt.data[i * p + j] += vi * eig_e.eigenvectors.get(j, k);
                }
            }
        }
    }
    let tmp = e_inv_sqrt.matmul(h)?;
    let m = tmp.matmul(&e_inv_sqrt)?;
    let eig = sym_eigen(&m)?;
    Ok(eig.eigenvalues.into_iter().map(|v| v.max(0.0)).collect())
}

/// Reduced Row Echelon Form (Gauss-Jordan with partial pivoting).
/// Returns `(rref_matrix, pivot_cols)` where `rref_matrix` has `pivot_cols.len()` non-zero rows.
pub fn rref(a: &Matrix, tol: f64) -> (Matrix, Vec<usize>) {
    let m = a.rows;
    let n = a.cols;
    let mut work = a.clone();
    let mut pivots = Vec::new();
    let mut row = 0usize;

    for col in 0..n {
        if row >= m {
            break;
        }
        // Find max magnitude pivot in column `col` from `row..m`
        let mut best_r = row;
        let mut best_val = work.get(row, col).abs();
        for r in (row + 1)..m {
            let v = work.get(r, col).abs();
            if v > best_val {
                best_val = v;
                best_r = r;
            }
        }
        if best_val <= tol {
            continue;
        }
        // Swap rows `row` and `best_r`
        if best_r != row {
            for c in col..n {
                let tmp = work.get(row, c);
                work.set(row, c, work.get(best_r, c));
                work.set(best_r, c, tmp);
            }
        }
        // Normalize pivot row
        let inv_piv = 1.0 / work.get(row, col);
        for c in col..n {
            let v = work.get(row, c) * inv_piv;
            work.set(row, c, v);
        }
        work.set(row, col, 1.0);

        // Eliminate all other rows
        for r in 0..m {
            if r != row {
                let factor = work.get(r, col);
                if factor.abs() > 1e-16 {
                    for c in col..n {
                        let upd = work.get(r, c) - factor * work.get(row, c);
                        work.set(r, c, upd);
                    }
                    work.set(r, col, 0.0);
                }
            }
        }
        pivots.push(col);
        row += 1;
    }

    // Clean near-zero entries
    let mut out = Matrix::zeros(pivots.len(), n);
    for r in 0..pivots.len() {
        for c in 0..n {
            let v = work.get(r, c);
            out.set(r, c, if v.abs() <= tol * 1e-2 { 0.0 } else { v });
        }
    }
    (out, pivots)
}

/// Extract an orthonormal basis of the row space of `a` (modified Gram-Schmidt with reorthogonalization).
/// Returns `(q_rows, rank)` where `q_rows` is `rank x a.cols` with `q_rows * q_rows^T = I`.
pub fn orthonormal_row_basis(a: &Matrix, tol: f64) -> (Matrix, usize) {
    let n = a.cols;
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for r in 0..a.rows {
        let mut v = a.row(r).to_vec();
        // Two passes of classical/modified Gram-Schmidt for full orthogonality
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= dot * bi;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > tol {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    let rank = basis.len();
    let mut out = Matrix::zeros(rank, n);
    for (r, row_vec) in basis.into_iter().enumerate() {
        out.row_mut(r).copy_from_slice(&row_vec);
    }
    (out, rank)
}

/// Compute the hypothesis SSCP matrix H = (L * B)^T * (L * G * L^T)^+ * (L * B)
/// and exact degrees of freedom df_h = rank(L * G * L^T).
pub fn hypothesis_sscp(l_mat: &Matrix, g_pinv: &Matrix, beta_hat: &Matrix) -> Result<(Matrix, usize)> {
    let d = beta_hat.cols;
    if l_mat.rows == 0 {
        return Ok((Matrix::zeros(d, d), 0));
    }
    let lb = l_mat.matmul(beta_hat)?; // r x d
    let lg = l_mat.matmul(g_pinv)?; // r x p
    let lglt = lg.matmul_t(l_mat)?; // r x r symmetric

    // Fast path: SPD Cholesky solve when L is full row rank
    if let Ok(chol) = cholesky(&lglt) {
        let z = solve_lower(&chol, &lb)?; // r x d, so H = Z^T * Z
        let h = z.xtx();
        return Ok((h, l_mat.rows));
    }

    // Rank-safe fallback via symmetric Moore-Penrose pseudoinverse
    let (lglt_pinv, rank) = pinv_sym(&lglt, 1e3)?;
    let mid = lglt_pinv.matmul(&lb)?; // r x d
    let h = lb.xty(&mid)?; // d x d
    Ok((h, rank))
}
