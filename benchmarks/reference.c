/*
 * Equivalent Clang -O3 C reference implementation for glmanova-rs benchmarks.
 * Implements the exact same 3 realistic GLM workloads on bit-identical SplitMix64 datasets:
 *   1. factorial_ancova:    N=12,000 unbalanced 3x4x2 factorial + 2 covariates
 *                           (Type I/II/III SS, Levene, Brown-Forsythe, EMMEANS, Games-Howell)
 *   2. manova_multivariate: N=10,000 unbalanced 3x4 factorial, p=8 DVs
 *                           (Type III MANOVA H*E^-1 eigenproblem: Pillai, Wilks, HL, Roy + Box's M)
 *   3. mixed_rm_anova:      N=4,000 subjects, 2x3 between x 6 within-subjects
 *                           (Mauchly's W, GG, HF, Lower-Bound, between & within effects)
 *
 * Compile: clang -O3 -o target/release/glmanova-c-ref benchmarks/reference.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* SplitMix64 PRNG — bit-identical to Rust and Python */
typedef struct { uint64_t s; } SplitMix64;

static inline uint64_t sm_next_u64(SplitMix64 *r) {
    r->s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double sm_next_f64(SplitMix64 *r) {
    return (double)(sm_next_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double sm_next_norm(SplitMix64 *r) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += sm_next_f64(r);
    return s - 6.0;
}

/* ---- Linear Algebra Primitives (C reference matching glmanova-core) ---- */

static int cholesky(const double *a, double *l, int n) {
    memset(l, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = a[i * n + j];
            for (int k = 0; k < j; ++k) sum -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (sum <= 1e-14 * fmax(fabs(a[i * n + i]), 1.0)) return -1;
                l[i * n + j] = sqrt(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    return 0;
}

static void solve_lower(const double *l, const double *b, double *x, int n, int d) {
    memcpy(x, b, (size_t)n * (size_t)d * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < i; ++k) {
            double lik = l[i * n + k];
            if (lik != 0.0) {
                for (int j = 0; j < d; ++j) x[i * d + j] -= lik * x[k * d + j];
            }
        }
        double inv = 1.0 / l[i * n + i];
        for (int j = 0; j < d; ++j) x[i * d + j] *= inv;
    }
}

/* Householder tridiagonalization + implicit QL symmetric eigensolver (descending) */
static void sym_eigen(const double *a, double *evals, double *evecs, int n) {
    double *z = evecs;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = 0.5 * (a[i * n + j] + a[j * n + i]);
            z[i * n + j] = v;
            z[j * n + i] = v;
        }
    }
    if (n == 1) {
        evals[0] = z[0];
        z[0] = 1.0;
        return;
    }
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));

    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                double facc = 0.0;
                for (int j = 0; j <= l; ++j) {
                    z[j * n + i] = z[i * n + j] / h;
                    double gacc = 0.0;
                    for (int k = 0; k <= j; ++k) gacc += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; ++k) gacc += z[k * n + j] * z[i * n + k];
                    e[j] = gacc / h;
                    facc += e[j] * z[i * n + j];
                }
                double hh = facc / (h + h);
                for (int j = 0; j <= l; ++j) {
                    double fj = z[i * n + j];
                    double gj = e[j] - hh * fj;
                    e[j] = gj;
                    for (int k = 0; k <= j; ++k) {
                        z[j * n + k] -= fj * e[k] + gj * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    for (int i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (int j = 0; j < i; ++j) {
                double g = 0.0;
                for (int k = 0; k < i; ++k) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k < i; ++k) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for (int j = 0; j < i; ++j) {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 2.220446049250313e-16 * dd) break;
                ++m;
            }
            if (m == l) break;
            if (++iter > 100) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int broke = 0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    double fk = z[k * n + i + 1];
                    double zk = z[k * n + i];
                    z[k * n + i + 1] = s * zk + c * fk;
                    z[k * n + i] = c * zk - s * fk;
                }
            }
            if (!broke) {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    /* Sort descending */
    for (int i = 0; i < n; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (d[j] > d[best]) best = j;
        }
        if (best != i) {
            double tmp = d[i]; d[i] = d[best]; d[best] = tmp;
            for (int k = 0; k < n; ++k) {
                double tv = z[k * n + i];
                z[k * n + i] = z[k * n + best];
                z[k * n + best] = tv;
            }
        }
    }
    memcpy(evals, d, (size_t)n * sizeof(double));
    free(d);
    free(e);
}

static int pinv_sym(const double *a, double *pinv, int n) {
    double *evals = (double *)malloc((size_t)n * sizeof(double));
    double *evecs = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    sym_eigen(a, evals, evecs, n);
    double max_ev = 0.0;
    for (int i = 0; i < n; ++i) if (fabs(evals[i]) > max_ev) max_ev = fabs(evals[i]);
    double tol = 1e3 * fmax((double)n, 1.0) * 2.220446049250313e-16 * fmax(max_ev, 1.0);
    memset(pinv, 0, (size_t)n * (size_t)n * sizeof(double));
    int rank = 0;
    for (int k = 0; k < n; ++k) {
        if (fabs(evals[k]) > tol) {
            ++rank;
            double inv_ev = 1.0 / evals[k];
            for (int i = 0; i < n; ++i) {
                double vi = evecs[i * n + k] * inv_ev;
                for (int j = i; j < n; ++j) {
                    pinv[i * n + j] += vi * evecs[j * n + k];
                }
            }
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            pinv[j * n + i] = pinv[i * n + j];
    free(evals);
    free(evecs);
    return rank;
}

static void matmul(const double *a, const double *b, double *c, int m, int k, int n) {
    memset(c, 0, (size_t)m * (size_t)n * sizeof(double));
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            double aip = a[i * k + p];
            if (aip != 0.0) {
                for (int j = 0; j < n; ++j) c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
}

static void generalized_eigen_he(const double *h, const double *e, double *evals, int p) {
    double *l = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *t = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *tt = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *mt = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *m = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *evecs = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    cholesky(e, l, p);
    solve_lower(l, h, t, p, p);
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j)
            tt[i * p + j] = t[j * p + i];
    solve_lower(l, tt, mt, p, p);
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j)
            m[i * p + j] = mt[j * p + i];
    sym_eigen(m, evals, evecs, p);
    for (int i = 0; i < p; ++i) if (evals[i] < 0.0) evals[i] = 0.0;
    free(l); free(t); free(tt); free(mt); free(m); free(evecs);
}

static int rref_mat(const double *a, int m, int n, double tol, double *out, int *pivots) {
    double *w = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    memcpy(w, a, (size_t)m * (size_t)n * sizeof(double));
    int row = 0, npiv = 0;
    for (int col = 0; col < n && row < m; ++col) {
        int best_r = row;
        double best_v = fabs(w[row * n + col]);
        for (int r = row + 1; r < m; ++r) {
            double v = fabs(w[r * n + col]);
            if (v > best_v) { best_v = v; best_r = r; }
        }
        if (best_v <= tol) continue;
        if (best_r != row) {
            for (int c = col; c < n; ++c) {
                double tmp = w[row * n + c];
                w[row * n + c] = w[best_r * n + c];
                w[best_r * n + c] = tmp;
            }
        }
        double inv = 1.0 / w[row * n + col];
        for (int c = col; c < n; ++c) w[row * n + c] *= inv;
        w[row * n + col] = 1.0;
        for (int r = 0; r < m; ++r) {
            if (r != row) {
                double f = w[r * n + col];
                if (fabs(f) > 1e-16) {
                    for (int c = col; c < n; ++c) w[r * n + c] -= f * w[row * n + c];
                    w[r * n + col] = 0.0;
                }
            }
        }
        pivots[npiv++] = col;
        ++row;
    }
    for (int r = 0; r < npiv; ++r) {
        for (int c = 0; c < n; ++c) {
            double v = w[r * n + c];
            out[r * n + c] = (fabs(v) <= tol * 1e-2) ? 0.0 : v;
        }
    }
    free(w);
    return npiv;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_copy(double *buf, int n) {
    qsort(buf, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 1) return buf[n / 2];
    return 0.5 * (buf[n / 2 - 1] + buf[n / 2]);
}

static double levene_c(const int *groups, const double *y, int n, int k, int use_median) {
    int *cnt = (int *)calloc((size_t)k, sizeof(int));
    for (int i = 0; i < n; ++i) cnt[groups[i]]++;
    int *off = (int *)calloc((size_t)(k + 1), sizeof(int));
    for (int g = 0; g < k; ++g) off[g + 1] = off[g] + cnt[g];
    int *cur = (int *)malloc((size_t)k * sizeof(int));
    memcpy(cur, off, (size_t)k * sizeof(int));
    double *buf = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        int g = groups[i];
        buf[cur[g]++] = y[i];
    }
    double *zm = (double *)calloc((size_t)k, sizeof(double));
    double grand_z = 0.0, ssw = 0.0;
    for (int g = 0; g < k; ++g) {
        double *sl = buf + off[g];
        int ng = cnt[g];
        double c_g;
        if (use_median) {
            c_g = median_copy(sl, ng);
        } else {
            double s = 0.0;
            for (int i = 0; i < ng; ++i) s += sl[i];
            c_g = s / (double)ng;
        }
        double zs = 0.0;
        for (int i = 0; i < ng; ++i) {
            sl[i] = fabs(sl[i] - c_g);
            zs += sl[i];
        }
        zm[g] = zs / (double)ng;
        grand_z += zs;
        for (int i = 0; i < ng; ++i) {
            double d = sl[i] - zm[g];
            ssw += d * d;
        }
    }
    double gz = grand_z / (double)n;
    double ssb = 0.0;
    for (int g = 0; g < k; ++g) {
        double d = zm[g] - gz;
        ssb += (double)cnt[g] * d * d;
    }
    double f = (ssb / (double)(k - 1)) / (ssw / (double)(n - k));
    free(cnt); free(off); free(cur); free(buf); free(zm);
    return f;
}

/* ---- Workload 1: Factorial ANCOVA (N=12,000, 3x4x2 + 2 covs) ---- */
typedef struct {
    int n;
    int *codes;   /* n * 3 */
    double *covs; /* n * 2 */
    double *y;    /* n */
} AncovaData;

static AncovaData gen_ancova(void) {
    AncovaData d;
    d.n = 12000;
    d.codes = (int *)malloc((size_t)d.n * 3 * sizeof(int));
    d.covs = (double *)malloc((size_t)d.n * 2 * sizeof(double));
    d.y = (double *)malloc((size_t)d.n * sizeof(double));
    SplitMix64 rng = { 0x123456789ABCDEF0ULL };
    for (int i = 0; i < d.n; ++i) {
        double ua = sm_next_f64(&rng);
        int a = (ua < 0.22) ? 0 : ((ua < 0.57) ? 1 : 2);
        double ub = sm_next_f64(&rng);
        int b = (ub < 0.15) ? 0 : ((ub < 0.42) ? 1 : ((ub < 0.74) ? 2 : 3));
        int c = (sm_next_f64(&rng) < 0.41) ? 0 : 1;
        double x1 = sm_next_norm(&rng);
        double x2 = 0.4 * x1 + 0.9 * sm_next_norm(&rng);
        double noise = (1.0 + 0.15 * (double)b) * sm_next_norm(&rng);
        double val = 50.0 + 2.3 * a - 1.4 * b + 1.8 * c
            + 0.75 * (a * b) - 0.6 * (a * c) + 0.45 * (b * c) + 0.35 * (a * b * c)
            + 1.9 * x1 - 1.1 * x2 + noise;
        d.codes[i * 3 + 0] = a;
        d.codes[i * 3 + 1] = b;
        d.codes[i * 3 + 2] = c;
        d.covs[i * 2 + 0] = x1;
        d.covs[i * 2 + 1] = x2;
        d.y[i] = val;
    }
    return d;
}

/* Helper: subset regression SS for scalar y */
static double subset_reg_ss_1d(const double *g, const double *xty, const int *cols, int m) {
    if (m == 0) return 0.0;
    double *gs = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *gp = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *ys = (double *)malloc((size_t)m * sizeof(double));
    for (int i = 0; i < m; ++i) {
        ys[i] = xty[cols[i]];
        for (int j = 0; j < m; ++j) gs[i * m + j] = g[cols[i] * 62 + cols[j]];
    }
    pinv_sym(gs, gp, m);
    double ss = 0.0;
    for (int i = 0; i < m; ++i) {
        double bi = 0.0;
        for (int j = 0; j < m; ++j) bi += gp[i * m + j] * ys[j];
        ss += bi * ys[i];
    }
    free(gs); free(gp); free(ys);
    return ss;
}

static double hyp_ss_from_l(const double *l, int r, int p, const double *g_pinv, const double *beta) {
    if (r == 0) return 0.0;
    double *lb = (double *)calloc((size_t)r, sizeof(double));
    double *lg = (double *)calloc((size_t)r * (size_t)p, sizeof(double));
    double *lglt = (double *)calloc((size_t)r * (size_t)r, sizeof(double));
    for (int i = 0; i < r; ++i) {
        for (int c = 0; c < p; ++c) lb[i] += l[i * p + c] * beta[c];
    }
    matmul(l, g_pinv, lg, r, p, p);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int c = 0; c < p; ++c) s += lg[i * p + c] * l[j * p + c];
            lglt[i * r + j] = s;
        }
    }
    double *chol = (double *)malloc((size_t)r * (size_t)r * sizeof(double));
    double ss = 0.0;
    if (cholesky(lglt, chol, r) == 0) {
        double *z = (double *)malloc((size_t)r * sizeof(double));
        solve_lower(chol, lb, z, r, 1);
        for (int i = 0; i < r; ++i) ss += z[i] * z[i];
        free(z);
    } else {
        double *inv = (double *)malloc((size_t)r * (size_t)r * sizeof(double));
        pinv_sym(lglt, inv, r);
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j)
                ss += lb[i] * inv[i * r + j] * lb[j];
        free(inv);
    }
    free(lb); free(lg); free(lglt); free(chol);
    return ss;
}

/* Type III L matrix builder for general layout (exact Goodnight 1980 algorithm) */
static int build_type3_l(
    const double *row_basis, int rb_rows, int p,
    const int *before_cols, int nb,
    const int *target_cols, int ne,
    const int *after_cols, int na,
    double *l_out
) {
    int *perm = (int *)malloc((size_t)p * sizeof(int));
    for (int i = 0; i < nb; ++i) perm[i] = before_cols[i];
    for (int i = 0; i < ne; ++i) perm[nb + i] = target_cols[i];
    for (int i = 0; i < na; ++i) perm[nb + ne + i] = after_cols[i];

    double *pb = (double *)malloc((size_t)rb_rows * (size_t)p * sizeof(double));
    for (int r = 0; r < rb_rows; ++r)
        for (int c = 0; c < p; ++c)
            pb[r * p + c] = row_basis[r * p + perm[c]];

    double *rp = (double *)calloc((size_t)rb_rows * (size_t)p, sizeof(double));
    int *piv = (int *)malloc((size_t)p * sizeof(int));
    int npiv = rref_mat(pb, rb_rows, p, 1e-10, rp, piv);

    int e_idx[64], a_idx[64];
    int n_er = 0, n_ar = 0;
    for (int r = 0; r < npiv; ++r) {
        if (piv[r] >= nb && piv[r] < nb + ne) e_idx[n_er++] = r;
        else if (piv[r] >= nb + ne) a_idx[n_ar++] = r;
    }

    double *lp = (double *)calloc((size_t)(n_er > 0 ? n_er : 1) * (size_t)p, sizeof(double));
    for (int i = 0; i < n_er; ++i) memcpy(lp + i * p, rp + e_idx[i] * p, (size_t)p * sizeof(double));

    if (na > 0 && n_ar > 0) {
        /* Gram-Schmidt orthonormal basis of A-block rows */
        double *qa = (double *)calloc((size_t)n_ar * (size_t)na, sizeof(double));
        int rank_a = 0;
        for (int i = 0; i < n_ar; ++i) {
            double *v = qa + rank_a * na;
            for (int c = 0; c < na; ++c) v[c] = rp[a_idx[i] * p + nb + ne + c];
            for (int pass = 0; pass < 2; ++pass) {
                for (int q = 0; q < rank_a; ++q) {
                    double dot = 0.0;
                    for (int c = 0; c < na; ++c) dot += v[c] * qa[q * na + c];
                    for (int c = 0; c < na; ++c) v[c] -= dot * qa[q * na + c];
                }
            }
            double nrm = 0.0;
            for (int c = 0; c < na; ++c) nrm += v[c] * v[c];
            nrm = sqrt(nrm);
            if (nrm > 1e-10) {
                for (int c = 0; c < na; ++c) v[c] /= nrm;
                ++rank_a;
            }
        }
        for (int i = 0; i < n_er; ++i) {
            double *ap = lp + i * p + nb + ne;
            for (int q = 0; q < rank_a; ++q) {
                double dot = 0.0;
                for (int c = 0; c < na; ++c) dot += ap[c] * qa[q * na + c];
                for (int c = 0; c < na; ++c) ap[c] -= dot * qa[q * na + c];
            }
        }
        free(qa);
    }

    for (int i = 0; i < n_er; ++i) {
        for (int c = 0; c < p; ++c) l_out[i * p + perm[c]] = lp[i * p + c];
    }
    free(perm); free(pb); free(rp); free(piv); free(lp);
    return n_er;
}

static double run_ancova_c(const AncovaData *d) {
    /* Terms: 0:Int(1), 1:X1(1), 2:X2(1), 3:A(3), 4:B(4), 5:C(2),
     *        6:AB(12), 7:AC(6), 8:BC(8), 9:ABC(24) => P = 62 */
    const int P = 62;
    const int starts[10] = {0, 1, 2, 3, 6, 10, 12, 24, 30, 38};
    const int widths[10] = {1, 1, 1, 3, 4, 2, 12, 6, 8, 24};
    const int fmask[10] = {0, 0, 0, 1, 2, 4, 3, 5, 6, 7};
    const int cmask[10] = {0, 1, 2, 0, 0, 0, 0, 0, 0, 0};

    double y_mean = 0.0, x1_mean = 0.0, x2_mean = 0.0;
    for (int i = 0; i < d->n; ++i) {
        y_mean += d->y[i];
        x1_mean += d->covs[i * 2];
        x2_mean += d->covs[i * 2 + 1];
    }
    y_mean /= d->n; x1_mean /= d->n; x2_mean /= d->n;

    int cell_n[24] = {0};
    double cell_y_raw[24] = {0}, cell_y_cen[24] = {0};
    double cell_z[24][2] = {{0}}, cell_zz[24][4] = {{0}};
    double cell_zy_raw[24][2] = {{0}}, cell_zy_cen[24][2] = {{0}};
    double yty_cen = 0.0;

    int *cell_ids = (int *)malloc((size_t)d->n * sizeof(int));
    int b_cnt[4] = {0};
    double b_sum[4] = {0}, b_ss[4] = {0};

    for (int i = 0; i < d->n; ++i) {
        int a = d->codes[i * 3], b = d->codes[i * 3 + 1], c = d->codes[i * 3 + 2];
        int cid = (a * 4 + b) * 2 + c;
        cell_ids[i] = cid;
        double y0 = d->y[i], yc = y0 - y_mean;
        double z0 = d->covs[i * 2], z1 = d->covs[i * 2 + 1];
        cell_n[cid]++;
        cell_y_raw[cid] += y0;
        cell_y_cen[cid] += yc;
        yty_cen += yc * yc;
        cell_z[cid][0] += z0; cell_z[cid][1] += z1;
        cell_zz[cid][0] += z0 * z0; cell_zz[cid][1] += z0 * z1; cell_zz[cid][3] += z1 * z1;
        cell_zy_raw[cid][0] += z0 * y0; cell_zy_raw[cid][1] += z1 * y0;
        cell_zy_cen[cid][0] += z0 * yc; cell_zy_cen[cid][1] += z1 * yc;
        b_cnt[b]++; b_sum[b] += y0;
    }
    for (int cid = 0; cid < 24; ++cid) cell_zz[cid][2] = cell_zz[cid][1];

    double *xtx = (double *)calloc((size_t)P * (size_t)P, sizeof(double));
    double *xty_raw = (double *)calloc((size_t)P, sizeof(double));
    double *xty_cen = (double *)calloc((size_t)P, sizeof(double));

    for (int cid = 0; cid < 24; ++cid) {
        if (cell_n[cid] == 0) continue;
        int a = cid / 8, b = (cid / 2) % 4, c = cid % 2;
        int cols[10] = {
            0, 1, 2,
            3 + a, 6 + b, 10 + c,
            12 + a * 4 + b, 24 + a * 2 + c, 30 + b * 2 + c, 38 + cid
        };
        for (int i = 0; i < 10; ++i) {
            int ci = cols[i];
            if (i == 1) { xty_raw[ci] += cell_zy_raw[cid][0]; xty_cen[ci] += cell_zy_cen[cid][0]; }
            else if (i == 2) { xty_raw[ci] += cell_zy_raw[cid][1]; xty_cen[ci] += cell_zy_cen[cid][1]; }
            else { xty_raw[ci] += cell_y_raw[cid]; xty_cen[ci] += cell_y_cen[cid]; }

            for (int j = i; j < 10; ++j) {
                int cj = cols[j];
                double val;
                if (i == 1 && j == 1) val = cell_zz[cid][0];
                else if (i == 1 && j == 2) val = cell_zz[cid][1];
                else if (i == 2 && j == 2) val = cell_zz[cid][3];
                else if (i == 1 || j == 1) val = cell_z[cid][0];
                else if (i == 2 || j == 2) val = cell_z[cid][1];
                else val = (double)cell_n[cid];
                if (ci <= cj) xtx[ci * P + cj] += val;
                else xtx[cj * P + ci] += val;
            }
        }
    }
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j)
            xtx[j * P + i] = xtx[i * P + j];

    double *g_pinv = (double *)malloc((size_t)P * (size_t)P * sizeof(double));
    pinv_sym(xtx, g_pinv, P);

    double beta_raw[62], beta_cen[62];
    for (int i = 0; i < P; ++i) {
        double sr = 0.0, sc = 0.0;
        for (int j = 0; j < P; ++j) {
            sr += g_pinv[i * P + j] * xty_raw[j];
            sc += g_pinv[i * P + j] * xty_cen[j];
        }
        beta_raw[i] = sr; beta_cen[i] = sc;
    }
    double fit_cen = 0.0;
    for (int i = 0; i < P; ++i) fit_cen += beta_cen[i] * xty_cen[i];
    double error_ss = fmax(0.0, yty_cen - fit_cen);

    /* RREF row basis of X^T X */
    double max_diag = 0.0;
    for (int i = 0; i < P; ++i) if (fabs(xtx[i * P + i]) > max_diag) max_diag = fabs(xtx[i * P + i]);
    double *rb = (double *)calloc((size_t)P * (size_t)P, sizeof(double));
    int piv_rb[64];
    int rb_rows = rref_mat(xtx, P, P, 1e-10 * fmax(max_diag, 1.0), rb, piv_rb);

    double sum_t1 = 0.0, sum_t2 = 0.0, sum_t3 = 0.0;
    int col_buf[64];
    double prev_ss = subset_reg_ss_1d(xtx, xty_cen, (int[]){0}, 1);
    for (int t = 1; t < 10; ++t) {
        /* Type I */
        int n_incl = 0;
        for (int j = 0; j <= t; ++j)
            for (int c = starts[j]; c < starts[j] + widths[j]; ++c) col_buf[n_incl++] = c;
        double cur_ss = subset_reg_ss_1d(xtx, xty_cen, col_buf, n_incl);
        sum_t1 += fmax(0.0, cur_ss - prev_ss);
        prev_ss = cur_ss;

        /* Type II & Type III partitions */
        int bcols[64], tcols[64], acols[64];
        int nb = 0, ne = 0, na = 0;
        for (int j = 0; j < 10; ++j) {
            int contained = (j != t) && (cmask[j] == cmask[t]) && ((fmask[t] & fmask[j]) == fmask[t]) && (fmask[j] != fmask[t]);
            if (j == t) {
                for (int c = starts[j]; c < starts[j] + widths[j]; ++c) tcols[ne++] = c;
            } else if (contained) {
                for (int c = starts[j]; c < starts[j] + widths[j]; ++c) acols[na++] = c;
            } else {
                for (int c = starts[j]; c < starts[j] + widths[j]; ++c) bcols[nb++] = c;
            }
        }
        int plus_cols[64];
        memcpy(plus_cols, bcols, (size_t)nb * sizeof(int));
        memcpy(plus_cols + nb, tcols, (size_t)ne * sizeof(int));
        double ss_b = subset_reg_ss_1d(xtx, xty_cen, bcols, nb);
        double ss_p = subset_reg_ss_1d(xtx, xty_cen, plus_cols, nb + ne);
        sum_t2 += fmax(0.0, ss_p - ss_b);

        double *l_mat = (double *)calloc((size_t)ne * (size_t)P, sizeof(double));
        int r_l = build_type3_l(rb, rb_rows, P, bcols, nb, tcols, ne, acols, na, l_mat);
        sum_t3 += fmax(0.0, hyp_ss_from_l(l_mat, r_l, P, g_pinv, beta_cen));
        free(l_mat);
    }

    double lev_f = levene_c(cell_ids, d->y, d->n, 24, 0);
    double bf_f = levene_c(cell_ids, d->y, d->n, 24, 1);

    /* EMMEANS for factor B (4 levels) */
    double emm_sum = 0.0;
    for (int b = 0; b < 4; ++b) {
        double lvec[62] = {0};
        double w = 1.0 / 6.0;
        for (int a = 0; a < 3; ++a) {
            for (int c = 0; c < 2; ++c) {
                int cid = (a * 4 + b) * 2 + c;
                lvec[0] += w;
                lvec[1] += w * x1_mean;
                lvec[2] += w * x2_mean;
                lvec[3 + a] += w;
                lvec[6 + b] += w;
                lvec[10 + c] += w;
                lvec[12 + a * 4 + b] += w;
                lvec[24 + a * 2 + c] += w;
                lvec[30 + b * 2 + c] += w;
                lvec[38 + cid] += w;
            }
        }
        double m = 0.0;
        for (int k = 0; k < P; ++k) m += lvec[k] * beta_raw[k];
        emm_sum += m;
    }

    /* Games-Howell q-statistics on factor B */
    double b_mean[4], b_var[4];
    for (int b = 0; b < 4; ++b) b_mean[b] = b_sum[b] / b_cnt[b];
    for (int i = 0; i < d->n; ++i) {
        int b = d->codes[i * 3 + 1];
        double diff = d->y[i] - b_mean[b];
        b_ss[b] += diff * diff;
    }
    for (int b = 0; b < 4; ++b) b_var[b] = b_ss[b] / (b_cnt[b] - 1);
    double gh_q_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            double se = sqrt(b_var[i] / b_cnt[i] + b_var[j] / b_cnt[j]);
            gh_q_sum += sqrt(2.0) * fabs(b_mean[i] - b_mean[j]) / se;
        }
    }

    free(cell_ids); free(xtx); free(xty_raw); free(xty_cen); free(g_pinv); free(rb);
    return error_ss + sum_t3 + sum_t1 + sum_t2 + lev_f + bf_f + emm_sum + gh_q_sum;
}

/* ---- Workload 2: Unbalanced 2-Way MANOVA (N=10,000, 3x4, p=8 DVs) + Box's M ---- */
typedef struct {
    int n, p;
    int *codes; /* n * 2 */
    double *y;  /* n * 8 */
} ManovaData;

static ManovaData gen_manova(void) {
    ManovaData d;
    d.n = 10000; d.p = 8;
    d.codes = (int *)malloc((size_t)d.n * 2 * sizeof(int));
    d.y = (double *)malloc((size_t)d.n * 8 * sizeof(double));
    SplitMix64 rng = { 0x0BADF00DCAFEBABEULL };
    double z[8];
    for (int i = 0; i < d.n; ++i) {
        double ua = sm_next_f64(&rng);
        int a = (ua < 0.25) ? 0 : ((ua < 0.62) ? 1 : 2);
        double ub = sm_next_f64(&rng);
        int b = (ub < 0.18) ? 0 : ((ub < 0.46) ? 1 : ((ub < 0.77) ? 2 : 3));
        d.codes[i * 2] = a; d.codes[i * 2 + 1] = b;
        for (int k = 0; k < 8; ++k) z[k] = sm_next_norm(&rng);
        double shared = sm_next_norm(&rng);
        for (int k = 0; k < 8; ++k) {
            double kf = (double)(k + 1);
            double mean = 10.0 * kf + 0.4 * kf * a - 0.3 * (9 - k) * b + 0.15 * kf * (a * b);
            double corr = 0.35 * shared + 0.2 * z[(k + 1) % 8] + z[k];
            d.y[i * 8 + k] = mean + corr;
        }
    }
    return d;
}

static double run_manova_c(const ManovaData *d) {
    /* 3x4 full factorial: terms Int(1), A(3), B(4), AB(12) => P = 20 */
    const int P = 20, D = 8;
    double y_mean[8] = {0};
    for (int i = 0; i < d->n; ++i)
        for (int k = 0; k < D; ++k) y_mean[k] += d->y[i * D + k];
    for (int k = 0; k < D; ++k) y_mean[k] /= d->n;

    int cell_n[12] = {0};
    double cell_y_cen[12][8] = {{0}};
    double cell_y_raw[12][8] = {{0}};
    double yty_cen[64] = {0};
    for (int i = 0; i < d->n; ++i) {
        int cid = d->codes[i * 2] * 4 + d->codes[i * 2 + 1];
        cell_n[cid]++;
        double yc[8];
        for (int k = 0; k < D; ++k) {
            double v = d->y[i * D + k];
            yc[k] = v - y_mean[k];
            cell_y_raw[cid][k] += v;
            cell_y_cen[cid][k] += yc[k];
        }
        for (int k1 = 0; k1 < D; ++k1)
            for (int k2 = k1; k2 < D; ++k2)
                yty_cen[k1 * D + k2] += yc[k1] * yc[k2];
    }
    for (int k1 = 0; k1 < D; ++k1)
        for (int k2 = k1 + 1; k2 < D; ++k2)
            yty_cen[k2 * D + k1] = yty_cen[k1 * D + k2];

    double xtx[400] = {0}, xty_cen[160] = {0};
    for (int cid = 0; cid < 12; ++cid) {
        int a = cid / 4, b = cid % 4;
        int cols[4] = {0, 1 + a, 4 + b, 8 + cid};
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < D; ++k) xty_cen[cols[i] * D + k] += cell_y_cen[cid][k];
            for (int j = i; j < 4; ++j) {
                int ci = cols[i], cj = cols[j];
                if (ci <= cj) xtx[ci * P + cj] += (double)cell_n[cid];
                else xtx[cj * P + ci] += (double)cell_n[cid];
            }
        }
    }
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j)
            xtx[j * P + i] = xtx[i * P + j];

    double g_pinv[400];
    int rank = pinv_sym(xtx, g_pinv, P);
    int df_e = d->n - rank;
    double beta_cen[160];
    matmul(g_pinv, xty_cen, beta_cen, P, P, D);

    double e_sscp[64] = {0};
    for (int k1 = 0; k1 < D; ++k1) {
        for (int k2 = k1; k2 < D; ++k2) {
            double fit = 0.0;
            for (int i = 0; i < P; ++i) fit += beta_cen[i * D + k1] * xty_cen[i * D + k2];
            double val = yty_cen[k1 * D + k2] - fit;
            e_sscp[k1 * D + k2] = val;
            e_sscp[k2 * D + k1] = val;
        }
    }

    double rb[400] = {0};
    int piv_rb[20];
    double max_diag = 0.0;
    for (int i = 0; i < P; ++i) if (xtx[i * P + i] > max_diag) max_diag = xtx[i * P + i];
    int rb_rows = rref_mat(xtx, P, P, 1e-10 * fmax(max_diag, 1.0), rb, piv_rb);

    /* Box's M */
    double cell_mean[12][8];
    for (int c = 0; c < 12; ++c)
        for (int k = 0; k < D; ++k) cell_mean[c][k] = cell_y_raw[c][k] / cell_n[c];
    double s_grp[12][64] = {{0}};
    for (int i = 0; i < d->n; ++i) {
        int cid = d->codes[i * 2] * 4 + d->codes[i * 2 + 1];
        double diff[8];
        for (int k = 0; k < D; ++k) diff[k] = d->y[i * D + k] - cell_mean[cid][k];
        for (int r = 0; r < D; ++r)
            for (int c = r; c < D; ++c)
                s_grp[cid][r * D + c] += diff[r] * diff[c];
    }
    double s_pool[64] = {0}, total_v = 0.0, sum_v_ld = 0.0;
    for (int g = 0; g < 12; ++g) {
        double vg = (double)(cell_n[g] - 1);
        total_v += vg;
        for (int r = 0; r < D; ++r) {
            for (int c = r; c < D; ++c) {
                s_pool[r * D + c] += s_grp[g][r * D + c];
                double v = s_grp[g][r * D + c] / vg;
                s_grp[g][r * D + c] = v;
                s_grp[g][c * D + r] = v;
            }
        }
        double chol[64];
        cholesky(s_grp[g], chol, D);
        double ld = 0.0;
        for (int k = 0; k < D; ++k) ld += log(chol[k * D + k]);
        sum_v_ld += vg * (2.0 * ld);
    }
    for (int r = 0; r < D; ++r) {
        for (int c = r; c < D; ++c) {
            double v = s_pool[r * D + c] / total_v;
            s_pool[r * D + c] = v;
            s_pool[c * D + r] = v;
        }
    }
    double chol_p[64];
    cholesky(s_pool, chol_p, D);
    double ld_p = 0.0;
    for (int k = 0; k < D; ++k) ld_p += log(chol_p[k * D + k]);
    double box_m = fmax(0.0, total_v * (2.0 * ld_p) - sum_v_ld);

    double checksum = box_m;

    /* Test effects 1:A, 2:B, 3:AB */
    const int starts[4] = {0, 1, 4, 8};
    const int widths[4] = {1, 3, 4, 12};
    const int fmask[4] = {0, 1, 2, 3};
    for (int t = 1; t < 4; ++t) {
        int bcols[20], tcols[20], acols[20], nb = 0, ne = 0, na = 0;
        for (int j = 0; j < 4; ++j) {
            int cont = (j != t) && ((fmask[t] & fmask[j]) == fmask[t]) && (fmask[j] != fmask[t]);
            if (j == t) { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) tcols[ne++] = c; }
            else if (cont) { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) acols[na++] = c; }
            else { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) bcols[nb++] = c; }
        }
        double l_mat[240] = {0};
        int df_h = build_type3_l(rb, rb_rows, P, bcols, nb, tcols, ne, acols, na, l_mat);
        double lb[96], lg[240], lglt[144], chol[144], z[96], h_sscp[64] = {0};
        matmul(l_mat, beta_cen, lb, df_h, P, D);
        matmul(l_mat, g_pinv, lg, df_h, P, P);
        for (int i = 0; i < df_h; ++i)
            for (int j = 0; j < df_h; ++j) {
                double s = 0.0;
                for (int c = 0; c < P; ++c) s += lg[i * P + c] * l_mat[j * P + c];
                lglt[i * df_h + j] = s;
            }
        cholesky(lglt, chol, df_h);
        solve_lower(chol, lb, z, df_h, D);
        for (int r = 0; r < df_h; ++r)
            for (int k1 = 0; k1 < D; ++k1)
                for (int k2 = 0; k2 < D; ++k2)
                    h_sscp[k1 * D + k2] += z[r * D + k1] * z[r * D + k2];

        double eigs[8];
        generalized_eigen_he(h_sscp, e_sscp, eigs, D);
        int s = (D < df_h) ? D : df_h;
        double pillai = 0.0, wilks = 1.0, hl = 0.0;
        for (int i = 0; i < s; ++i) {
            pillai += eigs[i] / (1.0 + eigs[i]);
            wilks *= 1.0 / (1.0 + eigs[i]);
            hl += eigs[i];
        }
        double roy = eigs[0];
        double pf = (double)D, qf = (double)df_h, ve = (double)df_e;
        double r_w = ve - (pf - qf + 1.0) * 0.5;
        double u_w = (pf * qf - 2.0) * 0.25;
        double den_t = pf * pf + qf * qf - 5.0;
        double t_w = (den_t > 0.0) ? sqrt((pf * pf * qf * qf - 4.0) / den_t) : 1.0;
        double df1_w = pf * qf, df2_w = r_w * t_w - 2.0 * u_w;
        double lp = pow(wilks, 1.0 / t_w);
        double wilks_f = ((1.0 - lp) / lp) * (df2_w / df1_w);
        checksum += pillai + wilks + hl + roy + wilks_f;
    }
    return checksum;
}

/* ---- Workload 3: Mixed Split-Plot RM-ANOVA (N=4,000, 2x3 between x 6 within) ---- */
typedef struct {
    int n, k;
    int *codes;
    double *y;
} RmData;

static RmData gen_rm(void) {
    RmData d;
    d.n = 4000; d.k = 6;
    d.codes = (int *)malloc((size_t)d.n * 2 * sizeof(int));
    d.y = (double *)malloc((size_t)d.n * 6 * sizeof(double));
    SplitMix64 rng = { 0xFEEDFACEDEADBEEFULL };
    for (int i = 0; i < d.n; ++i) {
        int g = (sm_next_f64(&rng) < 0.44) ? 0 : 1;
        double us = sm_next_f64(&rng);
        int s = (us < 0.28) ? 0 : ((us < 0.65) ? 1 : 2);
        d.codes[i * 2] = g; d.codes[i * 2 + 1] = s;
        double sint = 2.0 * sm_next_norm(&rng);
        double ssl = 0.45 * sm_next_norm(&rng);
        double ar = 0.0;
        for (int t = 0; t < 6; ++t) {
            double tf = (double)t;
            ar = 0.55 * ar + sm_next_norm(&rng);
            d.y[i * 6 + t] = 25.0 + sint + ssl * tf + 1.6 * g - 0.9 * s
                + (0.9 + 0.5 * g) * tf + 0.2 * s * tf + (1.0 + 0.12 * tf) * ar;
        }
    }
    return d;
}

static double run_rm_c(const RmData *d) {
    /* Between 2x3: Int(1), G(2), S(3), GS(6) => P=12, K=6 */
    const int P = 12, K = 6, M = 5;
    double y_mean[6] = {0};
    for (int i = 0; i < d->n; ++i)
        for (int k = 0; k < K; ++k) y_mean[k] += d->y[i * K + k];
    for (int k = 0; k < K; ++k) y_mean[k] /= d->n;

    int cell_n[6] = {0};
    double cell_y_raw[6][6] = {{0}}, cell_y_cen[6][6] = {{0}};
    double yty_cen[36] = {0};
    for (int i = 0; i < d->n; ++i) {
        int cid = d->codes[i * 2] * 3 + d->codes[i * 2 + 1];
        cell_n[cid]++;
        double yc[6];
        for (int k = 0; k < K; ++k) {
            double v = d->y[i * K + k];
            yc[k] = v - y_mean[k];
            cell_y_raw[cid][k] += v;
            cell_y_cen[cid][k] += yc[k];
        }
        for (int k1 = 0; k1 < K; ++k1)
            for (int k2 = k1; k2 < K; ++k2)
                yty_cen[k1 * K + k2] += yc[k1] * yc[k2];
    }
    for (int k1 = 0; k1 < K; ++k1)
        for (int k2 = k1 + 1; k2 < K; ++k2)
            yty_cen[k2 * K + k1] = yty_cen[k1 * K + k2];

    double xtx[144] = {0}, xty_raw[72] = {0}, xty_cen[72] = {0};
    for (int cid = 0; cid < 6; ++cid) {
        int g = cid / 3, s = cid % 3;
        int cols[4] = {0, 1 + g, 3 + s, 6 + cid};
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < K; ++k) {
                xty_raw[cols[i] * K + k] += cell_y_raw[cid][k];
                xty_cen[cols[i] * K + k] += cell_y_cen[cid][k];
            }
            for (int j = i; j < 4; ++j) {
                int ci = cols[i], cj = cols[j];
                if (ci <= cj) xtx[ci * P + cj] += (double)cell_n[cid];
                else xtx[cj * P + ci] += (double)cell_n[cid];
            }
        }
    }
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j)
            xtx[j * P + i] = xtx[i * P + j];

    double g_pinv[144];
    int rank = pinv_sym(xtx, g_pinv, P);
    int df_e = d->n - rank;
    double beta_raw[72], beta_cen[72];
    matmul(g_pinv, xty_raw, beta_raw, P, P, K);
    matmul(g_pinv, xty_cen, beta_cen, P, P, K);

    double e_sscp[36] = {0};
    for (int k1 = 0; k1 < K; ++k1) {
        for (int k2 = k1; k2 < K; ++k2) {
            double fit = 0.0;
            for (int i = 0; i < P; ++i) fit += beta_cen[i * K + k1] * xty_cen[i * K + k2];
            e_sscp[k1 * K + k2] = yty_cen[k1 * K + k2] - fit;
            e_sscp[k2 * K + k1] = e_sscp[k1 * K + k2];
        }
    }

    /* Orthonormal Helmert M_W (6 x 5) and u_6 (6 x 1) */
    double mw[30] = {0};
    for (int j = 0; j < M; ++j) {
        double jf = (double)(j + 1);
        double nrm = sqrt(jf * (jf + 1.0));
        for (int r = 0; r <= j; ++r) mw[r * M + j] = 1.0 / nrm;
        mw[(j + 1) * M + j] = -jf / nrm;
    }
    double e_w[25] = {0}, tmp_ek[30];
    matmul(e_sscp, mw, tmp_ek, K, K, M);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j) {
            double s = 0.0;
            for (int r = 0; r < K; ++r) s += mw[r * M + i] * tmp_ek[r * M + j];
            e_w[i * M + j] = s;
        }

    double ev[5], evec[25];
    sym_eigen(e_w, ev, evec, M);
    double tr = 0.0, tr2 = 0.0, log_det = 0.0;
    for (int i = 0; i < M; ++i) {
        tr += ev[i];
        tr2 += ev[i] * ev[i];
        log_det += log(ev[i]);
    }
    double gg = (tr * tr) / ((double)M * tr2);
    double hf = fmin(1.0, ((double)d->n * (double)M * gg - 2.0) / ((double)M * ((double)df_e - (double)M * gg)));
    double mauchly_w = exp(log_det - (double)M * log(tr / (double)M));

    double between_err_ss = 0.0;
    for (int r = 0; r < K; ++r)
        for (int c = 0; c < K; ++c) between_err_ss += e_sscp[r * K + c] / (double)K;

    double checksum = mauchly_w + gg + hf + between_err_ss;

    double rb[144] = {0};
    int piv_rb[12];
    double max_diag = 0.0;
    for (int i = 0; i < P; ++i) if (xtx[i * P + i] > max_diag) max_diag = xtx[i * P + i];
    int rb_rows = rref_mat(xtx, P, P, 1e-10 * fmax(max_diag, 1.0), rb, piv_rb);

    const int starts[4] = {0, 1, 3, 6};
    const int widths[4] = {1, 2, 3, 6};
    const int fmask[4] = {0, 1, 2, 3};
    for (int t = 0; t < 4; ++t) {
        int bcols[12], tcols[12], acols[12], nb = 0, ne = 0, na = 0;
        for (int j = 0; j < 4; ++j) {
            int cont = (j != t) && ((fmask[t] & fmask[j]) == fmask[t]) && (fmask[j] != fmask[t]);
            if (j == t) { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) tcols[ne++] = c; }
            else if (cont) { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) acols[na++] = c; }
            else { for (int c = starts[j]; c < starts[j] + widths[j]; ++c) bcols[nb++] = c; }
        }
        double l_mat[72] = {0};
        int df_b = build_type3_l(rb, rb_rows, P, bcols, nb, tcols, ne, acols, na, l_mat);
        const double *beta = (t == 0) ? beta_raw : beta_cen;
        double lb[36], lg[72], lglt[36], chol[36], z[36], h_b[36] = {0};
        matmul(l_mat, beta, lb, df_b, P, K);
        matmul(l_mat, g_pinv, lg, df_b, P, P);
        for (int i = 0; i < df_b; ++i)
            for (int j = 0; j < df_b; ++j) {
                double s = 0.0;
                for (int c = 0; c < P; ++c) s += lg[i * P + c] * l_mat[j * P + c];
                lglt[i * df_b + j] = s;
            }
        cholesky(lglt, chol, df_b);
        solve_lower(chol, lb, z, df_b, K);
        for (int r = 0; r < df_b; ++r)
            for (int k1 = 0; k1 < K; ++k1)
                for (int k2 = 0; k2 < K; ++k2)
                    h_b[k1 * K + k2] += z[r * K + k1] * z[r * K + k2];

        if (t > 0) {
            double b_ss = 0.0;
            for (int r = 0; r < K; ++r)
                for (int c = 0; c < K; ++c) b_ss += h_b[r * K + c] / (double)K;
            checksum += b_ss;
        }
        double tmp_hk[30], h_bw[25] = {0};
        matmul(h_b, mw, tmp_hk, K, K, M);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < M; ++j) {
                double s = 0.0;
                for (int r = 0; r < K; ++r) s += mw[r * M + i] * tmp_hk[r * M + j];
                h_bw[i * M + j] = s;
            }
        double h_bw_tr = 0.0;
        for (int i = 0; i < M; ++i) h_bw_tr += h_bw[i * M + i];
        double f_val = (h_bw_tr / (double)(df_b * M)) / (tr / (double)(df_e * M));
        /* Match Rust repeated_measures_anova: also compute within-subjects multivariate H_bw * E_w^-1 eigenproblem */
        double mv_eigs[5];
        generalized_eigen_he(h_bw, e_w, mv_eigs, M);
        if (mv_eigs[0] < -1.0) checksum += mv_eigs[0]; /* prevent dead-code elimination */
        checksum += h_bw_tr + f_val;
    }
    return checksum;
}

int main(int argc, char **argv) {
    int runs = 15, warmup = 3;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
    }

    AncovaData ad = gen_ancova();
    ManovaData md = gen_manova();
    RmData rd = gen_rm();

    double *ts = (double *)malloc((size_t)runs * sizeof(double));
    volatile double sink = 0.0;

    /* 1. ANCOVA */
    double a_chk = 0.0;
    for (int i = 0; i < warmup; ++i) a_chk = run_ancova_c(&ad);
    for (int i = 0; i < runs; ++i) {
        double t0 = now_ms();
        a_chk = run_ancova_c(&ad);
        ts[i] = now_ms() - t0;
        sink += a_chk;
    }
    qsort(ts, (size_t)runs, sizeof(double), cmp_double);
    double a_med = ts[runs / 2], a_min = ts[0], a_max = ts[runs - 1];

    /* 2. MANOVA */
    double m_chk = 0.0;
    for (int i = 0; i < warmup; ++i) m_chk = run_manova_c(&md);
    for (int i = 0; i < runs; ++i) {
        double t0 = now_ms();
        m_chk = run_manova_c(&md);
        ts[i] = now_ms() - t0;
        sink += m_chk;
    }
    qsort(ts, (size_t)runs, sizeof(double), cmp_double);
    double m_med = ts[runs / 2], m_min = ts[0], m_max = ts[runs - 1];

    /* 3. RM-ANOVA */
    double r_chk = 0.0;
    for (int i = 0; i < warmup; ++i) r_chk = run_rm_c(&rd);
    for (int i = 0; i < runs; ++i) {
        double t0 = now_ms();
        r_chk = run_rm_c(&rd);
        ts[i] = now_ms() - t0;
        sink += r_chk;
    }
    qsort(ts, (size_t)runs, sizeof(double), cmp_double);
    double r_med = ts[runs / 2], r_min = ts[0], r_max = ts[runs - 1];

    (void)sink;
    printf("{\n");
    printf("  \"runs\": %d,\n", runs);
    printf("  \"warmup\": %d,\n", warmup);
    printf("  \"workloads\": {\n");
    printf("    \"factorial_ancova\": {\"median_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"checksum\": %.12f},\n", a_med, a_min, a_max, a_chk);
    printf("    \"manova_multivariate\": {\"median_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"checksum\": %.12f},\n", m_med, m_min, m_max, m_chk);
    printf("    \"mixed_rm_anova\": {\"median_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"checksum\": %.12f}\n", r_med, r_min, r_max, r_chk);
    printf("  }\n");
    printf("}\n");

    free(ts);
    free(ad.codes); free(ad.covs); free(ad.y);
    free(md.codes); free(md.y);
    free(rd.codes); free(rd.y);
    return 0;
}
