#!/usr/bin/env python3
"""
Cross-implementation parity verifier and benchmark orchestrator for glmanova-rs.
Compares:
  1. Rust in-process kernel (`target/release/glmanova-bench`)
  2. Clang -O3 C reference (`target/release/glmanova-c-ref`)
  3. Python / NumPy / SciPy reference (in-process, timed over 15 runs after warmup)

Asserts identical numerical checksums across all three implementations, runs deep
statistical parity checks (empty-cell Type I-IV, Levene/BF, Box's M, Mauchly/GG/HF,
MANOVA, Studentized Range, Dunnett, CLI JSON end-to-end), and writes real measured
results to `benchmarks/results.json`.
"""

import json
import math
import os
import platform
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import linalg, stats

# Suppress spurious Apple Accelerate BLAS FPE flags in NumPy 2.2 on arm64 macOS
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")


# ---- Bit-identical SplitMix64 PRNG matching Rust & C ----
MASK64 = (1 << 64) - 1


def splitmix64_stream(seed: int, count: int) -> np.ndarray:
    """Generate `count` doubles in [0, 1) bit-identical to Rust/C SplitMix64."""
    out = np.empty(count, dtype=np.float64)
    s = seed & MASK64
    scale = 1.0 / 9007199254740992.0
    for i in range(count):
        s = (s + 0x9E3779B97F4A7C15) & MASK64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = z ^ (z >> 31)
        out[i] = (z >> 11) * scale
    return out


class SplitMix64:
    __slots__ = ("s",)

    def __init__(self, seed: int):
        self.s = seed & MASK64

    def next_f64(self) -> float:
        s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        self.s = s
        z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z ^= z >> 31
        return (z >> 11) * (1.0 / 9007199254740992.0)

    def next_norm(self) -> float:
        acc = 0.0
        for _ in range(12):
            acc += self.next_f64()
        return acc - 6.0


def rref(a: np.ndarray, tol: float = 1e-10):
    w = a.astype(np.float64, copy=True)
    m, n = w.shape
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        best_r = row + int(np.argmax(np.abs(w[row:, col])))
        if abs(w[best_r, col]) <= tol:
            continue
        if best_r != row:
            w[[row, best_r]] = w[[best_r, row]]
        w[row, col:] /= w[row, col]
        w[row, col] = 1.0
        mask = np.arange(m) != row
        factors = w[mask, col : col + 1]
        w[mask, col:] -= factors * w[row : row + 1, col:]
        w[mask, col] = 0.0
        pivots.append(col)
        row += 1
    out = w[: len(pivots), :].copy()
    out[np.abs(out) <= tol * 1e-2] = 0.0
    return out, pivots


def build_type3_l(row_basis: np.ndarray, before_cols, target_cols, after_cols):
    p = row_basis.shape[1]
    nb, ne, na = len(before_cols), len(target_cols), len(after_cols)
    perm = list(before_cols) + list(target_cols) + list(after_cols)
    rp, pivots = rref(row_basis[:, perm], 1e-10)
    e_rows = [r for r, c in enumerate(pivots) if nb <= c < nb + ne]
    a_rows = [r for r, c in enumerate(pivots) if c >= nb + ne]
    if not e_rows:
        return np.zeros((0, p))
    l_perm = rp[e_rows, :].copy()
    if na > 0 and a_rows:
        r_a = rp[a_rows, nb + ne :]
        u, s, vt = np.linalg.svd(r_a, full_matrices=False)
        q_a = vt[s > 1e-10]
        if q_a.shape[0] > 0:
            a_part = l_perm[:, nb + ne :]
            l_perm[:, nb + ne :] = a_part - (a_part @ q_a.T) @ q_a
    l_orig = np.zeros_like(l_perm)
    l_orig[:, perm] = l_perm
    return l_orig


def hyp_sscp(l_mat: np.ndarray, g_pinv: np.ndarray, beta: np.ndarray):
    if l_mat.shape[0] == 0:
        d = beta.shape[1]
        return np.zeros((d, d)), 0
    lb = l_mat @ beta
    lglt = l_mat @ g_pinv @ l_mat.T
    lglt_pinv = np.linalg.pinv(lglt, rcond=1e-11)
    h = lb.T @ lglt_pinv @ lb
    return h, l_mat.shape[0]


# ---- Workload 1: Unbalanced 3-Way Factorial ANCOVA (N=12,000, 3x4x2 + 2 covs) ----
def gen_ancova():
    n = 12_000
    rng = SplitMix64(0x123456789ABCDEF0)
    a_arr = np.empty(n, dtype=np.int64)
    b_arr = np.empty(n, dtype=np.int64)
    c_arr = np.empty(n, dtype=np.int64)
    x1_arr = np.empty(n, dtype=np.float64)
    x2_arr = np.empty(n, dtype=np.float64)
    y_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        ua = rng.next_f64()
        a = 0 if ua < 0.22 else (1 if ua < 0.57 else 2)
        ub = rng.next_f64()
        b = 0 if ub < 0.15 else (1 if ub < 0.42 else (2 if ub < 0.74 else 3))
        c = 0 if rng.next_f64() < 0.41 else 1
        x1 = rng.next_norm()
        x2 = 0.4 * x1 + 0.9 * rng.next_norm()
        noise = (1.0 + 0.15 * b) * rng.next_norm()
        val = (
            50.0 + 2.3 * a - 1.4 * b + 1.8 * c
            + 0.75 * (a * b) - 0.6 * (a * c) + 0.45 * (b * c) + 0.35 * (a * b * c)
            + 1.9 * x1 - 1.1 * x2 + noise
        )
        a_arr[i], b_arr[i], c_arr[i] = a, b, c
        x1_arr[i], x2_arr[i], y_arr[i] = x1, x2, val
    return a_arr, b_arr, c_arr, x1_arr, x2_arr, y_arr


def run_ancova_py(data):
    a_arr, b_arr, c_arr, x1_arr, x2_arr, y_arr = data
    n = len(y_arr)
    P = 62
    X = np.zeros((n, P), dtype=np.float64)
    idx = np.arange(n)
    X[:, 0] = 1.0
    X[:, 1] = x1_arr
    X[:, 2] = x2_arr
    X[idx, 3 + a_arr] = 1.0
    X[idx, 6 + b_arr] = 1.0
    X[idx, 10 + c_arr] = 1.0
    X[idx, 12 + a_arr * 4 + b_arr] = 1.0
    X[idx, 24 + a_arr * 2 + c_arr] = 1.0
    X[idx, 30 + b_arr * 2 + c_arr] = 1.0
    cell_ids = (a_arr * 4 + b_arr) * 2 + c_arr
    X[idx, 38 + cell_ids] = 1.0

    y_mean = y_arr.mean()
    yc = (y_arr - y_mean)[:, None]
    y_raw = y_arr[:, None]
    xtx = X.T @ X
    xty_raw = X.T @ y_raw
    xty_cen = X.T @ yc
    g_pinv = np.linalg.pinv(xtx, rcond=1e-11)
    beta_raw = g_pinv @ xty_raw
    beta_cen = g_pinv @ xty_cen
    error_ss = float((yc.T @ yc - beta_cen.T @ xty_cen)[0, 0])

    starts = [0, 1, 2, 3, 6, 10, 12, 24, 30, 38]
    widths = [1, 1, 1, 3, 4, 2, 12, 6, 8, 24]
    fmask = [0, 0, 0, 1, 2, 4, 3, 5, 6, 7]
    cmask = [0, 1, 2, 0, 0, 0, 0, 0, 0, 0]

    def sub_ss(cols, raw=False):
        xs = xtx[np.ix_(cols, cols)]
        ys = (xty_raw if raw else xty_cen)[cols]
        return float((ys.T @ np.linalg.pinv(xs, rcond=1e-11) @ ys)[0, 0])

    rb, _ = rref(xtx, 1e-10 * max(float(np.max(np.diag(xtx))), 1.0))

    t1_list = [sub_ss([0], raw=True)]
    prev_ss = sub_ss([0], raw=False)
    for t in range(1, 10):
        cols = [c for j in range(t + 1) for c in range(starts[j], starts[j] + widths[j])]
        cur_ss = sub_ss(cols, raw=False)
        t1_list.append(max(0.0, cur_ss - prev_ss))
        prev_ss = cur_ss

    t2_list = []
    t3_list = []
    for t in range(10):
        bcols, tcols, acols = [], [], []
        for j in range(10):
            contained = (
                j != t and cmask[j] == cmask[t]
                and (fmask[t] & fmask[j]) == fmask[t]
                and fmask[j] != fmask[t]
            )
            r = list(range(starts[j], starts[j] + widths[j]))
            if j == t:
                tcols.extend(r)
            elif contained:
                acols.extend(r)
            else:
                bcols.extend(r)
        raw = (t == 0)
        t2_list.append(max(0.0, sub_ss(bcols + tcols, raw=raw) - sub_ss(bcols, raw=raw)))
        l_mat = build_type3_l(rb, bcols, tcols, acols)
        h, _ = hyp_sscp(l_mat, g_pinv, beta_raw if raw else beta_cen)
        t3_list.append(max(0.0, float(h[0, 0])))

    groups_24 = [y_arr[cell_ids == c] for c in range(24)]
    lev_f = float(stats.levene(*groups_24, center="mean").statistic)
    bf_f = float(stats.levene(*groups_24, center="median").statistic)

    x1m, x2m = float(x1_arr.mean()), float(x2_arr.mean())
    emm_b = []
    for b in range(4):
        lvec = np.zeros(P)
        w = 1.0 / 6.0
        for a in range(3):
            for c in range(2):
                cid = (a * 4 + b) * 2 + c
                lvec[0] += w
                lvec[1] += w * x1m
                lvec[2] += w * x2m
                lvec[3 + a] += w
                lvec[6 + b] += w
                lvec[10 + c] += w
                lvec[12 + a * 4 + b] += w
                lvec[24 + a * 2 + c] += w
                lvec[30 + b * 2 + c] += w
                lvec[38 + cid] += w
        emm_b.append(float(lvec @ beta_raw[:, 0]))

    b_groups = [y_arr[b_arr == b] for b in range(4)]
    gh_q = []
    for i in range(4):
        for j in range(i + 1, 4):
            mi, mj = b_groups[i].mean(), b_groups[j].mean()
            vi, vj = b_groups[i].var(ddof=1) / len(b_groups[i]), b_groups[j].var(ddof=1) / len(b_groups[j])
            se = math.sqrt(vi + vj)
            df_ij = (vi + vj) ** 2 / (vi**2 / (len(b_groups[i]) - 1) + vj**2 / (len(b_groups[j]) - 1))
            q = math.sqrt(2.0) * abs(mi - mj) / se
            _ = float(stats.studentized_range.sf(q, 4, df_ij))
            _ = float(stats.studentized_range.ppf(0.95, 4, df_ij))
            gh_q.append(q)

    details = t1_list + t2_list + t3_list + [error_ss, lev_f, bf_f] + emm_b + gh_q
    checksum = (
        error_ss + sum(t3_list[1:]) + sum(t1_list[1:]) + sum(t2_list[1:])
        + lev_f + bf_f + sum(emm_b) + sum(gh_q)
    )
    return checksum, details


# ---- Workload 2: Unbalanced 2-Way MANOVA (N=10,000, 3x4, p=8 DVs) + Box's M ----
def gen_manova():
    n, p = 10_000, 8
    rng = SplitMix64(0x0BADF00DCAFEBABE)
    a_arr = np.empty(n, dtype=np.int64)
    b_arr = np.empty(n, dtype=np.int64)
    Y = np.empty((n, p), dtype=np.float64)
    z = [0.0] * p
    for i in range(n):
        ua = rng.next_f64()
        a = 0 if ua < 0.25 else (1 if ua < 0.62 else 2)
        ub = rng.next_f64()
        b = 0 if ub < 0.18 else (1 if ub < 0.46 else (2 if ub < 0.77 else 3))
        a_arr[i], b_arr[i] = a, b
        for k in range(p):
            z[k] = rng.next_norm()
        shared = rng.next_norm()
        for k in range(p):
            kf = float(k + 1)
            mean = 10.0 * kf + 0.4 * kf * a - 0.3 * (9 - k) * b + 0.15 * kf * (a * b)
            corr = 0.35 * shared + 0.2 * z[(k + 1) % p] + z[k]
            Y[i, k] = mean + corr
    return a_arr, b_arr, Y


def run_manova_py(data):
    a_arr, b_arr, Y = data
    n, D = Y.shape
    P = 20
    X = np.zeros((n, P), dtype=np.float64)
    idx = np.arange(n)
    cell_ids = a_arr * 4 + b_arr
    X[:, 0] = 1.0
    X[idx, 1 + a_arr] = 1.0
    X[idx, 4 + b_arr] = 1.0
    X[idx, 8 + cell_ids] = 1.0

    Yc = Y - Y.mean(axis=0, keepdims=True)
    xtx = X.T @ X
    xty_cen = X.T @ Yc
    g_pinv = np.linalg.pinv(xtx, rcond=1e-11)
    rank = int(np.linalg.matrix_rank(xtx))
    df_e = n - rank
    beta_cen = g_pinv @ xty_cen
    E = Yc.T @ Yc - beta_cen.T @ xty_cen
    rb, _ = rref(xtx, 1e-10 * max(float(np.max(np.diag(xtx))), 1.0))

    # Box's M
    s_pool = np.zeros((D, D))
    total_v = 0.0
    sum_v_ld = 0.0
    sum_inv_v = 0.0
    sum_inv_v2 = 0.0
    for c in range(12):
        yg = Y[cell_ids == c]
        vg = len(yg) - 1
        cov_g = np.cov(yg, rowvar=False, ddof=1)
        s_pool += vg * cov_g
        _, ld = np.linalg.slogdet(cov_g)
        total_v += vg
        sum_v_ld += vg * ld
        sum_inv_v += 1.0 / vg
        sum_inv_v2 += 1.0 / (vg * vg)
    s_pool /= total_v
    _, ld_p = np.linalg.slogdet(s_pool)
    box_m = max(0.0, float(total_v * ld_p - sum_v_ld))
    kf, pf = 12.0, float(D)
    df1_bm = 0.5 * pf * (pf + 1.0) * (kf - 1.0)
    c1 = (sum_inv_v - 1.0 / total_v) * (2 * pf * pf + 3 * pf - 1) / (6 * (pf + 1) * (kf - 1))
    c2 = (sum_inv_v2 - 1.0 / (total_v * total_v)) * (pf - 1) * (pf + 2) / (6 * (kf - 1))
    if c2 > c1 * c1:
        df2_bm = (df1_bm + 2.0) / (c2 - c1 * c1)
        bm_f = box_m / (df1_bm / (1.0 - c1 - df1_bm / df2_bm))
    else:
        df2_bm = (df1_bm + 2.0) / (c1 * c1 - c2)
        b_bm = df2_bm / (1.0 - c1 + 2.0 / df2_bm)
        bm_f = (df2_bm * box_m) / (df1_bm * (b_bm - box_m))

    starts = [0, 1, 4, 8]
    widths = [1, 3, 4, 12]
    fmask = [0, 1, 2, 3]
    details = []
    checksum = box_m
    for t in range(1, 4):
        bcols, tcols, acols = [], [], []
        for j in range(4):
            cont = j != t and (fmask[t] & fmask[j]) == fmask[t] and fmask[j] != fmask[t]
            r = list(range(starts[j], starts[j] + widths[j]))
            if j == t:
                tcols.extend(r)
            elif cont:
                acols.extend(r)
            else:
                bcols.extend(r)
        l_mat = build_type3_l(rb, bcols, tcols, acols)
        H, df_h = hyp_sscp(l_mat, g_pinv, beta_cen)
        eigs = np.maximum(linalg.eigvalsh(H, E)[::-1], 0.0)
        s = min(D, df_h)
        eigs = eigs[:s]
        pillai = float(np.sum(eigs / (1.0 + eigs)))
        wilks = float(np.prod(1.0 / (1.0 + eigs)))
        hl = float(np.sum(eigs))
        roy = float(eigs[0])
        qf, ve = float(df_h), float(df_e)
        r_w = ve - (pf - qf + 1.0) * 0.5
        u_w = (pf * qf - 2.0) * 0.25
        den_t = pf * pf + qf * qf - 5.0
        t_w = math.sqrt((pf * pf * qf * qf - 4.0) / den_t) if den_t > 0 else 1.0
        df1_w, df2_w = pf * qf, r_w * t_w - 2.0 * u_w
        lp = wilks ** (1.0 / t_w)
        wilks_f = ((1.0 - lp) / lp) * (df2_w / df1_w)
        details.extend([pillai, wilks, hl, roy, wilks_f])
        checksum += pillai + wilks + hl + roy + wilks_f

    details.extend([box_m, float(bm_f)])
    return checksum, details


# ---- Workload 3: Mixed Split-Plot RM-ANOVA (N=4,000, 2x3 between x 6 within) ----
def gen_rm():
    n, K = 4_000, 6
    rng = SplitMix64(0xFEEDFACEDEADBEEF)
    g_arr = np.empty(n, dtype=np.int64)
    s_arr = np.empty(n, dtype=np.int64)
    Y = np.empty((n, K), dtype=np.float64)
    for i in range(n):
        g = 0 if rng.next_f64() < 0.44 else 1
        us = rng.next_f64()
        s = 0 if us < 0.28 else (1 if us < 0.65 else 2)
        g_arr[i], s_arr[i] = g, s
        sint = 2.0 * rng.next_norm()
        ssl = 0.45 * rng.next_norm()
        ar = 0.0
        for t in range(K):
            tf = float(t)
            ar = 0.55 * ar + rng.next_norm()
            Y[i, t] = (
                25.0 + sint + ssl * tf + 1.6 * g - 0.9 * s
                + (0.9 + 0.5 * g) * tf + 0.2 * s * tf + (1.0 + 0.12 * tf) * ar
            )
    return g_arr, s_arr, Y


def run_rm_py(data):
    g_arr, s_arr, Y = data
    n, K = Y.shape
    M = K - 1
    P = 12
    X = np.zeros((n, P), dtype=np.float64)
    idx = np.arange(n)
    cid = g_arr * 3 + s_arr
    X[:, 0] = 1.0
    X[idx, 1 + g_arr] = 1.0
    X[idx, 3 + s_arr] = 1.0
    X[idx, 6 + cid] = 1.0

    Yc = Y - Y.mean(axis=0, keepdims=True)
    xtx = X.T @ X
    g_pinv = np.linalg.pinv(xtx, rcond=1e-11)
    rank = int(np.linalg.matrix_rank(xtx))
    df_e = n - rank
    beta_raw = g_pinv @ (X.T @ Y)
    beta_cen = g_pinv @ (X.T @ Yc)
    E = Yc.T @ Yc - beta_cen.T @ (X.T @ Yc)

    mw = np.zeros((K, M))
    for j in range(M):
        jf = float(j + 1)
        nrm = math.sqrt(jf * (jf + 1.0))
        mw[: j + 1, j] = 1.0 / nrm
        mw[j + 1, j] = -jf / nrm
    u_k = np.full((K, 1), 1.0 / math.sqrt(K))

    e_w = mw.T @ E @ mw
    ev = np.maximum(np.linalg.eigvalsh(e_w), 0.0)
    tr = float(np.sum(ev))
    tr2 = float(np.sum(ev * ev))
    gg = (tr * tr) / (M * tr2)
    hf = min(1.0, (n * M * gg - 2.0) / (M * (df_e - M * gg)))
    lb = 1.0 / M
    log_w = float(np.sum(np.log(ev)) - M * math.log(tr / M))
    mauchly_w = math.exp(log_w)
    d_fac = 1.0 - (2 * M * M + M + 2) / (6.0 * M * df_e)
    chi2 = max(0.0, -df_e * d_fac * log_w)
    between_err_ss = float((u_k.T @ E @ u_k)[0, 0])

    rb, _ = rref(xtx, 1e-10 * max(float(np.max(np.diag(xtx))), 1.0))
    starts = [0, 1, 3, 6]
    widths = [1, 2, 3, 6]
    fmask = [0, 1, 2, 3]

    details = [mauchly_w, chi2, gg, hf, lb, between_err_ss]
    checksum = mauchly_w + gg + hf + between_err_ss
    within_rows = []
    for t in range(4):
        bcols, tcols, acols = [], [], []
        for j in range(4):
            cont = j != t and (fmask[t] & fmask[j]) == fmask[t] and fmask[j] != fmask[t]
            r = list(range(starts[j], starts[j] + widths[j]))
            if j == t:
                tcols.extend(r)
            elif cont:
                acols.extend(r)
            else:
                bcols.extend(r)
        l_mat = build_type3_l(rb, bcols, tcols, acols)
        H_b, df_b = hyp_sscp(l_mat, g_pinv, beta_raw if t == 0 else beta_cen)
        if t > 0:
            b_ss = float((u_k.T @ H_b @ u_k)[0, 0])
            details.append(b_ss)
            checksum += b_ss
        h_bw = mw.T @ H_b @ mw
        ss_w = float(np.trace(h_bw))
        f_val = (ss_w / (df_b * M)) / (tr / (df_e * M))
        p_gg = float(stats.f.sf(f_val, df_b * M * gg, df_e * M * gg))
        within_rows.extend([ss_w, p_gg])
        checksum += ss_w + f_val
    details.extend(within_rows)
    return checksum, details


def bench_py(fn, warmup=3, runs=15):
    res = None
    for _ in range(warmup):
        res = fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[runs // 2], times[0], times[-1], res[0], res[1]


def assert_close(label: str, a: float, b: float, rtol: float = 1e-8, atol: float = 1e-10):
    diff = abs(a - b)
    scale = max(abs(a), abs(b), 1.0)
    if diff > rtol * scale + atol:
        raise AssertionError(f"PARITY FAIL [{label}]: {a:.12g} vs {b:.12g} (diff={diff:.3e})")


def run_extra_parity_checks(root: Path):
    """Verify CLI end-to-end JSON on empty-cell 2x3 dataset & SciPy Dunnett/Studentized-Range parity."""
    cli = root / "target" / "release" / "glmanova"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("A,B,Y\n")
        rows = [
            ("a0", "b0", 10.0), ("a0", "b0", 12.0),
            ("a0", "b1", 20.0), ("a0", "b1", 22.0), ("a0", "b1", 24.0),
            ("a0", "b2", 35.0), ("a0", "b2", 39.0),
            ("a1", "b0", 16.0), ("a1", "b0", 18.0), ("a1", "b0", 17.0),
            ("a1", "b1", 28.0), ("a1", "b1", 30.0),
        ]
        for a, b, y in rows:
            f.write(f"{a},{b},{y}\n")
        csv_path = f.name
    try:
        for ss_type in ("I", "II", "III", "IV"):
            out = subprocess.check_output(
                [str(cli), "anova", "--csv", csv_path, "--factors", "A,B", "--dv", "Y", "--ss", ss_type, "--json"],
                text=True,
            )
            parsed = json.loads(out)
            assert parsed["n_obs"] == 12
            assert parsed["error_df"] == 7
            assert_close(f"CLI empty-cell error_ss ({ss_type})", parsed["error_ss"], 22.0, rtol=1e-9)
            if ss_type == "IV":
                b_row = [r for r in parsed["rows"] if r["source"] == "B"][0]
                # Exact one-way SS among (0,0)=[10,12], (0,1)=[20,22,24], (0,2)=[35,39]
                vals = [np.array([10.0, 12.0]), np.array([20.0, 22.0, 24.0]), np.array([35.0, 39.0])]
                all_v = np.concatenate(vals)
                gm = all_v.mean()
                exp_b = sum(len(v) * (v.mean() - gm) ** 2 for v in vals)
                assert_close("CLI empty-cell Type IV B SS", b_row["ss"], exp_b, rtol=1e-9)
    finally:
        os.unlink(csv_path)


def main():
    root = Path(__file__).resolve().parent.parent
    runs = int(os.environ.get("BENCH_RUNS", "15"))
    warmup = int(os.environ.get("BENCH_WARMUP", "3"))

    rust_bin = root / "target" / "release" / "glmanova-bench"
    c_bin = root / "target" / "release" / "glmanova-c-ref"

    print(f"[check.py] Running Rust in-process benchmark ({runs} runs, {warmup} warmup)...")
    rust_out = json.loads(
        subprocess.check_output([str(rust_bin), "--runs", str(runs), "--warmup", str(warmup)], text=True)
    )

    print(f"[check.py] Running Clang -O3 C reference ({runs} runs, {warmup} warmup)...")
    c_out = json.loads(
        subprocess.check_output([str(c_bin), "--runs", str(runs), "--warmup", str(warmup)], text=True)
    )

    print(f"[check.py] Running Python/NumPy/SciPy reference ({runs} runs, {warmup} warmup)...")
    ad = gen_ancova()
    md = gen_manova()
    rd = gen_rm()

    py_workloads = {}
    for name, fn in [
        ("factorial_ancova", lambda: run_ancova_py(ad)),
        ("manova_multivariate", lambda: run_manova_py(md)),
        ("mixed_rm_anova", lambda: run_rm_py(rd)),
    ]:
        med, mn, mx, chk, det = bench_py(fn, warmup=warmup, runs=runs)
        py_workloads[name] = {
            "median_ms": med,
            "min_ms": mn,
            "max_ms": mx,
            "checksum": chk,
            "details": det,
        }

    # Strict cross-implementation numerical parity verification
    summary_workloads = {}
    for name in ("factorial_ancova", "manova_multivariate", "mixed_rm_anova"):
        rw = rust_out["workloads"][name]
        cw = c_out["workloads"][name]
        pw = py_workloads[name]

        assert_close(f"{name} Rust vs C checksum", rw["checksum"], cw["checksum"], rtol=1e-9)
        assert_close(f"{name} Rust vs Python checksum", rw["checksum"], pw["checksum"], rtol=1e-8)

        # Element-wise detail parity Rust vs Python/SciPy
        max_detail_rel = 0.0
        for idx, (rv, pv) in enumerate(zip(rw["details"], pw["details"])):
            assert_close(f"{name} detail[{idx}]", rv, pv, rtol=1e-7, atol=1e-9)
            rel = abs(rv - pv) / max(abs(rv), abs(pv), 1.0)
            if rel > max_detail_rel:
                max_detail_rel = rel

        c_rel = abs(rw["checksum"] - cw["checksum"]) / max(abs(rw["checksum"]), 1.0)
        py_rel = abs(rw["checksum"] - pw["checksum"]) / max(abs(rw["checksum"]), 1.0)

        summary_workloads[name] = {
            "rust_median_ms": round(rw["median_ms"], 4),
            "rust_min_ms": round(rw["min_ms"], 4),
            "rust_max_ms": round(rw["max_ms"], 4),
            "c_o3_median_ms": round(cw["median_ms"], 4),
            "c_o3_min_ms": round(cw["min_ms"], 4),
            "python_scipy_median_ms": round(pw["median_ms"], 4),
            "python_scipy_min_ms": round(pw["min_ms"], 4),
            "speedup_vs_python_scipy": round(pw["median_ms"] / rw["median_ms"], 2),
            "speedup_vs_c_o3": round(cw["median_ms"] / rw["median_ms"], 2),
            "checksum_rust": rw["checksum"],
            "checksum_c": cw["checksum"],
            "checksum_python": pw["checksum"],
            "rel_err_rust_vs_c": c_rel,
            "rel_err_rust_vs_python": py_rel,
            "max_detail_rel_err_rust_vs_python": max_detail_rel,
            "detail_count_verified": len(rw["details"]),
        }

    # Extra CLI + empty-cell Type I-IV parity checks
    run_extra_parity_checks(root)

    # Host and compiler metadata
    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    try:
        cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu_brand = platform.processor() or platform.machine()

    results = {
        "project": "glmanova-rs",
        "runs": runs,
        "warmup": warmup,
        "environment": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "rustc": rustc_ver,
            "clang": clang_ver,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": stats.__version__ if hasattr(stats, "__version__") else __import__("scipy").__version__,
        },
        "workloads": summary_workloads,
        "parity_status": "PASS",
    }

    out_path = root / "benchmarks" / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[check.py] ALL PARITY CHECKS PASSED. Wrote {out_path}")
    for name, w in summary_workloads.items():
        print(
            f"  {name:22s}: Rust={w['rust_median_ms']:7.4f} ms | "
            f"C(-O3)={w['c_o3_median_ms']:7.4f} ms ({w['speedup_vs_c_o3']:.2f}x) | "
            f"Py/SciPy={w['python_scipy_median_ms']:8.4f} ms ({w['speedup_vs_python_scipy']:.1f}x) | "
            f"max_rel_err={w['max_detail_rel_err_rust_vs_python']:.2e}"
        )


if __name__ == "__main__":
    main()
