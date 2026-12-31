//! Dedicated in-process Rust benchmark & parity runner for `glmanova-rs`.
//! Times pure kernel execution over multiple runs after warmup (zero process-spawn overhead)
//! and prints exact numerical checksums for cross-implementation verification against
//! Clang `-O3` (`benchmarks/reference.c`) and Python/NumPy/SciPy (`benchmarks/check.py`).

use std::env;
use std::hint::black_box;
use std::time::Instant;

use glmanova_core::{
    levene_test, posthoc_groups, repeated_measures_anova, DesignLayout, FactorSpec,
    FactorialDataset, FittedGlm, LeveneCenter, PostHocMethod, SsType, WithinFactorSpec,
};

/// Deterministic SplitMix64 PRNG — bit-for-bit identical in Rust, C, and Python.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Deterministic Irwin-Hall centered approximate Gaussian in [-6, 6] (mean 0, var 1)
    /// — avoids transcendentals/Box-Muller platform drift so Rust/C/Python generate bit-identical inputs.
    #[inline]
    fn next_norm(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..12 {
            s += self.next_f64();
        }
        s - 6.0
    }
}

/// Workload 1: Unbalanced 3-Way Factorial ANCOVA (N = 12,000, 3x4x2 factors + 2 covariates)
/// Computes Type I, II, III SS + Levene + Brown-Forsythe + EMMEANS + Tukey HSD + Games-Howell.
fn generate_ancova_workload() -> FactorialDataset {
    let n = 12_000usize;
    let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
    let factors = vec![
        FactorSpec::new("A", 3).unwrap(),
        FactorSpec::new("B", 4).unwrap(),
        FactorSpec::new("C", 2).unwrap(),
    ];
    let mut codes = Vec::with_capacity(n * 3);
    let mut covs = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);

    for _ in 0..n {
        // Deliberately unbalanced factor probabilities
        let u_a = rng.next_f64();
        let a = if u_a < 0.22 {
            0
        } else if u_a < 0.57 {
            1
        } else {
            2
        };
        let u_b = rng.next_f64();
        let b = if u_b < 0.15 {
            0
        } else if u_b < 0.42 {
            1
        } else if u_b < 0.74 {
            2
        } else {
            3
        };
        let c = if rng.next_f64() < 0.41 { 0 } else { 1 };

        let x1 = rng.next_norm();
        let x2 = 0.4 * x1 + 0.9 * rng.next_norm();
        let noise = (1.0 + 0.15 * b as f64) * rng.next_norm();

        let val = 50.0
            + 2.3 * a as f64
            - 1.4 * b as f64
            + 1.8 * c as f64
            + 0.75 * (a * b) as f64
            - 0.6 * (a * c) as f64
            + 0.45 * (b * c) as f64
            + 0.35 * (a * b * c) as f64
            + 1.9 * x1
            - 1.1 * x2
            + noise;

        codes.push(a);
        codes.push(b);
        codes.push(c);
        covs.push(x1);
        covs.push(x2);
        y.push(val);
    }

    FactorialDataset::new(
        n,
        factors,
        codes,
        vec!["X1".into(), "X2".into()],
        covs,
        vec!["Y".into()],
        y,
    )
    .unwrap()
}

fn run_ancova_kernel(data: &FactorialDataset, layout: &DesignLayout) -> (f64, Vec<f64>) {
    let glm = FittedGlm::fit(data, layout.clone()).unwrap();
    let t1 = glm.anova_table(0, SsType::TypeI).unwrap();
    let t2 = glm.anova_table(0, SsType::TypeII).unwrap();
    let t3 = glm.anova_table(0, SsType::TypeIII).unwrap();

    // Cell indices for Levene / Brown-Forsythe
    let mut cell_ids = Vec::with_capacity(data.n_obs);
    for i in 0..data.n_obs {
        let f = data.obs_factors(i);
        cell_ids.push((f[0] * 4 + f[1]) * 2 + f[2]);
    }
    let lev = levene_test(&cell_ids, &data.responses, LeveneCenter::Mean).unwrap();
    let bf = levene_test(&cell_ids, &data.responses, LeveneCenter::Median).unwrap();

    let emm_b = glm.emmeans(0, &[1], None, 0.05).unwrap();
    let b_codes: Vec<usize> = (0..data.n_obs).map(|i| data.obs_factors(i)[1]).collect();
    let gh = posthoc_groups(&b_codes, &data.responses, None, PostHocMethod::GamesHowell, 0.05)
        .unwrap();

    let mut details = Vec::new();
    for r in &t1.rows {
        details.push(r.ss);
    }
    for r in &t2.rows {
        details.push(r.ss);
    }
    for r in &t3.rows {
        details.push(r.ss);
    }
    details.push(t3.error_ss);
    details.push(lev.f_value);
    details.push(bf.f_value);
    for e in &emm_b.entries {
        details.push(e.mean);
    }
    for c in &gh.contrasts {
        details.push(c.statistic);
    }

    let checksum = t3.error_ss
        + t3.rows.iter().skip(1).map(|r| r.ss).sum::<f64>()
        + t1.rows.iter().skip(1).map(|r| r.ss).sum::<f64>()
        + t2.rows.iter().skip(1).map(|r| r.ss).sum::<f64>()
        + lev.f_value
        + bf.f_value
        + emm_b.entries.iter().map(|e| e.mean).sum::<f64>()
        + gh.contrasts.iter().map(|c| c.statistic).sum::<f64>();
    (checksum, details)
}

/// Workload 2: Unbalanced 2-Way MANOVA (N = 10,000, 3x4 factors, p = 8 DVs) + Box's M.
fn generate_manova_workload() -> FactorialDataset {
    let n = 10_000usize;
    let p = 8usize;
    let mut rng = SplitMix64::new(0x0BAD_F00D_CAFE_BABE);
    let factors = vec![
        FactorSpec::new("A", 3).unwrap(),
        FactorSpec::new("B", 4).unwrap(),
    ];
    let mut codes = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n * p);
    let mut z = [0.0_f64; 8];

    for _ in 0..n {
        let u_a = rng.next_f64();
        let a = if u_a < 0.25 {
            0
        } else if u_a < 0.62 {
            1
        } else {
            2
        };
        let u_b = rng.next_f64();
        let b = if u_b < 0.18 {
            0
        } else if u_b < 0.46 {
            1
        } else if u_b < 0.77 {
            2
        } else {
            3
        };
        codes.push(a);
        codes.push(b);

        for k in 0..p {
            z[k] = rng.next_norm();
        }
        let shared = rng.next_norm();
        for k in 0..p {
            let kf = (k + 1) as f64;
            let mean = 10.0 * kf
                + (0.4 * kf) * a as f64
                - (0.3 * (9 - k) as f64) * b as f64
                + (0.15 * kf) * (a * b) as f64;
            let corr = 0.35 * shared + 0.2 * z[(k + 1) % p] + z[k];
            y.push(mean + corr);
        }
    }

    let dv_names = (0..p).map(|k| format!("Y{k}")).collect();
    FactorialDataset::new(n, factors, codes, vec![], vec![], dv_names, y).unwrap()
}

fn run_manova_kernel(data: &FactorialDataset, layout: &DesignLayout) -> (f64, Vec<f64>) {
    let (_glm, man, bm) =
        FittedGlm::fit_manova_with_box_m(data, layout.clone(), SsType::TypeIII).unwrap();

    let mut details = Vec::new();
    let mut checksum = bm.box_m;
    for e in man.effects.iter().skip(1) {
        details.push(e.pillai.value);
        details.push(e.wilks.value);
        details.push(e.hotelling_lawley.value);
        details.push(e.roy.value);
        details.push(e.wilks.f_value);
        checksum += e.pillai.value
            + e.wilks.value
            + e.hotelling_lawley.value
            + e.roy.value
            + e.wilks.f_value;
    }
    details.push(bm.box_m);
    details.push(bm.f_value);
    (checksum, details)
}

/// Workload 3: Mixed Split-Plot Repeated-Measures ANOVA (N = 4,000 subjects, 2x3 between x 6 within).
fn generate_rm_workload() -> FactorialDataset {
    let n = 4_000usize;
    let k = 6usize;
    let mut rng = SplitMix64::new(0xFEED_FACE_DEAD_BEEF);
    let factors = vec![
        FactorSpec::new("Group", 2).unwrap(),
        FactorSpec::new("Site", 3).unwrap(),
    ];
    let mut codes = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n * k);

    for _ in 0..n {
        let g = if rng.next_f64() < 0.44 { 0 } else { 1 };
        let u_s = rng.next_f64();
        let s = if u_s < 0.28 {
            0
        } else if u_s < 0.65 {
            1
        } else {
            2
        };
        codes.push(g);
        codes.push(s);

        let subj_int = 2.0 * rng.next_norm();
        let subj_slope = 0.45 * rng.next_norm();
        let mut ar = 0.0;
        for t in 0..k {
            let tf = t as f64;
            ar = 0.55 * ar + rng.next_norm();
            let val = 25.0
                + subj_int
                + subj_slope * tf
                + 1.6 * g as f64
                - 0.9 * s as f64
                + (0.9 + 0.5 * g as f64) * tf
                + 0.2 * (s as f64) * tf
                + (1.0 + 0.12 * tf) * ar;
            y.push(val);
        }
    }
    let dv_names = (0..k).map(|t| format!("T{t}")).collect();
    FactorialDataset::new(n, factors, codes, vec![], vec![], dv_names, y).unwrap()
}

fn run_rm_kernel(
    data: &FactorialDataset,
    layout: &DesignLayout,
    within: &[WithinFactorSpec],
) -> (f64, Vec<f64>) {
    let rm = repeated_measures_anova(data, layout.clone(), within, SsType::TypeIII).unwrap();

    let sph = &rm.sphericity[0];
    let mut details = vec![
        sph.mauchly_w,
        sph.approx_chi2,
        sph.greenhouse_geisser,
        sph.huynh_feldt,
        sph.lower_bound,
        rm.between_error_ss,
    ];
    let mut checksum = sph.mauchly_w + sph.greenhouse_geisser + sph.huynh_feldt + rm.between_error_ss;
    for b in rm.between_effects.iter().skip(1) {
        details.push(b.ss);
        checksum += b.ss;
    }
    for w in &rm.within_effects {
        details.push(w.ss_effect);
        details.push(w.greenhouse_geisser.p_value);
        checksum += w.ss_effect + w.sphericity_assumed.f_value;
    }
    (checksum, details)
}

fn bench_workload<F: FnMut() -> (f64, Vec<f64>)>(
    warmup: usize,
    runs: usize,
    mut f: F,
) -> (f64, f64, f64, f64, Vec<f64>) {
    let mut last = (0.0, vec![]);
    for _ in 0..warmup {
        last = black_box(f());
    }
    let mut times_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        last = black_box(f());
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median = times_ms[runs / 2];
    let min = times_ms[0];
    let max = times_ms[runs - 1];
    (median, min, max, last.0, last.1)
}

mod empirical;
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).is_some_and(|a| a == "--empirical") {
        return empirical::run(&args[2..]);
    }
    let mut runs = 15usize;
    let mut warmup = 3usize;
    for i in 1..args.len() {
        if args[i] == "--runs" && i + 1 < args.len() {
            runs = args[i + 1].parse().unwrap_or(15);
        } else if args[i] == "--warmup" && i + 1 < args.len() {
            warmup = args[i + 1].parse().unwrap_or(3);
        }
    }

    let ancova_data = generate_ancova_workload();
    let ancova_layout = DesignLayout::full_factorial(
        ancova_data.factors.clone(),
        ancova_data.covariate_names.clone(),
        true,
    )
    .unwrap();
    let manova_data = generate_manova_workload();
    let manova_layout = DesignLayout::full_factorial(manova_data.factors.clone(), vec![], true).unwrap();
    let rm_data = generate_rm_workload();
    let rm_layout = DesignLayout::full_factorial(rm_data.factors.clone(), vec![], true).unwrap();
    let rm_within = vec![WithinFactorSpec::new("Time", 6).unwrap()];

    let (a_med, a_min, a_max, a_chk, a_det) =
        bench_workload(warmup, runs, || run_ancova_kernel(&ancova_data, &ancova_layout));
    let (m_med, m_min, m_max, m_chk, m_det) =
        bench_workload(warmup, runs, || run_manova_kernel(&manova_data, &manova_layout));
    let (r_med, r_min, r_max, r_chk, r_det) =
        bench_workload(warmup, runs, || run_rm_kernel(&rm_data, &rm_layout, &rm_within));

    let fmt_vec = |v: &[f64]| -> String {
        let items: Vec<String> = v.iter().map(|x| format!("{x:.12}")).collect();
        format!("[{}]", items.join(", "))
    };

    println!("{{");
    println!("  \"runs\": {runs},");
    println!("  \"warmup\": {warmup},");
    println!("  \"workloads\": {{");
    println!(
        "    \"factorial_ancova\": {{\"median_ms\": {a_med:.6}, \"min_ms\": {a_min:.6}, \"max_ms\": {a_max:.6}, \"checksum\": {a_chk:.12}, \"details\": {}}},",
        fmt_vec(&a_det)
    );
    println!(
        "    \"manova_multivariate\": {{\"median_ms\": {m_med:.6}, \"min_ms\": {m_min:.6}, \"max_ms\": {m_max:.6}, \"checksum\": {m_chk:.12}, \"details\": {}}},",
        fmt_vec(&m_det)
    );
    println!(
        "    \"mixed_rm_anova\": {{\"median_ms\": {r_med:.6}, \"min_ms\": {r_min:.6}, \"max_ms\": {r_max:.6}, \"checksum\": {r_chk:.12}, \"details\": {}}}",
        fmt_vec(&r_det)
    );
    println!("  }}");
    println!("}}");
}
