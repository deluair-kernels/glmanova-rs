use glmanova_core::special::{
    chi2_sf, dunnett_cdf, dunnett_sf, f_quantile, f_sf, normal_cdf, normal_quantile,
    studentized_range_cdf, studentized_range_quantile, t_quantile, t_sf_two_sided,
};
use glmanova_core::{
    box_m_test, levene_test, posthoc_groups, repeated_measures_anova, DesignLayout, FactorSpec,
    FactorialDataset, FittedGlm, LeveneCenter, PostHocMethod, SsType, WithinFactorSpec,
};

fn approx_eq(a: f64, b: f64, tol: f64) {
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!(
        diff <= tol * scale,
        "approx_eq failed: {a:.12} vs {b:.12} (diff={diff:.3e}, tol={tol:.3e})"
    );
}

#[test]
fn test_special_functions_exact() {
    // Normal
    approx_eq(normal_cdf(0.0), 0.5, 1e-14);
    approx_eq(normal_cdf(1.959963984540054), 0.975, 1e-12);
    approx_eq(normal_quantile(0.975), 1.959963984540054, 1e-12);

    // F distribution: F(2, 20) at 3.492828476735632 => p = 0.05
    approx_eq(f_sf(3.492828476735632, 2.0, 20.0), 0.05, 1e-10);
    approx_eq(f_quantile(0.95, 2.0, 20.0), 3.492828476735632, 1e-10);

    // Student-t: t(10) at 2.2281388519649385 => two-sided p = 0.05
    approx_eq(t_sf_two_sided(2.2281388519649385, 10.0), 0.05, 1e-10);
    approx_eq(t_quantile(0.975, 10.0), 2.2281388519649385, 1e-10);

    // Chi-square: chi2(5) at 11.070497693516351 => p = 0.05
    approx_eq(chi2_sf(11.070497693516351, 5.0), 0.05, 1e-10);

    // Studentized range Q(k=4, df=20): known 95% quantile = 3.95829349...
    let q95 = studentized_range_quantile(0.95, 4, 20.0);
    approx_eq(q95, 3.95829349, 1e-5);
    approx_eq(studentized_range_cdf(q95, 4, 20.0), 0.95, 1e-9);

    // Studentized range with k=2 equals sqrt(2) * |t(df)|!
    let t975 = t_quantile(0.975, 15.0);
    approx_eq(
        studentized_range_cdf(t975 * 2.0_f64.sqrt(), 2, 15.0),
        0.95,
        1e-9,
    );

    // Dunnett with m=1 equals two-sided Student-t!
    approx_eq(dunnett_sf(t975, &[0.5], 15.0, true), 0.05, 1e-9);
    // Dunnett with m=3 equal n (rho=0.5, df=20): known 95% two-sided crit ~ 2.540
    let c_dun = dunnett_cdf(2.540, &[0.5, 0.5, 0.5], 20.0, true);
    assert!((c_dun - 0.95).abs() < 0.002, "dunnett cdf={c_dun}");
}

#[test]
fn test_balanced_2way_all_ss_types_identical() {
    // Balanced 2x3 design, 3 obs per cell (N = 18)
    let factors = vec![
        FactorSpec::new("A", 2).unwrap(),
        FactorSpec::new("B", 3).unwrap(),
    ];
    let mut codes = Vec::new();
    let y = vec![
        10.0, 12.0, 11.0, // A0 B0
        14.0, 15.0, 16.0, // A0 B1
        19.0, 18.0, 20.0, // A0 B2
        13.0, 15.0, 14.0, // A1 B0
        22.0, 21.0, 23.0, // A1 B1
        25.0, 27.0, 26.0, // A1 B2
    ];
    for a in 0..2 {
        for b in 0..3 {
            for _ in 0..3 {
                codes.push(a);
                codes.push(b);
            }
        }
    }
    let data = FactorialDataset::new(18, factors.clone(), codes, vec![], vec![], vec!["Y".into()], y).unwrap();
    let layout = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let glm = FittedGlm::fit(&data, layout).unwrap();

    let t1 = glm.anova_table(0, SsType::TypeI).unwrap();
    let t2 = glm.anova_table(0, SsType::TypeII).unwrap();
    let t3 = glm.anova_table(0, SsType::TypeIII).unwrap();
    let t4 = glm.anova_table(0, SsType::TypeIV).unwrap();

    for i in 0..t1.rows.len() {
        approx_eq(t1.rows[i].ss, t2.rows[i].ss, 1e-11);
        approx_eq(t1.rows[i].ss, t3.rows[i].ss, 1e-11);
        approx_eq(t1.rows[i].ss, t4.rows[i].ss, 1e-11);
        assert_eq!(t1.rows[i].df, t3.rows[i].df);
    }

    // Type I non-intercept SS must sum exactly to Corrected Model SS
    let sum_t1: f64 = t1.rows.iter().skip(1).map(|r| r.ss).sum();
    approx_eq(sum_t1, t1.corrected_model_ss, 1e-11);
    approx_eq(t1.corrected_model_ss + t1.error_ss, t1.corrected_total_ss, 1e-11);
    assert_eq!(t1.error_df, 12);
}

#[test]
fn test_unbalanced_2way_exact_type_iii_vs_analytical_cell_means() {
    // Unbalanced 2x2 design where Type III SS has an exact closed-form analytical formula:
    // For 2x2 with cell means m_ij and counts n_ij:
    //   c_A = (m_00 + m_01)/2 - (m_10 + m_11)/2
    //   var(c_A) / MSE = 0.25 * (1/n_00 + 1/n_01 + 1/n_10 + 1/n_11)
    //   SS_III(A) = c_A^2 / [0.25 * (1/n_00 + 1/n_01 + 1/n_10 + 1/n_11)]
    let cell_y: [[Vec<f64>; 2]; 2] = [
        [vec![10.0, 12.0], vec![20.0, 22.0, 21.0, 25.0]],
        [vec![15.0, 17.0, 19.0], vec![35.0, 38.0, 34.0, 37.0, 36.0]],
    ];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    let mut m = [[0.0; 2]; 2];
    let mut n_ij = [[0.0; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            n_ij[a][b] = cell_y[a][b].len() as f64;
            m[a][b] = cell_y[a][b].iter().sum::<f64>() / n_ij[a][b];
            for &v in &cell_y[a][b] {
                codes.push(a);
                codes.push(b);
                y.push(v);
            }
        }
    }

    let factors = vec![
        FactorSpec::new("A", 2).unwrap(),
        FactorSpec::new("B", 2).unwrap(),
    ];
    let data =
        FactorialDataset::new(y.len(), factors.clone(), codes, vec![], vec![], vec!["Y".into()], y)
            .unwrap();
    let layout = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let glm = FittedGlm::fit(&data, layout).unwrap();

    let t3 = glm.anova_table(0, SsType::TypeIII).unwrap();
    let t4 = glm.anova_table(0, SsType::TypeIV).unwrap();
    let t1 = glm.anova_table(0, SsType::TypeI).unwrap();

    let harmonic_denom = 0.25
        * (1.0 / n_ij[0][0] + 1.0 / n_ij[0][1] + 1.0 / n_ij[1][0] + 1.0 / n_ij[1][1]);
    let c_a = 0.5 * (m[0][0] + m[0][1]) - 0.5 * (m[1][0] + m[1][1]);
    let c_b = 0.5 * (m[0][0] + m[1][0]) - 0.5 * (m[0][1] + m[1][1]);
    let c_ab = (m[0][0] - m[0][1]) - (m[1][0] - m[1][1]);

    let expected_ss_a = (c_a * c_a) / harmonic_denom;
    let expected_ss_b = (c_b * c_b) / harmonic_denom;
    let expected_ss_ab = (c_ab * c_ab) / (4.0 * harmonic_denom);

    approx_eq(t3.rows[1].ss, expected_ss_a, 1e-11);
    approx_eq(t3.rows[2].ss, expected_ss_b, 1e-11);
    approx_eq(t3.rows[3].ss, expected_ss_ab, 1e-11);

    // No empty cells => Type IV == Type III identically
    for i in 0..t3.rows.len() {
        approx_eq(t3.rows[i].ss, t4.rows[i].ss, 1e-11);
    }

    // Type I must differ from Type III for unbalanced design, and sum to Corrected Model SS
    assert!((t1.rows[1].ss - t3.rows[1].ss).abs() > 1e-3);
    let sum_t1: f64 = t1.rows.iter().skip(1).map(|r| r.ss).sum();
    approx_eq(sum_t1, t1.corrected_model_ss, 1e-11);
}

#[test]
fn test_empty_cell_2x3_type_iii_vs_type_iv_analytical() {
    // Classic Milliken & Johnson / SAS / SPSS 2x3 design with empty cell (A=1, B=2).
    // Present cells: (0,0), (0,1), (0,2), (1,0), (1,1).
    let cells: [(usize, usize, Vec<f64>); 5] = [
        (0, 0, vec![10.0, 12.0]),
        (0, 1, vec![20.0, 22.0, 24.0]),
        (0, 2, vec![35.0, 39.0]),
        (1, 0, vec![16.0, 18.0, 17.0]),
        (1, 1, vec![28.0, 30.0]),
    ];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for (a, b, vals) in &cells {
        for &v in vals {
            codes.push(*a);
            codes.push(*b);
            y.push(v);
        }
    }
    let m00 = 11.0;
    let m01 = 22.0;
    let m02 = 37.0;
    let m10 = 17.0;
    let m11 = 29.0;
    let (n00, n01, n02, n10, n11) = (2.0, 3.0, 2.0, 3.0, 2.0);

    let factors = vec![
        FactorSpec::new("A", 2).unwrap(),
        FactorSpec::new("B", 3).unwrap(),
    ];
    let data =
        FactorialDataset::new(y.len(), factors.clone(), codes, vec![], vec![], vec!["Y".into()], y)
            .unwrap();
    let layout = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let glm = FittedGlm::fit(&data, layout).unwrap();

    // Rank must be 5 (5 present cells), error_df = 12 - 5 = 7
    assert_eq!(glm.model_rank, 5);
    assert_eq!(glm.error_df, 7);

    let t3 = glm.anova_table(0, SsType::TypeIII).unwrap();
    let t4 = glm.anova_table(0, SsType::TypeIV).unwrap();

    // For A: both Type III and Type IV test (m00 + m01)/2 - (m10 + m11)/2 = 0 (df = 1)
    let c_a = 0.5 * (m00 + m01) - 0.5 * (m10 + m11);
    let expected_ss_a = (c_a * c_a) / (0.25 * (1.0 / n00 + 1.0 / n01 + 1.0 / n10 + 1.0 / n11));
    assert_eq!(t3.rows[1].df, 1);
    assert_eq!(t4.rows[1].df, 1);
    approx_eq(t3.rows[1].ss, expected_ss_a, 1e-10);
    approx_eq(t4.rows[1].ss, expected_ss_a, 1e-10);

    // For A:B: only 1 interaction df survives: (m00 - m01) - (m10 - m11) = 0
    let c_ab = (m00 - m01) - (m10 - m11);
    let expected_ss_ab = (c_ab * c_ab) / (1.0 / n00 + 1.0 / n01 + 1.0 / n10 + 1.0 / n11);
    assert_eq!(t3.rows[3].df, 1);
    assert_eq!(t4.rows[3].df, 1);
    approx_eq(t3.rows[3].ss, expected_ss_ab, 1e-10);
    approx_eq(t4.rows[3].ss, expected_ss_ab, 1e-10);

    // For B (df = 2): Type IV tests mu00 = mu01 = mu02 within A=0 (non-empty full row),
    // which differs cleanly from Type III orthogonalized contrasts!
    assert_eq!(t3.rows[2].df, 2);
    assert_eq!(t4.rows[2].df, 2);
    // Exact Type IV SS for B = one-way SS among cells (0,0), (0,1), (0,2):
    let w_sum = n00 + n01 + n02;
    let bar0 = (n00 * m00 + n01 * m01 + n02 * m02) / w_sum;
    let expected_t4_b =
        n00 * (m00 - bar0).powi(2) + n01 * (m01 - bar0).powi(2) + n02 * (m02 - bar0).powi(2);
    approx_eq(t4.rows[2].ss, expected_t4_b, 1e-10);

    // EMMEANS for A: A=0 is estimable (all 3 B levels observed), A=1 is NOT estimable (B=2 missing)!
    let emm_a = glm.emmeans(0, &[0], None, 0.05).unwrap();
    assert!(emm_a.entries[0].estimable);
    assert!(!emm_a.entries[1].estimable);
    approx_eq(emm_a.entries[0].mean, (m00 + m01 + m02) / 3.0, 1e-10);
}

#[test]
fn test_manova_and_box_m() {
    // 3 groups, 3 dependent variables, N = 30
    let factors = vec![FactorSpec::new("Group", 3).unwrap()];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for g in 0..3 {
        for i in 0..10 {
            codes.push(g);
            let fi = i as f64;
            let fg = g as f64;
            y.push(10.0 + 3.0 * fg + (fi - 4.5) * 0.6 + ((i * 7 + g * 3) % 5) as f64 * 0.25);
            y.push(20.0 - 2.0 * fg + (fi - 4.5) * 0.4 + ((i * 11 + g * 5) % 7) as f64 * 0.2);
            y.push(5.0 + 1.5 * fg * fg + (fi - 4.5) * 0.5 + ((i * 13 + g) % 6) as f64 * 0.3);
        }
    }
    let data = FactorialDataset::new(
        30,
        factors.clone(),
        codes.clone(),
        vec![],
        vec![],
        vec!["Y1".into(), "Y2".into(), "Y3".into()],
        y.clone(),
    )
    .unwrap();
    let layout = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let glm = FittedGlm::fit(&data, layout).unwrap();
    let manova = glm.manova(SsType::TypeIII).unwrap();

    let grp = &manova.effects[1];
    assert_eq!(grp.hypothesis_df, 2);
    assert_eq!(grp.error_df, 27);
    assert_eq!(grp.eigenvalues.len(), 2);
    // Exact identities between eigenvalues and criteria
    let lam1 = grp.eigenvalues[0];
    let lam2 = grp.eigenvalues[1];
    approx_eq(grp.pillai.value, lam1 / (1.0 + lam1) + lam2 / (1.0 + lam2), 1e-12);
    approx_eq(grp.wilks.value, 1.0 / ((1.0 + lam1) * (1.0 + lam2)), 1e-12);
    approx_eq(grp.hotelling_lawley.value, lam1 + lam2, 1e-12);
    approx_eq(grp.roy.value, lam1, 1e-12);
    assert!(grp.wilks.is_exact_f);
    assert!(grp.wilks.p_value < 1e-6);

    let bm = box_m_test(&codes, &y, 3).unwrap();
    assert_eq!(bm.n_groups, 3);
    assert_eq!(bm.n_dvs, 3);
    assert!(bm.box_m >= 0.0);
    assert!(bm.p_value >= 0.0 && bm.p_value <= 1.0);
}

#[test]
fn test_repeated_measures_sphericity_and_mixed_split_plot() {
    // Mixed split-plot: 2 between groups (n=12 each, N=24) x 4 within-subjects timepoints
    let factors = vec![FactorSpec::new("Treatment", 2).unwrap()];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for g in 0..2 {
        for s in 0..12 {
            codes.push(g);
            let subj_eff = (s as f64 - 5.5) * 1.3;
            let slope = if g == 0 { 0.8 } else { 2.4 };
            for t in 0..4 {
                let noise = (((s * 17 + t * 31 + g * 13) % 11) as f64 - 5.0) * 0.22
                    + if t == 3 { (s as f64 - 5.5) * 0.9 } else { 0.0 };
                y.push(10.0 + subj_eff + slope * (t as f64) + noise);
            }
        }
    }
    let data = FactorialDataset::new(
        24,
        factors.clone(),
        codes,
        vec![],
        vec![],
        vec!["T0".into(), "T1".into(), "T2".into(), "T3".into()],
        y,
    )
    .unwrap();
    let between_layout = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let within = vec![WithinFactorSpec::new("Time", 4).unwrap()];
    let rm = repeated_measures_anova(&data, between_layout, &within, SsType::TypeIII).unwrap();

    assert_eq!(rm.n_subjects, 24);
    assert_eq!(rm.n_measures, 4);
    assert_eq!(rm.between_error_df, 22);
    assert_eq!(rm.sphericity.len(), 1);

    let sph = &rm.sphericity[0];
    assert_eq!(sph.contrast_df, 3);
    assert_eq!(sph.mauchly_df, 5);
    assert!(sph.mauchly_w > 0.0 && sph.mauchly_w <= 1.0);
    // Ordering invariant: lower_bound <= GG <= HF <= 1.0
    approx_eq(sph.lower_bound, 1.0 / 3.0, 1e-12);
    assert!(sph.lower_bound <= sph.greenhouse_geisser + 1e-12);
    assert!(sph.greenhouse_geisser <= sph.huynh_feldt + 1e-12);
    assert!(sph.huynh_feldt <= 1.0 + 1e-12);

    // Within effects: Time and Time:Treatment
    assert_eq!(rm.within_effects.len(), 2);
    let time_eff = &rm.within_effects[0];
    let inter_eff = &rm.within_effects[1];
    assert_eq!(time_eff.source, "Time");
    assert_eq!(inter_eff.source, "Time:Treatment");
    approx_eq(sph.greenhouse_geisser, 0.42404008, 1e-5);
    approx_eq(inter_eff.sphericity_assumed.f_value, 7.6558, 1e-3);
    approx_eq(inter_eff.greenhouse_geisser.p_value, 6.356970e-3, 1e-3);
    assert!(time_eff.greenhouse_geisser.p_value < 1e-5);
    assert!(inter_eff.greenhouse_geisser.p_value < 0.01);
    // Monotonicity of p-values as df shrinks: p_sph <= p_HF <= p_GG <= p_LB
    assert!(time_eff.sphericity_assumed.p_value <= time_eff.huynh_feldt.p_value + 1e-12);
    assert!(time_eff.huynh_feldt.p_value <= time_eff.greenhouse_geisser.p_value + 1e-12);
    assert!(time_eff.greenhouse_geisser.p_value <= time_eff.lower_bound.p_value + 1e-12);
}

#[test]
fn test_levene_and_all_six_posthoc_methods() {
    let groups = vec![
        0, 0, 0, 0, 0, 0, // n0 = 6
        1, 1, 1, 1, 1, 1, 1, 1, // n1 = 8
        2, 2, 2, 2, 2, 2, 2, // n2 = 7
        3, 3, 3, 3, 3, // n3 = 5
    ];
    let y = vec![
        10.1, 10.5, 9.8, 10.3, 9.9, 10.4,
        12.0, 12.6, 11.4, 12.2, 11.9, 12.8, 11.5, 12.4,
        15.0, 16.5, 13.8, 15.9, 14.2, 16.1, 15.5,
        11.0, 13.5, 9.0, 14.2, 10.8,
    ];

    let lev = levene_test(&groups, &y, LeveneCenter::Mean).unwrap();
    let bf = levene_test(&groups, &y, LeveneCenter::Median).unwrap();
    assert_eq!(lev.df1, 3.0);
    assert_eq!(lev.df2, 22.0);
    assert!(lev.f_value > 1.0);
    assert!(bf.adjusted_df2 > 0.0 && bf.adjusted_df2 <= bf.df2 + 1e-9);

    let tukey = posthoc_groups(&groups, &y, None, PostHocMethod::TukeyHsd, 0.05).unwrap();
    let gh = posthoc_groups(&groups, &y, None, PostHocMethod::GamesHowell, 0.05).unwrap();
    let bonf = posthoc_groups(&groups, &y, None, PostHocMethod::Bonferroni, 0.05).unwrap();
    let sidak = posthoc_groups(&groups, &y, None, PostHocMethod::Sidak, 0.05).unwrap();
    let scheffe = posthoc_groups(&groups, &y, None, PostHocMethod::Scheffe, 0.05).unwrap();
    let dunnett = posthoc_groups(
        &groups,
        &y,
        None,
        PostHocMethod::Dunnett {
            control_index: 0,
            two_sided: true,
        },
        0.05,
    )
    .unwrap();

    assert_eq!(tukey.contrasts.len(), 6);
    assert_eq!(gh.contrasts.len(), 6);
    assert_eq!(dunnett.contrasts.len(), 3);

    // Mathematical p-value ordering invariants for every pairwise contrast:
    // Sidak <= Bonferroni, Tukey <= Scheffe
    for idx in 0..6 {
        assert!(
            sidak.contrasts[idx].p_value <= bonf.contrasts[idx].p_value + 1e-12,
            "Sidak p > Bonferroni p at idx {idx}"
        );
        assert!(
            tukey.contrasts[idx].p_value <= scheffe.contrasts[idx].p_value + 1e-12,
            "Tukey p > Scheffe p at idx {idx}"
        );
        // Games-Howell Welch df must be strictly positive and finite
        assert!(gh.contrasts[idx].df > 2.0 && gh.contrasts[idx].df.is_finite());
    }
}

#[test]
fn test_ancova_emmeans_posthoc_and_fused_manova() {
    // 2x3 unbalanced ANCOVA with continuous covariate X1 -> test Type I/II/III, EMMEANS, all 5 EMMEANS post-hoc methods
    let factors = vec![
        FactorSpec::new("Drug", 3).unwrap(),
        FactorSpec::new("Sex", 2).unwrap(),
    ];
    let mut codes = Vec::new();
    let mut covs = Vec::new();
    let mut y = Vec::new();
    let mut y2 = Vec::new();
    let counts = [[5, 7], [6, 4], [8, 6]];
    for d in 0..3 {
        for s in 0..2 {
            for k in 0..counts[d][s] {
                codes.push(d);
                codes.push(s);
                let x = (k as f64) * 1.1 - 2.0 + 0.4 * (d as f64);
                covs.push(x);
                let n1 = (((d * 17 + s * 11 + k * 7) % 9) as f64 - 4.0) * 0.25;
                let n2 = (((d * 13 + s * 23 + k * 5) % 7) as f64 - 3.0) * 0.30;
                y.push(15.0 + 2.5 * (d as f64) - 1.2 * (s as f64) + 1.8 * x + n1);
                y2.push(30.0 - 1.9 * (d as f64) + 0.9 * (s as f64) + 0.7 * x + n2);
            }
        }
    }
    let n = y.len();
    let mut resps = Vec::with_capacity(n * 2);
    for i in 0..n {
        resps.push(y[i]);
        resps.push(y2[i]);
    }
    let data = FactorialDataset::new(
        n,
        factors.clone(),
        codes.clone(),
        vec!["Age".into()],
        covs,
        vec!["Score1".into(), "Score2".into()],
        resps,
    )
    .unwrap();
    let layout = DesignLayout::full_factorial(factors.clone(), vec!["Age".into()], true).unwrap();
    let glm = FittedGlm::fit(&data, layout).unwrap();

    let t3 = glm.anova_table(0, SsType::TypeIII).unwrap();
    assert_eq!(t3.error_df, n - 7); // 6 cells + 1 covariate = rank 7
    assert!(t3.r_squared > 0.90);

    // EMMEANS for Drug evaluated at sample mean of Age
    let emm = glm.emmeans(0, &[0], None, 0.05).unwrap();
    assert_eq!(emm.entries.len(), 3);
    for e in &emm.entries {
        assert!(e.estimable);
        assert!(e.std_error > 0.0);
        assert!(e.ci_lower < e.mean && e.mean < e.ci_upper);
    }
    // Verify Drug_2 > Drug_1 > Drug_0 after covariate adjustment
    assert!(emm.entries[2].mean > emm.entries[1].mean);
    assert!(emm.entries[1].mean > emm.entries[0].mean);

    // Run all 5 EMMEANS post-hoc methods
    for method in [
        PostHocMethod::TukeyHsd,
        PostHocMethod::Bonferroni,
        PostHocMethod::Sidak,
        PostHocMethod::Scheffe,
        PostHocMethod::Dunnett {
            control_index: 0,
            two_sided: true,
        },
    ] {
        let ph = glm.posthoc_emmeans(0, &emm, method, 0.05).unwrap();
        assert!(!ph.contrasts.is_empty());
        for c in &ph.contrasts {
            assert!(c.p_value >= 0.0 && c.p_value <= 1.0);
        }
    }

    // Verify fused single-pass MANOVA + Box's M matches standalone fit + box_m_test identically
    let data_nocov = FactorialDataset::new(
        n,
        factors.clone(),
        codes,
        vec![],
        vec![],
        vec!["Score1".into(), "Score2".into()],
        data.responses.clone(),
    )
    .unwrap();
    let lay_nc = DesignLayout::full_factorial(factors, vec![], true).unwrap();
    let (_g_fused, man_fused, bm_fused) =
        FittedGlm::fit_manova_with_box_m(&data_nocov, lay_nc.clone(), SsType::TypeIII).unwrap();
    let g_sep = FittedGlm::fit(&data_nocov, lay_nc).unwrap();
    let man_sep = g_sep.manova(SsType::TypeIII).unwrap();
    let cell_ids: Vec<usize> = (0..n)
        .map(|i| g_sep.layout.cell_index(data_nocov.obs_factors(i)))
        .collect();
    let bm_sep = box_m_test(&cell_ids, &data_nocov.responses, 2).unwrap();

    approx_eq(bm_fused.box_m, bm_sep.box_m, 1e-12);
    approx_eq(bm_fused.f_value, bm_sep.f_value, 1e-12);
    for (ef, es) in man_fused.effects.iter().zip(man_sep.effects.iter()) {
        approx_eq(ef.wilks.value, es.wilks.value, 1e-12);
        approx_eq(ef.pillai.value, es.pillai.value, 1e-12);
    }
}

#[test]
fn test_two_way_crossed_within_subjects_rm_anova() {
    // Pure within-subjects 2 x 3 crossed design (Condition(2) x Time(3) = 6 measures, N = 16 subjects)
    let n = 16usize;
    let mut y = Vec::with_capacity(n * 6);
    for s in 0..n {
        let subj = (s as f64 - 7.5) * 1.4;
        for cond in 0..2 {
            for t in 0..3 {
                let noise = (((s * 19 + cond * 7 + t * 13) % 11) as f64 - 5.0) * 0.25;
                y.push(20.0 + subj + 3.0 * (cond as f64) + 1.5 * (t as f64) + 0.8 * (cond * t) as f64 + noise);
            }
        }
    }
    let data = FactorialDataset::new(
        n,
        vec![],
        vec![],
        vec![],
        vec![],
        vec!["C0T0".into(), "C0T1".into(), "C0T2".into(), "C1T0".into(), "C1T1".into(), "C1T2".into()],
        y,
    )
    .unwrap();
    let between_layout = DesignLayout::full_factorial(vec![], vec![], true).unwrap();
    let within = vec![
        WithinFactorSpec::new("Condition", 2).unwrap(),
        WithinFactorSpec::new("Time", 3).unwrap(),
    ];
    let rm = repeated_measures_anova(&data, between_layout, &within, SsType::TypeIII).unwrap();

    // 3 within-subjects effects: Condition (df=1), Time (df=2), Condition:Time (df=2)
    assert_eq!(rm.sphericity.len(), 3);
    assert_eq!(rm.within_effects.len(), 3);
    // Condition has contrast_df = 1 => trivial sphericity W = 1, GG = HF = LB = 1
    assert_eq!(rm.sphericity[0].within_effect, "Condition");
    assert_eq!(rm.sphericity[0].contrast_df, 1);
    approx_eq(rm.sphericity[0].greenhouse_geisser, 1.0, 1e-12);
    // Time and Condition:Time have contrast_df = 2 => mauchly_df = 2
    assert_eq!(rm.sphericity[1].within_effect, "Time");
    assert_eq!(rm.sphericity[1].mauchly_df, 2);
    assert_eq!(rm.sphericity[2].within_effect, "Condition:Time");
    assert_eq!(rm.sphericity[2].mauchly_df, 2);
    assert!(rm.within_effects[0].sphericity_assumed.p_value < 1e-6);
    assert!(rm.within_effects[1].greenhouse_geisser.p_value < 1e-5);
}
