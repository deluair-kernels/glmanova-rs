//! `glmanova` CLI: SPSS-parity Univariate Factorial ANOVA/ANCOVA, MANOVA,
//! Repeated-Measures ANOVA, Diagnostics, EMMEANS, and Post-Hoc Contrasts from CSV input.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::process;

use glmanova_core::{
    box_m_test, levene_test, posthoc_groups, repeated_measures_anova, DesignLayout, FactorSpec,
    FactorialDataset, FittedGlm, LeveneCenter, PostHocMethod, SsType, WithinFactorSpec,
};

fn usage() -> ! {
    eprintln!(
        "glmanova-rs CLI v0.1.0\n\
         Usage:\n\
         \tglmanova anova     --csv <file> --factors A,B [--covariates X1,X2] --dv Y [--ss I|II|III|IV] [--emmeans A] [--posthoc tukey|games-howell|bonferroni|sidak|dunnett|scheffe] [--json]\n\
         \tglmanova manova    --csv <file> --factors A,B [--covariates X1] --dvs Y1,Y2,Y3 [--ss I|II|III|IV] [--json]\n\
         \tglmanova rm-anova  --csv <file> [--factors Group] --within Time:4[,Cond:2] --dvs Y1,Y2,Y3,Y4 [--ss I|II|III|IV] [--json]\n\
         \tglmanova posthoc   --csv <file> --group G --dv Y --method tukey|games-howell|bonferroni|sidak|dunnett|scheffe [--control 0] [--alpha 0.05] [--json]"
    );
    process::exit(2);
}

struct CsvTable {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

fn read_csv(path: &str) -> Result<CsvTable, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or_else(|| "empty CSV file".to_string())?;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect();
    let mut rows = Vec::new();
    for line in lines {
        let vals: Vec<String> = line
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect();
        if vals.len() != headers.len() {
            return Err(format!(
                "CSV row column count {} != header count {}",
                vals.len(),
                headers.len()
            ));
        }
        rows.push(vals);
    }
    Ok(CsvTable { headers, rows })
}

fn col_idx(table: &CsvTable, name: &str) -> Result<usize, String> {
    table
        .headers
        .iter()
        .position(|h| h == name)
        .ok_or_else(|| format!("column '{name}' not found in CSV headers {:?}", table.headers))
}

fn parse_ss(s: &str) -> Result<SsType, String> {
    match s.to_ascii_uppercase().as_str() {
        "I" | "1" | "TYPEI" => Ok(SsType::TypeI),
        "II" | "2" | "TYPEII" => Ok(SsType::TypeII),
        "III" | "3" | "TYPEIII" => Ok(SsType::TypeIII),
        "IV" | "4" | "TYPEIV" => Ok(SsType::TypeIV),
        _ => Err(format!("invalid --ss '{s}', expected I|II|III|IV")),
    }
}

fn parse_posthoc(s: &str, control: usize) -> Result<PostHocMethod, String> {
    match s.to_ascii_lowercase().as_str() {
        "tukey" | "tukey-hsd" | "hsd" => Ok(PostHocMethod::TukeyHsd),
        "games-howell" | "gh" => Ok(PostHocMethod::GamesHowell),
        "bonferroni" | "bonf" => Ok(PostHocMethod::Bonferroni),
        "sidak" => Ok(PostHocMethod::Sidak),
        "dunnett" => Ok(PostHocMethod::Dunnett {
            control_index: control,
            two_sided: true,
        }),
        "scheffe" => Ok(PostHocMethod::Scheffe),
        _ => Err(format!("unknown post-hoc method '{s}'")),
    }
}

fn build_dataset(
    table: &CsvTable,
    factor_names: &[String],
    cov_names: &[String],
    dv_names: &[String],
) -> Result<FactorialDataset, String> {
    let n = table.rows.len();
    let mut factor_specs = Vec::with_capacity(factor_names.len());
    let mut factor_col_indices = Vec::with_capacity(factor_names.len());
    let mut level_maps: Vec<HashMap<String, usize>> = Vec::with_capacity(factor_names.len());

    for fname in factor_names {
        let cidx = col_idx(table, fname)?;
        factor_col_indices.push(cidx);
        let mut levels = Vec::new();
        let mut map = HashMap::new();
        for row in &table.rows {
            let val = &row[cidx];
            if !map.contains_key(val) {
                let id = levels.len();
                levels.push(val.clone());
                map.insert(val.clone(), id);
            }
        }
        let spec =
            FactorSpec::with_level_names(fname.clone(), levels).map_err(|e| e.to_string())?;
        factor_specs.push(spec);
        level_maps.push(map);
    }

    let mut factor_codes = Vec::with_capacity(n * factor_names.len());
    for row in &table.rows {
        for (f, &cidx) in factor_col_indices.iter().enumerate() {
            factor_codes.push(level_maps[f][&row[cidx]]);
        }
    }

    let mut cov_col_indices = Vec::with_capacity(cov_names.len());
    for cname in cov_names {
        cov_col_indices.push(col_idx(table, cname)?);
    }
    let mut covariates = Vec::with_capacity(n * cov_names.len());
    for (r_i, row) in table.rows.iter().enumerate() {
        for &cidx in &cov_col_indices {
            let v: f64 = row[cidx]
                .parse()
                .map_err(|_| format!("non-numeric covariate at row {r_i}: '{}'", row[cidx]))?;
            covariates.push(v);
        }
    }

    let mut dv_col_indices = Vec::with_capacity(dv_names.len());
    for dname in dv_names {
        dv_col_indices.push(col_idx(table, dname)?);
    }
    let mut responses = Vec::with_capacity(n * dv_names.len());
    for (r_i, row) in table.rows.iter().enumerate() {
        for &cidx in &dv_col_indices {
            let v: f64 = row[cidx]
                .parse()
                .map_err(|_| format!("non-numeric response at row {r_i}: '{}'", row[cidx]))?;
            responses.push(v);
        }
    }

    FactorialDataset::new(
        n,
        factor_specs,
        factor_codes,
        cov_names.to_vec(),
        covariates,
        dv_names.to_vec(),
        responses,
    )
    .map_err(|e| e.to_string())
}

fn parse_flags(args: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            let key = args[i][2..].to_string();
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                map.insert(key, args[i + 1].clone());
                i += 2;
            } else {
                map.insert(key, "true".into());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    map
}

fn split_list(opt: Option<&String>) -> Vec<String> {
    match opt {
        Some(s) if !s.trim().is_empty() => s
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        _ => vec![],
    }
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.10}")
    } else {
        "null".into()
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].as_str();
    let flags = parse_flags(&args[2..]);
    let json_out = flags.contains_key("json");
    let alpha: f64 = flags
        .get("alpha")
        .map(|s| s.parse::<f64>().unwrap_or(0.05))
        .unwrap_or(0.05);

    match cmd {
        "anova" => {
            let csv_path = flags.get("csv").ok_or("missing --csv")?;
            let dv = flags.get("dv").ok_or("missing --dv")?;
            let factors = split_list(flags.get("factors"));
            let covs = split_list(flags.get("covariates"));
            let ss_type = parse_ss(flags.get("ss").map(|s| s.as_str()).unwrap_or("III"))?;
            let table = read_csv(csv_path)?;
            let data = build_dataset(&table, &factors, &covs, &[dv.clone()])?;
            let layout = DesignLayout::full_factorial(
                data.factors.clone(),
                data.covariate_names.clone(),
                true,
            )
            .map_err(|e| e.to_string())?;
            let glm = FittedGlm::fit(&data, layout).map_err(|e| e.to_string())?;
            let res = glm.anova_table(0, ss_type).map_err(|e| e.to_string())?;

            // Cell-level Levene & Brown-Forsythe if factors present
            let cell_groups: Vec<usize> = if !data.factors.is_empty() {
                (0..data.n_obs)
                    .map(|i| glm.layout.cell_index(data.obs_factors(i)))
                    .collect()
            } else {
                vec![]
            };
            let lev = if !cell_groups.is_empty() {
                levene_test(&cell_groups, &data.responses, LeveneCenter::Mean).ok()
            } else {
                None
            };
            let bf = if !cell_groups.is_empty() {
                levene_test(&cell_groups, &data.responses, LeveneCenter::Median).ok()
            } else {
                None
            };

            if json_out {
                println!("{{");
                println!("  \"response\": \"{}\",", res.response_name);
                println!("  \"ss_type\": \"{:?}\",", res.ss_type);
                println!("  \"n_obs\": {},", res.n_obs);
                println!("  \"r_squared\": {},", json_f64(res.r_squared));
                println!("  \"adj_r_squared\": {},", json_f64(res.adj_r_squared));
                println!("  \"error_ss\": {},", json_f64(res.error_ss));
                println!("  \"error_df\": {},", res.error_df);
                println!("  \"error_ms\": {},", json_f64(res.error_ms));
                println!("  \"rows\": [");
                for (i, r) in res.rows.iter().enumerate() {
                    let comma = if i + 1 < res.rows.len() { "," } else { "" };
                    println!(
                        "    {{\"source\":\"{}\",\"ss\":{},\"df\":{},\"ms\":{},\"f\":{},\"p\":{},\"partial_eta_sq\":{},\"partial_omega_sq\":{}}}{comma}",
                        r.source,
                        json_f64(r.ss),
                        r.df,
                        json_f64(r.ms),
                        json_f64(r.f_value),
                        json_f64(r.p_value),
                        json_f64(r.partial_eta_sq),
                        json_f64(r.partial_omega_sq)
                    );
                }
                println!("  ]");
                println!("}}");
            } else {
                println!(
                    "Tests of Between-Subjects Effects (DV: {}, {:?}, N = {})",
                    res.response_name, res.ss_type, res.n_obs
                );
                println!(
                    "{:<18} {:>12} {:>5} {:>12} {:>10} {:>11} {:>8} {:>8}",
                    "Source", "SS", "df", "MS", "F", "Sig.", "pEta2", "pOmg2"
                );
                println!("{}", "-".repeat(92));
                for r in &res.rows {
                    println!(
                        "{:<18} {:>12.4} {:>5} {:>12.4} {:>10.4} {:>11.6} {:>8.4} {:>8.4}",
                        r.source,
                        r.ss,
                        r.df,
                        r.ms,
                        r.f_value,
                        r.p_value,
                        r.partial_eta_sq,
                        r.partial_omega_sq
                    );
                }
                println!(
                    "{:<18} {:>12.4} {:>5} {:>12.4}",
                    "Error", res.error_ss, res.error_df, res.error_ms
                );
                println!(
                    "{:<18} {:>12.4} {:>5}  (R2 = {:.4}, Adj R2 = {:.4})",
                    "Corrected Total",
                    res.corrected_total_ss,
                    res.corrected_total_df,
                    res.r_squared,
                    res.adj_r_squared
                );
                if let (Some(l), Some(b)) = (lev, bf) {
                    println!(
                        "\nLevene (Mean):          F({:.0}, {:.0}) = {:.4}, p = {:.6}",
                        l.df1, l.df2, l.f_value, l.p_value
                    );
                    println!(
                        "Brown-Forsythe (Med):   F({:.0}, {:.0}) = {:.4}, p = {:.6} (adj df2 = {:.2}, p = {:.6})",
                        b.df1, b.df2, b.f_value, b.p_value, b.adjusted_df2, b.adjusted_p_value
                    );
                }
            }

            if let Some(emm_str) = flags.get("emmeans") {
                let target_names = split_list(Some(emm_str));
                let target_indices: Vec<usize> = target_names
                    .iter()
                    .map(|name| {
                        data.factors
                            .iter()
                            .position(|f| f.name == *name)
                            .ok_or_else(|| format!("unknown emmeans factor '{name}'"))
                    })
                    .collect::<Result<_, _>>()?;
                let emm = glm
                    .emmeans(0, &target_indices, None, alpha)
                    .map_err(|e| e.to_string())?;
                if !json_out {
                    println!("\nEstimated Marginal Means ({})", target_names.join(":"));
                    println!(
                        "{:<18} {:>10} {:>10} {:>10} {:>10}",
                        "Level", "Mean", "SE", "CI_Low", "CI_High"
                    );
                    for e in &emm.entries {
                        if e.estimable {
                            println!(
                                "{:<18} {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
                                e.label, e.mean, e.std_error, e.ci_lower, e.ci_upper
                            );
                        } else {
                            println!("{:<18} non-estimable", e.label);
                        }
                    }
                }
                if let Some(ph_str) = flags.get("posthoc") {
                    let ctrl = flags
                        .get("control")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    let method = parse_posthoc(ph_str, ctrl)?;
                    let ph = glm
                        .posthoc_emmeans(0, &emm, method, alpha)
                        .map_err(|e| e.to_string())?;
                    if !json_out {
                        println!("\nPost-Hoc Comparisons ({:?})", ph.method);
                        for c in &ph.contrasts {
                            println!(
                                "{} vs {}: diff={:.4}, SE={:.4}, stat={:.4}, p={:.6}, CI=[{:.4}, {:.4}]",
                                c.label_i, c.label_j, c.mean_diff, c.std_error, c.statistic, c.p_value, c.ci_lower, c.ci_upper
                            );
                        }
                    }
                }
            }
        }
        "manova" => {
            let csv_path = flags.get("csv").ok_or("missing --csv")?;
            let dvs = split_list(flags.get("dvs"));
            let factors = split_list(flags.get("factors"));
            let covs = split_list(flags.get("covariates"));
            let ss_type = parse_ss(flags.get("ss").map(|s| s.as_str()).unwrap_or("III"))?;
            let table = read_csv(csv_path)?;
            let data = build_dataset(&table, &factors, &covs, &dvs)?;
            let layout = DesignLayout::full_factorial(
                data.factors.clone(),
                data.covariate_names.clone(),
                true,
            )
            .map_err(|e| e.to_string())?;
            let glm = FittedGlm::fit(&data, layout).map_err(|e| e.to_string())?;
            let res = glm.manova(ss_type).map_err(|e| e.to_string())?;
            let groups: Vec<usize> = (0..data.n_obs)
                .map(|i| glm.layout.cell_index(data.obs_factors(i)))
                .collect();
            let bm = box_m_test(&groups, &data.responses, data.n_responses()).ok();

            if json_out {
                println!("{{");
                println!("  \"n_obs\": {}, \"error_df\": {}, \"effects\": [", res.n_obs, res.error_df);
                for (i, e) in res.effects.iter().enumerate() {
                    let comma = if i + 1 < res.effects.len() { "," } else { "" };
                    println!(
                        "    {{\"source\":\"{}\",\"pillai\":{},\"wilks\":{},\"wilks_f\":{},\"wilks_p\":{},\"hotelling_lawley\":{},\"roy\":{}}}{comma}",
                        e.source,
                        json_f64(e.pillai.value),
                        json_f64(e.wilks.value),
                        json_f64(e.wilks.f_value),
                        json_f64(e.wilks.p_value),
                        json_f64(e.hotelling_lawley.value),
                        json_f64(e.roy.value),
                    );
                }
                println!("  ]");
                println!("}}");
            } else {
                println!("Multivariate Tests ({:?}, N = {})", res.ss_type, res.n_obs);
                for e in &res.effects {
                    println!("\nEffect: {}", e.source);
                    for c in [&e.pillai, &e.wilks, &e.hotelling_lawley, &e.roy] {
                        println!(
                            "  {:<24} val={:>8.5}  F={:>10.4}  df=({:>5.1}, {:>7.2})  p={:.6}  pEta2={:.4}",
                            c.name, c.value, c.f_value, c.hypothesis_df, c.error_df, c.p_value, c.partial_eta_sq
                        );
                    }
                }
                if let Some(b) = bm {
                    println!(
                        "\nBox's M = {:.4}, F({:.1}, {:.2}) = {:.4}, p = {:.6}",
                        b.box_m, b.df1, b.df2, b.f_value, b.p_value
                    );
                }
            }
        }
        "rm-anova" => {
            let csv_path = flags.get("csv").ok_or("missing --csv")?;
            let dvs = split_list(flags.get("dvs"));
            let factors = split_list(flags.get("factors"));
            let covs = split_list(flags.get("covariates"));
            let within_raw = split_list(flags.get("within"));
            let ss_type = parse_ss(flags.get("ss").map(|s| s.as_str()).unwrap_or("III"))?;
            let mut within_specs = Vec::new();
            for item in &within_raw {
                let parts: Vec<&str> = item.split(':').collect();
                if parts.len() != 2 {
                    return Err(format!("expected --within Name:Levels, got '{item}'"));
                }
                let nl: usize = parts[1].parse().map_err(|_| format!("bad level count in '{item}'"))?;
                within_specs.push(WithinFactorSpec::new(parts[0], nl).map_err(|e| e.to_string())?);
            }
            let table = read_csv(csv_path)?;
            let data = build_dataset(&table, &factors, &covs, &dvs)?;
            let layout = DesignLayout::full_factorial(
                data.factors.clone(),
                data.covariate_names.clone(),
                true,
            )
            .map_err(|e| e.to_string())?;
            let rm = repeated_measures_anova(&data, layout, &within_specs, ss_type)
                .map_err(|e| e.to_string())?;

            println!(
                "Repeated-Measures ANOVA ({:?}, N = {} subjects, K = {} measures)",
                rm.ss_type, rm.n_subjects, rm.n_measures
            );
            println!("\nMauchly's Test of Sphericity:");
            for s in &rm.sphericity {
                println!(
                    "  {:<16} W={:.5}  chi2({:>2})={:.4}  p={:.6}  GG={:.5}  HF={:.5}  LB={:.5}",
                    s.within_effect,
                    s.mauchly_w,
                    s.mauchly_df,
                    s.approx_chi2,
                    s.p_value,
                    s.greenhouse_geisser,
                    s.huynh_feldt,
                    s.lower_bound
                );
            }
            println!("\nTests of Within-Subjects Effects:");
            for w in &rm.within_effects {
                println!(
                    "  {:<18} SS={:>10.4}  F={:>8.4}  p(Sph)={:.6}  p(GG)={:.6}  p(HF)={:.6}  pEta2={:.4}",
                    w.source,
                    w.ss_effect,
                    w.sphericity_assumed.f_value,
                    w.sphericity_assumed.p_value,
                    w.greenhouse_geisser.p_value,
                    w.huynh_feldt.p_value,
                    w.partial_eta_sq
                );
            }
        }
        "posthoc" => {
            let csv_path = flags.get("csv").ok_or("missing --csv")?;
            let group_col = flags.get("group").ok_or("missing --group")?;
            let dv_col = flags.get("dv").ok_or("missing --dv")?;
            let method_str = flags.get("method").ok_or("missing --method")?;
            let ctrl = flags
                .get("control")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let method = parse_posthoc(method_str, ctrl)?;
            let table = read_csv(csv_path)?;
            let data = build_dataset(&table, &[group_col.clone()], &[], &[dv_col.clone()])?;
            let res = posthoc_groups(
                &data.factor_codes,
                &data.responses,
                Some(&data.factors[0].level_names),
                method,
                alpha,
            )
            .map_err(|e| e.to_string())?;
            println!("Post-Hoc Comparisons ({:?}, alpha = {alpha})", res.method);
            for c in &res.contrasts {
                println!(
                    "  {} vs {}: diff={:.4}, SE={:.4}, stat={:.4}, df={:.2}, p={:.6}, CI=[{:.4}, {:.4}]",
                    c.label_i, c.label_j, c.mean_diff, c.std_error, c.statistic, c.df, c.p_value, c.ci_lower, c.ci_upper
                );
            }
        }
        _ => usage(),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
