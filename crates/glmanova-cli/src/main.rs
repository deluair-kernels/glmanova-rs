//! `glmanova` CLI: Univariate Factorial ANOVA/ANCOVA, MANOVA,
//! Repeated-Measures ANOVA, Diagnostics, EMMEANS, and Post-Hoc Contrasts from CSV or JSON records.

use glmanova_core::{ContrastInference, SeMethod};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::process;

use glmanova_core::{
    DesignLayout, FactorSpec, FactorialDataset, FittedGlm, LeveneCenter, PostHocMethod, SsType,
    WithinFactorSpec, box_m_test, levene_test, posthoc_groups, repeated_measures_anova,
};

fn usage() -> ! {
    eprintln!(
        "glmanova-rs CLI v0.1.0\n\
         Replace --csv <file> with --input-json <file> for a JSON record array.\n\
         EMMEANS: --se hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac|wild [--cluster ID] [--lags N] [--draws B --seed S]\n\
         Usage:\n\
         \tglmanova anova     --csv <file> --factors A,B [--covariates X1,X2] --dv Y [--ss I|II|III|IV] [--emmeans A] [--posthoc tukey|bonferroni|sidak|dunnett|scheffe] [--json]\n\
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

fn read_input(flags: &HashMap<String, String>) -> Result<CsvTable, String> {
    let (headers, mut rows) = match (flags.get("csv"), flags.get("input-json")) {
        (Some(path), None) => {
            let mut reader = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_path(path)
                .map_err(|e| e.to_string())?;
            let headers = reader
                .headers()
                .map_err(|e| e.to_string())?
                .iter()
                .map(String::from)
                .collect::<Vec<_>>();
            let mut rows = Vec::new();
            for record in reader.records() {
                rows.push(
                    record
                        .map_err(|e| e.to_string())?
                        .iter()
                        .map(String::from)
                        .collect::<Vec<_>>(),
                );
            }
            (headers, rows)
        }
        (None, Some(path)) => {
            let records: Vec<serde_json::Map<String, Value>> =
                serde_json::from_reader(fs::File::open(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let mut headers = std::collections::BTreeSet::new();
            for record in &records {
                headers.extend(record.keys().cloned());
            }
            let mut rows = Vec::new();
            for record in records {
                let mut row = Vec::new();
                for h in &headers {
                    row.push(match record.get(h) {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(v)) => v.trim().to_owned(),
                        Some(v @ (Value::Bool(_) | Value::Number(_))) => v.to_string(),
                        _ => return Err(format!("expected scalar in {h}")),
                    });
                }
                rows.push(row);
            }
            (headers.into_iter().collect(), rows)
        }
        _ => return Err("specify exactly one of --csv or --input-json".into()),
    };
    if headers.iter().any(String::is_empty)
        || headers
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != headers.len()
    {
        return Err("empty or duplicate column name".into());
    }
    let mut indices = Vec::new();
    for key in ["factors", "covariates", "group", "dv", "dvs", "cluster"] {
        let names = if matches!(key, "dv" | "group" | "cluster") {
            flags.get(key).cloned().into_iter().collect()
        } else {
            split_list(flags.get(key))
        };
        for name in names {
            let j = headers
                .iter()
                .position(|h| *h == name)
                .ok_or_else(|| format!("unknown column {name}"))?;
            if key != "cluster" && indices.contains(&j) {
                return Err(format!("duplicate model column {name}"));
            }
            indices.push(j);
        }
    }
    let before = rows.len();
    rows.retain(|row| {
        indices.iter().all(|&j| {
            let v = row[j].as_str();
            !matches!(v, "" | ".")
                && !["NA", "N/A", "NaN", "null"]
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(v))
        })
    });
    if rows.is_empty() {
        return Err("no complete observations".into());
    }
    if before != rows.len() {
        eprintln!(
            "listwise deletion removed {} of {before} rows",
            before - rows.len()
        );
    }
    Ok(CsvTable { headers, rows })
}

fn col_idx(table: &CsvTable, name: &str) -> Result<usize, String> {
    table
        .headers
        .iter()
        .position(|h| h == name)
        .ok_or_else(|| format!("column '{name}' not found in headers {:?}", table.headers))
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

fn parse_flags(cmd: &str, args: &[String]) -> Result<HashMap<String, String>, String> {
    let allowed = match cmd {
        "anova" => {
            "dv factors covariates ss alpha emmeans posthoc control se cluster draws seed lags"
        }
        "manova" => "dvs factors covariates ss",
        "rm-anova" => "dvs factors covariates ss within",
        "posthoc" => "group dv method alpha control",
        _ => usage(),
    };
    let mut map = HashMap::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let name = arg
            .strip_prefix("--")
            .ok_or_else(|| format!("unexpected argument {arg}"))?;
        if !matches!(name, "csv" | "input-json" | "json")
            && !allowed.split_whitespace().any(|k| k == name)
        {
            return Err(format!("unknown {cmd} option {arg}"));
        }
        let value = if name == "json" {
            "true".into()
        } else {
            iter.next()
                .filter(|v| !v.starts_with("--") && !v.trim().is_empty())
                .ok_or_else(|| format!("missing value for {arg}"))?
                .clone()
        };
        if map.insert(name.to_owned(), value).is_some() {
            return Err(format!("duplicate option {arg}"));
        }
    }
    Ok(map)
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

fn robust_se(
    flags: &HashMap<String, String>,
    table: &CsvTable,
    data: &FactorialDataset,
    glm: &FittedGlm,
    emm: &glmanova_core::EmmeansTable,
) -> Result<Value, String> {
    let Some(method) = flags.get("se") else {
        return Ok(Value::Null);
    };
    let mut ids = Vec::new();
    if let Some(name) = flags.get("cluster") {
        let col = col_idx(table, name)?;
        let mut map = HashMap::new();
        for row in &table.rows {
            let next = map.len();
            ids.push(*map.entry(&row[col]).or_insert(next));
        }
    }
    let option = |name: &str| {
        flags
            .get(name)
            .ok_or_else(|| format!("missing --{name}"))?
            .parse::<usize>()
            .map_err(|_| format!("invalid --{name}"))
    };
    let estimator = match method.to_ascii_lowercase().as_str() {
        "hc0" => SeMethod::Hc0,
        "hc1" => SeMethod::Hc1,
        "hc2" => SeMethod::Hc2,
        "hc3" => SeMethod::Hc3,
        "crv1" => SeMethod::Crv1(&ids),
        "crv2" => SeMethod::Crv2(&ids),
        "crv3" => SeMethod::Crv3(&ids),
        "hac" => SeMethod::Hac(option("lags")?),
        "wild" => SeMethod::Wild {
            draws: option("draws")?,
            seed: option("seed")? as u64,
        },
        _ => return Err(format!("unknown SE method {method}")),
    };
    let fit = ContrastInference::new(data, &glm.layout, 0).map_err(|e| e.to_string())?;
    let mut values = Vec::new();
    for entry in &emm.entries {
        if entry.estimable {
            let se = fit
                .standard_error(&entry.contrast_vec, estimator)
                .map_err(|e| e.to_string())?;
            values.push(json!({"label":entry.label,"se":se}));
        }
    }
    Ok(json!({"method":method,"entries":values}))
}

fn probability(p: f64) -> String {
    if !p.is_finite() {
        return "NA".into();
    }
    if p < 0.000001 {
        return "<0.000001".into();
    }
    format!("{p:.6}")
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].as_str();
    let flags = parse_flags(cmd, &args[2..])?;
    let json_out = flags.contains_key("json");
    let alpha = flags
        .get("alpha")
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|_| "invalid alpha")?
        .unwrap_or(0.05);
    if !(alpha > 0. && alpha < 1.) {
        return Err("alpha must be in (0,1)".into());
    }
    let control = flags
        .get("control")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|_| "invalid control index")?
        .unwrap_or(0);
    if (flags.contains_key("se") || flags.contains_key("posthoc"))
        && (cmd != "anova" || !flags.contains_key("emmeans"))
    {
        return Err("--se and --posthoc require anova --emmeans".into());
    }
    let clustered = flags
        .get("se")
        .is_some_and(|s| s.to_lowercase().starts_with("crv"));
    if clustered != flags.contains_key("cluster") {
        return Err("--cluster requires CRV1, CRV2 or CRV3 and vice versa".into());
    }
    let table = read_input(&flags)?;
    match cmd {
        "anova" => {
            let dv = flags.get("dv").ok_or("missing --dv")?;
            let factors = split_list(flags.get("factors"));
            let covs = split_list(flags.get("covariates"));
            let ss_type = parse_ss(flags.get("ss").map(|s| s.as_str()).unwrap_or("III"))?;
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

            let mut output = json!({
                "response": res.response_name,
                "ss_type": res.ss_type,
                "n_obs": res.n_obs,
                "rank": glm.model_rank,
                "r_squared": res.r_squared,
                "adj_r_squared": res.adj_r_squared,
                "error_ss": res.error_ss,
                "error_df": res.error_df,
                "error_ms": res.error_ms,
                "corrected_total_ss": res.corrected_total_ss,
                "levene": lev,
                "brown_forsythe": bf,
                "rows": res.rows.iter().map(|r| json!({
                    "source": r.source, "ss": r.ss, "df": r.df, "ms": r.ms,
                    "f": r.f_value, "p": r.p_value,
                    "partial_eta_sq": r.partial_eta_sq, "partial_omega_sq": r.partial_omega_sq,
                    "eta_sq": r.eta_sq, "omega_sq": r.omega_sq
                })).collect::<Vec<_>>()
            });
            if !json_out {
                println!(
                    "Tests of Between-Subjects Effects (DV: {}, {:?}, N = {})",
                    res.response_name, res.ss_type, res.n_obs
                );
                println!(
                    "{:<18} {:>12} {:>5} {:>12} {:>10} {:>11} {:>8} {:>8}",
                    "Source", "SS", "df", "MS", "F", "p", "pEta2", "pOmg2"
                );
                println!("{}", "-".repeat(91));
                for r in &res.rows {
                    println!(
                        "{:<18} {:>12.6e} {:>5} {:>12.6e} {:>10.4} {:>11} {:>8.4} {:>8.4}",
                        r.source,
                        r.ss,
                        r.df,
                        r.ms,
                        r.f_value,
                        probability(r.p_value),
                        r.partial_eta_sq,
                        r.partial_omega_sq
                    );
                }
                println!(
                    "{:<18} {:>12.6e} {:>5} {:>12.6e}",
                    "Error", res.error_ss, res.error_df, res.error_ms
                );
                println!(
                    "{:<18} {:>12.6e} {:>5}  (R2 = {:.4}, Adj R2 = {:.4})",
                    "Corrected Total",
                    res.corrected_total_ss,
                    res.corrected_total_df,
                    res.r_squared,
                    res.adj_r_squared
                );
                if let (Some(l), Some(b)) = (lev, bf) {
                    println!(
                        "\nLevene (Mean):          F({:.0}, {:.0}) = {:.4}, p {}",
                        l.df1,
                        l.df2,
                        l.f_value,
                        probability(l.p_value)
                    );
                    println!(
                        "Brown-Forsythe (Med):   F({:.0}, {:.0}) = {:.4}, p {} (adj df2 = {:.2}, p {})",
                        b.df1,
                        b.df2,
                        b.f_value,
                        probability(b.p_value),
                        b.adjusted_df2,
                        probability(b.adjusted_p_value)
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
                output["emmeans"] = json!(emm);
                output["robust_se"] = robust_se(&flags, &table, &data, &glm, &emm)?;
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
                    let method = parse_posthoc(ph_str, control)?;
                    let ph = glm
                        .posthoc_emmeans(0, &emm, method, alpha)
                        .map_err(|e| e.to_string())?;
                    output["posthoc"] = json!(ph);
                    if !json_out {
                        println!("\nPost-Hoc Comparisons ({:?})", ph.method);
                        for c in &ph.contrasts {
                            println!(
                                "{} vs {}: diff={:.4}, SE={:.4}, stat={:.4}, p={:.6}, CI=[{:.4}, {:.4}]",
                                c.label_i,
                                c.label_j,
                                c.mean_diff,
                                c.std_error,
                                c.statistic,
                                c.p_value,
                                c.ci_lower,
                                c.ci_upper
                            );
                        }
                    }
                }
            }
            if json_out {
                println!("{output}");
            } else if let Some(entries) = output["robust_se"]["entries"].as_array() {
                println!("Additional EMMEANS standard errors ({})", flags["se"]);
                for entry in entries {
                    println!("{}  {}", entry["label"], entry["se"]);
                }
            }
        }
        "manova" => {
            let dvs = split_list(flags.get("dvs"));
            let factors = split_list(flags.get("factors"));
            let covs = split_list(flags.get("covariates"));
            let ss_type = parse_ss(flags.get("ss").map(|s| s.as_str()).unwrap_or("III"))?;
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
                let effects=res.effects.iter().map(|e|json!({"source":e.source,"pillai":e.pillai.value,"wilks":e.wilks.value,"wilks_f":e.wilks.f_value,"wilks_p":e.wilks.p_value,
                    "hotelling_lawley":e.hotelling_lawley.value,"roy":e.roy.value,"criteria":e})).collect::<Vec<_>>();
                println!(
                    "{}",
                    json!({"n_obs":res.n_obs,"error_df":res.error_df,"effects":effects,"box_m":bm})
                );
            } else {
                println!("Multivariate Tests ({:?}, N = {})", res.ss_type, res.n_obs);
                for e in &res.effects {
                    println!("\nEffect: {}", e.source);
                    for c in [&e.pillai, &e.wilks, &e.hotelling_lawley, &e.roy] {
                        println!(
                            "  {:<24} val={:>8.5}  F={:>10.4}  df=({:>5.1}, {:>7.2})  p={:.6}  pEta2={:.4}",
                            c.name,
                            c.value,
                            c.f_value,
                            c.hypothesis_df,
                            c.error_df,
                            c.p_value,
                            c.partial_eta_sq
                        );
                    }
                }
                if let Some(b) = bm {
                    println!(
                        "\nBox's M = {:.4}, F({:.1}, {:.2}) = {:.4}, p {}",
                        b.box_m, b.df1, b.df2, b.f_value, b.p_value
                    );
                }
            }
        }
        "rm-anova" => {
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
                let nl: usize = parts[1]
                    .parse()
                    .map_err(|_| format!("bad level count in '{item}'"))?;
                within_specs.push(WithinFactorSpec::new(parts[0], nl).map_err(|e| e.to_string())?);
            }
            let data = build_dataset(&table, &factors, &covs, &dvs)?;
            let layout = DesignLayout::full_factorial(
                data.factors.clone(),
                data.covariate_names.clone(),
                true,
            )
            .map_err(|e| e.to_string())?;
            let rm = repeated_measures_anova(&data, layout, &within_specs, ss_type)
                .map_err(|e| e.to_string())?;

            if json_out {
                println!("{}", json!(rm));
                return Ok(());
            }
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
            let group_col = flags.get("group").ok_or("missing --group")?;
            let dv_col = flags.get("dv").ok_or("missing --dv")?;
            let method_str = flags.get("method").ok_or("missing --method")?;
            let method = parse_posthoc(method_str, control)?;
            let data = build_dataset(&table, &[group_col.clone()], &[], &[dv_col.clone()])?;
            let res = posthoc_groups(
                &data.factor_codes,
                &data.responses,
                Some(&data.factors[0].level_names),
                method,
                alpha,
            )
            .map_err(|e| e.to_string())?;
            if json_out {
                println!("{}", json!(res));
                return Ok(());
            }
            println!("Post-Hoc Comparisons ({:?}, alpha = {alpha})", res.method);
            for c in &res.contrasts {
                println!(
                    "  {} vs {}: diff={:.4}, SE={:.4}, stat={:.4}, df={:.2}, p={:.6}, CI=[{:.4}, {:.4}]",
                    c.label_i,
                    c.label_j,
                    c.mean_diff,
                    c.std_error,
                    c.statistic,
                    c.df,
                    c.p_value,
                    c.ci_lower,
                    c.ci_upper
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
