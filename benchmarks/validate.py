"""Recompute empirical claims from the committed inputs and check every timing row."""

import json
import os
import subprocess
import sys
from statistics import median
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, stats
from measure import DATA, ROOT, BIN, WORK, COMMANDS, sha, inputs, call


def cli(*args):
    return json.loads(subprocess.check_output([BIN / "glmanova", *args, "--json"]))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)


def verify_se():
    s = pd.read_csv(DATA / "sipp1991_401k.csv")
    s["income"] = s.inc / 1000
    path = WORK / "income.csv"
    s.to_csv(path, index=False)
    args = [
        "anova",
        "--csv",
        path,
        "--factors",
        "marr,e401",
        "--covariates",
        "age,educ",
        "--dv",
        "income",
        "--emmeans",
        "e401",
    ]
    x = np.column_stack(
        [np.eye(4)[2 * s.marr + s.e401], s.age - s.age.mean(), s.educ - s.educ.mean()]
    )
    fit = sm.OLS(s.income.to_numpy(), x).fit()
    contrast = np.array([[0.5, 0, 0.5, 0, 0, 0], [0, 0.5, 0, 0.5, 0, 0]])
    checks = {}
    groups = s.age.to_numpy()
    for method in ("HC0", "HC1", "HC2", "HC3", "HAC", "CRV1", "CRV2", "CRV3", "wild"):
        opt = []
        if method == "HAC":
            opt = ["--lags", "4"]
            cov = fit.get_robustcov_results(
                "HAC", maxlags=4, use_correction=False
            ).cov_params()
        elif method.startswith("CRV"):
            opt = ["--cluster", "age"]
            cov = fit.get_robustcov_results("cluster", groups=groups).cov_params()
        elif method == "wild":
            opt = ["--draws", "199", "--seed", "42"]
        else:
            cov = fit.get_robustcov_results(method).cov_params()
        res = cli(*args, "--se", method, *opt)
        entries = res["emmeans"]["entries"]
        close([v["mean"] for v in entries], contrast @ fit.params)
        observed = np.array([e["se"] for e in res["robust_se"]["entries"]])
        if method == "wild":
            assert (observed > 0).all() and res["robust_se"] == cli(
                *args, "--se", method, *opt
            )["robust_se"]
            continue
        if method in ("CRV2", "CRV3"):
            # Direct observation-space adjustment, independent of Rust's rank-space formula.
            influence = fit.model.pinv_wexog
            contrib = []
            for group in np.unique(groups):
                i = groups == group
                a = np.eye(i.sum()) - x[i] @ influence[:, i]
                if method == "CRV2":
                    a = linalg.sqrtm(a)
                contrib.append(
                    contrast @ influence[:, i] @ linalg.solve(a, fit.resid[i])
                )
            expected = np.sqrt(np.sum(np.square(contrib), axis=0))
            if method == "CRV3":
                expected *= np.sqrt((len(contrib) - 1) / len(contrib))
        else:
            expected = np.sqrt(np.diag(contrast @ cov @ contrast.T))
        close(observed, expected)
        checks[method] = float(np.max(abs(observed - expected)))
    print(
        "SIPP estimated means and robust SEs, max absolute error", max(checks.values())
    )
    # Same observations with an aliased column and missing selected values.
    subset = s.groupby("e401").head(125).copy().reset_index(drop=True)
    subset["copy"] = subset.age * 1000
    subset["label"] = subset.e401.map({0: 'no, "0"', 1: "yes"})
    subset.loc[0, "income"] = np.nan
    csv = WORK / "alias.csv"
    js = WORK / "alias.json"
    subset.to_csv(csv, index=False, na_rep="NaN")
    subset.to_json(js, orient="records")
    args = [
        "--factors",
        "label",
        "--dv",
        "income",
        "--covariates",
        "age,copy",
        "--emmeans",
        "label",
    ]
    a = cli("anova", "--csv", csv, *args)
    b = cli("anova", "--input-json", js, *args)
    assert a == b and a["rank"] == 3 and a["n_obs"] == 249
    xx = sm.add_constant(subset.iloc[1:][["age", "e401"]])
    close(a["error_ms"], sm.OLS(subset.income.iloc[1:], xx).fit().mse_resid)
    assert all(e["estimable"] for e in a["emmeans"]["entries"])
    return checks


def verify_multivariate():
    s = pd.read_csv(DATA / "ff49_daily_2000_2026.csv.gz")
    s["period"] = (s.date >= 20200101).astype(int)
    path = WORK / "sectors.csv"
    s.to_csv(path, index=False)
    args = ["--csv", path, "--factors", "period", "--dvs", "Agric,Food,Soda"]
    m = cli("manova", *args)
    rm = cli("rm-anova", *args, "--within", "Industry:3")
    y = s[["Agric", "Food", "Soda"]].to_numpy()
    u = y - s.groupby("period")[["Agric", "Food", "Soda"]].transform("mean").to_numpy()
    e = u.T @ u
    h = np.cov(y.T) * (len(y) - 1) - e
    root = linalg.eigvalsh(h, e)[-1]
    row = m["effects"][-1]
    close(
        [row["pillai"], row["wilks"], row["hotelling_lawley"], row["roy"]],
        [root / (1 + root), 1 / (1 + root), root, root],
    )
    q = linalg.helmert(3)
    ec = q @ e @ q.T
    sph = rm["sphericity"][0]
    close(sph["mauchly_w"], np.linalg.det(ec) / (np.trace(ec) / 2) ** 2)
    close(sph["greenhouse_geisser"], np.trace(ec) ** 2 / 2 / np.trace(ec @ ec))
    close(
        rm["within_effects"][-1]["sphericity_assumed"]["f_value"],
        np.trace(q @ h @ q.T) * (len(y) - 2) / np.trace(ec),
    )
    print("FF49 MANOVA, repeated interaction, Mauchly W and GG passed")


def verify(result):
    assert result["runs"] >= 7
    for name, path, d in inputs():
        w = result["workloads"][name]
        assert w["input_sha256"] == sha(path) and w["rows"] == len(d)
        engines = w["engines"]
        assert set(engines) == set(COMMANDS)
        rust = engines["Rust"]
        base = rust["metrics"]
        for engine, r in engines.items():
            for key in ("compute", "wall"):
                times = r[key + "_ms"]
                assert (
                    len(times) == result["runs"]
                    and min(times) > 0
                    and np.isfinite(times).all()
                )
                assert median(times) == r[key + "_median_ms"]
                assert r[key + "_ratio"] == median(times) / rust[key + "_median_ms"]
            diffs = {k: abs(r["metrics"][k] - v) for k, v in base.items()}
            assert diffs == r["abs_diff"] and max(diffs.values()) <= 1e-10
            if engine in ("Rust", "Clang", "NumPy"):
                live = call(engine, path, 0, 1, os.environ)[0]
                for key, v in base.items():
                    close(live[key], v)
        model = cli("anova", "--csv", path, "--dv", "y", "--factors", "a,b")
        interaction = model["rows"][-1]
        assert interaction["source"] == "a:b"
        close(
            [interaction["f"], model["error_ms"], interaction["df"], model["error_df"]],
            [base["f"], base["mse"], base["df"], base["error_df"]],
        )
        close(interaction["p"], stats.f.sf(base["f"], base["df"], base["error_df"]))
        print(name, "Type III", interaction)
    verify_multivariate()
    return verify_se()


def render_tables(result):
    data = pd.read_csv(DATA / "sipp1991_401k.csv")
    means = data.groupby(["marr", "e401"]).inc.agg(["size", "mean"])
    lines = ["| marr | e401 | Records | Mean inc |", "|---:|---:|---:|---:|"]
    for (m, e), row in means.iterrows():
        lines.append(f"| {m} | {e} | {int(row['size']):,} | {row['mean']:,.2f} |")
    gap = means["mean"].unstack().diff(axis=1)[1]
    lines += [
        "",
        f"The eligibility gap in mean income is {gap[0]:,.2f} for `marr=0` and {gap[1]:,.2f} for `marr=1`. The difference between those gaps is **{gap[1] - gap[0]:,.2f}** in the original income units. The calculation uses unrounded cell means.",
        "",
        "| Interaction | N | df | Error df | F | Residual MS | Partial η² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, w in result["workloads"].items():
        m = w["engines"]["Rust"]["metrics"]
        eta = m["df"] * m["f"] / (m["df"] * m["f"] + m["error_df"])
        lines.append(
            f"| {name.upper()} | {w['rows']:,} | {m['df']:.0f} | {m['error_df']:.0f} | {m['f']:.9f} | {m['mse']:.10g} | {eta:.8g} |"
        )
    lines += [
        "",
        "## Same-host timings",
        "",
        f"Each entry is the median of {result['runs']} samples on {result['host']['cpu']}. Times are milliseconds per fit. Ratios divide each engine’s time by Rust’s time. The final column gives the maximum absolute difference from Rust across F, residual MS and both degrees of freedom.",
        "",
        "| Input | Engine | Compute ms | Wall ms | Compute ratio | Wall ratio | Max abs. diff |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, w in result["workloads"].items():
        for engine, r in w["engines"].items():
            lines.append(
                f"| {name.upper()} | {engine} | {r['compute_median_ms']:.6f} | {r['wall_median_ms']:.3f} | {r['compute_ratio']:.2f}× | {r['wall_ratio']:.2f}× | {max(r['abs_diff'].values()):.3g} |"
            )
    return "\n".join(lines)


def main():
    regenerate = "--measure" in sys.argv
    destination = ROOT / "benchmarks/results.json"
    result = json.loads(
        ((WORK / "results.json") if regenerate else destination).read_text()
    )
    for filename in ("sipp1991_401k.csv", "ff49_daily_2000_2026.csv.gz"):
        digest = sha(DATA / filename)
        assert (
            result["inputs"][filename] == digest
            and digest in (DATA / "MANIFEST.md").read_text()
        )
    errors = verify(result)
    readme = ROOT / "README.md"
    marker = "<!-- empirical -->"
    before, current, after = readme.read_text().split(marker)
    section = "\n" + render_tables(result) + "\n"
    if regenerate:
        readme.write_text(marker.join([before, section, after]))
    else:
        assert section == current, "README tables do not match the measured results"
    if regenerate:
        result["robust_se_abs_error"] = errors
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        assert max(result["robust_se_abs_error"].values()) <= 1e-10


if __name__ == "__main__":
    main()
