"""Measure one full import+fit per wall sample, warmed batches separately."""

import hashlib
import json
import os
import platform
import subprocess as sp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import scipy
import statsmodels

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "target/empirical"
SCRIPTS = ROOT / "benchmarks"
BIN = ROOT / "target/release"
DATA = ROOT / "data"
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
R = os.environ.get("RSCRIPT", "Rscript")
RUNS = 9
COMMANDS = {
    "Rust": [BIN / "glmanova-bench", "--empirical"],
    "Clang": [ROOT / "target/interaction"],
    "NumPy": [sys.executable, SCRIPTS / "bench_numpy.py"],
    "R": [R, "--vanilla", SCRIPTS / "bench.R"],
    "Stata": [STATA, "-b", "do", SCRIPTS / "bench_stata.do"],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    WORK.mkdir(exist_ok=True, parents=True)
    s = pd.read_csv(DATA / "sipp1991_401k.csv")
    ff = pd.read_csv(DATA / "ff49_daily_2000_2026.csv.gz", index_col=0)
    assert s.shape == (9915, 14) and ff.shape == (6748, 49)
    assert ff.index.is_unique and ff.index.is_monotonic_increasing
    for name, d in [
        ("sipp", pd.DataFrame(dict(a=s.marr, b=s.e401, y=s.inc / 1000))),
        (
            "ff49",
            pd.DataFrame(
                dict(
                    a=np.repeat(np.arange(len(ff.columns)), len(ff)),
                    b=np.tile((ff.index >= 20200101).astype(int), len(ff.columns)),
                    y=ff.to_numpy().T.ravel(),
                )
            ),
        ),
    ]:
        d = d.sort_values(["a", "b"], kind="stable")
        assert np.isfinite(d.to_numpy()).all()
        path = WORK / (name + ".csv")
        d.to_csv(path, index=False)
        yield name, path, d


def call(engine, path, batches, reps, env):
    out = WORK / "stata.txt"
    if engine == "Stata":
        out.unlink(missing_ok=True)
    start = time.perf_counter_ns()
    proc = sp.run(
        [*COMMANDS[engine], path.name, str(batches), str(reps)],
        cwd=WORK,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    wall = (time.perf_counter_ns() - start) * 1e-6
    lines = proc.stdout.splitlines()
    if engine == "Stata":
        log = (WORK / "bench_stata.log").read_text()
        if "end of do-file" not in log or not out.exists():
            raise RuntimeError(log[-600:])
        lines = out.read_text().splitlines()
        lines.pop(0)
        assert "StataNow" in log[:250] and "SE" in log[:250]
    f, mse, df, de = map(float, lines[0].split())
    assert np.isfinite([f, mse, df, de]).all()
    times = list(map(float, lines[1:]))
    assert len(times) == batches and all(t > 0 for t in times)
    return dict(f=f, mse=mse, df=df, error_df=de), wall, times


def measure(name, path, d, env):
    small = name == "sipp"
    reps = dict(
        Rust=30000 if small else 1000,
        Clang=30000 if small else 1000,
        NumPy=1000 if small else 24,
        R=300 if small else 10,
        Stata=8 if small else 1,
    )
    results = {}
    for engine in COMMANDS:
        print(name, engine, flush=True)
        metrics, _, times = call(engine, path, RUNS, reps[engine], env)
        walls = []
        for _ in range(RUNS):
            check, wall, _ = call(engine, path, 0, 1, env)
            np.testing.assert_allclose(
                list(metrics.values()), list(check.values()), atol=1e-10, rtol=0
            )
            walls.append(wall)
        results[engine] = dict(
            metrics=metrics,
            reps=reps[engine],
            compute_ms=times,
            wall_ms=walls,
            compute_median_ms=median(times),
            wall_median_ms=median(walls),
        )
        rust = results["Rust"]
        result = results[engine]
        result["abs_diff"] = {
            k: abs(v - rust["metrics"][k]) for k, v in metrics.items()
        }
        result["compute_ratio"] = median(times) / rust["compute_median_ms"]
        result["wall_ratio"] = median(walls) / rust["wall_median_ms"]
        print(metrics, median(times), median(walls), result["abs_diff"], flush=True)
        assert max(result["abs_diff"].values()) <= 1e-10
    return dict(rows=len(d), input_sha256=sha(path), engines=results)


def command(*args):
    return sp.check_output(args, text=True, stderr=sp.STDOUT).strip().splitlines()[0]


def main():
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    result = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        runs=RUNS,
        warmup_fits=1,
        host=dict(
            cpu=command("sysctl", "-n", "machdep.cpu.brand_string"),
            cores=int(command("sysctl", "-n", "hw.physicalcpu")),
            ram_bytes=int(command("sysctl", "-n", "hw.memsize")),
            arch=platform.machine(),
            os=platform.platform(),
        ),
        versions=dict(
            rustc=command("rustc", "-V"),
            clang=command("clang", "--version"),
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
            R=command(R, "--version"),
            data_table=command(
                R, "--vanilla", "-e", "cat(as.character(packageVersion('data.table')))"
            ),
        ),
        flags=dict(rust=os.environ.get("RUSTFLAGS", ""), clang="-O3 -mcpu=native"),
        inputs={},
        workloads={},
    )
    for path in DATA.glob("*.csv*"):
        result["inputs"][path.name] = sha(path)
        assert sha(path) in (DATA / "MANIFEST.md").read_text()
    for name, path, d in inputs():
        result["workloads"][name] = measure(name, path, d, env)
    log = (WORK / "bench_stata.log").read_text().splitlines()
    result["versions"]["stata"] = " ".join(
        [
            "StataNow " + log[2].split("StataNow")[1].strip(),
            log[3].split()[-2].split("—")[0],
        ]
    )
    (WORK / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
