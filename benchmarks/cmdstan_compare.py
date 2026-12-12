"""Paired same-host PyStan/CmdStanPy timings; memory is sampled process-tree RSS."""

import argparse
import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np

from .calibration import MODELS


def measured(function):
    """Record wall time and approximate peak RSS including living children."""
    import psutil

    process = psutil.Process()
    stop = Event()
    peaks = []

    def rss():
        total = 0
        for item in [process, *process.children(recursive=True)]:
            try:
                total += item.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        peaks.append(total)

    rss()
    baseline = peaks[0]

    def poll():
        while not stop.wait(0.02):
            rss()

    thread = Thread(target=poll)
    thread.start()
    start = time.perf_counter()
    try:
        result = function()
    finally:
        seconds = time.perf_counter() - start
        stop.set()
        thread.join()
        rss()
    return result, {
        "seconds": seconds,
        "baseline_rss_bytes": baseline,
        "peak_tree_rss_bytes": max(peaks),
    }


def run(root, *, repeats=3, seed=42, draws=500, warmup=500, chains=2):
    import cmdstanpy

    import pystan.compatibility as pystan

    if min(repeats, draws, warmup, chains) < 1:
        raise ValueError("All sizes must be positive")
    # Separate model source identities across invocations so that an earlier
    # model-specific object is not mistaken for an uncached build.
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = {"N": 100, "y": np.random.default_rng(seed).normal(0.4, 1, 100).tolist()}
    common = dict(
        chains=chains, parallel_chains=chains, iter_warmup=warmup, iter_sampling=draws, seed=seed
    )
    with tempfile.TemporaryDirectory(prefix="paired-model-", dir=root) as tmp:
        tmp = Path(tmp)
        path = tmp / "compare.stan"
        code = MODELS["normal"] + "\n// unique comparison " + tmp.name + "\n"
        path.write_text(code, encoding="utf-8")
        stan_home = pystan.install_stan(prepare=False)
        if Path(cmdstanpy.cmdstan_path()).resolve() == stan_home:
            raise ValueError("CmdStan comparison requires its own separate installation")
        # Each interface has its own tree. Neither toolchain is guaranteed cold.
        # PyStan's model cache can still reuse translated code.
        model, build_py = measured(lambda: pystan.StanModel(file=str(path), build_jobs=2))
        other, build_cmd = measured(lambda: cmdstanpy.CmdStanModel(stan_file=str(path)))
        _, warm_py = measured(lambda: pystan.StanModel(file=str(path), build_jobs=2))
        _, warm_cmd = measured(lambda: cmdstanpy.CmdStanModel(stan_file=str(path)))
        records = []
        order_rng = random.Random(seed)
        for rep in range(repeats):
            order = ["pystan", "cmdstanpy"]
            order_rng.shuffle(order)
            for backend in order:
                if backend == "pystan":
                    fit, inference = measured(lambda: model.sample(data, **common))
                    values, access = measured(fit.draws)
                    mu = fit.stan_variable("theta")
                    csv_bytes = None  # no CSV written by the timed inference
                else:
                    fit, inference = measured(
                        lambda: other.sample(
                            data=data,
                            **common,
                            sig_figs=17,
                            refresh=warmup + draws,
                            show_progress=False,
                            output_dir=str(tmp),
                        )
                    )
                    values, access = measured(fit.draws)
                    mu = fit.stan_variable("theta")
                    csv_bytes = sum(Path(p).stat().st_size for p in fit.runset.csv_files)
                records.append(
                    {
                        "repeat": rep,
                        "backend": backend,
                        "inference": inference,
                        "draw_access": access,
                        "array_bytes": values.nbytes,
                        "csv_bytes": csv_bytes,
                        "posterior_mean": float(np.mean(mu)),
                        "posterior_sd": float(np.std(mu, ddof=1)),
                    }
                )
                del fit, values, mu
        return {
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "cpus": os.cpu_count(),
                "pystan": pystan.__version__,
                "cmdstanpy": cmdstanpy.__version__,
                "cmdstan": str(cmdstanpy.cmdstan_version()),
                "pystan_build": model.build_info,
            },
            "settings": common,
            "build_order": ["pystan", "cmdstanpy"],
            "first_build": {"pystan": build_py, "cmdstanpy": build_cmd},
            "reopen": {"pystan": warm_py, "cmdstanpy": warm_cmd},
            "analytic": {"mean": sum(data["y"]) / (data["N"] + 1), "sd": (data["N"] + 1) ** -0.5},
            "records": records,
            "limitations": [
                "RSS sampled every 20 ms; shared pages may be counted multiple times",
                "First builds use separate upstream trees and are not necessarily cold",
                "CmdStanPy may load draws as part of sampling; report both inference and access",
                "Identical model, seed and budgets do not guarantee identical RNG consumption",
            ],
        }


def report_markdown(report):
    import statistics

    lines = [
        "# Paired backend benchmark",
        "",
        "| Backend | Median inference (s) | Median draw access (s) | Median peak tree RSS (MiB) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for backend in ("pystan", "cmdstanpy"):
        rows = [r for r in report["records"] if r["backend"] == backend]
        med = statistics.median
        lines.append(
            f"| {backend} | {med(r['inference']['seconds'] for r in rows):.4f} | {med(r['draw_access']['seconds'] for r in rows):.4f} | {med(r['inference']['peak_tree_rss_bytes'] for r in rows) / 2**20:.1f} |"
        )
    lines.extend(
        [
            "",
            "These are measured results for this host and configuration, not general speedup claims.",
            "",
            *["- " + x for x in report["limitations"]],
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/paired-cmdstan"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("reports/cmdstan-comparison.json"))
    args = parser.parse_args()
    report = run(
        args.root, repeats=args.repeats, draws=args.draws, warmup=args.warmup, chains=args.chains
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.output.with_suffix(".md").write_text(report_markdown(report), encoding="utf-8")
