"""Compare constant-size native cursor inspection with full sampler state snapshots."""

import argparse
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from pystan import _build
from pystan._checkpoint import digest
from pystan._continuation import snapshot_cursor
from pystan.compatibility import StanModel

from .memory_stress import MODEL


def measure(session, *, calls=100, repeats=3):
    """Measure paired read-only inspections; verify the exact native state is unchanged."""
    if calls < 1 or repeats < 1:
        raise ValueError("Positive inspection counts and repeats required")
    expected = session.cursor
    full = session.state
    if expected != snapshot_cursor(full, "sampler"):
        raise AssertionError("Native cursor differs from the full state")
    array_bytes = full.position.nbytes + full.inverse_metric.nbytes
    del full
    before = digest(session._native.checkpoint())
    results = []
    for repetition in range(repeats):
        # Alternate measurement order to limit warm-cache ordering effects.
        variants = ("state", "cursor") if repetition % 2 == 0 else ("cursor", "state")
        entry = {"repetition": repetition}
        for variant in variants:
            start = perf_counter()
            for _ in range(calls):
                value = getattr(session, variant)
            elapsed = perf_counter() - start
            if variant == "state":
                value = snapshot_cursor(value, "sampler")
            if value != expected:
                raise AssertionError("Inspection changed the continuation cursor")
            entry[variant + "_seconds"] = elapsed
        results.append(entry)
    if digest(session._native.checkpoint()) != before:
        raise AssertionError("Read-only cursor inspection changed the native checkpoint")
    state_seconds = median(row["state_seconds"] for row in results)
    cursor_seconds = median(row["cursor_seconds"] for row in results)
    return {
        "calls_per_repetition": calls,
        "repeats": repeats,
        "full_snapshot_array_bytes": array_bytes,
        "native_cursor_bytes": 40,
        "median_state_seconds_per_call": state_seconds / calls,
        "median_cursor_seconds_per_call": cursor_seconds / calls,
        "inspection_speedup": state_seconds / cursor_seconds,
        "runs": results,
        "checkpoint_sha256": before,
        "equivalence_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--diagonal-dimensions", nargs="+", type=int, default=[128, 4096, 16384])
    parser.add_argument("--dense-dimensions", nargs="+", type=int, default=[128, 1024, 2048])
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("cursors.json"))
    args = parser.parse_args()
    if min(*args.diagonal_dimensions, *args.dense_dimensions, args.calls, args.repeats) < 1:
        parser.error("Positive dimensions, calls and repeats required")
    home = args.stan_home or os.environ.get("PYSTAN_STAN_HOME")
    if home is None:
        home = _build.install_stan(
            Path(os.environ.get("PYSTAN_BENCH_HOME", ".cursor-bench")), prepare=False
        )
    model = StanModel(model_code=MODEL, stan_home=home, services="lazy", build_jobs=1)
    report = {
        "schema": 1,
        "status": "running",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "github_sha": os.getenv("GITHUB_SHA"),
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    try:
        for metric, dims in (
            ("diag_e", args.diagonal_dimensions),
            ("dense_e", args.dense_dimensions),
        ):
            for dim in dims:
                with model.sampler(
                    {"K": dim, "N": 0},
                    metric=metric,
                    initial=[0.1] * dim,
                    num_warmup=0,
                    seed=42,
                    stepsize=0.1,
                    max_depth=3,
                ) as session:
                    session.advance_leapfrogs(1)
                    result = measure(session, calls=args.calls, repeats=args.repeats)
                report["cases"].append({"dimension": dim, "metric": metric, **result})
                report["build"] = model.build_info
                publish()
        report["status"] = "ok"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        publish()


if __name__ == "__main__":
    main()
