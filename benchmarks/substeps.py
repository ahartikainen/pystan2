"""Paired same-build NUTS continuation benchmarks with exact output checks.

Separate Python per-transition overhead, in-memory continuation, and durable
journal I/O. Compile once outside the timed regions; compare all output and
final native state digests with ordinary Stan on the same host. RSS is sampled,
not an exact high-water mark, and includes the process's existing allocations.
"""

import argparse
import gc
import json
import os
import platform
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pystan import _build
from pystan._checkpoint import digest, read_checkpoint
from pystan._sampler_collection import _pack
from pystan.compatibility import CheckpointRetention, StanModel

from .checkpoints import _draw_digest, _measure
from .sampling import MODEL


def _phase(session, count, warmup, mode, size):
    """Return raw output, layout and number of internal calls (no timing here)."""

    def finish(n):
        return session._warmup(n, raw_fit=True) if warmup else session.advance(n)

    if mode == "ordinary":
        fit = finish(count)
        return fit.draws(), tuple(fit.column_names), tuple(fit.chain_ids), 0
    output = None
    calls = 0
    for i in range(count):
        if mode == "substeps":
            while True:
                states = session.advance_leapfrogs(size)
                calls += 1
                if all(state.trajectory_ready for state in states):
                    break
        fit = finish(1)
        raw = fit.draws()
        if output is None:
            output = np.empty((count, *raw.shape[1:]), dtype=raw.dtype)
        output[i] = raw[0]
    return output, tuple(fit.column_names), tuple(fit.chain_ids), calls


def _identity(warm, posterior, columns, chain_ids, payload):
    return {
        "chain_ids": list(chain_ids),
        "columns": list(columns),
        "warmup_sha256": _draw_digest(warm),
        "posterior_sha256": _draw_digest(posterior),
        "native_sha256": digest(payload),
        "posterior_leapfrogs": int(posterior[:, :, columns.index("n_leapfrog__")].sum()),
        "draw_bytes": int(warm.nbytes + posterior.nbytes),
        "completed_native_bytes": len(payload),
    }


def _direct(model, data, options, warmup, draws, mode, size, rss_interval):
    timings = {}
    session, timings["create"] = _measure(lambda: model.samplers(data, **options), rss_interval)
    with session:
        warm, timings["warmup"] = _measure(
            lambda: _phase(session, warmup, True, mode, size), rss_interval
        )
        posterior, timings["posterior"] = _measure(
            lambda: _phase(session, draws, False, mode, size), rss_interval
        )
        payload = _pack(session._sessions)
        assert warm[1:3] == posterior[1:3]
        identity = _identity(warm[0], posterior[0], posterior[1], posterior[2], payload)
    return {
        "variant": mode,
        "block_size": size,
        "timings": timings,
        "internal_calls": warm[3] + posterior[3],
        "identity": identity,
    }


def _journal(
    model,
    data,
    options,
    root,
    warmup,
    draws,
    size,
    rss_interval,
    *,
    mode="journal",
    checkpoint_interval=None,
):
    grouped = mode in {"journal-coalesced", "journal-coalesced-python"}
    compact = grouped or mode == "journal-compact"
    timings = {}
    run, timings["create"] = _measure(
        lambda: model.checkpoint_run(
            root,
            data,
            retention=CheckpointRetention(keep_last=2, keep_initial=False),
            compact_draws=compact,
            **options,
        ),
        rss_interval,
    )
    with run:
        if mode == "journal-coalesced":
            from pystan._continuation import supports_batch

            if not supports_batch(run._session):
                raise RuntimeError("Native batching benchmark requires rebuilt bridge and models")
        kwargs = dict(
            block_size=1,
            leapfrog_block_size=size,
            checkpoint_interval=checkpoint_interval if grouped else None,
            native_batch=mode != "journal-coalesced-python",
        )
        _, timings["warmup"] = _measure(lambda: run.warmup(**kwargs), rss_interval)
        _, timings["posterior"] = _measure(lambda: run.advance(draws, **kwargs), rss_interval)
        fit, timings["assemble"] = _measure(run.fit, rss_interval)
        payload = read_checkpoint(run.checkpoint_path)[1]
        identity = _identity(
            fit.draws(inc_warmup=True)[:warmup],
            fit.draws(),
            tuple(fit.column_names),
            tuple(fit.chain_ids),
            payload,
        )
        stats = run.storage()
        _, timings["verify"] = _measure(run.verify, rss_interval)
    return {
        "variant": mode,
        "block_size": size,
        "timings": timings,
        "storage": {**asdict(stats), "total_bytes": stats.total_bytes},
        "identity": identity,
    }


def _probe(model, data, options, warmup):
    """Sample raw serialized sizes at every leaf of one separate trajectory."""
    with model.samplers(data, **options) as session:
        session._warmup(warmup, raw_fit=True)
        base = len(_pack(session._sessions))
        sizes = []
        while True:
            states = session.advance_leapfrogs(1)
            sizes.append(len(_pack(session._sessions)))
            if all(state.trajectory_ready for state in states):
                break
        session.advance(1)
        return {
            "completed_bytes_before": base,
            "completed_bytes_after": len(_pack(session._sessions)),
            "partial_max_bytes": max(sizes),
            "partial_min_bytes": min(sizes),
            "observed_rounds": len(sizes),
        }


def benchmark(
    model,
    data,
    workdir,
    *,
    options,
    warmup=24,
    draws=40,
    block_sizes=(4, 16),
    repeats=3,
    schedule_seed=20261210,
    rss_interval=None,
    journals=True,
    journal_optimizations=False,
    checkpoint_interval=0.1,
):
    """Compare all variants in randomized order; fail if same-build digests differ."""
    if min(warmup, draws, repeats) < 1 or not block_sizes or any(b < 1 for b in block_sizes):
        raise ValueError("Positive warmup, draws, repeats and block sizes required")
    if len(set(block_sizes)) != len(block_sizes):
        raise ValueError("Duplicate block sizes")
    if rss_interval is not None and rss_interval <= 0:
        raise ValueError("rss_interval must be positive")
    if journal_optimizations and (
        not journals or not np.isfinite(checkpoint_interval) or checkpoint_interval <= 0
    ):
        raise ValueError(
            "Journal optimizations require journals and a positive finite checkpoint interval"
        )
    options = dict(options, algorithm="nuts", num_warmup=warmup)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    # Probe also prepares deferred native services before any timed region.
    probe = _probe(model, data, options, warmup)
    variants = [("ordinary", None), ("stepwise", None)]
    variants.extend(("substeps", b) for b in block_sizes)
    if journals:
        variants.extend([("journal-transition", None), *(("journal", b) for b in block_sizes)])
    if journal_optimizations:
        variants.extend(("journal-compact", b) for b in block_sizes)
        variants.extend(("journal-coalesced-python", b) for b in block_sizes)
        variants.extend(("journal-coalesced", b) for b in block_sizes)
    rng = np.random.default_rng(schedule_seed)
    entries = []
    for repetition in range(repeats):
        batch = []
        for order, index in enumerate(rng.permutation(len(variants))):
            mode, size = variants[index]
            gc.collect()
            with tempfile.TemporaryDirectory(dir=workdir, prefix="substep-bench-") as temp:
                if mode.startswith("journal"):
                    entry = _journal(
                        model,
                        data,
                        options,
                        Path(temp) / "run",
                        warmup,
                        draws,
                        size,
                        rss_interval,
                        mode=mode,
                        checkpoint_interval=checkpoint_interval,
                    )
                else:
                    entry = _direct(model, data, options, warmup, draws, mode, size, rss_interval)
            entry.update(repetition=repetition, order=order)
            batch.append(entry)
        baseline = next(entry["identity"] for entry in batch if entry["variant"] == "ordinary")
        for entry in batch:
            if entry["identity"] != baseline:
                raise AssertionError(
                    f"NUTS equivalence failed: {entry['variant']}, {entry['block_size']}"
                )
            entry["equivalence_passed"] = True
        entries.extend(batch)
    return {
        "settings": {
            "options": options,
            "warmup": warmup,
            "draws": draws,
            "repeats": repeats,
            "block_sizes": list(block_sizes),
            "schedule_seed": schedule_seed,
            "rss_interval_seconds": rss_interval,
            "journals": journals,
            "journal_optimizations": journal_optimizations,
            "checkpoint_interval_seconds": checkpoint_interval if journal_optimizations else None,
        },
        "probe": probe,
        "runs": entries,
        "all_equivalence_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--workdir", type=Path, default=Path(".substep-bench"))
    parser.add_argument("--output", type=Path, default=Path("substeps.json"))
    parser.add_argument("--dimensions", type=int, nargs="+", default=[8, 128])
    parser.add_argument("--generated", type=int, default=8)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=24)
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--metric", choices=["unit_e", "diag_e", "dense_e"], default="diag_e")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--schedule-seed", type=int, default=20261210)
    parser.add_argument("--rss-interval", type=float)
    parser.add_argument("--no-journals", action="store_true")
    parser.add_argument(
        "--journal-optimizations",
        action="store_true",
        help="compare compact, Python-coalesced and native-coalesced journals",
    )
    parser.add_argument("--checkpoint-interval", type=float, default=0.1)
    args = parser.parse_args()
    if min(args.dimensions) < 2 or min(args.generated, args.chains) < 1:
        parser.error("dimensions >= 2 and positive generated/chains required")
    if args.rss_interval is not None:
        try:
            import psutil  # noqa: F401
        except ImportError:
            parser.error("--rss-interval requires psutil")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": 1,
        "status": "running",
        "settings": vars(args),
        "cases": [],
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "github_sha": os.getenv("GITHUB_SHA"),
        },
    }

    def publish():
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    publish()
    try:
        home = args.stan_home or os.environ.get("PYSTAN_STAN_HOME")
        if home is None:
            base = Path(os.environ.get("PYSTAN_BENCH_HOME", ".substep-bench"))
            home = _build.install_stan(base / "substeps", prepare=False)
        model = StanModel(model_code=MODEL, stan_home=home, services="lazy", build_jobs=1)
        for dimension in args.dimensions:
            matrix = 0.8 ** np.abs(np.arange(dimension)[:, None] - np.arange(dimension))
            data = {"K": dimension, "N": args.generated, "L": np.linalg.cholesky(matrix)}
            options = dict(
                chains=args.chains,
                parallel_chains=args.chains,
                metric=args.metric,
                max_depth=args.max_depth,
                initial=[0.0] * dimension,
                seed=args.seed,
                stepsize=0.1,
                stepsize_jitter=0.1,
            )
            case = benchmark(
                model,
                data,
                args.workdir,
                options=options,
                warmup=args.warmup,
                draws=args.draws,
                block_sizes=args.block_sizes,
                repeats=args.repeats,
                schedule_seed=args.schedule_seed,
                rss_interval=args.rss_interval,
                journals=not args.no_journals,
                journal_optimizations=args.journal_optimizations,
                checkpoint_interval=args.checkpoint_interval,
            )
            report["cases"].append({"dimension": dimension, **case})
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
