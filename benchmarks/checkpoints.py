"""Compare direct explicit sampling, full journals and rolling checkpoint retention."""

import argparse
import gc
import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread

import numpy as np

from pystan import _build
from pystan._checkpoint import read_checkpoint
from pystan.compatibility import CheckpointRetention, StanModel

from .sampling import MODEL


def _measure(function, rss_interval):
    """Wall time and optional sampled RSS (not an exact native high-water mark)."""
    stop = Event()
    worker = None
    if rss_interval is not None:
        import psutil

        process = psutil.Process()
        start_rss = process.memory_info().rss
        peak = start_rss

        def sample():
            nonlocal peak
            while not stop.wait(rss_interval):
                peak = max(peak, process.memory_info().rss)

        worker = Thread(target=sample, daemon=True)
        worker.start()
    start = time.perf_counter()
    try:
        result = function()
    finally:
        elapsed = time.perf_counter() - start
        if worker is not None:
            stop.set()
            worker.join()
    stats = {"seconds": elapsed}
    if worker is not None:
        end_rss = process.memory_info().rss
        peak = max(peak, end_rss)
        stats.update(
            rss_start_bytes=start_rss,
            rss_end_bytes=end_rss,
            rss_sampled_peak_bytes=peak,
            rss_sampled_growth_bytes=peak - start_rss,
        )
    return result, stats


def _draw_digest(array):
    # Stable row-major digest independent of storage order, with bounded copies.
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
    rows = max(1, (4 * 1024**2) // max(1, array[0].nbytes)) if len(array) else 1
    for start in range(0, len(array), rows):
        digest.update(np.ascontiguousarray(array[start : start + rows]))
    return digest.hexdigest()


def _identity(fit):
    return {
        "chain_ids": list(fit.chain_ids),
        "warmup": fit.num_draws_warmup,
        "posterior": fit.num_draws_sampling,
        "columns": list(fit.column_names),
        "warmup_sha256": _draw_digest(fit.draws(inc_warmup=True)[: fit.num_draws_warmup]),
        "posterior_sha256": _draw_digest(fit.draws()),
    }


def _storage(run):
    value = run.storage()
    return {**asdict(value), "total_bytes": value.total_bytes}


def _direct(model, data, root, options, warmup, draws, rss_interval):
    timings = {}
    session, timings["create"] = _measure(lambda: model.samplers(data, **options), rss_interval)
    with session:
        warm, timings["warmup"] = _measure(
            lambda: session._warmup(warmup, raw_fit=True), rss_interval
        )
        fit, timings["advance"] = _measure(lambda: session.advance(draws), rss_interval)
        expected = {
            "chain_ids": list(fit.chain_ids),
            "warmup": warmup,
            "posterior": draws,
            "columns": list(fit.column_names),
            "warmup_sha256": _draw_digest(warm.draws()),
            "posterior_sha256": _draw_digest(fit.draws()),
        }
        path = root / "direct.zip"
        _, timings["save"] = _measure(lambda: session.save(path), rss_interval)
        expected["state_sha256"] = hashlib.sha256(read_checkpoint(path)[1]).hexdigest()
    return {"variant": "direct", "timings": timings, "identity": expected}


def _journal(model, data, root, options, warmup, draws, block_size, policy, rss_interval):
    timings = {}
    directory = root / "journal"
    run, timings["create"] = _measure(
        lambda: model.checkpoint_run(directory, data, retention=policy, **options), rss_interval
    )
    with run:
        _, timings["warmup"] = _measure(lambda: run.warmup(block_size=block_size), rss_interval)
        _, timings["advance_first"] = _measure(
            lambda: run.advance(draws // 2, block_size=block_size), rss_interval
        )
    run, timings["resume"] = _measure(lambda: model.resume_run(directory), rss_interval)
    with run:
        _, timings["advance_second"] = _measure(
            lambda: run.advance(draws - draws // 2, block_size=block_size), rss_interval
        )
        before = _storage(run)
        fit, timings["fit_memory"] = _measure(run.fit, rss_interval)
        identity = _identity(fit)
        del fit
        gc.collect()
        fit, timings["fit_mmap"] = _measure(
            lambda: run.fit(draws_path=root / "fit.npy"), rss_interval
        )
        if _identity(fit) != identity:
            raise AssertionError("Memory-mapped result differs from the in-memory result")
        del fit
        gc.collect()
        identity["state_sha256"] = hashlib.sha256(
            read_checkpoint(run.checkpoint_path)[1]
        ).hexdigest()
        _, timings["verify"] = _measure(run.verify, rss_interval)
        _, timings["compact"] = _measure(
            lambda: run.compact(CheckpointRetention(keep_last=1, keep_initial=False)), rss_interval
        )
        after = _storage(run)
        _, timings["verify_compacted"] = _measure(run.verify, rss_interval)
        if _identity(run.fit()) != {k: v for k, v in identity.items() if k != "state_sha256"}:
            raise AssertionError("Compaction changed the committed draws")
        if (
            hashlib.sha256(read_checkpoint(run.checkpoint_path)[1]).hexdigest()
            != identity["state_sha256"]
        ):
            raise AssertionError("Compaction changed the latest native state")
    return {
        "variant": "rolling" if policy.keep_last is not None else "full",
        "block_size": block_size,
        "retention": asdict(policy),
        "timings": timings,
        "storage_before_compaction": before,
        "storage_after_compaction": after,
        "identity": identity,
    }


def benchmark(
    model,
    data,
    workdir,
    *,
    chains=2,
    warmup=40,
    draws=200,
    block_sizes=(10, 50),
    keep_last=2,
    repeats=2,
    seed=42,
    rss_interval=None,
):
    """Run exact-equivalence comparisons with one compiled model on one host."""
    if min(chains, warmup, repeats, keep_last) < 1 or draws < 2:
        raise ValueError(
            "Positive chains, warmup, repeats, keep_last and at least two draws required"
        )
    if not block_sizes or any(size < 1 for size in block_sizes):
        raise ValueError("Positive block sizes required")
    if rss_interval is not None and rss_interval <= 0:
        raise ValueError("rss_interval must be positive")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    options = dict(chains=chains, parallel_chains=chains, num_warmup=warmup, seed=seed)
    # Prepare any deferred native service before measuring wall times.
    with model.samplers(data, **options):
        pass
    runs = []
    variants = [
        (size, policy)
        for size in block_sizes
        for policy in (
            CheckpointRetention(),
            CheckpointRetention(keep_last=keep_last, keep_initial=False),
        )
    ]
    for repetition in range(repeats):
        with tempfile.TemporaryDirectory(dir=workdir, prefix="checkpoint-bench-") as temp:
            root = Path(temp)
            direct = _direct(model, data, root, options, warmup, draws, rss_interval)
            direct["repetition"] = repetition
            runs.append(direct)
            # Alternate execution order to reduce systematic full/rolling cache bias.
            order = variants if repetition % 2 == 0 else list(reversed(variants))
            for i, (size, policy) in enumerate(order):
                case = root / str(i)
                case.mkdir()
                entry = _journal(
                    model, data, case, options, warmup, draws, size, policy, rss_interval
                )
                if entry["identity"] != direct["identity"]:
                    raise AssertionError(
                        f"Checkpoint equivalence failed: {entry['variant']}, block {size}"
                    )
                entry["repetition"] = repetition
                entry["equivalence_passed"] = True
                runs.append(entry)
    return {
        "schema": 1,
        "settings": {
            "chains": chains,
            "warmup": warmup,
            "draws": draws,
            "block_sizes": list(block_sizes),
            "keep_last": keep_last,
            "repeats": repeats,
            "seed": seed,
            "rss_interval_seconds": rss_interval,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stan": _build.STAN_VERSION,
            "github_sha": os.getenv("GITHUB_SHA"),
        },
        "runs": runs,
        "all_equivalence_checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--workdir", type=Path, default=Path(".checkpoint-bench"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints.json"))
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--generated", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[10, 50])
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rss-interval", type=float, help="Sample process RSS; requires psutil")
    args = parser.parse_args()
    if args.dimension < 2 or args.generated < 1:
        parser.error("dimension >= 2 and generated >= 1 required")
    if args.rss_interval is not None:
        try:
            import psutil  # noqa: F401
        except ImportError:
            parser.error("--rss-interval requires psutil")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "settings": vars(args)}
    try:
        home = args.stan_home
        if home is None:
            base = Path(os.environ.get("PYSTAN_BENCH_HOME", ".checkpoint-bench"))
            home = _build.install_stan(base / "checkpoints", prepare=False)
        model = StanModel(model_code=MODEL, stan_home=home)
        matrix = 0.95 ** np.abs(np.arange(args.dimension)[:, None] - np.arange(args.dimension))
        data = {"K": args.dimension, "N": args.generated, "L": np.linalg.cholesky(matrix)}
        report.update(
            benchmark(
                model,
                data,
                args.workdir,
                chains=args.chains,
                warmup=args.warmup,
                draws=args.draws,
                block_sizes=args.block_sizes,
                keep_last=args.keep_last,
                repeats=args.repeats,
                seed=args.seed,
                rss_interval=args.rss_interval,
            )
        )
        report.update(
            status="ok",
            model={"dimension": args.dimension, "generated": args.generated},
            build=model.build_info,
        )
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
