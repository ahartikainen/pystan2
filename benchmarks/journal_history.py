"""Measure draw consolidation and incremental verification of committed journals."""

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from pystan import _build
from pystan._checkpoint import digest, read_checkpoint
from pystan.compatibility import CheckpointRetention, StanModel

from .checkpoints import _draw_digest, _storage
from .memory_stress import MODEL


def _timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter() - start


def _identity(fit):
    return {
        "warmup_sha256": _draw_digest(fit.draws(inc_warmup=True)[: fit.num_draws_warmup]),
        "posterior_sha256": _draw_digest(fit.draws()),
        "chain_ids": list(fit.chain_ids),
        "columns": list(fit.column_names),
    }


def _allocated_draw_bytes(root):
    paths = list(root.glob("*/draws.npz")) + list((root / "draw-segments").glob("pack-*.bin"))
    stats = [path.stat() for path in paths]
    if not all(hasattr(s, "st_blocks") for s in stats):
        return None
    # POSIX st_blocks is counted in 512-byte units. This is not a measure of
    # filesystem metadata, directory entries, compression or shared extents.
    return sum(s.st_blocks * 512 for s in stats)


def _inspect(run, expected, repeats):
    count = run.status.committed_blocks + 1
    assert run.verify() == count
    timings = {name: [] for name in ("verify_full", "verify_incremental", "fit", "tail")}
    for repetition in range(repeats):
        modes = (False, True) if repetition % 2 == 0 else (True, False)
        for incremental in modes:
            verified, elapsed = _timed(run.verify, incremental=incremental)
            if verified != count:
                raise AssertionError("Verification generation count changed")
            timings["verify_incremental" if incremental else "verify_full"].append(elapsed)
        fit, elapsed = _timed(run.fit)
        if _identity(fit) != expected:
            raise AssertionError("Journal result differs from the ordinary reference")
        timings["fit"].append(elapsed)
        column = fit.column_names[-1]
        tail, elapsed = _timed(run.posterior_tail, column, 16)
        for i, chain in enumerate(fit.chain_ids):
            np.testing.assert_array_equal([v for _, v in tail[chain]], fit.draws()[-16:, i, -1])
        timings["tail"].append(elapsed)
        del fit
    return {
        "storage": _storage(run),
        "draw_allocated_bytes": _allocated_draw_bytes(run.directory),
        "timings_seconds": timings,
        "median_seconds": {name: median(values) for name, values in timings.items()},
    }


def measure(
    model,
    data,
    root,
    options,
    *,
    blocks=128,
    draws_per_block=4,
    max_blocks=32,
    max_bytes=64 * 1024**2,
    repeats=3,
):
    """Use one journal before/after relocation and an independent ordinary run."""
    if min(draws_per_block, repeats, max_bytes) < 1 or min(blocks, max_blocks) < 2:
        raise ValueError("Positive counts and at least two blocks required")
    warmup = options.get("num_warmup", 0)
    draws = blocks * draws_per_block
    root = Path(root)
    with model.samplers(data, **options) as ordinary:
        warm = ordinary._warmup(warmup, raw_fit=True).draws() if warmup else None
        fit = ordinary.advance(draws)
        posterior = fit.draws()
        expected = {
            "warmup_sha256": _draw_digest(warm if warmup else posterior[:0]),
            "posterior_sha256": _draw_digest(posterior),
            "chain_ids": list(fit.chain_ids),
            "columns": list(fit.column_names),
        }
        del fit, posterior, warm
        path = ordinary.save(root / "reference.zip")
        state = digest(read_checkpoint(path)[1])
        path.unlink()
        fit = ordinary.advance(draws_per_block)
        extra = fit.draws().copy()
        del fit
        path = ordinary.save(root / "extended.zip")
        extended_state = digest(read_checkpoint(path)[1])
        path.unlink()
    directory = root / "journal"
    with model.checkpoint_run(
        directory,
        data,
        compact_draws=True,
        retention=CheckpointRetention(keep_last=2, keep_initial=False),
        **options,
    ) as run:
        if warmup:
            run.warmup(block_size=draws_per_block)
        _, create_seconds = _timed(run.advance, draws, block_size=draws_per_block)
        if digest(read_checkpoint(run.checkpoint_path)[1]) != state:
            raise AssertionError("Initial journal native state differs from reference")
    run, reopen_before = _timed(model.resume_run, directory)
    with run:
        before = _inspect(run, expected, repeats)
        _, consolidation = _timed(run.consolidate_draws, max_blocks=max_blocks, max_bytes=max_bytes)
        if digest(read_checkpoint(run.checkpoint_path)[1]) != state:
            raise AssertionError("Consolidation changed native checkpoint")
    run, reopen_after = _timed(model.resume_run, directory)
    with run:
        after = _inspect(run, expected, repeats)
        run.advance(draws_per_block, block_size=draws_per_block)
        verified, incremental_append = _timed(run.verify, incremental=True)
        _, full_append = _timed(run.verify)
        actual = run.fit()
        np.testing.assert_array_equal(actual.draws()[-draws_per_block:], extra)
        if _draw_digest(actual.draws()[:-draws_per_block]) != expected["posterior_sha256"]:
            raise AssertionError("Consolidated historical output changed after continuation")
        if digest(read_checkpoint(run.checkpoint_path)[1]) != extended_state:
            raise AssertionError("Resumed native state differs from reference")
        if verified != run.status.committed_blocks + 1:
            raise AssertionError("Appended generations not verified")
    return {
        "blocks": blocks,
        "draws_per_block": draws_per_block,
        "max_blocks": max_blocks,
        "max_bytes": max_bytes,
        "repeats": repeats,
        "create_seconds": create_seconds,
        "before": {**before, "reopen_seconds": reopen_before},
        "after": {**after, "reopen_seconds": reopen_after},
        "consolidation_seconds": consolidation,
        "append_verification_seconds": {"incremental": incremental_append, "full": full_append},
        "checkpoint_sha256": state,
        "extended_checkpoint_sha256": extended_state,
        "identity": expected,
        "equivalence_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--generated", nargs="+", type=int, default=[0, 4096])
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--draws-per-block", type=int, default=4)
    parser.add_argument("--max-blocks", type=int, default=32)
    parser.add_argument("--max-segment-mib", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("journal-history.json"))
    args = parser.parse_args()
    if (
        min(args.generated) < 0
        or min(args.blocks, args.max_blocks) < 2
        or min(args.draws_per_block, args.max_segment_mib, args.repeats) < 1
    ):
        parser.error("Invalid benchmark sizes")
    home = args.stan_home or os.environ.get("PYSTAN_STAN_HOME")
    if home is None:
        home = _build.install_stan(
            Path(os.environ.get("PYSTAN_BENCH_HOME", ".journal-bench")), prepare=False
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
    try:
        for n in args.generated:
            with tempfile.TemporaryDirectory(prefix="pystan-journal-history-") as temporary:
                case = measure(
                    model,
                    {"K": 8, "N": n},
                    temporary,
                    dict(
                        chains=2,
                        parallel_chains=2,
                        num_warmup=4,
                        max_depth=3,
                        initial=[0.1] * 8,
                        seed=42,
                    ),
                    blocks=args.blocks,
                    draws_per_block=args.draws_per_block,
                    max_blocks=args.max_blocks,
                    max_bytes=args.max_segment_mib * 1024**2,
                    repeats=args.repeats,
                )
            report["cases"].append({"generated": n, **case})
            report["build"] = model.build_info
        report["status"] = "ok"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
