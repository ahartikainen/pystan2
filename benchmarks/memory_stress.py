"""Isolated-process memory stress tests for NUTS and checkpoint draw assembly.

The target has O(K) input/model storage, so dense metric and tree memory are
not confounded by a dense input covariance. Compile services in the parent;
measure each variant in a fresh process. Peak RSS includes Python/runtime
allocations and mapped files. Linux anonymous/file-backed RSS is sampled
separately. A sampled RSS ceiling is a guard, not a hard memory limit.
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread

import numpy as np

from pystan import _build
from pystan._checkpoint import digest, read_checkpoint
from pystan._sampler_collection import _pack
from pystan.compatibility import CheckpointRetention, StanModel

from .checkpoints import _draw_digest

MODEL = """
data { int<lower=1> K; int<lower=0> N; }
parameters { vector[K] beta; }
model { beta ~ std_normal(); }
generated quantities {
  vector[N] payload = rep_vector(beta[1] + normal_rng(0, 1), N);
}
"""
_MIB = 1024**2


def _memory(process):
    info = process.memory_info()
    result = {"rss_bytes": info.rss}
    # Linux separates anonymous working memory from file-backed pages. Reading
    # status is cheap; do not require platform-specific counters elsewhere.
    if sys.platform.startswith("linux"):
        fields = {"RssAnon:": "anonymous_bytes", "RssFile:": "file_bytes"}
        with open("/proc/self/status", encoding="ascii") as stream:
            for line in stream:
                key, _, value = line.partition("\t")
                if key in fields:
                    result[fields[key]] = int(value.split()[0]) * 1024
    return result


def _highwater(process):
    if sys.platform == "win32":
        return process.memory_info().peak_wset
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _measure(function, interval):
    import psutil

    process = psutil.Process()
    initial = _memory(process)
    maximum = initial.copy()
    stop = Event()

    def sample():
        while not stop.wait(interval):
            for key, value in _memory(process).items():
                maximum[key] = max(maximum.get(key, 0), value)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        result = function()
    finally:
        seconds = time.perf_counter() - start
        stop.set()
        thread.join()
    final = _memory(process)
    for key, value in final.items():
        maximum[key] = max(maximum.get(key, 0), value)
    return result, {
        "seconds": seconds,
        "start": initial,
        "end": final,
        "sampled_peak": maximum,
        "sampled_growth": {key: value - initial[key] for key, value in maximum.items()},
        "process_highwater_rss_bytes": _highwater(process),
    }


def _case(dimension, chains, metric, depth, *, warmup=0, draws=2, generated=0):
    return dict(
        dimension=dimension,
        chains=chains,
        metric=metric,
        depth=depth,
        warmup=warmup,
        draws=draws,
        generated=generated,
    )


def _plan(profile):
    if profile == "smoke":
        return [_case(16, 2, "diag_e", 3, warmup=4)], [
            _case(8, 2, "diag_e", 1, draws=8, generated=64)
        ]
    if profile == "standard":
        cases = [
            _case(128, 1, "diag_e", 6),
            _case(1024, 1, "diag_e", 6),
            _case(1024, 4, "diag_e", 6),
            _case(1024, 2, "unit_e", 8),
            _case(256, 2, "dense_e", 4),
            _case(512, 2, "dense_e", 4, warmup=16),
        ]
        return cases, [_case(16, 2, "diag_e", 1, draws=256, generated=4096)]
    if profile != "large":
        raise ValueError(f"Unknown memory stress profile: {profile}")
    cases = [
        *(_case(d, c, "diag_e", 6) for d in (1024, 4096, 16384) for c in (1, 4)),
        *(_case(4096, 2, "diag_e", depth) for depth in (4, 8, 10)),
        _case(4096, 2, "unit_e", 8),
        *(_case(d, 2, "dense_e", 4) for d in (256, 1024, 2048)),
        _case(4096, 4, "diag_e", 6, draws=64),
        _case(4096, 4, "diag_e", 5, warmup=24),
        _case(512, 2, "dense_e", 4, warmup=24),
    ]
    return cases, [
        _case(16, 4, "diag_e", 1, draws=128, generated=8192),
        _case(16, 4, "diag_e", 1, draws=1024, generated=8192),
    ]


def _data_options(case, seed):
    data = {"K": case["dimension"], "N": case["generated"]}
    options = dict(
        chains=case["chains"],
        parallel_chains=case["chains"],
        metric=case["metric"],
        max_depth=case["depth"],
        num_warmup=case["warmup"],
        seed=seed,
        initial=[0.0] * case["dimension"],
        stepsize=0.0005,
        adapt_init_buffer=5,
        adapt_term_buffer=5,
        adapt_window=5,
    )
    return data, options


def _identity(warmup, posterior, payload, *, raw=None):
    raw = posterior.draws() if raw is None else raw
    columns = posterior.column_names
    return {
        "posterior_sha256": _draw_digest(raw),
        "warmup_sha256": None if warmup is None else _draw_digest(warmup),
        "state_sha256": digest(payload),
        "completed_native_bytes": len(payload),
        "draw_shape": list(raw.shape),
        "draw_bytes": raw.nbytes,
        "chain_ids": list(posterior.chain_ids),
        "columns_sha256": digest(json.dumps(list(columns)).encode("utf-8")),
        "leapfrogs": int(raw[:, :, columns.index("n_leapfrog__")].sum()),
        "max_tree_depth": int(raw[:, :, columns.index("treedepth__")].max()),
    }


def _trajectory(model, case, variant, root, seed, block_size, interval):
    data, options = _data_options(case, seed)
    timings = {}
    session, timings["create"] = _measure(lambda: model.samplers(data, **options), interval)
    partial_max = 0
    partial_count = 0
    restores = 0
    initial_bytes = len(_pack(session._sessions))
    path = root / "partial.zip"
    # Use interior (not exclusively power-of-two) boundaries to sample
    # unfinished recursion frames at different tree levels.
    block_size = min(block_size, max(1, (1 << case["depth"]) // 4 - 1))

    def phase(count, warmup):
        nonlocal session, partial_max, partial_count, restores
        if variant == "ordinary":
            return session._warmup(count, raw_fit=True) if warmup else session.advance(count)
        output = None
        restored = False
        for i in range(count):
            # Bound loop iterations even if a future continuation bug stalls.
            for _ in range((1 << case["depth"]) + 1):
                states = session.advance_leapfrogs(block_size)
                ready = all(state.trajectory_ready for state in states)
                del states
                partial_count += 1
                partial_payload = _pack(session._sessions)
                raw_size = len(partial_payload)
                partial_max = max(partial_max, raw_size)
                # Restore an actual partial tree, including large dense states,
                # at least once per phase. Do not retain the old collection.
                if not ready and not restored:
                    expected_digest = digest(partial_payload)
                    del partial_payload
                    session.save(path, overwrite=True)
                    session.close()
                    session = None
                    gc.collect()
                    session = model.load_checkpoint(path)
                    if digest(_pack(session._sessions)) != expected_digest:
                        raise AssertionError("Restored partial payload changed")
                    restores += 1
                    restored = True
                else:
                    del partial_payload
                if ready:
                    break
            else:
                raise AssertionError("NUTS failed to complete within its tree bound")
            fit = session._warmup(1, raw_fit=True) if warmup else session.advance(1)
            if output is None:
                output = np.empty((count, *fit.draws().shape[1:]), dtype=np.float64, order="F")
            output[i] = fit.draws()[0]
            # Keep only arrays, not the tuning/metadata of each earlier fit.
            if i + 1 < count:
                del fit
        return output, fit

    try:
        warm = None
        if case["warmup"]:
            result, timings["warmup"] = _measure(lambda: phase(case["warmup"], True), interval)
            warm = result.draws() if variant == "ordinary" else result[0]
            del result
        result, timings["posterior"] = _measure(lambda: phase(case["draws"], False), interval)
        if variant == "ordinary":
            fit = result
            output = fit.draws()
        else:
            output, fit = result
        identity, timings["digest"] = _measure(
            lambda: _identity(warm, fit, _pack(session._sessions), raw=output), interval
        )
    finally:
        if session is not None:
            session.close()
    return dict(
        identity=identity,
        timings=timings,
        initial_native_bytes=initial_bytes,
        observed_partial_max_bytes=partial_max,
        partial_boundaries=partial_count,
        restores=restores,
        effective_leapfrog_block=block_size if variant == "substeps" else None,
    )


def _journal(model, case, root, seed, draw_block, interval, *, leapfrog_block=None):
    data, options = _data_options(case, seed)
    timings = {}
    run, timings["create"] = _measure(
        lambda: model.checkpoint_run(
            root / "journal",
            data,
            retention=CheckpointRetention(keep_last=2, keep_initial=False),
            **options,
        ),
        interval,
    )
    with run:
        if case["warmup"]:
            _, timings["warmup"] = _measure(
                lambda: run.warmup(block_size=draw_block, leapfrog_block_size=leapfrog_block),
                interval,
            )
        _, timings["write"] = _measure(
            lambda: run.advance(
                case["draws"], block_size=draw_block, leapfrog_block_size=leapfrog_block
            ),
            interval,
        )
        stats = run.storage()
        _, timings["verify"] = _measure(run.verify, interval)
        entry = dict(timings=timings, storage={**asdict(stats), "total_bytes": stats.total_bytes})
        if leapfrog_block is not None:
            fit, timings["assemble"] = _measure(run.fit, interval)
            warm = fit.draws(inc_warmup=True)[: case["warmup"]] if case["warmup"] else None
            entry["identity"], timings["digest"] = _measure(
                lambda: _identity(warm, fit, read_checkpoint(run.checkpoint_path)[1]), interval
            )
    return entry


def _mapped_path(array):
    """Follow ndarray views to their backing allocation without copying."""
    while isinstance(array, np.ndarray):
        if isinstance(array, np.memmap):
            return Path(array.filename).resolve() if array.filename else None
        array = array.base
    return None


def _assemble(model, root, variant, interval):
    timings = {}
    run, timings["resume"] = _measure(lambda: model.resume_run(root / "journal"), interval)
    with run:
        destination = root / "combined.npy" if variant == "assemble-mmap" else None
        fit, timings["assemble"] = _measure(lambda: run.fit(draws_path=destination), interval)
        identity, timings["digest"] = _measure(
            lambda: _identity(None, fit, read_checkpoint(run.checkpoint_path)[1]), interval
        )
        backing = _mapped_path(fit.draws())
        mapped = backing is not None
        if backing != (destination.resolve() if destination is not None else None):
            raise AssertionError("Unexpected result buffer backing")
        return dict(identity=identity, timings=timings, memory_mapped=mapped)


def _worker(request):
    import psutil

    case = request["case"]
    variant = request["variant"]
    root = Path(request["root"])
    model = StanModel(model_code=MODEL, stan_home=request["home"], services="lazy", build_jobs=1)
    # The parent's cache preparation avoids including native compilation in
    # the measured stages. Opening the cached model is still part of lifetime RSS.
    process = psutil.Process()
    initial = _memory(process)
    if variant in {"ordinary", "substeps"}:
        entry = _trajectory(
            model, case, variant, root, request["seed"], request["block_size"], request["interval"]
        )
    elif variant in {"journal", "journal-substeps"}:
        leapfrog_block = (
            None
            if variant == "journal"
            else min(request["block_size"], max(1, (1 << case["depth"]) // 4 - 1))
        )
        entry = _journal(
            model,
            case,
            root,
            request["seed"],
            request["draw_block"],
            request["interval"],
            leapfrog_block=leapfrog_block,
        )
    elif variant in {"assemble-memory", "assemble-mmap"}:
        entry = _assemble(model, root, variant, request["interval"])
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return {
        "variant": variant,
        "status": "ok",
        "pid": os.getpid(),
        "initial": initial,
        "process_highwater_rss_bytes": _highwater(process),
        **entry,
    }


def _isolated(request, timeout, rss_limit_mib):
    import psutil

    root = Path(request["root"])
    config = root / "worker.json"
    result = root / "worker-result.json"
    log = root / f"{request['variant']}.log"
    result.unlink(missing_ok=True)
    config.write_text(json.dumps(request), encoding="utf-8")
    start = time.monotonic()
    reason = None
    peak = 0
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.Popen(
            [sys.executable, "-m", "benchmarks.memory_stress", "--worker", str(config)],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            process = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    rss = process.memory_info().rss
                except psutil.NoSuchProcess:
                    break
                peak = max(peak, rss)
                if rss_limit_mib and rss > rss_limit_mib * _MIB:
                    reason = "sampled RSS ceiling exceeded"
                    break
                if time.monotonic() - start > timeout:
                    reason = "worker timeout"
                    break
                time.sleep(request["interval"])
        except psutil.NoSuchProcess:
            pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    if reason is None and proc.returncode == 0 and result.is_file():
        return {
            **json.loads(result.read_text(encoding="utf-8")),
            "parent_sampled_peak_rss_bytes": peak,
        }
    return {
        "variant": request["variant"],
        "status": "failed",
        "reason": reason or "worker failed",
        "returncode": proc.returncode,
        "parent_sampled_peak_rss_bytes": peak,
        "log_tail": log.read_text(encoding="utf-8", errors="replace")[-4000:],
    }


def _compare(entries):
    baseline = entries[0].get("identity")
    for entry in entries:
        if entry.get("status") == "failed":
            continue
        if entry["variant"] != "journal":
            entry["equivalence_passed"] = baseline is not None and entry.get("identity") == baseline
    return baseline is not None and all(
        entry.get("status") != "failed" and entry.get("equivalence_passed", True)
        for entry in entries
    )


def benchmark(
    home,
    workdir,
    output,
    *,
    profile="standard",
    seed=42,
    block_size=15,
    draw_block=32,
    interval=0.02,
    timeout=180,
    rss_limit_mib=2304,
):
    """Publish incremental results, including failures rather than dropping them."""
    if min(block_size, draw_block, interval, timeout) <= 0 or rss_limit_mib < 0:
        raise ValueError(
            "Positive block sizes/interval/timeout and nonnegative RSS ceiling required"
        )
    cases, assemblies = _plan(profile)
    workdir = Path(workdir).absolute()
    workdir.mkdir(parents=True, exist_ok=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    home = str(Path(home).absolute())
    report = {
        "schema": 1,
        "status": "running",
        "profile": profile,
        "settings": dict(
            seed=seed,
            block_size=block_size,
            draw_block=draw_block,
            sample_interval_seconds=interval,
            timeout_seconds=timeout,
            rss_limit_mib=rss_limit_mib,
        ),
        "environment": dict(
            platform=platform.platform(),
            python=platform.python_version(),
            numpy=np.__version__,
            stan=_build.STAN_VERSION,
            github_sha=os.getenv("GITHUB_SHA"),
            benchmark_sha256=digest(Path(__file__).read_bytes()),
            model_sha256=digest(MODEL.encode("utf-8")),
            blas_threads={
                name: os.getenv(name)
                for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
            },
        ),
        "cases": [],
    }

    def publish():
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(output)

    publish()
    try:
        model = StanModel(model_code=MODEL, stan_home=home, services="lazy", build_jobs=1)
        for metric in sorted({c["metric"] for c in cases} | {a["metric"] for a in assemblies}):
            with model.samplers({"K": 2, "N": 0}, chains=1, metric=metric, seed=seed):
                pass
        report["build"] = model.build_info
        del model
        trajectory_cases = []
        for case in cases:
            variants = ("ordinary", "substeps")
            if profile == "smoke" or (
                case["metric"] == "diag_e" and case["chains"] == 2 and case["depth"] == 4
            ):
                variants += ("journal-substeps",)
            trajectory_cases.append((case, variants))
        for case, variants in [
            *trajectory_cases,
            *((a, ("ordinary", "journal", "assemble-memory", "assemble-mmap")) for a in assemblies),
        ]:
            with tempfile.TemporaryDirectory(dir=workdir, prefix="memory-stress-") as temp:
                row = {"case": case, "runs": []}
                report["cases"].append(row)
                for variant in variants:
                    if variant.startswith("assemble") and any(
                        e["variant"] == "journal" and e.get("status") == "failed"
                        for e in row["runs"]
                    ):
                        row["runs"].append(
                            {"variant": variant, "status": "failed", "reason": "journal failed"}
                        )
                    else:
                        row["runs"].append(
                            _isolated(
                                dict(
                                    case=case,
                                    variant=variant,
                                    root=temp,
                                    home=home,
                                    seed=seed,
                                    block_size=block_size,
                                    draw_block=draw_block,
                                    interval=interval,
                                ),
                                timeout,
                                rss_limit_mib,
                            )
                        )
                    publish()
                row["equivalence_passed"] = _compare(row["runs"])
                publish()
        report["status"] = (
            "ok" if all(c["equivalence_passed"] for c in report["cases"]) else "failed"
        )
        return report
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan-home", type=Path)
    parser.add_argument("--workdir", type=Path, default=Path(".memory-stress"))
    parser.add_argument("--output", type=Path, default=Path("memory-stress.json"))
    parser.add_argument("--profile", choices=["smoke", "standard", "large"], default="standard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=15)
    parser.add_argument("--draw-block", type=int, default=32)
    parser.add_argument("--rss-interval", type=float, default=0.02)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--rss-limit-mib", type=int, default=2304)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        request = json.loads(args.worker.read_text(encoding="utf-8"))
        result = _worker(request)
        args.worker.with_name("worker-result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    try:
        import psutil  # noqa: F401
    except ImportError:
        parser.error("The memory benchmark requires psutil")
    home = args.stan_home or os.environ.get("PYSTAN_STAN_HOME")
    if home is None:
        base = Path(os.environ.get("PYSTAN_BENCH_HOME", ".memory-stress"))
        home = _build.install_stan(base / "memory-stress", prepare=False)
    report = benchmark(
        home,
        args.workdir,
        args.output,
        profile=args.profile,
        seed=args.seed,
        block_size=args.block_size,
        draw_block=args.draw_block,
        interval=args.rss_interval,
        timeout=args.timeout,
        rss_limit_mib=args.rss_limit_mib,
    )
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
