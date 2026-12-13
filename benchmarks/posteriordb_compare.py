"""Paired, draw-resolved NUTS vs experimental SoftAbs RMHMC on PosteriorDB.

The plan is stdlib-only; sampling and reporting require the optional benchmark
packages. No reference draw is used for initialization or sampler adaptation.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

MANIFEST = Path(__file__).with_name("posteriordb_cases.json")


def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def json_write(path, data):
    """Publish completed records atomically; JSON contains no NaN/Infinity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def alpha_values(text):
    values = tuple(float(x.strip()) for x in text.split(","))
    if (
        not values
        or len(set(values)) != len(values)
        or any(not math.isfinite(x) or x <= 0 for x in values)
    ):
        raise ValueError("alphas must be distinct positive finite numbers")
    return values


def plan(target, selection, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    m = manifest()
    systems = {
        "linux": ["ubuntu-latest"],
        "windows": ["windows-2022"],
        "both": ["ubuntu-latest", "windows-2022"],
    }[target]
    jobs = [
        {"runner": runner, "case": case, "start": 0, "count": repeats}
        for runner in systems
        for case in m["selection"][selection]
    ]
    # Never split repetitions across runner instances: all algorithms and all
    # repetitions for one case/platform must share one allocated runner.
    if len(jobs) > 256:
        raise ValueError(f"{len(jobs)} matrix jobs exceed GitHub's 256 limit")
    return {"revision": m["revision"], "selection": selection, "repeats": repeats, "include": jobs}


class Database:
    """Read exact files from the pinned checkout or the original GitHub ZIP."""

    def __init__(self, path):
        self.path = Path(path)
        self.archive = None
        if self.path.is_file():
            self.archive = zipfile.ZipFile(self.path)
            roots = {
                n.split("posterior_database/", 1)[0] + "posterior_database/"
                for n in self.archive.namelist()
                if "posterior_database/" in n
            }
            if len(roots) != 1:
                self.archive.close()
                raise ValueError("Expected one posterior_database directory in ZIP")
            self.prefix = roots.pop()
        else:
            self.root = (
                self.path / "posterior_database"
                if (self.path / "posterior_database").is_dir()
                else self.path
            )

    def read(self, relative):
        return (
            self.archive.read(self.prefix + relative)
            if self.archive
            else (self.root / relative).read_bytes()
        )

    def close(self):
        if self.archive is not None:
            self.archive.close()


def nested_json(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = [n for n in z.namelist() if n.endswith(".json") and not n.endswith("/")]
        if len(files) != 1:
            raise ValueError("Expected one JSON member in a PosteriorDB archive")
        return json.loads(z.read(files[0]))


def load_case(database, name):
    import numpy as np

    spec = manifest()["cases"][name]
    raw = {}
    for path, digest in spec["sha256"].items():
        raw[path] = database.read(path)
        if hashlib.sha256(raw[path]).hexdigest() != digest:
            # Git for Windows may convert text to CRLF on checkout. Accept
            # only the byte-identical pinned blob after restoring LF.
            if (
                path.endswith(".stan")
                and hashlib.sha256(raw[path].replace(b"\r\n", b"\n")).hexdigest() == digest
            ):
                raw[path] = raw[path].replace(b"\r\n", b"\n")
            else:
                raise ValueError(f"PosteriorDB revision mismatch: {path}")
    code = raw[f"models/stan/{spec['model']}.stan"].decode("utf-8")
    data = nested_json(raw[f"data/data/{spec['dataset']}.json.zip"])
    chains = nested_json(raw[f"reference_posteriors/draws/draws/{spec['reference']}.json.zip"])
    if (
        not isinstance(chains, list)
        or not chains
        or not isinstance(chains[0], dict)
        or not chains[0]
    ):
        raise ValueError("Invalid reference chain collection")
    names = tuple(chains[0])
    if any(set(c) != set(names) for c in chains):
        raise ValueError("Reference chain schemas differ")
    ref = np.asarray([[c[k] for k in names] for c in chains], dtype=float).transpose(0, 2, 1)
    if ref.ndim != 3 or ref.shape[1] < 4 or not np.isfinite(ref).all():
        raise ValueError("Nonfinite or malformed reference draws")
    return code, data, names, ref, spec


def scalar_names(values):
    """Map Stan's one-based bracket notation, independent of flattening order."""
    import numpy as np

    out = {}
    for name, value in values.items():
        a = np.asarray(value)
        for index in np.ndindex(a.shape):
            key = name + ("[" + ",".join(str(i + 1) for i in index) + "]" if index else "")
            out[key] = index, name
    return out


def aligned_draws(values, names, shape):
    import numpy as np

    # values are structured (chain, draw, ...), not flattened chain order.
    index = scalar_names({k: np.asarray(v)[0, 0] for k, v in values.items()})
    result = np.stack(
        [np.asarray(values[index[k][1]])[(slice(None), slice(None), *index[k][0])] for k in names],
        axis=-1,
    )
    if result.shape != (*shape, len(names)) or not np.isfinite(result).all():
        raise ValueError("Invalid or nonfinite matched posterior draws")
    return result


def initial_positions(bound, chains, rng):
    import numpy as np

    positions, inits = [], []
    for _ in range(chains):
        for _attempt in range(100):
            q = rng.uniform(-0.5, 0.5, bound.num_params)
            try:
                lp, grad = bound.log_density_gradient(q)
                constrained = bound.constrain_params(q, seed=1)
                if (
                    np.isfinite(lp)
                    and np.isfinite(grad).all()
                    and all(np.isfinite(v).all() for v in constrained.values())
                ):
                    # Round-trip once, so both samplers start from the same
                    # representable constrained/unconstrained values.
                    q = bound.unconstrain_params(constrained)
                    positions.append(q)
                    inits.append(constrained)
                    break
            except (ValueError, RuntimeError, FloatingPointError):
                continue
        else:
            raise RuntimeError("Failed to find a finite shared initialization")
    return np.stack(positions), inits


def prefix_diagnostics(draws, stride=1):
    """Exact rank-normalized split bulk ESS and 5/95% tail ESS per prefix.

    The split estimators discard the central draw of odd-length prefixes.
    Denominators still count every retained draw, including rejections.
    No diagnostics are reported before 4 draws per chain or on constant traces.
    Use the NumPy/SciPy array backend directly: the top-level ArviZ 1.1 API
    is only exposed when the optional xarray integration is installed.
    """
    import numpy as np
    from arviz_stats.base import array_stats

    c, n, p = draws.shape
    if c < 2 or n < 4 or p < 1 or stride < 1:
        raise ValueError("Require >=2 chains, >=4 draws, >=1 scalar, positive stride")
    prefixes = np.array(sorted(set(range(1, n + 1, stride)) | {n}), dtype=int)
    bulk, tail = (np.full((len(prefixes), p), np.nan) for _ in range(2))
    for row, k in enumerate(prefixes):
        if k < 4:
            continue
        x = draws[:, :k]
        valid = np.isfinite(x).all(axis=(0, 1)) & (np.ptp(x, axis=(0, 1)) > 0)
        if not valid.any():
            continue
        v = x[:, :, valid]
        bulk[row, valid] = array_stats.ess(v, method="bulk", chain_axis=0, draw_axis=1)
        # A constant quantile indicator (e.g. all values tied at the maximum)
        # cannot establish tail exploration even if an ESS implementation
        # returns the nominal sample size for that constant indicator.
        lo, hi = np.quantile(v, [0.05, 0.95], axis=(0, 1))
        low_count = (v <= lo).sum(axis=(0, 1))
        high_count = (v <= hi).sum(axis=(0, 1))
        tail_ok = (low_count > 0) & (low_count < c * k) & (high_count > 0) & (high_count < c * k)
        tail[row, np.flatnonzero(valid)[tail_ok]] = (
            array_stats.ess(
                v[:, :, tail_ok], method="tail", prob=(0.05, 0.95), chain_axis=0, draw_axis=1
            )
            if tail_ok.any()
            else []
        )
    return prefixes, bulk, tail


def finite_number(x):
    value = float(x)
    return value if math.isfinite(value) else None


def final_diagnostics(draws, reference, names, bulk, tail):
    import numpy as np
    from arviz_stats.base import array_stats

    result = []
    for i, name in enumerate(names):
        x, ref = draws[:, :, i], reference[:, :, i]
        sd = ref.std(ddof=1)
        observed_sd = x.std(ddof=1)
        q = np.quantile(x, [0.05, 0.5, 0.95])
        rq = np.quantile(ref, [0.05, 0.5, 0.95])
        rhat = (
            array_stats.rhat(x, method="rank", chain_axis=0, draw_axis=1)
            if np.ptp(x) > 0
            else np.nan
        )
        result.append(
            dict(
                name=name,
                bulk_ess=finite_number(bulk[i]),
                tail_ess=finite_number(tail[i]),
                rhat=finite_number(rhat),
                mean=float(x.mean()),
                sd=float(observed_sd),
                reference_mean=float(ref.mean()),
                reference_sd=float(sd),
                mean_error_sd=finite_number((x.mean() - ref.mean()) / sd) if sd > 0 else None,
                sd_ratio=finite_number(observed_sd / sd) if sd > 0 else None,
                quantiles=q.tolist(),
                reference_quantiles=rq.tolist(),
                quantile_error_sd=((q - rq) / sd).tolist() if sd > 0 else None,
            )
        )
    return result


class MemoryMonitor:
    """Sample current-process RSS; not allocator bytes or an exact high-water mark."""

    def __enter__(self):
        import psutil

        self.process = psutil.Process()
        self.initial = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _poll(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def environment():
    from importlib.metadata import version

    import psutil

    import pystan.compatibility as pystan

    processor = os.getenv("PROCESSOR_IDENTIFIER") or platform.processor()
    if platform.system() == "Linux" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break
    return dict(
        platform=platform.platform(),
        os=platform.system(),
        python=platform.python_version(),
        cpu_count=getattr(os, "process_cpu_count", os.cpu_count)(),
        physical_cpus=psutil.cpu_count(logical=False),
        processor=processor,
        memory_bytes=psutil.virtual_memory().total,
        runner=os.getenv("RUNNER_OS"),
        runner_name=os.getenv("RUNNER_NAME"),
        runner_arch=os.getenv("RUNNER_ARCH"),
        image_os=os.getenv("ImageOS"),
        image_version=os.getenv("ImageVersion"),
        github_run_id=os.getenv("GITHUB_RUN_ID"),
        github_run_attempt=os.getenv("GITHUB_RUN_ATTEMPT"),
        github_sha=os.getenv("GITHUB_SHA"),
        pystan=pystan.__version__,
        stan=pystan.STAN_VERSION,
        math=pystan.MATH_VERSION,
        packages={p: version(p) for p in ("numpy", "arviz-stats", "scipy", "matplotlib", "psutil")},
        compiler=os.getenv("PYSTAN_CXX"),
        windows_profile=os.getenv("PYSTAN_WINDOWS_PROFILE"),
    )


def run_case(args):
    import numpy as np

    import pystan.compatibility as pystan

    if (
        args.repeats < 1
        or args.repeat_start < 0
        or args.chains < 2
        or args.draws < 4
        or args.warmup < 1
        or args.prefix_stride < 1
    ):
        raise ValueError("Invalid repetitions, chains, warmup, draws or prefix stride")
    if args.parallel_chains not in (1, args.chains):
        raise ValueError(
            "Use serial chains or run all chains concurrently for interpretable timing"
        )
    alphas = alpha_values(args.alphas)
    if args.parallel_chains > (getattr(os, "process_cpu_count", os.cpu_count)() or 1):
        print("WARNING: chain concurrency exceeds reported logical CPU count", flush=True)
    methods = {"NUTS": None, **{f"SoftAbs alpha={a}": a for a in alphas}}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        chains=args.chains,
        draws=args.draws,
        warmup=args.warmup,
        parallel_chains=args.parallel_chains,
        alphas=list(alphas),
        target_accept=args.target_accept,
        seed=args.seed,
        prefix_stride=args.prefix_stride,
        n_steps=[3, 7],
        max_step_size=1.0,
        build_profile=args.build_profile,
        rmhmc_workers=1,
        nuts_metric="diag_e",
    )
    job = dict(
        case=args.case,
        revision=manifest()["revision"],
        start=args.repeat_start,
        count=args.repeats,
        settings=config,
        environment=environment(),
        # Unique per invocation in one process on one runner, not a purported
        # globally stable physical host identifier.
        runner_instance=uuid.uuid4().hex,
        methods=list(methods),
        build={},
        status="running",
    )
    json_write(out / "job.json", job)
    try:
        db = Database(args.database)
        try:
            code, data, names, reference, spec = load_case(db, args.case)
        finally:
            db.close()
    except Exception as exc:
        job.update(status="data_error", error=str(exc), traceback=traceback.format_exc())
        json_write(out / "job.json", job)
        return False
    job["source"] = spec
    models = {}
    for derivative in ("first", "third"):
        started = time.perf_counter()
        try:
            model = pystan.StanModel(
                model_code=code,
                derivatives=derivative,
                services="lazy",
                build_profile=args.build_profile,
                build_jobs=1,
            )
            if derivative == "first":
                model._service_library(
                    "nuts"
                )  # finish deferred compile outside any timed replicate
            models[derivative] = model
            job["build"][derivative] = {
                "status": "ok",
                "seconds": time.perf_counter() - started,
                "info": model.build_info,
            }
        except Exception as exc:
            job["build"][derivative] = {
                "status": "error",
                "seconds": time.perf_counter() - started,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        json_write(out / "job.json", job)
    if not models:
        job["status"] = "build_error"
        json_write(out / "job.json", job)
        return False
    try:
        bound = next(iter(models.values())).bind(data, seed=1)
    except Exception as exc:
        job.update(status="binding_error", error=str(exc), traceback=traceback.format_exc())
        json_write(out / "job.json", job)
        return False
    try:
        job["dimension"] = bound.num_params
        if not bound.num_params:
            raise ValueError("No free unconstrained parameters")
        # Compare reference variables against deterministic parameter + TP metadata.
        from pystan.fit import _Layout, _legacy_name

        layout, _ = _Layout.from_metadata(
            bound._native.metadata, (), save_transformed=True, save_generated=False
        )
        available = {_legacy_name(name) for name in layout.flat}
        matched = [name for name in names if name in available]
        omitted = [name for name in names if name not in available]
        # Constant reference outputs do not have a meaningful mixing ESS or SD-scaled error.
        constant = [name for name in matched if np.ptp(reference[:, :, names.index(name)]) == 0]
        matched = [name for name in matched if name not in constant]
        job["coverage"] = dict(
            reference_scalars=len(names),
            matched=matched,
            missing=omitted,
            constant_reference=constant,
            full=not omitted and not constant,
        )
        json_write(out / "job.json", job)
        if not matched:
            raise ValueError(
                "No nonconstant reference scalar is present in deterministic model output"
            )
        ref = reference[:, :, [names.index(n) for n in matched]]
        np.savez_compressed(out / "reference.npz", names=np.asarray(matched), draws=ref)
        successful = True
        for rep in range(args.repeat_start, args.repeat_start + args.repeats):
            # Stable across sharding, platforms, and added alpha configurations.
            case_seed = int.from_bytes(hashlib.sha256(args.case.encode()).digest()[:4], "little")
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, case_seed, rep]))
            positions, inits = initial_positions(bound, args.chains, rng)
            seed = int(rng.integers(1, 2**31))
            order = list(methods)
            rng.shuffle(order)
            for method in order:
                alpha = methods[method]
                variant = "first" if alpha is None else "third"
                tag = f"run-{rep:05d}-" + ("nuts" if alpha is None else f"softabs-{alpha}")
                record = dict(
                    case=args.case,
                    repetition=rep,
                    method=method,
                    alpha=alpha,
                    seed=seed,
                    order=order.index(method),
                    runner=job["environment"]["os"],
                    runner_instance=job["runner_instance"],
                    initial_sha256=hashlib.sha256(positions.astype("<f8").tobytes()).hexdigest(),
                    status="running",
                    settings=config,
                    revision=job["revision"],
                    dimension=bound.num_params,
                    coverage=job["coverage"],
                )
                json_write(out / (tag + ".json"), record)
                try:
                    if variant not in models:
                        raise RuntimeError(f"{variant} model build failed; see job.json")
                    print(f"{args.case} repeat {rep + 1}: {method}", flush=True)
                    model = models[variant]
                    common = dict(
                        chains=args.chains,
                        iter_warmup=args.warmup,
                        iter_sampling=args.draws,
                        seed=seed,
                        parallel_chains=args.parallel_chains,
                        draw_timing=True,
                    )
                    with MemoryMonitor() as memory:
                        start = time.perf_counter()
                        if alpha is None:
                            fit = model.sample(
                                data,
                                **common,
                                inits=inits,
                                metric="diag_e",
                                threads_per_chain=1,
                                control={"adapt_delta": args.target_accept},
                                save_transformed=True,
                                save_generated=False,
                                save_warmup=False,
                                refresh=0,
                            )
                        else:
                            fit = model.sample_rmhmc(
                                data,
                                **common,
                                initial_position=positions,
                                alpha=alpha,
                                n_steps=(3, 7),
                                step_size="auto",
                                target_accept=args.target_accept,
                                batch_workers=1,
                                include_transformed=True,
                            )
                        elapsed = time.perf_counter() - start
                    np.testing.assert_allclose(
                        fit.initial_unconstrained, positions, rtol=1e-8, atol=1e-9
                    )
                    if alpha is None:
                        values = {k: np.swapaxes(fit.variable(k), 0, 1) for k in fit.variable_names}
                        stats = {k: np.swapaxes(v, 0, 1) for k, v in fit.method_variables().items()}
                        diagnostics = dict(
                            divergences=int(stats["divergent__"].sum()),
                            leapfrog_steps=int(stats["n_leapfrog__"].sum()),
                            acceptance_mean=float(stats["accept_stat__"].mean()),
                            solver_failures=None,
                            max_tree_depth=int(stats["treedepth__"].max()),
                        )
                    else:
                        values, stats = fit.posterior, fit.sample_stats
                        failures, counts = np.unique(
                            stats["failure"][stats["failure"] != ""], return_counts=True
                        )
                        diagnostics = dict(
                            divergences=int(stats["diverging"].sum()),
                            proposed_leapfrog_steps=int(stats["n_steps"].sum()),
                            acceptance_mean=float(stats["acceptance_rate"].mean()),
                            rejection_rate=float(1 - stats["accepted"].mean()),
                            solver_failures={
                                str(k): int(v) for k, v in zip(failures, counts, strict=True)
                            },
                            implicit_iterations=int(stats["implicit_iterations"].sum()),
                            evaluation_requests={
                                k: int(v.sum()) for k, v in fit.evaluation_counts.items()
                            },
                            final_step_sizes=fit.final_step_size.tolist(),
                            initial_step_sizes=fit.initial_step_sizes.tolist(),
                        )
                        stats = {**stats, **fit.evaluation_counts}
                    draws = aligned_draws(values, matched, (args.chains, args.draws))
                    timing = fit.draw_timing
                    diag_start = time.perf_counter()
                    prefixes, bulk, tail = prefix_diagnostics(draws, args.prefix_stride)
                    final = final_diagnostics(draws, ref, matched, bulk[-1], tail[-1])
                    diagnostic_seconds = time.perf_counter() - diag_start
                    denom = (
                        timing.chain_seconds if args.parallel_chains == 1 else timing.wall_seconds
                    )
                    record.update(
                        status="ok",
                        call_seconds=elapsed,
                        warmup_chain_seconds=float(
                            (timing.sampling_start - timing.first_transition).sum()
                        ),
                        sampling_chain_seconds=float(timing.chain_seconds[-1]),
                        sampling_wall_seconds=float(timing.wall_seconds[-1]),
                        warmup_inclusive_wall_seconds=float(timing.warmup_inclusive_seconds[-1]),
                        primary_time="chain_seconds"
                        if args.parallel_chains == 1
                        else "wall_seconds",
                        diagnostic_seconds=diagnostic_seconds,
                        rss_initial_bytes=memory.initial,
                        rss_peak_sampled_bytes=memory.peak,
                        diagnostics=diagnostics,
                        final=final,
                        data_file=tag + ".npz",
                    )
                    np.savez_compressed(
                        out / record["data_file"],
                        names=np.asarray(matched),
                        draws=draws,
                        initial=positions,
                        first_transition=timing.first_transition,
                        sampling_start=timing.sampling_start,
                        draw_completed=timing.completed,
                        prefixes=prefixes,
                        bulk=bulk,
                        tail=tail,
                        primary_seconds=denom,
                        chain_seconds=timing.chain_seconds,
                        wall_seconds=timing.wall_seconds,
                        warmup_inclusive_seconds=timing.warmup_inclusive_seconds,
                        **{f"stat_{k}": v for k, v in stats.items()},
                    )
                    print(
                        f"  sampling call {elapsed:.3f}s; diagnostic computation {diagnostic_seconds:.3f}s",
                        flush=True,
                    )
                    del fit, values, stats, draws
                except Exception as exc:
                    successful = False
                    record.update(status="error", error=str(exc), traceback=traceback.format_exc())
                    print(f"  ERROR: {exc}", flush=True)
                json_write(out / (tag + ".json"), record)
        job["status"] = "ok" if successful else "partial_error"
        return successful
    except Exception as exc:
        job.update(status="error", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        bound.close()
        json_write(out / "job.json", job)


def curve_rows(record, arrays):
    import numpy as np

    n = arrays["prefixes"]
    total = record["settings"]["chains"] * n
    idx = n - 1
    primary = arrays["primary_seconds"][idx]
    base = dict(
        case=record["case"],
        runner=record["runner"],
        runner_instance=record["runner_instance"],
        method=record["method"],
        repetition=record["repetition"],
    )
    for j, k in enumerate(n):
        row = dict(
            base,
            draws_per_chain=int(k),
            total_draws=int(total[j]),
            seconds=float(primary[j]),
            chain_seconds=float(arrays["chain_seconds"][idx[j]]),
            wall_seconds=float(arrays["wall_seconds"][idx[j]]),
            warmup_inclusive_seconds=float(arrays["warmup_inclusive_seconds"][idx[j]]),
        )
        for kind in ("bulk", "tail"):
            vals = arrays[kind][j]
            row[f"{kind}_valid_scalars"] = int(np.isfinite(vals).sum())
            for statistic, value in (("min", np.min(vals)), ("median", np.median(vals))):
                key = f"{kind}_{statistic}"
                row[key] = finite_number(value)
                row[key + "_per_second"] = (
                    finite_number(value / primary[j]) if primary[j] > 0 else None
                )
                row[key + "_per_draw"] = finite_number(value / total[j])
        yield row


class CsvSink:
    """Append rows with a stable schema without retaining the whole campaign."""

    def __init__(self, path):
        self.path = path
        self.handle = None
        self.writer = None

    def __enter__(self):
        return self

    def write(self, rows):
        for row in rows:
            if self.writer is None:
                self.handle = self.path.open("w", encoding="utf-8", newline="")
                self.writer = csv.DictWriter(self.handle, fieldnames=list(row))
                self.writer.writeheader()
            self.writer.writerow(row)

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.close()


def write_csv(path, rows):
    with CsvSink(path) as sink:
        sink.write(rows)


def plot_curves(groups, out):
    """All repetitions, median and empirical 10--90% band; no interpolation of ESS."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def band(ax, x, y, color, label):
        y = np.asarray(y, dtype=float)
        # Show bands only for prefixes observed and finite in every successful run.
        valid = np.isfinite(y).all(axis=0)
        if valid.any():
            lo, mid, hi = np.full((3, len(x)), np.nan)
            lo[valid], mid[valid], hi[valid] = np.quantile(y[:, valid], [0.1, 0.5, 0.9], axis=0)
            ax.plot(x, mid, color=color, label=f"{label} (n={len(y)})", lw=1.8)
            ax.fill_between(x, lo, hi, where=valid, color=color, alpha=0.2)

    for (runner, case), methods in groups.items():
        for metric in ("bulk_min", "bulk_median", "tail_min", "tail_median"):
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
            for m, (method, runs) in enumerate(sorted(methods.items())):
                color = plt.get_cmap("tab10")(m % 10)
                for col, suffix in enumerate(("", "_per_second", "_per_draw")):
                    key = metric + suffix
                    for axis, xkey in ((axes[0, col], "total_draws"), (axes[1, col], "seconds")):
                        x = [np.asarray([r[xkey] for r in run], dtype=float) for run in runs]
                        y = [np.asarray([r[key] for r in run], dtype=float) for run in runs]
                        for xx, yy in zip(x, y, strict=True):
                            axis.plot(xx, yy, color=color, alpha=0.12, lw=0.65)
                        if xkey == "total_draws" and all(np.array_equal(x[0], xx) for xx in x):
                            band(axis, x[0], y, color, method)
                        elif xkey == "seconds":
                            low, high = max(xx[0] for xx in x), min(xx[-1] for xx in x)
                            if 0 < low < high:
                                grid = np.geomspace(low, high, 240)
                                # Last available prefix at or before each time, never extrapolate.
                                held = [
                                    yy[np.searchsorted(xx, grid, side="right") - 1]
                                    for xx, yy in zip(x, y, strict=True)
                                ]
                                band(axis, grid, held, color, method)
            for col, title in enumerate(("ESS", "ESS/s", "ESS/n")):
                for row in range(2):
                    ax = axes[row, col]
                    ax.set_title(title)
                    ax.set_ylabel(title)
                    ax.set_xlabel(
                        "Total retained draws across chains" if row == 0 else "Sampling time (s)"
                    )
                    ax.grid(alpha=0.2)
                    if row == 1:
                        ax.set_xscale("log")
                    if col == 1:
                        # Make both samplers visible even when ESS/s differs by orders of magnitude.
                        ax.set_yscale("log", nonpositive="mask")
                    if col == 2:
                        ax.axhline(1, color="0.5", lw=0.8, ls="--")
                    if ax.get_legend_handles_labels()[0]:
                        ax.legend(fontsize=8)
            fig.suptitle(
                f"{case} | {runner} | {metric.replace('_', ' ')}\nIndividual runs, median and empirical 10–90% range; matched reference scalars"
            )
            stem = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{runner}-{case}-{metric}")
            fig.savefig(out / f"{stem}.png", dpi=140)
            plt.close(fig)


def report(input_dir, out):
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    records, jobs, paths = [], [], {}
    for path in sorted(input_dir.rglob("job.json")):
        jobs.append(json.loads(path.read_text(encoding="utf-8")))
    # Reject mixed-host campaigns rather than pooling timings from different
    # runners or matching a NUTS record to a different RMHMC invocation.
    instances = {}
    for job in jobs:
        key = (job["environment"]["os"], job["case"])
        if key in instances:
            raise ValueError(f"Multiple jobs for {key}; all repetitions must share one runner")
        instances[key] = job["runner_instance"]
    seen, settings_seen, pair_seen = set(), {}, {}
    for path in sorted(input_dir.rglob("run-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (record["runner"], record["case"], record["method"], record["repetition"])
        if instances.get(key[:2]) != record["runner_instance"]:
            raise ValueError(f"Runner instance mismatch for {key}")
        pair_key = (*key[:2], key[-1])
        pair_identity = (record["seed"], record["initial_sha256"])
        if pair_seen.setdefault(pair_key, pair_identity) != pair_identity:
            raise ValueError(f"Paired seed/initialization mismatch for {pair_key}")
        fingerprint = json.dumps(
            [record["revision"], record["settings"], record["coverage"]], sort_keys=True
        )
        if settings_seen.setdefault(key[:2], fingerprint) != fingerprint:
            raise ValueError(f"Incompatible campaigns for {key[:2]}")
        if key in seen:
            raise ValueError(f"Duplicate repetition: {key}")
        seen.add(key)
        records.append({k: v for k, v in record.items() if k != "final"})
        if record["status"] == "ok":
            paths.setdefault(key[:2], []).append(path)
    summary = []
    metrics = (
        "bulk_min",
        "bulk_min_per_second",
        "bulk_min_per_draw",
        "tail_min",
        "tail_min_per_second",
        "tail_min_per_draw",
        "seconds",
    )
    with (
        CsvSink(out / "prefix-curves.csv") as curve_sink,
        CsvSink(out / "final-parameters.csv") as final_sink,
        CsvSink(out / "paired-final-ratios.csv") as pair_sink,
    ):
        for (runner, case), files in paths.items():
            methods = {}
            for path in files:
                record = json.loads(path.read_text(encoding="utf-8"))
                with np.load(path.parent / record["data_file"], allow_pickle=False) as arrays:
                    curve = list(curve_rows(record, arrays))
                curve_sink.write(curve)
                methods.setdefault(record["method"], []).append(curve)
                final_sink.write(
                    dict(
                        case=case,
                        runner=runner,
                        runner_instance=record["runner_instance"],
                        method=record["method"],
                        repetition=record["repetition"],
                        **p,
                    )
                    for p in record["final"]
                )
            plot_curves({(runner, case): methods}, out)
            baseline = {run[-1]["repetition"]: run[-1] for run in methods.get("NUTS", [])}
            for method, runs in methods.items():
                final_rows = [run[-1] for run in runs]
                item = dict(
                    runner=runner,
                    case=case,
                    runner_instance=instances[(runner, case)],
                    method=method,
                    successful_repetitions=len(runs),
                )
                for metric in metrics:
                    vals = [row[metric] for row in final_rows if row[metric] is not None]
                    item[metric + "_valid"] = len(vals)
                    for label, prob in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
                        item[metric + "_" + label] = (
                            float(np.quantile(vals, prob)) if vals else None
                        )
                summary.append(item)
                if method == "NUTS":
                    continue
                for current in final_rows:
                    ref = baseline.get(current["repetition"])
                    if ref is None:
                        continue
                    pair = dict(
                        runner=runner,
                        case=case,
                        runner_instance=instances[(runner, case)],
                        method=method,
                        repetition=current["repetition"],
                    )
                    for key in metrics:
                        a, b = current[key], ref[key]
                        pair[key + "_ratio_to_nuts"] = (
                            a / b if a is not None and b is not None and b > 0 else None
                        )
                    pair_sink.write([pair])
    write_csv(out / "summary.csv", summary)
    expected = {
        (j["environment"]["os"], j["case"], m, r)
        for j in jobs
        for m in j["methods"]
        for r in range(j["start"], j["start"] + j["count"])
    }
    plans = [json.loads(p.read_text(encoding="utf-8")) for p in input_dir.rglob("plan.json")]
    missing_jobs = []
    for p in plans:
        for j in p["include"]:
            system = "Windows" if j["runner"].startswith("windows") else "Linux"
            if not any(
                (k["environment"]["os"], k["case"], k["start"], k["count"])
                == (system, j["case"], j["start"], j["count"])
                for k in jobs
            ):
                missing_jobs.append(j)
    complete = (
        bool(records)
        and all(r["status"] == "ok" for r in records)
        and not (expected - seen)
        and not missing_jobs
        and all(j["status"] == "ok" for j in jobs)
    )
    json_write(
        out / "report.json",
        dict(
            jobs=jobs,
            runs=records,
            summary=summary,
            missing_repetitions=sorted(expected - seen),
            missing_jobs=missing_jobs,
            status="complete" if complete else "incomplete",
        ),
    )
    print(
        f"{len(records)} runs, {sum(r['status'] == 'ok' for r in records)} successful; {len(expected - seen)} missing repetitions, {len(missing_jobs)} missing jobs",
        flush=True,
    )
    return complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--target", choices=("linux", "windows", "both"), default="both")
    p.add_argument("--selection", choices=("pilot", "ten", "reference50", "all"), default="pilot")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--database", type=Path, required=True)
    r.add_argument("--case", choices=tuple(manifest()["cases"]), required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--repeat-start", type=int, default=0)
    r.add_argument("--repeats", type=int, default=10)
    r.add_argument("--chains", type=int, default=4)
    r.add_argument("--parallel-chains", type=int, default=1)
    r.add_argument("--warmup", type=int, default=200)
    r.add_argument("--draws", type=int, default=500)
    r.add_argument("--alphas", default="1")
    r.add_argument("--prefix-stride", type=int, default=1)
    r.add_argument("--target-accept", type=float, default=0.8)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument(
        "--build-profile", choices=("fast-build", "balanced", "fast-runtime"), default="balanced"
    )
    s = sub.add_parser("report")
    s.add_argument("--input", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = plan(args.target, args.selection, args.repeats)
        json_write(args.output, result)
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("matrix=" + json.dumps({"include": result["include"]}) + "\n")
        print(f"Planned {len(result['include'])} jobs")
    elif args.command == "run":
        if not run_case(args):
            return 1
    elif not report(args.input, args.output):
        print(
            "Incomplete benchmark campaign; see report.json for missing or failed runs",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
