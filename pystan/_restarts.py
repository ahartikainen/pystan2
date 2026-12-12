"""Independent optimizer and ADVI restarts, never implicitly pooled."""

from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np

from ._cancel import CancellationToken, bind_cancel, check_cancel
from ._progress import DrawBatch, HistoryBatch, ProgressReporter
from .fit import StanOptimization, StanVariational


class InferenceRuns(Mapping):
    """Ordered independent fits, keyed by one-based run ID.

    This is not a posterior fit: approximate draws from different restarts
    must not be concatenated and reported as MCMC chains.
    """

    def __init__(self, fits, *, seed):
        from .model import _int

        self._fits = tuple(fits)
        self.seed = _int(seed, "seed", 0, 2**32 - 1)
        if not self._fits:
            raise ValueError("An inference run collection cannot be empty")
        first = self._fits[0]
        if not isinstance(first, StanOptimization | StanVariational):
            raise TypeError("Run collections require optimization or ADVI results")
        self.method = first.method
        for fit in self._fits:
            if (
                type(fit) is not type(first)
                or fit.method != first.method
                or fit.model_code != first.model_code
                or fit.data != first.data
                or getattr(fit, "jacobian", None) != getattr(first, "jacobian", None)
                or any(
                    fit.metadata.get(key) != first.metadata.get(key)
                    for key in ("model_fingerprint", "data_fingerprint")
                )
            ):
                raise ValueError("Run collection results have incompatible models or methods")
        if len({fit.seed for fit in self._fits}) != len(self._fits):
            raise ValueError("Restart seeds must be distinct")

    def __getitem__(self, run_id):
        if not isinstance(run_id, int) or isinstance(run_id, bool) or not 1 <= run_id <= len(self):
            raise KeyError(run_id)
        return self._fits[run_id - 1]

    def __iter__(self):
        return iter(range(1, len(self) + 1))

    def __len__(self):
        return len(self._fits)

    @property
    def seeds(self):
        return tuple(fit.seed for fit in self._fits)

    @property
    def scores(self):
        """Objectives or last recorded ELBO estimates; None if unavailable."""
        if self.method == "optimize":
            return {i: fit.lp for i, fit in self.items()}
        return {
            i: float(fit.history_array[-1, 2])
            if fit.history_array is not None and len(fit.history_array)
            else None
            for i, fit in self.items()
        }

    @property
    def best_run(self):
        """ID of the largest finite objective among converged optimizers only."""
        if self.method != "optimize":
            raise ValueError("ADVI runs have noisy ELBO estimates; no automatic best fit")
        valid = [(i, f.lp) for i, f in self.items() if f.converged and np.isfinite(f.lp)]
        if not valid:
            raise ValueError("No converged optimizer with a finite objective")
        return max(valid, key=lambda pair: pair[1])[0]

    @property
    def best(self):
        return self[self.best_run]

    def to_datatree(self):
        """One independent labeled result group per run."""
        import xarray as xr

        tree = xr.DataTree(xr.Dataset(attrs={"method": self.method, "base_seed": self.seed}))
        for i, fit in self.items():
            tree[f"run_{i}"] = fit.to_datatree()
        return tree

    def save(self, path, **kwargs):
        from ._result_io import save_result

        return save_result(self, path, **kwargs)

    def to_netcdf(self, path, *, engine="h5netcdf", overwrite=False):
        return self.save(path, format="netcdf", engine=engine, overwrite=overwrite)

    def to_zarr(self, path, *, zarr_format=3, overwrite=False):
        return self.save(path, format="zarr", zarr_format=zarr_format, overwrite=overwrite)


class _CancelGroup:
    def __init__(self, tokens):
        self.tokens = tokens

    def request(self):
        for token in self.tokens:
            token.request()


def _restart_seeds(seed, count):
    """Draw unique uint32 Stan seeds before dispatch, independent of scheduling."""
    rng = np.random.default_rng(seed)
    result, seen = [], set()
    while len(result) < count:
        value = int(rng.integers(1, 2**32, dtype=np.uint64))
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def run_restarts(
    model,
    method,
    data=None,
    *,
    runs=4,
    parallel_runs=None,
    seed=None,
    inits="random",
    threads=1,
    progress=False,
    on_history=None,
    on_draws=None,
    on_trace=None,
    history_directory=None,
    draws_directory=None,
    evaluation_directory=None,
    state_directory=None,
    cancel_token=None,
    **kwargs,
):
    """Dispatch independent services, forwarding all user callbacks on this thread."""
    import json

    from .model import _inits, _int, _json_mapping, _seed, _workers

    count = _int(runs, "runs", 1)
    threads = _int(threads, "threads", 1)
    if parallel_runs is not None:
        parallel_runs = _int(parallel_runs, "parallel_runs", -1)
        if parallel_runs == 0:
            raise ValueError("parallel_runs must be positive or -1")
    workers = _workers(parallel_runs, count, threads)
    if getattr(model, "_opencl", False):
        if threads != 1 or (parallel_runs not in (None, -1) and workers != 1):
            raise ValueError("OpenCL currently requires serial restarts and threads=1")
        workers = 1
    if on_history is not None and not callable(on_history):
        raise TypeError("on_history must be callable")
    if on_trace is not None and not callable(on_trace):
        raise TypeError("on_trace must be callable")
    if on_draws is not None and (method != "vi" or not callable(on_draws)):
        raise TypeError("on_draws requires a callable and VI restarts")
    if draws_directory is not None and method != "vi":
        raise ValueError("draws_directory is only available for VI restarts")
    if method != "vi" and (state_directory is not None or kwargs.get("state_path") is not None):
        raise ValueError("state_directory is only available for VI restarts")
    if method != "optimize" and (
        evaluation_directory is not None or kwargs.get("evaluation_path") is not None
    ):
        raise ValueError("evaluation_directory is only available for optimization restarts")
    directories = {}
    for key, directory in (
        ("history_path", history_directory),
        ("draws_path", draws_directory),
        ("evaluation_path", evaluation_directory),
        ("state_path", state_directory),
    ):
        if count > 1 and kwargs.get(key) is not None:
            raise ValueError(f"Use {key.removesuffix('_path')}_directory for multiple restarts")
        if directory is not None:
            if kwargs.get(key) is not None:
                raise ValueError(f"Specify either {key} or its directory")
            directories[key] = Path(directory).expanduser().resolve()
    if len(set(directories.values())) != len(directories):
        raise ValueError("Inference output directories must be distinct")
    check_cancel(cancel_token)
    base_seed = _seed(seed)
    seeds = _restart_seeds(base_seed, count)
    ids = list(range(1, count + 1))
    # Resolve callable inits on the calling thread, including legacy chain_id.
    initial = [
        json.loads(encoded) if radius == 2.0 else radius
        for encoded, radius in _inits(inits, ids, 2.0)
    ]
    data = _json_mapping(data)
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=False)
    tokens = [CancellationToken() for _ in ids]
    group = _CancelGroup(tokens)
    reporter = ProgressReporter(progress, ids, None, method=method)
    mailbox = SimpleQueue()
    results = [None] * count

    def run(index):
        tokens[index].check()
        run_id = index + 1

        def publish(event):
            mailbox.put(replace(event, chain_id=run_id))

        def publish_history(batch):
            mailbox.put(replace(batch, run_id=run_id))

        def publish_trace(batch):
            mailbox.put(("trace", replace(batch, run_id=run_id)))

        options = dict(kwargs)
        if on_trace is not None:
            options["on_trace"] = publish_trace
        for key, path in directories.items():
            options[key] = path / f"run_{run_id:04d}.npy"
        if on_draws is not None:

            def publish_draws(batch):
                mailbox.put(replace(batch, chain_id=run_id))

            options["on_draws"] = publish_draws
        return getattr(model, method)(
            data,
            **options,
            inits=initial[index],
            seed=seeds[index],
            threads=threads,
            cancel_token=tokens[index],
            progress=publish if reporter.enabled else False,
            on_history=publish_history if on_history is not None else None,
        )

    def drain():
        while True:
            try:
                item = mailbox.get_nowait()
            except Empty:
                return
            if isinstance(item, tuple) and item[0] == "trace":
                on_trace(item[1])
            elif isinstance(item, HistoryBatch):
                on_history(item)
            elif isinstance(item, DrawBatch):
                on_draws(item)
            else:
                reporter.update(item)

    try:
        with bind_cancel(cancel_token, group), ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run, index): index for index in range(count)}
            pending = set(futures)
            try:
                while pending:
                    done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    drain()
                    for future in done:
                        results[futures[future]] = future.result()
                drain()
            except BaseException as exc:
                group.request()
                for future in futures:
                    future.cancel()
                if any(f.done() and not f.cancelled() and f.exception() is exc for f in futures):
                    wait(futures)
                    drain()
                raise
    finally:
        reporter.close()
    return InferenceRuns(results, seed=base_seed)
