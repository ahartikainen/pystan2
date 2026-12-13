import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pystan.compatibility import StanModel


@pytest.fixture(scope="module")
def fake_model(tmp_path_factory):
    native = pytest.importorskip("pystan._native")
    base = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("native_fixture")
    library = root / (
        "model.dll"
        if os.name == "nt"
        else "model.dylib"
        if sys.platform == "darwin"
        else "model.so"
    )
    if os.name == "nt":
        from pystan import _toolchain as tc

        env = tc.toolchain_environment()
        compiler = tc.tool(tc.family(tc.profile()), env)
        obj = root / "fixture.obj"
        subprocess.run(
            [
                compiler,
                "/nologo",
                "/std:c++17",
                "/EHsc",
                "/MD",
                "/I" + str(base / "pystan/_cpp"),
                "/c",
                str(base / "tests/fake_plugin.cpp"),
                "/Fo" + str(obj),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run(
            [tc.tool("link", env), "/NOLOGO", "/DLL", "/OUT:" + str(library), str(obj)],
            cwd=root,
            env=env,
            check=True,
        )
    else:
        compiler = shutil.which(
            os.environ.get("PYSTAN_CXX", "clang++" if sys.platform == "darwin" else "g++")
        )
        if not compiler:
            pytest.skip("No C++ fixture compiler")
        flags = ["-dynamiclib", "-fPIC"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                *flags,
                "-I",
                str(base / "pystan/_cpp"),
                str(base / "tests/fake_plugin.cpp"),
                "-o",
                str(library),
            ],
            check=True,
        )
    lib = native.Library(str(library))
    model = object.__new__(StanModel)
    model.model_code = "fixture"
    model.model_name = "fixture"
    model._library = lib
    return model


@pytest.mark.bridge
def test_parallel_bridge(fake_model):
    fit = fake_model.sample(
        chains=3,
        iter_warmup=7,
        iter_sampling=13,
        thin=3,
        save_warmup=True,
        parallel_chains=3,
        seed=21,
    )
    assert fit.draws().shape == (5, 3, 8)
    assert fit.draws(inc_warmup=True).shape == (8, 3, 8)
    for chain in range(3):
        np.testing.assert_array_equal(
            fit.draws()[:, chain, -1], (chain + 1) * 10000 + 700 + np.arange(3, 8)
        )
    assert fit.get_adaptation_info() == ["Step size = 1\n"] * 3
    serial = fake_model.sample(
        chains=3,
        iter_warmup=7,
        iter_sampling=13,
        thin=3,
        save_warmup=True,
        parallel_chains=1,
        seed=21,
    )
    np.testing.assert_array_equal(fit.draws(), serial.draws())


@pytest.mark.bridge
def test_legacy_bridge(fake_model):
    fit = fake_model.sampling(chains=2, iter=20, warmup=8, thin=3, n_jobs=2, seed=1)
    assert fit.num_draws_warmup == 3
    assert fit.num_draws_sampling == 4
    assert fit["x"].shape == (4, 2)
    assert fake_model.optimizing()["x"] == 10200
    with pytest.raises(ValueError, match="metric"):
        fake_model.sampling(control={"metric": "unknown"})
    with pytest.raises(ValueError):
        fake_model.sample(chains=0)


@pytest.mark.bridge
def test_bound_model(fake_model):
    bound = fake_model.bind(seed=3)
    assert bound.num_params == 1
    assert bound.unconstrained_param_names == ("x",)
    assert bound.log_prob([2.0]) == -2
    lp, grad, hess = bound.log_density_hessian(np.array([2.0]))
    assert lp == -2
    np.testing.assert_array_equal(grad, [-2])
    np.testing.assert_array_equal(hess, [[-1]])
    np.testing.assert_array_equal(bound.unconstrain_params({"x": 2.0}), [2])
    assert bound.constrain_params([3.0]) == {"x": 3.0}
    with pytest.raises(ValueError, match="shape"):
        bound.log_density_gradient([1, 2])
    assert fake_model.sample_external(lambda m: m.log_prob([2.0])) == -2
    fit = fake_model.sample(chains=1, iter_warmup=0, iter_sampling=2)
    assert fit.log_prob([2.0]) == -2
    np.testing.assert_array_equal(fit.grad_log_prob([2.0]), [-2])
    np.testing.assert_array_equal(fit.constrain_pars([2.0]), [2])
    np.testing.assert_array_equal(fit.unconstrain_pars({"x": 2.0}), [2])


@pytest.mark.bridge
def test_approximation_interfaces(fake_model):
    result = fake_model.optimize(algorithm="Newton", jacobian=True)
    assert result.create_inits() == {"x": 10200}
    assert result.jacobian is True
    assert result["par"] == result.stan_variables()
    vi = fake_model.variational(output_samples=10)
    assert vi.draws().shape == (10, 1, 4)
    assert vi.method == "advi_meanfield"
    assert vi.variational_mean == {"x": 10300}
    assert vi.stan_variable("x")[0] == 10301
    assert "lp" not in vi._groups()["sample_stats"]
    assert len(fake_model.vb(output_samples=10)["sampler_params"][0]) == 10
    laplace = fake_model.laplace_sample(mode=result, draws=8)
    assert laplace.draws().shape == (8, 1, 3)
    assert set(laplace.extract(permuted=True)) == {"x"}
    assert laplace.to_datatree().posterior.attrs["inference_method"] == "laplace"
    pathfinder = fake_model.pathfinder(num_draws=10, num_elbo_draws=5)
    assert pathfinder.draws().shape == (10, 1, 4)
    gq = fake_model.generate_quantities(previous_fit=pathfinder, seed=3)
    assert gq.column_names == ("x",)
    np.testing.assert_array_equal(gq.stan_variable("x"), pathfinder.stan_variable("x"))
    assert fake_model.pathfinder(num_paths=2, save_history=True).history.path.size == 4
    with pytest.raises(ValueError, match="Jacobian"):
        fake_model.laplace_sample(mode=result, jacobian=False)


@pytest.mark.bridge
def test_live_draws_and_progress(fake_model):
    import threading

    thread = threading.get_ident()
    events, batches = [], []

    def on_draws(batch):
        assert threading.get_ident() == thread
        assert not batch.values.flags.writeable
        batches.append(batch)

    fit = fake_model.sample(
        chains=3,
        iter_warmup=7,
        iter_sampling=13,
        thin=3,
        save_warmup=True,
        progress=events.append,
        on_draws=on_draws,
    )
    for c in range(3):
        chain = c + 1
        parts = [b for b in batches if b.chain_id == chain]
        np.testing.assert_array_equal(
            np.concatenate([b.values for b in parts]), fit.draws(inc_warmup=True)[:, c, :]
        )
        assert parts[0].start == 0
        assert parts[-1].stop == 8
        assert parts[0].warmup_rows == 3
        assert any(e.chain_id == chain and e.phase == "done" and e.completed == 20 for e in events)


@pytest.mark.bridge
def test_thread_budget(fake_model):
    from pystan.model import _workers

    assert _workers(2, 4, 3) == 2
    assert _workers(None, 4, 2**30) == 1
    with pytest.raises(ValueError, match="threads_per_chain"):
        fake_model.sample(threads_per_chain=0)
    fit = fake_model.sample(chains=2, iter_warmup=0, iter_sampling=3, threads_per_chain=2)
    assert fit.draws().shape == (3, 2, 8)


@pytest.mark.bridge
def test_density_buffers_and_batch(fake_model):
    b = fake_model.bind()
    out = np.empty(1)
    assert b.log_density_gradient([2.0], out=out) == -2
    np.testing.assert_array_equal(out, [-2])
    x = np.arange(6.0).reshape(-1, 1)
    lp, gradients = b.log_density_gradient_batch(x)
    np.testing.assert_array_equal(lp, -0.5 * x[:, 0] ** 2)
    np.testing.assert_array_equal(gradients, -x)
    np.testing.assert_array_equal(b.log_prob_batch(x), lp)
    assert b.log_prob_batch(np.empty((0, 1))).shape == (0,)
    with pytest.raises(ValueError, match="out must"):
        b.log_density_gradient([2.0], out=np.empty(1, dtype=np.float32))
    with pytest.raises(ValueError, match="points"):
        b.log_prob_batch([1.0, 2.0])


@pytest.mark.bridge
def test_hessian_capabilities(fake_model):
    b = fake_model.bind()
    assert b.derivative_order == 1
    assert b.hessian_method == "numerical"
    lp, hv = b.hessian_vector_product([2.0], [3.0])
    assert lp == -2
    np.testing.assert_array_equal(hv, [-3])
    np.testing.assert_array_equal(b.hessian_diagonal([2.0]), [-1])
    np.testing.assert_array_equal(b.hessian_columns([2.0], [0, 0]), [[-1, -1]])
    np.testing.assert_array_equal(b.hessian_block([2.0], [0]), [[-1]])
    with pytest.raises(ValueError, match="second"):
        b.log_density_hessian([2.0], method="autodiff")
    with pytest.raises(IndexError):
        b.hessian_columns([2.0], [1])


@pytest.mark.bridge
def test_generated_batch_matches_scalar(fake_model):
    b = fake_model.bind()
    points = np.arange(12.0).reshape(3, 4, 1)
    seeds = np.ones((3, 4), dtype=np.uint32)
    result = b._native.generated_batch(points, seeds)
    assert result.flags.f_contiguous
    assert result.shape == (4, 3, 1)
    np.testing.assert_array_equal(result, points.transpose(1, 0, 2))
    with pytest.raises(ValueError, match="matching seeds"):
        b._native.generated_batch(points, seeds.T)


@pytest.mark.bridge
def test_filtered_native_output(fake_model):
    kwargs = dict(chains=2, iter_warmup=0, iter_sampling=3, seed=4)
    all_draws = fake_model.sample(**kwargs)
    filtered = fake_model.sample(**kwargs, output_vars=[])
    assert filtered.column_names == all_draws.column_names[:-1]
    np.testing.assert_array_equal(filtered.draws(), all_draws.draws()[:, :, :-1])
    with pytest.raises(ValueError, match="omitted"):
        fake_model.generate_quantities(previous_fit=filtered)
    with pytest.raises(ValueError, match="Unknown output"):
        fake_model.sample(**kwargs, output_vars=["missing"])


@pytest.mark.bridge
@pytest.mark.parametrize("delivery", ["poll", "coalesced", "split"])
def test_live_partial_batches(fake_model, delivery, monkeypatch):
    import threading
    from concurrent.futures import wait

    from pystan import _progress
    from pystan import model as model_module

    if delivery != "poll":
        monkeypatch.setattr(model_module, "wait", lambda futures, **_: wait(futures))
        if delivery == "split":
            monkeypatch.setattr(_progress, "batch_rows", lambda width: 1)

    caller = threading.get_ident()
    batches = []

    def collect(batch):
        assert threading.get_ident() == caller
        assert not batch.values.flags.writeable
        assert batch.start == sum(len(b.values) for b in batches)
        assert batch.stop == batch.start + len(batch.values)
        batches.append(batch)

    fit = fake_model.sample(
        chains=1,
        iter_warmup=0,
        iter_sampling=12,
        seed=991 if delivery == "poll" else 3,
        on_draws=collect,
    )
    assert batches and batches[-1].stop == 12
    if delivery == "coalesced":
        assert len(batches) == 1
    elif delivery == "split":
        assert len(batches) == 12
    np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), fit.draws()[:, 0])


@pytest.mark.bridge
def test_draw_callback_exception(fake_model):
    def stop(_):
        raise ValueError("stop callback")

    with pytest.raises(ValueError, match="stop callback"):
        fake_model.sample(chains=2, iter_warmup=0, iter_sampling=12, seed=991, on_draws=stop)


@pytest.mark.bridge
def test_lazy_service_routing(fake_model, monkeypatch, tmp_path):
    from pystan import _build, _external

    model = object.__new__(StanModel)
    model.__dict__.update(fake_model.__dict__)
    model._services = "lazy"
    model._build_jobs = 2
    model._cppcode = "fixture"
    model._stan_home = tmp_path
    model._headers = {}
    model._build_profile = "default"
    model._cpu_target = "portable"
    model._derivatives = "first"
    model._lto = False
    model._external_functions = {}
    model._external_addresses = ()
    model.build_info = {}
    model._initialize_services()
    calls = []
    registrations = []

    def build(cpp, root, **kwargs):
        calls.append(kwargs["services"])
        kwargs["info"]["model_cache_hit"] = False
        return root / kwargs["services"]

    monkeypatch.setattr(_build, "build_model", build)
    monkeypatch.setattr(_build, "load_library", lambda path, root: fake_model._library)
    monkeypatch.setattr(_external, "register", lambda path, *args: registrations.append(path.name))
    bound = model.bind(seed=3)
    assert bound.log_prob([2.0]) == -2
    assert calls == []
    model.sample(chains=1, iter_warmup=0, iter_sampling=2)
    model.sample(chains=1, iter_warmup=0, iter_sampling=2)
    model.optimize()
    model.variational(output_samples=10)
    assert calls == ["nuts", "optimize", "variational"] == registrations
    assert set(model.build_info["service_builds"]) == set(calls)
    assert bound.log_prob([2.0]) == -2
    assert model._library is fake_model._library
    assert "_service_lock" not in model.__getstate__()
    assert "_service_libraries" not in model.__getstate__()


@pytest.mark.bridge
def test_parallel_bound_batches(fake_model):
    serial = fake_model.bind(seed=3)
    parallel = fake_model.bind(seed=3, batch_workers=3)
    assert parallel.batch_workers == 3
    for n in (0, 1, 2, 11):
        theta = np.arange(n, dtype=float).reshape(n, 1)[::-1]
        np.testing.assert_array_equal(parallel.log_prob_batch(theta), serial.log_prob_batch(theta))
        lp, grad = parallel.log_density_gradient_batch(theta)
        expected_lp, expected_grad = serial.log_density_gradient_batch(theta)
        np.testing.assert_array_equal(lp, expected_lp)
        np.testing.assert_array_equal(grad, expected_grad)
    with pytest.raises(ValueError, match="points"):
        parallel.log_prob_batch(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="batch_workers"):
        fake_model.bind(batch_workers=0)


@pytest.mark.bridge
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_batched_hvp_and_selected_curvature(fake_model, workers):
    bound = fake_model.bind(batch_workers=workers)
    theta = np.array([2.0])
    directions = np.array([[3.0], [0.0], [-4.0], [2.0], [3.0]])
    lp, products = bound.hessian_vector_products(theta, directions)
    np.testing.assert_array_equal(lp, np.full(len(directions), -2.0))
    np.testing.assert_array_equal(products, -directions)
    np.testing.assert_array_equal(
        products, [bound.hessian_vector_product(theta, v)[1] for v in directions]
    )
    np.testing.assert_array_equal(bound.hessian_columns(theta, [0, 0, 0]), [[-1, -1, -1]])
    np.testing.assert_array_equal(bound.hessian_block(theta, [0, 0]), -np.ones((2, 2)))
    np.testing.assert_array_equal(bound.hessian_diagonal(theta), [-1])
    assert bound.hessian_columns(theta, []).shape == (1, 0)
    assert bound.hessian_block(theta, []).shape == (0, 0)
    empty_lp, empty_hvp = bound.hessian_vector_products(theta, np.empty((0, 1)))
    assert empty_lp.shape == (0,) and empty_hvp.shape == (0, 1)
    for wrong in (np.zeros(1), np.zeros((2, 2)), np.zeros((1, 1, 1))):
        with pytest.raises(ValueError, match="directions"):
            bound.hessian_vector_products(theta, wrong)
    with pytest.raises(ValueError, match="parameter vector"):
        bound.hessian_vector_products([1.0, 2.0], directions)
    with pytest.raises(IndexError):
        bound.hessian_block(theta, [1])
    with pytest.raises(TypeError):
        bound.hessian_columns(theta, [True])
    with pytest.raises(ValueError, match="second"):
        bound.hessian_vector_products(theta, directions, method="autodiff")


@pytest.mark.bridge
def test_sampling_profile(fake_model):
    fit = fake_model.sample(chains=2, iter_warmup=2, iter_sampling=3, profile=True)
    report = fit.sampling_profile
    assert report["wall_seconds"] >= report["metadata_seconds"] >= 0
    assert set(report["chains"]) == {1, 2}
    for chain in report["chains"].values():
        assert chain["service_seconds"] >= 0
        assert chain["construction_seconds"] >= 0
    assert fake_model.sample(chains=1, iter_warmup=0, iter_sampling=1).sampling_profile is None


@pytest.mark.bridge
@pytest.mark.parametrize("metric", ["diag_e", "dense_e", "unit_e"])
def test_tuning_roundtrip(fake_model, tmp_path, metric):
    from pystan.compatibility import SamplingTuning

    fit = fake_model.sample(chains=2, iter_warmup=4, iter_sampling=3, metric=metric)
    assert fit.tuning.metric == metric
    np.testing.assert_array_equal(fit.step_size, [0.125, 0.125])
    assert fit.inverse_metric.shape == ((2, 1, 1) if metric == "dense_e" else (2, 1))
    path = tmp_path / "tuning.json"
    fit.tuning.save(path)
    restored = SamplingTuning.load(path)
    assert restored.to_dict() == fit.tuning.to_dict()
    repeated = fake_model.sample(
        chains=2,
        iter_warmup=0,
        iter_sampling=2,
        tuning=restored,
        inits=fit.last_position,
        profile=True,
    )
    assert repeated.tuning.to_dict() == restored.to_dict()
    assert "tuning" not in repeated.sampling_profile["chains"][1]
    with pytest.raises(ValueError, match="chain IDs"):
        fake_model.sample(chains=1, iter_warmup=0, iter_sampling=2, tuning=restored)
    with pytest.raises(ValueError, match="combined"):
        fake_model.sample(chains=2, iter_warmup=0, iter_sampling=2, tuning=restored, step_size=0.1)


@pytest.mark.bridge
def test_modern_results_and_service_progress(fake_model):
    from pystan.compatibility import StanMCMC, StanOptimization, StanVariational

    events = []
    fit = fake_model.mcmc(chains=1, warmup=0, draws=3, progress=events.append)
    assert isinstance(fit, StanMCMC)
    assert events[-1].phase == "done"
    assert events[-1].method == "sample"
    assert fit.to_dict()["x"].shape == (3, 1)
    with pytest.raises(TypeError):
        fake_model.mcmc(warmup=0, iter_warmup=0)
    events.clear()
    opt = fake_model.optimize(threads=2, progress=events.append)
    assert isinstance(opt, StanOptimization)
    assert opt.metadata["settings"]["threads"] == 2
    assert events[0].method == "optimize"
    assert events[-1].phase == "done"
    assert events[-1].total is None
    events.clear()
    vi = fake_model.vi(draws=5, threads=2, progress=events.append)
    assert isinstance(vi, StanVariational)
    assert events[-1].method == "variational"
    assert events[-1].saved == 6  # Stan writes the variational center first.
    assert vi.to_xarray().x.shape == (5,)


@pytest.mark.bridge
def test_cooperative_cancel_token(fake_model):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from pystan import CancellationToken, InferenceCancelled

    token = CancellationToken()
    token.request()
    for method in (
        fake_model.sample,
        fake_model.optimize,
        fake_model.vi,
        fake_model.pathfinder,
        fake_model.laplace_sample,
    ):
        with pytest.raises(InferenceCancelled):
            method(cancel_token=token)

    token = CancellationToken()
    published = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            fake_model.sample,
            chains=2,
            iter_warmup=0,
            iter_sampling=100,
            seed=993,
            on_draws=lambda _: published.set(),
            cancel_token=token,
        )
        try:
            assert published.wait(10)
        finally:
            token.request()
        with pytest.raises(InferenceCancelled):
            future.result(timeout=10)
    assert fake_model.sample(chains=1, iter_warmup=0, iter_sampling=2).num_draws_sampling == 2


@pytest.mark.bridge
def test_notebook_native_job_and_warm_restart(fake_model):
    import asyncio

    from pystan._notebook import _Job, _restart_options

    async def run():
        options = dict(chains=2, iter_warmup=4, iter_sampling=9, seed=991, save_warmup=True, thin=2)
        job = _Job(asyncio.get_running_loop(), fake_model.sample, {}, options, "x", 3)
        fit = await job.wait()
        events, tails, missing = job.snapshot()
        assert not missing
        for i, chain in enumerate(fit.chain_ids):
            assert events[chain].phase == "done"
            assert [v for _, v in tails[chain]] == list(fit.variable("x")[-3:, i])
            assert [idx for idx, _ in tails[chain]] == [3, 4, 5]
        opts = _restart_options(fit, options, 4)
        assert opts["iter_warmup"] == 0 and opts["seed"] is None
        assert opts["control"]["adapt_engaged"] is False
        assert opts["tuning"] is fit.tuning
        second = fake_model.sample(fit.data, **opts)
        assert second.num_draws_sampling == 2  # thin=2
        assert fit.num_draws_sampling == 5
        assert second.chain_ids == fit.chain_ids

    asyncio.run(run())


@pytest.mark.bridge
def test_widget_warm_restart_button(fake_model):
    import asyncio

    from pystan.compatibility import NotebookInference

    pytest.importorskip("ipywidgets")

    async def run():
        dashboard = NotebookInference(
            fake_model, method="mcmc", chains=2, warmup=4, draws=6, seed=991, trace="x"
        )
        try:
            dashboard.start_button.click()
            first = await dashboard.wait()
            assert first.num_draws_sampling == 6
            assert not dashboard.more_button.disabled
            dashboard._fields["iter_sampling"].value = 3
            dashboard.more_button.click()
            second = await dashboard.wait()
            assert second is dashboard.result and second is not first
            assert first.num_draws_sampling == 6
            assert second.num_draws_sampling == 3 and second.num_draws_warmup == 0
            np.testing.assert_array_equal(second.inverse_metric, first.inverse_metric)
            assert dashboard.progress_snapshot()[1].phase == "done"
            assert len(dashboard.trace_snapshot()[1]) == 3
        finally:
            dashboard.close()

    asyncio.run(run())


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["LBFGS", "BFGS", "Newton"])
def test_optimizer_history(fake_model, algorithm):
    fit = fake_model.optimize(algorithm=algorithm, iter=10, save_history=True, seed=3)
    plain = fake_model.optimize(algorithm=algorithm, iter=10, seed=3)
    assert plain.history is None
    assert fit.history_array.shape == (3, 3)
    assert fit.history_columns == fit.column_names
    assert not fit.history_array.flags.writeable
    np.testing.assert_array_equal(fit.history_array[-1], plain.to_numpy())
    np.testing.assert_array_equal(fit.history.x, fit.history_array[:, -1])
    assert fit.history.iteration.values.tolist() == [0, 1, 2]
    assert fit.metadata["settings"]["save_history"] is True
    assert "optimization_history" in fit.to_datatree().children


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_advi_history(fake_model, algorithm):
    fit = fake_model.vi(algorithm=algorithm, iter=21, eval_elbo=10, draws=5, seed=3)
    plain = fake_model.vi(
        algorithm=algorithm, iter=21, eval_elbo=10, draws=5, seed=3, save_history=False
    )
    assert plain.history_array is None
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    assert fit.history_array.shape == (2, 3)
    assert not fit.history_array.flags.writeable
    assert fit.history.iteration.values.tolist() == [10, 20]
    assert fit.history.elbo.values[0] == -1.234567890123 / 10
    assert "variational_history" in fit.to_datatree().children
    empty = fake_model.vi(algorithm=algorithm, iter=3, eval_elbo=10, draws=2)
    assert empty.history_array.shape == (0, 3)
    assert empty.history.sizes["iteration"] == 0
    from pystan._result_io import archive_tree, from_archive_tree

    restored = from_archive_tree(archive_tree(empty))
    assert restored.history_array.shape == (0, 3)


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["optimize", "vi"])
@pytest.mark.parametrize("delivery", ["poll", "coalesced", "split"])
def test_history_batches(fake_model, method, delivery, monkeypatch):
    import threading
    from concurrent.futures import wait

    from pystan import _progress
    from pystan import model as model_module
    from pystan.compatibility import HistoryBatch

    if delivery != "poll":
        # Force the final drain to receive all published rows at once, regardless
        # of runner speed or scheduling. Then exercise both valid batch layouts.
        monkeypatch.setattr(model_module, "wait", lambda futures, **_: wait(futures))
        if delivery == "split":
            monkeypatch.setattr(_progress, "batch_rows", lambda width: 1)

    caller = threading.get_ident()
    batches = []
    events = []

    def collect(batch):
        assert threading.get_ident() == caller
        assert isinstance(batch, HistoryBatch)
        assert not batch.values.flags.writeable
        assert batch.start == sum(len(b.values) for b in batches)
        assert batch.stop == batch.start + len(batch.values)
        batches.append(batch)

    options = {"iter": 21, "eval_elbo": 10, "draws": 2} if method == "vi" else {"iter": 10}
    fit = getattr(fake_model, method)(
        seed=991, save_history=False, on_history=collect, progress=events.append, **options
    )
    expected_rows = 2 if method == "vi" else 3
    assert len(fit.history_array) == expected_rows
    assert batches
    assert all(len(batch.values) > 0 for batch in batches)
    assert batches[-1].stop == expected_rows
    if delivery == "coalesced":
        assert len(batches) == 1
    elif delivery == "split":
        assert len(batches) == expected_rows
    np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), fit.history_array)
    assert all(b.columns == fit.history_columns for b in batches)
    assert fit.metadata["settings"]["save_history"] is True
    assert events[-1].phase == "done"
    assert ("elbo" if method == "vi" else "lp") in events[-1].metrics


@pytest.mark.bridge
def test_history_callback_without_progress(fake_model):
    batches = []
    fit = fake_model.optimize(iter=2, seed=3, on_history=batches.append)
    np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), fit.history_array)
    with pytest.raises(TypeError, match="on_history"):
        fake_model.optimize(on_history=42)


@pytest.mark.bridge
def test_history_callback_exception(fake_model):
    def fail(_):
        raise ValueError("history consumer failed")

    with pytest.raises(ValueError, match="history consumer failed"):
        fake_model.vi(iter=21, eval_elbo=10, draws=2, on_history=fail, seed=991)


@pytest.mark.bridge
def test_pathfinder_history(fake_model):
    from pystan._result_io import archive_tree, from_archive_tree

    batches = []
    fit = fake_model.pathfinder(num_draws=4, num_elbo_draws=2, seed=3, on_history=batches.append)
    plain = fake_model.pathfinder(num_draws=4, num_elbo_draws=2, seed=3)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    assert plain.history is None
    assert fit.history_parameter_names == ("x",)
    assert fit.history_array.shape == (2, 10)
    np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), fit.history_array)
    assert batches[0].columns == fit.history_columns
    assert fit.history.iteration.values.tolist() == [0, 1]
    assert np.isnan(fit.history.pathfinder_success[0])
    assert fit.history.center[1, 0].item() == 1.0
    assert "pathfinder_history" in fit.to_datatree().children
    restored = from_archive_tree(archive_tree(fit))
    np.testing.assert_array_equal(restored.history_array, fit.history_array)
    assert restored.history_parameter_names == fit.history_parameter_names


@pytest.mark.bridge
def test_laplace_diagnostics(fake_model):
    from pystan._result_io import archive_tree, from_archive_tree

    fit = fake_model.laplace_sample(mode={"x": 2.0}, draws=4, seed=3, save_history=True)
    plain = fake_model.laplace_sample(mode={"x": 2.0}, draws=4, seed=3)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    assert plain.history is None
    assert fit.history_columns == ("lp_mode", "mode.1", "gradient.1", "hessian.1.1")
    assert fit.laplace_diagnostics.hessian.values.tolist() == [[-4.0]]
    assert fit.history.gradient.values.tolist() == [-0.5]
    assert fit.history.lp_mode.item() == -1.25
    assert fit.history.mode.values.tolist() == [2.0]
    assert "laplace_diagnostics" in fit.to_datatree().children
    restored = from_archive_tree(archive_tree(fit))
    np.testing.assert_array_equal(restored.history_array, fit.history_array)
    assert restored.history_parameter_names == fit.history_parameter_names


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["optimize_restarts", "vi_restarts"])
def test_restart_collections(fake_model, method):
    import threading

    from pystan._result_io import archive_tree, from_archive_tree
    from pystan.compatibility import InferenceRuns

    caller = threading.get_ident()
    batches, events, initialized = [], [], []

    def inits(chain_id):
        assert threading.get_ident() == caller
        initialized.append(chain_id)
        return {"x": float(chain_id)}

    def collect(batch):
        assert threading.get_ident() == caller
        batches.append(batch)

    def progress(event):
        assert threading.get_ident() == caller
        events.append(event)

    options = dict(iter=21, eval_elbo=10, draws=4) if method == "vi_restarts" else dict(iter=3)
    call = getattr(fake_model, method)
    runs = call(
        runs=3,
        parallel_runs=2,
        seed=13,
        inits=inits,
        on_history=collect,
        progress=progress,
        **options,
    )
    serial = call(
        runs=3,
        parallel_runs=1,
        seed=13,
        inits=[{"x": i} for i in range(1, 4)],
        save_history=True,
        **options,
    )
    assert isinstance(runs, InferenceRuns) and list(runs) == [1, 2, 3]
    assert initialized == [1, 2, 3]
    assert runs.seeds == serial.seeds and len(set(runs.seeds)) == 3
    assert {e.run_id for e in events if e.phase == "done"} == {1, 2, 3}
    for i, fit in runs.items():
        np.testing.assert_array_equal(fit.to_numpy(), serial[i].to_numpy())
        np.testing.assert_array_equal(
            np.concatenate([b.values for b in batches if b.run_id == i]), fit.history_array
        )
    restored = from_archive_tree(archive_tree(runs))
    assert restored.seed == runs.seed and restored.seeds == runs.seeds
    for i in runs:
        np.testing.assert_array_equal(restored[i].history_array, runs[i].history_array)
    assert set(runs.to_datatree().children) == {"run_1", "run_2", "run_3"}
    with pytest.raises(ValueError):
        _ = runs.best  # Synthetic optimizer code is not converged; VI never auto-selects.
    assert list(runs.scores) == [1, 2, 3]
    with pytest.raises(KeyError):
        _ = runs[0]


@pytest.mark.bridge
def test_restart_collection_validation(fake_model):
    from pystan import CancellationToken, InferenceCancelled

    token = CancellationToken()
    token.request()
    with pytest.raises(InferenceCancelled):
        fake_model.optimize_restarts(cancel_token=token)
    with pytest.raises(ValueError, match="parallel_runs"):
        fake_model.optimize_restarts(parallel_runs=0)
    with pytest.raises(ValueError, match="one initial value"):
        fake_model.optimize_restarts(runs=2, inits=[{"x": 1}])


@pytest.mark.parametrize("callback_failure", [False, True])
def test_restart_active_cancellation(callback_failure):
    import threading
    from types import SimpleNamespace

    from pystan import CancellationToken, InferenceCancelled
    from pystan._progress import ProgressEvent
    from pystan._restarts import run_restarts

    token = CancellationToken()
    started = threading.Barrier(2, timeout=5)
    stopped = []
    caller = threading.get_ident()

    def optimize(data, *, cancel_token, progress, seed, **kwargs):
        started.wait()
        progress(ProgressEvent(1, "running", 1, None, 0, "optimize"))
        try:
            for _ in range(500):
                cancel_token.check()
                threading.Event().wait(0.01)
            raise AssertionError("Restart was not stopped")
        finally:
            stopped.append(seed)

    def progress(event):
        assert threading.get_ident() == caller
        if callback_failure:
            raise ValueError("restart consumer failed")
        token.request()

    with pytest.raises(ValueError if callback_failure else InferenceCancelled):
        run_restarts(
            SimpleNamespace(optimize=optimize),
            "optimize",
            runs=2,
            parallel_runs=2,
            seed=42,
            progress=progress,
            cancel_token=token,
        )
    assert len(set(stopped)) == 2


@pytest.mark.bridge
@pytest.mark.parametrize("storage", ["netcdf", "zarr2", "zarr3"])
def test_restart_disk_roundtrip(fake_model, tmp_path, storage):
    import pystan.compatibility as pystan

    if storage == "netcdf":
        pytest.importorskip("h5netcdf")
        path = tmp_path / "runs.nc"
        options = {}
    else:
        pytest.importorskip("zarr")
        path = tmp_path / "runs.zarr"
        options = {"zarr_format": int(storage[-1])}
    runs = fake_model.vi_restarts(runs=2, seed=13, iter=21, eval_elbo=10, draws=4)
    runs.save(path, **options)
    restored = pystan.load_fit(path)
    assert restored.seed == runs.seed and restored.seeds == runs.seeds
    for i in runs:
        np.testing.assert_array_equal(restored[i].draws(), runs[i].draws())
        np.testing.assert_array_equal(restored[i].history_array, runs[i].history_array)


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["sample", "optimize", "vi"])
def test_session_resume(fake_model, method):
    from pystan.compatibility import SessionStatus

    kwargs = {
        "sample": dict(chains=1, iter_warmup=2, iter_sampling=5, save_warmup=True),
        "optimize": dict(iter=10, save_history=True),
        "vi": dict(iter=20, eval_elbo=10, draws=5),
    }[method]
    baseline = getattr(fake_model, method)(seed=123, **kwargs)
    with fake_model.session(method=method, seed=123, **kwargs) as session:
        assert session.status == SessionStatus(0, "paused")
        assert session.advance(1) == SessionStatus(1, "paused")
        result = session.finish()
        assert session.status.state == "done"
    if method == "optimize":
        np.testing.assert_array_equal(result.optimized_params_np, baseline.optimized_params_np)
    else:
        np.testing.assert_array_equal(result.draws(), baseline.draws())
    if method != "sample":
        np.testing.assert_array_equal(result.history_array, baseline.history_array)
    assert session.batches


@pytest.mark.bridge
def test_session_cancel_preserves_complete_batches(fake_model):
    from pystan import InferenceCancelled

    with fake_model.session(iter_warmup=0, iter_sampling=20, seed=42) as session:
        assert session.advance(3).boundaries == 3
        session.cancel()
        with pytest.raises(InferenceCancelled):
            session.finish()
    assert session.status.state == "cancelled"
    assert sum(len(batch.values) for batch in session.batches) == 3
    assert all(not batch.values.flags.writeable for batch in session.batches)


@pytest.mark.bridge
def test_session_exit_and_validation(fake_model):
    with pytest.raises(ValueError, match="concurrently"):
        fake_model.session(chains=2, parallel_chains=1)
    with pytest.raises(ValueError, match="owns"):
        fake_model.session(progress=True)
    with fake_model.session(iter_warmup=0, iter_sampling=10, seed=42) as session:
        assert session.status.state == "paused"
        with pytest.raises(ValueError, match="positive"):
            session.advance(0)
    assert session.status.state == "cancelled"


@pytest.mark.bridge
def test_disk_draws_and_journal(fake_model, tmp_path):
    from pystan.compatibility import BatchJournal, read_batches

    path = tmp_path / "draws.npy"
    journal = BatchJournal(tmp_path / "batches")
    options = dict(chains=2, iter_warmup=2, iter_sampling=5, save_warmup=True, seed=123)
    fit = fake_model.sample(**options, draws_path=path, on_draws=journal)
    expected = fake_model.sample(**options)
    np.testing.assert_array_equal(fit.draws(inc_warmup=True), expected.draws(inc_warmup=True))
    np.testing.assert_array_equal(np.load(path, mmap_mode="r"), fit.draws(inc_warmup=True))
    assert not path.with_name("draws.npy.incomplete").exists()
    batches = list(read_batches(journal.path))
    for index, chain in enumerate(fit.chain_ids):
        rows = np.concatenate([b.values for b in batches if b.chain_id == chain])
        np.testing.assert_array_equal(rows, fit.draws(inc_warmup=True)[:, index])
    with pytest.raises(FileExistsError):
        fake_model.sample(**options, draws_path=path)


@pytest.mark.bridge
def test_cancelled_disk_session(fake_model, tmp_path):
    from pystan import InferenceCancelled
    from pystan.compatibility import read_batches

    path = tmp_path / "draws.npy"
    journal = tmp_path / "journal"
    with fake_model.session(
        iter_warmup=0, iter_sampling=10, draws_path=path, batch_directory=journal
    ) as session:
        session.advance(3)
        session.cancel()
        with pytest.raises(InferenceCancelled):
            session.finish()
    assert path.with_name("draws.npy.incomplete").exists()
    assert sum(len(b.values) for b in read_batches(journal)) == 3
    assert sum(len(b.values) for b in session.iter_batches()) == 3
    assert not session._batches


@pytest.mark.bridge
def test_pystan3_bound_api(fake_model, monkeypatch):
    from pystan.compatibility import pystan3api as stan

    monkeypatch.setattr(stan, "StanModel", lambda **kw: fake_model)
    data = {"x": [1, 2]}
    model = stan.build("fixture", data=data, random_seed=42)
    data["x"][0] = 100
    assert model.data == {"x": [1, 2]}
    fit = model.sample(
        num_chains=2, num_warmup=2, num_samples=4, num_thin=2, save_warmup=True, delta=0.9
    )
    assert fit["x"].shape == (1, 6)
    assert fit.native_fit.seed == 42
    assert fit.num_samples == 4
    assert fit.native_fit._inference_settings["delta"] == 0.9
    assert model.log_prob([2.0]) == -2.0
    np.testing.assert_array_equal(model.grad_log_prob([2.0]), [-2.0])
    np.testing.assert_array_equal(model.constrain_pars([2.0], False, False), [2.0])
    np.testing.assert_array_equal(model.unconstrain_pars([2.0]), [2.0])
    assert model.fixed_param(num_chains=1, num_samples=2)["x"].shape == (1, 2)
    with pytest.raises(TypeError, match="managed"):
        model.sample(seed=12)


def test_interface_completion(fake_model, tmp_path):
    import pickle

    from pystan.compatibility import load_csv, pystan2api, pystan3api

    fit = fake_model.sampling(
        chains=2, iter=10, warmup=4, seed=4, sample_file=tmp_path / "sampling.csv"
    )
    assert tuple(fit) == ("x",)
    assert fit.variable_shapes == {"x": ()}
    np.testing.assert_array_equal(fit.initial_unconstrained, [[-1.0], [-2.0]])
    assert fit.get_inits() == [{"x": -1.0}, {"x": -2.0}]
    result = fit.get_inits()
    result[0]["x"][...] = 50
    assert fit.get_inits()[0]["x"] == -1.0
    np.testing.assert_array_equal(fit.get_posterior_mean()[0], fit.variable("x").mean(axis=0))
    summary = fit.summary(diagnostics=False)
    assert summary["summary_rownames"] == ["x", "lp__"]
    assert summary["summary"][0, 0] == fit.variable("x").mean()
    assert np.isnan(summary["summary"][0, -1])
    assert "x" in fit.stansummary(diagnostics=False)
    np.testing.assert_array_equal(load_csv(str(tmp_path / "sampling_*.csv")).draws(), fit.draws())
    assert len(fit.create_inits(chains=3, seed=5)) == 3
    restored = pickle.loads(pickle.dumps(fit))
    restored.attach_model(fake_model)
    assert restored.bound_model.log_prob([2.0]) == -2.0
    assert restored.get_inits() == fit.get_inits()
    restored.data["changed"] = 1
    with pytest.raises(ValueError, match="data no longer matches"):
        restored.attach_model(fake_model)
    assert (
        fake_model.sample(
            chains=1, iter_warmup=2, iter_sampling=3, save_initial=False
        ).initial_unconstrained
        is None
    )
    legacy = object.__new__(pystan2api.StanModel)
    legacy.__dict__.update(fake_model.__dict__)
    f2 = legacy.sampling(chains=2, iter=8, warmup=4, seed=2)
    assert f2["x"].shape == (8,)
    np.testing.assert_array_equal(f2.extract()["x"], f2["x"])
    assert f2.extract(permuted=False).shape == (4, 2, 2)
    assert pickle.loads(pickle.dumps(f2))["x"].shape == (8,)
    from pystan._result_io import archive_tree, from_archive_tree

    f2_restored = from_archive_tree(archive_tree(f2))
    assert f2_restored["x"].shape == (8,)
    assert f2_restored.get_inits() == f2.get_inits()
    np.testing.assert_array_equal(f2_restored.initial_unconstrained, f2.initial_unconstrained)
    f3 = pystan3api.Model(fake_model, random_seed=42)
    assert f3.optimize(save_history=True).history_array is not None
    assert f3.vi(draws=3).draws().shape[0] == 3
    assert f3.pathfinder(num_draws=3, num_elbo_draws=2).draws().shape[0] == 3
    opt = fake_model.optimize(save_history=True)
    assert f3.laplace_sample(mode=opt.create_inits(), draws=3).draws().shape[0] == 3
    gq = f3.generate_quantities(previous_fit=pystan3api.Fit(fit))
    assert gq.chains == 2
    for run in (
        opt,
        f3.vi(draws=3),
        f3.pathfinder(num_draws=3, num_elbo_draws=2),
        f3.laplace_sample(mode=opt.create_inits(), draws=3),
        gq,
    ):
        paths = run.to_csv(tmp_path / run.method)
        back = load_csv(paths)
        assert type(back) is type(run)
        np.testing.assert_array_equal(back.to_numpy(), run.to_numpy())
        assert back.parameter_names == run.parameter_names
        if run.method == "optimize":
            np.testing.assert_array_equal(back.history_array, run.history_array)
        if run.method.startswith("advi"):
            assert back.variational_mean == run.variational_mean
    fake_model.optimizing(sample_file=tmp_path / "opt.csv", save_iterations=True)
    assert load_csv(tmp_path / "opt.csv").history_array is not None
    vb = fake_model.vb(output_samples=3, sample_file=tmp_path / "vb.csv")
    assert vb["args"]["sample_file"] == str(tmp_path / "vb.csv")
    assert load_csv(tmp_path / "vb.csv").num_draws_sampling == 3


@pytest.mark.bridge
@pytest.mark.parametrize("metric", ["diag_e", "dense_e", "unit_e"])
@pytest.mark.parametrize("adapt", [True, False])
def test_static_hmc_bridge(fake_model, tmp_path, metric, adapt):
    fit = fake_model.sample(
        algorithm="static",
        int_time=1.5,
        metric=metric,
        chains=2,
        iter_warmup=4 if adapt else 0,
        iter_sampling=8,
        seed=7,
        step_size=0.1,
        save_warmup=True,
    )
    assert fit.draws().shape == (8, 2, 6)
    assert fit.metadata["settings"]["algorithm"] == "static"
    assert "max_depth" not in fit.metadata["settings"]
    assert "divergent__" not in fit.column_names
    assert "treedepth__" not in fit.column_names
    np.testing.assert_array_equal(fit.method_variables()["int_time__"], 1.5)
    assert fit.tuning.metric == metric
    from pystan.compatibility import load_csv

    restored = load_csv(fit.to_csv(tmp_path / "chains"))
    np.testing.assert_array_equal(restored.draws(inc_warmup=True), fit.draws(inc_warmup=True))
    assert restored.metadata["settings"]["algorithm"] == "static"
    assert restored.metadata["settings"]["int_time"] == 1.5
    assert "integration_time" in fit.to_datatree().sample_stats
    with pytest.raises(ValueError, match="only applicable"):
        fake_model.sample(algorithm="nuts", int_time=1)
    with pytest.raises(ValueError, match="only applicable"):
        fake_model.sample(algorithm="static", control={"max_treedepth": 5})


@pytest.mark.bridge
def test_multi_pathfinder_bridge(fake_model, tmp_path):
    from pystan._result_io import archive_tree, from_archive_tree
    from pystan.compatibility import load_csv

    fit = fake_model.pathfinder(
        num_paths=3, num_draws=20, num_multi_draws=12, num_elbo_draws=5, seed=8
    )
    assert fit.draws().shape == (12, 1, 4)
    assert fit.metadata["settings"]["psis_resample"] is True
    assert fit.metadata["settings"]["num_draws"] == 20
    assert set(fit.method_variables()["path__"].ravel()) == {1, 2, 3}
    np.testing.assert_array_equal(from_archive_tree(archive_tree(fit)).draws(), fit.draws())
    restored = load_csv(fit.to_csv(tmp_path / "paths"))
    np.testing.assert_array_equal(restored.draws(), fit.draws())
    assert restored.metadata["settings"]["num_paths"] == 3
    assert restored.metadata["settings"]["num_multi_draws"] == 12
    with pytest.raises(ValueError, match="requires calculate_lp"):
        fake_model.pathfinder(num_paths=2, calculate_lp=False)
    with pytest.raises(ValueError, match="requires multiple paths with PSIS"):
        fake_model.pathfinder(num_paths=2, psis_resample=False, num_multi_draws=10)


@pytest.mark.bridge
def test_multichain_session(fake_model):
    from pystan.compatibility import SessionStatus

    options = dict(
        chains=3, parallel_chains=3, iter_warmup=2, iter_sampling=8, save_warmup=True, seed=123
    )
    expected = fake_model.sample(**options)
    with fake_model.session(**options) as session:
        assert session.status == SessionStatus(0, "paused")
        assert session.advance(3) == SessionStatus(3, "paused")
        assert session.advance(5) == SessionStatus(8, "paused")
        actual = session.finish()
    np.testing.assert_array_equal(actual.draws(inc_warmup=True), expected.draws(inc_warmup=True))
    assert session.status == SessionStatus(10, "done")
    for i, chain in enumerate(actual.chain_ids):
        values = np.concatenate(
            [batch.values for batch in session.batches if batch.chain_id == chain]
        )
        np.testing.assert_array_equal(values, actual.draws(inc_warmup=True)[:, i])


@pytest.mark.bridge
def test_multichain_session_cancel(fake_model):
    from pystan import InferenceCancelled

    with fake_model.session(
        chains=2, parallel_chains=2, iter_warmup=0, iter_sampling=20, seed=42
    ) as session:
        assert session.advance(3).boundaries == 3
        session.cancel()
        with pytest.raises(InferenceCancelled):
            session.finish()
    assert session.status.state == "cancelled"
    assert sum(len(batch.values) for batch in session.batches) == 6


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("vi", {"draws": 5, "iter": 20, "eval_elbo": 10}),
        ("pathfinder", {"num_draws": 8, "num_elbo_draws": 4}),
        ("laplace_sample", {"draws": 5, "mode": {"mu": 0.1, "m": [[1, 2], [3, 4]]}}),
    ],
)
def test_approximation_disk_output(fake_model, tmp_path, method, kwargs):
    # The fixture ignores the Laplace mode; use its own optimizer to obtain a valid one.
    if method == "laplace_sample":
        kwargs = {"draws": 5, "mode": fake_model.optimize(jacobian=True)}
    path = tmp_path / "approx.npy"
    fit = getattr(fake_model, method)(seed=123, draws_path=path, **kwargs)
    raw = np.load(path, mmap_mode="r")
    if method == "vi":
        raw = raw[1:]
    np.testing.assert_array_equal(fit.draws(), raw)
    base = fit._draws
    while getattr(base, "base", None) is not None and not isinstance(base, np.memmap):
        base = base.base
    assert isinstance(base, np.memmap)
    assert not path.with_name("approx.npy.incomplete").exists()
    with pytest.raises(FileExistsError):
        getattr(fake_model, method)(seed=123, draws_path=path, **kwargs)


@pytest.mark.bridge
def test_recomputed_optimizer_history_gradient(fake_model):
    pytest.importorskip("xarray")
    fit = fake_model.optimize(save_history=True, seed=123)
    ds = fit.evaluate_history_gradients(fake_model)
    assert ds.attrs["source"] == "reevaluated_accepted_history_points"
    assert ds.sizes["history_row"] == len(fit.history_array)
    theta = ds["unconstrained"].values
    lp, gradient = fit.bound_model.log_density_gradient_batch(theta, jacobian=fit.jacobian)
    np.testing.assert_array_equal(ds["gradient"].values, gradient)
    np.testing.assert_array_equal(ds["evaluated_lp"].values, lp)


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("optimize", {"iter": 5}),
        ("vi", {"draws": 5, "iter": 20, "eval_elbo": 10}),
        ("vi", {"draws": 5, "iter": 9, "eval_elbo": 10}),
        ("vi", {"draws": 5, "iter": 20, "eval_elbo": 10, "algorithm": "fullrank"}),
        ("pathfinder", {"num_draws": 8, "num_elbo_draws": 4, "max_lbfgs_iters": 10}),
        ("laplace_sample", {"draws": 5, "mode": {"x": 1.0}}),
    ],
)
def test_disk_history(fake_model, tmp_path, method, kwargs):
    from pystan.compatibility import open_history

    path = tmp_path / "history.npy"
    batches = []
    run = getattr(fake_model, method)
    expected = run(seed=123, save_history=True, **kwargs)
    actual = run(seed=123, history_path=path, on_history=batches.append, **kwargs)
    np.testing.assert_array_equal(actual.history_array, expected.history_array)
    reopened = open_history(path)
    assert reopened.columns == actual.history_columns
    np.testing.assert_array_equal(reopened.values, actual.history_array)
    assert not reopened.values.flags.writeable
    assert not actual.history_array.flags.writeable
    # NumPy's empty slices need not retain a memory-mapped base (no bytes).
    if len(reopened.values):
        assert isinstance(reopened.values, np.memmap)
        owner = actual.history_array
        while getattr(owner, "base", None) is not None and not isinstance(owner, np.memmap):
            owner = owner.base
        assert isinstance(owner, np.memmap)
    assert not path.with_name(path.name + ".incomplete").exists()
    if len(reopened.values):
        np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), reopened.values)
    else:
        assert not batches
    with pytest.raises(FileExistsError):
        run(seed=123, history_path=path, **kwargs)


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["optimize", "vi"])
def test_cancel_collect_disk_history(fake_model, tmp_path, method):
    from pystan.compatibility import open_history, read_partial

    path = tmp_path / "history.npy"
    journal = tmp_path / "journal"
    options = dict(iter=20, eval_elbo=10, draws=2) if method == "vi" else dict(iter=10)
    with fake_model.session(
        method=method, seed=42, history_path=path, batch_directory=journal, **options
    ) as session:
        session.advance(1)
        partial = session.cancel_and_collect()
    assert partial.state == "cancelled"
    assert len(partial.histories) == 1
    saved = next(iter(partial.histories.values()))
    assert saved.num_rows > 0
    assert not saved.values.flags.writeable
    np.testing.assert_array_equal(
        next(iter(read_partial(journal).histories.values())).values, saved.values
    )
    assert path.with_name(path.name + ".incomplete").exists()
    with pytest.raises(ValueError, match="incomplete"):
        open_history(path)


@pytest.mark.bridge
@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("vi", {"draws": 5, "iter": 20, "eval_elbo": 10}),
        ("pathfinder", {"num_draws": 8, "num_elbo_draws": 4, "num_paths": 2}),
        ("laplace_sample", {"draws": 5, "mode": {"x": 1.0}}),
    ],
)
def test_approximation_draw_publication(fake_model, method, kwargs):
    from pystan.compatibility import PartialInference

    batches = []
    fit = getattr(fake_model, method)(seed=123, on_draws=batches.append, **kwargs)
    partial = PartialInference(batches)
    assert not partial.chains
    assert partial.approximations[1].method == fit.method
    np.testing.assert_array_equal(partial.approximations[1].values, fit.draws()[:, 0])
    assert (
        partial.approximations[1].to_xarray().phase.values.tolist()
        == ["approximation"] * fit.draws().shape[0]
    )


@pytest.mark.bridge
def test_approximation_cancel_publication(fake_model, tmp_path):
    from pystan import CancellationToken, InferenceCancelled
    from pystan.compatibility import BatchJournal, read_partial

    token = CancellationToken()
    journal = BatchJournal(tmp_path / "journal")

    def consume(batch):
        journal(batch)
        token.request()

    with pytest.raises(InferenceCancelled):
        fake_model.vi(
            seed=993, iter=20, eval_elbo=10, draws=100, on_draws=consume, cancel_token=token
        )
    partial = read_partial(journal.path)
    assert 0 < partial.approximations[1].num_rows < 100
    # Fixture writes the center at native row 0. Published rows begin at 1.
    assert partial.approximations[1].values[0, 0] == 10001


@pytest.mark.bridge
def test_partial_multichain_cancel_collect(fake_model, tmp_path):
    from pystan.compatibility import read_partial

    with fake_model.session(
        chains=2,
        chain_ids=[3, 5],
        parallel_chains=2,
        iter_warmup=2,
        iter_sampling=10,
        save_warmup=True,
        seed=42,
        batch_directory=tmp_path / "journal",
    ) as session:
        session.advance(4)
        partial = session.cancel_and_collect()
    assert partial.state == "cancelled"
    assert set(partial.chains) == {3, 5}
    for stream in partial.chains.values():
        assert stream.num_rows == 4
        assert stream.num_warmup == 2
        assert stream.to_xarray().phase.values.tolist() == [
            "warmup",
            "warmup",
            "sampling",
            "sampling",
        ]
    restored = read_partial(tmp_path / "journal")
    assert restored.state == "unknown"
    assert set(restored.chains) == {3, 5}


@pytest.mark.bridge
def test_restart_disk_history_and_draw_directories(fake_model, tmp_path):
    import threading

    from pystan._result_io import archive_tree
    from pystan.compatibility import FitArchive, PartialInference, open_history

    caller = threading.get_ident()
    batches = []

    def collect(batch):
        assert threading.get_ident() == caller
        batches.append(batch)

    history_dir, draws_dir = tmp_path / "history", tmp_path / "draws"
    runs = fake_model.vi_restarts(
        runs=2,
        parallel_runs=2,
        seed=13,
        iter=21,
        eval_elbo=10,
        draws=4,
        history_directory=history_dir,
        draws_directory=draws_dir,
        on_draws=collect,
        on_history=collect,
    )
    partial = PartialInference(batches)
    assert set(partial.approximations) == {1, 2}
    for i, fit in runs.items():
        path = f"run_{i:04d}.npy"
        np.testing.assert_array_equal(open_history(history_dir / path).values, fit.history_array)
        np.testing.assert_array_equal(np.load(draws_dir / path, mmap_mode="r")[1:], fit.draws())
        np.testing.assert_array_equal(partial.approximations[i].values, fit.draws()[:, 0])
        np.testing.assert_array_equal(partial.histories["variational", i].values, fit.history_array)
    with FitArchive(archive_tree(runs)) as archive:
        assert archive.run_count == 2
        with pytest.raises(ValueError, match="one-based"):
            archive.native_values()
        np.testing.assert_array_equal(archive.native_values(run=2).values, runs[2].draws())
        np.testing.assert_array_equal(archive.load(run=2).draws(), runs[2].draws())
        assert archive.load().seeds == runs.seeds
    with pytest.raises(ValueError, match="history_directory"):
        fake_model.vi_restarts(runs=2, history_path=tmp_path / "shared.npy")
    with pytest.raises(ValueError, match="only available"):
        fake_model.optimize_restarts(draws_directory=tmp_path / "not-created")


@pytest.mark.bridge
@pytest.mark.parametrize("resample", [True, False])
def test_multipath_history_and_proposals(fake_model, tmp_path, resample):
    from pystan._result_io import archive_tree, from_archive_tree
    from pystan.compatibility import BatchJournal, load_csv, open_history, read_partial

    history_path = tmp_path / "history.npy"
    draw_path = tmp_path / "draws.npy"
    journal = BatchJournal(tmp_path / "batches")
    fit = fake_model.pathfinder(
        num_paths=3,
        num_draws=4,
        num_elbo_draws=2,
        max_lbfgs_iters=10,
        psis_resample=resample,
        num_multi_draws=8 if resample else None,
        history_path=history_path,
        draws_path=draw_path,
        on_draws=journal,
        on_history=journal,
        seed=23,
    )
    assert fit.draws().shape == ((8 if resample else 12), 1, 4)
    assert fit.is_raw_proposals is (not resample)
    assert fit.history_columns[-1] == "path__"
    np.testing.assert_array_equal(fit.history.path, [3, 2, 1, 3, 2, 1])
    np.testing.assert_array_equal(fit.history.iteration, [0, 0, 0, 1, 1, 1])
    for path in (1, 2, 3):
        np.testing.assert_array_equal(fit.history_for_path(path).iteration, [0, 1])
        np.testing.assert_array_equal(fit.history_for_path(path).path, [path, path])
    with pytest.raises(KeyError):
        fit.history_for_path(9)
    np.testing.assert_array_equal(open_history(history_path).values, fit.history_array)
    np.testing.assert_array_equal(fit.log_importance_ratio, np.full(fit.num_draws_sampling, 100))
    np.testing.assert_array_equal(fit.draw_path_ids, fit.method_variables()["path__"][:, 0])
    tree = fit.to_datatree()
    snapshot = read_partial(journal.path)
    if resample:
        assert "posterior" in tree.children
        assert snapshot.approximations[1].num_rows == 8
    else:
        assert "posterior" not in tree.children
        assert "sample_stats" not in tree.children
        assert tree.pathfinder_proposals.x.dims == ("proposal",)
        assert tree.pathfinder_proposal_stats["path"].dims == ("proposal",)
        assert snapshot.proposals[1].num_rows == 12
        assert not snapshot.approximations
        with pytest.raises(ValueError, match="not posterior"):
            fit.summary()
        with pytest.raises(ValueError, match="posterior mean"):
            fit.get_posterior_mean()
        with pytest.raises(ValueError, match="not posterior"):
            fit.to_datatree(log_likelihood=True)
        from pystan.compatibility import inference_tree

        with pytest.raises(ValueError, match="not posterior"):
            inference_tree(fit)
        with pytest.raises(ValueError, match="raw Pathfinder proposals"):
            fake_model.generate_quantities(previous_fit=fit)
    restored = from_archive_tree(archive_tree(fit))
    assert restored.is_raw_proposals == fit.is_raw_proposals
    np.testing.assert_array_equal(restored.history_array, fit.history_array)
    np.testing.assert_array_equal(restored.draws(), fit.draws())
    csv_fit = load_csv(fit.to_csv(tmp_path / "csv"))
    assert csv_fit.is_raw_proposals == fit.is_raw_proposals
    np.testing.assert_array_equal(csv_fit.draws(), fit.draws())
    assert not draw_path.with_name(draw_path.name + ".incomplete").exists()


@pytest.mark.bridge
def test_raw_pathfinder_without_target_density_and_invalid_paths(fake_model, tmp_path):
    fit = fake_model.pathfinder(
        num_paths=2,
        num_draws=4,
        num_elbo_draws=2,
        psis_resample=False,
        calculate_lp=False,
        seed=3,
    )
    assert np.isnan(fit.log_importance_ratio).sum() == 4
    path = tmp_path / "invalid.npy"
    with pytest.raises(RuntimeError, match="invalid raw Pathfinder path counts"):
        fake_model.pathfinder(
            num_paths=2,
            num_draws=4,
            num_elbo_draws=2,
            psis_resample=False,
            draws_path=path,
            seed=992,
        )
    assert path.with_name(path.name + ".incomplete").exists()


@pytest.mark.bridge
def test_bound_batches_on_legacy_abi(fake_model):
    # The fixture has ABI-22 and no third-order capability (the optional
    # symbol is absent on Unix; Windows supplies a rejecting export stub).
    # Previously compiled libraries must remain usable.
    b = fake_model.bind(seed=7, batch_workers=2)
    x = np.array([[1.0], [2.0], [3.0]])
    lp, g, h = b.log_density_hessian_batch(x)
    np.testing.assert_array_equal(lp, -0.5 * x[:, 0] ** 2)
    np.testing.assert_array_equal(g, -x)
    np.testing.assert_array_equal(h, -np.ones((3, 1, 1)))
    lp, hv = b.hessian_vector_product_batch(x, [2.0])
    np.testing.assert_array_equal(lp, -0.5 * x[:, 0] ** 2)
    np.testing.assert_array_equal(hv, -2 * np.ones_like(x))
    with pytest.raises(ValueError, match="derivatives='third'"):
        b.third_product([1.0], [1.0])
    with pytest.raises(ValueError, match="derivatives='third'"):
        b.third_product_batch(np.empty((0, 1)), [1.0])
    with pytest.raises(ValueError, match="derivatives='second'"):
        b.softabs_metric([1.0])
