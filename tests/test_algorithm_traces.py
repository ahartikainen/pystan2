"""Native hook, overlay and detailed result schema regression tests."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan._build import BuildError
from pystan._instrumentation import _PATCHES, instrument_headers
from pystan._result_io import archive_tree, from_archive_tree
from pystan.compatibility import open_history
from tests.test_bridge import fake_model  # noqa: F401


def test_overlay_generation(tmp_path):
    # The fixture contains just the pinned anchors. Verify exactly-once
    # insertion, deterministic bytes, and fail-closed behavior on changed input.
    root = tmp_path / "stan/src/stan"
    originals = {}
    for name, patches in _PATCHES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n\n".join(before for before, _ in patches)
        path.write_text(content, encoding="utf-8")
        originals[path] = content
    result = instrument_headers(tmp_path)
    assert result == instrument_headers(tmp_path)
    for name, patches in _PATCHES.items():
        patched = result[f"trace-overlay/stan/{name}"].decode()
        for _, after in patches:
            assert after in patched
    assert all(p.read_text() == text for p, text in originals.items())
    path = root / "optimization/bfgs.hpp"
    content = originals[path]
    path.write_text(content + "\n" + _PATCHES["optimization/bfgs.hpp"][0][0])
    with pytest.raises(BuildError, match="instrumentation anchor"):
        instrument_headers(tmp_path)
    path.unlink()
    with pytest.raises(BuildError, match="Missing pinned Stan"):
        instrument_headers(tmp_path)


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["BFGS", "LBFGS"])
def test_optimizer_evaluation_trace(fake_model, tmp_path, algorithm):  # noqa: F811
    path = tmp_path / "evaluations.npy"
    fit = fake_model.optimize(algorithm=algorithm, seed=3, evaluation_path=path, save_history=True)
    baseline = fake_model.optimize(algorithm=algorithm, seed=3, save_history=True)
    np.testing.assert_array_equal(fit.optimized_params_np, baseline.optimized_params_np)
    np.testing.assert_array_equal(fit.history_array, baseline.history_array)
    assert baseline.trace_array is None
    assert fit.trace_seen == 4 and not fit.trace_truncated
    assert not fit.trace_array.flags.writeable
    ds = fit.evaluation_history
    assert ds.status.values.tolist() == [0, 1, 0, 0]
    assert ds.accepted.values.tolist() == [True, False, False, True]
    assert ds.iteration.values.tolist() == [0, 1, 1, 1]
    assert ds.search.values.tolist() == [0, 1, 1, 1]
    assert np.isnan(ds.lp[1]) and np.isnan(ds.gradient[1, 0])
    np.testing.assert_array_equal(ds.position.values[:, 0], [2, 99, -3, 0])
    np.testing.assert_array_equal(ds.gradient.values[:, 0], [-2, np.nan, 3, 0])
    np.testing.assert_array_equal(open_history(path).values, fit.trace_array)
    assert open_history(path).columns == fit.trace_columns
    assert json.loads(path.with_suffix(".npy.json").read_text())["seen_rows"] == 4
    assert "optimizer_evaluations" in fit.to_datatree().children
    restored = from_archive_tree(archive_tree(fit))
    np.testing.assert_array_equal(restored.trace_array, fit.trace_array)
    assert restored.evaluation_history.identical(ds)


@pytest.mark.bridge
def test_trace_cap_and_parallel_scopes(fake_model, tmp_path):  # noqa: F811
    path = tmp_path / "short.npy"
    fit = fake_model.optimize(seed=1, evaluation_path=path, max_evaluations=2)
    assert fit.trace_seen == 4 and len(fit.trace_array) == 2 and fit.trace_truncated
    assert not fit.evaluation_history.accepted.values[-1]
    assert json.loads(path.with_suffix(".npy.json").read_text())["seen_rows"] == 4
    with ThreadPoolExecutor(4) as pool:
        fits = list(
            pool.map(
                lambda i: fake_model.optimize(seed=i, save_evaluations=True, max_evaluations=i),
                range(1, 5),
            )
        )
    assert [len(f.trace_array) for f in fits] == [1, 2, 3, 4]
    assert all(f.trace_seen == 4 for f in fits)
    assert from_archive_tree(archive_tree(fit)).trace_truncated
    newton = fake_model.optimize(algorithm="Newton", save_evaluations=True)
    np.testing.assert_array_equal(newton.evaluation_history.accepted, [True, False, False, True])
    assert np.isnan(newton.evaluation_history.gradient.values[1, 0])


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
def test_variational_state_trace(fake_model, tmp_path, algorithm):  # noqa: F811
    path = tmp_path / "state.npy"
    kwargs = dict(algorithm=algorithm, iter=7, eval_elbo=3, draws=5, seed=7)
    fit = fake_model.vi(**kwargs, state_stride=3, state_path=path)
    baseline = fake_model.vi(**kwargs)
    np.testing.assert_array_equal(fit.draws(), baseline.draws())
    np.testing.assert_array_equal(fit.history_array, baseline.history_array)
    assert fit.trace_seen == 4 and not fit.trace_truncated
    state = fit.state_history
    np.testing.assert_array_equal(state.iteration, [0, 3, 6, 7])
    np.testing.assert_array_equal(state["mean"][:, 0], [1, 1.375, 1.75, 1.875])
    np.testing.assert_allclose(
        fit.state_covariance(), [[np.exp(-1) if algorithm == "meanfield" else 0.75**2]]
    )
    assert "variational_state" in fit.to_datatree().children
    np.testing.assert_array_equal(open_history(path).values, fit.trace_array)
    restored = from_archive_tree(archive_tree(fit))
    assert restored.state_history.identical(state)
    assert restored.state_covariance().item() == fit.state_covariance().item()


@pytest.mark.bridge
def test_state_capture_without_elbo_rows(fake_model):  # noqa: F811
    fit = fake_model.vi(
        iter=3, eval_elbo=100, draws=1, save_history=False, save_state=True, state_stride=20
    )
    assert fit.history_array is None
    assert fit.state_history.iteration.values.tolist() == [0, 3]


@pytest.mark.bridge
def test_trace_restarts(fake_model, tmp_path):  # noqa: F811
    evaluations = tmp_path / "evaluations"
    states = tmp_path / "states"
    opt = fake_model.optimize_restarts(
        runs=2, seed=2, parallel_runs=2, evaluation_directory=evaluations
    )
    vi = fake_model.vi_restarts(
        runs=2, seed=2, parallel_runs=2, iter=3, draws=1, state_directory=states
    )
    for result, directory in ((opt, evaluations), (vi, states)):
        restored = from_archive_tree(archive_tree(result))
        for i in result:
            raw = open_history(directory / f"run_{i:04d}.npy").values
            np.testing.assert_array_equal(raw, result[i].trace_array)
            np.testing.assert_array_equal(raw, restored[i].trace_array)
    with pytest.raises(ValueError, match="evaluation_directory"):
        fake_model.optimize_restarts(runs=2, evaluation_path=tmp_path / "shared.npy")
    with pytest.raises(ValueError, match="state_directory"):
        fake_model.vi_restarts(runs=2, state_path=tmp_path / "shared.npy")


def test_packed_fullrank_covariance():
    from pystan.fit import VI_COLUMNS, StanVariational, _Layout

    layout = _Layout(["x"], [(2,)], ["x.1", "x.2"], VI_COLUMNS)
    fit = StanVariational(
        np.zeros((2, 1, len(layout.columns)), order="F"), layout, method="advi_fullrank"
    )
    raw = np.array([[0, 1, 0, 0, 1, 0, 1], [1, 0.5, 1, 2, 2, 0.5, -3]], dtype=float)
    fit._set_trace(raw, ("x.1", "x.2"), 2, 6)
    np.testing.assert_array_equal(fit.state_covariance(), [[4, 1], [1, 9.25]])
    np.testing.assert_array_equal(fit.state_covariance(0), np.eye(2))
    assert fit.state_history.factor_row.values.tolist() == [0, 1, 1]
    assert fit.state_history.factor_column.values.tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match="Incomplete"):
        fit._set_trace(raw, ("x.1", "x.2"), 3, 6)


@pytest.mark.bridge
def test_read_schema_three(fake_model):  # noqa: F811
    from pystan._result_io import _decode, _encode

    fit = fake_model.optimize(save_history=True)
    tree = archive_tree(fit)
    archive = tree["pystan_archive"].to_dataset()
    manifest = _decode(json.loads(np.asarray(archive["manifest"], dtype=np.uint8).tobytes()))
    manifest["version"] = 3
    payload = json.dumps(_encode(manifest), ensure_ascii=False, allow_nan=False).encode("utf-8")
    archive = archive.drop_vars("manifest")
    archive["manifest"] = ("manifest_byte", np.frombuffer(payload, dtype=np.uint8))
    archive.attrs["pystan_schema_version"] = 3
    tree["pystan_archive"] = archive
    tree.attrs["pystan_result_schema"] = 3
    restored = from_archive_tree(tree)
    assert restored.trace_array is None
    np.testing.assert_array_equal(restored.history_array, fit.history_array)


@pytest.mark.bridge
def test_read_schema_four_with_trace(fake_model):  # noqa: F811
    from pystan._result_io import _decode, _encode

    fit = fake_model.optimize(save_evaluations=True)
    tree = archive_tree(fit)
    archive = tree["pystan_archive"].to_dataset()
    manifest = _decode(json.loads(np.asarray(archive["manifest"], dtype=np.uint8).tobytes()))
    manifest["version"] = 4
    payload = json.dumps(_encode(manifest), ensure_ascii=False, allow_nan=False).encode("utf-8")
    archive = archive.drop_vars("manifest")
    archive["manifest"] = ("manifest_byte", np.frombuffer(payload, dtype=np.uint8))
    archive.attrs["pystan_schema_version"] = 4
    tree["pystan_archive"] = archive
    tree.attrs["pystan_result_schema"] = 4
    restored = from_archive_tree(tree)
    assert restored.evaluation_history.identical(fit.evaluation_history)


@pytest.mark.bridge
def test_newton_evaluations(fake_model, tmp_path):  # noqa: F811
    path = tmp_path / "newton.npy"
    fit = fake_model.optimize(algorithm="Newton", evaluation_path=path, seed=3)
    plain = fake_model.optimize(algorithm="Newton", seed=3)
    np.testing.assert_array_equal(fit.optimized_params_np, plain.optimized_params_np)
    np.testing.assert_array_equal(fit.evaluation_history.alpha, [0, 1, 0.5, 0.25])
    np.testing.assert_array_equal(fit.evaluation_history.gradient[:, 0], [-2, np.nan, 3, 0])
    assert fit.evaluation_history.accepted.values.tolist() == [True, False, False, True]
    np.testing.assert_array_equal(open_history(path).values, fit.trace_array)
    restored = from_archive_tree(archive_tree(fit))
    assert restored.evaluation_history.identical(fit.evaluation_history)


@pytest.mark.bridge
@pytest.mark.parametrize("algorithm", ["meanfield", "fullrank"])
@pytest.mark.parametrize("save_state", [False, True])
def test_advi_eta_history(fake_model, algorithm, save_state):  # noqa: F811
    kwargs = dict(algorithm=algorithm, seed=5, iter=3, draws=2, save_state=save_state)
    fit = fake_model.vi(**kwargs, save_eta_history=True)
    plain = fake_model.vi(**kwargs)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    if save_state:
        np.testing.assert_array_equal(fit.trace_array, plain.trace_array)
    else:
        assert fit.state_history is None
    assert plain.eta_adaptation is None
    eta = fit.eta_adaptation
    np.testing.assert_array_equal(eta.eta, [100, 10, 1])
    np.testing.assert_array_equal(eta.elbo, [np.nan, -5, -6])
    assert eta.failed.values.tolist() == [True, False, False]
    assert eta.selected.values.tolist() == [False, True, False]
    assert eta.initial_elbo.item() == -12
    assert eta.selected_eta.item() == 10
    assert "variational_eta_adaptation" in fit.to_datatree().children
    assert from_archive_tree(archive_tree(fit)).eta_adaptation.identical(eta)
    assert not fit._eta_history.flags.writeable


@pytest.mark.bridge
def test_advi_eta_disabled(fake_model):  # noqa: F811
    fit = fake_model.vi(iter=3, draws=1, adapt_engaged=False, save_eta_history=True)
    assert fit.eta_adaptation.sizes["eta_trial"] == 0
    assert fit.eta_adaptation.attrs["adaptation_performed"] == 0
    assert np.isnan(fit.eta_adaptation.selected_eta.item())
    assert from_archive_tree(archive_tree(fit)).eta_adaptation.identical(fit.eta_adaptation)


@pytest.mark.bridge
@pytest.mark.parametrize("num_paths", [1, 3])
@pytest.mark.parametrize("matrices", [False, True])
def test_pathfinder_approximation_history(fake_model, tmp_path, num_paths, matrices):  # noqa: F811
    path = tmp_path / "approximation.npy"
    kwargs = dict(num_paths=num_paths, num_draws=10, num_elbo_draws=3, seed=7)
    fit = fake_model.pathfinder(**kwargs, approximation_path=path, save_matrices=matrices)
    plain = fake_model.pathfinder(**kwargs)
    np.testing.assert_array_equal(fit.draws(), plain.draws())
    assert fit.history is None  # independent from the original history
    assert fit.trace_seen == 2 * num_paths
    for p in range(1, num_paths + 1):
        ds = fit.approximation_for_path(p)
        np.testing.assert_array_equal(ds.iteration, [0, 1])
        np.testing.assert_array_equal(ds.elbo, [np.nan, -2])
        np.testing.assert_array_equal(ds.became_best, [np.nan, 1])
        assert ds["rank"][-1].item() == 1
    if matrices:
        np.testing.assert_array_equal(fit.approximation_covariance(), [[0.25]])
        assert np.isnan(fit.approximation_history.Qk).all()
        with pytest.raises(ValueError, match="no successful"):
            fit.approximation_covariance(0)
    else:
        assert "L_approx" not in fit.approximation_history
        with pytest.raises(ValueError, match="save_matrices"):
            fit.approximation_covariance()
    assert "pathfinder_approximations" in fit.to_datatree().children
    np.testing.assert_array_equal(open_history(path).values, fit.trace_array)
    restored = from_archive_tree(archive_tree(fit))
    assert restored.approximation_history.identical(fit.approximation_history)


def test_sparse_pathfinder_covariance():
    from pystan._history import trace_columns
    from pystan.fit import PATHFINDER_COLUMNS, StanPathfinder, _Layout

    layout = _Layout(["x"], [(3,)], ["x.1", "x.2", "x.3"], PATHFINDER_COLUMNS)
    fit = StanPathfinder(
        np.zeros((2, 1, len(layout.columns)), order="F"), layout, method="pathfinder"
    )
    # Sparse factor rank two, alpha=[1, 4, 9], Q the first two basis vectors.
    raw = np.full((2, len(trace_columns(3, 8, 2))), np.nan)
    raw[:, :2] = [[0, 1], [1, 1]]
    raw[1, 2:9] = [-2, -np.inf, 10, 1, 0, 2, 0.125]
    raw[1, 9:] = [0, 0, 0, 1, 4, 9, 2, 0.5, 0, 3, 1, 0, 0, 1, 0, 0]
    fit._set_trace(raw, ("x.1", "x.2", "x.3"), 2, 8, 2)
    np.testing.assert_allclose(
        fit.approximation_covariance(), [[4.25, 3, 0], [3, 36, 0], [0, 0, 9]]
    )


@pytest.mark.bridge
@pytest.mark.parametrize("method", ["optimize", "vi", "pathfinder"])
def test_live_trace_batches(fake_model, tmp_path, method):  # noqa: F811
    from threading import get_ident

    caller = get_ident()
    batches = []

    def callback(batch):
        assert get_ident() == caller
        assert not batch.values.flags.writeable
        batches.append(batch)

    kwargs = {
        "optimize": {"evaluation_path": tmp_path / "eval.npy"},
        "vi": {"iter": 3, "draws": 1},
        "pathfinder": {"num_draws": 3, "num_elbo_draws": 2},
    }[method]
    fit = getattr(fake_model, method)(**kwargs, on_trace=callback)
    assert batches[0].start == 0
    assert batches[-1].stop == len(fit.trace_array)
    np.testing.assert_array_equal(np.concatenate([b.values for b in batches]), fit.trace_array)
    assert batches[0].columns == fit.trace_columns


@pytest.mark.bridge
def test_live_trace_restarts(fake_model):  # noqa: F811
    from threading import get_ident

    caller = get_ident()
    batches = []

    def callback(batch):
        assert get_ident() == caller
        batches.append(batch)

    fits = fake_model.optimize_restarts(runs=2, parallel_runs=2, on_trace=callback)
    for i, fit in fits.items():
        np.testing.assert_array_equal(
            np.concatenate([b.values for b in batches if b.run_id == i]), fit.trace_array
        )
