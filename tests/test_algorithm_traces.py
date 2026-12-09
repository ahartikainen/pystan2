"""Native hook, overlay and detailed result schema regression tests."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pystan import open_history
from pystan._build import BuildError
from pystan._instrumentation import _PATCHES, instrument_headers
from pystan._result_io import archive_tree, from_archive_tree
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
    path, content = next(iter(originals.items()))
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
    with pytest.raises(ValueError, match="LBFGS and BFGS"):
        fake_model.optimize(algorithm="Newton", save_evaluations=True)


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
