import pickle

import numpy as np
import pytest

from pystan.fit import NUTS_COLUMNS, StanFit, _Layout


@pytest.fixture
def fit():
    # Matrix columns are in Stan column-major order; array columns are in a
    # deliberately different order. Each entry identifies column, chain, draw.
    names = ["theta", "matrix", "array", "empty", "log_lik", "y_rep"]
    dims = [(), (2, 3), (2, 3), (0,), (2,), (2,)]
    flat = ["theta"] + [f"matrix.{i}.{j}" for j in range(1, 4) for i in range(1, 3)]
    flat += [f"array.{i}.{j}" for i in range(1, 3) for j in range(1, 4)]
    flat += ["log_lik.1", "log_lik.2", "y_rep.1", "y_rep.2"]
    layout = _Layout(names, dims, flat, NUTS_COLUMNS)
    arr = np.empty((7, 3, len(layout.columns)), dtype=np.float64, order="F")
    for c in range(arr.shape[2]):
        arr[:, :, c] = 100 * c + 10 * np.arange(3)[None, :] + np.arange(7)[:, None]
    return StanFit(arr, layout, warmup=2, seed=123, chain_ids=[2, 4, 6], data={"y": [1, 2]})


def test_raw(fit):
    assert fit.draws().shape == (5, 3, 24)
    assert fit.draws(inc_warmup=True).flags.f_contiguous
    assert not fit.draws().flags.writeable
    assert np.shares_memory(fit.draws(), fit.draws(inc_warmup=True))
    assert fit.num_draws_sampling == 5
    assert fit.num_draws_warmup == 2
    np.testing.assert_array_equal(
        fit.draws(concat_chains=True)[:, 0],
        np.concatenate([np.arange(2, 7) + 10 * c for c in range(3)]),
    )


def test_shapes_and_order(fit):
    raw = fit.draws()
    for name in ["matrix", "array"]:
        a = fit.extract(name, permuted=False)[name]
        assert a.shape == (5, 3, 2, 3)
        assert np.shares_memory(a, raw)
        assert not a.flags.writeable
        for i in range(2):
            for j in range(3):
                index = fit.column_names.index(f"{name}.{i + 1}.{j + 1}")
                np.testing.assert_array_equal(a[:, :, i, j], raw[:, :, index])
        np.testing.assert_array_equal(fit.stan_variable(name), a.reshape(15, 2, 3, order="F"))
    assert fit.stan_variable("empty").shape == (15, 0)
    assert np.shares_memory(
        fit.stan_variable("matrix", inc_warmup=True), fit.draws(inc_warmup=True)
    )


def test_non_affine_layout():
    layout = _Layout(["x"], [(2, 2)], ["x.2.2", "x.1.1", "x.2.1", "x.1.2"], ("lp__",))
    raw = np.asfortranarray(np.arange(20.0, dtype=np.float64).reshape(2, 2, 5))
    fit = StanFit(raw, layout)
    a = fit.extract("x", permuted=False)["x"]
    for i in range(2):
        for j in range(2):
            np.testing.assert_array_equal(
                a[:, :, i, j], raw[:, :, layout.lookup[f"x.{i + 1}.{j + 1}"]]
            )


def test_legacy_and_pickle(fit):
    ex = fit.extract(permuted=True)
    assert ex["theta"].shape == (15,)
    assert ex["matrix"].shape == (15, 2, 3)
    assert ex["empty"].shape == (15, 0)
    assert fit.extract("empty", permuted=False)["empty"].shape == (5, 3, 0)
    empty = fit.extract("empty", permuted=True, dtypes={"empty": np.int32})["empty"]
    assert empty.shape == (15, 0) and empty.dtype == np.int32
    np.testing.assert_array_equal(ex["matrix"][:, 0, 0] - ex["theta"], 100)
    assert fit.flatnames[-1] == "lp__"
    assert "matrix[2,3]" in fit.flatnames
    assert fit.extract(permuted=False).shape == (5, 3, 18)
    assert len(fit.sim["samples"]) == 3
    assert np.shares_memory(fit.sim["samples"][0].chains["theta"], fit.draws())
    assert len(fit.get_sampler_params(False)) == 3
    restored = pickle.loads(pickle.dumps(fit))
    assert not restored.draws().flags.writeable
    np.testing.assert_array_equal(restored["theta"], fit["theta"])


def test_arviz(fit):
    pytest.importorskip("xarray")
    tree = fit.to_datatree(
        posterior_predictive="y_rep",
        log_likelihood={"y": "log_lik"},
        observed_data="y",
        coords={"observation": [1, 2]},
        dims={"y": ["observation"], "y_rep": ["observation"]},
        save_warmup=True,
    )
    assert tree["posterior"]["theta"].shape == (3, 5)
    assert tree["posterior"]["matrix"].shape == (3, 5, 2, 3)
    assert tree["log_likelihood"]["y"].shape == (3, 5, 2)
    assert tree["sample_stats"]["diverging"].dtype == bool
    assert tree["posterior_predictive"]["y_rep"].shape == (3, 5, 2)
    assert tree["warmup_posterior"]["theta"].shape == (3, 2)
    np.testing.assert_array_equal(tree["posterior"]["chain"], [2, 4, 6])


def test_pandas_xarray(fit):
    pytest.importorskip("pandas")
    pytest.importorskip("xarray")
    frame = fit.draws_pd(["matrix", "theta"])
    assert frame.shape == (15, 7)
    assert fit.draws_xr(["matrix"])["matrix"].shape == (3, 5, 2, 3)


def test_arviz_legacy(fit):
    az = pytest.importorskip("arviz")
    if int(az.__version__.split(".")[0]) >= 1:
        pytest.skip("ArviZ 0.x only")
    tree = fit.to_inference_data(observed_data="y")
    assert tree.posterior.theta.shape == (3, 5)
    legacy = az.from_pystan(posterior=fit, log_likelihood=False)
    assert legacy.posterior.theta.shape == (3, 5)


def test_current_arviz_analysis(fit):
    az = pytest.importorskip("arviz")
    if int(az.__version__.split(".")[0]) < 1:
        pytest.skip("Current ArviZ DataTree API required")
    tree = fit.to_datatree(log_likelihood={"y": "log_lik"}, observed_data="y")
    assert az.convert_to_datatree(tree) is tree
    # Check actual ArviZ, not just its data converter.
    summary = az.summary(tree, var_names=["theta"], kind="stats")
    assert not summary.empty
    np.testing.assert_array_equal(tree.posterior.theta, fit.draws_xr(["theta"]).theta)


def test_arviz_netcdf_roundtrip(fit, tmp_path):
    az = pytest.importorskip("arviz")
    pytest.importorskip("h5netcdf")
    xr = pytest.importorskip("xarray")
    if int(az.__version__.split(".")[0]) < 1:
        pytest.skip("Current ArviZ DataTree API required")
    tree = fit.to_datatree(
        posterior_predictive="y_rep",
        log_likelihood={"y": "log_lik"},
        observed_data="y",
        coords={"observation": [10, 20]},
        dims={"y": ["observation"], "y_rep": ["observation"]},
        save_warmup=True,
    )
    path = tmp_path / "fit.nc"
    tree.to_netcdf(path, engine="h5netcdf")
    with az.from_netcdf(path, engine="h5netcdf") as restored:
        assert set(restored.groups) == set(tree.groups)
        for name in tree.children:
            xr.testing.assert_equal(restored[name].to_dataset(), tree[name].to_dataset())
        assert not az.summary(restored, var_names=["theta"], kind="stats").empty
    # The current generic converter should also open an ArviZ file by path.
    with az.convert_to_datatree(str(path), engine="h5netcdf") as restored:
        xr.testing.assert_equal(restored.posterior.to_dataset(), tree.posterior.to_dataset())


def test_ordered_default(fit):
    assert fit.extract().shape == (5, 3, 18)
    np.testing.assert_array_equal(fit["theta"], fit.draws()[:, :, fit._layout.lookup["theta"]])
    np.testing.assert_array_equal(fit.extract("theta")["theta"], fit["theta"])
    assert np.shares_memory(fit["theta"], fit.draws())
    assert not fit["theta"].flags.writeable
    assert fit.variable("theta", copy=True).flags.writeable
    assert "_permutations" not in fit.__dict__
    assert fit.extract("theta", permuted=True)["theta"].shape == (15,)


def test_output_block_metadata():
    from pystan.fit import _Layout

    metadata = "P\t1\nV\tx\nV\ttp\nV\tgq\nV\tempty\t0\nC\tx\nC\ttp\nC\tgq\nA\tx\nB\tx\nU\tx\nT\tx\nT\ttp\nT\tempty\nG\tx\nG\tgq\n"
    for tp, gq, expected in (
        (False, False, ["x"]),
        (True, False, ["x", "tp", "empty"]),
        (False, True, ["x", "gq"]),
        (True, True, ["x", "tp", "gq", "empty"]),
    ):
        layout, n = _Layout.from_metadata(metadata, (), save_transformed=tp, save_generated=gq)
        assert n == 1
        assert list(layout.variables) == expected
        assert list(layout.flat) == [name for name in expected if name != "empty"]
