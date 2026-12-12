"""Partial result assembly and selective archive access, independently of Stan."""

import json

import numpy as np
import pytest

from pystan._progress import DrawBatch, HistoryBatch
from pystan._result_io import archive_tree
from pystan.compatibility import FitArchive, PartialInference, StanMCMC, open_fit, read_partial
from pystan.fit import NUTS_COLUMNS, _Layout


def draw(chain, start, stop, *, columns=("lp__", "x"), warmup=2):
    values = np.arange(start * len(columns), stop * len(columns), dtype=np.float64).reshape(
        -1, len(columns)
    )
    return DrawBatch(chain, start, stop, warmup, columns, values)


def test_partial_ragged_chains_and_history():
    history = HistoryBatch(
        1, "variational", 0, 2, ("iteration", "elapsed_seconds", "elbo"), np.ones((2, 3))
    )
    partial = PartialInference(
        [draw(2, 0, 3), draw(4, 0, 1), draw(2, 3, 5), history], state="paused"
    )
    assert partial.chains[2].num_rows == 5
    assert partial.chains[4].num_rows == 1
    assert partial.chains[4].num_warmup == 1
    assert partial.chains[2].column("x").tolist() == [1, 3, 5, 7, 9]
    assert not partial.chains[2].values.flags.writeable
    assert partial.histories["variational", 1].num_rows == 2
    tree = partial.to_datatree()
    assert tree.attrs["state"] == "paused"
    assert "posterior" not in tree.children
    assert tree["chain_2"].sizes["row"] == 5
    assert tree["chain_4"].sizes["row"] == 1
    with pytest.raises(KeyError):
        partial.chains[2].column("missing")


@pytest.mark.parametrize(
    "batch",
    [draw(1, 1, 3), draw(1, 3, 4), draw(1, 2, 4, columns=("x", "lp__")), draw(1, 2, 4, warmup=3)],
)
def test_partial_rejects_gaps_overlaps_and_inconsistent_metadata(batch):
    with pytest.raises(ValueError, match="Noncontiguous or inconsistent"):
        PartialInference([draw(1, 0, 2), batch])


def test_old_batch_journal(tmp_path):
    # Schema before DrawBatch.method was introduced.
    batch = draw(1, 0, 2)
    fields = {k: v for k, v in vars(batch).items() if k not in {"values", "method"}}
    np.savez(
        tmp_path / "000000000000.npz",
        metadata=np.asarray(json.dumps({"type": "DrawBatch", "fields": fields})),
        values=batch.values,
    )
    result = read_partial(tmp_path)
    np.testing.assert_array_equal(result.chains[1].values, batch.values)
    assert result.chains[1].method is None


@pytest.fixture
def fit():
    layout = _Layout(["x"], [()], ["x"], NUTS_COLUMNS)
    raw = np.asfortranarray(
        np.arange(10 * 2 * len(layout.columns), dtype=np.float64).reshape(10, 2, -1)
    )
    return StanMCMC(raw, layout, warmup=2, chain_ids=[3, 5])


def test_lazy_archive_indexing(fit):
    import xarray as xr
    from xarray.backends import BackendArray
    from xarray.core import indexing

    raw = fit.draws(inc_warmup=True)
    calls = []

    class CountingBackend(BackendArray):
        shape = raw.shape
        dtype = raw.dtype

        def __getitem__(self, key):
            return indexing.explicit_indexing_adapter(
                key, self.shape, indexing.IndexingSupport.BASIC, self.get
            )

        def get(self, key):
            calls.append(key)
            return raw[key]

    tree = archive_tree(fit)
    node = tree["pystan_archive"]
    ds = node.to_dataset()
    ds["native_values"] = xr.Variable(
        ("native_row", "native_chain", "native_column"),
        indexing.LazilyIndexedArray(CountingBackend()),
    )
    tree["pystan_archive"] = xr.DataTree(ds)
    closed = []
    tree.set_close(lambda: closed.append(True))
    with FitArchive(tree) as archive:
        assert not calls
        assert archive.run_count is None
        assert archive.history_values() is None
        selected = archive.native_values().isel(
            native_row=slice(2, 5), native_chain=1, native_column=0
        )
        assert not calls
        np.testing.assert_array_equal(selected.values, raw[2:5, 1, 0])
        assert len(calls) == 1
        assert calls[0][0] == slice(2, 5, 1)
        np.testing.assert_array_equal(archive.load().draws(inc_warmup=True), raw)
        with pytest.raises(ValueError, match="single fit"):
            archive.native_values(run=1)
    assert closed == [True]
    with pytest.raises(RuntimeError, match="closed"):
        _ = archive.tree


@pytest.mark.parametrize("storage", ["netcdf", "zarr2", "zarr3"])
def test_open_fit_storage(fit, tmp_path, storage):
    if storage == "netcdf":
        pytest.importorskip("h5netcdf")
        path = tmp_path / "fit.nc"
        fit.to_netcdf(path)
    else:
        pytest.importorskip("zarr")
        path = tmp_path / "fit.zarr"
        fit.to_zarr(path, zarr_format=int(storage[-1]))
    with open_fit(path) as archive:
        np.testing.assert_array_equal(
            archive.group("posterior").x.isel(draw=slice(1, 4)).values,
            fit.to_datatree().posterior.x.isel(draw=slice(1, 4)).values,
        )
        np.testing.assert_array_equal(
            archive.native_values().isel(native_row=slice(1, 4)).values,
            fit.draws(inc_warmup=True)[1:4],
        )
        np.testing.assert_array_equal(archive.load().draws(), fit.draws())


def test_partial_variable_shapes():
    batch = draw(1, 0, 3, columns=("lp__", "x.2.2", "x.1.1", "x.2.1", "x.1.2"))
    stream = PartialInference([batch]).chains[1]
    actual = stream.variable("x")
    assert actual.shape == (3, 2, 2)
    np.testing.assert_array_equal(actual[:, 1, 1], batch.values[:, 1])
    np.testing.assert_array_equal(actual[:, 0, 0], batch.values[:, 2])
    np.testing.assert_array_equal(actual[:, 1, 0], batch.values[:, 3])
    np.testing.assert_array_equal(actual[:, 0, 1], batch.values[:, 4])
    assert not actual.flags.writeable


def test_complete_path_counts_chunked(monkeypatch):
    from pystan import _progress
    from pystan._history import complete_path_counts

    monkeypatch.setattr(_progress, "batch_rows", lambda width: 3)
    assert complete_path_counts(np.array([2.0, 1.0, 3.0, 1.0, 3.0, 2.0]), 3, 2)
    for invalid in (
        [2.0, 1.0, 3.0, 1.0, 3.0, 3.0],
        [2.0, 1.0, 3.0, 1.0, 3.0, np.nan],
        [2.0, 1.0, 3.0, 1.0, 3.0, 2.5],
        [2.0, 1.0, 3.0, 1.0, 3.0, 4.0],
    ):
        assert not complete_path_counts(np.array(invalid), 3, 2)
    assert not complete_path_counts(np.ones(3), 3, 2)
