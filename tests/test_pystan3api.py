import numpy as np
import pytest

from pystan.compatibility import StanMCMC
from pystan.compatibility import pystan3api as stan
from pystan.fit import NUTS_COLUMNS, _Layout


def test_fit_shapes_and_order():
    layout = _Layout(
        ["x", "m", "empty"],
        [(), (2, 2), (0,)],
        ["x", "m.1.1", "m.2.1", "m.1.2", "m.2.2"],
        NUTS_COLUMNS,
    )
    raw = np.asfortranarray(np.arange(4 * 3 * len(layout.columns), dtype=float).reshape(4, 3, -1))
    fit = StanMCMC(raw, layout, warmup=1, seed=10)
    view = stan.Fit(fit)
    assert view.num_chains == 3
    assert view.save_warmup
    assert list(view) == ["x", "m", "empty"]
    assert view["x"].shape == (1, 12)
    assert view["m"].shape == (2, 2, 12)
    assert view["empty"].shape == (0, 12)
    np.testing.assert_array_equal(view["x"][0], raw[:, :, layout.lookup["x"]].ravel(order="C"))
    np.testing.assert_array_equal(view["lp__"][0], raw[:, :, 0].ravel(order="C"))
    for i in range(2):
        for j in range(2):
            col = layout.lookup[f"m.{i + 1}.{j + 1}"]
            np.testing.assert_array_equal(view["m"][i, j], raw[:, :, col].ravel(order="C"))
    assert not view["m"].flags.writeable
    with pytest.raises(KeyError):
        view["nonexistent"]
    pytest.importorskip("pandas")
    np.testing.assert_array_equal(view.to_frame().to_numpy(), raw.reshape(-1, raw.shape[-1]))
