import numpy as np
import pytest

from pystan.compatibility import StanFixedParam, StanMCMC, load_csv
from pystan.fit import FIXED_COLUMNS, NUTS_COLUMNS, _Layout


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("save_warmup", [False, True])
def test_csv_roundtrip(tmp_path, fixed, save_warmup):
    if fixed and save_warmup:
        pytest.skip("Fixed param has no warmup")
    diagnostics = FIXED_COLUMNS if fixed else NUTS_COLUMNS
    layout = _Layout(
        ["mu", "m", "empty"],
        [(), (2, 2), (0,)],
        ["mu", "m.1.1", "m.2.1", "m.1.2", "m.2.2"],
        diagnostics,
    )
    warmup = 2 if save_warmup else 0
    raw = np.asfortranarray(
        np.random.default_rng(42).normal(size=(3 + warmup, 2, len(layout.columns)))
    )
    raw[-1, 0, -1] = np.inf
    raw[-2, 1, -2] = np.nan
    cls = StanFixedParam if fixed else StanMCMC
    fit = cls(
        raw,
        layout,
        warmup=warmup,
        seed=13,
        chain_ids=[3, 5],
        model_name="test",
        method="fixed_param" if fixed else "sample",
    )
    fit._inference_settings = dict(
        iter_sampling=5, iter_warmup=0 if fixed else 3, thin=2, save_warmup=save_warmup
    )
    paths = fit.to_csv(tmp_path / "csv")
    result = load_csv(paths)
    assert type(result) is cls
    assert result.chain_ids == (3, 5)
    assert result.seed == 13
    assert result.num_draws_warmup == warmup
    assert result.metadata["source"] == "stan_csv"
    assert result.variable("empty").shape == (3, 2, 0)
    assert result.tuning is None
    np.testing.assert_array_equal(result.draws(inc_warmup=True), fit.draws(inc_warmup=True))
    np.testing.assert_array_equal(result.variable("m"), fit.variable("m"))
    posterior_only = load_csv(fit.to_csv(tmp_path / "posterior", inc_warmup=False))
    assert posterior_only.num_draws_warmup == 0
    np.testing.assert_array_equal(posterior_only.draws(), fit.draws())
    with pytest.raises(FileExistsError):
        fit.to_csv(tmp_path / "csv")


def test_external_cmdstan_csv(tmp_path):
    def write(path, chain_id, seed):
        path.write_text(f"""# stan_version_major = 2
# stan_version_minor = 39
# stan_version_patch = 0
# model = simple
# method = sample (Default)
# algorithm = hmc (Default)
# engine = nuts (Default)
# num_samples = 3
# num_warmup = 3
# save_warmup = 1
# thin = 2
# id = {chain_id}
# seed = {seed}
{",".join(NUTS_COLUMNS)},x.1,x.2
-1,1,1,1,1,0,1,1,2
-2,1,1,1,1,0,1,2,3
# Adaptation terminated
# Step size = 0.125
# Diagonal elements of inverse mass matrix:
# 1,1
-3,1,1,1,1,0,1,3,4
-4,1,1,1,1,0,1,4,5
# Elapsed Time: 0.2 seconds (Warm-up)
#               0.3 seconds (Sampling)
""")

    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    write(first, 1, 42)
    write(second, 2, 43)
    fit = load_csv([first, second])
    assert fit.seed is None
    assert fit.metadata["source_chain_seeds"] == {1: 42, 2: 43}
    assert fit.metadata["stan_version"] == "2.39.0"
    np.testing.assert_array_equal(fit.variable("x")[:, 0], [[3, 4], [4, 5]])
    assert "Step size = 0.125" in fit.get_adaptation_info()[0]
    with pytest.raises(ValueError, match="unique"):
        load_csv([first, first])
    second.write_text(second.read_text().replace("-4,1,1,1,1,0,1,4,5\n", ""))
    with pytest.raises(ValueError, match="Draw count"):
        load_csv([first, second])


def test_optimizer_missing_termination_code(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("# method = optimize\n# algorithm = lbfgs\nlp__,x\n-1,2\n")
    fit = load_csv(path)
    assert fit.termination_code is None
    assert fit.converged is None
    assert fit.parameter_names is None
    with pytest.raises(ValueError, match="parameter block"):
        fit.create_inits()
    fit = load_csv(path, parameter_names=["x"])
    assert fit.create_inits() == {"x": 2.0}
    assert load_csv(fit.to_csv(tmp_path / "out")).converged is None
