# Experimental release process

This distribution is an unofficial modernization of PyStan 2, not the official
PyStan distribution. Keep the date-based `2.YYYY.MM.DD` version synchronized
between `pyproject.toml` and `pystan/__init__.py`. Append a patch component if a
second published version on that date is needed. The private native ABI and
result schema are separate versions; bump each only for a corresponding change.

Before tagging a release:

1. Run Linux and Windows build-and-test workflows. macOS remains disabled.
2. Run **Release validation** manually on the candidate branch, or push a
   `release-validation/**` branch. It checks optional archives and ArviZ
   versions, performs conjugate SBC, and builds wheel/source artifacts.
   Enable the optional `compare_cmdstan` input only if you want to install
   a separate independent CmdStan reference and compare numerical/CSV results
   and performance. Normal release validation does not install CmdStan.
3. Review the SBC JSON and, if enabled, the paired same-host benchmark report. The analytic
   reference and empirical inference records are separate. SBC is not a proof
   of correctness; correlated MCMC ranks do not justify a multinomial test.
4. Review the isolated wheel installation and package metadata checks. In CI,
   install the built wheel in a new venv outside the checkout; test that ArviZ
   is not installed and that native inference works on Linux.
5. Confirm the documentation site and download the notebooks. Tag the exact
   commit with `v` followed by the package version. Manually dispatch the Documentation workflow on the tag to create a
   version-specific HTML artifact without replacing the live Pages site.
6. Publish only validated artifacts through an explicitly chosen distribution
   channel. No workflow automatically uploads to PyPI or impersonates the
   official package. Preserve the commit, toolchain and validation reports.

## Run the validation locally

```sh
python -m pip install -e ".[test,docs]" psutil build twine
python -m pystan install --jobs 2
python -m benchmarks.calibration --replications 100 --output reports/calibration.json
python -m build --sdist
python -m pip wheel --no-deps . -w dist
python tools/check_wheel.py dist --native
```

For optional independent comparisons only, install a separate CmdStan toolchain
and enable its integration tests:

```sh
python -m pip install cmdstanpy==1.3.0
python -c "import cmdstanpy; assert cmdstanpy.install_cmdstan(version='2.40.0', cores=2)"
python -m benchmarks.cmdstan_compare --output reports/cmdstan-comparison.json
```

Set `PYSTAN_RUN_NATIVE=1` and `PYSTAN_RUN_CMDSTAN=1` to enable the independent
comparison tests in `tests/test_cmdstan_interop.py`. Do not point `CMDSTAN` at
the PyStan standalone source tree. See [validation history](../VALIDATION.md).
The benchmark reports wall time and sampled process-tree RSS, not allocator
peak or a guaranteed cold build. Use fresh environments and matched toolchains
for publishable comparisons. Archive the raw JSON and Markdown summary.

## Migration

The modern interface returns ordered draw/chain arrays. To preserve the core
historical extraction convention, explicitly import `pystan.pystan2api`:

```python
from pystan.compatibility import pystan2api as legacy

model = legacy.StanModel(model_code="parameters { real mu; } model { mu ~ normal(0, 1); }")
fit = model.sampling(chains=4, iter=2000, warmup=1000)
mu = fit.extract()["mu"]
```

The PyStan 3-style data-bound adapter is an independent namespace:

```python
from pystan.compatibility import pystan3api as stan

model = stan.build("parameters { real mu; } model { mu ~ normal(0, 1); }", random_seed=42)
fit = model.sample(num_chains=4, num_samples=1000, num_warmup=1000)
mu = fit["mu"]
```

Use the modern top-level API for new code and `fit.to_datatree()` for labeled
axes. Model bundles are source-only; saved fit archives store results, not
native algorithm checkpoints. See the [compatibility matrix](../API_COMPATIBILITY.md)
and [result guide](results.md) before migrating a historical workflow.
