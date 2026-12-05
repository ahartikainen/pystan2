"""Real Stan tests: opt in after preparing the pinned toolchain."""
import os

import numpy as np
import pytest

from pystan import StanModel, build_models

pytestmark = [pytest.mark.native, pytest.mark.skipif(os.environ.get('PYSTAN_RUN_NATIVE') != '1',
                                                    reason='Native Stan toolchain not enabled')]
NORMAL = '''data { int<lower=1> N; vector[N] y; }
parameters { real mu; }
model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
generated quantities { vector[N] log_lik; for (i in 1:N) log_lik[i] = normal_lpdf(y[i] | mu, 1); }'''
FIXED = '''generated quantities { matrix[2,3] m; array[2,3] real a;
for (i in 1:2) for (j in 1:3) { m[i,j] = 10*i+j; a[i,j] = 10*i+j; } }'''


@pytest.fixture(scope='module')
def models():
    first, second, repeated = build_models([NORMAL, FIXED, NORMAL], max_workers=2)
    assert first.library_path == repeated.library_path
    return first, second


def test_sampling(models):
    model, _ = models
    kw = dict(data={'N': 4, 'y': [0.2, 0.4, -0.3, 0.1]}, chains=2,
              iter_warmup=102, iter_sampling=103, thin=3, seed=318, save_warmup=True)
    fit = model.sample(**kw, parallel_chains=2)
    assert fit.draws().shape == (35, 2, 12)
    assert fit.num_draws_warmup == 34
    assert fit.stan_variable('log_lik').shape == (70, 4)
    assert abs(fit.stan_variable('mu').mean()) < 0.7
    assert np.isfinite(fit.draws()).all()
    np.testing.assert_array_equal(fit.draws(inc_warmup=True),
                                  model.sample(**kw, parallel_chains=1).draws(inc_warmup=True))
    assert fit.to_datatree().posterior['mu'].shape == (2, 35)
    with pytest.raises(RuntimeError):
        model.sample(data={'N': 4, 'y': [0.1]}, chains=1)


def test_fixed(models):
    _, model = models
    fit = model.sample(chains=2, iter_warmup=0, iter_sampling=5, fixed_param=True, seed=1)
    target = np.tile([[11, 12, 13], [21, 22, 23]], (10, 1, 1))
    np.testing.assert_array_equal(fit.stan_variable('m'), target)
    np.testing.assert_array_equal(fit.stan_variable('a'), target)


def test_optimize(models):
    model, _ = models
    output = model.optimize(data={'N': 3, 'y': [1., 1., 1.]}, seed=2)
    assert output['par']['mu'] == pytest.approx(0.75, abs=1e-5)
    assert np.isfinite(output['value'])
