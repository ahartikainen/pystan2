# Reproducible models from PosteriorDB

[PosteriorDB](https://github.com/stan-dev/posteriordb) pairs probabilistic models with datasets, metadata and, for selected cases, reference posterior draws. Reference draws are numerical approximations, not exact ground truth. Keep the revision and the pairing between model, data and reference fixed. Never use reference draws to initialize or tune the sampler when evaluating it independently.

## Run a verified case

From the repository checkout, obtain the PosteriorDB revision pinned in `benchmarks/posteriordb_cases.json`. The benchmark reader accepts its checkout or original ZIP without extracting nested data archives. The [database layout](https://github.com/stan-dev/posteriordb/blob/master/doc/DATABASE_CONTENT.md) describes the metadata and file organization.

```python
from benchmarks.posteriordb_compare import Database, load_case, manifest, aligned_draws
import pystan

case = "eight_schools-eight_schools_noncentered"
print(manifest()["revision"])
db = Database("posteriordb-master.zip")
try:
    code, data, names, reference, spec = load_case(db, case)
finally:
    db.close()
model = pystan.compile_model(code, services="lazy", timing="detailed")
posterior = model.bind(data)
fit = posterior.sample(chains=4, warmup=1000, draws=1000, seed=42)
matched = aligned_draws(fit.to_numpy(), names, (4, 1000))
print(names, matched.shape, reference.shape)
```

`load_case` checks the pinned SHA-256 for each input and reference file. It returns reference arrays in `(chain, draw, scalar_variable)` order; `aligned_draws` matches one-based Stan scalar names without relying on column order. Transformed parameters such as `theta` in noncentered Eight Schools are essential when matching the reference. For other cases, the database metadata points to `models/stan`, `data/data/*.json.zip` and the reference draws when available. Not every posterior has a usable reference set. The manifest covers only the validated pinned subset; an unrelated database revision must be audited before updating it.

## Compare quantities, not draw-by-draw values

```python
import numpy as np

for i, name in enumerate(names):
    ours = matched[..., i].reshape(-1)
    ref = reference[..., i].reshape(-1)
    print(
        name,
        np.mean(ours),
        np.mean(ref),
        np.quantile(ours, [0.05, 0.5, 0.95]),
        np.quantile(ref, [0.05, 0.5, 0.95]),
    )
```

These summaries do not account for Monte Carlo uncertainty. Use bulk/tail ESS, R-hat, MCSE and distributional comparisons; distinguish a valid posterior discrepancy from poor mixing. The two Eight Schools parameterizations target the same constrained quantities but have very different geometries.

The existing [PosteriorDB benchmark](posteriordb-benchmark.md) records randomized paired same-runner repetitions, per-draw ESS, ESS/s, ESS/n, reference hashes and runner details. Start with a small pilot before expanding the workload. Its experimental RMHMC comparison is not a general evaluation of all RMHMC algorithms. See [timing and benchmarking](timing.md) for interpreting its timing denominators. R users can use the [posteriordb R package](https://github.com/stan-dev/posteriordb-r) and [posterior](https://mc-stan.org/posterior/) to access and summarize the same reference quantities.
