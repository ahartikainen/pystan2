# Runnable Jupyter notebooks

These notebooks embed their model sources and example data. They do not
need the repository's example modules, and contain no precomputed inference
results. Install the package and prepare the local Stan toolchain first:

```sh
python -m pip install -e ".[docs,notebook]"
python -m pystan install --jobs 2
```

Open the downloaded notebook with JupyterLab using that environment.

| Notebook | Contents |
| --- | --- |
| [Normal mean](../examples/notebooks/normal.ipynb) | Analytical posterior, NUTS, optimization, ADVI, multipath Pathfinder, Laplace, histories |
| [Eight Schools](../examples/notebooks/eight_schools.ipynb) | Hierarchical model, diagnostics, named axes, partial pooling |
| [Linear regression](../examples/notebooks/regression.ipynb) | Posterior predictive intervals, ArviZ summaries, pointwise PSIS-LOO |

Regenerate the notebooks after editing the models with `python tools/generate_notebooks.py`, then run `ruff check --fix examples/notebooks` and `ruff format examples/notebooks`.
