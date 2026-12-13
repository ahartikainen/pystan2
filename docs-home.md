---
title: PyStan 2
hide:
  - navigation
  - toc
---

<div class="ps-hero" markdown="1">
<div markdown="1">

Local inference · Experimental modernization
{: .ps-eyebrow }

# Bayesian modeling with Stan, in Python

Compile a Stan model once, run inference locally, and work directly with NumPy,
xarray and optional ArviZ. No HTTP inference server is required.

<div class="ps-actions" markdown="1">

[Get started](docs/quickstart.md){ .md-button .md-button--primary }
[Explore the examples](docs/index.md#learn-by-example){ .md-button }

</div>

PyStan 2.2026.12.5 · Stan 2.40.0 · Stan Math 5.4.0 · Python 3.12+
· [Build information](docs/build-info.md)
{: .ps-meta }

</div>
<div class="ps-hero-code" markdown="1">

A first posterior analysis (from the checkout)
{: .ps-code-caption }

```python
import pystan

model = pystan.compile_model(file="examples/models/normal.stan")
posterior = model.bind({"N": 3, "y": [1.0, 1.0, 1.0]})
fit = posterior.sample(
    chains=4,
    warmup=500,
    draws=1000,
    seed=42,
)

print(fit["mu"].shape)
# (4, 1000): chain, draw

import arviz as az  # optional

print(az.summary(fit.to_arviz()))
```

</div>
</div>

!!! note "Experimental, unofficial PyStan project"
    This is not an official PyStan release. Linux and Windows CI are enabled;
    macOS CI is temporarily disabled. Review the [compatibility contract](API_COMPATIBILITY.md)
    and [validation record](VALIDATION.md) before relying on a feature.

## Learn with runnable models

<div class="grid cards" markdown="1">

-   **01 · Normal mean**

    Compare NUTS, optimization, ADVI, Pathfinder and Laplace with a known
    analytical posterior. Inspect objective and ELBO histories.

    ---

    [Compare inference methods](docs/normal.md)

-   **02 · Eight Schools**

    Fit a hierarchical model, examine partial pooling, label the school
    dimension, and use ArviZ to inspect sampling diagnostics.

    ---

    [Explore hierarchical inference](docs/eight-schools.md)

-   **03 · Linear regression**

    Distinguish posterior uncertainty from predictive uncertainty, generate
    new predictions, and evaluate pointwise PSIS-LOO.

    ---

    [Work with predictions](docs/regression.md)

</div>

## From a model to usable results

<div class="grid cards" markdown="1">

-   **Native inference**

    Reuse compiled models across datasets. Select an inference method and
    access method-specific results without parsing intermediate CSV files.

    [Inference methods](docs/inference.md)

-   **Labeled results and analysis**

    Extract ordered arrays, create DataFrames, organize posterior and predictive
    groups in a DataTree, and analyze them with ArviZ.

    [Result formats and ArviZ](docs/analysis.md)

-   **Interactive workflows**

    Follow live histories in Jupyter, compare independent restarts, pause a
    native session, and save results for later analysis.

    [Sessions and checkpoints](docs/execution.md)

-   **Compatibility and internals**

    Use the modern interface or the historical API adapters. Explore model
    compilation, density derivatives, toolchains and performance details.

    [Technical reference](docs/reference.md) · [Compatibility](API_COMPATIBILITY.md)

</div>

## Explore the advanced guides

[Data and compilation](docs/inputs.md) · [Numerical interfaces](docs/numerical.md) ·
[User-defined functions](docs/extensions.md) · [External samplers](docs/external-samplers.md) ·
[Live progress and diagnostics](docs/observability.md) · [Timing and performance](docs/timing.md) · [CmdStan and R exchange](docs/interoperability.md) ·
[PosteriorDB](docs/posteriordb.md) · [PyStan 2 and 3 adapters](docs/compatibility-guide.md) ·
[Generated API index](docs/api-index.md)

Use the header theme control to choose system, light, dark, night or Stan-inspired colors.

## Install and try it

From the repository root in a fresh Python environment:

```sh
python -m pip install -e ".[docs,notebook]"
python -m pystan install --jobs 2
```

Follow the [installation guide](docs/index.md#installation-and-first-run) for
native toolchain requirements, particularly on Windows. The examples generate
actual inference outputs when executed locally; the documentation website
itself does not execute Stan.

[Source repository](https://github.com/ahartikainen/pystan2) ·
[Build this documentation](docs/building.md) · [License](LICENSE)
