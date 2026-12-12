"""Check documentation and exercise example analysis with synthetic results.

These tests do NOT validate real Stan inference. The Linux native CI example
step compiles and runs the actual example models using short inference budgets.
"""

import ast
import re
from pathlib import Path

import numpy as np
import pytest

from examples import eight_schools, normal, regression
from examples._common import save_roundtrip, summary
from pystan.compatibility import SamplingTuning, StanMCMC, StanVariational
from pystan.fit import NUTS_COLUMNS, VI_COLUMNS, _Layout

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_links_and_python_syntax():
    docs = [ROOT / "README.md", ROOT / "docs-home.md", *(ROOT / "docs").glob("*.md")]
    for path in docs:
        text = path.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            target = link.split("#", 1)[0]
            if target and "://" not in target:
                assert (path.parent / target).exists() or (
                    path.parent / target
                ).resolve() == ROOT / "docs/api-index.md", (path, target)
        for snippet in re.findall(r"^```python\n(.*?)^```", text, flags=re.M | re.S):
            compile(snippet, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_site_staging_and_homepage(monkeypatch, tmp_path):
    from tools import stage_docs

    destination = tmp_path / "site-source"
    monkeypatch.setattr(stage_docs, "DESTINATION", destination)
    stage_docs.stage_docs()
    assert (destination / "README.md").read_bytes() == (ROOT / "docs-home.md").read_bytes()
    assert not (destination / "docs-home.md").exists()
    for asset in ("brand/pystan-mark.svg", "stylesheets/pystan.css"):
        assert (destination / "assets" / asset).read_bytes() == (
            ROOT / "docs" / "assets" / asset
        ).read_bytes()
    assert (destination / "examples" / "models" / "normal.stan").is_file()
    assert (destination / "docs" / "index.md").is_file()
    assert (destination / "LICENSE").is_file()
    assert not (destination / "pystan").exists()
    assert (
        "https://ahartikainen.github.io/pystan2/"
        in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[2]
    )
    stale = destination / "stale.txt"
    stale.write_text("old build", encoding="utf-8")
    stage_docs.stage_docs()
    assert not stale.exists()


def _mcmc(variables, data):
    """Construct an actual result class without any compiled model."""
    dims = [v.shape[2:] for v in variables.values()]
    flat = [
        name + "".join(f".{i + 1}" for i in index)
        for name, shape in zip(variables, dims, strict=True)
        for index in np.ndindex(shape)
    ]
    layout = _Layout(list(variables), dims, flat, NUTS_COLUMNS)
    rows, chains = next(iter(variables.values())).shape[:2]
    raw = np.zeros((rows, chains, len(layout.columns)), order="F")
    for name, values in variables.items():
        for index in np.ndindex(values.shape[2:]):
            column = name + "".join(f".{i + 1}" for i in index)
            raw[:, :, layout.lookup[column]] = values[(slice(None), slice(None), *index)]
    rng = np.random.default_rng(42)
    for name, value in {
        "lp__": -rng.exponential(size=(rows, chains)),
        "energy__": rng.exponential(size=(rows, chains)),
        "accept_stat__": 0.9,
        "stepsize__": 0.2,
        "treedepth__": 3,
        "n_leapfrog__": 7,
    }.items():
        raw[:, :, layout.lookup[name]] = value
    fit = StanMCMC(raw, layout, warmup=20, chain_ids=[1, 2], data=data, seed=42)
    fit._inference_settings = {"thin": 1, "max_depth": 10}
    fit._tuning = SamplingTuning("diag_e", [[1.0], [1.0]], [0.2, 0.2], (1, 2), ("mu",), "m", "d")
    return fit


class _SampleOnly:
    def __init__(self, fit):
        self.fit = fit

    def sample(self, data, *, coords, dims, **kwargs):
        assert data == self.fit.data
        return self.fit.set_labels(coords=coords, dims=dims)


@pytest.fixture
def analysis_packages():
    pytest.importorskip("arviz")
    pytest.importorskip("xarray")
    pytest.importorskip("pandas")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")


def test_regression_example_analysis(analysis_packages, monkeypatch, tmp_path):
    data = regression.make_data()
    rng = np.random.default_rng(42)
    alpha = rng.normal(0.5, 0.1, size=(240, 2))
    beta = rng.normal(1.2, 0.1, size=alpha.shape)
    sigma = np.exp(rng.normal(np.log(0.5), 0.1, size=alpha.shape))
    mean = alpha[..., None] + beta[..., None] * np.asarray(data["x"])
    mean_pred = alpha[..., None] + beta[..., None] * np.asarray(data["x_new"])
    log_lik = (
        -0.5 * ((np.asarray(data["y"]) - mean) / sigma[..., None]) ** 2
        - np.log(sigma[..., None])
        - 0.5 * np.log(2 * np.pi)
    )
    fit = _mcmc(
        dict(
            alpha=alpha,
            beta=beta,
            sigma=sigma,
            log_lik=log_lik,
            y_rep=rng.normal(mean, sigma[..., None]),
            mean_pred=mean_pred,
            y_pred=rng.normal(mean_pred, sigma[..., None]),
        ),
        data,
    )
    monkeypatch.setattr(regression, "compile_model", lambda name: _SampleOnly(fit))
    assert regression.run(tmp_path, quick=True, storage=False) is fit
    for name in [
        "summary.csv",
        "loo.txt",
        "pareto-k.csv",
        "predictions.png",
        "predictive-check.png",
    ]:
        assert (tmp_path / name).stat().st_size > 0


def test_eight_schools_example_analysis(analysis_packages, monkeypatch, tmp_path):
    data = eight_schools.DATA
    rng = np.random.default_rng(42)
    mu = rng.normal(8, 3, size=(240, 2))
    tau = rng.exponential(3, size=mu.shape)
    eta = rng.normal(size=(*mu.shape, 8))
    theta = mu[..., None] + tau[..., None] * eta
    sigma = np.asarray(data["sigma"])
    log_lik = (
        -0.5 * ((np.asarray(data["y"]) - theta) / sigma) ** 2
        - np.log(sigma)
        - 0.5 * np.log(2 * np.pi)
    )
    fit = _mcmc(
        dict(mu=mu, tau=tau, eta=eta, theta=theta, log_lik=log_lik, y_rep=rng.normal(theta, sigma)),
        data,
    )
    monkeypatch.setattr(eight_schools, "compile_model", lambda name: _SampleOnly(fit))
    assert eight_schools.run(tmp_path, quick=True, storage=False) is fit
    for name in ["summary.csv", "partial-pooling.png"]:
        assert (tmp_path / name).stat().st_size > 0


def test_normal_approximation_summary(analysis_packages):
    assert normal.EXACT_MEAN == 0.75
    assert normal.EXACT_SD == 0.5
    layout = _Layout(["mu"], [()], ["mu"], VI_COLUMNS)
    raw = np.zeros((400, 1, len(layout.columns)), order="F")
    raw[:, 0, layout.lookup["mu"]] = np.random.default_rng(42).normal(
        normal.EXACT_MEAN, normal.EXACT_SD, 400
    )
    fit = StanVariational(raw, layout, method="advi_meanfield")
    table = summary(fit, ["mu"], independent=True)
    assert abs(float(table.loc["mu", "mean"]) - fit.variable("mu").mean()) < 0.02
    assert not {"r_hat", "ess_bulk", "ess_tail"} & set(table.columns)


def test_example_storage_roundtrip(tmp_path):
    pytest.importorskip("h5netcdf")
    pytest.importorskip("zarr", minversion="3.0")
    pytest.importorskip("xarray")
    fit = _mcmc({"mu": np.random.default_rng(42).normal(size=(30, 2))}, normal.DATA)
    save_roundtrip(fit, tmp_path)


def test_generated_public_reference():
    from tools.generate_reference import generate

    text = generate(ROOT)
    for name in (
        "StanModel",
        "StanMCMC",
        "StanOptimization",
        "InferenceSession",
        "CheckpointRun",
        "CheckpointNotebookInference",
        "posterior_tail",
        "sample",
        "pathfinder",
        "to_datatree",
        "load_fit",
    ):
        assert f"`{name}`" in text
    assert "num_paths" in text
    assert "`CompiledFunction`" in text and "`LogDensity`" in text
    assert "`third_derivative_product`" in text and "`value_and_gradient`" in text
    assert "`export_state`" in text and "`result_async`" in text


def test_runnable_notebook_sources():
    import json

    for name in ("normal", "eight_schools", "regression"):
        path = ROOT / "examples" / "notebooks" / f"{name}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        model = None
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell["execution_count"] is None and not cell["outputs"]
            tree = ast.parse("".join(cell["source"]))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "model_code" for t in node.targets
                ):
                    model = ast.literal_eval(node.value)
        assert model == (ROOT / "examples" / "models" / f"{name}.stan").read_text(encoding="utf-8")


def test_stage_actual_example_outputs(monkeypatch, tmp_path):
    from tools import stage_docs

    destination = tmp_path / "site"
    monkeypatch.setattr(stage_docs, "DESTINATION", destination)
    results = tmp_path / "results"
    for name in ("normal", "eight-schools", "regression"):
        folder = results / name
        folder.mkdir(parents=True)
        (folder / "summary.csv").write_text("mean,sd\n0.75,0.5\n", encoding="utf-8")
        (folder / "private.nc").write_bytes(b"not for website")
    stage_docs.stage_docs(results)
    page = (destination / "docs" / "example-results.md").read_text(encoding="utf-8")
    for name in ("normal", "eight-schools", "regression"):
        assert f"../example-output/{name}/summary.csv" in page
        assert (destination / "example-output" / name / "summary.csv").is_file()
    assert not list(destination.rglob("*.nc"))


def test_release_guides_and_themes():
    from tools.generate_reference import generate

    text = generate(ROOT)
    import pystan

    for name in pystan.__all__:
        assert f"`{name}`" in text
    for name in ("Measurement", "DrawTiming", "sampling_profile", "draw_timing", "__call__"):
        assert f"`{name}`" in text
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in (
        "quickstart",
        "inputs",
        "inference",
        "analysis",
        "execution",
        "numerical",
        "extensions",
        "external-samplers",
        "timing",
        "interoperability",
        "compatibility-guide",
        "posteriordb",
    ):
        assert f"docs/{page}.md" in config
    for theme in ("light mode", "dark mode", "night mode", "Stan theme", "system preference"):
        assert theme in config
    workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    assert "inputs.publish" in workflow
    assert "mkdocs build --strict" in workflow


def test_external_sampler_example():
    from examples.external_sampler import random_walk

    def density(q):
        return -0.5 * np.dot(q, q)

    samples, accepted = random_walk(density, [0.0], draws=8000, warmup=1000, seed=17)
    assert samples.shape == (8000, 1)
    assert accepted.shape == (8000,)
    np.testing.assert_array_equal(samples[1:][~accepted[1:]], samples[:-1][~accepted[1:]])
    assert abs(samples.mean()) < 0.15
    assert 0.8 < samples.std() < 1.2
