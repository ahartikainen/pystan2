"""CmdStan-style sampling CSV exchange, separate from lossless fit persistence."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from .fit import FIXED_COLUMNS, NUTS_COLUMNS, StanFixedParam, StanMCMC, _Layout


def _layout(columns, diagnostics, variables=None):
    if columns[: len(diagnostics)] != diagnostics:
        raise ValueError("Unsupported sampler columns or order")
    flat = columns[len(diagnostics) :]
    if variables is None:
        variables = {}
        for name in flat:
            base, *indices = name.split(".")
            if not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", base) or base.endswith("__"):
                raise ValueError(f"Unsupported Stan CSV variable: {name}")
            if any(not idx.isdecimal() or int(idx) < 1 for idx in indices):
                raise ValueError(f"Invalid Stan CSV index: {name}")
            shape = tuple(map(int, indices))
            old = variables.setdefault(base, shape)
            if len(old) != len(shape):
                raise ValueError(f"Inconsistent Stan CSV dimensions: {name}")
            variables[base] = tuple(max(a, b) for a, b in zip(old, shape, strict=True))
    return _Layout(list(variables), list(variables.values()), flat, diagnostics)


def _read_chain(path):
    config, rows, adaptation, comments = {}, [], [], []
    columns = None
    adaptation_offset = None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                text = line[1:].strip()
                comments.append(text)
                if columns is None and " = " in text:
                    key, value = text.split(" = ", 1)
                    config[key] = value.removesuffix(" (Default)").strip()
                elif columns is not None:
                    if text.startswith("Adaptation"):
                        if adaptation_offset is not None:
                            raise ValueError(f"Repeated adaptation block: {path}")
                        adaptation_offset = len(rows)
                    if adaptation_offset is not None and len(rows) == adaptation_offset:
                        adaptation.append(text)
                continue
            row = next(csv.reader([line], strict=True))
            if columns is None:
                columns = tuple(row)
                if len(set(columns)) != len(columns):
                    raise ValueError(f"Duplicate CSV columns: {path}")
            else:
                if len(row) != len(columns):
                    raise ValueError(f"Wrong number of CSV columns at {path}:{number}")
                try:
                    rows.append([float(v) for v in row])
                except ValueError as exc:
                    raise ValueError(f"Non-numeric CSV row at {path}:{number}") from exc
    if columns is None or not rows:
        raise ValueError(f"No sampler draws in {path}")
    if config.get("method") != "sample":
        raise ValueError("Only CmdStan sample CSV files are supported")
    algorithm = config.get("algorithm")
    if algorithm == "fixed_param":
        diagnostics, method = FIXED_COLUMNS, "fixed_param"
    elif algorithm == "hmc" and config.get("engine", "nuts") == "nuts":
        diagnostics, method = NUTS_COLUMNS, "sample"
    else:
        raise ValueError(f"Unsupported sampling algorithm: {algorithm}")
    try:
        thin = int(config.get("thin", "1"))
        warmup = int(config["num_warmup"]) if method == "sample" else 0
        samples = int(config["num_samples"])
        save = config.get("save_warmup", "0").lower()
        if thin < 1 or warmup < 0 or samples < 1 or save not in {"0", "1", "true", "false"}:
            raise ValueError
        saved_warmup = math.ceil(warmup / thin) if save in {"1", "true"} else 0
        if len(rows) != saved_warmup + math.ceil(samples / thin):
            raise ValueError("Draw count does not match the CSV configuration")
        if adaptation_offset is not None and adaptation_offset != saved_warmup:
            raise ValueError("Adaptation block does not match saved warmup count")
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Invalid or incomplete sampling configuration in {path}: {exc}") from exc
    # The standard CSV has no representation for zero-sized variables. Our
    # exporter includes optional shape metadata in a comment, ignored by CmdStan.
    variables = None
    if "pystan_variables" in config:
        variables = dict(json.loads(config["pystan_variables"]))
        if any(
            not isinstance(dims, list) or any(type(n) is not int or n < 0 for n in dims)
            for dims in variables.values()
        ):
            raise ValueError("Invalid PyStan CSV shape metadata")
    layout = _layout(columns, diagnostics, variables)
    return dict(
        rows=np.asarray(rows, dtype=np.float64),
        config=config,
        layout=layout,
        method=method,
        warmup=saved_warmup,
        adaptation="\n".join(adaptation),
        comments=comments,
        settings=dict(
            iter_warmup=warmup, iter_sampling=samples, thin=thin, save_warmup=bool(saved_warmup)
        ),
    )


def load_csv(paths, *, data=None, model_code=""):
    """Import complete NUTS/fixed-param CSV chains, preserving saved rows.

    CSV does not identify unconstrained coordinate order or the parameter
    block. Imported adaptation comments are retained as text, not promoted to
    a reusable SamplingTuning record. No compiled model is attached.
    """
    from .model import _json_mapping

    if isinstance(paths, str | Path):
        paths = [paths]
    records = [_read_chain(p) for p in paths]
    if not records:
        raise ValueError("At least one CSV path is required")
    first = records[0]
    layout = first["layout"]
    for record in records[1:]:
        other = record["layout"]
        if (
            other.columns != layout.columns
            or [(k, v.dims) for k, v in other.variables.items()]
            != [(k, v.dims) for k, v in layout.variables.items()]
            or record["settings"] != first["settings"]
            or record["method"] != first["method"]
            or any(
                record["config"].get(k) != first["config"].get(k)
                for k in (
                    "model",
                    "stan_version_major",
                    "stan_version_minor",
                    "stan_version_patch",
                    "metric",
                    "engine",
                    "engaged",
                )
            )
        ):
            raise ValueError("CSV chains have incompatible layouts or configurations")
    ids = tuple(int(r["config"].get("id", i + 1)) for i, r in enumerate(records))
    if min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError("CSV chain IDs must be unique and nonnegative")
    seeds = [int(r["config"]["seed"]) if "seed" in r["config"] else None for r in records]
    common_seed = seeds[0] if all(seed == seeds[0] for seed in seeds) else None
    kind = StanMCMC if first["method"] == "sample" else StanFixedParam
    fit = kind(
        np.asfortranarray(np.stack([r["rows"] for r in records], axis=1)),
        layout,
        warmup=first["warmup"],
        seed=common_seed,
        chain_ids=ids,
        data=_json_mapping(data),
        model_code=model_code,
        model_name=first["config"].get("model", "csv_model"),
        messages=["\n".join(r["comments"]) for r in records],
        adaptation=[r["adaptation"] for r in records],
        method=first["method"],
    )
    fit._inference_settings = first["settings"]
    if first["method"] == "sample" and "metric" in first["config"]:
        fit._inference_settings["metric"] = first["config"]["metric"]
    fit._provenance = {
        "method": fit.method,
        "model_name": fit.model_name,
        "seed": common_seed,
        "source": "stan_csv",
        "source_chain_seeds": dict(zip(ids, seeds, strict=True)),
        "source_csv_config": [r["config"] for r in records],
        "settings": fit._inference_settings.copy(),
    }
    version = [first["config"].get("stan_version_" + part) for part in ("major", "minor", "patch")]
    if all(v is not None for v in version):
        fit._provenance["stan_version"] = ".".join(version)
    return fit


def _comment(stream, text):
    for line in str(text).splitlines() or [""]:
        stream.write(f"# {line}\n")


def _write_chain(fit, stream, c, inc_warmup):
    settings = getattr(fit, "_inference_settings", {})
    source = fit.metadata
    thin = settings.get("thin", 1)
    warmup = settings.get("iter_warmup", fit.num_draws_warmup * thin)
    samples = settings.get("iter_sampling", fit.num_draws_sampling * thin)
    save = bool(inc_warmup and fit.num_draws_warmup)
    if math.ceil(samples / thin) != fit.num_draws_sampling or (
        save and math.ceil(warmup / thin) != fit.num_draws_warmup
    ):
        raise ValueError("Result metadata and saved CSV draw counts disagree")
    method = "fixed_param" if fit.method == "fixed_param" else "hmc"
    _comment(stream, "Exported by PyStan; not a CmdStan executable log")
    version = source.get("stan_version")
    if version:
        for name, value in zip(("major", "minor", "patch"), version.split("."), strict=True):
            _comment(stream, f"stan_version_{name} = {value}")
    config = dict(
        model=fit.model_name or "csv_model",
        method="sample",
        algorithm=method,
        num_samples=samples,
        num_warmup=warmup,
        save_warmup=int(save),
        thin=thin,
        id=fit.chain_ids[c],
        sig_figs=17,
    )
    seed = source.get("source_chain_seeds", {}).get(fit.chain_ids[c], fit.seed)
    if seed is not None:
        config["seed"] = seed
    if method == "hmc":
        config["engine"] = "nuts"
        for original, exported in (
            ("metric", "metric"),
            ("max_depth", "max_depth"),
            ("adapt", "engaged"),
        ):
            if settings.get(original) is not None:
                config[exported] = (
                    int(settings[original])
                    if isinstance(settings[original], bool)
                    else settings[original]
                )
    for key, value in config.items():
        if "\n" in str(value) or "\r" in str(value):
            raise ValueError(f"Invalid multiline CSV setting: {key}")
        _comment(stream, f"{key} = {value}")
    _comment(
        stream,
        "pystan_variables = "
        + json.dumps([(n, list(v.dims)) for n, v in fit._layout.variables.items()]),
    )
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fit.column_names)
    raw = fit.draws(inc_warmup=True)
    if save:
        writer.writerows(raw[: fit.num_draws_warmup, c])
    if method == "hmc":
        adaptation = fit.get_adaptation_info()[c]
        if fit.tuning is not None:
            _comment(stream, "Adaptation record (nominal tuning)")
            _comment(stream, f"Step size = {fit.step_size[c]:.17g}")
            metric = fit.tuning.metric
            inverse = fit.inverse_metric[c]
            if metric == "unit_e":
                _comment(stream, "No free parameters for unit metric")
            else:
                _comment(
                    stream,
                    "Elements of inverse mass matrix:"
                    if metric == "dense_e"
                    else "Diagonal elements of inverse mass matrix:",
                )
                for row in np.atleast_2d(inverse):
                    _comment(stream, ",".join(format(x, ".17g") for x in row))
        elif adaptation:
            if not adaptation.startswith("Adaptation"):
                _comment(stream, "Adaptation record (from saved comments)")
            _comment(stream, adaptation)
        else:
            _comment(stream, "Adaptation record unavailable")
    writer.writerows(raw[fit.num_draws_warmup :, c])
    # Do not fabricate elapsed timings for results without a native profile.
    _comment(stream, "End of PyStan export")


def save_csv(fit, directory, *, inc_warmup=True):
    """Export one CmdStan-style CSV per chain, without overwriting files."""
    if fit.method not in {"sample", "fixed_param"}:
        raise NotImplementedError("CSV exchange currently supports NUTS and fixed-param results")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    paths = []
    try:
        for c, chain in enumerate(fit.chain_ids):
            path = directory / f"chain-{chain}.csv"
            paths.append(path)
            with path.open("x", encoding="utf-8", newline="") as stream:
                _write_chain(fit, stream, c, inc_warmup)
    except BaseException:
        for path in paths:
            path.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return tuple(paths)
