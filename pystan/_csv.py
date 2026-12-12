"""CmdStan-style numerical CSV exchange, separate from lossless fit persistence."""

import csv
import json
import math
import re
from glob import glob
from pathlib import Path

import numpy as np

from .fit import (
    FIXED_COLUMNS,
    LAPLACE_COLUMNS,
    NUTS_COLUMNS,
    OPT_COLUMNS,
    PATHFINDER_COLUMNS,
    STATIC_COLUMNS,
    VI_COLUMNS,
    StanFixedParam,
    StanGeneratedQuantities,
    StanLaplace,
    StanMCMC,
    StanOptimization,
    StanPathfinder,
    StanVariational,
    _Layout,
)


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


def _read_table(path):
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
        raise ValueError(f"No numerical rows in {path}")
    return (
        config,
        np.asarray(rows, dtype=np.float64),
        columns,
        comments,
        adaptation,
        adaptation_offset,
    )


def _variables(config):
    if "pystan_variables" not in config:
        return None
    pairs = json.loads(config["pystan_variables"])
    variables = dict(pairs)
    if len(variables) != len(pairs) or any(
        not isinstance(dims, list) or any(type(n) is not int or n < 0 for n in dims)
        for dims in variables.values()
    ):
        raise ValueError("Invalid PyStan CSV shape metadata")
    return variables


def _read_chain(table, path):
    config, rows, columns, comments, adaptation, adaptation_offset = table
    if config.get("method") != "sample":
        raise ValueError("Only CmdStan sample CSV files are supported")
    algorithm = config.get("algorithm")
    if algorithm == "fixed_param":
        diagnostics, method = FIXED_COLUMNS, "fixed_param"
    elif algorithm == "hmc" and config.get("engine", "nuts") == "nuts":
        diagnostics, method = NUTS_COLUMNS, "sample"
    elif algorithm == "hmc" and config.get("engine") == "static":
        diagnostics, method = STATIC_COLUMNS, "sample"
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
    variables = _variables(config)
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


def load_csv(paths, *, data=None, model_code="", parameter_names=None):
    """Import complete numerical results, without inventing native state.

    Supports sampling, optimization, ADVI, Laplace, single-path Pathfinder and
    generated quantities in the supported column schemas. Standard Stan CSV
    does not identify the parameter block; optionally supply parameter_names.
    Paths may be a file, iterable, directory, or glob. No model is compiled.
    """
    from .model import _json_mapping

    if isinstance(paths, str | Path):
        path = Path(paths)
        if path.is_dir():
            paths = sorted(path.glob("*.csv"))
        elif path.is_file():
            paths = [path]
        else:
            paths = sorted(glob(str(paths)))
    paths = list(paths)
    if not paths:
        raise ValueError("At least one CSV path is required")
    tables = [_read_table(p) for p in paths]
    methods = {t[0].get("method") for t in tables}
    if len(methods) != 1:
        raise ValueError("CSV files describe different inference methods")
    if methods != {"sample"}:
        return _load_other(
            tables, data=_json_mapping(data), model_code=model_code, parameter_names=parameter_names
        )
    records = [_read_chain(t, p) for t, p in zip(tables, paths, strict=True)]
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
                    "int_time",
                    "max_depth",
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
    if first["method"] == "sample":
        fit._inference_settings["algorithm"] = first["config"].get("engine", "nuts")
        if "int_time" in first["config"]:
            fit._inference_settings["int_time"] = float(first["config"]["int_time"])
        if "max_depth" in first["config"]:
            fit._inference_settings["max_depth"] = int(first["config"]["max_depth"])
    _set_csv_metadata(fit, [r["config"] for r in records], ids, seeds, parameter_names)
    return fit


def _set_csv_metadata(fit, configs, ids, seeds, parameter_names):
    from . import __version__

    first = configs[0]
    recorded = first.get("pystan_parameters")
    if any(c.get("pystan_parameters") != recorded for c in configs):
        raise ValueError("CSV parameter block metadata differs between chains")
    if recorded is not None:
        value = json.loads(recorded)
        if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
            raise ValueError("Invalid CSV parameter block metadata")
        known = tuple(value)
        if parameter_names is not None and tuple(parameter_names) != known:
            raise ValueError("parameter_names conflicts with CSV metadata")
        parameter_names = known
    if parameter_names is not None:
        if isinstance(parameter_names, str):
            raise TypeError("parameter_names must be a sequence of names")
        names = tuple(parameter_names)
        if len(set(names)) != len(names) or not all(isinstance(n, str) for n in names):
            raise ValueError("Invalid parameter_names")
        if isinstance(fit, StanOptimization):
            if not set(names) <= fit._layout.variables.keys():
                raise ValueError("Required optimization parameters are absent")
            fit._parameter_layout = _parameter_layout(fit._layout, names)
            fit._parameter_layout_known = True
        else:
            fit._parameter_names = names
    fit._provenance = {
        "method": fit.method,
        "model_name": fit.model_name,
        "seed": fit.seed,
        "pystan_version": __version__,
        "source": "stan_csv",
        "source_chain_seeds": dict(zip(ids, seeds, strict=True)),
        "source_csv_config": configs,
        "settings": fit._inference_settings.copy(),
    }
    version = [first.get("stan_version_" + part) for part in ("major", "minor", "patch")]
    if all(v is not None for v in version):
        fit._provenance["stan_version"] = ".".join(version)


def _parameter_layout(layout, names):
    return _Layout(
        list(names),
        [layout.variables[n].dims for n in names],
        [col for col in layout.flat if col.split(".")[0] in names],
        (),
    )


def _flag(config, name, default=False):
    val = str(config.get(name, int(default))).lower()
    if val not in {"true", "false", "0", "1"}:
        raise ValueError(f"Invalid CSV flag: {name}")
    return val in {"true", "1"}


def _load_other(tables, *, data, model_code, parameter_names):
    config, rows, columns, comments, _, _ = tables[0]
    method = config.get("method")
    diagnostics = {
        "optimize": OPT_COLUMNS,
        "variational": VI_COLUMNS,
        "laplace": LAPLACE_COLUMNS,
        "pathfinder": PATHFINDER_COLUMNS,
        "generate_quantities": (),
    }.get(method)
    if diagnostics is None:
        raise ValueError(f"Unsupported CSV method: {method}")
    if method != "generate_quantities" and len(tables) != 1:
        raise ValueError("Import independent approximation/optimization runs separately")
    if method == "optimize" and columns[:1] == ("lp__",) and "converged__" not in columns:
        # Older CmdStan did not report termination codes. Do not invent success.
        rows = np.insert(rows, 1, np.nan, axis=1)
        columns = (*OPT_COLUMNS, *columns[1:])
    layout = _layout(columns, diagnostics, _variables(config))
    ids = tuple(int(t[0].get("id", i + 1)) for i, t in enumerate(tables))
    if len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("CSV chain IDs must be unique and nonnegative")
    seeds = [int(t[0]["seed"]) if "seed" in t[0] else None for t in tables]
    seed = seeds[0] if all(s == seeds[0] for s in seeds) else None
    common = dict(
        layout=layout,
        seed=seed,
        data=data,
        model_code=model_code,
        model_name=config.get("model", "csv_model"),
        messages=["\n".join(t[3]) for t in tables],
    )
    settings = {"thin": 1}
    if method == "optimize":
        algorithm = config.get("algorithm", "lbfgs").upper()
        if algorithm not in {"LBFGS", "BFGS", "NEWTON"}:
            raise ValueError("Unsupported optimizer CSV algorithm")
        saved = _flag(config, "save_iterations")
        if not saved and len(rows) != 1:
            raise ValueError("Unexpected optimizer iteration rows")
        fit = StanOptimization(
            np.asfortranarray(rows[-1:, None, :]),
            parameter_layout=_Layout([], [], [], ()),
            jacobian=_flag(config, "jacobian"),
            algorithm=algorithm,
            **common,
        )
        fit._parameter_layout_known = False
        if saved:
            fit._set_history(rows)
        settings.update(algorithm=algorithm, jacobian=fit.jacobian, save_history=saved)
    else:
        if method == "variational":
            algorithm = config.get("algorithm", "meanfield").lower()
            if algorithm not in {"meanfield", "fullrank"}:
                raise ValueError("Unsupported ADVI CSV algorithm")
            expected = int(config.get("output_samples", len(rows) - 1))
            if expected < 1 or len(rows) != expected + 1:
                raise ValueError("ADVI CSV needs a center followed by the configured draws")
            center_row = rows[0].copy()
            center = {
                n: np.array(layout.variable(n, rows[:1, None, :])[0, 0], copy=True)
                for n in layout.variables
            }
            rows = rows[1:]
            cls, internal = StanVariational, "advi_" + algorithm
            settings.update(algorithm=algorithm, output_samples=expected)
        elif method == "laplace":
            cls, internal = StanLaplace, "laplace"
            if int(config.get("draws", len(rows))) != len(rows):
                raise ValueError("Wrong Laplace CSV draw count")
        elif method == "pathfinder":
            paths = int(config.get("num_paths", "1"))
            resampled = _flag(config, "psis_resample")
            proposals = int(config.get("num_draws", len(rows)))
            if paths < 1 or proposals < 1:
                raise ValueError("Invalid Pathfinder CSV path/draw count")
            if resampled and paths == 1:
                # Upstream accepts the flag for a single path but does not resample.
                resampled = False
            expected = (
                int(config.get("num_psis_draws", config.get("num_multi_draws", len(rows))))
                if resampled
                else paths * proposals
            )
            if expected != len(rows):
                raise ValueError("Wrong Pathfinder CSV draw count")
            cls, internal = StanPathfinder, "pathfinder"
            settings.update(
                num_paths=paths,
                num_draws=proposals,
                psis_resample=resampled,
                num_multi_draws=expected if resampled else None,
            )
            if "calculate_lp" in config:
                settings["calculate_lp"] = _flag(config, "calculate_lp")
        else:
            cls, internal = StanGeneratedQuantities, "generate_quantities"
        if method == "generate_quantities":
            for other, values, names, *_ in tables[1:]:
                if (
                    names != columns
                    or values.shape != rows.shape
                    or _variables(other) != _variables(config)
                    or other.get("model") != config.get("model")
                    or other.get("pystan_source_method") != config.get("pystan_source_method")
                    or any(
                        other.get("stan_version_" + p) != config.get("stan_version_" + p)
                        for p in ("major", "minor", "patch")
                    )
                ):
                    raise ValueError("Generated-quantities CSV chains are incompatible")
            raw = np.asfortranarray(np.stack([t[1] for t in tables], axis=1))
        else:
            raw = np.asfortranarray(rows[:, None, :])
        fit = cls(raw, chain_ids=ids, method=internal, **common)
        if method == "variational":
            fit.variational_mean = center
            fit._variational_center_row = center_row
        if method == "generate_quantities" and "pystan_source_method" in config:
            fit._source_method = config["pystan_source_method"]
            settings["thin"] = int(config.get("thin", "1"))
    fit._inference_settings = settings
    _set_csv_metadata(fit, [t[0] for t in tables], ids, seeds, parameter_names)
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
        config["engine"] = "static" if "int_time__" in fit.column_names else "nuts"
        for original, exported in (
            ("metric", "metric"),
            ("max_depth", "max_depth"),
            ("int_time", "int_time"),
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
    _write_layout(fit, stream)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fit.column_names)
    raw = fit.draws(inc_warmup=True)
    if save:
        writer.writerows(raw[: fit.num_draws_warmup, c])
    if method == "hmc":
        adaptation = fit.get_adaptation_info()[c]
        if fit.tuning is not None:
            _comment(
                stream,
                "Adaptation terminated"
                if settings.get("adapt")
                else "Adaptation record (nominal tuning)",
            )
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
    # A footer delimiter stops external CSV readers parsing the metric.
    # Do not fabricate elapsed timings. Two comment lines are needed by
    # CmdStanPy 1.3.0's draw-count scanner.
    _comment(stream, "Elapsed Time: unavailable (PyStan export)")
    _comment(stream, "End of PyStan export")


def _write_layout(fit, stream):
    _comment(
        stream,
        "pystan_variables = "
        + json.dumps([(n, list(v.dims)) for n, v in fit._layout.variables.items()]),
    )
    if fit.parameter_names is not None:
        _comment(stream, "pystan_parameters = " + json.dumps(list(fit.parameter_names)))


def _write_other(fit, stream, c):
    method = "variational" if isinstance(fit, StanVariational) else fit.method
    settings = fit.metadata["settings"]
    config = dict(
        model=fit.model_name or "csv_model",
        method=method,
        sig_figs=17,
        id=1 if isinstance(fit, StanOptimization) else fit.chain_ids[c],
    )
    if fit.seed is not None:
        config["seed"] = fit.seed
    if isinstance(fit, StanOptimization):
        config.update(
            algorithm=fit.algorithm.lower(),
            jacobian=int(fit.jacobian),
            save_iterations=int(fit.history_array is not None),
        )
        rows = fit.history_array if fit.history_array is not None else fit._output[:, 0]
    else:
        rows = fit.draws()[:, c]
        if isinstance(fit, StanVariational):
            config.update(algorithm=fit.method.removeprefix("advi_"), output_samples=len(rows))
            # Stan's ADVI center row has no posterior-draw interpretation.
            # Retain exact center diagnostics when known; otherwise use NaN.
            center = getattr(fit, "_variational_center_row", None)
            if center is None:
                center = np.full(len(fit.column_names), np.nan)
                for name in fit._layout.flat:
                    base, *indices = name.split(".")
                    center[fit._layout.lookup[name]] = np.asarray(fit.variational_mean[base])[
                        tuple(int(i) - 1 for i in indices)
                    ]
            rows = np.vstack((center, rows))
        elif isinstance(fit, StanLaplace):
            config.update(draws=len(rows))
        elif isinstance(fit, StanPathfinder):
            paths = settings.get("num_paths", 1)
            resampled = bool(settings.get("psis_resample", False))
            proposals = settings.get("num_draws", len(rows))
            config.update(num_paths=paths, psis_resample=int(resampled), num_draws=proposals)
            if "calculate_lp" in settings:
                config["calculate_lp"] = int(settings["calculate_lp"])
            if resampled:
                config["num_psis_draws"] = len(rows)
            elif paths * proposals != len(rows):
                raise ValueError("Pathfinder metadata and saved CSV draw counts disagree")
        elif isinstance(fit, StanGeneratedQuantities):
            config.update(
                pystan_source_method=getattr(fit, "_source_method", fit.method),
                thin=settings.get("thin", 1),
            )
        else:
            raise NotImplementedError(f"Unsupported CSV method: {fit.method}")
    _comment(stream, "Exported by PyStan; not a CmdStan executable log")
    version = fit.metadata.get("stan_version")
    if version:
        for name, value in zip(("major", "minor", "patch"), version.split("."), strict=True):
            _comment(stream, f"stan_version_{name} = {value}")
    for key, value in config.items():
        if "\n" in str(value) or "\r" in str(value):
            raise ValueError(f"Invalid multiline CSV setting: {key}")
        _comment(stream, f"{key} = {value}")
    _write_layout(fit, stream)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fit.column_names)
    writer.writerows(rows)
    _comment(stream, "End of PyStan export")


def _save_paths(fit, paths, *, inc_warmup=True):
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate output paths")
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
    created = []
    try:
        for c, path in enumerate(paths):
            with path.open("x", encoding="utf-8", newline="") as stream:
                created.append(path)
                if fit.method in {"sample", "fixed_param"}:
                    _write_chain(fit, stream, c, inc_warmup)
                else:
                    _write_other(fit, stream, c)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return tuple(paths)


def save_csv(fit, directory, *, inc_warmup=True):
    """Export one numerical CSV per chain/run, without overwriting files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    ids = (1,) if isinstance(fit, StanOptimization) else fit.chain_ids
    try:
        return _save_paths(
            fit, [directory / f"chain-{chain}.csv" for chain in ids], inc_warmup=inc_warmup
        )
    except BaseException:
        directory.rmdir()
        raise


def save_sample_file(fit, filename):
    """Legacy sample_file names; never silently redirect or overwrite."""
    path = Path(filename)
    ids = (1,) if isinstance(fit, StanOptimization) else fit.chain_ids
    paths = (
        [path]
        if len(ids) == 1
        else [path.with_name(f"{path.stem}_{chain}{path.suffix}") for chain in ids]
    )
    return _save_paths(fit, paths)
