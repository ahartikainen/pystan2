"""Public PyStan 2 utility functions over the modern result protocol.

R dump support is deliberately limited to literal numerical data, never R
expressions or executable code. JSON is the preferred native input format.
"""

import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_RESERVED = set(
    "data parameters model transformed generated quantities functions int real complex vector row_vector matrix array simplex ordered positive_ordered unit_vector corr_matrix cov_matrix cholesky_factor_corr cholesky_factor_cov tuple if else for while break continue return in void target reject print true false T F".split()
)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[Ll]?\Z")
_ASSIGN = re.compile(r"(?m)^\s*([A-Za-z][A-Za-z0-9_]*)\s*<-\s*")


def is_legal_stan_vname(name):
    """Check identifier syntax and common reserved words (stanc is authoritative)."""
    return (
        isinstance(name, str)
        and bool(_NAME.fullmatch(name))
        and not name.endswith("__")
        and name not in _RESERVED
    )


def _number(value):
    if not _NUMBER.fullmatch(value):
        raise ValueError(f"Unsupported R dump numeric literal: {value!r}")
    integer = not any(c in value for c in ".eE")
    if value[-1:] in "Ll" and not integer:
        raise ValueError("Invalid R integer literal")
    value = value.removesuffix("L").removesuffix("l")
    result = int(value) if integer else float(value)
    if not np.isfinite(float(result)):
        raise ValueError("R dump requires finite numeric data")
    return result


def _vector(text):
    text = text.strip()
    if not text:
        return np.array([], dtype=float)
    return np.asarray([_number(v.strip()) for v in text.split(",")])


def _value(text):
    text = text.strip()
    match = re.fullmatch(
        r"structure\s*\(\s*c\s*\(([^()]*)\)\s*,\s*\.Dim\s*=\s*c\s*\(([^()]*)\)\s*\)", text, re.S
    )
    if match:
        values, shape = map(_vector, match.groups())
        if shape.dtype.kind not in "iu" or not len(shape) or np.any(shape < 0):
            raise ValueError("Invalid R dump array dimensions")
        return values.reshape(tuple(shape), order="F")
    match = re.fullmatch(r"c\s*\(([^()]*)\)", text, re.S)
    return _vector(match.group(1)) if match else np.asarray(_number(text))


def read_rdump(filename):
    """Read scalar, c(...) and structure(c(...), .Dim=c(...)) literals."""
    text = re.sub(r"#[^\n]*", "", Path(filename).read_text(encoding="utf-8-sig")).strip()
    data = OrderedDict()
    if not text:
        return data
    matches = list(_ASSIGN.finditer(text))
    if not matches or text[: matches[0].start()].strip():
        raise ValueError("Expected R dump assignments")
    for i, match in enumerate(matches):
        name = match.group(1)
        if not is_legal_stan_vname(name) or name in data:
            raise ValueError(f"Invalid or duplicate Stan data name: {name}")
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        data[name] = _value(text[match.end() : end])
    return data


def stan_rdump(data, filename):
    """Write finite real/integer data in column-major R dump format."""
    lines = []
    for name, value in data.items():
        if not is_legal_stan_vname(name):
            raise ValueError(f"Invalid Stan data name: {name}")
        a = np.asarray(value)
        if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite real or integer data: {name}")
        if a.dtype.kind == "b":
            a = a.astype(np.int8)
        if a.dtype.kind == "f":
            a = a.astype(np.float64)
            if not np.isfinite(a).all():
                raise ValueError(f"Value exceeds float64 range: {name}")
        values = ", ".join(str(v.item()) for v in a.ravel(order="F"))
        if not a.ndim:
            literal = values
        elif a.ndim == 1:
            literal = f"c({values})"
        else:
            shape = ", ".join(map(str, a.shape))
            literal = f"structure(c({values}), .Dim = c({shape}))"
        lines.append(f"{name} <- {literal}\n")
    Path(filename).write_text("".join(lines), encoding="utf-8")


def stansummary(fit, pars=None, probs=None, digits_summary=2, **kwargs):
    return fit.stansummary(pars=pars, probs=probs, digits_summary=digits_summary, **kwargs)


def to_dataframe(
    fit, pars=None, permuted=False, dtypes=None, inc_warmup=False, diagnostics=True, header=True
):
    """Legacy table export, with optional zero-based chain/draw header."""
    return fit.to_dataframe(
        pars=pars,
        permuted=permuted,
        dtypes=dtypes,
        inc_warmup=inc_warmup,
        diagnostics=diagnostics,
        header=header,
        legacy_header=True,
    )


__all__ = ["is_legal_stan_vname", "read_rdump", "stan_rdump", "stansummary", "to_dataframe"]
