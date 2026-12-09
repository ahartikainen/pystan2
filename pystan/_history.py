"""Private numerical row schemas for Stan's structured diagnostic writers."""

PATHFINDER_SCALARS = (
    "iteration",
    "history_size",
    "lbfgs_success",
    "pathfinder_success",
    "log_det_chol_hk",
    "full",
)
PATHFINDER_VECTORS = ("unconstrained_parameters", "stan_grads", "center", "alpha")


def parameter_names(metadata, count):
    names = tuple(line.split("\t")[1] for line in metadata.splitlines() if line.startswith("U\t"))
    if len(names) != count or len(set(names)) != count:
        raise ValueError("Invalid unconstrained parameter metadata for diagnostics")
    return names


def pathfinder_columns(n, *, multi=False):
    return (
        PATHFINDER_SCALARS
        + tuple(f"{name}.{i + 1}" for name in PATHFINDER_VECTORS for i in range(n))
        + (("path__",) if multi else ())
    )


def laplace_columns(n):
    return (
        ("lp_mode",)
        + tuple(f"{name}.{i + 1}" for name in ("mode", "gradient") for i in range(n))
        + tuple(f"hessian.{i + 1}.{j + 1}" for i in range(n) for j in range(n))
    )


def complete_path_counts(path_ids, num_paths, draws):
    """Check every raw path count with bounded temporary storage."""
    import numpy as np

    from ._progress import batch_rows

    if num_paths < 1 or draws < 1 or len(path_ids) != num_paths * draws:
        return False
    counts = np.zeros(num_paths, dtype=np.int64)
    width = batch_rows(1)
    for start in range(0, len(path_ids), width):
        block = path_ids[start : start + width]
        if (
            not np.isfinite(block).all()
            or np.any(block < 1)
            or np.any(block > num_paths)
            or np.any(block != np.floor(block))
        ):
            return False
        ids, n = np.unique(block.astype(np.int64), return_counts=True)
        counts[ids - 1] += n
    return bool(np.all(counts == draws))


def trace_columns(n, algorithm):
    """Fixed lossless scalar columns for detailed native algorithm traces."""
    if algorithm in {2, 3}:
        return ("iteration", "search", "status", "accepted", "alpha", "lp") + tuple(
            f"{name}.{i + 1}" for name in ("position", "gradient") for i in range(n)
        )
    if algorithm in {5, 6}:
        return (
            ("iteration", "eta")
            + tuple(f"mean.{i + 1}" for i in range(n))
            + (
                tuple(f"log_scale.{i + 1}" for i in range(n))
                if algorithm == 5
                else tuple(f"factor.{i + 1}.{j + 1}" for i in range(n) for j in range(i + 1))
            )
        )
    raise ValueError("Unsupported algorithm trace")
