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


def pathfinder_columns(n):
    return PATHFINDER_SCALARS + tuple(
        f"{name}.{i + 1}" for name in PATHFINDER_VECTORS for i in range(n)
    )


def laplace_columns(n):
    return (
        ("lp_mode",)
        + tuple(f"{name}.{i + 1}" for name in ("mode", "gradient") for i in range(n))
        + tuple(f"hessian.{i + 1}.{j + 1}" for i in range(n) for j in range(n))
    )
