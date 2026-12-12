"""Generate the Python API index from ASTs without importing the native extension."""

import ast

MODULES = {
    "pystan._modern": ("compile_model", "load_model", "CompiledModel", "BoundModel"),
    "pystan._modern_functions": (
        "compile_functions",
        "load_functions",
        "CompiledFunctions",
        "CompiledFunction",
        "LogDensity",
    ),
    "pystan._modern_results": (
        "InferenceResult",
        "SampleResult",
        "OptimizeResult",
        "VariationalResult",
        "PathfinderResult",
        "LaplaceResult",
        "FixedParamResult",
        "GeneratedQuantitiesResult",
        "load_result",
    ),
    "pystan._modern_execution": ("InferenceRun", "ResumableRun", "RunHistoryBatch"),
    "pystan._progress": ("ProgressEvent",),
    "pystan.model": ("StanModel", "stan"),
    "pystan.fit": (
        "StanFit",
        "StanMCMC",
        "StanFixedParam",
        "StanOptimization",
        "StanVariational",
        "StanPathfinder",
        "StanLaplace",
        "StanGeneratedQuantities",
    ),
    "pystan._result": ("Result",),
    "pystan._density": ("BoundModel",),
    "pystan._rmhmc": ("RMHMCResult", "LeapfrogInfo", "generalized_leapfrog", "sample_rmhmc"),
    "pystan._session": ("InferenceSession", "SessionStatus"),
    "pystan._notebook": ("NotebookInference",),
    "pystan._checkpoint_run": ("CheckpointRun", "RunStatus"),
    "pystan._checkpoint_notebook": ("CheckpointNotebookInference",),
    "pystan._sampler_collection": ("SamplerCollection",),
    "pystan._sampler_state": ("SamplerSession", "SamplerState"),
    "pystan._variational_state": ("VariationalSession", "VariationalState", "EtaAdaptationState"),
    "pystan._pathfinder_state": ("PathfinderSession", "PathfinderCollection", "PathfinderState"),
    "pystan._optimizer_state": ("OptimizerSession", "OptimizerState", "load_checkpoint"),
    "pystan._stream": ("BatchJournal", "read_batches", "open_history"),
    "pystan._partial": ("PartialInference", "PartialStream", "read_partial"),
    "pystan._restarts": ("InferenceRuns",),
    "pystan._tuning": ("SamplingTuning",),
    "pystan._cancel": ("CancellationToken",),
    "pystan._result_io": ("load_fit", "open_fit", "FitArchive"),
    "pystan._csv": ("load_csv",),
    "pystan._arviz": ("inference_tree", "to_arviz"),
    "pystan._build": ("install_stan", "prepare_stan", "stanc"),
    "pystan.misc": ("stan_rdump", "read_rdump", "stansummary"),
    "pystan.diagnostics": ("check_hmc_diagnostics",),
    "pystan.pystan3api": ("build", "build_async", "Model", "Fit"),
}


def describe(node):
    doc = ast.get_docstring(node)
    if not doc:
        return []
    return [doc.split("\n\n", 1)[0].replace("\n", " "), ""]


def function(node, *, heading):
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    suffix = " -> " + ast.unparse(node.returns) if node.returns else ""
    property_ = any(
        isinstance(d, ast.Name) and d.id in {"property", "cached_property"}
        for d in node.decorator_list
    )
    signature = node.name if property_ else f"{prefix}{node.name}({ast.unparse(node.args)}){suffix}"
    return [f"{heading} `{node.name}`", "", "```text", signature, "```", "", *describe(node)]


def generate(root):
    lines = [
        "# Python API index",
        "",
        "Generated directly from the selected public implementation. Signatures are not imported from the compiled extension. For behavior and examples, use the technical reference; inherited result methods are indexed under `Result` and `StanFit`.",
        "",
        "The first five sections document the new root-level API. Subsequent implementation sections describe the pre-redesign compatibility and experimental APIs.",
        "",
    ]
    for module, names in MODULES.items():
        path = root.joinpath(*module.split(".")).with_suffix(".py")
        if not path.is_file():
            path = root.joinpath(*module.split("."), "__init__.py")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        nodes = {
            n.name: n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        lines.extend([f"## `{module}`", ""])
        for name in names:
            if name not in nodes:
                raise ValueError(f"API index target not defined: {module}.{name}")
            node = nodes[name]
            if isinstance(node, ast.ClassDef):
                lines.extend([f"### `{name}`", "", *describe(node)])
                methods = list(node.body)
                # Include the shared numerical contract in both public callable
                # classes without importing native code or documenting its private base.
                if module == "pystan._modern_functions" and name in {
                    "CompiledFunction",
                    "LogDensity",
                }:
                    methods += nodes["_NumericalFunction"].body
                for method in methods:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                        not method.name.startswith("_") or method.name == "__init__"
                    ):
                        lines.extend(function(method, heading="####"))
            else:
                lines.extend(function(node, heading="###"))
    return "\n".join(lines) + "\n"
