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
    "pystan._telemetry": ("TelemetryConfig", "TelemetrySnapshot"),
    "pystan._live_dashboard": ("LiveDashboard",),
    "pystan._timing": ("Measurement", "measure"),
    "pystan._draw_timing": ("DrawTiming",),
    "pystan._progress": ("ProgressEvent", "HistoryBatch", "DrawBatch"),
    "pystan._external": ("ExternalFunction",),
    "pystan._opencl": ("OpenCLDevice", "opencl_devices"),
    "pystan._functions": (
        "FunctionBatchChunk",
        "StanFunction",
        "StanFunctions",
        "compile_functions",
    ),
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
    "pystan._rmhmc": (
        "RMHMCResult",
        "LeapfrogInfo",
        "IntegrationError",
        "generalized_leapfrog",
        "sample_rmhmc",
        "resume_rmhmc",
    ),
    "pystan._softabs": ("SoftAbsMetric",),
    "pystan._checkpoint_progress": ("CheckpointEvent", "CheckpointTrace"),
    "pystan._checkpoint_retention": ("CheckpointRetention", "CheckpointStorage"),
    "pystan._evaluation_trace": ("EvaluationKind", "EvaluationTrace"),
    "pystan._continuation": ("ContinuationCursor",),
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
    "pystan._cancel": ("CancellationToken", "InferenceCancelled"),
    "pystan._result_io": ("load_fit", "open_fit", "FitArchive"),
    "pystan._csv": ("load_csv",),
    "pystan._arviz": ("inference_tree", "to_arviz"),
    "pystan._build": ("install_stan", "prepare_stan", "stanc", "BuildError"),
    "pystan.misc": ("stan_rdump", "read_rdump", "stansummary"),
    "pystan.diagnostics": ("check_hmc_diagnostics",),
    "pystan.pystan3api": (
        "build",
        "build_async",
        "Model",
        "Fit",
        "load_model",
        "load_fit",
        "load_csv",
    ),
    "pystan.pystan2api": ("StanModel", "stan", "load_fit", "load_csv"),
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
        "Generated from source without importing the compiled extension. The import inventory below comes from declared `__all__` exports. Implementation module headings locate definitions, not recommended imports. For usage, see the [modern API contract](modern-api.md), [compatibility guide](compatibility-guide.md) and [technical reference](reference.md). Shared public methods are included for modern classes; legacy inherited methods are indexed under their base classes.",
        "",
        "## Public import inventory",
        "",
    ]
    for namespace in ("pystan", "pystan.compatibility", "pystan.experimental", "pystan.pystan2api"):
        location = root.joinpath(*namespace.split("."))
        path = location / "__init__.py" if location.is_dir() else location.with_suffix(".py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exports = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
        )
        lines.extend([f"### `{namespace}`", "", *[f"- `{name}`" for name in exports], ""])
    lines.extend(
        [
            "`pystan.compatibility.pystan3api` exposes the explicit PyStan 3 adapter indexed below. Compatibility `load_model` and `load_functions` are aliases of the relevant class `load` methods.",
            "",
        ]
    )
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
                if module == "pystan._modern_results" and name != "InferenceResult":
                    if name != "OptimizeResult":
                        methods += nodes["_DrawResult"].body
                    methods += nodes["InferenceResult"].body
                if module == "pystan._modern_execution" and name in {
                    "InferenceRun",
                    "ResumableRun",
                }:
                    methods += nodes["_LiveObservations"].body
                fields = [
                    n
                    for n in node.body
                    if isinstance(n, ast.AnnAssign)
                    and isinstance(n.target, ast.Name)
                    and not n.target.id.startswith("_")
                ]
                if fields:
                    lines.extend(
                        [
                            "Declared fields:",
                            "",
                            *[f"- `{ast.unparse(field)}`" for field in fields],
                            "",
                        ]
                    )
                seen = set()
                for method in methods:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                        not method.name.startswith("_")
                        or method.name
                        in {
                            "__init__",
                            "__call__",
                            "__getitem__",
                            "__iter__",
                            "__len__",
                            "__contains__",
                            "__enter__",
                            "__exit__",
                            "__await__",
                        }
                    ):
                        if method.name not in seen:
                            lines.extend(function(method, heading="####"))
                            seen.add(method.name)
            else:
                lines.extend(function(node, heading="###"))
    return "\n".join(lines) + "\n"
