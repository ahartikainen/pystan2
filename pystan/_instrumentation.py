"""Generate private observational overlays for the pinned Stan 2.40 headers.

Only matched call sites are changed. The downloaded source remains unchanged;
all compilation units see the same headers, including the PCH. Fail closed
when upstream changes an anchor, rather than silently dropping instrumentation.
"""

_PATCHES = {
    "optimization/bfgs.hpp": (
        (
            "#include <stan/math/prim.hpp>",
            '#include <stan/math/prim.hpp>\n#include "trace_hooks.hpp"',
        ),
        (
            "ret = _func(_xk, _fk, _gk);",
            "ret = ps_trace::evaluate(_func, _xk, _fk, _gk, 0.0, true);",
        ),
        (
            "      retCode\n          = WolfeLineSearch",
            "      ps_trace::begin_search(_itNum, resetB);\n      retCode\n          = WolfeLineSearch",
        ),
        (
            "_ls_opts.maxLSIts, _ls_opts.maxLSRestarts);",
            "_ls_opts.maxLSIts, _ls_opts.maxLSRestarts);\n      ps_trace::end_search(retCode);",
        ),
    ),
    "optimization/bfgs_linesearch.hpp": (
        ("#include <algorithm>", '#include <algorithm>\n#include "trace_hooks.hpp"'),
        (
            "while (func(newX, newF, newDF))",
            "while (ps_trace::evaluate(func, newX, newF, newDF, alpha))",
        ),
        (
            "ret = func(x1, func_val, gradx1);",
            "ret = ps_trace::evaluate(func, x1, func_val, gradx1, alpha1);",
        ),
    ),
    "variational/advi.hpp": (
        ("#include <stan/math.hpp>", '#include <stan/math.hpp>\n#include "trace_hooks.hpp"'),
        (
            "bool do_more_iterations = true;",
            "bool do_more_iterations = true;\n    ps_trace::vi_state(0, variational, eta, false);",
        ),
        (
            "do_more_iterations = false;\n      }\n    }\n  }",
            "do_more_iterations = false;\n      }\n      ps_trace::vi_state(iter_counter, variational, eta_scaled, !do_more_iterations);\n    }\n  }",
        ),
    ),
}


def instrument_headers(root):
    """Return content-addressed overlay sources; require exact unique anchors."""
    from ._build import BuildError

    result = {}
    for name, patches in _PATCHES.items():
        source = root / "stan/src/stan" / name
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise BuildError(f"Missing pinned Stan instrumentation source: {source}") from exc
        for before, after in patches:
            if text.count(before) != 1:
                raise BuildError(
                    f"Unexpected Stan header {name}: instrumentation anchor {before!r}"
                )
            text = text.replace(before, after, 1)
        result[f"trace-overlay/stan/{name}"] = text.encode()
    return result
