"""Generate private observational overlays for the pinned Stan 2.40 headers.

Only matched call sites are changed. The downloaded source remains unchanged;
all compilation units see the same headers, including the PCH. Fail closed
when upstream changes an anchor, rather than silently dropping instrumentation.
"""

_PATCHES = {
    "optimization/bfgs_update.hpp": (
        (
            "HessianT _Hk;",
            "HessianT _Hk;\n public:\n"
            "  const HessianT& pystan_inverse_hessian() const { return _Hk; }\n"
            "  void pystan_inverse_hessian(const HessianT& value) { _Hk = value; }",
        ),
    ),
    "optimization/bfgs.hpp": (
        (
            "#include <stan/math/prim.hpp>",
            '#include <stan/math/prim.hpp>\n#include "trace_hooks.hpp"',
        ),
        (
            "size_t fevals() const { return _fevals; }",
            "size_t fevals() const { return _fevals; }\n"
            "  void pystan_set_fevals(size_t value) { _fevals = value; }",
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
    "optimization/newton.hpp": (
        ("#include <vector>", '#include <vector>\n#include "trace_hooks.hpp"'),
        (
            "model, params_r, params_i, gradient, hessian);",
            "model, params_r, params_i, gradient, hessian);\n"
            "  ps_trace::newton_record(params_r, f0, gradient, 0.0, true, 0, true);",
        ),
        (
            "params_i, gradient);",
            "params_i, gradient);\n"
            "      ps_trace::newton_record(new_params_r, f1, gradient, step_size, !(f1 < f0), 0);",
        ),
        (
            "      f1 = -1e100;",
            "      f1 = -1e100;\n"
            "      ps_trace::newton_record(new_params_r, f1, gradient, step_size, !(f1 < f0), 1);",
        ),
    ),
    "services/pathfinder/single.hpp": (
        (
            'diagnostic_writer.write("pathfinder_success", true);',
            'diagnostic_writer.write("pystan_elbo", pathfinder_res.first.elbo);\n'
            '        diagnostic_writer.write("pystan_best_elbo", elbo_best.elbo);\n'
            '        diagnostic_writer.write("pystan_fn_calls", pathfinder_res.first.fn_calls);\n'
            '        diagnostic_writer.write("pystan_selected", !std::isinf(pathfinder_res.first.elbo)\n'
            "            && pathfinder_res.first.elbo > elbo_best.elbo);\n"
            "        const bool ps_valid_approx = pathfinder_res.second.x_center.size() == num_parameters;\n"
            '        diagnostic_writer.write("pathfinder_success", ps_valid_approx);\n'
            "        if (ps_valid_approx) {",
        ),
        (
            'diagnostic_writer.write("full", pathfinder_res.second.use_full);',
            'diagnostic_writer.write("full", pathfinder_res.second.use_full);\n        }',
        ),
    ),
    "variational/advi.hpp": (
        ("#include <stan/math.hpp>", '#include <stan/math.hpp>\n#include "trace_hooks.hpp"'),
        (
            "elbo_init = calc_ELBO(variational, logger);",
            "elbo_init = calc_ELBO(variational, logger);\n"
            "      ps_trace::eta_record(0, std::numeric_limits<double>::quiet_NaN(), elbo_init);",
        ),
        (
            "// (ROBUST) Compute ELBO. It's OK if it has diverged.",
            "// (ROBUST) Compute ELBO. It's OK if it has diverged.\n"
            "      bool ps_eta_failed = false;",
        ),
        (
            "elbo = -std::numeric_limits<double>::max();\n      }",
            "elbo = -std::numeric_limits<double>::max();\n"
            "        ps_eta_failed = true;\n      }\n"
            "      ps_trace::eta_record(1, eta, elbo, ps_eta_failed);",
        ),
        (
            "return eta_best;",
            "ps_trace::eta_record(2, eta_best, std::numeric_limits<double>::quiet_NaN());\n"
            "    return eta_best;",
        ),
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
