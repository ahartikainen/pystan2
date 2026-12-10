"""Lazy reverse-mode gradients for the pinned stanc standalone function ABI."""

from __future__ import annotations

import operator
import re
from dataclasses import replace
from threading import Lock

from . import _build, _functions

# The existing standalone entry point already establishes a nested reverse AD
# scope and a TBB arena. Keep the independent variables in argument/C order,
# including matrices and nested arrays, rather than Eigen's storage order.
_PROMOTE = r"""
#include <type_traits>
namespace ps_functions {
using ADScalar = stan::math::var;
using ADInputs = std::vector<ADScalar>;
template <class T> struct Active;
template <> struct Active<double> {
  using type = ADScalar;
  static type convert(double x, ADInputs& inputs) {
    inputs.emplace_back(x);
    return inputs.back();
  }
};
template <int R, int C> struct Active<Eigen::Matrix<double, R, C>> {
  using type = Eigen::Matrix<ADScalar, R, C>;
  static type convert(const Eigen::Matrix<double, R, C>& x, ADInputs& inputs) {
    type result(x.rows(), x.cols());
    for (Eigen::Index r = 0; r < x.rows(); ++r)
      for (Eigen::Index c = 0; c < x.cols(); ++c)
        result(r, c) = Active<double>::convert(x(r, c), inputs);
    return result;
  }
};
template <class T> struct Active<std::vector<T>> {
  using type = std::vector<typename Active<T>::type>;
  static type convert(const std::vector<T>& x, ADInputs& inputs) {
    type result;
    result.reserve(x.size());
    for (const auto& item : x) result.push_back(Active<T>::convert(item, inputs));
    return result;
  }
};
} // namespace ps_functions
"""

# Extract the exact namespaced invocation from stanc's concrete wrapper. This
# preserves the compiler's internal name and the <false> probability flag.
_TARGET = re.compile(
    r"\s*return\s+((?:::)?[A-Za-z_]\w*::[A-Za-z_]\w*"
    r"(?:\s*<\s*false\s*>)?)\s*\("
)


def _target(cpp, sig):
    targets = set()
    for block in _functions._MARKER.split(cpp)[1:]:
        match = _functions._WRAPPER.match(block)
        if not match or match[2] != sig.name:
            continue
        # All overloads of a name share the internal function name. Only
        # consider a wrapper with the exact selected concrete argument types.
        try:
            signatures, _ = _functions._wrappers("// [[stan::function]]\n" + block)
        except ValueError:
            continue
        if signatures[0].types != sig.types:
            continue
        target = _TARGET.match(block, match.end())
        if target is None:
            raise _build.BuildError("Unrecognized standalone autodiff target from stanc3")
        name = re.sub(r"\s+", "", target[1])
        targets.add(name if name.startswith("::") else "::" + name)
    if len(targets) != 1:
        raise _build.BuildError("No unique standalone autodiff target from stanc3")
    return targets.pop()


def _active_arguments(sig, wrt):
    if sig.rng or sig.result.base != "real" or sig.result.rank != 0:
        raise ValueError("gradient requires a deterministic scalar-real Stan result")
    if wrt is None:
        indices = tuple(i for i, t in enumerate(sig.arguments) if t.base != "int")
    else:
        try:
            operator.index(wrt)
        except TypeError:
            indices = tuple(wrt)
        else:
            indices = (wrt,)
        indices = tuple(
            _functions._integer(i, "wrt index", 0, len(sig.arguments) - 1) for i in indices
        )
    if not indices:
        raise ValueError("gradient requires at least one real-valued argument")
    if len(set(indices)) != len(indices):
        raise ValueError("wrt indices must be unique")
    if any(sig.arguments[i].base == "int" for i in indices):
        raise ValueError("Cannot differentiate with respect to Stan integer arguments")
    return indices


def _gradient_dispatch(cpp, sig, active):
    target = _target(cpp, sig)
    lines = [
        "namespace ps_functions {",
        "void dispatch(uint32_t index, Decoder& args, stan::rng_t&,",
        "              std::ostream& messages, Encoder& out) {",
        'require(index == 0, "Unknown standalone derivative overload");',
    ]
    names = []
    for i, t in enumerate(sig.arguments):
        name = f"arg{i}"
        lines.append(f"auto {name} = Codec<{t.cpp}>::read(args);")
        names.append(name)
    lines += ["args.done();", "ADInputs inputs;"]
    for i in active:
        lines.append(f"auto ad{i} = Active<{sig.arguments[i].cpp}>::convert(arg{i}, inputs);")
        names[i] = f"ad{i}"
    invocation = ", ".join([*names, "&messages"])
    lines += [
        f"auto value = {target}({invocation});",
        # Do not silently lift a double result into a disconnected AD node.
        "static_assert(std::is_same_v<decltype(value), ADScalar>,",
        '              "Selected arguments do not produce a Stan autodiff scalar");',
        "value.grad();",
        "std::vector<double> result;",
        "result.reserve(inputs.size() + 1);",
        "result.push_back(value.val());",
        "for (const auto& x : inputs) result.push_back(x.adj());",
        "Codec<std::vector<double>>::write(out, result);",
        "}",
        "} // namespace ps_functions",
    ]
    return "\n".join(lines) + "\n"


class GradientCompiler:
    """Keep the frozen translation and build each derivative variant on demand."""

    def __init__(self, cpp, bridge, root, **build_options):
        self._cpp = cpp
        self._bridge = bridge
        self._root = root
        self._options = build_options
        self._libraries = {}
        self._lock = Lock()

    def _library(self, sig, active):
        key = (sig.index, active)
        with self._lock:
            if key not in self._libraries:
                source = "\n".join(
                    [self._cpp, self._bridge, _PROMOTE, _gradient_dispatch(self._cpp, sig, active)]
                )
                try:
                    path = _build.build_model(
                        source,
                        self._root,
                        derivatives="first",
                        _standalone_functions=True,
                        **self._options,
                    )
                except _build.BuildError as exc:
                    raise _build.BuildError(
                        f"Cannot compile gradient for {sig}; select differentiable arguments "
                        "with wrt (exclude data-only arguments and operations without AD support). "
                        f"Native compiler error: {exc}"
                    ) from exc
                self._libraries[key] = _functions._loaded_library(str(path.resolve()))
            return self._libraries[key]

    def evaluate(self, sig, values, wrt, threads):
        active = _active_arguments(sig, wrt)
        threads = _functions._integer(threads, "threads", 1, 2**31 - 1)
        expected = 1 + sum(values[i].size for i in active)
        # All output words, plus the array length and message length, must fit
        # into the existing standalone transport. Reject before native build.
        if expected * 8 + 16 > 2**30:
            raise ValueError("Standalone function gradient exceeds the 1 GiB ABI limit")
        library = self._library(sig, active)
        wire = replace(sig, index=0, result=_functions._type("std::vector<double>"))
        result = library.evaluate(wire, values, 0, 1, threads)
        if result.shape != (expected,):
            raise RuntimeError("Invalid standalone function gradient result shape")
        return float(result[0]), result[1:]
