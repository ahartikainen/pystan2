"""Lazy first- and second-order AD for the pinned stanc standalone function ABI."""

from __future__ import annotations

import operator
import re
from dataclasses import replace
from threading import Lock

import numpy as np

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
template <> struct Active<int> {
  using type = int;
  static int convert(int x, ADInputs&) { return x; }
};
template <> struct Active<std::complex<double>> {
  using type = std::complex<ADScalar>;
  static type convert(const std::complex<double>& x, ADInputs& inputs) {
    return {Active<double>::convert(x.real(), inputs), Active<double>::convert(x.imag(), inputs)};
  }
};
template <class... T> struct Active<std::tuple<T...>> {
  using type = std::tuple<typename Active<T>::type...>;
  static type convert(const std::tuple<T...>& x, ADInputs& inputs) {
    return std::apply([&](const auto&... items) {
      return type{Active<T>::convert(items, inputs)...};
    }, x);
  }
};
template <class T, int R, int C> struct Active<Eigen::Matrix<T, R, C>> {
  using type = Eigen::Matrix<typename Active<T>::type, R, C>;
  static type convert(const Eigen::Matrix<T, R, C>& x, ADInputs& inputs) {
    type result(x.rows(), x.cols());
    for (Eigen::Index r = 0; r < x.rows(); ++r)
      for (Eigen::Index c = 0; c < x.cols(); ++c)
        result(r, c) = Active<T>::convert(x(r, c), inputs);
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

# Keep the original result shape on the wire, and collect output scalars in
# the very same C order. Sweep each output separately, resetting adjoints even
# when output elements alias the same var or a selected input.
_JACOBIAN_OUTPUT = r"""
namespace ps_functions {
template <class T> struct ReverseOutput;
template <> struct ReverseOutput<ADScalar> {
  static void write(Encoder& out, const ADScalar& x, ADInputs& outputs) {
    out.ieee(x.val());
    outputs.push_back(x);
  }
};
template <> struct ReverseOutput<int> {
  static void write(Encoder& out, int x, ADInputs&) { Codec<int>::write(out, x); }
};
template <> struct ReverseOutput<std::complex<ADScalar>> {
  static void write(Encoder& out, const std::complex<ADScalar>& x, ADInputs& outputs) {
    ReverseOutput<ADScalar>::write(out, x.real(), outputs);
    ReverseOutput<ADScalar>::write(out, x.imag(), outputs);
  }
};
template <class... T> struct ReverseOutput<std::tuple<T...>> {
  static void write(Encoder& out, const std::tuple<T...>& x, ADInputs& outputs) {
    std::apply([&](const auto&... items) { (ReverseOutput<T>::write(out, items, outputs), ...); }, x);
  }
};
template <class T, int R, int C> struct ReverseOutput<Eigen::Matrix<T, R, C>> {
  static void write(Encoder& out, const Eigen::Matrix<T, R, C>& x,
                    ADInputs& outputs) {
    if constexpr (R == 1 || C == 1) out.u64(x.size());
    else { out.u64(x.rows()); out.u64(x.cols()); }
    for (Eigen::Index r = 0; r < x.rows(); ++r)
      for (Eigen::Index c = 0; c < x.cols(); ++c)
        ReverseOutput<T>::write(out, x(r, c), outputs);
  }
};
template <class T> struct ReverseOutput<std::vector<T>> {
  static void write(Encoder& out, const std::vector<T>& x, ADInputs& outputs) {
    out.u64(x.size());
    for (const auto& item : x) ReverseOutput<T>::write(out, item, outputs);
  }
};
inline void write_jacobian(Encoder& out, const ADInputs& inputs,
                           const ADInputs& outputs) {
  // Include matrix dimensions and the trailing message length in the budget.
  const size_t n = inputs.size(), m = outputs.size();
  require(out.bytes.size() <= ps_state::max_bytes - 24 &&
          (m == 0 || n <= (ps_state::max_bytes - out.bytes.size() - 24) / 8 / m),
          "Standalone function Jacobian exceeds the 1 GiB ABI limit");
  out.u64(m);
  out.u64(n);
  if (n == 0) return;
  for (const auto& y : outputs) {
    stan::math::set_zero_all_adjoints_nested();
    stan::math::grad(y.vi_);
    for (const auto& x : inputs) out.ieee(x.adj());
  }
}
} // namespace ps_functions
"""

# Stan's mixed-mode hessian functor takes a flat Eigen vector. Reconstruct the
# original argument containers from the same C-order layout used by gradient.
# Only selected arguments use Scalar; integer and data-only arguments remain
# passive. The lambda is also instantiated with double for the empty case.
_HESSIAN_INPUT = r"""
#include <type_traits>
#include <stan/math/mix/functor/hessian.hpp>
namespace ps_functions {
template <class T, class Scalar> struct MixedInput;
template <class Scalar> struct MixedInput<double, Scalar> {
  using type = Scalar;
  static void append(double x, std::vector<double>& flat) { flat.push_back(x); }
  static Scalar read(double, const Eigen::Matrix<Scalar, -1, 1>& flat,
                     Eigen::Index& offset) { return flat(offset++); }
};
template <class Scalar> struct MixedInput<int, Scalar> {
  using type = int;
  static void append(int, std::vector<double>&) {}
  static int read(int x, const Eigen::Matrix<Scalar, -1, 1>&, Eigen::Index&) { return x; }
};
template <class Scalar> struct MixedInput<std::complex<double>, Scalar> {
  using type = std::complex<Scalar>;
  static void append(const std::complex<double>& x, std::vector<double>& flat) {
    flat.push_back(x.real()); flat.push_back(x.imag());
  }
  static type read(const std::complex<double>&, const Eigen::Matrix<Scalar, -1, 1>& flat,
                   Eigen::Index& offset) {
    return {flat(offset++), flat(offset++)};
  }
};
template <class Scalar, class... T> struct MixedInput<std::tuple<T...>, Scalar> {
  using type = std::tuple<typename MixedInput<T, Scalar>::type...>;
  static void append(const std::tuple<T...>& x, std::vector<double>& flat) {
    std::apply([&](const auto&... items) { (MixedInput<T, Scalar>::append(items, flat), ...); }, x);
  }
  static type read(const std::tuple<T...>& x, const Eigen::Matrix<Scalar, -1, 1>& flat,
                   Eigen::Index& offset) {
    return std::apply([&](const auto&... items) {
      return type{MixedInput<T, Scalar>::read(items, flat, offset)...};
    }, x);
  }
};
template <class T, int R, int C, class Scalar>
struct MixedInput<Eigen::Matrix<T, R, C>, Scalar> {
  using Original = Eigen::Matrix<T, R, C>;
  using type = Eigen::Matrix<typename MixedInput<T, Scalar>::type, R, C>;
  static void append(const Original& x, std::vector<double>& flat) {
    for (Eigen::Index r = 0; r < x.rows(); ++r)
      for (Eigen::Index c = 0; c < x.cols(); ++c) MixedInput<T, Scalar>::append(x(r, c), flat);
  }
  static type read(const Original& x, const Eigen::Matrix<Scalar, -1, 1>& flat,
                   Eigen::Index& offset) {
    type result(x.rows(), x.cols());
    for (Eigen::Index r = 0; r < x.rows(); ++r)
      for (Eigen::Index c = 0; c < x.cols(); ++c) result(r, c) = MixedInput<T, Scalar>::read(x(r, c), flat, offset);
    return result;
  }
};
template <class T, class Scalar> struct MixedInput<std::vector<T>, Scalar> {
  using type = std::vector<typename MixedInput<T, Scalar>::type>;
  static void append(const std::vector<T>& x, std::vector<double>& flat) {
    for (const auto& item : x) MixedInput<T, Scalar>::append(item, flat);
  }
  static type read(const std::vector<T>& x, const Eigen::Matrix<Scalar, -1, 1>& flat,
                   Eigen::Index& offset) {
    type result;
    result.reserve(x.size());
    for (const auto& item : x) result.push_back(MixedInput<T, Scalar>::read(item, flat, offset));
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


def _active_arguments(sig, wrt, method="gradient"):
    if method == "jacobian":
        if sig.rng or not sig.result.differentiable:
            raise ValueError(
                "jacobian requires a deterministic real-valued or complex/tuple Stan result with differentiable coordinates"
            )
    elif sig.rng or sig.result.base != "real" or sig.result.rank != 0:
        raise ValueError(f"{method} requires a deterministic scalar-real Stan result")
    if wrt is None:
        indices = tuple(i for i, t in enumerate(sig.arguments) if t.differentiable)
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
        raise ValueError(f"{method} requires at least one real-valued argument")
    if len(set(indices)) != len(indices):
        raise ValueError("wrt indices must be unique")
    if any(not sig.arguments[i].differentiable for i in indices):
        raise ValueError(
            "Cannot differentiate with respect to Stan integer arguments or all-integer tuples"
        )
    return indices


def _decode_arguments(sig):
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
    lines.append("args.done();")
    return lines, names


def _gradient_dispatch(cpp, sig, active, *, jacobian=False):
    target = _target(cpp, sig)
    lines, names = _decode_arguments(sig)
    lines.append("ADInputs inputs;")
    for i in active:
        lines.append(f"auto ad{i} = Active<{sig.arguments[i].cpp}>::convert(arg{i}, inputs);")
        names[i] = f"ad{i}"
    invocation = ", ".join([*names, "&messages"])
    lines.append(f"auto value = {target}({invocation});")
    if jacobian:
        lines += [
            f"using Expected = Active<{sig.result.cpp}>::type;",
            "static_assert(std::is_same_v<decltype(value), Expected>,",
            '              "Selected arguments do not produce a Stan autodiff result");',
            "ADInputs outputs;",
            "ReverseOutput<Expected>::write(out, value, outputs);",
            "write_jacobian(out, inputs, outputs);",
            "}",
            "} // namespace ps_functions",
        ]
        return "\n".join(lines) + "\n"
    lines += [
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


def _hessian_dispatch(cpp, sig, active, *, hvp=False):
    target = _target(cpp, sig)
    lines, names = _decode_arguments(sig)
    if hvp:
        # Extra wire argument, not part of the Stan overload.
        lines.insert(-1, "auto direction = Codec<Eigen::VectorXd>::read(args);")
    lines.append("std::vector<double> flat;")
    for i in active:
        lines.append(f"MixedInput<{sig.arguments[i].cpp}, double>::append(arg{i}, flat);")
    lines.append("const size_t n = flat.size();")
    if hvp:
        lines += [
            'require(size_t(direction.size()) == n, "Wrong standalone HVP direction length");',
            'require(n <= (ps_state::max_bytes / 8 - 3) / 2, "Standalone HVP exceeds the 1 GiB ABI limit");',
        ]
    else:
        # Guard quadratic allocation for native callers as well as Python.
        lines += [
            "require(n <= (ps_state::max_bytes / 8 - 3) / (n + 1),",
            '        "Standalone function Hessian exceeds the 1 GiB ABI limit");',
        ]
    lines += [
        "Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(flat.data(), n);",
        "bool first = true;",
        "auto f = [&](const auto& coordinates) {",
        "using Scalar = typename std::decay_t<decltype(coordinates)>::Scalar;",
        "Eigen::Index offset = 0;",
    ]
    for i in active:
        lines.append(
            f"auto ad{i} = MixedInput<{sig.arguments[i].cpp}, Scalar>::read(arg{i}, coordinates, offset);"
        )
        names[i] = f"ad{i}"
    invocation = ", ".join([*names, "stream"])
    lines += [
        # Repeated directional evaluations must not repeat user print output.
        "auto* stream = first ? &messages : nullptr;",
        "first = false;",
        f"auto value = {target}({invocation});",
        "static_assert(std::is_same_v<decltype(value), Scalar>,",
        '              "Selected arguments do not produce a Stan mixed-mode scalar");',
        "return value;",
        "};",
    ]
    if hvp:
        lines += [
            # A single fvar<var> evaluation supplies both the primal and the
            # directional derivative. Sweep each output on the same tape.
            "out.u64(1 + 2 * n);",
            "if (n == 0) { out.ieee(f(x)); return; }",
            "using Mixed = stan::math::fvar<stan::math::var>;",
            "Eigen::Matrix<Mixed, -1, 1> coordinates(n);",
            "for (Eigen::Index i = 0; i < x.size(); ++i)",
            "  coordinates(i) = Mixed(x(i), direction(i));",
            "auto value = f(coordinates);",
            "out.ieee(value.val_.val());",
            "stan::math::set_zero_all_adjoints_nested();",
            "stan::math::grad(value.val_.vi_);",
            "for (Eigen::Index i = 0; i < x.size(); ++i) out.ieee(coordinates(i).val_.adj());",
            "stan::math::set_zero_all_adjoints_nested();",
            "stan::math::grad(value.d_.vi_);",
            "for (Eigen::Index i = 0; i < x.size(); ++i) out.ieee(coordinates(i).val_.adj());",
        ]
    else:
        lines += [
            "double value;",
            "Eigen::VectorXd gradient;",
            "Eigen::MatrixXd hessian;",
            "stan::math::hessian(f, x, value, gradient, hessian);",
            # Write the same flat binary64 vector format used by gradient.
            "out.u64(1 + n + n * n);",
            "out.ieee(value);",
            "for (Eigen::Index i = 0; i < gradient.size(); ++i) out.ieee(gradient(i));",
            "for (Eigen::Index r = 0; r < hessian.rows(); ++r)",
            "  for (Eigen::Index c = 0; c < hessian.cols(); ++c) out.ieee(hessian(r, c));",
        ]
    lines += ["}", "} // namespace ps_functions"]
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

    def _library(self, sig, active, method="gradient"):
        key = (sig.index, active, method)
        with self._lock:
            if key not in self._libraries:
                if method in {"hessian", "hvp"}:
                    helper = _HESSIAN_INPUT
                    dispatch = _hessian_dispatch(self._cpp, sig, active, hvp=method == "hvp")
                else:
                    jacobian = method == "jacobian"
                    helper = _PROMOTE + (_JACOBIAN_OUTPUT if jacobian else "")
                    dispatch = _gradient_dispatch(self._cpp, sig, active, jacobian=jacobian)
                source = "\n".join([self._cpp, self._bridge, helper, dispatch])
                try:
                    path = _build.build_model(
                        source,
                        self._root,
                        derivatives="second" if method in {"hessian", "hvp"} else "first",
                        _standalone_functions=True,
                        **self._options,
                    )
                except _build.BuildError as exc:
                    raise _build.BuildError(
                        f"Cannot compile {method} for {sig}; select differentiable arguments "
                        "with wrt (exclude data-only arguments and operations without AD support). "
                        f"Native compiler error: {exc}"
                    ) from exc
                self._libraries[key] = _functions._loaded_library(str(path.resolve()))
            return self._libraries[key]

    def evaluate(self, sig, values, wrt, threads):
        active = _active_arguments(sig, wrt)
        threads = _functions._integer(threads, "threads", 1, 2**31 - 1)
        expected = 1 + sum(_functions._coordinates(values[i], sig.arguments[i]) for i in active)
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

    def jacobian(self, sig, values, wrt, threads):
        active = _active_arguments(sig, wrt, "jacobian")
        threads = _functions._integer(threads, "threads", 1, 2**31 - 1)
        n = sum(_functions._coordinates(values[i], sig.arguments[i]) for i in active)
        library = self._library(sig, active, "jacobian")
        value, jac = library.evaluate(
            replace(sig, index=0),
            values,
            0,
            1,
            threads,
            secondary_result=_functions._type("Eigen::Matrix<double,-1,-1>"),
        )
        if jac.shape != (_functions._coordinates(value, sig.result), n):
            raise RuntimeError("Invalid standalone function Jacobian result shape")
        return value, jac

    def hessian(self, sig, values, wrt, threads):
        active = _active_arguments(sig, wrt, "hessian")
        threads = _functions._integer(threads, "threads", 1, 2**31 - 1)
        n = sum(_functions._coordinates(values[i], sig.arguments[i]) for i in active)
        expected = 1 + n + n * n
        if expected * 8 + 16 > 2**30:
            raise ValueError("Standalone function Hessian exceeds the 1 GiB ABI limit")
        library = self._library(sig, active, "hessian")
        wire = replace(sig, index=0, result=_functions._type("std::vector<double>"))
        result = library.evaluate(wire, values, 0, 1, threads)
        if result.shape != (expected,):
            raise RuntimeError("Invalid standalone function Hessian result shape")
        return float(result[0]), result[1 : 1 + n], result[1 + n :].reshape(n, n)

    @staticmethod
    def _direction(direction, n):
        direction, _ = _functions._argument(
            direction, _functions._type("Eigen::Matrix<double,-1,1>")
        )
        if direction.shape != (n,):
            raise ValueError(f"HVP direction must have shape ({n},)")
        return direction

    @staticmethod
    def _hvp_wire(sig):
        return replace(
            sig,
            index=0,
            result=_functions._type("std::vector<double>"),
            arguments=(*sig.arguments, _functions._type("Eigen::Matrix<double,-1,1>")),
        )

    def hvp(self, sig, values, direction, wrt, threads):
        active = _active_arguments(sig, wrt, "hvp")
        threads = _functions._integer(threads, "threads", 1, 2**31 - 1)
        n = sum(_functions._coordinates(values[i], sig.arguments[i]) for i in active)
        direction = self._direction(direction, n)
        if (1 + 2 * n) * 8 + 16 > 2**30:
            raise ValueError("Standalone function HVP exceeds the 1 GiB ABI limit")
        library = self._library(sig, active, "hvp")
        result = library.evaluate(self._hvp_wire(sig), [*values, direction], 0, 1, threads)
        if result.shape != (1 + 2 * n,):
            raise RuntimeError("Invalid standalone function HVP result shape")
        return float(result[0]), result[1 : 1 + n], result[1 + n :]

    def batch(self, sig, rows, wrt, threads, method, direction, *, result_shape=None):
        active = _active_arguments(sig, wrt, method)
        b = len(rows)
        if b:
            first = rows[0]
            n = sum(_functions._coordinates(first[i], sig.arguments[i]) for i in active)
        else:
            n = sum(rows.empty_coordinates(i) for i in active)
        secondary = None
        if method == "jacobian":
            wire = replace(sig, index=0)
            secondary = _functions._type("Eigen::Matrix<double,-1,-1>")
        else:
            wire = replace(sig, index=0, result=_functions._type("std::vector<double>"))
            words = 1 + n + (n * n if method == "hessian" else n if method == "hvp" else 0)
            if b * (words + 1) * 8 + 16 > 2**30:
                raise ValueError("Standalone derivative batch exceeds the 1 GiB ABI limit")
        if method == "hvp":
            directions = np.asarray(direction)
            if directions.ndim == 1:
                shared = self._direction(directions, n)
                t = _functions._type("Eigen::Matrix<double,-1,1>")
                rows = rows.with_column(t, shared, True)
            elif directions.ndim == 2 and directions.shape == (b, n):
                t = _functions._type("Eigen::Matrix<double,-1,1>")
                _functions._argument(directions, replace(t, arrays=1))
                rows = rows.with_column(t, directions, False)
            else:
                raise ValueError(f"HVP batch direction must have shape ({n},) or ({b}, {n})")
            wire = self._hvp_wire(sig)
        if b == 0:
            value, m = _functions._empty_batch_result(sig.result, result_shape)
            if method == "jacobian":
                return value, np.empty((0, m, n))
            gradient = np.empty((0, n))
            if method == "gradient":
                return value, gradient
            return value, gradient, np.empty((0, n, n) if method == "hessian" else (0, n))
        library = self._library(sig, active, method)
        results = library.evaluate_batch(wire, rows, threads, secondary_result=secondary)
        if method == "jacobian":
            for value, jac in results:
                if jac.shape != (_functions._coordinates(value, sig.result), n):
                    raise RuntimeError("Invalid standalone function Jacobian result shape")
            values, jacobians = zip(*results, strict=True)
            return _functions._stack_batch(list(values), sig.result), _functions._stack_batch(
                jacobians
            )
        if any(result.shape != (words,) for result in results):
            raise RuntimeError(f"Invalid standalone function {method} batch result shape")
        flat = np.stack(results)
        value, gradient = flat[:, 0], flat[:, 1 : 1 + n]
        if method == "gradient":
            return value, gradient
        second = flat[:, 1 + n :]
        return value, gradient, second.reshape(b, n, n) if method == "hessian" else second
