"""Compile and call concrete, standalone Stan functions, without a model instance."""

from __future__ import annotations

import ctypes as ct
import operator
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from . import _build, _bundle

# Parse the concrete wrappers emitted by the pinned stanc3 compiler, not the
# Stan language or its templated function definitions. Fail closed if its
# wrapper format changes. C++ types in generated dispatch are whitelisted.
_MARKER = re.compile(r"(?m)^// \[\[stan::function\]\]\s*$")
_WRAPPER = re.compile(r"\s*(.*?)\b([A-Za-z_]\w*)\s*\((.*?)\)\s*\{", re.S)
_ARGUMENT = re.compile(r"const\s+(.+?)\s*&\s*([A-Za-z_]\w*)$")


def _split_cpp(text):
    """Split comma-separated concrete types, respecting template nesting."""
    depth = start = 0
    parts = []
    for i, char in enumerate(text):
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        if depth < 0:
            raise _build.BuildError("Unrecognized standalone stanc type")
    if depth:
        raise _build.BuildError("Unrecognized standalone stanc type")
    parts.append(text[start:].strip())
    return parts


@dataclass(frozen=True)
class _Type:
    cpp: str
    base: str
    arrays: int = 0

    @property
    def stan(self):
        return ("array[" + "," * (self.arrays - 1) + "] " if self.arrays else "") + self.base

    @property
    def rank(self):
        return self.arrays + {"matrix": 2, "vector": 1, "row_vector": 1}.get(self.base, 0)

    @property
    def dtype(self):
        return np.int32 if self.base == "int" else np.float64


def _type(text):
    cpp = re.sub(r"\s+", "", text)
    base, arrays = cpp, 0
    while base.startswith("std::vector<") and base.endswith(">"):
        arrays += 1
        base = base[len("std::vector<") : -1]
    names = {
        "int": "int",
        "double": "real",
        "Eigen::Matrix<double,-1,1>": "vector",
        "Eigen::Matrix<double,1,-1>": "row_vector",
        "Eigen::Matrix<double,-1,-1>": "matrix",
        "void": "void",
    }
    if base not in names or (arrays and base == "void"):
        raise ValueError(f"Unsupported standalone type: {text.strip()}")
    return _Type(cpp, names[base], arrays)


@dataclass(frozen=True)
class _Signature:
    index: int
    name: str
    arguments: tuple[_Type, ...]
    names: tuple[str, ...]
    result: _Type
    rng: bool

    @property
    def types(self):
        return tuple(arg.stan for arg in self.arguments)

    def __str__(self):
        return f"{self.result.stan} {self.name}({', '.join(self.types)})"


def _wrappers(cpp):
    signatures, unsupported = [], {}
    for block in _MARKER.split(cpp)[1:]:
        match = _WRAPPER.match(block)
        if not match:
            raise _build.BuildError("Unrecognized standalone wrapper from stanc3")
        result, name, args = match.groups()
        try:
            result = _type(result)
            types, names = [], []
            rng = False
            parts = _split_cpp(args)
            # lp/jacobian functions mutate a model's target; there is no
            # implicit target accumulator for a standalone Python call.
            if any("lp_accum__" in part for part in parts):
                raise ValueError("Functions with a target or Jacobian accumulator are unsupported")
            if not re.fullmatch(r"std::ostream\s*\*\s*pstream__\s*=\s*nullptr", parts[-1]):
                raise _build.BuildError("Unrecognized standalone message stream parameter")
            for i, part in enumerate(parts[:-1]):
                if re.fullmatch(r"stan::rng_t\s*&\s*base_rng__", part):
                    if rng or i != len(parts) - 2:
                        raise _build.BuildError("Unrecognized standalone RNG parameter")
                    rng = True
                    continue
                arg = _ARGUMENT.fullmatch(part)
                if not arg:
                    raise _build.BuildError(f"Unrecognized standalone argument: {part}")
                t = _type(arg[1])
                if t.base == "void":
                    raise _build.BuildError("Unexpected void function argument")
                types.append(t)
                names.append(arg[2])
            signatures.append(
                _Signature(len(signatures), name, tuple(types), tuple(names), result, rng)
            )
        except ValueError as exc:
            unsupported.setdefault(name, []).append(str(exc))
    if not signatures:
        detail = "; ".join(f"{name}: {', '.join(reasons)}" for name, reasons in unsupported.items())
        raise ValueError(
            "No supported standalone Stan functions" + (f": {detail}" if detail else "")
        )
    return signatures, {name: tuple(reasons) for name, reasons in unsupported.items()}


def _dispatch(signatures):
    lines = [
        "namespace ps_functions {",
        "void dispatch(uint32_t index, Decoder& args, stan::rng_t& rng, std::ostream& messages, Encoder& out) {",
        "switch (index) {",
    ]
    for sig in signatures:
        lines.append(f"case {sig.index}: {{")
        # Read sequentially: C++ does not specify argument evaluation order.
        arguments = []
        for i, t in enumerate(sig.arguments):
            lines.append(f"auto arg{i} = Codec<{t.cpp}>::read(args);")
            arguments.append(f"arg{i}")
        lines.append("args.done();")
        arguments.extend(["rng", "&messages"] if sig.rng else ["&messages"])
        call = f"::{sig.name}({', '.join(arguments)})"
        if sig.result.base == "void":
            lines.append(call + ";")
        else:
            lines.append(f"Codec<{sig.result.cpp}>::write(out, {call});")
        lines.extend(["return;", "}"])
    lines.extend(
        ['default: throw std::invalid_argument("Unknown standalone overload");', "}", "}", "}"]
    )
    return "\n".join(lines) + "\n"


def _wire_dtype(t):
    return np.dtype("<i8" if t.base == "int" else "<f8")


def _encode_array(array, t):
    if t.arrays and t.rank > 1:
        inner = _Type(t.cpp, t.base, t.arrays - 1)
        return struct.pack("<Q", len(array)) + b"".join(
            _encode_array(item, inner) for item in array
        )
    # Scalars, vectors and matrices (row-major). All numeric words are eight
    # bytes in canonical little-endian order, preserving binary64 values.
    return struct.pack("<" + "Q" * array.ndim, *array.shape) + array.astype(
        _wire_dtype(t), copy=False
    ).tobytes(order="C")


def _argument(value, t):
    """Return wire value and promotion cost. Never truncate floats to int."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"Expected {t.stan}: {exc}") from exc
    if array.ndim != t.rank:
        raise TypeError(f"Expected {t.stan} with rank {t.rank}, got shape {array.shape}")
    if any(n > 2**31 - 1 for n in array.shape):
        raise ValueError("Stan function dimensions must fit in a signed 32-bit integer")
    kind = array.dtype.kind
    if t.base == "int":
        if kind not in "iu" and not (array.size == 0 and kind == "f"):
            raise TypeError(f"Expected integer arguments for {t.stan}")
        if array.size and (int(array.min()) < -(2**31) or int(array.max()) >= 2**31):
            raise ValueError("Stan integer arguments must fit in a signed 32-bit integer")
        cost = 0 if kind in "iu" else 1
    else:
        if kind not in "iuf":
            raise TypeError(f"Expected real arguments for {t.stan}")
        cost = int(kind in "iu")
    return array, cost


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.offset = 0

    def take(self, n):
        if not 0 <= n <= len(self.data) - self.offset:
            raise RuntimeError("Invalid standalone function result size")
        result = self.data[self.offset : self.offset + n]
        self.offset += n
        return result

    def count(self):
        return struct.unpack("<Q", self.take(8))[0]

    def done(self):
        if self.offset != len(self.data):
            raise RuntimeError("Trailing standalone function result bytes")


def _result(reader, t):
    if t.base == "void":
        return None
    if t.arrays and t.rank > 1:
        n = reader.count()
        if n == 0:
            # An empty std::vector carries no dimensions of its children.
            return np.empty((0,) * t.rank, dtype=t.dtype)
        if n > (len(reader.data) - reader.offset) // 8:
            raise RuntimeError("Invalid standalone array result size")
        inner = _Type(t.cpp, t.base, t.arrays - 1)
        return np.stack([_result(reader, inner) for _ in range(n)]).astype(t.dtype, copy=False)
    shape = tuple(reader.count() for _ in range(t.rank))
    size = 1
    for n in shape:
        size *= n
    result = np.frombuffer(reader.take(size * 8), dtype=_wire_dtype(t)).astype(t.dtype, copy=True)
    if not shape:
        return result.item()
    return result.reshape(shape)


def _integer(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


class _Library:
    def __init__(self, path):
        # CDLL releases the GIL during the complete native call. The native
        # library serializes calls while allowing Stan's internal TBB arena.
        self.dll = ct.CDLL(str(Path(path).resolve()))
        self.dll.ps_functions_abi.argtypes = []
        self.dll.ps_functions_abi.restype = ct.c_int
        if self.dll.ps_functions_abi() != 1:
            raise _build.BuildError("Incompatible standalone function ABI")
        self.call = self.dll.ps_functions_call
        argtypes = [
            ct.c_uint32,
            ct.c_char_p,
            ct.c_size_t,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_int32,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(ct.c_size_t),
            ct.c_char_p,
            ct.c_size_t,
        ]
        self.call.argtypes = argtypes
        self.call.restype = ct.c_int
        self.batch_call = getattr(self.dll, "ps_functions_batch", None)
        if self.batch_call is not None:
            self.batch_call.argtypes = argtypes
            self.batch_call.restype = ct.c_int
        self.free = self.dll.ps_functions_free
        self.free.argtypes = [ct.c_void_p]
        self.free.restype = None

    def _invoke(self, call, sig, payload, seed, chain, threads):
        if len(payload) > 2**30:
            raise ValueError("Standalone function input exceeds the 1 GiB ABI limit")
        output = ct.c_void_p()
        size = ct.c_size_t()
        error = ct.create_string_buffer(8192)
        try:
            status = call(
                sig.index,
                payload,
                len(payload),
                seed,
                chain,
                threads,
                ct.byref(output),
                ct.byref(size),
                error,
                len(error),
            )
            if status:
                raise RuntimeError(error.value.decode("utf-8", errors="replace"))
            if not output.value or not 8 <= size.value <= 2**30:
                raise RuntimeError("Invalid standalone Stan function result")
            return _Reader(ct.string_at(output, size.value))
        finally:
            if output.value:
                self.free(output)

    @staticmethod
    def _finish(reader):
        messages = bytes(reader.take(reader.count())).decode("utf-8", errors="replace")
        reader.done()
        if messages:
            print(messages, end="")

    @staticmethod
    def _read_row(reader, sig, secondary_result):
        result = _result(reader, sig.result)
        if secondary_result is not None:
            result = (result, _result(reader, secondary_result))
        return result

    def evaluate(self, sig, args, seed, chain, threads, *, secondary_result=None):
        payload = _encode_arguments(sig, args)
        reader = self._invoke(self.call, sig, payload, seed, chain, threads)
        result = self._read_row(reader, sig, secondary_result)
        self._finish(reader)
        return result

    def evaluate_batch(self, sig, rows, threads, *, secondary_result=None):
        if self.batch_call is None:
            raise _build.BuildError("Standalone library lacks native batching; recompile functions")
        payload = bytearray(struct.pack("<Q", len(rows)))
        for row in rows:
            frame = _encode_arguments(sig, row)
            if len(frame) + len(payload) + 8 > 2**30:
                raise ValueError("Standalone function batch input exceeds the 1 GiB ABI limit")
            payload.extend(struct.pack("<Q", len(frame)))
            payload.extend(frame)
        reader = self._invoke(self.batch_call, sig, bytes(payload), 0, 1, threads)
        if reader.count() != len(rows):
            raise RuntimeError("Invalid standalone function batch result count")
        results = [self._read_row(reader, sig, secondary_result) for _ in rows]
        self._finish(reader)
        return results


def _encode_arguments(sig, args):
    return b"".join(_encode_array(array, t) for array, t in zip(args, sig.arguments, strict=True))


def _stack_batch(results):
    try:
        return np.stack(results)
    except ValueError as exc:
        raise ValueError("Standalone batch requires equal result shapes for every row") from exc


@cache
def _loaded_library(path):
    # Keep successful libraries resident, like ordinary model plugins.
    return _Library(path)


class StanFunction:
    """A callable set of Stan overloads. Use overload(*types) to disambiguate."""

    def __init__(self, library, signatures, gradient_compiler=None):
        self._library = library
        self._gradient_compiler = gradient_compiler
        self._signatures = tuple(signatures)
        self.__name__ = self._signatures[0].name
        self.__doc__ = "\n".join(map(str, self._signatures))

    @property
    def signatures(self):
        return tuple(map(str, self._signatures))

    def overload(self, *types):
        """Select an exact Stan argument-type signature, e.g. overload('vector')."""
        selected = [s for s in self._signatures if s.types == types]
        if len(selected) != 1:
            raise ValueError(
                f"No unique overload {self.__name__}{types}; available: {self.signatures}"
            )
        return StanFunction(self._library, selected, self._gradient_compiler)

    def _resolve(self, args):
        matches, errors = [], []
        for sig in self._signatures:
            if len(args) != len(sig.arguments):
                continue
            try:
                encoded = [
                    _argument(value, t) for value, t in zip(args, sig.arguments, strict=True)
                ]
            except (TypeError, ValueError) as exc:
                errors.append(f"{sig}: {exc}")
                continue
            matches.append((sum(cost for _, cost in encoded), sig, [value for value, _ in encoded]))
        if not matches:
            detail = "; ".join(errors) or f"available: {self.signatures}"
            raise TypeError(f"No matching overload for {self.__name__}: {detail}")
        best_cost = min(cost for cost, _, _ in matches)
        best = [(sig, values) for cost, sig, values in matches if cost == best_cost]
        if len(best) != 1:
            raise TypeError(
                f"Ambiguous Stan overload: {tuple(str(s) for s, _ in best)}; use overload(*types)"
            )
        return best[0]

    def gradient(self, *args, wrt=None, threads=1):
        """Return (value, gradient) for a deterministic scalar-real function.

        ``wrt`` is a zero-based argument index or an ordered sequence of
        indices. By default all non-integer arguments are active. Gradients
        concatenate active arguments in that order, flattening arrays in C
        order. Keep data-only arguments passive by specifying ``wrt``.
        The first call compiles a separate native reverse-mode variant.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone gradient compiler is attached to this callable")
        return self._gradient_compiler.evaluate(sig, values, wrt, threads)

    def jacobian(self, *args, wrt=None, threads=1):
        """Return (value, Jacobian) for a deterministic real-valued function.

        Value retains its ordinary shape; Jacobian has shape (M, N) where M
        is the number of real output elements (one for a scalar) and N is the
        number of selected real input elements. Both axes use C order, with
        input arguments concatenated in ``wrt`` order as in ``gradient``.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.jacobian(sig, values, wrt, threads)

    def hessian(self, *args, wrt=None, threads=1):
        """Return (value, gradient, Hessian) for a deterministic scalar-real function.

        Uses Stan mixed forward-over-reverse AD, not numerical differences.
        For N selected real input elements, gradient and Hessian have shapes
        (N,) and (N, N), in the same argument/C order as ``gradient``.
        A second-order native variant is compiled lazily.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.hessian(sig, values, wrt, threads)

    def hvp(self, *args, direction, wrt=None, threads=1):
        """Return (value, gradient, Hessian @ direction), without a dense Hessian.

        ``direction`` is a flat real vector in the same argument/C order as
        ``gradient``. Uses a mixed-mode tape and two reverse sweeps.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.hvp(sig, values, direction, wrt, threads)

    def _batch_rows(self, args, broadcast):
        if isinstance(broadcast, (int, np.integer)):
            broadcast = (broadcast,)
        shared = tuple(_integer(i, "broadcast index", 0, len(args) - 1) for i in broadcast)
        if len(set(shared)) != len(shared):
            raise ValueError("broadcast indices must be unique")
        arrays = [np.asarray(arg) for arg in args]
        varying = [a for i, a in enumerate(arrays) if i not in shared]
        if not varying or any(a.ndim == 0 for a in varying):
            raise ValueError("batch requires a leading batch axis on each non-broadcast argument")
        size = varying[0].shape[0]
        if size == 0 or any(a.shape[0] != size for a in varying):
            raise ValueError("batch axes must have the same nonzero length")
        first = [a if i in shared else a[0] for i, a in enumerate(arrays)]
        sig, first_row = self._resolve(first)
        if sig.rng or sig.result.base == "void":
            raise ValueError("batch requires a deterministic non-void Stan function")
        # Validate each complete argument once, including all integer bounds.
        # Resolve the signature only once: each batch array has a fixed dtype.
        for i, (a, t) in enumerate(zip(arrays, sig.arguments, strict=True)):
            if i not in shared:
                _argument(a, _Type(t.cpp, t.base, t.arrays + 1))
        rows = [first_row]
        for k in range(1, size):
            rows.append(
                [first_row[i] if i in shared else np.asarray(a[k]) for i, a in enumerate(arrays)]
            )
        return sig, rows

    def batch(self, *args, method="value", wrt=None, direction=None, broadcast=(), threads=1):
        """Evaluate a deterministic function or its derivatives in one native call.

        Non-broadcast arguments have a common nonempty leading batch axis.
        ``broadcast`` lists shared positional argument indices. ``method`` is
        value, gradient, jacobian, hessian or hvp. HVP directions have shape
        (N,) (shared) or (B, N). Results add a leading batch axis; all rows
        must have equal result shapes. Native evaluations are sequential,
        with ``threads`` controlling Stan's per-call TBB arena.
        """
        if method not in ("value", "gradient", "jacobian", "hessian", "hvp"):
            raise ValueError("Unknown standalone batch method")
        if method != "hvp" and direction is not None:
            raise ValueError("direction is only supported for hvp")
        if method == "hvp" and direction is None:
            raise ValueError("hvp requires direction")
        if method == "value" and wrt is not None:
            raise ValueError("wrt is only supported for derivatives")
        threads = _integer(threads, "threads", 1, 2**31 - 1)
        sig, rows = self._batch_rows(args, broadcast)
        if method == "value":
            return _stack_batch(self._library.evaluate_batch(sig, rows, threads)).astype(
                sig.result.dtype, copy=False
            )
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.batch(sig, rows, wrt, threads, method, direction)

    def __call__(self, *args, seed=None, chain=1, threads=1):
        sig, values = self._resolve(args)
        if sig.rng and seed is None:
            raise ValueError("Stan RNG functions require an explicit seed")
        if not sig.rng and seed is not None:
            raise ValueError("seed is only supported for Stan RNG functions")
        seed = 0 if seed is None else _integer(seed, "seed", 0, 2**32 - 1)
        chain = _integer(chain, "chain", 1, 2**32 - 1)
        threads = _integer(threads, "threads", 1, 2**31 - 1)
        return self._library.evaluate(sig, values, seed, chain, threads)


class StanFunctions(Mapping):
    """Read-only name-to-callable mapping with convenient attribute access."""

    def __init__(self, path, signatures, unsupported, build_info, gradient_compiler=None):
        self.library_path = Path(path)
        self.build_info = dict(build_info)
        self.unsupported = dict(unsupported)
        library = _loaded_library(str(self.library_path.resolve()))
        groups = {}
        for sig in signatures:
            groups.setdefault(sig.name, []).append(sig)
        self._functions = {
            name: StanFunction(library, group, gradient_compiler) for name, group in groups.items()
        }

    def __getitem__(self, name):
        return self._functions[name]

    def __iter__(self):
        return iter(self._functions)

    def __len__(self):
        return len(self._functions)

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_functions")[name]
        except KeyError:
            raise AttributeError(name) from None


def _compile_snapshot(
    files, *, stan_home, stanc_options, build_jobs, build_profile, cpu_target, lto
):
    root = _build._root_path(stan_home)
    _bundle._validate(files, None)
    info = {}
    cpp, messages = _build._translate(
        files, root, stanc_options, jobs=build_jobs, info=info, standalone=True
    )
    signatures, unsupported = _wrappers(cpp)
    bridge = Path(__file__).with_name("_function_cpp") / "standalone.hpp"
    bridge_source = bridge.read_text(encoding="utf-8")
    source = cpp + "\n" + bridge_source + "\n" + _dispatch(signatures)
    native_info = {"translation": info, "messages": messages}
    library = _build.build_model(
        source,
        root,
        jobs=build_jobs,
        build_profile=build_profile,
        cpu_target=cpu_target,
        derivatives="first",
        lto=lto,
        info=native_info,
        _standalone_functions=True,
    )
    from ._function_gradient import GradientCompiler

    gradient_compiler = GradientCompiler(
        cpp,
        bridge_source,
        root,
        jobs=build_jobs,
        build_profile=build_profile,
        cpu_target=cpu_target,
        lto=lto,
    )
    return StanFunctions(library, signatures, unsupported, native_info, gradient_compiler)


def compile_functions(
    code=None,
    *,
    file=None,
    charset="utf-8",
    include_paths=None,
    stan_home=None,
    stanc_options=None,
    build_jobs=None,
    build_profile=None,
    cpu_target=None,
    lto=None,
):
    """Compile a functions block or full Stan program into CPU-only callables.

    Supports real/int scalars, vectors, row vectors, matrices and homogeneous
    arrays thereof. Inputs are positional; arrays use NumPy shape conventions.
    RNG calls require a seed and start a fresh Stan RNG on each call. Unsupported
    overloads are reported in ``StanFunctions.unsupported``. As with StanModel,
    compile only trusted source code.
    """
    code, directory = _build._program(file, code, charset)
    paths = [Path(p).expanduser().resolve() for p in (include_paths or [])]
    if directory is not None:
        paths.insert(0, directory)
    elif not paths:
        paths.append(Path.cwd())
    files, _ = _bundle._snapshot(code, paths)
    return _compile_snapshot(
        files,
        stan_home=stan_home,
        stanc_options=stanc_options or (),
        build_jobs=build_jobs,
        build_profile=build_profile,
        cpu_target=cpu_target,
        lto=lto,
    )
