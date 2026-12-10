"""Compile and call concrete, standalone Stan functions, without a model instance."""

from __future__ import annotations

import ctypes as ct
import math
import operator
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from . import _build, _bundle

_ABI_LIMIT = 2**30
_DEFAULT_CHUNK_BYTES = 64 * 2**20
_DEFAULT_CHUNK_ROWS = 4096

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
    fields: tuple[_Type, ...] = ()

    @property
    def stan(self):
        name = f"tuple({', '.join(t.stan for t in self.fields)})" if self.fields else self.base
        return ("array[" + "," * (self.arrays - 1) + "] " if self.arrays else "") + name

    @property
    def rank(self):
        return self.arrays + {"matrix": 2, "vector": 1, "row_vector": 1}.get(
            self.base.removeprefix("complex_"), 0
        )

    @property
    def dtype(self):
        if self.base == "tuple":
            raise TypeError("A Stan tuple has no single NumPy dtype")
        return np.int32 if self.base == "int" else np.complex128 if self.complex else np.float64

    @property
    def complex(self):
        return self.base.startswith("complex")

    @property
    def differentiable(self):
        if self.fields:
            return any(t.differentiable for t in self.fields)
        return self.base not in {"int", "void"}

    @property
    def inner(self):
        return replace(self, cpp=self.cpp[len("std::vector<") : -1], arrays=self.arrays - 1)


def _type(text):
    cpp = re.sub(r"\s+", "", text)
    base, arrays = cpp, 0
    while base.startswith("std::vector<") and base.endswith(">"):
        arrays += 1
        base = base[len("std::vector<") : -1]
    names = {
        "int": "int",
        "double": "real",
        "std::complex<double>": "complex",
        "Eigen::Matrix<std::complex<double>,-1,1>": "complex_vector",
        "Eigen::Matrix<std::complex<double>,1,-1>": "complex_row_vector",
        "Eigen::Matrix<std::complex<double>,-1,-1>": "complex_matrix",
        "Eigen::Matrix<double,-1,1>": "vector",
        "Eigen::Matrix<double,1,-1>": "row_vector",
        "Eigen::Matrix<double,-1,-1>": "matrix",
        "void": "void",
    }
    if base.startswith("std::tuple<") and base.endswith(">"):
        fields = tuple(_type(t) for t in _split_cpp(base[len("std::tuple<") : -1]))
        if len(fields) < 2 or any(t.base == "void" for t in fields):
            raise ValueError(f"Unsupported standalone tuple: {text.strip()}")
        return _Type(cpp, "tuple", arrays, fields)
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
    return np.dtype("<i8" if t.base == "int" else "<c16" if t.complex else "<f8")


def _encode_array(array, t):
    if t.base == "tuple":
        if t.arrays:
            return struct.pack("<Q", len(array)) + b"".join(
                _encode_array(item, t.inner) for item in array
            )
        return b"".join(
            _encode_array(item, field) for item, field in zip(array, t.fields, strict=True)
        )
    if t.arrays and t.rank > 1:
        inner = t.inner
        return struct.pack("<Q", len(array)) + b"".join(
            _encode_array(item, inner) for item in array
        )
    # Scalars, vectors and matrices (row-major). All numeric words are eight
    # bytes in canonical little-endian order, preserving binary64 values.
    return struct.pack("<" + "Q" * array.ndim, *array.shape) + array.astype(
        _wire_dtype(t), copy=False
    ).tobytes(order="C")


def _wire_size(value, t):
    """Encoded size, without materializing another numerical payload."""
    if t.base == "tuple":
        if t.arrays:
            return 8 + sum(_wire_size(item, t.inner) for item in value)
        return sum(_wire_size(item, field) for item, field in zip(value, t.fields, strict=True))
    dims = np.shape(value)
    prefix = 1
    headers = 0
    for dim in dims[: t.arrays]:
        headers += prefix
        prefix *= dim
    headers += prefix * (t.rank - t.arrays)
    return 8 * headers + math.prod(dims) * _wire_dtype(t).itemsize


def _fixed_wire_size(t):
    if t.rank:
        return None
    if t.base == "tuple":
        sizes = [_fixed_wire_size(field) for field in t.fields]
        return None if any(size is None for size in sizes) else sum(sizes)
    return _wire_dtype(t).itemsize


def _untyped_empty(value):
    # Python sequences of empty sequences contain neither values nor dtype
    # evidence. An ndarray, even an empty one, carries a declared dtype.
    return isinstance(value, (list, tuple)) and all(_untyped_empty(v) for v in value)


def _ranked_array(array, rank, stan):
    missing = rank - array.ndim
    if missing:
        if missing < 0 or not array.ndim or array.shape[-1] != 0:
            raise TypeError(f"Expected {stan} with rank {rank}, got shape {array.shape}")
        # A trailing empty axis has no children from which to infer more
        # dimensions. Complete the unknown extents with zeros, never with
        # guessed nonzero lengths. Prefer an exact rank during overload lookup.
        array = array.reshape((*array.shape, *((0,) * missing)))
    if any(n > 2**31 - 1 for n in array.shape):
        raise ValueError("Stan function dimensions must fit in a signed 32-bit integer")
    return array, 4 * missing


def _numeric_argument(value, array, t):
    array, rank_cost = _ranked_array(array, t.rank, t.stan)
    kind = array.dtype.kind
    if t.base == "int":
        # np.array([]) defaults to float64. There are no values to truncate.
        if kind not in "iu" and not (array.size == 0 and kind == "f"):
            raise TypeError(f"Expected integer arguments for {t.stan}")
        if array.size and (int(array.min()) < -(2**31) or int(array.max()) >= 2**31):
            raise ValueError("Stan integer arguments must fit in a signed 32-bit integer")
        cost = 0 if kind in "iu" else 1
    elif t.complex:
        if kind not in "iufc":
            raise TypeError(f"Expected complex arguments for {t.stan}")
        cost = 0 if kind == "c" else 1 + int(kind in "iu")
    else:
        if kind not in "iuf":
            raise TypeError(f"Expected real arguments for {t.stan}")
        cost = int(kind in "iu")
    if array.size == 0:
        if _untyped_empty(value):
            cost = 0  # Do not let NumPy's default float dtype break a tie.
        elif isinstance(value, range):
            cost = 0 if t.base == "int" else 2 if t.complex else 1
        array = array.astype(t.dtype, copy=False)
    return array, rank_cost + cost


def _argument(value, t):
    """Return wire value and promotion cost. Never truncate floats to int."""
    if t.base == "tuple":
        if t.arrays and isinstance(value, np.ndarray) and value.size == 0:
            if value.dtype.kind not in "iufcO":
                raise TypeError(f"Expected an empty numeric/object array for {t.stan}")
            value, penalty = _ranked_array(value, t.arrays, t.stan)
            # A numeric ndarray is stronger evidence for a numeric overload
            # than for an array of heterogeneous tuples.
            penalty += 3 if value.dtype.kind != "O" else 0
            return value.tolist(), penalty
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"Expected a tuple/list for {t.stan}")
        if t.arrays:
            if len(value) > 2**31 - 1:
                raise ValueError("Stan function dimensions must fit in a signed 32-bit integer")
            if not value:
                return [], 4 * (t.arrays - 1)
            converted = [_argument(item, t.inner) for item in value]
            return [item for item, _ in converted], sum(cost for _, cost in converted)
        if len(value) != len(t.fields):
            raise TypeError(f"Expected {len(t.fields)} fields for {t.stan}")
        converted = [_argument(item, field) for item, field in zip(value, t.fields, strict=True)]
        return tuple(item for item, _ in converted), sum(cost for _, cost in converted)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"Expected {t.stan}: {exc}") from exc
    return _numeric_argument(value, array, t)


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
    if t.base == "tuple":
        if t.arrays:
            n = reader.count()
            if n > (len(reader.data) - reader.offset) // 8:
                raise RuntimeError("Invalid standalone tuple array result size")
            return [_result(reader, t.inner) for _ in range(n)]
        return tuple(_result(reader, field) for field in t.fields)
    if t.arrays and t.rank > 1:
        n = reader.count()
        if n == 0:
            # An empty std::vector carries no dimensions of its children.
            return np.empty((0,) * t.rank, dtype=t.dtype)
        if n > (len(reader.data) - reader.offset) // 8:
            raise RuntimeError("Invalid standalone array result size")
        inner = t.inner
        return np.stack([_result(reader, inner) for _ in range(n)]).astype(t.dtype, copy=False)
    shape = tuple(reader.count() for _ in range(t.rank))
    size = 1
    for n in shape:
        size *= n
    result = np.frombuffer(
        reader.take(size * _wire_dtype(t).itemsize), dtype=_wire_dtype(t)
    ).astype(t.dtype, copy=True)
    if not shape:
        return result.item()
    return result.reshape(shape)


def _coordinates(value, t):
    """Number of differentiable real coordinates in the typed value."""
    if not t.differentiable:
        return 0
    if t.base == "tuple":
        if t.arrays:
            return sum(_coordinates(item, t.inner) for item in value)
        return sum(_coordinates(item, field) for item, field in zip(value, t.fields, strict=True))
    return np.size(value) * (2 if t.complex else 1)


def _value_shape(value, t):
    """Structural shape, including each tuple field; used for batch validation."""
    if t.base != "tuple":
        return np.shape(value)
    if t.arrays:
        return tuple(_value_shape(item, t.inner) for item in value)
    return tuple(_value_shape(item, field) for item, field in zip(value, t.fields, strict=True))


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
        self.shared_batch_call = getattr(self.dll, "ps_functions_batch_shared", None)
        if self.shared_batch_call is not None:
            self.shared_batch_call.argtypes = argtypes
            self.shared_batch_call.restype = ct.c_int
        self.parallel_batch_call = getattr(self.dll, "ps_functions_batch_parallel", None)
        self.parallel_shared_batch_call = getattr(
            self.dll, "ps_functions_batch_shared_parallel", None
        )
        for call in (self.parallel_batch_call, self.parallel_shared_batch_call):
            if call is not None:
                call.argtypes = argtypes
                call.restype = ct.c_int
        self.free = self.dll.ps_functions_free
        self.free.argtypes = [ct.c_void_p]
        self.free.restype = None

    def _invoke(self, call, sig, payload, seed, chain, threads):
        if len(payload) > 2**30:
            raise ValueError("Standalone function input exceeds the 1 GiB ABI limit")
        output = ct.c_void_p()
        size = ct.c_size_t()
        error = ct.create_string_buffer(8192)
        # bytearray owns contiguous writable storage. Pass it directly to the
        # synchronous native call rather than allocating another full bytes copy.
        if isinstance(payload, bytearray) and payload:
            # Keep the exported buffer alive only for this synchronous call.
            # ctypes.cast on a from_buffer array can create an ownership cycle
            # that retains entire batch payloads until cyclic GC runs.
            backing = ct.c_char.from_buffer(payload)
            pointer = ct.c_char_p(ct.addressof(backing))
        else:
            pointer = bytes(payload) if isinstance(payload, bytearray) else payload
        try:
            status = call(
                sig.index,
                pointer,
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
    def _finish(reader, message_sink=None):
        messages = bytes(reader.take(reader.count())).decode("utf-8", errors="replace")
        reader.done()
        if messages:
            if message_sink is None:
                print(messages, end="")
            else:
                message_sink.append(messages)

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

    def _batch_entry(self, rows, workers):
        if workers > 1:
            plain, shared = self.parallel_batch_call, self.parallel_shared_batch_call
        else:
            plain, shared = self.batch_call, self.shared_batch_call
        compact = shared is not None and isinstance(rows, _BatchRows) and bool(rows.shared)
        call = shared if compact else plain
        if call is None:
            raise _build.BuildError(
                "Standalone library lacks requested native batching; recompile functions"
            )
        return call, compact

    def evaluate_batch(
        self, sig, rows, threads, *, secondary_result=None, workers=1, message_sink=None
    ):
        call, compact = self._batch_entry(rows, workers)
        payload = _batch_payload(sig, rows, compact=compact)
        reader = self._invoke(call, sig, payload, 0, 1, workers if workers > 1 else threads)
        if reader.count() != len(rows):
            raise RuntimeError("Invalid standalone function batch result count")
        results = [self._read_row(reader, sig, secondary_result) for _ in rows]
        self._finish(reader, message_sink)
        return results


def _batch_payload(sig, rows, *, compact=False):
    payload = bytearray(struct.pack("<Q", len(rows)))

    def append_frame(frame):
        if len(frame) + len(payload) + 8 > 2**30:
            raise ValueError("Standalone function batch input exceeds the 1 GiB ABI limit")
        payload.extend(struct.pack("<Q", len(frame)))
        payload.extend(frame)

    if compact:
        payload.extend(struct.pack("<Q", len(sig.arguments)))
        for i, t in enumerate(sig.arguments):
            common = i in rows.shared
            payload.extend(struct.pack("<Q", common))
            if common:
                append_frame(_encode_array(rows.columns[i], t))
        for row in rows:
            for i, (value, t) in enumerate(zip(row, sig.arguments, strict=True)):
                if i not in rows.shared:
                    append_frame(_encode_array(value, t))
    else:
        for row in rows:
            append_frame(_encode_arguments(sig, row))
    return payload


def _encode_arguments(sig, args):
    return b"".join(_encode_array(array, t) for array, t in zip(args, sig.arguments, strict=True))


def _stack_batch(results, t=None):
    if t is not None and t.base == "tuple":
        shape = _value_shape(results[0], t)
        if any(_value_shape(item, t) != shape for item in results):
            raise ValueError("Standalone batch requires equal result shapes for every row")
        if t.arrays:
            # Keep array-of-tuples rows as lists, without coercion to object arrays.
            return results
        return tuple(
            _stack_batch(list(items), field)
            for items, field in zip(zip(*results, strict=True), t.fields, strict=True)
        )
    try:
        out = np.stack(results)
        return out if t is None else out.astype(t.dtype, copy=False)
    except ValueError as exc:
        raise ValueError("Standalone batch requires equal result shapes for every row") from exc


def _batch_storage(chunk, t, size):
    if t.base == "tuple":
        if t.arrays:
            return [None] * size
        return tuple(
            _batch_storage(part, field, size) for part, field in zip(chunk, t.fields, strict=True)
        )
    return np.empty((size, *chunk.shape[1:]), dtype=chunk.dtype)


def _store_batch(storage, chunk, t, start, stop):
    if t.base == "tuple" and not t.arrays:
        for dest, part, field in zip(storage, chunk, t.fields, strict=True):
            _store_batch(dest, part, field, start, stop)
    else:
        storage[start:stop] = chunk


@dataclass(frozen=True)
class _BatchOptions:
    workers: int
    chunk_bytes: int
    chunk_rows: int

    @classmethod
    def validate(cls, workers, chunk_bytes, chunk_rows, threads):
        workers = _integer(workers, "batch_workers", 1, 256)
        chunk_bytes = _integer(chunk_bytes, "chunk_bytes", 1, _ABI_LIMIT)
        chunk_rows = _integer(chunk_rows, "chunk_rows", 1, 65536)
        if workers > 1 and threads != 1:
            raise ValueError("batch_workers > 1 requires threads=1 (one shared native arena)")
        return cls(workers, chunk_bytes, chunk_rows)


def _batch_input_sizes(sig, rows, compact):
    sizes = [_wire_size(value, t) for value, t in zip(rows[0], sig.arguments, strict=True)]
    if compact:
        shared = rows.shared
        base = 16 + 8 * len(sizes) + sum(8 + size for i, size in enumerate(sizes) if i in shared)
        per_row = sum(8 + size for i, size in enumerate(sizes) if i not in shared)
        # Compact framing reconstructs one complete input row on the native side.
        if sum(sizes) > _ABI_LIMIT:
            raise ValueError("Standalone function batch row exceeds the 1 GiB ABI limit")
    else:
        base, per_row = 8, 8 + sum(sizes)
    if base + per_row > _ABI_LIMIT:
        raise ValueError("Standalone function batch input exceeds the 1 GiB ABI limit")
    return base, per_row


def _chunk_count(remaining, base, per_row, output_bytes, options):
    if output_bytes is None:
        # A real first row determines the dynamic result shape. Never call a
        # dummy row or evaluate the first row twice.
        return 1
    # Keep the existing 1 GiB limit for materialized output; the chunk target
    # bounds temporary wire data, not the final ndarray or the Stan AD arena.
    if output_bytes + 16 > _ABI_LIMIT:
        raise ValueError("Standalone function batch output row exceeds the 1 GiB ABI limit")
    budget = max(1, (options.chunk_bytes - base - 16) // max(1, per_row + output_bytes))
    return min(
        remaining,
        options.chunk_rows,
        budget,
        (_ABI_LIMIT - base) // max(1, per_row),
        (_ABI_LIMIT - 16) // max(1, output_bytes),
    )


def _execute_batch(
    library, sig, rows, threads, options, *, secondary_result=None, output_bytes=None, validate=None
):
    """Chunk a validated homogeneous batch and fill final arrays in row order."""
    size = len(rows)
    if output_bytes is None and secondary_result is None:
        output_bytes = _fixed_wire_size(sig.result)
    if output_bytes is not None and size * output_bytes + 16 > _ABI_LIMIT:
        raise ValueError(
            "Standalone function materialized batch output exceeds the 1 GiB ABI limit"
        )
    _, compact = library._batch_entry(rows, options.workers)
    base, per_row = _batch_input_sizes(sig, rows, compact)
    messages = []
    primary, secondary, expected_shape = None, None, None
    start = 0
    while start < size:
        count = _chunk_count(size - start, base, per_row, output_bytes, options)
        stop = start + count
        try:
            results = library.evaluate_batch(
                sig,
                rows.slice(start, stop),
                threads,
                secondary_result=secondary_result,
                workers=options.workers,
                message_sink=messages,
            )
        except RuntimeError as exc:
            match = re.match(r"Standalone batch row (\d+): (.*)", str(exc), re.S)
            if match:
                raise RuntimeError(
                    f"Standalone batch row {start + int(match[1])}: {match[2]}"
                ) from exc
            raise
        if len(results) != count:
            raise RuntimeError("Invalid standalone function batch result count")
        if secondary_result is None:
            values, derivatives = results, None
        else:
            values, derivatives = zip(*results, strict=True)
        if validate is not None:
            for row, value in enumerate(values):
                validate(value, derivatives[row] if derivatives is not None else None)
            del value
        # _stack_batch validates every shape inside a chunk, including tuple
        # fields. Compare the first row against prior chunks as well.
        shape = (
            _value_shape(values[0], sig.result),
            _value_shape(derivatives[0], secondary_result)
            if secondary_result is not None
            else None,
        )
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("Standalone batch requires equal result shapes for every row")
        if output_bytes is None:
            output_bytes = _wire_size(values[0], sig.result)
            if secondary_result is not None:
                output_bytes += _wire_size(derivatives[0], secondary_result)
            if size * output_bytes + 16 > _ABI_LIMIT:
                raise ValueError(
                    "Standalone function materialized batch output exceeds the 1 GiB ABI limit"
                )
        value_chunk = _stack_batch(list(values), sig.result)
        derivative_chunk = (
            _stack_batch(derivatives, secondary_result) if secondary_result is not None else None
        )
        if count == size:
            primary, secondary = value_chunk, derivative_chunk
        else:
            if start == 0:
                primary = _batch_storage(value_chunk, sig.result, size)
                if secondary_result is not None:
                    secondary = _batch_storage(derivative_chunk, secondary_result, size)
            _store_batch(primary, value_chunk, sig.result, start, stop)
            if secondary_result is not None:
                _store_batch(secondary, derivative_chunk, secondary_result, start, stop)
        # Drop decoded row objects and temporary stacked arrays before the
        # next native invocation (the final arrays are already filled).
        del results, values, derivatives, value_chunk, derivative_chunk
        start = stop
    for message in messages:
        print(message, end="")
    return (primary, secondary) if secondary_result is not None else primary


def _empty_batch_result(t, shape):
    """Return a typed zero-row value and its per-row AD coordinate count."""
    if t.base == "tuple":
        if t.arrays:
            if not isinstance(shape, (tuple, list)):
                raise ValueError(f"Zero-row batch requires result_shape for {t.stan}")
            return [], sum(_empty_batch_result(t.inner, item)[1] for item in shape)
        if shape is None:
            shape = (None,) * len(t.fields)
        if not isinstance(shape, (tuple, list)) or len(shape) != len(t.fields):
            raise ValueError(f"result_shape must specify {len(t.fields)} tuple fields")
        values, counts = zip(
            *(
                _empty_batch_result(field, item)
                for field, item in zip(t.fields, shape, strict=True)
            ),
            strict=True,
        )
        return values, sum(counts)
    if shape is None:
        if t.rank:
            raise ValueError(f"Zero-row batch requires result_shape for {t.stan}")
        shape = ()
    try:
        dims = tuple(_integer(n, "result_shape dimension", 0, 2**31 - 1) for n in shape)
    except TypeError as exc:
        raise ValueError(f"result_shape must specify dimensions for {t.stan}") from exc
    if len(dims) != t.rank:
        raise ValueError(f"result_shape for {t.stan} must have rank {t.rank}")
    n = math.prod(dims) * (2 if t.complex else 1) if t.differentiable else 0
    return np.empty((0, *dims), dtype=t.dtype), n


def _fixed_coordinates(t):
    if not t.differentiable:
        return 0
    if t.rank:
        raise ValueError(
            "Zero-row derivative batch cannot infer active tuple field dimensions; "
            "broadcast the structured argument or exclude it with wrt"
        )
    if t.base == "tuple":
        return sum(_fixed_coordinates(field) for field in t.fields)
    return 2 if t.complex else 1


class _BatchRows(Sequence):
    """Re-iterable batch rows, without a Python list/ndarray object per cell."""

    def __init__(self, types, columns, shared, size):
        self.types = tuple(types)
        self.columns = tuple(columns)
        self.shared = frozenset(shared)
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.size))]
        if index < 0:
            index += self.size
        if not 0 <= index < self.size:
            raise IndexError(index)
        return [
            col
            if i in self.shared
            else _argument(col[index], t)[0]
            if t.base == "tuple"
            else np.asarray(col[index])
            for i, (col, t) in enumerate(zip(self.columns, self.types, strict=True))
        ]

    def empty_coordinates(self, i):
        """Coordinate count without accessing a nonexistent first batch row."""
        t, column = self.types[i], self.columns[i]
        if i in self.shared:
            return _coordinates(column, t)
        if not t.differentiable:
            return 0
        if t.base != "tuple":
            return math.prod(column.shape[1:]) * (2 if t.complex else 1)
        if t.arrays:
            # Empty Python columns have no evidence of nonzero array extents.
            # A shaped empty ndarray can supply the array extents explicitly.
            count = math.prod(column.shape[1:]) if isinstance(column, np.ndarray) else 0
            if count == 0:
                return 0
            leaf = t
            while leaf.arrays:
                leaf = leaf.inner
            return count * _fixed_coordinates(leaf)
        return _fixed_coordinates(t)

    def slice(self, start, stop):
        """Keep shared columns intact and take views of numerical columns."""
        return _BatchRows(
            self.types,
            [col if i in self.shared else col[start:stop] for i, col in enumerate(self.columns)],
            self.shared,
            stop - start,
        )

    def with_column(self, t, column, shared):
        return _BatchRows(
            (*self.types, t),
            (*self.columns, column),
            self.shared | ({len(self.types)} if shared else set()),
            self.size,
        )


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
        indices. By default all arguments containing real/complex coordinates
        are active. Gradients concatenate active arguments in that order,
        flattening arrays in C order, tuples fieldwise, and complex elements as
        (real, imaginary). Keep data-only arguments passive by specifying ``wrt``.
        The first call compiles a separate native reverse-mode variant.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone gradient compiler is attached to this callable")
        return self._gradient_compiler.evaluate(sig, values, wrt, threads)

    def jacobian(self, *args, wrt=None, threads=1):
        """Return (value, Jacobian) for a deterministic differentiable function.

        Value retains its ordinary shape; Jacobian has shape (M, N) where M
        is the number of real output coordinates (two per complex element,
        excluding integer tuple fields) and N is the number of selected real
        coordinates. Both axes use C order, with input arguments concatenated
        in ``wrt`` order as in ``gradient``.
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

    def jvp(self, *args, direction, wrt=None, threads=1):
        """Return (value, J @ direction) using a single forward-mode call.

        The real direction has length N; the product has length M. Both
        use the same flattened real/complex/tuple coordinates as jacobian.
        No dense Jacobian is constructed by this method.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.product(sig, values, direction, wrt, threads, "jvp")

    def vjp(self, *args, cotangent, wrt=None, threads=1):
        """Return (value, J.T @ cotangent) with a single reverse sweep.

        The real cotangent has length M in output coordinate order; the
        product has length N in selected argument order. No dense Jacobian.
        """
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.product(sig, values, cotangent, wrt, threads, "vjp")

    def _batch_rows(self, args, broadcast):
        if isinstance(broadcast, (int, np.integer)):
            broadcast = (broadcast,)
        shared = tuple(_integer(i, "broadcast index", 0, len(args) - 1) for i in broadcast)
        if len(set(shared)) != len(shared):
            raise ValueError("broadcast indices must be unique")
        # Avoid coercing heterogeneous tuples into object or numeric arrays.
        # Numeric candidates still use NumPy's complete-column dtype inference.
        candidates = [sig for sig in self._signatures if len(sig.arguments) == len(args)]
        arrays = []
        for i, a in enumerate(args):
            if i in shared or not any(sig.arguments[i].base != "tuple" for sig in candidates):
                arrays.append(None)
                continue
            try:
                arrays.append(np.asarray(a))
            except (TypeError, ValueError):
                arrays.append(None)
        varying = [
            arrays[i] if arrays[i] is not None else a for i, a in enumerate(args) if i not in shared
        ]
        if not varying:
            raise ValueError("batch requires a leading batch axis on each non-broadcast argument")
        try:
            size = len(varying[0])
            same = all(len(a) == size for a in varying)
        except TypeError as exc:
            raise ValueError(
                "batch requires a leading batch axis on each non-broadcast argument"
            ) from exc
        if not same:
            raise ValueError("batch axes must have the same length")
        matches, errors = [], []
        for sig in candidates:
            values, cost = [], 0
            try:
                for i, t in enumerate(sig.arguments):
                    if i in shared:
                        value, c = _argument(args[i], t)
                    elif t.base == "tuple":
                        value = args[i]
                        c = 0
                        if isinstance(value, np.ndarray) and value.size == 0:
                            if value.dtype.kind not in "iufcO" or (size and not t.arrays):
                                raise TypeError("Tuple batches require a list or tuple of rows")
                            value, c = _ranked_array(value, t.arrays + 1, t.stan)
                            c += 3 if value.dtype.kind != "O" else 0
                        elif not isinstance(value, (list, tuple)):
                            raise TypeError("Tuple batches require a list or tuple of rows")
                        if size:
                            first, cost_first = _argument(value[0], t)
                            shape = _value_shape(first, t)
                            row_cost = cost_first
                            # Validate before dispatch, including integer bounds and
                            # fixed leaf shapes for differentiation and batching.
                            for row in range(1, size):
                                other, extra = _argument(value[row], t)
                                if _value_shape(other, t) != shape:
                                    raise ValueError(
                                        "Standalone batch requires equal argument shapes for every row"
                                    )
                                row_cost = max(row_cost, extra)
                            c = max(c, row_cost)
                        elif isinstance(value, (list, tuple)):
                            c = 4 * t.arrays
                    else:
                        a = arrays[i]
                        if a is None:
                            raise TypeError(f"Expected rectangular batch for {t.stan}")
                        value, c = _numeric_argument(args[i], a, replace(t, arrays=t.arrays + 1))
                    values.append(value)
                    cost += c
                matches.append((cost, sig, values))
            except (TypeError, ValueError) as exc:
                errors.append(f"{sig}: {exc}")
        if not matches:
            raise ValueError("No matching standalone batch overload: " + "; ".join(errors))
        minimum = min(item[0] for item in matches)
        best = [(sig, vals) for cost, sig, vals in matches if cost == minimum]
        if len(best) != 1:
            raise TypeError("Ambiguous Stan overload; use overload(*types)")
        sig, columns = best[0]
        if sig.rng or sig.result.base == "void":
            raise ValueError("batch requires a deterministic non-void Stan function")
        return sig, _BatchRows(sig.arguments, columns, shared, size)

    def batch(
        self,
        *args,
        method="value",
        wrt=None,
        direction=None,
        cotangent=None,
        broadcast=(),
        threads=1,
        batch_workers=1,
        chunk_bytes=_DEFAULT_CHUNK_BYTES,
        chunk_rows=_DEFAULT_CHUNK_ROWS,
        result_shape=None,
    ):
        """Evaluate a homogeneous deterministic batch in native chunks.

        Non-broadcast arguments have a common leading batch axis. Methods:
        value, gradient, jacobian, hessian, hvp, jvp and vjp. Directions for
        hvp/jvp have shape (N,) or (B,N); vjp cotangents (M,) or (B,M).
        ``threads`` controls internal Stan parallelism on the serial path.
        ``batch_workers`` > 1 opts into parallel rows in one TBB arena and
        requires threads=1. ``chunk_bytes`` targets the combined encoded input
        and output per call (a larger single row is allowed); ``chunk_rows``
        bounds rows per call. Neither bounds total process/AD memory. Final
        materialized output retains the 1 GiB wire-size limit. Dynamic output
        shapes are learned from the first real row. No evaluation occurs for
        zero rows; ``result_shape`` then declares dynamic result dimensions.
        """
        if method not in ("value", "gradient", "jacobian", "hessian", "hvp", "jvp", "vjp"):
            raise ValueError("Unknown standalone batch method")
        if method not in {"hvp", "jvp"} and direction is not None:
            raise ValueError("direction is only supported for hvp and jvp")
        if method in {"hvp", "jvp"} and direction is None:
            raise ValueError(f"{method} requires direction")
        if method != "vjp" and cotangent is not None:
            raise ValueError("cotangent is only supported for vjp")
        if method == "vjp" and cotangent is None:
            raise ValueError("vjp requires cotangent")
        if method == "value" and wrt is not None:
            raise ValueError("wrt is only supported for derivatives")
        threads = _integer(threads, "threads", 1, 2**31 - 1)
        options = _BatchOptions.validate(batch_workers, chunk_bytes, chunk_rows, threads)
        sig, rows = self._batch_rows(args, broadcast)
        if len(rows) and result_shape is not None:
            raise ValueError("result_shape is only supported for zero-row batches")
        if method == "value":
            if not len(rows):
                return _empty_batch_result(sig.result, result_shape)[0]
            return _execute_batch(self._library, sig, rows, threads, options)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.batch(
            sig,
            rows,
            wrt,
            threads,
            method,
            cotangent if method == "vjp" else direction,
            options,
            result_shape=result_shape,
        )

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

    Supports real/int/complex scalars, real and complex vectors and matrices,
    homogeneous arrays, and heterogeneous tuples. Inputs are positional; arrays use NumPy shape conventions.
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
