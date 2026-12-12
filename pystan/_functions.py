"""Compile and call concrete, standalone Stan functions, without a model instance."""

from __future__ import annotations

import ctypes as ct
import math
import operator
import re
import struct
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from . import _build, _bundle

_ABI_LIMIT = 2**30
_DEFAULT_CHUNK_BYTES = 64 * 2**20
_DEFAULT_CHUNK_ROWS = 4096
_MAX_SEGMENTS = 65536

# Parse the concrete wrappers emitted by the pinned stanc3 compiler, not the
# Stan language or its templated function definitions. Fail closed if its
# wrapper format changes. C++ types in generated dispatch are whitelisted.
_MARKER = re.compile(r"(?m)^// \[\[stan::function\]\]\s*$")
_WRAPPER = re.compile(r"\s*(.*?)\b([A-Za-z_]\w*)\s*\((.*?)\)\s*\{", re.S)
_ARGUMENT = re.compile(r"const\s+(.+?)\s*&\s*([A-Za-z_]\w*)$", re.S)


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


class _Segment(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("size", ct.c_size_t)]


class _TooManySegments(Exception):
    pass


class _Segments:
    """Keep borrowed NumPy storage alive and describe whole aligned wire words.

    The native decoder reads bytes, so neither alignment nor native byte order
    is assumed. Only the canonical dtype/layout is borrowed. Dtype conversion,
    noncontiguous arrays and small dimension headers need their own storage.
    """

    def __init__(self, sig, rows):
        self.owners = []
        frames = []
        offsets = [0]

        def add(array, dest):
            if array.nbytes:
                if len(self.owners) >= _MAX_SEGMENTS:
                    raise _TooManySegments
                # The memoryview exports the buffer for the full native call.
                self.owners.append(memoryview(array))
                dest.append((array.ctypes.data, array.nbytes))

        def header(dims, dest):
            if dims:
                add(np.asarray(dims, dtype="<u8"), dest)

        def encode(value, t, dest):
            if t.arrays and (t.base == "tuple" or t.rank > 1):
                header((len(value),), dest)
                for item in value:
                    encode(item, t.inner, dest)
            elif t.base == "tuple":
                for item, field in zip(value, t.fields, strict=True):
                    encode(item, field, dest)
            else:
                header(value.shape, dest)
                add(np.asarray(value, dtype=_wire_dtype(t), order="C"), dest)

        shared = {}
        if isinstance(rows, _BatchRows):
            for i in rows.shared:
                dest = []
                encode(rows.columns[i], sig.arguments[i], dest)
                shared[i] = dest
        for row in rows:
            first = len(frames)
            for i, (value, t) in enumerate(zip(row, sig.arguments, strict=True)):
                if i in shared:
                    frames.extend(shared[i])
                else:
                    encode(value, t, frames)
                if len(frames) > _MAX_SEGMENTS:
                    raise _TooManySegments
            if sum(size for _, size in frames[first:]) > _ABI_LIMIT:
                raise ValueError("Standalone function input exceeds the 1 GiB ABI limit")
            offsets.append(len(frames))
        self.frames = (_Segment * len(frames))(*(_Segment(*part) for part in frames))
        self.offsets = (ct.c_size_t * len(offsets))(*offsets)
        self.rows = len(offsets) - 1


def _check_copy(copy):
    if not isinstance(copy, bool):
        raise TypeError("copy must be a boolean")
    return copy


def _readonly(value):
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _readonly(item)
    return value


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
    def __init__(self, data, *, copy=True):
        self.data = memoryview(data)
        self.offset = 0
        self.copy = copy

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


def _result(reader, t, *, scalar_view=False):
    if t.base == "void":
        return None
    if t.base == "tuple":
        if t.arrays:
            n = reader.count()
            if n > (len(reader.data) - reader.offset) // 8:
                raise RuntimeError("Invalid standalone tuple array result size")
            return [_result(reader, t.inner) for _ in range(n)]
        return tuple(_result(reader, field, scalar_view=scalar_view) for field in t.fields)
    if t.arrays and t.rank > 1:
        n = reader.count()
        if n == 0:
            # An empty std::vector carries no dimensions of its children.
            return _result_array(np.empty((0,) * t.rank, dtype=t.dtype), reader.copy)
        if n > (len(reader.data) - reader.offset) // 8:
            raise RuntimeError("Invalid standalone array result size")
        inner = t.inner
        return _result_array(
            np.stack([_result(reader, inner) for _ in range(n)]).astype(t.dtype, copy=False),
            reader.copy,
        )
    shape = tuple(reader.count() for _ in range(t.rank))
    size = 1
    for n in shape:
        size *= n
    result = np.frombuffer(
        reader.take(size * _wire_dtype(t).itemsize), dtype=_wire_dtype(t)
    ).astype(t.dtype, copy=reader.copy)
    if not shape and not scalar_view:
        return result.item()
    return _result_array(result.reshape(shape), reader.copy)


def _result_array(result, copy):
    return result if copy else _readonly(result)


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
        self.seeded_batch_calls = {}
        for parallel, shared, suffix in (
            (False, False, ""),
            (False, True, "_shared"),
            (True, False, "_parallel"),
            (True, True, "_shared_parallel"),
        ):
            call = getattr(self.dll, "ps_functions_batch_seeded" + suffix, None)
            if call is not None:
                call.argtypes = argtypes
                call.restype = ct.c_int
                self.seeded_batch_calls[parallel, shared] = call
        self.segment_call = getattr(self.dll, "ps_functions_segments", None)
        self.seeded_segment_call = getattr(self.dll, "ps_functions_segments_seeded", None)
        self.segment_free = getattr(self.dll, "ps_functions_segments_free", None)
        if self.segment_call is not None and self.segment_free is not None:
            self.segment_call.argtypes = [
                ct.c_uint32,
                ct.POINTER(_Segment),
                ct.c_size_t,
                ct.POINTER(ct.c_size_t),
                ct.c_size_t,
                ct.c_int32,
                ct.c_int32,
                *argtypes[3:],
                ct.POINTER(ct.c_void_p),
            ]
            self.segment_call.restype = ct.c_int
            if self.seeded_segment_call is not None:
                self.seeded_segment_call.argtypes = self.segment_call.argtypes
                self.seeded_segment_call.restype = ct.c_int
            self.segment_free.argtypes = [ct.c_void_p]
            self.segment_free.restype = None
        else:
            self.segment_call = self.seeded_segment_call = None
        self.free = self.dll.ps_functions_free
        self.free.argtypes = [ct.c_void_p]
        self.free.restype = None

    def _invoke(self, call, sig, payload, seed, chain, threads, *, copy=True):
        if len(payload) > 2**30:
            raise ValueError("Standalone function input exceeds the 1 GiB ABI limit")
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
        return self._request(
            call, (sig.index, pointer, len(payload), seed, chain, threads), copy=copy
        )

    def _request(self, call, args, *, copy, owner_free=None):
        output = ct.c_void_p()
        size = ct.c_size_t()
        error = ct.create_string_buffer(8192)
        owner = ct.c_void_p() if owner_free is not None else output
        free = self.free if owner_free is None else owner_free
        extra = (ct.byref(owner),) if owner_free is not None else ()
        try:
            status = call(*args, ct.byref(output), ct.byref(size), error, len(error), *extra)
            if status:
                raise RuntimeError(error.value.decode("utf-8", errors="replace"))
            if not output.value or not owner.value or not 8 <= size.value <= _ABI_LIMIT:
                raise RuntimeError("Invalid standalone Stan function result")
            # Native result memory survives exactly as long as any exported
            # NumPy view. A finalizer holds the DLL/free function alive too.
            # Never free this allocation in the finally block after transfer.
            backing = (ct.c_ubyte * size.value).from_address(output.value)
            finalizer = weakref.finalize(backing, free, owner.value)
            finalizer.atexit = False  # OS reclaims live views at interpreter shutdown.
            owner.value = None
            return _Reader(memoryview(backing).cast("B").toreadonly(), copy=copy)
        finally:
            if owner.value:
                free(owner)

    def _borrow(self, sig, rows, seed, chain, threads, *, batch=False, workers=1, seeded=False):
        call = self.seeded_segment_call if seeded else self.segment_call
        if call is None:
            return None
        try:
            segments = _Segments(sig, rows)
        except _TooManySegments:
            # Highly nested input can cost more in descriptors than copying.
            return None
        return self._request(
            call,
            (
                sig.index,
                segments.frames,
                len(segments.frames),
                segments.offsets,
                segments.rows,
                int(batch),
                int(workers > 1),
                seed,
                chain,
                workers if workers > 1 else threads,
            ),
            copy=False,
            owner_free=self.segment_free,
        )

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
    def _read_row(reader, sig, secondary_result, *, scalar_view=False):
        result = _result(reader, sig.result, scalar_view=scalar_view)
        if secondary_result is not None:
            result = (result, _result(reader, secondary_result, scalar_view=scalar_view))
        return result

    def evaluate(self, sig, args, seed, chain, threads, *, secondary_result=None, copy=True):
        reader = None if copy else self._borrow(sig, [args], seed, chain, threads)
        if reader is None:
            payload = _encode_arguments(sig, args)
            reader = self._invoke(self.call, sig, payload, seed, chain, threads, copy=copy)
        result = self._read_row(reader, sig, secondary_result)
        self._finish(reader)
        return result

    def _batch_entry(self, rows, workers, *, seeded=False):
        if seeded:
            plain = self.seeded_batch_calls.get((workers > 1, False))
            shared = self.seeded_batch_calls.get((workers > 1, True))
        elif workers > 1:
            plain, shared = self.parallel_batch_call, self.parallel_shared_batch_call
        else:
            plain, shared = self.batch_call, self.shared_batch_call
        compact = (
            shared is not None
            and isinstance(rows, _BatchRows)
            and 0 < len(rows.shared) < len(rows.types)
        )
        call = shared if compact else plain
        if call is None:
            raise _build.BuildError(
                "Standalone library lacks requested native batching; recompile functions"
            )
        return call, compact

    def evaluate_batch(
        self,
        sig,
        rows,
        threads,
        *,
        secondary_result=None,
        workers=1,
        message_sink=None,
        copy=True,
        seed=None,
        chain=1,
    ):
        seeded = seed is not None
        if seeded != sig.rng:
            raise ValueError("Standalone RNG batches require an explicit seed")
        seed = 0 if seed is None else seed
        reader = (
            None
            if copy
            else self._borrow(
                sig, rows, seed, chain, threads, batch=True, workers=workers, seeded=seeded
            )
        )
        if reader is None:
            call, compact = self._batch_entry(rows, workers, seeded=seeded)
            payload = _batch_payload(sig, rows, compact=compact)
            reader = self._invoke(
                call, sig, payload, seed, chain, workers if workers > 1 else threads, copy=copy
            )
        if reader.count() != len(rows):
            raise RuntimeError("Invalid standalone function batch result count")
        results = [
            self._read_row(reader, sig, secondary_result, scalar_view=not copy) for _ in rows
        ]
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


def _native_owner(array):
    # Only trust our ctypes-backed native result views, not arbitrary NumPy
    # stride-trick arrays. Read-only buffer protocol preserves the owner.
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    return base.obj if isinstance(base, memoryview) and isinstance(base.obj, ct.Array) else None


def _view_batch(results):
    """Strided view over same-shaped native rows, skipping per-row headers."""
    first = results[0]
    if not isinstance(first, np.ndarray) or not first.nbytes or not first.flags.c_contiguous:
        return None
    owner = _native_owner(first)
    if owner is None or first.flags.writeable:
        return None
    if len(results) == 1:
        return first[np.newaxis]
    if not isinstance(results[1], np.ndarray):
        return None
    stride = results[1].ctypes.data - first.ctypes.data
    if stride < first.nbytes or any(
        not isinstance(row, np.ndarray)
        or row.dtype != first.dtype
        or row.shape != first.shape
        or not row.flags.c_contiguous
        or _native_owner(row) is not owner
        or row.ctypes.data != first.ctypes.data + i * stride
        for i, row in enumerate(results)
    ):
        return None
    offset = first.ctypes.data - ct.addressof(owner)
    if offset < 0 or offset + (len(results) - 1) * stride + first.nbytes > ct.sizeof(owner):
        return None
    return np.lib.stride_tricks.as_strided(
        first, shape=(len(results), *first.shape), strides=(stride, *first.strides), writeable=False
    )


def _stack_batch(results, t=None, *, copy=True):
    if t is not None and t.base == "tuple":
        shape = _value_shape(results[0], t)
        if any(_value_shape(item, t) != shape for item in results):
            raise ValueError("Standalone batch requires equal result shapes for every row")
        if t.arrays:
            # Keep array-of-tuples rows as lists, without coercion to object arrays.
            return results
        return tuple(
            _stack_batch(list(items), field, copy=copy)
            for items, field in zip(zip(*results, strict=True), t.fields, strict=True)
        )
    try:
        if not copy:
            view = _view_batch(results)
            if view is not None and (t is None or view.dtype == t.dtype):
                return view
        out = np.stack(results)
        return _result_array(out if t is None else out.astype(t.dtype, copy=False), copy)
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


@dataclass(frozen=True)
class FunctionBatchChunk:
    """A half-open range of batch rows and the usual batch result for them."""

    start: int
    stop: int
    result: object


def _iter_batch_chunks(
    library,
    sig,
    rows,
    threads,
    options,
    *,
    secondary_result=None,
    output_bytes=None,
    validate=None,
    copy=True,
    messages=None,
    materialized=False,
    seed=None,
    chain=1,
):
    size = len(rows)
    if output_bytes is None and secondary_result is None:
        output_bytes = _fixed_wire_size(sig.result)

    def check_limit():
        if materialized and output_bytes is not None and size * output_bytes + 16 > _ABI_LIMIT:
            raise ValueError(
                "Standalone function materialized batch output exceeds the 1 GiB ABI limit"
            )

    check_limit()
    _, compact = library._batch_entry(
        rows, options.workers, **({} if seed is None else {"seeded": True})
    )
    base, per_row = _batch_input_sizes(sig, rows, compact)
    expected_shape = None
    start = 0
    while start < size:
        count = _chunk_count(size - start, base, per_row, output_bytes, options)
        stop = start + count
        chunk_messages = []
        try:
            results = library.evaluate_batch(
                sig,
                rows.slice(start, stop),
                threads,
                secondary_result=secondary_result,
                workers=options.workers,
                message_sink=chunk_messages,
                **({} if seed is None else {"seed": seed, "chain": chain + start}),
                **({} if copy else {"copy": False}),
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
            check_limit()
        value_chunk = _stack_batch(list(values), sig.result, copy=copy)
        derivative_chunk = (
            _stack_batch(derivatives, secondary_result, copy=copy)
            if secondary_result is not None
            else None
        )
        # Release row wrappers before publishing. Any zero-copy array itself
        # retains the backing allocation, even after the iterator closes.
        del results, values, derivatives
        if messages is None:
            for message in chunk_messages:
                print(message, end="")
        else:
            messages.extend(chunk_messages)
        del chunk_messages
        yield start, stop, value_chunk, derivative_chunk
        del value_chunk, derivative_chunk
        start = stop


def _execute_batch(
    library,
    sig,
    rows,
    threads,
    options,
    *,
    secondary_result=None,
    output_bytes=None,
    validate=None,
    copy=True,
    stream=False,
    seed=None,
    chain=1,
):
    """Stream native chunks or fill final arrays in row order."""

    def chunks(messages=None, materialized=False):
        return _iter_batch_chunks(
            library,
            sig,
            rows,
            threads,
            options,
            secondary_result=secondary_result,
            output_bytes=output_bytes,
            validate=validate,
            copy=copy,
            messages=messages,
            materialized=materialized,
            seed=seed,
            chain=chain,
        )

    if stream:
        return (
            FunctionBatchChunk(
                start, stop, (value, derivative) if secondary_result is not None else value
            )
            for start, stop, value, derivative in chunks()
        )
    size = len(rows)
    messages = []
    primary, secondary = None, None
    for start, stop, value, derivative in chunks(messages, True):
        if stop - start == size:
            primary, secondary = value, derivative
        else:
            if start == 0:
                primary = _batch_storage(value, sig.result, size)
                if secondary_result is not None:
                    secondary = _batch_storage(derivative, secondary_result, size)
            _store_batch(primary, value, sig.result, start, stop)
            if secondary_result is not None:
                _store_batch(secondary, derivative, secondary_result, start, stop)
        del value, derivative
    for message in messages:
        print(message, end="")
    result = (primary, secondary) if secondary_result is not None else primary
    return result if copy else _readonly(result)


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

    def prepare(self, method="gradient", *, wrt=None):
        """Compile a derivative variant without evaluating a function.

        Select an exact overload first if this callable has multiple signatures.
        The successfully built variant is recorded when its collection is saved.
        """
        from ._function_bundle import _METHODS
        from ._function_gradient import _active_arguments

        if method not in _METHODS:
            raise ValueError("Unknown standalone derivative method")
        if len(self._signatures) != 1:
            raise TypeError("Select one Stan overload before preparing derivatives")
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        sig = self._signatures[0]
        active = _active_arguments(sig, wrt, method)
        self._gradient_compiler._library(sig, active, method)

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

    def gradient(self, *args, wrt=None, threads=1, copy=True):
        """Return (value, gradient) for a deterministic scalar-real function.

        ``wrt`` is a zero-based argument index or an ordered sequence of
        indices. By default all arguments containing real/complex coordinates
        are active. Gradients concatenate active arguments in that order,
        flattening arrays in C order, tuples fieldwise, and complex elements as
        (real, imaginary). Keep data-only arguments passive by specifying ``wrt``.
        The first call compiles a separate native reverse-mode variant.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone gradient compiler is attached to this callable")
        return self._gradient_compiler.evaluate(sig, values, wrt, threads, copy=copy)

    def jacobian(self, *args, wrt=None, threads=1, copy=True):
        """Return (value, Jacobian) for a deterministic differentiable function.

        Value retains its ordinary shape; Jacobian has shape (M, N) where M
        is the number of real output coordinates (two per complex element,
        excluding integer tuple fields) and N is the number of selected real
        coordinates. Both axes use C order, with input arguments concatenated
        in ``wrt`` order as in ``gradient``.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.jacobian(sig, values, wrt, threads, copy=copy)

    def hessian(self, *args, wrt=None, threads=1, copy=True):
        """Return (value, gradient, Hessian) for a deterministic scalar-real function.

        Uses Stan mixed forward-over-reverse AD, not numerical differences.
        For N selected real input elements, gradient and Hessian have shapes
        (N,) and (N, N), in the same argument/C order as ``gradient``.
        A second-order native variant is compiled lazily.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.hessian(sig, values, wrt, threads, copy=copy)

    def hvp(self, *args, direction, wrt=None, threads=1, copy=True):
        """Return (value, gradient, Hessian @ direction), without a dense Hessian.

        ``direction`` is a flat real vector in the same argument/C order as
        ``gradient``. Uses a mixed-mode tape and two reverse sweeps.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.hvp(sig, values, direction, wrt, threads, copy=copy)

    def third_product(
        self, *args, direction, second_direction=None, wrt=None, threads=1, copy=True
    ):
        """Return (value, gradient, D^3 f[direction, second_direction, :]).

        The directions are fixed flat real vectors in selected argument order.
        ``second_direction`` defaults to ``direction``. This evaluates one
        forward-over-forward-over-reverse tape and performs two reverse sweeps;
        neither a dense Hessian nor a third-order tensor is constructed.
        Dot the returned vector with a third direction for a scalar derivative.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.third_product(
            sig, values, direction, second_direction, wrt, threads, copy=copy
        )

    def jvp(self, *args, direction, wrt=None, threads=1, copy=True):
        """Return (value, J @ direction) using a single forward-mode call.

        The real direction has length N; the product has length M. Both
        use the same flattened real/complex/tuple coordinates as jacobian.
        No dense Jacobian is constructed by this method.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.product(
            sig, values, direction, wrt, threads, "jvp", copy=copy
        )

    def vjp(self, *args, cotangent, wrt=None, threads=1, copy=True):
        """Return (value, J.T @ cotangent) with a single reverse sweep.

        The real cotangent has length M in output coordinate order; the
        product has length N in selected argument order. No dense Jacobian.
        """
        _check_copy(copy)
        sig, values = self._resolve(args)
        if self._gradient_compiler is None:
            raise RuntimeError("No standalone derivative compiler is attached to this callable")
        return self._gradient_compiler.product(
            sig, values, cotangent, wrt, threads, "vjp", copy=copy
        )

    def _batch_rows(self, args, broadcast, batch_size=None):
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
        if batch_size is not None:
            batch_size = _integer(batch_size, "batch_size", 0, 2**32 - 1)
        if not varying:
            if batch_size is None:
                raise ValueError("batch requires a leading batch axis or explicit batch_size")
            size = batch_size
        else:
            try:
                size = len(varying[0])
                same = all(len(a) == size for a in varying)
            except TypeError as exc:
                raise ValueError(
                    "batch requires a leading batch axis on each non-broadcast argument"
                ) from exc
            if not same or (batch_size is not None and size != batch_size):
                raise ValueError(
                    "batch axes must have the same length as each other and batch_size"
                )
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
        if sig.result.base == "void":
            raise ValueError("batch requires a non-void Stan function")
        return sig, _BatchRows(sig.arguments, columns, shared, size)

    def batch(
        self,
        *args,
        method="value",
        wrt=None,
        direction=None,
        second_direction=None,
        cotangent=None,
        broadcast=(),
        threads=1,
        batch_workers=1,
        chunk_bytes=_DEFAULT_CHUNK_BYTES,
        chunk_rows=_DEFAULT_CHUNK_ROWS,
        result_shape=None,
        copy=True,
        stream=False,
        seed=None,
        chain=1,
        batch_size=None,
    ):
        """Evaluate a homogeneous batch in native chunks.

        Non-broadcast arguments have a common leading batch axis; use explicit
        ``batch_size`` when every argument is broadcast or there are no arguments.
        RNG functions require ``method="value"`` and an explicit uint32 seed;
        row i matches a single call with the same seed and ``chain + i``.
        Chain IDs must fit uint32. RNG streams are independent of chunking and
        worker scheduling within a compatible Stan build; non-RNG arithmetic
        must also be deterministic for bitwise identical results. Methods:
        value, gradient, jacobian, hessian, hvp, jvp, vjp and third_product.
        Directions for hvp/jvp/third_product have shape (N,) or (B,N);
        third_product accepts an optional second_direction (defaults to direction).
        VJP cotangents have shape (M,) or (B,M).
        ``threads`` controls internal Stan parallelism on the serial path.
        ``batch_workers`` > 1 opts into parallel rows in one TBB arena and
        requires threads=1. ``chunk_bytes`` targets the combined encoded input
        and output per call (a larger single row is allowed); ``chunk_rows``
        bounds rows per call. Neither bounds total process/AD memory. Final
        materialized output retains the 1 GiB wire-size limit. Dynamic output
        shapes are learned from the first real row. No evaluation occurs for
        zero rows; ``result_shape`` then declares dynamic result dimensions.
        ``copy=False`` opts into borrowed inputs and read-only outputs, using
        views where layout permits. Do not modify input arrays during calls.
        ``stream=True`` returns a chunk iterator instead of a full result;
        prefer ``iter_batch`` to defer all work until iteration starts.
        """
        _check_copy(copy)
        if not isinstance(stream, bool):
            raise TypeError("stream must be a boolean")
        if method not in (
            "value",
            "gradient",
            "jacobian",
            "hessian",
            "hvp",
            "jvp",
            "vjp",
            "third_product",
        ):
            raise ValueError("Unknown standalone batch method")
        if method not in {"hvp", "jvp", "third_product"} and direction is not None:
            raise ValueError("direction is only supported for hvp, jvp and third_product")
        if method != "third_product" and second_direction is not None:
            raise ValueError("second_direction is only supported for third_product")
        if method in {"hvp", "jvp", "third_product"} and direction is None:
            raise ValueError(f"{method} requires direction")
        if method != "vjp" and cotangent is not None:
            raise ValueError("cotangent is only supported for vjp")
        if method == "vjp" and cotangent is None:
            raise ValueError("vjp requires cotangent")
        if method == "value" and wrt is not None:
            raise ValueError("wrt is only supported for derivatives")
        threads = _integer(threads, "threads", 1, 2**31 - 1)
        options = _BatchOptions.validate(batch_workers, chunk_bytes, chunk_rows, threads)
        sig, rows = self._batch_rows(args, broadcast, batch_size)
        chain = _integer(chain, "chain", 1, 2**32 - 1)
        if sig.rng:
            if method != "value":
                raise ValueError("Stan RNG functions do not support derivatives")
            if seed is None:
                raise ValueError("Stan RNG batches require an explicit seed")
            seed = _integer(seed, "seed", 0, 2**32 - 1)
            if len(rows) and len(rows) - 1 > 2**32 - 1 - chain:
                raise ValueError("Standalone RNG chain range exceeds uint32")
        elif seed is not None or chain != 1:
            raise ValueError("seed and non-default chain are only supported for Stan RNG functions")
        if len(rows) and result_shape is not None:
            raise ValueError("result_shape is only supported for zero-row batches")
        if method == "value":
            if not len(rows):
                value = _empty_batch_result(sig.result, result_shape)[0]
                return iter(()) if stream else _result_array(value, copy)
            return _execute_batch(
                self._library,
                sig,
                rows,
                threads,
                options,
                copy=copy,
                stream=stream,
                seed=seed,
                chain=chain,
            )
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
            copy=copy,
            stream=stream,
            **({"second_direction": second_direction} if method == "third_product" else {}),
        )

    def iter_batch(self, *args, **kwargs):
        """Lazily yield FunctionBatchChunk(start, stop, result) in row order.

        Uses the same options as batch, but never allocates the full result.
        Earlier chunks and their print messages remain visible if a later
        chunk fails. Input columns are retained until iteration finishes.
        """
        yield from self.batch(*args, **kwargs, stream=True)

    def __call__(self, *args, seed=None, chain=1, threads=1, copy=True):
        _check_copy(copy)
        sig, values = self._resolve(args)
        if sig.rng and seed is None:
            raise ValueError("Stan RNG functions require an explicit seed")
        if not sig.rng and seed is not None:
            raise ValueError("seed is only supported for Stan RNG functions")
        seed = 0 if seed is None else _integer(seed, "seed", 0, 2**32 - 1)
        chain = _integer(chain, "chain", 1, 2**32 - 1)
        threads = _integer(threads, "threads", 1, 2**31 - 1)
        return self._library.evaluate(
            sig, values, seed, chain, threads, **({} if copy else {"copy": False})
        )


class StanFunctions(Mapping):
    """Read-only name-to-callable mapping with convenient attribute access."""

    def __init__(
        self,
        path,
        signatures,
        unsupported,
        build_info,
        gradient_compiler=None,
        *,
        source_files=None,
        stanc_options=(),
        build_options=None,
    ):
        self._source_files = None if source_files is None else dict(source_files)
        self._stanc_options = tuple(stanc_options)
        self._build_options = None if build_options is None else dict(build_options)
        self._gradient_compiler = gradient_compiler
        self._signatures = tuple(signatures)
        self._saved_variants = ()
        self.library_path = Path(path)
        self.build_info = dict(build_info)
        self.unsupported = dict(unsupported)
        library = _loaded_library(str(self.library_path.resolve()))
        groups = {}
        for sig in self._signatures:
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

    @property
    def prepared_derivatives(self):
        """Successfully loaded or compiled derivatives in this collection."""
        if self._gradient_compiler is None:
            return ()
        by_index = {sig.index: sig for sig in self._signatures}
        return tuple(
            {
                "name": by_index[i].name,
                "types": list(by_index[i].types),
                "method": method,
                "wrt": list(active),
            }
            for i, active, method in self._gradient_compiler.prepared()
        )

    def save(self, path):
        """Save frozen sources and derivative metadata to a portable ZIP.

        Native binaries remain in the local build cache, not the archive.
        Loading on a compatible prepared toolchain reuses that cache; a new
        machine or cleared cache requires rebuilding trusted Stan sources.
        """
        from . import _function_bundle

        if self._source_files is None or self._build_options is None:
            raise ValueError("Standalone functions have no frozen source snapshot")
        variants = {}
        for variant in (*self._saved_variants, *self.prepared_derivatives):
            key = (
                variant["name"],
                tuple(variant["types"]),
                variant["method"],
                tuple(variant["wrt"]),
            )
            variants[key] = variant
        return _function_bundle.write(
            path,
            self._source_files,
            self._stanc_options,
            self._build_options,
            [variants[k] for k in sorted(variants)],
        )

    @classmethod
    def load(
        cls,
        path,
        *,
        stan_home=None,
        build_jobs=None,
        build_profile=None,
        cpu_target=None,
        lto=None,
        warm=False,
    ):
        """Load a trusted source bundle, optionally preparing saved derivatives."""
        from . import _function_bundle
        from ._function_gradient import _active_arguments

        if not isinstance(warm, bool):
            raise TypeError("warm must be a boolean")
        metadata, files = _function_bundle.read(path)
        options = metadata["build_options"]
        functions = _compile_snapshot(
            files,
            stan_home=stan_home,
            stanc_options=metadata["stanc_options"],
            build_jobs=build_jobs,
            build_profile=options["build_profile"] if build_profile is None else build_profile,
            cpu_target=options["cpu_target"] if cpu_target is None else cpu_target,
            lto=options["lto"] if lto is None else lto,
        )
        variants = []
        # Validate all saved derivative signatures before warming any of them.
        for variant in metadata["derivatives"]:
            try:
                function = functions[variant["name"]].overload(*variant["types"])
                active = _active_arguments(
                    function._signatures[0], variant["wrt"], variant["method"]
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError("Function bundle derivative does not match its source") from exc
            variants.append((function, variant["method"], active))
        functions._saved_variants = tuple(metadata["derivatives"])
        if warm:
            for function, method, active in variants:
                function.prepare(method, wrt=active)
        return functions


load_functions = StanFunctions.load


def _compile_snapshot(
    files, *, stan_home, stanc_options, build_jobs, build_profile, cpu_target, lto
):
    root = _build._root_path(stan_home)
    _bundle._validate(files, None)
    stanc_options = tuple(stanc_options)
    build_profile, cpu_target, _ = _build._build_settings(build_profile, cpu_target, "first")
    lto = _build._lto_setting(lto)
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
    return StanFunctions(
        library,
        signatures,
        unsupported,
        native_info,
        gradient_compiler,
        source_files=files,
        stanc_options=stanc_options,
        build_options={"build_profile": build_profile, "cpu_target": cpu_target, "lto": lto},
    )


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
