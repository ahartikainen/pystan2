"""Experimental scalar external functions using native C calling conventions.

A loaded model library has one immutable callback table. We retain all owners
for the process lifetime, just as the native bridge keeps model DLLs resident.
No Python interpreter callbacks are needed for Numba cfunc or Rust exports.
"""

from __future__ import annotations

import ctypes
import hashlib
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass

_C_DOUBLE = ctypes.c_double
_REGISTRY = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class ExternalFunction:
    """Native scalar value and derivatives, all with signature double(double).

    Parameters
    ----------
    value, gradient : native callable
        Numba ``@cfunc`` objects or typed ctypes exports from a native library.
    hessian : native callable, optional
        Second derivative, required for a second-order model build.

    Notes
    -----
    The caller must supply mathematically consistent derivatives and pure,
    thread-safe native functions. Do not pass Python ctypes callbacks, code
    which can unwind across the C ABI, or functions with a different signature.
    """

    value: object
    gradient: object
    hessian: object = None

    def pointers(self, derivatives):
        addresses = []
        for index, fn in enumerate((self.value, self.gradient, self.hessian)):
            if fn is None and index == 2 and derivatives == "first":
                addresses.append(0)
                continue
            if fn is None and index == 2:
                raise ValueError("Second-order external functions require a hessian callback")
            cfn = getattr(fn, "ctypes", fn)
            if not isinstance(cfn, ctypes._CFuncPtr):
                raise TypeError("External functions must be Numba cfunc or native ctypes exports")
            if tuple(cfn.argtypes or ()) != (_C_DOUBLE,) or cfn.restype is not _C_DOUBLE:
                raise TypeError("External function signature must be double(double)")
            address = ctypes.cast(cfn, ctypes.c_void_p).value
            if not address:
                raise ValueError("External function pointer is null")
            addresses.append(address)
        return tuple(addresses)


def validate(functions, derivatives):
    if functions is None:
        return {}, ()
    if not isinstance(functions, Mapping):
        raise TypeError("external_functions must map Stan names to ExternalFunction objects")
    entries = dict(functions)
    if entries and derivatives == "third":
        raise ValueError("External callbacks do not yet support third-order autodiff")
    if any(
        not isinstance(n, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n) for n in entries
    ):
        raise ValueError("External function names must be Stan identifiers")
    addresses = []
    for name in sorted(entries):
        function = entries[name]
        if not isinstance(function, ExternalFunction):
            raise TypeError("External functions must be ExternalFunction objects")
        addresses.extend(function.pointers(derivatives))
    return entries, tuple(addresses)


def header(names, key=""):
    """Generate C++ scalar wrappers and a one-time registration function."""
    names = sorted(names)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    prefix = r"""#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <ostream>
// The Stan umbrella header is included by the generated model before this file.
namespace pystan_model_namespace {
namespace ps_external_detail {
using Scalar = double (*)(double);
inline std::array<std::uintptr_t, PS_TABLE_SIZE> slots{};
inline std::atomic<bool> ready{false};
inline std::mutex guard;
inline double call(std::size_t i, double x) {
  if (!ready.load(std::memory_order_acquire) || !slots[i])
    throw std::runtime_error("External scalar function is not registered");
  return reinterpret_cast<Scalar>(slots[i])(x);
}
inline stan::math::var reverse(std::size_t i, const stan::math::var& x) {
  double value = call(i, x.val()), gradient = call(i+1, x.val());
  auto arg = x;
  return stan::math::make_callback_var(value, [arg, gradient](auto& vi) mutable {
    arg.adj() += vi.adj() * gradient;
  });
}
#ifdef STAN_MODEL_FVAR_VAR
inline stan::math::fvar<stan::math::var> mixed(
    std::size_t i, const stan::math::fvar<stan::math::var>& x) {
  auto val = x.val_;
  double gradient = call(i+1, val.val()), hessian = call(i+2, val.val());
  auto g = stan::math::make_callback_var(gradient, [val, hessian](auto& vi) mutable {
    val.adj() += vi.adj() * hessian;
  });
  return {reverse(i, val), g * x.d_};
}
#endif
}
""".replace("PS_TABLE_SIZE", str(3 * len(names)))
    wrappers = []
    for i, name in enumerate(names):
        wrappers.append(f"""template <typename T>
inline auto {name}(const T& x, std::ostream*) {{
  using S = std::decay_t<T>;
  if constexpr (std::is_arithmetic_v<S>)
    return ps_external_detail::call({3 * i}, static_cast<double>(x));
  else if constexpr (std::is_same_v<S, stan::math::var>)
    return ps_external_detail::reverse({3 * i}, x);
#ifdef STAN_MODEL_FVAR_VAR
  else if constexpr (std::is_same_v<S, stan::math::fvar<stan::math::var>>)
    return ps_external_detail::mixed({3 * i}, x);
#endif
  else
    static_assert(std::is_arithmetic_v<S>, "Unsupported external function scalar type");
}}
""")
    register = r"""}
#ifdef _WIN32
#define PS_EXT_EXPORT __declspec(dllexport)
#else
#define PS_EXT_EXPORT __attribute__((visibility("default")))
#endif
extern "C" PS_EXT_EXPORT int ps_register_scalar_functions(
    const std::uintptr_t* pointers, std::size_t count) noexcept {
  using namespace pystan_model_namespace::ps_external_detail;
  try {
    if (!pointers || count != slots.size()) return -1;
    std::lock_guard<std::mutex> lock(guard);
    if (ready.load(std::memory_order_acquire)) {
      for (std::size_t i = 0; i < count; ++i)
        if (pointers[i] != slots[i]) return -2;
      return 0;
    }
    for (std::size_t i = 0; i < count; i += 3) {
      if (!pointers[i] || !pointers[i+1]) return -1;
#ifdef STAN_MODEL_FVAR_VAR
      if (!pointers[i+2]) return -1;
#endif
    }
    for (std::size_t i = 0; i < count; ++i) slots[i] = pointers[i];
    ready.store(true, std::memory_order_release);
    return 0;
  } catch (...) { return -1; }
}
#undef PS_EXT_EXPORT
"""
    return f"// External cache namespace: {digest}\n" + prefix + "".join(wrappers) + register


def register(path, functions, addresses):
    """Register a validated table and keep callback owners resident."""
    if not functions:
        return
    key = str(path.resolve())
    with _LOCK:
        previous = _REGISTRY.get(key)
        if previous is not None:
            if previous[0] != addresses:
                raise ValueError(
                    "This library already has different callbacks; use a different external_key"
                )
            return
        library = ctypes.CDLL(key)
        func = library.ps_register_scalar_functions
        func.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
        func.restype = ctypes.c_int
        table = (ctypes.c_size_t * len(addresses))(*addresses)
        code = func(table, len(addresses))
        if code:
            raise RuntimeError(f"Native external function registration failed ({code})")
        _REGISTRY[key] = (addresses, functions, library)
