"""Optional OpenCL discovery and build configuration (no Python GPU dependency)."""

from __future__ import annotations

import ctypes as ct
import os
import platform
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path


@dataclass(frozen=True)
class OpenCLDevice:
    """Device IDs use Stan's CL_DEVICE_TYPE_ALL enumeration order."""

    platform_id: int
    device_id: int
    platform_name: str
    name: str
    vendor: str
    version: str
    driver_version: str
    device_type: int
    fp64: bool
    available: bool
    compiler_available: bool
    work_item_dimensions: int

    @property
    def ids(self):
        return self.platform_id, self.device_id

    @property
    def supported(self):
        version = re.match(r"OpenCL (\d+)\.(\d+)", self.version)
        return bool(
            version
            and tuple(map(int, version.groups())) >= (1, 2)
            and self.fp64
            and self.available
            and self.compiler_available
            and self.work_item_dimensions >= 3
        )


def _loader():
    system = platform.system()
    name = {
        "Windows": "OpenCL.dll",
        "Darwin": "/System/Library/Frameworks/OpenCL.framework/OpenCL",
        "Linux": "libOpenCL.so.1",
    }.get(system)
    if name is None:
        return None
    try:
        return ct.WinDLL(name) if system == "Windows" else ct.CDLL(name)
    except OSError:
        return None


class _API:
    def __init__(self, library):
        handle = ct.c_void_p
        uint = ct.c_uint32
        size = ct.c_size_t
        for name, result, args in (
            ("clGetPlatformIDs", ct.c_int32, [uint, ct.POINTER(handle), ct.POINTER(uint)]),
            (
                "clGetDeviceIDs",
                ct.c_int32,
                [handle, ct.c_uint64, uint, ct.POINTER(handle), ct.POINTER(uint)],
            ),
            ("clGetPlatformInfo", ct.c_int32, [handle, uint, size, handle, ct.POINTER(size)]),
            ("clGetDeviceInfo", ct.c_int32, [handle, uint, size, handle, ct.POINTER(size)]),
            (
                "clCreateContext",
                handle,
                [handle, uint, ct.POINTER(handle), handle, handle, ct.POINTER(ct.c_int32)],
            ),
            ("clReleaseContext", ct.c_int32, [handle]),
            ("clCreateCommandQueue", handle, [handle, handle, ct.c_uint64, ct.POINTER(ct.c_int32)]),
            ("clReleaseCommandQueue", ct.c_int32, [handle]),
        ):
            func = getattr(library, name)
            func.argtypes = args
            func.restype = result
            setattr(self, name, func)

    @staticmethod
    def check(code, name):
        if code:
            from ._build import BuildError

            raise BuildError(f"OpenCL {name} failed (error {code})")

    def handles(self, func, *args, empty_error):
        count = ct.c_uint32()
        code = func(*args, 0, None, ct.byref(count))
        if code == empty_error:
            return []
        self.check(code, func.__name__)
        if not count.value:
            return []
        handles = (ct.c_void_p * count.value)()
        self.check(func(*args, count.value, handles, None), func.__name__)
        return list(handles)

    def string(self, func, handle, prop):
        size = ct.c_size_t()
        self.check(func(handle, prop, 0, None, ct.byref(size)), func.__name__)
        buf = ct.create_string_buffer(size.value)
        self.check(func(handle, prop, size.value, buf, None), func.__name__)
        return buf.value.decode("utf-8", errors="replace")

    def number(self, handle, prop, dtype=ct.c_uint32, *, optional=False):
        value = dtype()
        code = self.clGetDeviceInfo(handle, prop, ct.sizeof(value), ct.byref(value), None)
        if optional and code == -30:  # CL_INVALID_VALUE on older devices
            return 0
        self.check(code, "clGetDeviceInfo")
        return value.value

    def devices(self):
        for p, ph in enumerate(self.handles(self.clGetPlatformIDs, empty_error=-1001)):
            platform_name = self.string(self.clGetPlatformInfo, ph, 0x0902)
            for d, dh in enumerate(
                self.handles(self.clGetDeviceIDs, ph, 0xFFFFFFFF, empty_error=-1)
            ):

                def text(prop, dh=dh):
                    return self.string(self.clGetDeviceInfo, dh, prop)

                yield (
                    OpenCLDevice(
                        p,
                        d,
                        platform_name,
                        text(0x102B),
                        text(0x102C),
                        text(0x102F),
                        text(0x102D),
                        self.number(dh, 0x1000, ct.c_uint64),
                        bool(self.number(dh, 0x1032, ct.c_uint64, optional=True)),
                        bool(self.number(dh, 0x1027)),
                        bool(self.number(dh, 0x1028)),
                        self.number(dh, 0x1003),
                    ),
                    dh,
                )

    def probe(self, handle):
        """Check context and queue creation before entering Stan's noexcept singleton."""
        err = ct.c_int32()
        devices = (ct.c_void_p * 1)(handle)
        context = self.clCreateContext(None, 1, devices, None, None, ct.byref(err))
        self.check(err.value, "clCreateContext")
        try:
            # Match Stan's choice of out-of-order queues when supported.
            flags = self.number(handle, 0x102A, ct.c_uint64) & 1
            queue = self.clCreateCommandQueue(context, handle, flags, ct.byref(err))
            self.check(err.value, "clCreateCommandQueue")
            self.clReleaseCommandQueue(queue)
        finally:
            self.clReleaseContext(context)


def opencl_devices():
    """List OpenCL devices, including unsuitable ones. Empty if no loader/platform."""
    loader = _loader()
    return tuple(device for device, _ in _API(loader).devices()) if loader is not None else ()


def device_ids(value):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(
            not isinstance(n, Integral) or isinstance(n, bool) or not 0 <= n < 2**31 for n in value
        )
    ):
        raise ValueError("opencl_device must be (platform_id, device_id), nonnegative integers")
    return tuple(map(int, value))


def settings(enabled, device=None):
    if not isinstance(enabled, bool):
        raise ValueError("opencl must be boolean")
    if not enabled:
        if device is not None:
            raise ValueError("opencl_device requires opencl=True")
        return None
    return device_ids((0, 0) if device is None else device)


def require_device(ids):
    from ._build import BuildError

    loader = _loader()
    if loader is not None:
        api = _API(loader)
        for device, handle in api.devices():
            if device.ids == ids:
                if not device.supported:
                    raise BuildError(
                        f"OpenCL device {ids} ({device.name}) requires OpenCL 1.2+, FP64, "
                        "a compiler and three-dimensional work groups"
                    )
                api.probe(handle)
                return device
    raise BuildError(f"OpenCL device {ids} unavailable; inspect pystan.opencl_devices()")


def compile_flags(root, ids, *, windows):
    """Use the OpenCL headers already pinned by Stan Math, not system headers."""
    p, d = device_ids(ids)
    headers = root / "math/lib/opencl_v2025.07.22"
    if not (headers / "CL/opencl.hpp").is_file():
        from ._build import BuildError

        raise BuildError("Pinned Stan Math OpenCL headers are missing")
    prefix = "/D" if windows else "-D"
    return (
        *(
            prefix + flag
            for flag in (
                "STAN_OPENCL",
                f"OPENCL_PLATFORM_ID={p}",
                f"OPENCL_DEVICE_ID={d}",
                "CL_HPP_TARGET_OPENCL_VERSION=120",
                "CL_HPP_MINIMUM_OPENCL_VERSION=120",
                "CL_HPP_ENABLE_EXCEPTIONS",
                "INTEGRATED_OPENCL=0",
            )
        ),
        ("/I" if windows else "-I") + str(headers),
    )


def windows_library():
    from ._build import BuildError

    value = os.environ.get("PYSTAN_OPENCL_LIBRARY")
    if not value and os.environ.get("CUDA_PATH"):
        value = str(Path(os.environ["CUDA_PATH"]) / "lib/x64/OpenCL.lib")
    path = Path(value).expanduser().resolve() if value else None
    if path is None or not path.is_file() or path.suffix.lower() != ".lib":
        raise BuildError("Set PYSTAN_OPENCL_LIBRARY to the OpenCL SDK import library (OpenCL.lib)")
    return path
