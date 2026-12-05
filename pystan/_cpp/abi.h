// GPL-3.0-only. Private versioned C ABI between the Python and Stan toolchains.
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(PS_BUILD_PLUGIN) && defined(_WIN32)
#define PS_EXPORT __declspec(dllexport)
#elif defined(PS_BUILD_PLUGIN)
#define PS_EXPORT __attribute__((visibility("default")))
#else
#define PS_EXPORT
#endif

// No C++ ownership, STL objects, exceptions, or Python objects cross this ABI.
#define PS_ABI_VERSION 1
struct ps_options {
  uint32_t seed, chain;
  int32_t warmup, samples, thin, save_warmup, algorithm, adapt, max_depth;
  double init_radius, stepsize, jitter, delta, gamma, kappa, t0;
  uint32_t init_buffer, term_buffer, window;
};
// algorithm: 0 = diagonal NUTS; 1 = fixed parameter; 2 = LBFGS.
using ps_cancel_fn = int (*)(void*);
extern "C" {
PS_EXPORT int ps_abi_version() noexcept;
PS_EXPORT void* ps_create(const char*, uint32_t, char*, size_t) noexcept;
PS_EXPORT void ps_destroy(void*) noexcept;
PS_EXPORT const char* ps_metadata(void*) noexcept;
PS_EXPORT const char* ps_adaptation(void*) noexcept;
PS_EXPORT int ps_run(void*, const char*, const ps_options*, double*, size_t,
                     size_t, size_t, ps_cancel_fn, void*, char*, size_t) noexcept;
}
