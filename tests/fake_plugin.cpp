#define PS_BUILD_PLUGIN
#include "abi.h"
#include <cstring>
#include <string>
extern "C" int ps_abi_version() noexcept { return PS_ABI_VERSION; }
extern "C" void* ps_create(const char*, uint32_t, char*, size_t) noexcept { return new int(0); }
extern "C" void ps_destroy(void* p) noexcept { delete static_cast<int*>(p); }
extern "C" const char* ps_metadata(void*) noexcept { return "P\t1\nV\tx\nC\tx\n"; }
extern "C" const char* ps_adaptation(void*) noexcept { return "Step size = 1\n"; }
extern "C" int ps_run(void*, const char*, const ps_options* o, double* out, size_t rows,
                      size_t cols, size_t stride, ps_cancel_fn cancel, void* arg,
                      char*, size_t) noexcept {
  if (cancel(arg)) return 1;
  for (size_t c = 0; c < cols; ++c)
    for (size_t r = 0; r < rows; ++r)
      out[c * stride + r] = 10000 * o->chain + 100 * c + r;
  return 0;
}
