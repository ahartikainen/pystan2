#define PS_BUILD_PLUGIN
#include "abi.h"
#include <cstring>
#include <cstdio>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <limits>
extern "C" int ps_abi_version() noexcept { return PS_ABI_VERSION; }
extern "C" void* ps_create(const char*, uint32_t, char*, size_t) noexcept { return new int(0); }
extern "C" void ps_destroy(void* p) noexcept { delete static_cast<int*>(p); }
extern "C" const char* ps_metadata(void*) noexcept { return "P\t1\nV\tx\nC\tx\nA\tx\nB\tx\nU\tx\nT\tx\nG\tx\n"; }
extern "C" const char* ps_adaptation(void*) noexcept { return "Step size = 1\n"; }
extern "C" int ps_run(void*, const char*, const ps_options* o, double* out, size_t rows,
                      size_t cols, size_t stride, const size_t* selected, ps_cancel_fn cancel, void* arg,
                      ps_progress_fn progress, void* progress_arg, char* err, size_t cap) noexcept {
  auto boundary = [&]() {
    if (o->boundary && o->boundary(o->boundary_arg)) {
      std::snprintf(err, cap, "Sampling cancelled");
      return true;
    }
    return false;
  };
  if (o->history) {
    if (o->algorithm >= 2 && o->algorithm <= 4) {
      std::vector<double> history_row(cols);
      // Synthetic initialization and one or two steps, ending in the exact
      // point written by this fixture below. No claims about Stan inference.
      const size_t n = o->samples > 1 ? 3 : 2;
      for (size_t r = 0; r < n; ++r) {
        if (r && boundary()) return 1;
        for (size_t c = 0; c < cols; ++c)
          history_row[c] = 10000 * o->chain + 100 * c - static_cast<double>(n-1-r);
        if (o->history(o->history_arg, history_row.data(), cols)) return 1;
        if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(125));
      }
    } else if (o->algorithm == 5 || o->algorithm == 6) {
      for (int64_t iter = o->eval_elbo; iter <= o->iterations && iter <= 2LL*o->eval_elbo; iter += o->eval_elbo) {
        double row[] = {static_cast<double>(iter), 0.001234567890123 * iter, -1.234567890123 / iter};
        if (o->history(o->history_arg, row, 3)) return 1;
        if (boundary()) return 1;
        if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(125));
      }
    } else if (o->algorithm == 7) {
      double row[] = {-1.25, 2.0, -0.5, -4.0};
      if (o->history(o->history_arg, row, 4)) return 1;
    } else if (o->algorithm == 10) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (int iter = 0; iter < 2; ++iter) {
        for (int path = o->num_paths; path >= 1; --path) {
          double row[] = {static_cast<double>(iter), 1, 1, 1, 0.125, 1, 2.0, -0.5, 1.0, 0.25, static_cast<double>(path)};
          if (!iter) for (int j = 1; j < 6; ++j) row[j] = nan;
          if (o->history(o->history_arg, row, 11)) return 1;
        }
      }
    } else if (o->algorithm == 8) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      double initial[] = {0, nan, nan, nan, nan, nan, 2.0, -0.5, nan, nan};
      double step[] = {1, 1, 1, 1, 0.125, 1, 2.0, -0.5, 1.0, 0.25};
      if (o->history(o->history_arg, initial, 10) || o->history(o->history_arg, step, 10)) return 1;
    }
  }
  if (o->initial) {
    for (size_t j = 0; j < o->initial->unconstrained_size; ++j)
      o->initial->unconstrained[j] = -static_cast<double>(o->chain);
    for (size_t j = 0; j < o->initial->constrained_size; ++j)
      o->initial->constrained[j] = -static_cast<double>(o->chain);
    o->initial->seen = 1;
  }
  if (o->tuning) {
    o->tuning->stepsize = 0.125;
    o->tuning->has_step = 1;
    for (size_t j = 0; j < o->tuning->length; ++j) o->tuning->values[j] = 1.0;
    o->tuning->has_metric = 1;
  }
  for (size_t r = 0; r < rows; ++r) {
    if (cancel(arg)) {
      std::snprintf(err, cap, "Sampling cancelled");
      return 1;
    }
    if ((o->algorithm <= 1 || o->algorithm == 9) && boundary()) return 1;
    if (progress) progress(progress_arg, 0, r+1);
    for (size_t c = 0; c < cols; ++c)
      out[c * stride + r] = 10000 * o->chain + 100 * (selected ? selected[c] : c) + r;
    if (o->algorithm == 10 && !selected) {
      out[2 * stride + r] = 1 + r % o->num_paths;
      if (!o->calculate_lp && r / o->num_paths >= static_cast<size_t>(o->elbo_samples))
        out[stride + r] = std::numeric_limits<double>::quiet_NaN();
      // Deliberately corrupt one path ID to test rejection of incomplete allocations.
      if (o->seed == 992 && !o->psis_resample) out[2 * stride + r] = 1;
    }
    if (o->algorithm == 9 && !selected) out[3 * stride + r] = o->int_time;
    if (progress) progress(progress_arg, 1, r+1);
    if (o->seed == 991) std::this_thread::sleep_for(std::chrono::milliseconds(35));
  }
  return 0;
}

extern "C" size_t ps_num_params(void*) noexcept { return 1; }
extern "C" size_t ps_num_constrained(void*, int, int) noexcept { return 1; }
extern "C" int ps_log_prob(void*, const double* x, size_t, int, int, double* lp,
                          char*, size_t) noexcept { *lp = -0.5*x[0]*x[0]; return 0; }
extern "C" int ps_evaluate(void*, const double* x, size_t, int, int, double* lp, double* g,
                          double* h, int, char*, size_t) noexcept {
  *lp = -0.5*x[0]*x[0]; g[0] = -x[0]; if(h) h[0] = -1; return 0;
}
extern "C" int ps_unconstrain(void*, const char*, double* x, size_t, char*, size_t) noexcept { x[0] = 2.; return 0; }
extern "C" int ps_unconstrain_array(void*, const double* x, size_t, double* y, size_t, char*, size_t) noexcept { y[0]=x[0]; return 0; }
extern "C" int ps_constrain(void*, const double* x, size_t, uint32_t, uint32_t, int, int,
                           double* y, size_t, char*, size_t) noexcept { y[0]=x[0]; return 0; }

extern "C" int ps_derivative_order() noexcept { return 1; }
extern "C" int ps_hvp(void*, const double* x, const double* v, size_t, int, int,
                       int, double* lp, double* hv, char*, size_t) noexcept {
  *lp = -0.5*x[0]*x[0]; hv[0] = -v[0]; return 0;
}
