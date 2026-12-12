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
#define PS_ABI_VERSION 22
// Optional per-chain profiling; owned by the caller for the duration of ps_run.
struct ps_profile {
  double construction_seconds, service_seconds, initialization_seconds, warmup_seconds,
         sampling_seconds, storage_seconds, forward_seconds, output_seconds;
  uint64_t forward_calls, output_calls;
};
struct ps_tuning {
  double stepsize;
  double* values;
  size_t length;
  int32_t has_step, has_metric;
};
// Accepted initial position from Stan's init writer, before any transition.
struct ps_initial {
  double* unconstrained;
  size_t unconstrained_size;
  double* constrained;
  size_t constrained_size;
  int32_t seen;
};
// Native numerical history. The caller owns the sink; no exceptions cross it.
using ps_history_fn = int (*)(void*, const double*, size_t);
struct ps_options {
  uint32_t seed, chain;
  int32_t warmup, samples, thin, save_warmup, algorithm, adapt, max_depth;
  double init_radius, stepsize, jitter, delta, gamma, kappa, t0;
  uint32_t init_buffer, term_buffer, window;
  int32_t jacobian, history_size, grad_samples, elbo_samples, iterations;
  int32_t adapt_iterations, eval_elbo, calculate_lp, threads_per_chain;
  double init_alpha, tol_obj, tol_rel_obj, tol_grad, tol_rel_grad, tol_param, eta;
  ps_profile* profile;
  int32_t save_transformed, save_generated;
  int32_t metric; // 0 diagonal, 1 unit, 2 dense
  const char* inverse_metric_json; // optional Stan metric context
  ps_tuning* tuning; // optional structured adaptation output
  ps_history_fn history; // optional method-specific numerical rows
  void* history_arg;
  int (*boundary)(void*); // optional cooperative in-process suspension
  void* boundary_arg;
  ps_initial* initial; // optional actual accepted initialization
  double int_time; // static HMC nominal integration time
  int32_t num_paths, path_draws; // multi-path Pathfinder; samples is output capacity
  int32_t psis_resample; // 0 raw proposals, 1 native PSIS
  ps_history_fn trace; // optional detailed algorithm trace, separate from history
  void* trace_arg;
  size_t trace_limit;
  size_t* trace_seen;
  int32_t trace_stride;
  int32_t trace_matrices; // Pathfinder: capture the native Taylor factors
  ps_history_fn eta_history; // ADVI adaptation candidates (at most seven rows)
  void* eta_history_arg;
};
// 0 = NUTS, 1 = fixed parameter, 2 = LBFGS, 3 = BFGS, 4 = Newton,
// 5 = meanfield, 6 = fullrank, 7 = Laplace, 8 = single-path Pathfinder,
// 9 = static HMC, 10 = multi-path Pathfinder (optional PSIS).
using ps_cancel_fn = int (*)(void*);
// kind 0: iteration started; kind 1: complete draw row published.
using ps_progress_fn = void (*)(void*, int, size_t);
// Stateful algorithms own no Python objects; the caller retains their model.
// A checkpoint is a versioned numerical payload, never a raw memory dump.
// For fixed-tuning static HMC, code 1 advertises leapfrog stepping and
// evaluations counts completed leapfrogs of the current unfinished transition.
// iteration and lp continue to describe the last completed transition.
struct ps_state_info {
  uint64_t iteration, evaluations;
  int32_t code;
  double lp;
};
// Optional ABI-22 scalar continuation inspection. All counters are exact
// integers; no positions, gradients, metrics or approximation matrices cross.
enum ps_cursor_flags : uint32_t {
  PS_CURSOR_SAMPLER = 1, PS_CURSOR_EVALUATION = 2, PS_CURSOR_READY = 4,
  PS_CURSOR_IN_FLIGHT = 8, PS_CURSOR_SEARCH = 16, PS_CURSOR_PENDING = 32,
  PS_CURSOR_ADAPTING = 64, PS_CURSOR_DEFERRED = 128
};
struct ps_cursor_info {
  uint64_t iteration, attempts, limit, probes;
  uint32_t flags;
  int32_t code;
};
extern "C" {
PS_EXPORT int ps_abi_version() noexcept;
PS_EXPORT void* ps_create(const char*, uint32_t, char*, size_t) noexcept;
PS_EXPORT void ps_destroy(void*) noexcept;
PS_EXPORT const char* ps_metadata(void*) noexcept;
PS_EXPORT const char* ps_adaptation(void*) noexcept;
// Persistent-model C ABI. Unconstrained vectors and gradients are float64.
// Hessian, when requested, is dense row-major. Caller owns every output buffer.
PS_EXPORT size_t ps_num_params(void*) noexcept;
PS_EXPORT size_t ps_num_constrained(void*, int, int) noexcept;
PS_EXPORT int ps_log_prob(void*, const double*, size_t, int, int, double*, char*, size_t) noexcept;
PS_EXPORT int ps_evaluate(void*, const double*, size_t, int, int, double*, double*,
                          double*, int, char*, size_t) noexcept;
// method 0: finite differences; 1: nested autodiff (second-order build).
PS_EXPORT int ps_derivative_order() noexcept;
PS_EXPORT int ps_hvp(void*, const double*, const double*, size_t, int, int,
                     int, double*, double*, char*, size_t) noexcept;
// Optional ABI-22 extension: contracted third derivative of a concrete model.
// Outputs are log density, gradient and D^3 log_density[u,v,.].
PS_EXPORT int ps_third_product(void*, const double*, const double*, const double*, size_t,
                               int, int, double*, double*, double*, char*, size_t) noexcept;
PS_EXPORT int ps_unconstrain(void*, const char*, double*, size_t, char*, size_t) noexcept;
PS_EXPORT int ps_unconstrain_array(void*, const double*, size_t, double*, size_t,
                                   char*, size_t) noexcept;
PS_EXPORT int ps_constrain(void*, const double*, size_t, uint32_t, uint32_t, int, int,
                           double*, size_t, char*, size_t) noexcept;
PS_EXPORT void* ps_state_create(void*, const ps_options*, const double*, size_t,
                                const uint8_t*, size_t, char*, size_t) noexcept;
PS_EXPORT void ps_state_destroy(void*) noexcept;
// Optional ABI-22 extension: explicit state thread capacity.
PS_EXPORT int32_t ps_state_threads(void*) noexcept;
PS_EXPORT int ps_state_step(void*, size_t, char*, size_t) noexcept;
// Optional ABI-22 extension: at most n Monte Carlo attempts of one ADVI update.
PS_EXPORT int ps_state_evaluate_steps(void*, size_t, ps_history_fn, void*, char*, size_t) noexcept;
// Optional ABI-22 extension: observe scalar events during a completed step block.
PS_EXPORT int ps_state_step_trace(void*, size_t, ps_history_fn, void*, char*, size_t) noexcept;
// mode: 0 leapfrog, 1 evaluation, 2 deferred step-size search. Each call
// executes bounded chunks in one native arena, never begins another update,
// and checks the cooperative stop/deadline between chunks. Zero seconds
// means a single chunk. The optional sink counts all emitted events.
PS_EXPORT int ps_state_cursor(void*, ps_cursor_info*, char*, size_t) noexcept;
PS_EXPORT int ps_state_batch(void*, int32_t, size_t, double, ps_cancel_fn, void*,
                             ps_history_fn, void*, uint64_t*, char*, size_t) noexcept;
PS_EXPORT int ps_state_inspect(void*, ps_state_info*, double*, double*, size_t,
                               char*, size_t) noexcept;
PS_EXPORT int ps_state_export(void*, uint8_t*, size_t, size_t*, char*, size_t) noexcept;
PS_EXPORT int ps_state_details(void*, double*, size_t, size_t*, char*, size_t) noexcept;
// ADVI and Pathfinder use the second argument as snapshot seed; NUTS/static HMC uses phase 0 (posterior)
// or 1 (warmup). The phase is checked before any transition is executed.
PS_EXPORT int ps_state_draw(void*, uint32_t, double*, size_t, size_t, size_t, char*, size_t) noexcept;
PS_EXPORT int ps_state_draw_trace(void*, uint32_t, double*, size_t, size_t, size_t,
                                  ps_history_fn, void*, char*, size_t) noexcept;
// Resample independent Pathfinder proposals using Stan's native PSIS weights.
PS_EXPORT int ps_pathfinder_resample(const double*, size_t, uint32_t, uint64_t*, size_t,
                                      char*, size_t, char*, size_t) noexcept;
PS_EXPORT int ps_run(void*, const char*, const ps_options*, double*, size_t,
                     size_t, size_t, const size_t*, ps_cancel_fn, void*, ps_progress_fn, void*, char*, size_t) noexcept;
}
