// GPL-3.0-only. Common model lifecycle, output callbacks and dispatch.
#include "service_common.hpp"
#include "arena_owned.hpp"
#include "state_trace.hpp"
#include "sampling_model.hpp"
#include "variational_history.hpp"
#include <stan/io/json/json_data.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/model/log_prob_grad.hpp>
#include <stan/model/log_prob_propto.hpp>
#ifdef STAN_MODEL_FVAR_VAR
#include <stan/math/mix.hpp>
#endif
#include <stan/services/util/create_rng.hpp>
#include <tbb/task_arena.h>
#include <cmath>
#include <mutex>
#include <chrono>
#include <limits>
#include <algorithm>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

// stanc3 emits this factory in a separate translation unit.
stan::model::model_base& new_model(stan::io::var_context&, unsigned int, std::ostream*);

#ifdef PS_MODEL_THIRD
// Implemented in the generated model translation unit, not in model_base.
void ps_model_third(stan::model::model_base&, const Eigen::VectorXd&, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, bool, bool, double&, double*, double*);
#endif

namespace {
using Model = stan::model::model_base;
using Names = std::vector<std::string>;
using Clock = std::chrono::steady_clock;
#ifdef STAN_OPENCL
// Stan Math's kernel cache and mutable kernel arguments belong to this plugin.
// Serialize model construction, execution and destruction until concurrent
// OpenCL use is independently validated.
std::mutex opencl_mutex;
#define PS_OPENCL_GUARD std::lock_guard<std::mutex> opencl_guard(opencl_mutex)
#else
#define PS_OPENCL_GUARD ((void)0)
#endif

template <class F> auto serial_model_call(F&& f) {
#ifdef STAN_OPENCL
  PS_OPENCL_GUARD;
  tbb::task_arena arena(1);
  return arena.execute(std::forward<F>(f));
#else
  return f();
#endif
}
double seconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

void message(char* buf, size_t cap, const char* text) noexcept {
  if (!buf || cap == 0) return;
  const size_t n = std::min(cap - 1, std::strlen(text));
  std::memcpy(buf, text, n);
  buf[n] = '\0';
}

struct State {
  std::unique_ptr<Model> model;
  Names flat, parameters, with_tp, with_gq;
  std::string metadata;
  std::string adaptation;
  State(const char* json, uint32_t seed) {
    std::istringstream input(json);
    stan::json::json_data data(input);
    std::ostringstream messages;
    model.reset(&new_model(data, seed, &messages));
    Names names;
    std::vector<std::vector<size_t>> dims;
    model->get_param_names(names, true, true);
    model->get_dims(dims, true, true);
    model->constrained_param_names(flat, true, true);
    model->constrained_param_names(parameters, false, false);
    model->constrained_param_names(with_tp, true, false);
    model->constrained_param_names(with_gq, false, true);
    if (names.size() != dims.size()) throw std::runtime_error("Invalid model metadata");
    std::ostringstream out;
    out << "P\t" << model->num_params_r() << '\n';
    for (size_t i = 0; i < names.size(); ++i) {
      out << "V\t" << names[i];
      for (auto d : dims[i]) out << '\t' << d;
      out << '\n';
    }
    for (const auto& name : flat) out << "C\t" << name << '\n';
    Names parameter_names, unconstrained_names;
    std::vector<std::vector<size_t>> parameter_dims;
    model->get_param_names(parameter_names, false, false);
    model->get_dims(parameter_dims, false, false);
    model->unconstrained_param_names(unconstrained_names, false, false);
    for (size_t i = 0; i < parameter_names.size(); ++i) {
      out << "A\t" << parameter_names[i];
      for (auto d : parameter_dims[i]) out << '\t' << d;
      out << '\n';
    }
    for (const auto& name : parameters) out << "B\t" << name << '\n';
    for (const auto& name : unconstrained_names) out << "U\t" << name << '\n';
    Names tp_names, gq_names;
    model->get_param_names(tp_names, true, false);
    model->get_param_names(gq_names, false, true);
    for (const auto& name : tp_names) out << "T\t" << name << '\n';
    for (const auto& name : gq_names) out << "G\t" << name << '\n';
    metadata = out.str();
  }
};

struct Log final : stan::callbacks::logger {
  std::string text;
  std::mutex guard;
  void append(const std::string& msg) {
    std::lock_guard<std::mutex> lock(guard);
    if (text.size() < 60000) text += msg.substr(0, 60000 - text.size()) + '\n';
  }
  void info(const std::string& s) override { append(s); }
  void info(const std::stringstream& s) override { append(s.str()); }
  void warn(const std::string& s) override { append(s); }
  void warn(const std::stringstream& s) override { append(s.str()); }
  void error(const std::string& s) override { append(s); }
  void error(const std::stringstream& s) override { append(s.str()); }
  void fatal(const std::string& s) override { append(s); }
  void fatal(const std::stringstream& s) override { append(s.str()); }
};

// Copy only the position accepted by Stan. Do not initialize a second RNG
// stream or use the first saved transition as a substitute for this state.
struct InitWriter final : stan::callbacks::writer {
  ps_initial* target;
  explicit InitWriter(ps_initial* t) : target(t) {}
  void operator()(const std::vector<double>& values) override {
    if (!target) return;
    if (values.size() != target->unconstrained_size)
      throw std::runtime_error("Unexpected initial parameter size");
    if (!values.empty()) std::copy(values.begin(), values.end(), target->unconstrained);
    target->seen = 1;
  }
  bool is_valid() const noexcept override { return target != nullptr; }
};

struct Interrupt final : stan::callbacks::interrupt {
  ps_cancel_fn fn;
  void* arg;
  ps_progress_fn progress;
  void* progress_arg;
  size_t started = 0;
  std::mutex multi_guard;
  bool concurrent;
  ps_cancel_fn boundary;
  void* boundary_arg;
  ps_profile* profile;
  size_t warmup;
  Clock::time_point begin{}, first{}, sampling{};
  Interrupt(ps_cancel_fn f, void* a, ps_progress_fn p, void* pa, const ps_options& o)
      : fn(f), arg(a), progress(p), progress_arg(pa), concurrent(o.algorithm == 10), boundary((o.algorithm <= 4 || o.algorithm == 9) ? o.boundary : nullptr),
        boundary_arg(o.boundary_arg), profile(o.profile), warmup(o.warmup) {
    if (profile) begin = Clock::now();
  }
  void finish() {
    if (!profile) return;
    auto end = Clock::now();
    // Phase boundaries come from Stan's iteration-start callback, not saved rows.
    if (!started) { profile->initialization_seconds = seconds(begin, end); return; }
    profile->initialization_seconds = seconds(begin, first);
    profile->warmup_seconds = seconds(first, started > warmup ? sampling : end);
    profile->sampling_seconds = started > warmup ? seconds(sampling, end) : 0.0;
  }
  void operator()() override {
    ps::check_cancel(fn, arg);
    std::unique_lock<std::mutex> lock(multi_guard, std::defer_lock);
    if (concurrent) lock.lock();
    ps::check_cancel(boundary, boundary_arg);
    if (progress || profile) {
      ++started;
      if (profile && (started == 1 || started == warmup + 1)) {
        auto now = Clock::now();
        if (started == 1) first = now;
        if (started == warmup + 1) sampling = now;
      }
      if (progress) progress(progress_arg, 0, started);
    }
  }
};

// Rows of a chain occupy a contiguous block within each column of the shared
// Fortran-order (draw, chain, column) NumPy array. No intermediate draws buffer.
struct ArrayWriter final : stan::callbacks::writer {
  double* dst;
  size_t rows, cols, stride, count = 0;
  Names expected;
  const size_t* selected;
  ps_progress_fn progress;
  void* progress_arg;
  ps_profile* profile;
  bool header = false;
  ps_history_fn history = nullptr;
  void* history_arg = nullptr;
  ps_cancel_fn cancel = nullptr;
  void* cancel_arg = nullptr;
  size_t metric_lines = 0, dimension;
  std::string adaptation;
  ArrayWriter(double* p, size_t r, size_t c, size_t s, Names e, const size_t* sel, ps_progress_fn f, void* a, ps_profile* timing, size_t dim)
      : dst(p), rows(r), cols(c), stride(s), expected(std::move(e)), selected(sel), progress(f), progress_arg(a), profile(timing), dimension(dim) {}
  void operator()(const Names& names) override {
    if (names != expected) throw std::runtime_error("Stan output schema changed");
    header = true;
  }
  void append(const double* values, size_t n) {
    ps::check_cancel(cancel, cancel_arg);
    if (!header || (!history && count >= rows) || n != expected.size())
      throw std::runtime_error("Stan output buffer size mismatch");
    if (history && history(history_arg, values, n))
      throw std::runtime_error("Optimizer history sink rejected a row");
    const size_t row = history ? 0 : count;
    auto start = profile ? Clock::now() : Clock::time_point{};
    for (size_t c = 0; c < cols; ++c) dst[c * stride + row] = values[selected ? selected[c] : c];
    if (profile) profile->storage_seconds += seconds(start, Clock::now());
    ++count;
    // The single optimum slot can change until the service returns. Never
    // publish it as an immutable saved draw while collecting history.
    if (progress && !history) progress(progress_arg, 1, count);
  }
  void operator()(const std::vector<double>& values) override { append(values.data(), values.size()); }
  void operator()(const Eigen::VectorXd& values) override { append(values.data(), values.size()); }
  void operator()(const Eigen::RowVectorXd& values) override { append(values.data(), values.size()); }
  void operator()(const Eigen::MatrixXd& values) override {
    if (static_cast<size_t>(values.rows()) != expected.size())
      throw std::runtime_error("Stan matrix writer has wrong number of parameters");
    for (Eigen::Index i = 0; i < values.cols(); ++i)
      append(values.col(i).data(), expected.size());
  }
  void operator()(const std::string& value) override {
    if (metric_lines) {
      adaptation += value + '\n';
      --metric_lines;
    } else if (value == "Adaptation terminated" || value.rfind("Step size = ", 0) == 0 ||
               value == "No free parameters for unit metric") {
      adaptation += value + '\n';
    } else if (value == "Diagonal elements of inverse mass matrix:" || value == "Elements of inverse mass matrix:") {
      adaptation += value + '\n';
      metric_lines = value == "Elements of inverse mass matrix:" ? dimension : 1;
    }
  }
  bool is_valid() const noexcept override { return true; }
};

Names columns(const State& state, const ps_options& options) {
  const int algorithm = options.algorithm;
  Names result{"lp__", "accept_stat__"};
  if (algorithm == 0) {
    result.insert(result.end(), {"stepsize__", "treedepth__", "n_leapfrog__", "divergent__", "energy__"});
  } else if (algorithm == 9) {
    result.insert(result.end(), {"stepsize__", "int_time__", "energy__"});
  } else if (algorithm >= 2 && algorithm <= 4) {
    result = {"lp__", "converged__"};
  } else if (algorithm == 5 || algorithm == 6) {
    result = {"lp__", "log_p__", "log_g__"};
  } else if (algorithm == 7) {
    result = {"log_p__", "log_q__"};
  } else if (algorithm == 8 || algorithm == 10) {
    result = {"lp_approx__", "lp__", "path__"};
  }
  const auto& flat = algorithm > 1 && algorithm != 9 ? state.flat
      : options.save_transformed ? (options.save_generated ? state.flat : state.with_tp)
      : options.save_generated ? state.with_gq : state.parameters;
  result.insert(result.end(), flat.begin(), flat.end());
  return result;
}
}

extern "C" int ps_abi_version() noexcept { return PS_ABI_VERSION; }
extern "C" void* ps_create(const char* data, uint32_t seed, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      return new State(data, seed);
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown model construction error"); }
  return nullptr;
}
extern "C" void ps_destroy(void* model) noexcept {
  PS_OPENCL_GUARD;
  delete static_cast<State*>(model);
}
extern "C" const char* ps_metadata(void* model) noexcept {
  return static_cast<State*>(model)->metadata.c_str();
}
extern "C" const char* ps_adaptation(void* model) noexcept {
  return static_cast<State*>(model)->adaptation.c_str();
}
extern "C" int ps_run(void* ptr, const char* json, const ps_options* o,
                       double* out, size_t rows, size_t cols, size_t stride,
                       const size_t* selected, ps_cancel_fn cancel, void* cancel_arg, ps_progress_fn progress,
                       void* progress_arg, char* err, size_t cap) noexcept {
  try {
    PS_OPENCL_GUARD;
    if (o->threads_per_chain < 1) throw std::invalid_argument("Invalid thread count");
#ifdef STAN_OPENCL
    if (o->threads_per_chain != 1 || o->algorithm == 10)
      throw std::invalid_argument("OpenCL requires serial model execution");
#endif
    // Do not call init_threadpool_tbb: its static process-wide control is
    // initialized once. Each independent Stan chain gets its own arena.
    tbb::task_arena arena(o->threads_per_chain);
    return arena.execute([&]() -> int {
      stan::math::ChainableStack stack;
      auto& state = *static_cast<State*>(ptr);
      auto& model = *state.model;
      std::istringstream input(json);
      stan::json::json_data init(input);
      Interrupt interrupt(cancel, cancel_arg, progress, progress_arg, *o);
      Log logger;
      InitWriter init_writer(o->initial);
      stan::callbacks::writer diagnostic_writer;
      auto names = columns(state, *o);
      ps::SamplingModel adapter(model, *o);
      Model& sampling_model = (o->profile || !o->save_transformed || !o->save_generated)
                                 ? static_cast<Model&>(adapter) : model;
      if ((!selected && names.size() != cols) || cols > names.size() || stride < rows || !out || !rows)
        throw std::runtime_error("Invalid output buffer dimensions");
      if (selected) {
        for (size_t i = 0; i < cols; ++i)
          if (selected[i] >= names.size() || (i && selected[i] <= selected[i-1]))
            throw std::invalid_argument("Output column indices must be unique, ordered and in range");
      }
      ArrayWriter writer(out, rows, cols, stride, std::move(names), selected, progress, progress_arg, o->profile, model.num_params_r());
      const bool optimizer_history = o->history && o->algorithm >= 2 && o->algorithm <= 4;
      if (optimizer_history) {
        if (rows != 1 || selected) throw std::invalid_argument("Invalid optimizer history output");
        writer.history = o->history;
        writer.history_arg = o->history_arg;
      }
      ps::VariationalHistory vi_history(*o, cancel, cancel_arg);
      int code;
      if (o->algorithm == 1) {
        code = ps::fixed(sampling_model, init, *o, interrupt, logger, init_writer, writer,
                         diagnostic_writer);
      } else if (o->algorithm >= 2 && o->algorithm <= 4) {
        code = ps::optimize(model, init, *o, interrupt, logger, init_writer, writer);
      } else if (o->algorithm == 5 || o->algorithm == 6) {
        // Also poll at each center/draw row, without pretending these are
        // stochastic gradient iterations or changing ADVI numerical work.
        writer.cancel = cancel;
        writer.cancel_arg = cancel_arg;
        ps::check_cancel(cancel, cancel_arg);
        code = ps::variational(model, init, *o, interrupt, logger, init_writer, writer, vi_history);
      } else if (o->algorithm == 7) {
        code = ps::laplace(model, init, *o, interrupt, logger, writer);
      } else if (o->algorithm == 8) {
        code = ps::pathfinder(model, init, *o, interrupt, logger, init_writer, writer);
      } else if (o->algorithm == 9) {
        code = ps::static_hmc(sampling_model, init, *o, interrupt, logger, init_writer, writer, diagnostic_writer);
      } else if (o->algorithm == 10) {
        // Upstream serializes writes to the final parameter writer. Cancellation
        // must also work during constrained output after path optimization.
        writer.cancel = cancel;
        writer.cancel_arg = cancel_arg;
        code = ps::pathfinder_multi(model, init, *o, interrupt, logger, writer);
      } else if (o->algorithm == 0) {
        switch (o->metric) {
          case 0: code = ps::nuts(sampling_model, init, *o, interrupt, logger, init_writer, writer, diagnostic_writer); break;
          case 1: code = ps::nuts_unit(sampling_model, init, *o, interrupt, logger, init_writer, writer, diagnostic_writer); break;
          case 2: code = ps::nuts_dense(sampling_model, init, *o, interrupt, logger, init_writer, writer, diagnostic_writer); break;
          default: throw std::invalid_argument("Invalid NUTS metric");
        }
      } else {
        throw std::runtime_error("Unsupported Stan algorithm");
      }
      message(err, cap, logger.text.c_str());
      if (code != 0) return code;
      interrupt.finish();
      state.adaptation = std::move(writer.adaptation);
      if (optimizer_history) {
        if (!writer.count) throw std::runtime_error("Missing optimizer history and final point");
        if (progress) progress(progress_arg, 1, 1);
      } else if (writer.count != rows) {
        if (o->algorithm == 10 && !o->psis_resample)
          throw std::runtime_error("Incomplete raw Pathfinder proposals; at least one path failed. Recover published rows from the batch journal.");
        throw std::runtime_error("Unexpected number of saved draws");
      }
      if (o->initial && o->initial->seen) {
        // Transform only declared parameters after the service has finished;
        // use an independent RNG and never touch the service's RNG state.
        auto& initial = *o->initial;
        if (initial.constrained_size != state.parameters.size())
          throw std::runtime_error("Unexpected constrained initialization size");
        Eigen::VectorXd theta(initial.unconstrained_size), values(initial.constrained_size);
        if (initial.unconstrained_size)
          std::copy(initial.unconstrained, initial.unconstrained + initial.unconstrained_size, theta.data());
        auto rng = stan::services::util::create_rng(o->seed, o->chain);
        model.write_array(rng, theta, values, false, false, nullptr);
        if (static_cast<size_t>(values.size()) != initial.constrained_size)
          throw std::runtime_error("Wrong constrained initialization size");
        if (initial.constrained_size)
          std::copy(values.data(), values.data() + initial.constrained_size, initial.constrained);
      }
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown Stan service error"); }
  return -1;
}

// Persistent data-bound model operations. No Python objects or allocations cross the ABI.
extern "C" size_t ps_num_params(void* ptr) noexcept {
  return static_cast<State*>(ptr)->model->num_params_r();
}
extern "C" size_t ps_num_constrained(void* ptr, int tp, int gq) noexcept {
  const auto& s = *static_cast<State*>(ptr);
  return tp ? (gq ? s.flat.size() : s.with_tp.size())
            : (gq ? s.with_gq.size() : s.parameters.size());
}
namespace {
template<bool Propto, bool Jacobian>
double gradient(Model& m, Eigen::VectorXd& x, Eigen::VectorXd& g) {
  return stan::model::log_prob_grad<Propto, Jacobian>(m, x, g, nullptr);
}
double gradient(Model& m, Eigen::VectorXd& x, Eigen::VectorXd& g, bool propto, bool jacobian) {
  if (propto) return jacobian ? gradient<true,true>(m,x,g) : gradient<true,false>(m,x,g);
  return jacobian ? gradient<false,true>(m,x,g) : gradient<false,false>(m,x,g);
}
// Forward-only density, preserving the proportional-density semantics.
double density(Model& m, Eigen::VectorXd& theta, bool propto, bool jacobian) {
  if (propto) return jacobian ? stan::model::log_prob_propto<true>(m, theta, nullptr)
                              : stan::model::log_prob_propto<false>(m, theta, nullptr);
  return jacobian ? m.log_prob<false, true>(theta, nullptr)
                  : m.log_prob<false, false>(theta, nullptr);
}
#ifdef STAN_MODEL_FVAR_VAR
// Mixed forward-over-reverse AD: seed a tangent and reverse its derivative.
// This uses only the model_base fvar<var> virtual methods, so all shared
// objects and the generated model must use the same STAN_MODEL_FVAR_VAR flag.
void exact_hvp(Model& m, const Eigen::VectorXd& theta, const Eigen::VectorXd& v,
               bool propto, bool jacobian, double& lp, Eigen::VectorXd& hv) {
  using AD = stan::math::fvar<stan::math::var>;
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<AD, Eigen::Dynamic, 1> ad(theta.size());
  for (Eigen::Index i = 0; i < theta.size(); ++i)
    ad(i) = AD(stan::math::var(theta(i)), stan::math::var(v(i)));
  AD result = propto ? (jacobian ? m.log_prob<true, true>(ad, nullptr)
                                  : m.log_prob<true, false>(ad, nullptr))
                     : (jacobian ? m.log_prob<false, true>(ad, nullptr)
                                  : m.log_prob<false, false>(ad, nullptr));
  lp = result.val_.val();
  stan::math::grad(result.d_.vi_);
  hv.resize(theta.size());
  for (Eigen::Index i = 0; i < theta.size(); ++i) hv(i) = ad(i).val_.adj();
}
#endif

}
extern "C" int ps_log_prob(void* ptr, const double* x, size_t n, int propto, int jacobian,
                           double* lp, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r() || !lp || (n && !x))
        throw std::invalid_argument("Invalid unconstrained parameter buffer");
      Eigen::VectorXd theta = Eigen::Map<const Eigen::VectorXd>(x, n);
      // Dropping constants with doubles drops parameter-dependent terms too.
      // Stan's helper uses var in the proportional case, without a reverse sweep.
      *lp = density(m, theta, propto, jacobian);
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown model density error"); }
  return -1;
}
extern "C" int ps_evaluate(void* ptr, const double* x, size_t n, int propto, int jacobian,
                           double* lp, double* grad, double* hess, int method, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r() || !lp || (n && (!x || !grad)))
        throw std::invalid_argument("Invalid unconstrained parameter buffer");
      Eigen::VectorXd theta = Eigen::Map<const Eigen::VectorXd>(x, n), g(n);
      *lp = gradient(m, theta, g, propto, jacobian);
      if (n) std::copy(g.data(), g.data() + n, grad);
      if (hess && method == 1) {
  #ifdef STAN_MODEL_FVAR_VAR
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(n), hv(n);
        double ignored;
        for (size_t i = 0; i < n; ++i) {
          direction(i) = 1;
          exact_hvp(m, theta, direction, propto, jacobian, ignored, hv);
          direction(i) = 0;
          for (size_t j = 0; j < n; ++j) hess[j*n+i] = hv(j);
        }
  #else
        throw std::invalid_argument("Recompile with derivatives=second for autodiff Hessians");
  #endif
      } else if (hess && method == 0) {
        // Same broadly applicable approach as BridgeStan's default: finite
        // differences of reverse-mode gradients, not nested autodiff.
        Eigen::VectorXd plus(n), minus(n);
        for (size_t i = 0; i < n; ++i) {
          double original = theta(i);
          double step = std::cbrt(std::numeric_limits<double>::epsilon()) * std::max(1.0, std::abs(original));
          theta(i) = original + step;
          gradient(m, theta, plus, propto, jacobian);
          theta(i) = original - step;
          gradient(m, theta, minus, propto, jacobian);
          theta(i) = original;
          for (size_t j = 0; j < n; ++j) hess[j*n+i] = (plus(j)-minus(j))/(2*step);
        }
        for (size_t i = 0; i < n; ++i) for (size_t j = i+1; j < n; ++j)
          hess[i*n+j] = hess[j*n+i] = 0.5*(hess[i*n+j]+hess[j*n+i]);
      } else if (hess) {
        throw std::invalid_argument("Unknown Hessian method");
      }
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown model evaluation error"); }
  return -1;
}
extern "C" int ps_derivative_order() noexcept {
#if defined(PS_MODEL_THIRD)
  return 3;
#elif defined(STAN_MODEL_FVAR_VAR)
  return 2;
#else
  return 1;
#endif
}
extern "C" int ps_hvp(void* ptr, const double* x, const double* v, size_t n,
                       int propto, int jacobian, int method, double* lp,
                       double* hvp, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r() || !lp || (n && (!x || !v || !hvp)))
        throw std::invalid_argument("Invalid HVP buffers");
      Eigen::VectorXd theta = Eigen::Map<const Eigen::VectorXd>(x, n);
      Eigen::VectorXd direction = Eigen::Map<const Eigen::VectorXd>(v, n), hv(n);
      if (!theta.allFinite() || !direction.allFinite())
        throw std::invalid_argument("HVP inputs must be finite");
      if (method == 1 && ps_derivative_order() < 2)
        throw std::invalid_argument("Recompile with derivatives=second for autodiff HVPs");
      if (method != 0 && method != 1) throw std::invalid_argument("Unknown HVP method");
      if (n == 0 || direction.isZero(0)) {
        *lp = density(m, theta, propto, jacobian);
        hv.setZero();
      } else if (method == 1) {
  #ifdef STAN_MODEL_FVAR_VAR
        exact_hvp(m, theta, direction, propto, jacobian, *lp, hv);
  #endif
      } else {
        *lp = density(m, theta, propto, jacobian);
        double scale = direction.cwiseAbs().maxCoeff();
        direction /= scale;
        const double step = std::cbrt(std::numeric_limits<double>::epsilon()) *
                            std::max(1.0, theta.cwiseAbs().maxCoeff());
        Eigen::VectorXd xp = theta + step*direction, xm = theta - step*direction;
        Eigen::VectorXd plus(n), minus(n);
        gradient(m, xp, plus, propto, jacobian);
        gradient(m, xm, minus, propto, jacobian);
        hv = ((plus-minus)/(2*step))*scale;
      }
      if (n) std::copy(hv.data(), hv.data()+n, hvp);
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown HVP error"); }
  return -1;
}
extern "C" int ps_third_product(void* ptr, const double* x, const double* u,
                                  const double* v, size_t n, int propto, int jacobian,
                                  double* lp, double* grad, double* product,
                                  char* err, size_t cap) noexcept {
  try {
    if (ps_derivative_order() < 3)
      throw std::invalid_argument("Recompile with derivatives=third for third-order autodiff");
#ifdef PS_MODEL_THIRD
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r() || !lp || (n && (!x || !u || !v || !grad || !product)))
        throw std::invalid_argument("Invalid third-product buffers");
      Eigen::VectorXd theta = Eigen::Map<const Eigen::VectorXd>(x, n);
      Eigen::VectorXd a = Eigen::Map<const Eigen::VectorXd>(u, n);
      Eigen::VectorXd b = Eigen::Map<const Eigen::VectorXd>(v, n);
      if (!theta.allFinite() || !a.allFinite() || !b.allFinite())
        throw std::invalid_argument("Third-product inputs must be finite");
      if (n == 0) *lp = density(m, theta, propto, jacobian);
      else ps_model_third(m, theta, a, b, propto, jacobian, *lp, grad, product);
      return 0;
    });
#else
    return -1;
#endif
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown third-product error"); }
  return -1;
}
extern "C" int ps_unconstrain(void* ptr, const char* json, double* out, size_t n,
                              char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r()) throw std::invalid_argument("Wrong unconstrained output size");
      std::istringstream input(json);
      stan::json::json_data data(input);
      Eigen::VectorXd theta(n);
      m.transform_inits(data, theta, nullptr);
      if (static_cast<size_t>(theta.size()) != n) throw std::runtime_error("Wrong transformed size");
      if (n) std::copy(theta.data(), theta.data()+n, out);
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown unconstraining error"); }
  return -1;
}
extern "C" int ps_unconstrain_array(void* ptr, const double* x, size_t n, double* out,
                                    size_t d, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != ps_num_constrained(ptr, 0, 0) || d != m.num_params_r())
        throw std::invalid_argument("Wrong constrained/unconstrained parameter size");
      Eigen::VectorXd constrained = Eigen::Map<const Eigen::VectorXd>(x, n), theta(d);
      m.unconstrain_array(constrained, theta, nullptr);
      if (static_cast<size_t>(theta.size()) != d) throw std::runtime_error("Wrong transformed size");
      if (d) std::copy(theta.data(), theta.data()+d, out);
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown unconstraining error"); }
  return -1;
}
extern "C" int ps_constrain(void* ptr, const double* x, size_t n, uint32_t seed, uint32_t chain,
                            int tp, int gq, double* out, size_t cols, char* err, size_t cap) noexcept {
  try {
    return serial_model_call([&]() {
      stan::math::ChainableStack stack;
      auto& m = *static_cast<State*>(ptr)->model;
      if (n != m.num_params_r() || cols != ps_num_constrained(ptr, tp, gq))
        throw std::invalid_argument("Wrong constrained/unconstrained parameter size");
      Eigen::VectorXd theta = Eigen::Map<const Eigen::VectorXd>(x, n), values(cols);
      auto rng = stan::services::util::create_rng(seed, chain);
      m.write_array(rng, theta, values, tp != 0, gq != 0, nullptr);
      if (static_cast<size_t>(values.size()) != cols) throw std::runtime_error("Wrong constrained size");
      if (cols) std::copy(values.data(), values.data()+cols, out);
      return 0;
    });
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown constraining error"); }
  return -1;
}

// Unlike ps_run, each invocation advances an explicitly owned algorithm.
// The bridge serializes calls and retains the data-bound model for its lifetime.
extern "C" void* ps_state_create(void* ptr, const ps_options* o,
    const double* x, size_t n, const uint8_t* bytes, size_t length,
    char* err, size_t cap) noexcept {
  try {
#ifdef STAN_OPENCL
    throw std::invalid_argument("OpenCL explicit-state inference is not yet supported");
#endif
    if (!ptr || !o || (bytes && x) || (!bytes && (!x || length)) ||
        (bytes && (!length || length > (size_t(1) << 30))))
      throw std::invalid_argument("Invalid algorithm state creation arguments");
    // ABI-22 bridges predating explicit threading pass zero.
    if (o->threads_per_chain < 0) throw std::invalid_argument("Invalid thread count");
    const int threads = std::max(1, o->threads_per_chain);
    tbb::task_arena arena(threads);
    auto state = ps::make_owned_in_arena<ps::AlgorithmState>(arena, [&]() -> std::unique_ptr<ps::AlgorithmState> {
      stan::math::ChainableStack stack;
      auto& model = *static_cast<State*>(ptr)->model;
      if (o->algorithm == 9)
        return ps::make_sampler_static(model, *o, x, n, bytes, length);
      if (o->algorithm == 0) {
        if (o->metric == 0) return ps::make_sampler_diag(model, *o, x, n, bytes, length);
        if (o->metric == 1) return ps::make_sampler_unit(model, *o, x, n, bytes, length);
        if (o->metric == 2) return ps::make_sampler_dense(model, *o, x, n, bytes, length);
        throw std::invalid_argument("Invalid explicit NUTS metric");
      }
      if (o->algorithm == 8)
        return ps::make_pathfinder(model, *o, x, n, bytes, length);
      if (o->algorithm == 5 || o->algorithm == 6)
        return ps::make_variational(model, *o, x, n, bytes, length);
      return ps::make_optimizer(model, *o, x, n, bytes, length);
    });
    state->threads = threads;
    return state.release();
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native state creation error"); }
  return nullptr;
}
extern "C" void ps_state_destroy(void* ptr) noexcept {
  delete static_cast<ps::AlgorithmState*>(ptr);
}
extern "C" int32_t ps_state_threads(void* ptr) noexcept {
  return ptr ? static_cast<ps::AlgorithmState*>(ptr)->threads : 0;
}
extern "C" int ps_state_step(void* ptr, size_t n, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !n) throw std::invalid_argument("Invalid step request");
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      static_cast<ps::AlgorithmState*>(ptr)->step(n);
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native state step error"); }
  return -1;
}
extern "C" int ps_state_step_trace(void* ptr, size_t n, ps_history_fn sink, void* arg,
    char* err, size_t cap) noexcept {
  try {
    if (!ptr || !n || !sink) throw std::invalid_argument("Invalid traced step request");
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      // Set TLS inside the arena, where the actual algorithm executes.
      ps_state_trace::Scope scope(sink, arg);
      static_cast<ps::AlgorithmState*>(ptr)->step(n);
      scope.finish();
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native traced step error"); }
  return -1;
}
extern "C" int ps_state_evaluate_steps(void* ptr, size_t n, ps_history_fn sink, void* arg,
    char* err, size_t cap) noexcept {
  try {
    if (!ptr || !n || n > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("Invalid Monte Carlo step request");
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      ps_state_trace::Scope scope(sink, arg);
      static_cast<ps::AlgorithmState*>(ptr)->evaluate(n);
      scope.finish();
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native Monte Carlo step error"); }
  return -1;
}
extern "C" int ps_state_cursor(void* ptr, ps_cursor_info* info, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !info) throw std::invalid_argument("Invalid continuation cursor request");
    *info = static_cast<ps::AlgorithmState*>(ptr)->cursor();
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native cursor error"); }
  return -1;
}
extern "C" int ps_state_batch(void* ptr, int32_t mode, size_t n, double interval,
    ps_cancel_fn stop, void* stop_arg, ps_history_fn sink, void* arg,
    uint64_t* blocks, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !blocks || !n || n > static_cast<size_t>((std::numeric_limits<int>::max)()) ||
        mode < 0 || mode > 2 || !std::isfinite(interval) || interval < 0)
      throw std::invalid_argument("Invalid native continuation batch request");
    *blocks = 0;
    auto& state = *static_cast<ps::AlgorithmState*>(ptr);
    auto cursor = state.cursor();
    if (mode == 1) {
      if (!(cursor.flags & PS_CURSOR_EVALUATION) || cursor.code)
        throw std::invalid_argument("Evaluation batch requires an active evaluation session");
    } else {
      if (!(cursor.flags & PS_CURSOR_SAMPLER))
        throw std::invalid_argument("Sampler batch requires a sampler session");
      if (mode == 0) {
        if ((cursor.flags & PS_CURSOR_PENDING) && (cursor.flags & PS_CURSOR_SEARCH))
          throw std::invalid_argument("Complete the pending step-size search first");
        if (cursor.flags & PS_CURSOR_READY) return 0;
      } else {
        if (!(cursor.flags & PS_CURSOR_DEFERRED) || !(cursor.flags & PS_CURSOR_ADAPTING) ||
            !(cursor.flags & (PS_CURSOR_SEARCH | PS_CURSOR_READY)))
          throw std::invalid_argument("No deferred step-size search or ready warmup trajectory");
        if ((cursor.flags & PS_CURSOR_PENDING) && !(cursor.flags & PS_CURSOR_SEARCH)) return 0;
      }
    }
    const auto iteration = cursor.iteration;
    const auto started = Clock::now();
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      // Each chunk uses a fresh trace context, exactly as the individual ABI
      // calls do; the caller owns one bounded sink across the whole batch.
      do {
        ps_state_trace::Scope scope(sink, arg);
        if (mode == 0) state.step(n);
        else state.evaluate(n);
        scope.finish();
        ++*blocks;
        auto next = state.cursor();
        if (mode != 1 && next.iteration != iteration)
          throw std::runtime_error("Native sampler batch published a draw");
        if (mode == 0 && (next.attempts <= cursor.attempts || next.attempts-cursor.attempts > n ||
            (next.attempts-cursor.attempts != n && !(next.flags & PS_CURSOR_READY))))
          throw std::runtime_error("Incomplete native leapfrog batch");
        cursor = next;
        if ((mode == 0 && (cursor.flags & PS_CURSOR_READY)) ||
            (mode == 1 && !(cursor.flags & PS_CURSOR_IN_FLIGHT)) ||
            (mode == 2 && !(cursor.flags & PS_CURSOR_SEARCH))) break;
        // Always execute the first chunk so every unfinished chain/path
        // participates in a synchronized round, even if a stop races dispatch.
      } while (*blocks < static_cast<uint64_t>((std::numeric_limits<int>::max)()) &&
               !(stop && stop(stop_arg)) && seconds(started, Clock::now()) < interval);
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native continuation batch error"); }
  return -1;
}
extern "C" int ps_state_inspect(void* ptr, ps_state_info* info, double* x, double* g,
    size_t n, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !info) throw std::invalid_argument("Invalid state inspection request");
    static_cast<ps::AlgorithmState*>(ptr)->inspect(*info, x, g, n);
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native state inspection error"); }
  return -1;
}
extern "C" int ps_state_export(void* ptr, uint8_t* out, size_t length, size_t* needed,
    char* err, size_t cap) noexcept {
  try {
    if (!ptr || !needed || (!out && length)) throw std::invalid_argument("Invalid checkpoint request");
    auto bytes = static_cast<ps::AlgorithmState*>(ptr)->checkpoint();
    *needed = bytes.size();
    if (out) {
      if (length != bytes.size()) throw std::invalid_argument("Checkpoint buffer size mismatch");
      std::copy(bytes.begin(), bytes.end(), out);
    }
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native checkpoint error"); }
  return -1;
}

extern "C" int ps_state_details(void* ptr, double* out, size_t length, size_t* needed,
    char* err, size_t cap) noexcept {
  try {
    if (!ptr || !needed || (!out && length)) throw std::invalid_argument("Invalid state details request");
    auto values = static_cast<ps::AlgorithmState*>(ptr)->details();
    *needed = values.size();
    if (out) {
      if (length != values.size()) throw std::invalid_argument("State details size mismatch");
      std::copy(values.begin(), values.end(), out);
    }
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native state details error"); }
  return -1;
}
extern "C" int ps_pathfinder_resample(const double* ratios, size_t count, uint32_t seed,
    uint64_t* indices, size_t draws, char* logs, size_t log_cap, char* err, size_t cap) noexcept {
  try {
    if (!ratios || !indices || !count || !draws || count > std::numeric_limits<int>::max())
      throw std::invalid_argument("Invalid Pathfinder resampling size");
    Log logger;
    tbb::task_arena arena(1);
    arena.execute([&]() { ps::pathfinder_resample(ratios, count, seed, indices, draws, logger); });
    message(logs, log_cap, logger.text.c_str());
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native Pathfinder resampling error"); }
  return -1;
}
extern "C" int ps_state_draw(void* ptr, uint32_t seed, double* out, size_t rows, size_t cols,
    size_t stride, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !out || !rows || !cols || stride < rows ||
        (cols-1) > ((std::numeric_limits<size_t>::max)()-rows)/stride)
      throw std::invalid_argument("Invalid state draw request");
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      static_cast<ps::AlgorithmState*>(ptr)->draw(seed, out, rows, cols, stride);
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native state draw error"); }
  return -1;
}

extern "C" int ps_state_draw_trace(void* ptr, uint32_t phase, double* out, size_t rows,
    size_t cols, size_t stride, ps_history_fn sink, void* arg, char* err, size_t cap) noexcept {
  try {
    if (!ptr || !sink || !out || !rows || !cols || stride < rows ||
        (cols-1) > ((std::numeric_limits<size_t>::max)()-rows)/stride)
      throw std::invalid_argument("Invalid traced state draw request");
    tbb::task_arena arena(static_cast<ps::AlgorithmState*>(ptr)->threads);
    arena.execute([&]() {
      stan::math::ChainableStack stack;
      ps_state_trace::Scope scope(sink, arg);
      static_cast<ps::AlgorithmState*>(ptr)->draw(phase, out, rows, cols, stride);
      scope.finish();
    });
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown native traced draw error"); }
  return -1;
}
