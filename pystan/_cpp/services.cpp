// GPL-3.0-only. Common, model-independent Stan services, compiled once.
#define PS_BUILD_PLUGIN
#include "abi.h"
#include <stan/model/model_header.hpp>
#include <stan/model/model_base.hpp>
#include <stan/io/json/json_data.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/services/sample/hmc_nuts_diag_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_diag_e.hpp>
#include <stan/services/sample/fixed_param.hpp>
#include <stan/services/optimize/lbfgs.hpp>
#include <algorithm>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// stanc3 emits this factory in a separate translation unit.
stan::model::model_base& new_model(stan::io::var_context&, unsigned int, std::ostream*);

namespace {
using Model = stan::model::model_base;
using Names = std::vector<std::string>;

void message(char* buf, size_t cap, const char* text) noexcept {
  if (!buf || cap == 0) return;
  const size_t n = std::min(cap - 1, std::strlen(text));
  std::memcpy(buf, text, n);
  buf[n] = '\0';
}

struct State {
  std::unique_ptr<Model> model;
  Names flat;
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
    if (names.size() != dims.size()) throw std::runtime_error("Invalid model metadata");
    std::ostringstream out;
    out << "P\t" << model->num_params_r() << '\n';
    for (size_t i = 0; i < names.size(); ++i) {
      out << "V\t" << names[i];
      for (auto d : dims[i]) out << '\t' << d;
      out << '\n';
    }
    for (const auto& name : flat) out << "C\t" << name << '\n';
    metadata = out.str();
  }
};

struct Log final : stan::callbacks::logger {
  std::string text;
  void append(const std::string& msg) {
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

struct Interrupt final : stan::callbacks::interrupt {
  ps_cancel_fn fn;
  void* arg;
  Interrupt(ps_cancel_fn f, void* a) : fn(f), arg(a) {}
  void operator()() override {
    if (fn && fn(arg)) throw std::runtime_error("Sampling cancelled");
  }
};

// Rows of a chain occupy a contiguous block within each column of the shared
// Fortran-order (draw, chain, column) NumPy array. No intermediate draws buffer.
struct ArrayWriter final : stan::callbacks::writer {
  double* dst;
  size_t rows, cols, stride, count = 0;
  Names expected;
  bool header = false;
  bool metric_line = false;
  std::string adaptation;
  ArrayWriter(double* p, size_t r, size_t c, size_t s, Names e)
      : dst(p), rows(r), cols(c), stride(s), expected(std::move(e)) {}
  void operator()(const Names& names) override {
    if (names != expected) throw std::runtime_error("Stan output schema changed");
    header = true;
  }
  void operator()(const std::vector<double>& values) override {
    if (!header || count >= rows || values.size() != cols)
      throw std::runtime_error("Stan output buffer size mismatch");
    for (size_t c = 0; c < cols; ++c) dst[c * stride + count] = values[c];
    ++count;
  }
  void operator()(const std::string& value) override {
    if (metric_line || value == "Adaptation terminated" ||
        value.rfind("Step size = ", 0) == 0 ||
        value == "Diagonal elements of inverse mass matrix:") {
      adaptation += value + '\n';
      metric_line = value == "Diagonal elements of inverse mass matrix:";
    }
  }
  bool is_valid() const noexcept override { return true; }
};

Names columns(const State& state, int algorithm) {
  Names result{"lp__", "accept_stat__"};
  if (algorithm == 0) {
    result.insert(result.end(), {"stepsize__", "treedepth__", "n_leapfrog__", "divergent__", "energy__"});
  } else if (algorithm == 2) {
    result = {"lp__", "converged__"};
  }
  result.insert(result.end(), state.flat.begin(), state.flat.end());
  return result;
}
}

extern "C" int ps_abi_version() noexcept { return PS_ABI_VERSION; }
extern "C" void* ps_create(const char* data, uint32_t seed, char* err, size_t cap) noexcept {
  try {
    stan::math::ChainableStack stack;
    return new State(data, seed);
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown model construction error"); }
  return nullptr;
}
extern "C" void ps_destroy(void* model) noexcept { delete static_cast<State*>(model); }
extern "C" const char* ps_metadata(void* model) noexcept {
  return static_cast<State*>(model)->metadata.c_str();
}
extern "C" const char* ps_adaptation(void* model) noexcept {
  return static_cast<State*>(model)->adaptation.c_str();
}
extern "C" int ps_run(void* ptr, const char* json, const ps_options* o,
                       double* out, size_t rows, size_t cols, size_t stride,
                       ps_cancel_fn cancel, void* cancel_arg, char* err, size_t cap) noexcept {
  try {
    stan::math::ChainableStack stack;
    auto& state = *static_cast<State*>(ptr);
    auto& model = *state.model;
    std::istringstream input(json);
    stan::json::json_data init(input);
    Interrupt interrupt(cancel, cancel_arg);
    Log logger;
    stan::callbacks::writer init_writer, diagnostic_writer;
    auto names = columns(state, o->algorithm);
    if (names.size() != cols || stride < rows || !out || !rows)
      throw std::runtime_error("Invalid output buffer dimensions");
    ArrayWriter writer(out, rows, cols, stride, std::move(names));
    int code;
    if (o->algorithm == 1) {
      code = stan::services::sample::fixed_param(model, init, o->seed, o->chain,
          o->init_radius, o->samples, o->thin, 0, interrupt, logger,
          init_writer, writer, diagnostic_writer);
    } else if (o->algorithm == 2) {
      code = stan::services::optimize::lbfgs<Model, false>(model, init, o->seed,
          o->chain, o->init_radius, 5, 0.001, 1e-12, 1e4, 1e-8, 1e7, 1e-8,
          o->samples, false, 0, interrupt, logger, init_writer, writer);
    } else if (o->algorithm == 0 && o->adapt) {
      code = stan::services::sample::hmc_nuts_diag_e_adapt(model, init, o->seed,
          o->chain, o->init_radius, o->warmup, o->samples, o->thin,
          o->save_warmup != 0, 0, o->stepsize, o->jitter, o->max_depth,
          o->delta, o->gamma, o->kappa, o->t0, o->init_buffer, o->term_buffer,
          o->window, interrupt, logger, init_writer, writer, diagnostic_writer);
    } else if (o->algorithm == 0) {
      code = stan::services::sample::hmc_nuts_diag_e(model, init, o->seed,
          o->chain, o->init_radius, o->warmup, o->samples, o->thin,
          o->save_warmup != 0, 0, o->stepsize, o->jitter, o->max_depth,
          interrupt, logger, init_writer, writer, diagnostic_writer);
    } else {
      throw std::runtime_error("Unsupported Stan algorithm");
    }
    message(err, cap, logger.text.c_str());
    if (code != 0) return code;
    state.adaptation = std::move(writer.adaptation);
    if (writer.count != rows) throw std::runtime_error("Unexpected number of saved draws");
    return 0;
  } catch (const std::exception& e) { message(err, cap, e.what()); }
  catch (...) { message(err, cap, "Unknown Stan service error"); }
  return -1;
}
