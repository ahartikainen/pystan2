// GPL-3.0-only. Internal C++ interface; these objects use the same Stan toolchain.
#pragma once
#include "abi.h"
#include <memory>
#include <stdexcept>
#include <vector>
#include <stan/model/model_header.hpp>
#include <stan/io/var_context.hpp>
#include <stan/callbacks/interrupt.hpp>
#include <stan/callbacks/logger.hpp>
#include <stan/callbacks/writer.hpp>

namespace ps {
using Model = stan::model::model_base;
using Context = stan::io::var_context;
using Interrupt = stan::callbacks::interrupt;
using Logger = stan::callbacks::logger;
using Writer = stan::callbacks::writer;

int nuts(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int nuts_unit(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int nuts_dense(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int static_hmc(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int pathfinder_multi(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&);
int fixed(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
// Shared interface for explicitly owned algorithms.
struct AlgorithmState {
  int32_t threads = 1;
  virtual ~AlgorithmState() = default;
  virtual void step(size_t n) = 0;
  virtual void inspect(ps_state_info&, double*, double*, size_t) const = 0;
  virtual std::vector<uint8_t> checkpoint() const = 0;
  virtual std::vector<double> details() const { return {}; }
  virtual void draw(uint32_t, double*, size_t, size_t, size_t) {
    throw std::runtime_error("This algorithm does not provide stateful draws");
  }
  virtual void evaluate(size_t) { throw std::runtime_error("This algorithm does not provide Monte Carlo continuation"); }
  virtual ps_cursor_info cursor() const {
    throw std::runtime_error("This algorithm does not provide a continuation cursor");
  }
};
std::unique_ptr<AlgorithmState> make_sampler_static(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_sampler_diag(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_sampler_unit(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_sampler_dense(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_optimizer(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_pathfinder(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
std::unique_ptr<AlgorithmState> make_variational(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t);
int optimize(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&);
int variational(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int laplace(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&);
void pathfinder_resample(const double*, size_t, uint32_t, uint64_t*, size_t, Logger&);
int pathfinder(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&);
}
