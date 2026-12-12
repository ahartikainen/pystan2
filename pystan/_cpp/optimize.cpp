// GPL-3.0-only. Reusable optimization service instantiations.
#include "service_common.hpp"
#include "trace_hooks.hpp"
#include <stan/services/optimize/lbfgs.hpp>
#include <stan/services/optimize/bfgs.hpp>
#include <stan/services/optimize/newton.hpp>

namespace {
template<bool Jacobian>
int run(ps::Model& model, ps::Context& init, const ps_options& o, ps::Interrupt& interrupt,
        ps::Logger& logger, ps::Writer& init_writer, ps::Writer& writer) {
  if (o.algorithm == 4)
    return stan::services::optimize::newton<ps::Model, Jacobian>(model, init, o.seed,
        o.chain, o.init_radius, o.samples, o.history != nullptr, interrupt, logger, init_writer, writer);
  if (o.algorithm == 3)
    return stan::services::optimize::bfgs<ps::Model, Jacobian>(model, init, o.seed,
        o.chain, o.init_radius, o.init_alpha, o.tol_obj, o.tol_rel_obj, o.tol_grad,
        o.tol_rel_grad, o.tol_param, o.samples, o.history != nullptr, 0, interrupt, logger, init_writer, writer);
  return stan::services::optimize::lbfgs<ps::Model, Jacobian>(model, init, o.seed,
      o.chain, o.init_radius, o.history_size, o.init_alpha, o.tol_obj, o.tol_rel_obj,
      o.tol_grad, o.tol_rel_grad, o.tol_param, o.samples, o.history != nullptr, 0, interrupt, logger,
      init_writer, writer);
}
}
int ps::optimize(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                 Logger& logger, Writer& init_writer, Writer& writer) {
  ps_trace::Scope scope(o);
  const int code = o.jacobian ? run<true>(model, init, o, interrupt, logger, init_writer, writer)
                    : run<false>(model, init, o, interrupt, logger, init_writer, writer);
  scope.finish();
  return code;
}

#include "optimizer_state.hpp"
#include "newton_state.hpp"
std::unique_ptr<ps::AlgorithmState> ps::make_optimizer(Model& model, const ps_options& o,
    const double* initial, size_t n, const uint8_t* bytes, size_t length) {
  using namespace optimizer_state;
  if (o.algorithm == 4) {
    if (!n || n > ps_state::max_bytes/32) throw std::invalid_argument("Unsupported Newton state dimension");
    if (o.jacobian) return std::make_unique<NewtonState<true>>(model, o, initial, n, bytes, length);
    return std::make_unique<NewtonState<false>>(model, o, initial, n, bytes, length);
  }
  if (o.history_size < 1 || (o.algorithm != 2 && o.algorithm != 3))
    throw std::invalid_argument("Explicit state supports L-BFGS, BFGS and Newton");
  if (o.algorithm == 2) {
    if (o.jacobian) return std::make_unique<Optimizer<Limited, true>>(model, o, initial, n, bytes, length);
    return std::make_unique<Optimizer<Limited, false>>(model, o, initial, n, bytes, length);
  }
  if (o.jacobian) return std::make_unique<Optimizer<Dense, true>>(model, o, initial, n, bytes, length);
  return std::make_unique<Optimizer<Dense, false>>(model, o, initial, n, bytes, length);
}
