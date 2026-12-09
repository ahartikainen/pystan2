// GPL-3.0-only. Stan's two native ADVI algorithms.
#include "service_common.hpp"
#include "trace_hooks.hpp"
#include <stan/services/experimental/advi/meanfield.hpp>
#include <stan/services/experimental/advi/fullrank.hpp>

int ps::variational(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                    Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostics) {
  ps_trace::Scope scope(o);
  int code;
  if (o.algorithm == 6)
    code = stan::services::experimental::advi::fullrank(model, init, o.seed, o.chain,
        o.init_radius, o.grad_samples, o.elbo_samples, o.iterations, o.tol_rel_obj,
        o.eta, o.adapt != 0, o.adapt_iterations, o.eval_elbo, o.samples,
        interrupt, logger, init_writer, writer, diagnostics);
  else code = stan::services::experimental::advi::meanfield(model, init, o.seed, o.chain,
      o.init_radius, o.grad_samples, o.elbo_samples, o.iterations, o.tol_rel_obj,
      o.eta, o.adapt != 0, o.adapt_iterations, o.eval_elbo, o.samples,
      interrupt, logger, init_writer, writer, diagnostics);
  scope.finish();
  return code;
}

#include "variational_state.hpp"
std::unique_ptr<ps::AlgorithmState> ps::make_variational(Model& model, const ps_options& o,
    const double* initial, size_t n, const uint8_t* bytes, size_t length) {
  using namespace variational_state;
  if (!n || n != model.num_params_r() || n > std::numeric_limits<int>::max() ||
      o.grad_samples < 1 || o.grad_samples > std::numeric_limits<int>::max()/10 ||
      o.elbo_samples < 1 || o.eval_elbo < 1 || o.adapt_iterations < 1 ||
      o.adapt_iterations > std::numeric_limits<int>::max()/5 ||
      (o.adapt != 0 && o.adapt != 1) || !(o.eta > 0) || !std::isfinite(o.eta))
    throw std::invalid_argument("Invalid explicit ADVI settings");
  // Check before allocating any Eigen state, including all three families.
  const size_t max_elements = ps_state::max_bytes/8/8;
  if (n > max_elements || (o.algorithm == 6 && n > max_elements/n))
    throw std::invalid_argument("Explicit ADVI state exceeds checkpoint size bound");
  if (o.algorithm == 5) return std::make_unique<Variational<Meanfield>>(model, o, initial, n, bytes, length);
  if (o.algorithm == 6) return std::make_unique<Variational<Fullrank>>(model, o, initial, n, bytes, length);
  throw std::invalid_argument("Unknown ADVI family");
}
