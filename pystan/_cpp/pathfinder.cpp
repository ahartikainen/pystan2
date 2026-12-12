// GPL-3.0-only. Reusable single-path Pathfinder service.
#include "service_common.hpp"
#include "structured_history.hpp"
#include <stan/services/pathfinder/single.hpp>

int ps::pathfinder(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                   Logger& logger, Writer& init_writer, Writer& writer) {
  PathfinderDiagnostics diagnostics(o, model.num_params_r());
  const int code = stan::services::pathfinder::pathfinder_lbfgs_single(model, init, o.seed, o.chain,
      o.init_radius, o.history_size, o.init_alpha, o.tol_obj, o.tol_rel_obj, o.tol_grad,
      o.tol_rel_grad, o.tol_param, o.iterations, o.elbo_samples, o.samples, o.history != nullptr || o.trace != nullptr, 0,
      interrupt, logger, init_writer, writer, diagnostics, o.calculate_lp != 0);
  if (code == 0) {
    diagnostics.finish();
    if (o.trace_seen) *o.trace_seen = diagnostics.trace_records;
  }
  return code;
}

// The structured-writer fixture compiles only the service above against
// stand-ins, not the numerical search or PSIS implementation.
#ifndef PS_TEST_DIAGNOSTIC_ADAPTER_ONLY
#include "pathfinder_state.hpp"
std::unique_ptr<ps::AlgorithmState> ps::make_pathfinder(Model& model, const ps_options& o,
    const double* initial, size_t n, const uint8_t* bytes, size_t length) {
  // Bound memory before allocating native state or work matrices.
  const size_t max_elements = ps_state::max_bytes / 8 / 16;
  if (!n || n != model.num_params_r() || n > max_elements || o.history_size < 1 ||
      static_cast<size_t>(o.history_size) > max_elements / n || !o.chain ||
      o.elbo_samples < 1 || static_cast<size_t>(o.elbo_samples) > max_elements / n)
    throw std::invalid_argument("Invalid or oversized explicit Pathfinder state");
  const size_t rank = std::min(n, 2 * static_cast<size_t>(o.history_size));
  if (rank > max_elements / rank)
    throw std::invalid_argument("Explicit Pathfinder factors exceed state size bound");
  return std::make_unique<pathfinder_state::Pathfinder>(model, o, initial, n, bytes, length);
}

#include <stan/services/pathfinder/psis.hpp>
#include <boost/random/discrete_distribution.hpp>
void ps::pathfinder_resample(const double* ratios, size_t count, uint32_t seed,
                             uint64_t* indices, size_t draws, Logger& logger) {
  // Exclude zero-density proposals before smoothing, so they cannot acquire
  // nonzero probability from the tail fit. Reject undefined importance ratios.
  std::vector<size_t> valid;
  valid.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    if (std::isfinite(ratios[i])) valid.push_back(i);
    else if (ratios[i] != -std::numeric_limits<double>::infinity())
      throw std::domain_error("Nonfinite Pathfinder importance ratio");
  }
  if (valid.empty()) throw std::domain_error("All Pathfinder proposals have zero target density");
  Eigen::ArrayXd log_ratios(valid.size());
  for (size_t i = 0; i < valid.size(); ++i) log_ratios[i] = ratios[valid[i]];
  const size_t tail = static_cast<size_t>(std::min(0.2 * valid.size(), 3 * std::sqrt(valid.size())));
  Eigen::ArrayXd weights = stan::services::psis::psis_weights(log_ratios, tail, logger);
  if (!weights.allFinite() || (weights < 0).any() || !(weights.sum() > 0))
    throw std::runtime_error("Stan PSIS returned invalid weights");
  auto rng = stan::services::util::create_rng(seed, 1);
  boost::random::discrete_distribution<size_t, double> dist(weights.data(), weights.data()+weights.size());
  for (size_t i = 0; i < draws; ++i) indices[i] = valid[dist(rng)];
  std::sort(indices, indices+draws);
}

#endif  // PS_TEST_DIAGNOSTIC_ADAPTER_ONLY
