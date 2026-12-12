// GPL-3.0-only. Static HMC uses Stan's native sampler and transition driver.
#include "service_common.hpp"
#include "sampling_tuning.hpp"
#include <stan/mcmc/hmc/static/diag_e_static_hmc.hpp>
#include <stan/mcmc/hmc/static/dense_e_static_hmc.hpp>
#include <stan/mcmc/hmc/static/unit_e_static_hmc.hpp>
#include <stan/mcmc/hmc/static/adapt_diag_e_static_hmc.hpp>
#include <stan/mcmc/hmc/static/adapt_dense_e_static_hmc.hpp>
#include <stan/mcmc/hmc/static/adapt_unit_e_static_hmc.hpp>
#include <stan/services/util/create_rng.hpp>
#include <stan/services/util/initialize.hpp>
#include <stan/services/util/inv_metric.hpp>
#include <stan/services/util/run_sampler.hpp>
#include <stan/services/util/run_adaptive_sampler.hpp>
#include <stan/services/error_codes.hpp>
#include <cmath>
#include <limits>

namespace {
using namespace ps;
namespace util = stan::services::util;

// Stan's public static HMC services discard the structured metric record.
// Use their underlying native driver so tuning is preserved at full precision.
template <int Metric, bool Adapt, class Sampler>
int run_static(Model& model, Context& init, const ps_options& o,
               Interrupt& interrupt, Logger& logger, Writer& init_writer,
               Writer& writer, Writer& diagnostic_writer) {
  auto rng = util::create_rng(o.seed, o.chain);
  std::vector<double> position;
  try {
    position = util::initialize(model, init, rng, o.init_radius, true, logger, init_writer);
  } catch (const std::exception& e) {
    logger.error(e.what());
    return stan::services::error_codes::CONFIG;
  }
  Sampler sampler(model, rng);
  try {
    if constexpr (Metric == 0) {
      auto metric = initial_metric(o, [&] { return util::create_unit_e_diag_inv_metric(model.num_params_r()); });
      auto inverse = util::read_diag_inv_metric(*metric, model.num_params_r(), logger);
      util::validate_diag_inv_metric(inverse, logger);
      sampler.set_metric(inverse);
    } else if constexpr (Metric == 2) {
      auto metric = initial_metric(o, [&] { return util::create_unit_e_dense_inv_metric(model.num_params_r()); });
      auto inverse = util::read_dense_inv_metric(*metric, model.num_params_r(), logger);
      util::validate_dense_inv_metric(inverse, logger);
      sampler.set_metric(inverse);
    } else {
      if (o.inverse_metric_json) throw std::invalid_argument("Unit metric cannot be customized");
    }
    if (!(std::isfinite(o.int_time) && o.int_time > 0 && std::isfinite(o.stepsize)
          && o.stepsize > 0 && o.int_time / o.stepsize < std::numeric_limits<int>::max()))
      throw std::invalid_argument("Invalid static HMC integration time or step size");
    sampler.set_nominal_stepsize_and_T(o.stepsize, o.int_time);
    sampler.set_stepsize_jitter(o.jitter);
    if constexpr (Adapt) {
      auto& adaptation = sampler.get_stepsize_adaptation();
      adaptation.set_mu(std::log(10 * o.stepsize));
      adaptation.set_delta(o.delta);
      adaptation.set_gamma(o.gamma);
      adaptation.set_kappa(o.kappa);
      adaptation.set_t0(o.t0);
      if constexpr (Metric != 1)
        sampler.set_window_params(o.warmup, o.init_buffer, o.term_buffer, o.window, logger);
      MetricWriter metrics(o.tuning);
      util::run_adaptive_sampler(sampler, model, position, o.warmup, o.samples, o.thin,
          0, o.save_warmup != 0, rng, interrupt, logger, writer, diagnostic_writer, metrics,
          o.chain, 1);
    } else {
      util::run_sampler(sampler, model, position, o.warmup, o.samples, o.thin,
          0, o.save_warmup != 0, rng, interrupt, logger, writer, diagnostic_writer);
    }
    return stan::services::error_codes::OK;
  } catch (const std::exception& e) {
    logger.error(e.what());
    return stan::services::error_codes::SOFTWARE;
  }
}
}

int ps::static_hmc(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                   Logger& logger, Writer& init_writer, Writer& writer, Writer& diagnostics) {
  using namespace stan::mcmc;
  using Rng = stan::rng_t;
#define PS_STATIC(METRIC, KIND) \
  if (o.adapt) return run_static<METRIC, true, adapt_##KIND##_static_hmc<Model, Rng>>( \
      model, init, o, interrupt, logger, init_writer, writer, diagnostics); \
  return run_static<METRIC, false, KIND##_static_hmc<Model, Rng>>( \
      model, init, o, interrupt, logger, init_writer, writer, diagnostics)
  switch (o.metric) {
    case 0: PS_STATIC(0, diag_e);
    case 1: PS_STATIC(1, unit_e);
    case 2: PS_STATIC(2, dense_e);
    default: throw std::invalid_argument("Invalid static HMC metric");
  }
#undef PS_STATIC
}

#include "sampler_state.hpp"
std::unique_ptr<ps::AlgorithmState> ps::make_sampler_static(Model& model, const ps_options& o,
    const double* x, size_t n, const uint8_t* bytes, size_t length) {
  validate_sampler_state(o, n);
  using namespace stan::mcmc;
  using Rng = stan::rng_t;
  Logger logger;
  if (o.metric == 0) {
    auto ctx = initial_metric(o, [&] { return util::create_unit_e_diag_inv_metric(n); });
    auto metric = util::read_diag_inv_metric(*ctx, n, logger);
    util::validate_diag_inv_metric(metric, logger);
    if (o.adapt) return std::make_unique<SamplerState<adapt_diag_e_static_hmc<Model,Rng>,0,true,true>>(
        model, o, std::move(metric), x, n, bytes, length);
    return std::make_unique<SamplerState<diag_e_static_hmc<Model,Rng>,0,false,true>>(
        model, o, std::move(metric), x, n, bytes, length);
  }
  if (o.metric == 2) {
    auto ctx = initial_metric(o, [&] { return util::create_unit_e_dense_inv_metric(n); });
    auto metric = util::read_dense_inv_metric(*ctx, n, logger);
    util::validate_dense_inv_metric(metric, logger);
    if (o.adapt) return std::make_unique<SamplerState<adapt_dense_e_static_hmc<Model,Rng>,2,true,true>>(
        model, o, std::move(metric), x, n, bytes, length);
    return std::make_unique<SamplerState<dense_e_static_hmc<Model,Rng>,2,false,true>>(
        model, o, std::move(metric), x, n, bytes, length);
  }
  if (o.inverse_metric_json) throw std::invalid_argument("Unit metric cannot be customized");
  Eigen::VectorXd metric = Eigen::VectorXd::Ones(n);
  if (o.adapt) return std::make_unique<SamplerState<adapt_unit_e_static_hmc<Model,Rng>,1,true,true>>(
      model, o, std::move(metric), x, n, bytes, length);
  return std::make_unique<SamplerState<unit_e_static_hmc<Model,Rng>,1,false,true>>(
      model, o, std::move(metric), x, n, bytes, length);
}
