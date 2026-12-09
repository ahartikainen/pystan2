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
