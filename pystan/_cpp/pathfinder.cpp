// GPL-3.0-only. Reusable single-path Pathfinder service.
#include "service_common.hpp"
#include <stan/services/pathfinder/single.hpp>
#include <stan/callbacks/structured_writer.hpp>
#include <string>
#include <type_traits>

namespace {
// Diagnostics are intentionally discarded. Stan 2.40's structured_writer
// overloads use fixed-width integers; on Darwin, size_t/long need not be
// aliases of those types. Preserve the existing overload set, and accept
// other integral types without an ambiguous numeric conversion.
struct PathfinderDiagnostics : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;

  template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
  void write(const std::string&, Integer) {}
};
}

int ps::pathfinder(Model& model, Context& init, const ps_options& o, Interrupt& interrupt,
                   Logger& logger, Writer& init_writer, Writer& writer) {
  PathfinderDiagnostics diagnostics;
  return stan::services::pathfinder::pathfinder_lbfgs_single(model, init, o.seed, o.chain,
      o.init_radius, o.history_size, o.init_alpha, o.tol_obj, o.tol_rel_obj, o.tol_grad,
      o.tol_rel_grad, o.tol_param, o.iterations, o.elbo_samples, o.samples, false, 0,
      interrupt, logger, init_writer, writer, diagnostics, o.calculate_lp != 0);
}
