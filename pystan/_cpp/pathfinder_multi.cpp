// GPL-3.0-only. Reuse Stan's multi-path Pathfinder with native PSIS resampling.
#include "service_common.hpp"
#include <stan/services/pathfinder/multi.hpp>
#include <stan/callbacks/structured_writer.hpp>
#include <limits>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {
// Stan's concurrent_writer consumes rows on std::thread without an exception
// handler. Defer downstream errors (including cancellation) until it joins.
class DeferredWriter final : public ps::Writer {
  ps::Writer& target_;
  std::exception_ptr failure_;
  template <class T> void forward(const T& value) noexcept {
    if (failure_) return;
    try { target_(value); }
    catch (...) { failure_ = std::current_exception(); }
  }
 public:
  explicit DeferredWriter(ps::Writer& target) : target_(target) {}
  using ps::Writer::operator();
  void operator()(const std::vector<std::string>& value) override { forward(value); }
  void operator()(const std::vector<double>& value) override { forward(value); }
  void operator()(const Eigen::RowVectorXd& value) override { forward(value); }
  void operator()(const Eigen::VectorXd& value) override { forward(value); }
  void operator()(const Eigen::MatrixXd& value) override { forward(value); }
  void operator()(const std::string& value) override { forward(value); }
  bool is_valid() const noexcept override { return true; }
  void check() { if (failure_) std::rethrow_exception(failure_); }
};
}

int ps::pathfinder_multi(Model& model, Context& init, const ps_options& o,
                         Interrupt& interrupt, Logger& logger, Writer& writer) {
  if (o.num_paths < 2 || o.path_draws < 1 || o.samples < 1 || !o.calculate_lp || o.history)
    throw std::invalid_argument("Multi-path requires PSIS, positive sizes, and no path history");
  if (static_cast<int64_t>(o.num_paths) * o.path_draws > std::numeric_limits<int>::max())
    throw std::invalid_argument("Too many Pathfinder proposals");
  // All paths read the same immutable initialization context; Stan advances
  // the RNG by path ID. Per-path parameter writers intentionally remain null:
  // only the final resampled draws are returned by this ABI.
  std::vector<const Context*> inits(o.num_paths, &init);
  std::vector<Writer> init_writers(o.num_paths), path_writers(o.num_paths);
  std::vector<stan::callbacks::structured_writer> path_diagnostics(o.num_paths);
  Writer diagnostic_writer;
  DeferredWriter safe_writer(writer);
  const int code = stan::services::pathfinder::pathfinder_lbfgs_multi(
      model, inits, o.seed, o.chain, o.init_radius, o.history_size,
      o.init_alpha, o.tol_obj, o.tol_rel_obj, o.tol_grad, o.tol_rel_grad,
      o.tol_param, o.iterations, o.elbo_samples, o.path_draws, o.samples,
      o.num_paths, false, 0, interrupt, logger, init_writers, path_writers,
      path_diagnostics, safe_writer, diagnostic_writer, true, true);
  safe_writer.check();
  return code;
}
