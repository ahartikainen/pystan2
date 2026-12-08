// GPL-3.0-only. Numerical ADVI diagnostics and cooperative stop boundaries.
#pragma once
#include "abi.h"
#include <stan/callbacks/writer.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace ps {
inline void check_cancel(ps_cancel_fn cancel, void* arg) {
  if (cancel && cancel(arg)) throw std::runtime_error("Sampling cancelled");
}

// Stan ADVI publishes diagnostic rows at eval_elbo intervals, but does not
// poll its service interrupt during stochastic gradient ascent. Always install
// this writer, even when the caller does not want to retain diagnostic rows.
struct VariationalHistory final : stan::callbacks::writer {
  ps_history_fn sink;
  void* arg;
  ps_cancel_fn cancel;
  void* cancel_arg;
  ps_cancel_fn boundary;
  void* boundary_arg;
  bool header = false;
  VariationalHistory(const ps_options& o, ps_cancel_fn f, void* a)
      : sink(o.history), arg(o.history_arg), cancel(f), cancel_arg(a),
        boundary(o.boundary), boundary_arg(o.boundary_arg) {}
  void operator()(const std::string& value) override {
    if (value == "iter,time_in_seconds,ELBO") header = true;
  }
  void operator()(const std::vector<std::string>& names) override {
    if (names == std::vector<std::string>{"iter", "time_in_seconds", "ELBO"}) header = true;
  }
  void operator()(const std::vector<double>& values) override {
    check_cancel(cancel, cancel_arg);
    if (sink && (!header || values.size() != 3 || sink(arg, values.data(), values.size())))
      throw std::runtime_error("ADVI history sink rejected a diagnostic row");
    check_cancel(boundary, boundary_arg);
  }
  bool is_valid() const noexcept override { return true; }
};
}
