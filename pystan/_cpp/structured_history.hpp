// GPL-3.0-only. Numerical subsets of Stan 2.40 structured diagnostics.
#pragma once
#include "abi.h"
#include "history_layout.hpp"
#include <stan/callbacks/structured_writer.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ps {
// Single-path records contain the previous position/gradient and, when the
// approximation succeeds, its center and diagonal alpha. Missing fields are
// NaN, not zero or false. We deliberately omit variable-size matrices and
// free-form strings; the upstream callback does not publish an ELBO value.
struct PathfinderDiagnostics : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;
  const ps_options& options;
  size_t n;
  uint32_t path_id; // zero denotes the original single-path row schema
  std::vector<double> row;
  bool active = false, rejected = false;
  size_t records = 0;
  PathfinderDiagnostics(const ps_options& o, size_t count, uint32_t path = 0)
      : options(o), n(count), path_id(path) {
    if (o.history) row.resize(path_id ? multipath_history_width(n) : pathfinder_history_width(n));
  }
  void begin_record() override {} // outer JSON object
  void begin_record(const std::string&) override {
    if (!options.history) return;
    if (active) rejected = true;
    active = true;
    std::fill(row.begin(), row.end(), std::numeric_limits<double>::quiet_NaN());
    if (path_id) row.back() = static_cast<double>(path_id);
  }
  void end_record() override {
    if (!active) return;
    active = false;
    if (!rejected && options.history(options.history_arg, row.data(), row.size())) rejected = true;
    ++records;
  }
  void scalar(const std::string& key, double value) {
    if (!active) return;
    if (key == "iter") row[0] = value;
    else if (key == "history_size") row[1] = value;
    else if (key == "lbfgs_success") row[2] = value;
    else if (key == "pathfinder_success") row[3] = value;
    else if (key == "logDetCholHk") row[4] = value;
    else if (key == "full") row[5] = value;
  }
  void write(const std::string& k, double v) override { scalar(k, v); }
  void write(const std::string& k, bool v) override { scalar(k, v); }
  void write(const std::string& k, int v) override { scalar(k, v); }
  void write(const std::string& k, uint32_t v) override { scalar(k, v); }
  void write(const std::string& k, uint64_t v) override { scalar(k, static_cast<double>(v)); }
  void write(const std::string& k, long long v) override { scalar(k, static_cast<double>(v)); }
  // On Darwin, size_t/long need not alias the fixed-width overload types.
  template <typename Integer, std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
  void write(const std::string& k, Integer v) { scalar(k, static_cast<double>(v)); }
  void write(const std::string& key, const Eigen::VectorXd& value) override {
    if (!active) return;
    size_t block;
    if (key == "unconstrained_parameters") block = 0;
    else if (key == "grads") block = 1;
    else if (key == "x_center") block = 2;
    else if (key == "alpha") block = 3;
    else return;
    if (static_cast<size_t>(value.size()) != n) { rejected = true; return; }
    std::copy_n(value.data(), n, row.data()+pathfinder_scalars+block*n);
  }
  void finish(bool allow_missing_path = false) const {
    // In a successful multipath run Stan may skip failed paths. Only complete
    // records were published; never manufacture records for a missing path.
    if (options.history && (rejected || (!allow_missing_path && (active || records == 0))))
      throw std::runtime_error("Incomplete or rejected Pathfinder history");
  }
};

// Capture precisely the mode and the derivatives already computed by Stan's
// Laplace service. Hessian is flattened in row-major order across the ABI.
struct LaplaceDiagnostics : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;
  const ps_options& options;
  size_t n;
  std::vector<double> row;
  bool active = false, done = false, has_lp = false, has_grad = false, has_hessian = false;
  LaplaceDiagnostics(const ps_options& o, const Eigen::VectorXd& mode)
      : options(o), n(static_cast<size_t>(mode.size())) {
    if (o.history) {
      row.resize(laplace_history_width(n));
      std::copy_n(mode.data(), n, row.data()+1);
    }
  }
  void begin_record() override {
    if (!options.history) return;
    if (active || done) throw std::runtime_error("Unexpected Laplace diagnostic record");
    active = true;
  }
  void write(const std::string& key, double value) override {
    if (active && key == "lp_mode") { row[0] = value; has_lp = true; }
  }
  void write(const std::string& key, const Eigen::VectorXd& value) override {
    if (!active || key != "gradient") return;
    if (static_cast<size_t>(value.size()) != n) throw std::runtime_error("Invalid Laplace gradient");
    std::copy_n(value.data(), n, row.data()+1+n);
    has_grad = true;
  }
  void write(const std::string& key, const Eigen::MatrixXd& value) override {
    if (!active || key != "Hessian") return;
    if (static_cast<size_t>(value.rows()) != n || static_cast<size_t>(value.cols()) != n)
      throw std::runtime_error("Invalid Laplace Hessian");
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j) row[1+2*n+i*n+j] = value(i,j);
    has_hessian = true;
  }
  void end_record() override {
    if (!options.history) return;
    if (!active || !has_lp || !has_grad || !has_hessian ||
        options.history(options.history_arg, row.data(), row.size()))
      throw std::runtime_error("Incomplete or rejected Laplace diagnostics");
    active = false;
    done = true;
  }
  void finish() const {
    if (options.history && !done) throw std::runtime_error("Missing Laplace diagnostics");
  }
};
}
