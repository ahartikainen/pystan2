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
// NaN, not zero or false. The optional detailed trace retains ELBO values
// published by our observational overlay, and native Taylor factors at their
// actual dimensions within a bounded maximum rank. Old history rows are unchanged.
struct PathfinderDiagnostics : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;
  const ps_options& options;
  size_t n;
  uint32_t path_id; // zero denotes the original single-path row schema
  std::vector<double> row, detail;
  size_t rank = 0;
  bool active = false, rejected = false;
  size_t records = 0, trace_records = 0;
  PathfinderDiagnostics(const ps_options& o, size_t count, uint32_t path = 0)
      : options(o), n(count), path_id(path) {
    if (o.history || o.trace)
      row.resize(path_id ? multipath_history_width(n) : pathfinder_history_width(n));
    if (o.trace) {
      rank = pathfinder_trace_rank(n, o.history_size, o.trace_matrices != 0);
      detail.resize(pathfinder_trace_width(n, rank));
    }
  }
  void begin_record() override {} // outer JSON object
  void begin_record(const std::string&) override {
    if (!options.history && !options.trace) return;
    if (active) rejected = true;
    active = true;
    std::fill(row.begin(), row.end(), std::numeric_limits<double>::quiet_NaN());
    if (path_id) row.back() = static_cast<double>(path_id);
    if (options.trace) {
      std::fill(detail.begin(), detail.end(), std::numeric_limits<double>::quiet_NaN());
      detail[1] = static_cast<double>(path_id ? path_id : options.chain);
    }
  }
  void end_record() override {
    if (!active) return;
    active = false;
    if (!rejected && options.history && options.history(options.history_arg, row.data(), row.size())) rejected = true;
    if (!rejected && options.trace) {
      detail[0] = row[0];
      detail[6] = row[5];
      detail[8] = row[4];
      if (rank) {
        std::copy_n(row.data()+pathfinder_scalars+2*n, 2*n,
                    detail.data()+pathfinder_trace_scalars);
      }
      if (options.trace(options.trace_arg, detail.data(), detail.size())) rejected = true;
      else ++trace_records;
    }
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
    else if (options.trace) {
      if (key == "pystan_elbo") detail[2] = value;
      else if (key == "pystan_best_elbo") detail[3] = value;
      else if (key == "pystan_fn_calls") detail[4] = value;
      else if (key == "pystan_selected") detail[5] = value;
    }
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
  void write(const std::string& key, const Eigen::MatrixXd& value) override {
    if (!active || !options.trace) return;
    const size_t nr = static_cast<size_t>(value.rows());
    const size_t nc = static_cast<size_t>(value.cols());
    if (key == "L_approx") {
      if (nr != nc || nr > n || (rank && nr > rank)) { rejected = true; return; }
      detail[7] = static_cast<double>(nr);
      if (rank)
        for (size_t i = 0; i < nr; ++i)
          for (size_t j = 0; j < nc; ++j)
            detail[pathfinder_trace_scalars+2*n+i*rank+j] = value(i,j);
    } else if (key == "Qk" && rank) {
      // Dense mode uses a native empty Q matrix. Leave its storage missing.
      if (nr == 0 && nc == 0) return;
      if (nr != n || nc > rank) { rejected = true; return; }
      const size_t start = pathfinder_trace_scalars + 2*n + rank*rank;
      for (size_t i = 0; i < nr; ++i)
        for (size_t j = 0; j < nc; ++j)
          detail[start+i*rank+j] = value(i,j);
    }
  }
  void finish(bool allow_missing_path = false) const {
    // In a successful multipath run Stan may skip failed paths. Only complete
    // records were published; never manufacture records for a missing path.
    if ((options.history || options.trace) &&
        (rejected || (!allow_missing_path && (active || records == 0))))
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
