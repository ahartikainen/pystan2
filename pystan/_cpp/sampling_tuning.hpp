// GPL-3.0-only. Capture Stan's structured adaptation output without parsing
// the rounded human-readable adaptation log.
#pragma once
#include "service_common.hpp"
#include <stan/callbacks/structured_writer.hpp>
#include <stan/io/json/json_data.hpp>
#include <stan/io/array_var_context.hpp>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace ps {
class MetricWriter final : public stan::callbacks::structured_writer {
  ps_tuning* out_;
 public:
  explicit MetricWriter(ps_tuning* out) : out_(out) {}
  using stan::callbacks::structured_writer::write;
  void write(const std::string& key, double value) override {
    if (out_ && key == "stepsize") {
      out_->stepsize = value;
      out_->has_step = 1;
    }
  }
  void write(const std::string& key, const Eigen::VectorXd& value) override {
    if (!out_ || key != "inv_metric" || out_->has_metric) return;
    if (static_cast<size_t>(value.size()) != out_->length)
      throw std::runtime_error("Unexpected diagonal inverse metric length");
    for (Eigen::Index i = 0; i < value.size(); ++i) out_->values[i] = value(i);
    out_->has_metric = 1;
  }
  void write(const std::string& key, const Eigen::MatrixXd& value) override {
    if (!out_ || key != "inv_metric" || out_->has_metric) return;
    if (static_cast<size_t>(value.size()) != out_->length || value.rows() != value.cols())
      throw std::runtime_error("Unexpected dense inverse metric dimensions");
    for (Eigen::Index i = 0; i < value.rows(); ++i)
      for (Eigen::Index j = 0; j < value.cols(); ++j)
        out_->values[i*value.cols()+j] = value(i,j);
    out_->has_metric = 1;
  }
};

// A supplied metric is encoded as a Stan var_context containing inv_metric.
// Keep the default metric construction in Stan, and don't allocate a dense
// identity when a custom metric was requested.
template <class DefaultMetric>
std::unique_ptr<Context> initial_metric(const ps_options& options, DefaultMetric make_default) {
  if (options.inverse_metric_json) {
    std::istringstream stream(options.inverse_metric_json);
    return std::make_unique<stan::json::json_data>(stream);
  }
  return std::make_unique<stan::io::array_var_context>(make_default());
}
}
