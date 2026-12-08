// GPL-3.0-only. Output and profiling adapter for the existing Stan services.
#pragma once
#include "service_common.hpp"
#include <stan/model/model_base_crtp.hpp>
#include <chrono>

namespace ps {
// No new sampler instantiation: pass the adapter as model_base&. In normal
// sampling with all outputs and no profiler, the original model is used.
// Never alter the arguments to log_prob or the parameter transforms.
class SamplingModel final : public stan::model::model_base_crtp<SamplingModel> {
  const Model& model_;
  const ps_options& options_;
  using Clock = std::chrono::steady_clock;
  struct Scope {
    double* elapsed;
    uint64_t* count;
    Clock::time_point start;
    Scope(double* e, uint64_t* c) : elapsed(e), count(c), start(e ? Clock::now() : Clock::time_point{}) {}
    ~Scope() {
      if (elapsed) {
        *elapsed += std::chrono::duration<double>(Clock::now() - start).count();
        ++*count;
      }
    }
  };
  Scope forward() const {
    auto* p = options_.profile;
    return Scope(p ? &p->forward_seconds : nullptr, p ? &p->forward_calls : nullptr);
  }
  Scope output() const {
    auto* p = options_.profile;
    return Scope(p ? &p->output_seconds : nullptr, p ? &p->output_calls : nullptr);
  }
 public:
  SamplingModel(const Model& model, const ps_options& options)
      : model_base_crtp<SamplingModel>(model.num_params_r()), model_(model), options_(options) {}
  std::string model_name() const override { return model_.model_name(); }
  std::vector<std::string> model_compile_info() const override { return model_.model_compile_info(); }
  void get_param_names(std::vector<std::string>& names, bool tp = true, bool gq = true) const override {
    model_.get_param_names(names, tp && options_.save_transformed, gq && options_.save_generated);
  }
  void get_dims(std::vector<std::vector<size_t>>& dims, bool tp = true, bool gq = true) const override {
    model_.get_dims(dims, tp && options_.save_transformed, gq && options_.save_generated);
  }
  void constrained_param_names(std::vector<std::string>& names, bool tp = true, bool gq = true) const override {
    model_.constrained_param_names(names, tp && options_.save_transformed, gq && options_.save_generated);
  }
  void unconstrained_param_names(std::vector<std::string>& names, bool tp = true, bool gq = true) const override {
    model_.unconstrained_param_names(names, tp && options_.save_transformed, gq && options_.save_generated);
  }
  void transform_inits(const Context& context, Eigen::VectorXd& x, std::ostream* msgs = nullptr) const override {
    model_.transform_inits(context, x, msgs);
  }
  void transform_inits(const Context& context, std::vector<int>& i, std::vector<double>& x,
                       std::ostream* msgs = nullptr) const override {
    model_.transform_inits(context, i, x, msgs);
  }
  void unconstrain_array(const Eigen::VectorXd& x, Eigen::VectorXd& y, std::ostream* msgs = nullptr) const override {
    model_.unconstrain_array(x, y, msgs);
  }
  void unconstrain_array(const std::vector<double>& x, std::vector<double>& y,
                         std::ostream* msgs = nullptr) const override {
    model_.unconstrain_array(x, y, msgs);
  }
  template <bool Propto, bool Jacobian, typename T>
  T log_prob(Eigen::Matrix<T, Eigen::Dynamic, 1>& x, std::ostream* msgs = nullptr) const {
    auto timing = forward();
    return model_.template log_prob<Propto, Jacobian>(x, msgs);
  }
  template <bool Propto, bool Jacobian, typename T>
  T log_prob(std::vector<T>& x, std::vector<int>& i, std::ostream* msgs = nullptr) const {
    auto timing = forward();
    return model_.template log_prob<Propto, Jacobian>(x, i, msgs);
  }
  template <typename RNG>
  void write_array(RNG& rng, Eigen::VectorXd& x, Eigen::VectorXd& out,
                   bool tp = true, bool gq = true, std::ostream* msgs = nullptr) const {
    auto timing = output();
    model_.write_array(rng, x, out, tp && options_.save_transformed,
                       gq && options_.save_generated, msgs);
  }
  template <typename RNG>
  void write_array(RNG& rng, std::vector<double>& x, std::vector<int>& i, std::vector<double>& out,
                   bool tp = true, bool gq = true, std::ostream* msgs = nullptr) const {
    auto timing = output();
    model_.write_array(rng, x, i, out, tp && options_.save_transformed,
                       gq && options_.save_generated, msgs);
  }
};
}
