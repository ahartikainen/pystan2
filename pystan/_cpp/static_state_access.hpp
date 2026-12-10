// GPL-3.0-only. Restore independent static HMC tuning fields.
#pragma once
#include <cmath>
namespace ps {
// The pinned static sampler stores L independently of nominal epsilon. In
// particular complete_adaptation() changes epsilon without updating L. Restore
// the actual integer, not a reconstruction that could change the next transition.
template<class Base> struct StaticStateAccess : Base {
  static void restore(Base& s, double epsilon, int steps) {
    s.*&StaticStateAccess::nom_epsilon_ = epsilon;
    s.*&StaticStateAccess::L_ = steps;
  }
  static auto& hamiltonian(Base& s) { return s.*&StaticStateAccess::hamiltonian_; }
  static auto& integrator(Base& s) { return s.*&StaticStateAccess::integrator_; }
  static double uniform(Base& s) { return (s.*&StaticStateAccess::rand_uniform_)(); }
  static void epsilon(Base& s, double value) { s.*&StaticStateAccess::epsilon_ = value; }
  static void energy(Base& s, double value) { s.*&StaticStateAccess::energy_ = value; }

  // Mirror the post-transition tail of Stan 2.40's adapt_*_static_hmc.
  // Ordinary transitions still use the upstream implementation independently.
  // Run only after acceptance, before generated quantities, and only once.
  template<int MetricKind, bool Static = true, class Sample, class Logger>
  static void adapt_after_transition(Base& s, const Sample& sample, Logger& logger) {
    if (!s.adapting()) return;
    auto& adaptation = s.get_stepsize_adaptation();
    auto& nominal = s.*&StaticStateAccess::nom_epsilon_;
    adaptation.learn_stepsize(nominal, sample.accept_stat());
    if constexpr (Static) (s.*&StaticStateAccess::update_L_)();
    if constexpr (MetricKind != 1) {
      bool update;
      if constexpr (MetricKind == 0)
        update = s.get_var_adaptation().learn_variance(s.z().inv_e_metric_, s.z().q);
      else
        update = s.get_covar_adaptation().learn_covariance(s.z().inv_e_metric_, s.z().q);
      if (update) {
        s.init_stepsize(logger);
        if constexpr (Static) (s.*&StaticStateAccess::update_L_)();
        adaptation.set_mu(std::log(10 * nominal));
        adaptation.restart();
      }
    }
  }
};
}  // namespace ps
