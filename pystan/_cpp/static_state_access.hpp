// GPL-3.0-only. Restore independent static HMC tuning fields.
#pragma once
#include <cmath>
#include <vector>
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
  static double& nominal(Base& s) { return s.*&StaticStateAccess::nom_epsilon_; }
  template<bool Static> static void restore_diagnostics(Base& s, const std::vector<double>& values) {
    epsilon(s,values[0]);
    if constexpr (Static) energy(s,values[2]);
    else {
      s.*&StaticStateAccess::depth_=static_cast<int>(values[1]);
      s.*&StaticStateAccess::n_leapfrog_=static_cast<int>(values[2]);
      s.*&StaticStateAccess::divergent_=values[3]!=0;
      energy(s,values[4]);
    }
  }

  // Mirror the post-transition tail of Stan 2.40's adapt_*_static_hmc.
  // Ordinary transitions still use the upstream implementation independently.
  // Run only after acceptance, before generated quantities, and only once.
  template<int MetricKind, bool Static = true, class Sample>
  static bool begin_adaptation(Base& s, const Sample& sample) {
    if (!s.adapting()) return false;
    auto& adaptation = s.get_stepsize_adaptation();
    adaptation.learn_stepsize(nominal(s), sample.accept_stat());
    if constexpr (Static) (s.*&StaticStateAccess::update_L_)();
    if constexpr (MetricKind == 0)
      return s.get_var_adaptation().learn_variance(s.z().inv_e_metric_, s.z().q);
    else if constexpr (MetricKind == 2)
      return s.get_covar_adaptation().learn_covariance(s.z().inv_e_metric_, s.z().q);
    else return false;
  }
  template<bool Static> static void finish_metric_update(Base& s) {
    if constexpr (Static) (s.*&StaticStateAccess::update_L_)();
    auto& adaptation=s.get_stepsize_adaptation();
    adaptation.set_mu(std::log(10 * nominal(s)));
    adaptation.restart();
  }
  template<int MetricKind, bool Static = true, class Sample, class Logger>
  static void adapt_after_transition(Base& s, const Sample& sample, Logger& logger) {
    if (begin_adaptation<MetricKind, Static>(s,sample)) {
      s.init_stepsize(logger);
      finish_metric_update<Static>(s);
    }
  }
};
}  // namespace ps
