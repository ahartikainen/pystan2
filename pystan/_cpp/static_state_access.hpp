// GPL-3.0-only. Restore independent static HMC tuning fields.
#pragma once
namespace ps {
// The pinned static sampler stores L independently of nominal epsilon. In
// particular complete_adaptation() changes epsilon without updating L. Restore
// the actual integer, not a reconstruction that could change the next transition.
template<class Base> struct StaticStateAccess : Base {
  static void restore(Base& s, double epsilon, int steps) {
    s.*&StaticStateAccess::nom_epsilon_ = epsilon;
    s.*&StaticStateAccess::L_ = steps;
  }
};
}  // namespace ps
