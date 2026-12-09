// GPL-3.0-only. Numerical checkpoints of the pinned Stan adaptation classes.
#pragma once
#include "state_codec.hpp"
#include <stan/mcmc/stepsize_adaptation.hpp>
#include <stan/mcmc/var_adaptation.hpp>
#include <stan/mcmc/covar_adaptation.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace ps_state {
// Form pointers to protected members in a derived-class context, then use
// them on the original base object. This is ordinary C++ member-pointer
// access: no downcast to a derived object, layout assumption, memcpy of a
// class, or alteration of Stan/Math's adaptation equations. A change to the
// pinned upstream member names/types is a compile-time error.
struct DualAveragingAccess : stan::mcmc::stepsize_adaptation {
  using Base = stan::mcmc::stepsize_adaptation;
  static void save(Encoder& e, const Base& s) {
    e.real(s.*&DualAveragingAccess::counter_);
    e.real(s.*&DualAveragingAccess::s_bar_);
    e.real(s.*&DualAveragingAccess::x_bar_);
    e.real(s.*&DualAveragingAccess::mu_);
  }
  static void restore(Decoder& d, Base& s, size_t completed) {
    const double counter = d.real(), s_bar = d.real(), x_bar = d.real(), mu = d.real();
    if (counter < 0 || counter > static_cast<double>(completed) || std::floor(counter) != counter)
      throw std::invalid_argument("Invalid dual-averaging checkpoint counter");
    // delta, gamma, kappa and t0 are immutable settings, checked separately.
    s.*&DualAveragingAccess::counter_ = counter;
    s.*&DualAveragingAccess::s_bar_ = s_bar;
    s.*&DualAveragingAccess::x_bar_ = x_bar;
    s.*&DualAveragingAccess::mu_ = mu;
  }
};

template<class Base> struct WelfordAccess : Base {
  static void save(Encoder& e, const Base& s) {
    e.real(s.*&WelfordAccess::num_samples_);
    e.vector(s.*&WelfordAccess::m_);
    e.vector(s.*&WelfordAccess::m2_);
  }
  static void restore(Decoder& d, Base& s, size_t completed) {
    const double count = d.real();
    if (count < 0 || count > static_cast<double>(completed) || std::floor(count) != count)
      throw std::invalid_argument("Invalid metric estimator sample count");
    // The existing Eigen objects already have the correct vector/matrix
    // dimensions. Read elements in native Eigen storage order, with no
    // symmetrization or reconstruction from rounded variances.
    auto read = [&](auto& value) {
      const size_t n = static_cast<size_t>(value.size());
      if (d.count(n) != n || n > d.remaining / 8)
        throw std::invalid_argument("Wrong metric estimator checkpoint shape");
      for (size_t i = 0; i < n; ++i) value.data()[i] = d.real();
    };
    read(s.*&WelfordAccess::m_);
    read(s.*&WelfordAccess::m2_);
    s.*&WelfordAccess::num_samples_ = count;
  }
};

template<class Base> struct MetricAdaptationAccess : Base {
  static void save(Encoder& e, const Base& s) {
    e.u64(s.*&MetricAdaptationAccess::num_warmup_);
    e.u64(s.*&MetricAdaptationAccess::adapt_init_buffer_);
    e.u64(s.*&MetricAdaptationAccess::adapt_term_buffer_);
    e.u64(s.*&MetricAdaptationAccess::adapt_base_window_);
    e.u64(s.*&MetricAdaptationAccess::adapt_window_counter_);
    e.u64(s.*&MetricAdaptationAccess::adapt_next_window_);
    e.u64(s.*&MetricAdaptationAccess::adapt_window_size_);
    using Estimator = std::decay_t<decltype(s.*&MetricAdaptationAccess::estimator_)>;
    WelfordAccess<Estimator>::save(e, s.*&MetricAdaptationAccess::estimator_);
  }
  static void restore(Decoder& d, Base& s, size_t completed) {
    // Stan may adjust the configured schedule (including short warmup).
    // Check the effective immutable schedule against the freshly created
    // adapter, rather than imposing a second implementation of its rules.
    if (d.u64() != s.*&MetricAdaptationAccess::num_warmup_ ||
        d.u64() != s.*&MetricAdaptationAccess::adapt_init_buffer_ ||
        d.u64() != s.*&MetricAdaptationAccess::adapt_term_buffer_ ||
        d.u64() != s.*&MetricAdaptationAccess::adapt_base_window_)
      throw std::invalid_argument("Metric adaptation schedule differs");
    const size_t counter = d.count(completed);
    if (counter != completed) throw std::invalid_argument("Invalid metric adaptation counter");
    const auto upper = (std::numeric_limits<unsigned int>::max)();
    const auto next = d.count(upper), size = d.count(upper);
    // Stan uses UINT_MAX as the no-window sentinel for short warmup.
    // The last stretched window can have a nominal size larger than warmup.
    if ((next != upper && next >= s.*&MetricAdaptationAccess::num_warmup_) ||
        size > 2 * static_cast<size_t>(s.*&MetricAdaptationAccess::num_warmup_))
      throw std::invalid_argument("Invalid metric adaptation window");
    s.*&MetricAdaptationAccess::adapt_window_counter_ = static_cast<unsigned int>(counter);
    s.*&MetricAdaptationAccess::adapt_next_window_ = static_cast<unsigned int>(next);
    s.*&MetricAdaptationAccess::adapt_window_size_ = static_cast<unsigned int>(size);
    using Estimator = std::decay_t<decltype(s.*&MetricAdaptationAccess::estimator_)>;
    WelfordAccess<Estimator>::restore(d, s.*&MetricAdaptationAccess::estimator_, completed);
  }
};
}  // namespace ps_state
