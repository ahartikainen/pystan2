// Synthetic protected-member fixture for codec tests; not a Stan algorithm.
#pragma once
#include <vector>
namespace stan { namespace mcmc {
class stepsize_adaptation {
 protected:
  double counter_ = 0, s_bar_ = 0, x_bar_ = 0, mu_ = 0.5;
 public:
  void update(double x) { ++counter_; s_bar_ += x; x_bar_ -= 2*x; mu_ += x*x; }
};
class windowed_adaptation {
 protected:
  unsigned int num_warmup_ = 40, adapt_init_buffer_ = 5, adapt_term_buffer_ = 5;
  unsigned int adapt_base_window_ = 5, adapt_window_counter_ = 0;
  unsigned int adapt_next_window_ = 9, adapt_window_size_ = 5;
};
template<int Width> class Estimator {
 protected:
  double num_samples_ = 0;
  std::vector<double> m_ = std::vector<double>(2, 0.0);
  std::vector<double> m2_ = std::vector<double>(Width, 0.0);
 public:
  void update(double x) {
    ++num_samples_;
    for (size_t i = 0; i < m_.size(); ++i) m_[i] += (i+1)*x;
    for (size_t i = 0; i < m2_.size(); ++i) m2_[i] += (i+1)*x*x;
  }
  void restart() { num_samples_ = 0; for (auto& x : m_) x = 0; for (auto& x : m2_) x = 0; }
};
template<int Width> class metric_adapter : public windowed_adaptation {
 protected:
  Estimator<Width> estimator_;
 public:
  void update(double x) {
    if (adapt_window_counter_ >= adapt_init_buffer_ && adapt_window_counter_ < num_warmup_-adapt_term_buffer_)
      estimator_.update(x);
    if (adapt_window_counter_ == adapt_next_window_) {
      estimator_.restart(); adapt_window_size_ *= 2; adapt_next_window_ = 34;
    }
    ++adapt_window_counter_;
  }
};
class var_adaptation : public metric_adapter<2> {};
class covar_adaptation : public metric_adapter<4> {};
}}
