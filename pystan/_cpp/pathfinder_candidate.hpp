// GPL-3.0-only. Own the generated proposal matrix and partial densities of
// Stan 2.40's ELBO estimate. Batch Gaussian generation remains atomic so its
// RNG consumption and Eigen reduction order are identical to the baseline.
#pragma once
#include "state_codec.hpp"
#include <stan/services/pathfinder/single.hpp>

namespace ps { namespace pathfinder_state {
namespace pf = stan::services::pathfinder::internal;
struct Candidate {
  pf::taylor_approx_t factor{};
  Eigen::MatrixXd proposals;
  Eigen::Array<double,Eigen::Dynamic,2> lp;
  size_t cursor=0;
  template<class V> static void raw(ps_state::Encoder& e, const V& v) {
    e.u64(v.size());
    for (Eigen::Index i=0; i<v.size(); ++i) e.ieee(v.data()[i]);
  }
  template<class V> static void raw(ps_state::Decoder& d, V& v, size_t rows, size_t cols=1) {
    if (rows && cols > ps_state::max_bytes/8/rows) throw std::invalid_argument("Candidate too large");
    size_t n=rows*cols;
    if (d.count(n)!=n || n>d.remaining/8) throw std::invalid_argument("Wrong candidate array size");
    v.resize(rows,cols);
    for (size_t i=0; i<n; ++i) v.data()[i]=d.ieee();
  }
  void save(ps_state::Encoder& e) const {
    e.u64(0x5053504643414e44ULL); e.u64(1); e.u64(cursor);
    e.ieee(factor.logdetcholHk); e.u64(factor.use_full); e.u64(factor.L_approx.rows());
    raw(e,factor.x_center); raw(e,factor.alpha); raw(e,factor.L_approx); raw(e,factor.Qk);
    raw(e,proposals); raw(e,lp);
  }
  void restore(ps_state::Decoder& d,size_t n,size_t count,size_t memory) {
    if (d.u64()!=0x5053504643414e44ULL || d.u64()!=1)
      throw std::invalid_argument("Invalid Pathfinder candidate version");
    cursor=d.count(count-1);
    factor.logdetcholHk=d.ieee(); factor.use_full=d.count(1);
    size_t rank=d.count(n);
    if (!rank || rank>std::min(n,2*memory) || (factor.use_full && rank!=n))
      throw std::invalid_argument("Invalid candidate factor rank");
    raw(d,factor.x_center,n); raw(d,factor.alpha,n); raw(d,factor.L_approx,rank,rank);
    raw(d,factor.Qk,factor.use_full?0:n,factor.use_full?0:rank);
    raw(d,proposals,n,count); raw(d,lp,count,2);
    // Only the evaluated prefix may have a true log density. NaNs in the
    // remainder are deliberate; an invalid candidate may also yield NaNs.
    for (size_t i=cursor;i<count;++i)
      if (!std::isnan(lp(i,1))) throw std::invalid_argument("Invalid candidate density cursor");
  }
};
}} // namespace ps::pathfinder_state
