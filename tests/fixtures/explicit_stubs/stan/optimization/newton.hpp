#pragma once
#include "trace_hooks.hpp"
#include <stan/model/model_header.hpp>
// Minimal synthetic types for the production Newton continuation codec.
// This fixture intentionally oversteps to exercise a rejected backtracking trial.
namespace Eigen {
struct VectorXd {
  std::vector<double> data;
  void resize(size_t n) { data.resize(n); }
  double& operator[](size_t i) { return data[i]; }
  double operator[](size_t i) const { return data[i]; }
  double& operator()(size_t i) { return data[i]; }
};
}
namespace stan { namespace model {
template<bool Propto, bool Jacobian, class M>
double log_prob_grad(M& m, std::vector<double>& x, std::vector<int>&, std::vector<double>& g) {
  ++m.calls; g.resize(x.size()); double lp=0;
  for (size_t j=0;j<x.size();++j) { g[j]=-x[j]; lp-=x[j]*x[j]*0.5; }
  return lp;
}
template<bool Propto, bool Jacobian, class M>
double grad_hess_log_prob(M& m,std::vector<double>& x,std::vector<int>& ints,
                         std::vector<double>& g,std::vector<double>& h) {
  h.assign(x.size()*x.size(),0.0);
  for(size_t i=0;i<x.size();++i) h[i*(x.size()+1)]=-1.0;
  return log_prob_grad<Propto,Jacobian>(m,x,ints,g);
}
} namespace optimization {
struct matrix_d {
  std::vector<double> data;
  matrix_d(size_t n,size_t m):data(n*m) {}
  double& operator()(size_t i) { return data[i]; }
};
inline void make_negative_definite_and_solve(matrix_d&,Eigen::VectorXd& d) {
  for(auto& v:d.data) v*=-3.0;
}
// Deliberately synthetic: exercise the wrapper and its real hook protocol,
// including a rejected trial, not the numerical Stan Newton implementation.
template<class M,bool Jacobian>
double newton_step(M& m,std::vector<double>& x,std::vector<int>& ints) {
  std::vector<double> g, trial=x;
  const double lp=model::log_prob_grad<true,Jacobian>(m,x,ints,g);
  ps_trace::newton_record(x,lp,g,0.,true,0,true);
  for(auto& v:trial) v*=-2;
  double next=model::log_prob_grad<true,Jacobian>(m,trial,ints,g);
  ps_trace::newton_record(trial,next,g,1.,false,0);
  for(auto& v:x) v*=-0.5;
  next=model::log_prob_grad<true,Jacobian>(m,x,ints,g);
  if(!m.missing_trace) ps_trace::newton_record(x,next,g,0.5,true,0);
  return next;
}
} }
