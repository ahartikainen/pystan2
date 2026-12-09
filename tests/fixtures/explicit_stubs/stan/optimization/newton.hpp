#pragma once
#include "trace_hooks.hpp"
#include <stan/model/model_header.hpp>
namespace stan { namespace model {
template<bool Propto, bool Jacobian, class M>
double log_prob_grad(M& m, std::vector<double>& x, std::vector<int>&, std::vector<double>& g) {
  ++m.calls; g.resize(x.size()); double lp=0;
  for (size_t j=0;j<x.size();++j) { g[j]=-x[j]; lp-=x[j]*x[j]*0.5; }
  return lp;
}
} namespace optimization {
// Deliberately synthetic: exercise the wrapper and its real hook protocol,
// including a rejected trial, not the numerical Stan Newton implementation.
template<class M,bool Jacobian>
double newton_step(M& m,std::vector<double>& x,std::vector<int>& ints) {
  std::vector<double> g, trial=x;
  const double lp=model::log_prob_grad<true,Jacobian>(m,x,ints,g);
  ps_trace::newton_record(x,lp,g,0.,true,0,true);
  for(auto& v:trial) v*=2;
  double next=model::log_prob_grad<true,Jacobian>(m,trial,ints,g);
  ps_trace::newton_record(trial,next,g,1.,false,0);
  for(auto& v:x) v*=0.5;
  next=model::log_prob_grad<true,Jacobian>(m,x,ints,g);
  if(!m.missing_trace) ps_trace::newton_record(x,next,g,0.5,true,0);
  return next;
}
} }
