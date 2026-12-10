#include "newton_state.hpp"
#include "static_state_access.hpp"
#include <cassert>
struct Base {
 protected:
  double nom_epsilon_ = 0.1;
  int L_ = 10;
 public:
  double epsilon() const { return nom_epsilon_; }
  int steps() const { return L_; }
};
struct Derived : Base {};
int main() {
  Derived hmc;
  ps::StaticStateAccess<Derived>::restore(hmc, 0.37, 19);
  assert(hmc.epsilon()==0.37 && hmc.steps()==19);
  ps_options opts{}; opts.tol_obj=0;
  double initial[]={3.,-2.};
  ps::Model a,b,c;
  ps::NewtonState<false> uninterrupted(a,opts,initial,2,nullptr,0);
  uninterrupted.step(9);
  ps::NewtonState<false> partial(b,opts,initial,2,nullptr,0);
  partial.step(3);
  auto state=partial.checkpoint();
  ps::NewtonState<false> resumed(c,opts,nullptr,2,state.data(),state.size());
  assert(c.calls==0 && resumed.checkpoint()==state);
  resumed.step(6);
  assert(resumed.checkpoint()==uninterrupted.checkpoint());
  assert(c.calls==18 && a.calls==28);
  ps_state_info info{}; double x[2],g[2]; resumed.inspect(info,x,g,2);
  assert(info.iteration==9 && info.evaluations==28);
  assert(g[0]==-x[0] && g[1]==-x[1]);
  ps::Model d,e;
  ps::NewtonState<false> split(d,opts,initial,2,nullptr,0);
  split.evaluate(1); // Hessian and direction only.
  auto in_flight=split.checkpoint();
  ps::NewtonState<false> restored(e,opts,nullptr,2,in_flight.data(),in_flight.size());
  assert(restored.checkpoint()==in_flight && e.calls==0);
  restored.evaluate(1); // Rejected trial.
  assert(restored.details()[0]==2);
  restored.step(9); // Finish the pending update, then eight more.
  assert(restored.checkpoint()==uninterrupted.checkpoint() && e.calls==26);
  c.missing_trace=true;
  bool failed=false; try { resumed.step(1); } catch(const std::runtime_error&) { failed=true; }
  assert(failed); failed=false;
  try { resumed.checkpoint(); } catch(const std::runtime_error&) { failed=true; }
  assert(failed);
}
