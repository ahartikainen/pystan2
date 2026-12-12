// GPL-3.0-only. Resumable probes of Stan 2.40 base_hmc::init_stepsize.
#pragma once
#include "static_state_access.hpp"
#include "state_codec.hpp"
#include "state_trace.hpp"
#include <optional>

namespace ps {
template<class Sampler, class Point> class StepSizeSearch {
  using Access=StaticStateAccess<Sampler>;
  std::optional<Point> base_;
  size_t probes_=0;
  int direction_=0;
  static constexpr uint64_t magic=0x505353495a455352ULL;
  static void point(ps_state::Encoder& e,const Point& p) {
    for (const auto* v:{&p.q,&p.p,&p.g}) {
      e.u64(v->size());
      for (Eigen::Index i=0;i<v->size();++i) e.ieee((*v)[i]);
    }
    e.ieee(p.V);
  }
  static void point(ps_state::Decoder& d,Point& p,size_t n) {
    for(auto* v:{&p.q,&p.p,&p.g}) {
      if(d.count(n)!=n || n>d.remaining/8) throw std::invalid_argument("Wrong step-size search point shape");
      v->resize(n);
      for(size_t i=0;i<n;++i) (*v)[i]=d.ieee();
    }
    p.V=d.ieee();
  }
 public:
  bool active() const noexcept { return base_.has_value(); }
  size_t probes() const noexcept { return probes_; }
  void start(Sampler& s) {
    if(active()) throw std::logic_error("Step-size search already active");
    const double epsilon=s.get_nominal_stepsize();
    // Match Stan's early return for extreme epsilon. Zero-dimensional
    // samplers are rejected by the explicit-state API before this point.
    if(epsilon==0 || epsilon>1e7 || std::isnan(epsilon)) return;
    base_.emplace(static_cast<const Point&>(s.z()));
    probes_=0; direction_=0;
  }
  template<class Logger,class RNG> void advance(Sampler& s,Logger& logger,RNG& rng,size_t budget) {
    auto& z=s.z(); auto& h=Access::hamiltonian(s);
    auto& epsilon=Access::nominal(s);
    while(budget-- && active()) {
      static_cast<Point&>(z)=*base_;
      h.sample_p(z,rng); h.init(z,logger);
      const double H0=h.H(z);
      const double trial=epsilon;
      Access::integrator(s).evolve(z,h,trial,logger);
      double energy=h.H(z);
      if(std::isnan(energy)) energy=std::numeric_limits<double>::infinity();
      const double delta=H0-energy;
      const bool first=probes_==0;
      bool done=false;
      if(first) direction_=delta>std::log(0.8)?1:-1;
      else if((direction_==1 && !(delta>std::log(0.8))) ||
              (direction_==-1 && !(delta<std::log(0.8)))) done=true;
      ++probes_;
      ps_state_trace::emit(ps_state_trace::active?ps_state_trace::active->iteration:0,
          ps_state_trace::stepsize_probe,static_cast<double>(probes_),0,done?1:0,trial,delta,
          ps_state_trace::missing,static_cast<double>(direction_));
      static_cast<Point&>(z)=*base_;
      if(done) { base_.reset(); probes_=0; direction_=0; return; }
      if(!first) {
        epsilon=direction_==1?2.0*epsilon:0.5*epsilon;
        if(epsilon>1e7) throw std::runtime_error("Posterior is improper. Please check your model.");
        if(epsilon==0) throw std::runtime_error("No acceptably small step size could be found. Perhaps the posterior is not continuous?");
      }
    }
  }
  void save(ps_state::Encoder& e) const {
    e.u64(active());
    if(!active()) return;
    e.u64(magic); e.u64(1); e.u64(probes_); e.u64(direction_+1); point(e,*base_);
  }
  void restore(ps_state::Decoder& d,Sampler& s,const Eigen::VectorXd& position,size_t n) {
    if(!d.count(1)) return;
    if(d.u64()!=magic || d.u64()!=1) throw std::invalid_argument("Invalid step-size search version");
    probes_=d.count(4096); direction_=static_cast<int>(d.count(2))-1;
    if((probes_==0)!=(direction_==0)) throw std::invalid_argument("Invalid step-size search direction");
    base_.emplace(n); point(d,*base_,n);
    if(!base_->q.allFinite() || !(base_->q.array()==position.array()).all())
      throw std::invalid_argument("Step-size search position mismatch");
    static_cast<Point&>(s.z())=*base_;
  }
};
} // namespace ps
