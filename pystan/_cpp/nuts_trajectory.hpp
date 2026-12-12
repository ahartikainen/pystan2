// GPL-3.0-only. Explicit depth-first continuation of Stan 2.40 multinomial
// NUTS. Only full leapfrog boundaries are suspendable; subtree merges and
// their RNG decisions run atomically immediately after each leaf.
#pragma once
#include "static_state_access.hpp"
#include "state_codec.hpp"
#include "state_trace.hpp"
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <Eigen/Core>
#include <algorithm>
#include <optional>
#include <vector>

namespace ps {
template<class Sampler, class Point> class NutsTrajectory {
  using Access = StaticStateAccess<Sampler>;
  using Vec = Eigen::VectorXd;
  struct Subtree {
    Point proposal;
    Vec sharp_beg, sharp_end, rho, p_beg, p_end;
    double weight= -std::numeric_limits<double>::infinity();
    explicit Subtree(size_t n) : proposal(n), sharp_beg(n), sharp_end(n),
        rho(Vec::Zero(n)), p_beg(n), p_end(n) {}
  };
  struct Frame { int depth; std::optional<Subtree> left; };
  struct Flight {
    Point fwd,bck,sample;
    Vec sharp_fwd,sharp_bck,rho;
    double H0=0, weight=0, metro=0;
    size_t cursor=0;
    int depth=0, sign=0;
    bool ready=false, divergent=false;
    std::vector<Frame> stack;
    explicit Flight(size_t n) : fwd(n), bck(n), sample(n), sharp_fwd(n), sharp_bck(n),rho(n) {}
  };
  std::optional<Flight> flight_;
  static constexpr uint64_t magic=0x50534e555453464cULL;
  static void raw(ps_state::Encoder& e,const Vec& v) {
    e.u64(v.size()); for (Eigen::Index i=0;i<v.size();++i) e.ieee(v[i]);
  }
  static void raw(ps_state::Decoder& d,Vec& v,size_t n) {
    if (d.count(n)!=n || n>d.remaining/8) throw std::invalid_argument("Wrong NUTS vector length");
    v.resize(n); for(size_t i=0;i<n;++i) v[i]=d.ieee();
  }
  static void point(ps_state::Encoder& e,const Point& p) {
    raw(e,p.q); raw(e,p.p); raw(e,p.g); e.ieee(p.V);
  }
  static void point(ps_state::Decoder& d,Point& p,size_t n) {
    raw(d,p.q,n); raw(d,p.p,n); raw(d,p.g,n); p.V=d.ieee();
  }
  static void subtree(ps_state::Encoder& e,const Subtree& t) {
    point(e,t.proposal); raw(e,t.sharp_beg); raw(e,t.sharp_end); raw(e,t.rho);
    raw(e,t.p_beg); raw(e,t.p_end); e.ieee(t.weight);
  }
  static void subtree(ps_state::Decoder& d,Subtree& t,size_t n) {
    point(d,t.proposal,n); raw(d,t.sharp_beg,n); raw(d,t.sharp_end,n); raw(d,t.rho,n);
    raw(d,t.p_beg,n); raw(d,t.p_end,n); t.weight=d.ieee();
  }
  template<class Sample,class Logger,class Rng>
  void initialize(Sampler& s,Sample& current,Logger& logger,Rng& rng) {
    s.sample_stepsize(); s.seed(current.cont_params());
    auto& h=Access::hamiltonian(s); auto& z=s.z();
    h.sample_p(z,rng); h.init(z,logger);
    flight_.emplace(z.q.size()); auto& f=*flight_;
    f.fwd=static_cast<const Point&>(z); f.bck=f.fwd; f.sample=f.fwd;
    f.sharp_fwd=h.dtau_dp(z); f.sharp_bck=f.sharp_fwd;
    f.rho=z.p.transpose(); f.H0=h.H(z);
  }
  void start_expansion(Sampler& s) {
    auto& f=*flight_;
    f.sign=Access::uniform(s)>0.5?1:-1;
    static_cast<Point&>(s.z())=f.sign>0?f.fwd:f.bck;
    for (int d=f.depth;d>0;--d) f.stack.push_back(Frame{d,std::nullopt});
  }
  bool merge(Sampler& s,Subtree& left,Subtree& right,int depth) {
    auto& f=*flight_;
    double combined=stan::math::log_sum_exp(left.weight,right.weight);
    double weight=stan::math::log_sum_exp(-std::numeric_limits<double>::infinity(),combined);
    if (right.weight>combined) left.proposal=right.proposal;
    else {
      double accept_prob=std::exp(right.weight-combined);
      if (Access::uniform(s)<accept_prob) left.proposal=right.proposal;
    }
    Vec rho_subtree=left.rho+right.rho;
    Vec rho=Vec::Zero(left.rho.size()); rho+=rho_subtree;
    bool persist=s.compute_criterion(left.sharp_beg,right.sharp_end,rho_subtree);
    rho_subtree=left.rho+right.p_beg;
    persist &= s.compute_criterion(left.sharp_beg,right.sharp_beg,rho_subtree);
    rho_subtree=right.rho+left.p_end;
    persist &= s.compute_criterion(left.sharp_end,right.sharp_end,rho_subtree);
    ps_state_trace::tree(ps_state_trace::nuts_subtree,depth,f.cursor,persist,f.divergent);
    left.rho=std::move(rho); left.weight=weight;
    left.sharp_end=std::move(right.sharp_end); left.p_end=std::move(right.p_end);
    return persist;
  }
  void finish_expansion(Sampler& s,Subtree& t,bool valid) {
    auto& f=*flight_;
    ps_state_trace::tree(ps_state_trace::nuts_expansion,f.depth,f.cursor,valid,f.divergent);
    if (!valid) { f.ready=true; f.sign=0; f.stack.clear(); return; }
    ++f.depth;
    if (t.weight>f.weight) f.sample=t.proposal;
    else {
      double accept_prob=std::exp(t.weight-f.weight);
      if (Access::uniform(s)<accept_prob) f.sample=t.proposal;
    }
    f.weight=stan::math::log_sum_exp(f.weight,t.weight);
    // These are the same three no-U-turn checks and vector-addition order
    // as the outer loop of base_nuts::transition, including both cross edges.
    bool persist;
    if (f.sign>0) {
      Vec rho_bck=f.rho, rho_fwd=t.rho;
      Vec p_bck_fwd=f.fwd.p, sharp_bck_fwd=f.sharp_fwd;
      f.fwd=static_cast<const Point&>(s.z()); f.sharp_fwd=t.sharp_end;
      f.rho=rho_bck+rho_fwd;
      persist=s.compute_criterion(f.sharp_bck,f.sharp_fwd,f.rho);
      Vec extended=rho_bck+t.p_beg;
      persist &= s.compute_criterion(f.sharp_bck,t.sharp_beg,extended);
      extended=rho_fwd+p_bck_fwd;
      persist &= s.compute_criterion(sharp_bck_fwd,f.sharp_fwd,extended);
    } else {
      Vec rho_bck=t.rho, rho_fwd=f.rho;
      Vec p_fwd_bck=f.bck.p, sharp_fwd_bck=f.sharp_bck;
      f.bck=static_cast<const Point&>(s.z()); f.sharp_bck=t.sharp_end;
      f.rho=rho_bck+rho_fwd;
      persist=s.compute_criterion(f.sharp_bck,f.sharp_fwd,f.rho);
      Vec extended=rho_bck+p_fwd_bck;
      persist &= s.compute_criterion(f.sharp_bck,sharp_fwd_bck,extended);
      extended=rho_fwd+t.p_beg;
      persist &= s.compute_criterion(t.sharp_beg,f.sharp_fwd,extended);
    }
    ps_state_trace::tree(ps_state_trace::nuts_criterion,f.depth,f.cursor,persist,f.divergent);
    f.ready=!persist || f.depth>=s.get_max_depth(); f.sign=0;
  }
  template<class Logger> void leaf(Sampler& s,Logger& logger) {
    auto& f=*flight_;
    if (!f.sign) start_expansion(s);
    auto& h=Access::hamiltonian(s); auto& z=s.z();
    Access::integrator(s).evolve(z,h,f.sign*s.get_current_stepsize(),logger);
    ++f.cursor;
    double energy=h.H(z);
    if (std::isnan(energy)) energy=std::numeric_limits<double>::infinity();
    if (energy-f.H0>s.get_max_delta()) f.divergent=true;
    ps_state_trace::trajectory_step(f.cursor,f.sign*s.get_current_stepsize(),energy,f.H0,f.divergent);
    Subtree t(z.q.size());
    t.weight=stan::math::log_sum_exp(t.weight,f.H0-energy);
    if (f.H0-energy>0) f.metro+=1; else f.metro+=std::exp(f.H0-energy);
    t.proposal=static_cast<const Point&>(z); t.sharp_beg=h.dtau_dp(z); t.sharp_end=t.sharp_beg;
    t.rho+=z.p; t.p_beg=z.p; t.p_end=t.p_beg;
    if (f.divergent) { finish_expansion(s,t,false); return; }
    while (!f.stack.empty()) {
      auto& frame=f.stack.back(); int depth=frame.depth;
      if (!frame.left) {
        frame.left=std::move(t);
        for (int d=depth-1;d>0;--d) f.stack.push_back(Frame{d,std::nullopt});
        return;
      }
      bool valid=merge(s,*frame.left,t,depth);
      t=std::move(*frame.left); f.stack.pop_back();
      if (!valid) { finish_expansion(s,t,false); return; }
    }
    finish_expansion(s,t,true);
  }
 public:
  bool active() const noexcept { return flight_.has_value(); }
  bool ready() const noexcept { return flight_ && flight_->ready; }
  size_t cursor() const noexcept { return flight_?flight_->cursor:0; }
  template<class Sample,class Logger,class Rng>
  void advance(Sampler& s,Sample& current,Logger& logger,Rng& rng,size_t count) {
    if (!count) throw std::invalid_argument("NUTS leapfrog count must be positive");
    if (!active()) initialize(s,current,logger,rng);
    while(count-- && !ready()) leaf(s,logger);
  }
  template<class Sample,class Logger,class Rng>
  Sample finish(Sampler& s,Sample& current,Logger& logger,Rng& rng) {
    if (!active()) throw std::logic_error("No in-flight NUTS trajectory");
    advance(s,current,logger,rng,(std::numeric_limits<size_t>::max)());
    auto& f=*flight_;
    s.depth_=f.depth; s.n_leapfrog_=static_cast<int>(f.cursor); s.divergent_=f.divergent;
    double accept=f.metro/static_cast<double>(f.cursor);
    static_cast<Point&>(s.z())=f.sample;
    s.energy_=Access::hamiltonian(s).H(s.z());
    Sample result(s.z().q,-s.z().V,accept);
    flight_.reset(); return result;
  }
  void save(ps_state::Encoder& e,const Sampler& s) const {
    if (!active()) return;
    const auto& f=*flight_;
    e.u64(magic); e.u64(1); e.u64(f.cursor); e.u64(f.depth);
    e.u64(f.sign+1); e.u64(f.ready); e.u64(f.divergent);
    e.ieee(s.get_current_stepsize()); e.ieee(f.H0); e.ieee(f.weight); e.ieee(f.metro);
    point(e,f.fwd); point(e,f.bck); point(e,f.sample); point(e,s.z());
    raw(e,f.sharp_fwd); raw(e,f.sharp_bck); raw(e,f.rho);
    e.u64(f.stack.size());
    for (const auto& frame:f.stack) {
      e.u64(frame.depth); e.u64(frame.left.has_value());
      if(frame.left) subtree(e,*frame.left);
    }
  }
  template<class Sample>
  void restore(ps_state::Decoder& d,Sampler& s,Sample&,size_t n) {
    if(d.u64()!=magic || d.u64()!=1) throw std::invalid_argument("Invalid NUTS flight version");
    flight_.emplace(n); auto& f=*flight_;
    int max_depth=s.get_max_depth();
    f.cursor=d.count((size_t(1)<<max_depth)-1); f.depth=static_cast<int>(d.count(max_depth));
    f.sign=static_cast<int>(d.count(2))-1; f.ready=d.count(1); f.divergent=d.count(1);
    double epsilon=d.ieee(), nominal=s.get_nominal_stepsize(), jitter=s.get_stepsize_jitter();
    if(!f.cursor || !(epsilon>=nominal*(1-jitter) && epsilon<=nominal*(1+jitter)) ||
        (f.ready && f.sign) || (!f.ready && f.depth>=max_depth) || (f.divergent && !f.ready))
      throw std::invalid_argument("Invalid NUTS flight cursor or step size");
    size_t completed=(size_t(1)<<f.depth)-1;
    if (!f.ready && ((!f.sign && f.cursor!=completed) ||
        (f.sign && (f.cursor<=completed || f.cursor>=completed+(size_t(1)<<f.depth)))))
      throw std::invalid_argument("Invalid NUTS expansion cursor");
    if (f.ready && f.cursor<completed) throw std::invalid_argument("Invalid completed NUTS depth");
    f.H0=d.ieee(); f.weight=d.ieee(); f.metro=d.ieee();
    point(d,f.fwd,n); point(d,f.bck,n); point(d,f.sample,n); point(d,s.z(),n);
    raw(d,f.sharp_fwd,n); raw(d,f.sharp_bck,n); raw(d,f.rho,n);
    size_t frames=d.count(max_depth);
    if (frames!=(f.sign?static_cast<size_t>(f.depth):0))
      throw std::invalid_argument("Wrong NUTS stack depth");
    for(size_t i=0;i<frames;++i) {
      int depth=static_cast<int>(d.count(max_depth));
      bool left=d.count(1);
      if(depth!=f.depth-static_cast<int>(i) || left!=bool((f.cursor-completed)&(size_t(1)<<(depth-1))))
        throw std::invalid_argument("Invalid NUTS recursion frame");
      f.stack.push_back(Frame{depth,std::nullopt});
      if(left) { f.stack.back().left.emplace(n); subtree(d,*f.stack.back().left,n); }
    }
    Access::epsilon(s,epsilon);
  }
};
} // namespace ps
