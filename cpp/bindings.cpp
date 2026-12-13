// GPL-3.0-only. Small pybind11 bridge, intentionally independent of Stan headers.
#include "abi.h"
#include "state_trace.hpp"
#include "history_layout.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace py = pybind11;
namespace {
struct Cancel {
  std::atomic<bool> flag{false};
  std::atomic<bool> observed{false};
  std::mutex mutex;
  std::condition_variable cv;
  bool gated = false, waiting = false, unlimited = false;
  size_t permits = 0, passed = 0;
  void request() {
    { std::lock_guard<std::mutex> lock(mutex); flag.store(true); }
    cv.notify_all();
  }
  static int check(void* p) noexcept {
    auto& self = *static_cast<Cancel*>(p);
    if (!self.flag.load()) return 0;
    self.observed.store(true);
    return 1;
  }
  // No Python objects or GIL while suspended.
  static int boundary(void* p) noexcept {
    auto& self = *static_cast<Cancel*>(p);
    try {
      std::unique_lock<std::mutex> lock(self.mutex);
      if (!self.unlimited && !self.permits && !self.flag.load()) {
        self.waiting = true;
        self.cv.wait(lock, [&]{ return self.unlimited || self.permits || self.flag.load(); });
        self.waiting = false;
      }
      if (check(p)) return 1;
      if (!self.unlimited) --self.permits;
      ++self.passed;
      return 0;
    } catch (...) { return 1; }
  }
  void enable_pause() { gated = true; }
  py::tuple pause_status() {
    std::lock_guard<std::mutex> lock(mutex);
    return py::make_tuple(passed, waiting);
  }
  void grant(size_t n) {
    { std::lock_guard<std::mutex> lock(mutex);
      if (!n || !waiting || flag.load()) throw std::runtime_error("Session is not paused");
      permits = n; waiting = false;
    }
    cv.notify_all();
  }
  void release_all() {
    { std::lock_guard<std::mutex> lock(mutex); unlimited = true; waiting = false; }
    cv.notify_all();
  }
};

// A history sink is written by the service thread. Readers copy only complete
// rows under the mutex, so vector reallocation cannot invalidate their reads.
// This object is owned by the bridge, never by the plugin or a Python callback.
struct History {
  std::mutex mutex;
  size_t width = 0, max_rows = 0, count = 0;
  std::vector<double> values;
  // Optional caller-owned, writable C-contiguous float64 array. Library::run
  // keeps the Python owner alive until all native callbacks have returned.
  double* mapped = nullptr;
  size_t mapped_rows = 0, mapped_width = 0;
  bool disk_backed = false;
  py::object mapped_owner; // assigned and destroyed with the GIL held
  void configure(size_t w, size_t limit) {
    std::lock_guard<std::mutex> lock(mutex);
    if (disk_backed && (mapped_width != w || mapped_rows != limit))
      throw std::invalid_argument("History buffer shape does not match native service");
    width = w;
    max_rows = limit;
    count = 0;
    values.clear();
  }
  static int append(void* arg, const double* row, size_t n) noexcept {
    auto& h = *static_cast<History*>(arg);
    try {
      std::lock_guard<std::mutex> lock(h.mutex);
      if (!row || n != h.width || h.count >= h.max_rows) return 1;
      if (h.disk_backed) std::copy(row, row+n, h.mapped+h.count*h.width);
      else h.values.insert(h.values.end(), row, row+n);
      ++h.count;
      return 0;
    } catch (...) { return 1; }
  }
  py::array_t<double> since(size_t start, size_t limit = std::numeric_limits<size_t>::max()) {
    std::lock_guard<std::mutex> lock(mutex);
    if (start > count) throw py::value_error("History offset exceeds published rows");
    const size_t stop = start + std::min(count-start, limit);
    py::array_t<double> out(py::array::ShapeContainer{
        static_cast<py::ssize_t>(stop-start), static_cast<py::ssize_t>(width)});
    if (start != stop) {
      if (disk_backed) std::copy(mapped+start*width, mapped+stop*width, out.mutable_data());
      else std::copy(values.begin()+start*width, values.begin()+stop*width, out.mutable_data());
    }
    return out;
  }
};

// A release store publishes each complete draw row; history is separate because
// optimizers reuse their final-point buffer and ADVI has a diagnostic writer.
struct Progress {
  std::atomic<size_t> started{0}, saved{0};
  History history, trace;
  // One writer per chain. Allocate before execution and read after joining.
  size_t warmup_iterations = 0, warmup_rows = 0;
  double first_iteration = 0.0, sampling_start = 0.0;
  std::vector<double> draw_completed;
  static double now() noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void enable_draw_timing(size_t warmup, size_t saved_warmup, size_t samples) {
    if (!samples || started.load() || saved.load() || !draw_completed.empty() ||
        saved_warmup > std::numeric_limits<size_t>::max() - samples)
      throw py::value_error("Invalid draw timing setup");
    warmup_iterations = warmup;
    warmup_rows = saved_warmup;
    draw_completed.resize(samples, -1.0);
  }
  py::tuple draw_timing() const {
    if (draw_completed.empty() || saved.load(std::memory_order_acquire) != warmup_rows + draw_completed.size())
      throw py::value_error("Draw timing requires a complete native chain");
    py::array_t<double> times(draw_completed.size());
    std::copy(draw_completed.begin(), draw_completed.end(), times.mutable_data());
    return py::make_tuple(first_iteration, sampling_start, times);
  }
  static void publish(void* p, int kind, size_t value) noexcept {
    auto& self = *static_cast<Progress*>(p);
    if (!self.draw_completed.empty()) {
      if (kind == 0 && value == 1) self.first_iteration = now();
      if (kind == 0 && value > self.warmup_iterations && value - self.warmup_iterations == 1)
        self.sampling_start = self.warmup_iterations ? now() : self.first_iteration;
      if (kind == 1 && value > self.warmup_rows && value - self.warmup_rows <= self.draw_completed.size())
        self.draw_completed[value - self.warmup_rows - 1] = now();
    }
    (kind == 0 ? self.started : self.saved).store(value, std::memory_order_release);
  }
  py::tuple snapshot() const {
    return py::make_tuple(started.load(std::memory_order_acquire),
                          saved.load(std::memory_order_acquire));
  }
  py::array_t<double> history_since(size_t start, size_t limit) { return history.since(start, limit); }
  py::array_t<double> trace_since(size_t start, size_t limit) { return trace.since(start, limit); }
};

using Model = std::unique_ptr<void, decltype(&ps_destroy)>;
using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;

class BoundModel {
  Model model_;
  decltype(&ps_evaluate) evaluate_;
  decltype(&ps_log_prob) log_prob_;
  decltype(&ps_hvp) hvp_;
  decltype(&ps_third_product) third_;
  decltype(&ps_unconstrain) unconstrain_;
  decltype(&ps_unconstrain_array) unconstrain_array_;
  decltype(&ps_constrain) constrain_;
  decltype(&ps_num_constrained) num_constrained_;
  std::mutex mutex_;
  void check(const Vector& x, size_t n) const {
    if (x.ndim() != 1 || static_cast<size_t>(x.size()) != n)
      throw py::value_error("Wrong parameter vector shape");
  }
  template<class F> void call(F f) {
    std::array<char, 65536> error;
    error[0] = '\0';
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = f(error.data(), error.size());
    }
    if (code != 0) throw std::runtime_error(error.data());
  }
 public:
  const std::string metadata;
  const size_t num_params;
  const int derivative_order;
  BoundModel(Model m, decltype(&ps_metadata) meta, decltype(&ps_num_params) count,
             decltype(&ps_num_constrained) nc, decltype(&ps_evaluate) ev, decltype(&ps_log_prob) lp,
             decltype(&ps_hvp) hv, decltype(&ps_third_product) third, int order,
             decltype(&ps_unconstrain) unc, decltype(&ps_unconstrain_array) unca,
             decltype(&ps_constrain) con)
      : model_(std::move(m)), evaluate_(ev), log_prob_(lp), hvp_(hv), third_(third), unconstrain_(unc), unconstrain_array_(unca),
        constrain_(con), num_constrained_(nc), metadata(meta(model_.get())),
        num_params(count(model_.get())), derivative_order(order) {}
  size_t num_constrained(bool tp, bool gq) const {
    return num_constrained_(model_.get(), tp, gq);
  }
  double log_prob(const Vector& x, bool propto, bool jacobian) {
    check(x, num_params);
    double lp;
    const auto* xp = x.data();
    call([&](char* error, size_t cap) {
      return log_prob_(model_.get(), xp, num_params, propto, jacobian, &lp, error, cap);
    });
    return lp;
  }
  double gradient_into(const Vector& x, bool propto, bool jacobian, py::array out) {
    check(x, num_params);
    if (out.ndim() != 1 || static_cast<size_t>(out.size()) != num_params ||
        !out.dtype().is(py::dtype::of<double>()) || !(out.flags() & py::array::c_style) || !out.writeable())
      throw py::value_error("out must be a writable contiguous float64 parameter vector");
    const auto* xp = x.data();
    auto* gp = static_cast<double*>(out.mutable_data());
    double lp;
    call([&](char* error, size_t cap) {
      return evaluate_(model_.get(), xp, num_params, propto, jacobian, &lp, gp, nullptr, 0, error, cap);
    });
    return lp;
  }
  // One GIL release, model lock and buffer allocation for a whole batch.
  py::object batch(const Vector& x, bool propto, bool jacobian, bool gradient) {
    if (x.ndim() != 2 || static_cast<size_t>(x.shape(1)) != num_params)
      throw py::value_error("Expected a (points, unconstrained parameters) array");
    auto rows = x.shape(0);
    py::array_t<double> lp(rows);
    py::array_t<double> grad(py::array::ShapeContainer{gradient ? rows : 0, static_cast<py::ssize_t>(num_params)});
    const auto* xp = x.data(); auto* values = lp.mutable_data(); auto* gp = grad.mutable_data();
    call([&](char* error, size_t cap) {
      for (py::ssize_t i = 0; i < rows; ++i) {
        int code = gradient ? evaluate_(model_.get(), num_params ? xp+i*num_params : xp, num_params,
                          propto, jacobian, values+i, num_params ? gp+i*num_params : gp, nullptr, 0, error, cap)
                            : log_prob_(model_.get(), num_params ? xp+i*num_params : xp, num_params,
                          propto, jacobian, values+i, error, cap);
        if (code) return code;
      }
      return 0;
    });
    if (gradient) return py::make_tuple(lp, grad);
    return lp;
  }
  py::tuple evaluate(const Vector& x, bool propto, bool jacobian, bool hessian, int method) {
    check(x, num_params);
    py::array_t<double> grad(num_params);
    auto n = static_cast<py::ssize_t>(num_params);
    py::array_t<double> hess(py::array::ShapeContainer{hessian ? n : 0, hessian ? n : 0});
    double lp;
    const auto* xp = x.data(); auto* gp = grad.mutable_data();
    auto* hp = hessian ? hess.mutable_data() : nullptr;
    call([&](char* error, size_t cap) {
      return evaluate_(model_.get(), xp, num_params, propto, jacobian, &lp, gp, hp, method, error, cap);
    });
    if (hessian) return py::make_tuple(lp, grad, hess);
    return py::make_tuple(lp, grad);
  }
  py::tuple hvp(const Vector& x, const Vector& v, bool propto, bool jacobian, int method) {
    check(x, num_params); check(v, num_params);
    py::array_t<double> product(num_params);
    double lp;
    auto* out = product.mutable_data();
    const auto* xp = x.data(); const auto* vp = v.data();
    call([&](char* error, size_t cap) {
      return hvp_(model_.get(), xp, vp, num_params, propto, jacobian, method, &lp, out, error, cap);
    });
    return py::make_tuple(lp, product);
  }
  void check_third() const {
    if (!third_ || derivative_order < 3)
      throw py::value_error("Recompile with derivatives='third' for third-order autodiff");
  }
  py::tuple third_product(const Vector& x, const Vector& u, const Vector& v,
                         bool propto, bool jacobian) {
    check_third(); check(x, num_params); check(u, num_params); check(v, num_params);
    py::array_t<double> gradient(num_params), product(num_params);
    double lp;
    auto* gp = gradient.mutable_data(); auto* tp = product.mutable_data();
    const auto* xp = x.data(); const auto* up = u.data(); const auto* vp = v.data();
    call([&](char* error, size_t cap) {
      return third_(model_.get(), xp, up, vp, num_params, propto, jacobian,
                    &lp, gp, tp, error, cap);
    });
    return py::make_tuple(lp, gradient, product);
  }
  // Hessians at multiple positions. Allocate the final NumPy buffers once;
  // no Python calls or per-row GIL/lock transitions inside the loop.
  py::tuple hessian_batch(const Vector& x, bool propto, bool jacobian, int method) {
    if (x.ndim() != 2 || static_cast<size_t>(x.shape(1)) != num_params)
      throw py::value_error("Expected a (points, unconstrained parameters) array");
    const auto rows = x.shape(0), n = static_cast<py::ssize_t>(num_params);
    py::array_t<double> values(rows);
    py::array_t<double> gradients(py::array::ShapeContainer{rows, n});
    py::array_t<double> hessians(py::array::ShapeContainer{rows, n, n});
    const auto* xp = x.data(); auto* lp = values.mutable_data();
    auto* gp = gradients.mutable_data(); auto* hp = hessians.mutable_data();
    call([&](char* error, size_t cap) {
      for (py::ssize_t i = 0; i < rows; ++i) {
        const auto offset = static_cast<size_t>(i) * num_params;
        int code = evaluate_(model_.get(), num_params ? xp+offset : xp, num_params,
                             propto, jacobian, lp+i, num_params ? gp+offset : gp,
                             num_params ? hp+offset*num_params : nullptr, method, error, cap);
        if (code) return code;
      }
      return 0;
    });
    return py::make_tuple(values, gradients, hessians);
  }
  // Positions and directions can each be a shared vector or a matrix with
  // one row per evaluation. Shared buffers need not be materialized B times.
  py::tuple product_batch(const Vector& x, const Vector& u, const Vector& v,
                         bool propto, bool jacobian, bool third, int method) {
    if (third) check_third();
    py::ssize_t rows = -1;
    auto shape = [&](const Vector& a) {
      if (a.ndim() == 1) { check(a, num_params); return; }
      if (a.ndim() != 2 || static_cast<size_t>(a.shape(1)) != num_params)
        throw py::value_error("Expected a shared parameter vector or a matrix of rows");
      if (rows != -1 && rows != a.shape(0)) throw py::value_error("Batch row counts differ");
      rows = a.shape(0);
    };
    shape(x); shape(u); if (third) shape(v);
    if (rows < 0) throw py::value_error("At least one argument must be a matrix of rows");
    const auto n = static_cast<py::ssize_t>(num_params);
    py::array_t<double> values(rows);
    py::array_t<double> gradients(py::array::ShapeContainer{third ? rows : 0, n});
    py::array_t<double> products(py::array::ShapeContainer{rows, n});
    auto* lp = values.mutable_data(); auto* gp = gradients.mutable_data();
    auto* pp = products.mutable_data();
    const auto* xp = x.data(); const auto* up = u.data(); const auto* vp = v.data();
    const bool bx = x.ndim() == 2, bu = u.ndim() == 2, bv = third && v.ndim() == 2;
    call([&](char* error, size_t cap) {
      for (py::ssize_t i = 0; i < rows; ++i) {
        const auto offset = static_cast<size_t>(i) * num_params;
        const auto* xr = bx && num_params ? xp+offset : xp;
        const auto* ur = bu && num_params ? up+offset : up;
        auto* pr = num_params ? pp+offset : pp;
        int code;
        if (third) {
          const auto* vr = bv && num_params ? vp+offset : vp;
          code = third_(model_.get(), xr, ur, vr, num_params, propto, jacobian,
                        lp+i, num_params ? gp+offset : gp, pr, error, cap);
        } else {
          code = hvp_(model_.get(), xr, ur, num_params, propto, jacobian,
                      method, lp+i, pr, error, cap);
        }
        if (code) return code;
      }
      return 0;
    });
    if (third) return py::make_tuple(values, gradients, products);
    return py::make_tuple(values, products);
  }
  // Columns of D_u H: contract with a basis direction without allocating
  // either an identity matrix or a rank-three tensor. Preserve index order.
  py::array_t<double> third_columns(const Vector& x, const Vector& u,
                                    const py::sequence& indices, bool propto, bool jacobian) {
    check_third(); check(x, num_params); check(u, num_params);
    std::vector<size_t> cols;
    cols.reserve(indices.size());
    for (auto item : indices) {
      auto index = item.cast<py::ssize_t>();
      if (index < 0 || static_cast<size_t>(index) >= num_params)
        throw py::index_error("Hessian index out of bounds");
      cols.push_back(static_cast<size_t>(index));
    }
    const auto nc = cols.size();
    py::array_t<double> result(py::array::ShapeContainer{
      static_cast<py::ssize_t>(num_params), static_cast<py::ssize_t>(nc)});
    const auto* xp = x.data(); const auto* up = u.data(); auto* dst = result.mutable_data();
    std::vector<double> basis(num_params, 0.0), gradient(num_params), product(num_params);
    call([&](char* error, size_t cap) {
      for (size_t j = 0; j < nc; ++j) {
        const auto c = cols[j]; basis[c] = 1.0; double lp;
        int code = third_(model_.get(), xp, up, basis.data(), num_params, propto, jacobian,
                          &lp, gradient.data(), product.data(), error, cap);
        basis[c] = 0.0;
        if (code) return code;
        for (size_t i = 0; i < num_params; ++i) dst[i*nc+j] = product[i];
      }
      return 0;
    });
    return result;
  }
  // Multiple directions at one position: one lock and GIL release, no
  // dense Hessian. The model ABI is unchanged; each call uses ps_hvp.
  py::tuple hvp_batch(const Vector& x, const Vector& directions, bool propto,
                      bool jacobian, int method) {
    check(x, num_params);
    if (directions.ndim() != 2 || static_cast<size_t>(directions.shape(1)) != num_params)
      throw py::value_error("Expected a (directions, unconstrained parameters) array");
    const auto rows = directions.shape(0);
    py::array_t<double> lp(rows);
    py::array_t<double> products(py::array::ShapeContainer{rows, static_cast<py::ssize_t>(num_params)});
    const auto* xp = x.data(); const auto* vp = directions.data();
    auto* lps = lp.mutable_data(); auto* hp = products.mutable_data();
    call([&](char* error, size_t cap) {
      for (py::ssize_t i = 0; i < rows; ++i) {
        const auto offset = static_cast<size_t>(i) * num_params;
        int code = hvp_(model_.get(), xp, num_params ? vp+offset : vp, num_params,
                       propto, jacobian, method, lps+i, num_params ? hp+offset : hp, error, cap);
        if (code) return code;
      }
      return 0;
    });
    return py::make_tuple(lp, products);
  }
  // Selected basis directions with optional selected rows or diagonal only.
  // Workspace is two vectors, even when requesting a D-dimensional diagonal.
  py::array_t<double> hvp_columns(const Vector& x, const py::sequence& columns,
                                 const py::object& rows, bool diagonal, bool propto,
                                 bool jacobian, int method) {
    check(x, num_params);
    auto indices = [&](const py::sequence& seq) {
      std::vector<size_t> out;
      out.reserve(seq.size());
      for (auto item : seq) {
        auto index = item.cast<py::ssize_t>();
        if (index < 0 || static_cast<size_t>(index) >= num_params)
          throw py::index_error("Hessian index out of bounds");
        out.push_back(static_cast<size_t>(index));
      }
      return out;
    };
    const auto cols = indices(columns);
    const bool all_rows = rows.is_none();
    if (diagonal && !all_rows) throw py::value_error("Diagonal cannot select rows");
    const auto selected = all_rows ? std::vector<size_t>{} : indices(rows.cast<py::sequence>());
    const auto nr = all_rows ? num_params : selected.size();
    const auto nc = cols.size();
    py::array_t<double> result = diagonal
        ? py::array_t<double>(static_cast<py::ssize_t>(nc))
        : py::array_t<double>(py::array::ShapeContainer{static_cast<py::ssize_t>(nr), static_cast<py::ssize_t>(nc)});
    auto* dst = result.mutable_data(); const auto* xp = x.data();
    std::vector<double> direction(num_params, 0.0), product(num_params);
    call([&](char* error, size_t cap) {
      for (size_t j = 0; j < nc; ++j) {
        const auto c = cols[j];
        direction[c] = 1.0;
        double lp;
        int code = hvp_(model_.get(), xp, direction.data(), num_params, propto,
                        jacobian, method, &lp, product.data(), error, cap);
        direction[c] = 0.0;
        if (code) return code;
        if (diagonal) dst[j] = product[c];
        else for (size_t i = 0; i < nr; ++i)
          dst[i*nc+j] = product[all_rows ? i : selected[i]];
      }
      return 0;
    });
    return result;
  }
  Vector unconstrain(const std::string& json) {
    Vector out(num_params); auto* p = out.mutable_data();
    call([&](char* e, size_t c) { return unconstrain_(model_.get(), json.c_str(), p, num_params, e, c); });
    return out;
  }
  Vector unconstrain_array(const Vector& x) {
    size_t n = num_constrained(false, false); check(x, n);
    Vector out(num_params); auto* p = out.mutable_data(); const auto* xp = x.data();
    call([&](char* e, size_t c) { return unconstrain_array_(model_.get(), xp, n, p, num_params, e, c); });
    return out;
  }
  // Reconstruct unconstrained coordinates from constrained draw rows. This
  // does not retain the original floating-point sampler state.
  py::array_t<double> unconstrain_batch(const Vector& x) {
    auto nc = num_constrained(false, false);
    if (x.ndim() != 2 || static_cast<size_t>(x.shape(1)) != nc)
      throw py::value_error("Expected a (draws, constrained parameters) array");
    const auto rows = x.shape(0), n = static_cast<py::ssize_t>(num_params);
    py::array_t<double> out(py::array::ShapeContainer{rows, n});
    const auto* xp = x.data(); auto* dst = out.mutable_data();
    call([&](char* error, size_t cap) {
      for (py::ssize_t i = 0; i < rows; ++i) {
        int code = unconstrain_array_(model_.get(), nc ? xp+i*nc : xp, nc,
            num_params ? dst+i*num_params : dst, num_params, error, cap);
        if (code) return code;
      }
      return 0;
    });
    return out;
  }
  // Process all constrained draws under one native lock and GIL release.
  // Input is (chain, draw, constrained parameter) in C order; output is
  // (draw, chain, column) in Fortran order, directly usable by StanFit.
  py::array_t<double> generated_batch(const Vector& x,
      const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& seeds) {
    auto nc = num_constrained(false, false);
    auto ng = num_constrained(true, true);
    if (x.ndim() != 3 || static_cast<size_t>(x.shape(2)) != nc ||
        seeds.ndim() != 2 || seeds.shape(0) != x.shape(0) || seeds.shape(1) != x.shape(1))
      throw py::value_error("Expected constrained draws (chain, draw, parameter) and matching seeds");
    auto chains = x.shape(0), rows = x.shape(1);
    py::array_t<double> out(py::array::ShapeContainer{rows, chains, static_cast<py::ssize_t>(ng)},
      py::array::StridesContainer{static_cast<py::ssize_t>(sizeof(double)),
        rows * static_cast<py::ssize_t>(sizeof(double)),
        rows * chains * static_cast<py::ssize_t>(sizeof(double))});
    const auto* xp = x.data(); const auto* sp = seeds.data(); auto* dst = out.mutable_data();
    std::vector<double> theta(num_params), result(ng);
    call([&](char* error, size_t cap) {
      for (py::ssize_t c = 0; c < chains; ++c) {
        for (py::ssize_t i = 0; i < rows; ++i) {
          auto offset = c * rows + i;
          int code = unconstrain_array_(model_.get(), xp + offset*nc, nc,
              theta.data(), num_params, error, cap);
          if (code) return code;
          code = constrain_(model_.get(), theta.data(), num_params, sp[offset],
              static_cast<uint32_t>(c+1), true, true, result.data(), ng, error, cap);
          if (code) return code;
          for (size_t j = 0; j < ng; ++j) dst[j*rows*chains + offset] = result[j];
        }
      }
      return 0;
    });
    return out;
  }
  Vector constrain(const Vector& x, uint32_t seed, uint32_t chain, bool tp, bool gq) {
    check(x, num_params); size_t n = num_constrained(tp, gq);
    Vector out(n); auto* p = out.mutable_data(); const auto* xp = x.data();
    call([&](char* e, size_t c) { return constrain_(model_.get(), xp, num_params, seed, chain, tp, gq, p, n, e, c); });
    return out;
  }
};

// A persistent explicit algorithm has its own data-bound model. Member order
// ensures the algorithm is destroyed before the model it references.
class NativeAlgorithm {
  Model model_;
  std::unique_ptr<void, decltype(&ps_state_destroy)> state_;
  decltype(&ps_state_step) step_;
  decltype(&ps_state_step_trace) step_trace_;
  decltype(&ps_state_evaluate_steps) evaluate_steps_;
  decltype(&ps_state_inspect) inspect_;
  decltype(&ps_state_cursor) cursor_;
  decltype(&ps_state_batch) batch_;
  decltype(&ps_state_export) export_;
  decltype(&ps_state_details) details_;
  decltype(&ps_state_draw) draw_;
  decltype(&ps_state_draw_trace) draw_trace_;
  std::mutex mutex_;
  size_t dimension_;
 public:
  NativeAlgorithm(Model m, void* state, decltype(&ps_state_destroy) destroy,
                  decltype(&ps_state_step) step, decltype(&ps_state_inspect) inspect,
                  decltype(&ps_state_export) save, decltype(&ps_state_details) details,
                  decltype(&ps_state_draw) draw, size_t dimension,
                  decltype(&ps_state_step_trace) step_trace, decltype(&ps_state_draw_trace) draw_trace,
                  decltype(&ps_state_evaluate_steps) evaluate_steps,
                  decltype(&ps_state_cursor) cursor, decltype(&ps_state_batch) batch)
      : model_(std::move(m)), state_(state, destroy), step_(step), step_trace_(step_trace), evaluate_steps_(evaluate_steps), inspect_(inspect),
        cursor_(cursor), batch_(batch), export_(save), details_(details), draw_(draw), draw_trace_(draw_trace), dimension_(dimension) {}
  void step(size_t n) {
    if (!n) throw py::value_error("Step count must be positive");
    std::array<char, 65536> error{};
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = step_(state_.get(), n, error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
  }
 private:
  // The sink only copies bounded scalar rows; it never acquires the GIL.
  struct EvaluationBuffer {
    size_t limit, seen = 0;
    std::vector<double> values;
    explicit EvaluationBuffer(size_t n) : limit(n) {
      if (!n || n > 1000000) throw py::value_error("Invalid native trace budget");
    }
    static int write(void* p, const double* row, size_t width) noexcept {
      auto& b = *static_cast<EvaluationBuffer*>(p);
      if (!row || width != ps_state_trace::width || b.seen == (std::numeric_limits<size_t>::max)()) return -1;
      try {
        if (b.seen++ < b.limit) b.values.insert(b.values.end(), row, row+width);
        return 0;
      } catch (...) { return -1; }
    }
    py::tuple result() const {
      const auto width = static_cast<py::ssize_t>(ps_state_trace::width);
      py::array_t<double> rows({static_cast<py::ssize_t>(values.size()/width), width});
      std::copy(values.begin(), values.end(), rows.mutable_data());
      return py::make_tuple(rows, seen);
    }
  };
 public:
  bool supports_cursor() const noexcept { return cursor_ != nullptr; }
  bool supports_batch() const noexcept { return cursor_ && batch_; }
  py::tuple cursor() {
    if (!cursor_) throw std::runtime_error("Model binary lacks native continuation cursors; rebuild it");
    ps_cursor_info info{};
    std::array<char, 65536> error{};
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = cursor_(state_.get(), &info, error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    return py::make_tuple(info.iteration, info.attempts, info.limit, info.probes, info.flags, info.code);
  }
  py::tuple batch(int mode, size_t n, double interval, size_t limit, Cancel& stop) {
    if (!supports_batch()) throw std::runtime_error("Model binary lacks native continuation batching; rebuild it");
    std::unique_ptr<EvaluationBuffer> buffer;
    if (limit) buffer = std::make_unique<EvaluationBuffer>(limit);
    std::array<char, 65536> error{};
    uint64_t blocks = 0;
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = batch_(state_.get(), mode, n, interval, &Cancel::check, &stop,
                    buffer ? &EvaluationBuffer::write : nullptr, buffer.get(), &blocks,
                    error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    if (buffer) return py::make_tuple(blocks, buffer->result());
    return py::make_tuple(blocks, py::none());
  }
  bool supports_evaluations() const noexcept { return evaluate_steps_ != nullptr; }
  py::object evaluate_steps(size_t n, size_t limit) {
    if (!n) throw py::value_error("Evaluation count must be positive");
    if (!evaluate_steps_) throw std::runtime_error("Model binary lacks Monte Carlo continuation; rebuild it");
    std::unique_ptr<EvaluationBuffer> buffer;
    if (limit) buffer = std::make_unique<EvaluationBuffer>(limit);
    std::array<char, 65536> error{};
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = evaluate_steps_(state_.get(), n, buffer ? &EvaluationBuffer::write : nullptr,
                             buffer.get(), error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    if (buffer) return buffer->result();
    return py::none();
  }
  bool supports_trace(bool sampling) const noexcept {
    return sampling ? draw_trace_ != nullptr : step_trace_ != nullptr;
  }
  py::tuple step_trace(size_t n, size_t limit) {
    if (!n) throw py::value_error("Step count must be positive");
    if (!step_trace_) throw std::runtime_error("Model binary lacks explicit state tracing; rebuild it");
    EvaluationBuffer buffer(limit);
    std::array<char, 65536> error{};
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = step_trace_(state_.get(), n, &EvaluationBuffer::write, &buffer, error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    return buffer.result();
  }
  py::tuple inspect() {
    std::array<char, 65536> error{};
    ps_state_info info{};
    Vector x(dimension_), g(dimension_);
    auto* xp = x.mutable_data(); auto* gp = g.mutable_data();
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      code = inspect_(state_.get(), &info, xp, gp, dimension_, error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    return py::make_tuple(info.iteration, info.evaluations, info.code, info.lp, x, g);
  }
  Vector details() {
    std::array<char, 65536> error{};
    size_t n = 0;
    std::vector<double> values;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      if (details_(state_.get(), nullptr, 0, &n, error.data(), error.size()))
        throw std::runtime_error(error.data());
      if (n > (size_t(1) << 27)) throw std::runtime_error("Invalid state details size");
      values.resize(n);
      if (n && details_(state_.get(), values.data(), n, &n, error.data(), error.size()))
        throw std::runtime_error(error.data());
      if (n != values.size()) throw std::runtime_error("Native details changed during export");
    }
    Vector out(values.size());
    std::copy(values.begin(), values.end(), out.mutable_data());
    return out;
  }
  // The full Fortran-order output owns every chain's disjoint column slice.
  // Accept an existing memory map without forcecast or an intermediate array.
 private:
  void draw_impl(py::array out, py::ssize_t chain_index, uint32_t seed, EvaluationBuffer* trace) {
    if (out.ndim() != 3 || !out.dtype().is(py::dtype::of<double>()) ||
        !(out.flags() & py::array::f_style) || !out.writeable() ||
        out.shape(0) <= 0 || out.shape(2) <= 0 ||
        chain_index < 0 || chain_index >= out.shape(1))
      throw py::value_error("Expected a writable Fortran-order float64 (draw, chain, column) array");
    const auto rows = static_cast<size_t>(out.shape(0));
    const auto cols = static_cast<size_t>(out.shape(2));
    const auto chains = static_cast<size_t>(out.shape(1));
    const auto limit = static_cast<size_t>((std::numeric_limits<py::ssize_t>::max)()) / sizeof(double);
    if (rows > limit/chains/cols) throw py::value_error("Invalid native draw allocation size");
    auto* data = static_cast<double*>(out.mutable_data()) + rows*chain_index;
    if (reinterpret_cast<uintptr_t>(data) % alignof(double))
      throw py::value_error("Unaligned native draw output");
    std::array<char, 65536> error{};
    int code;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      if (trace) {
        code = draw_trace_(state_.get(), seed, data, rows, cols, rows*chains,
                           &EvaluationBuffer::write, trace, error.data(), error.size());
      } else code = draw_(state_.get(), seed, data, rows, cols, rows*chains, error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
  }
 public:
  void draw_into(py::array out, py::ssize_t chain_index, uint32_t seed) {
    draw_impl(out, chain_index, seed, nullptr);
  }
  py::tuple draw_into_trace(py::array out, py::ssize_t chain_index, uint32_t phase, size_t limit) {
    if (!draw_trace_) throw std::runtime_error("Model binary lacks explicit sampler tracing; rebuild it");
    EvaluationBuffer buffer(limit);
    draw_impl(out, chain_index, phase, &buffer);
    return buffer.result();
  }
  py::array_t<double> draw(size_t rows, size_t cols, uint32_t seed) {
    if (!rows || !cols || rows > static_cast<size_t>((std::numeric_limits<py::ssize_t>::max)()) / sizeof(double) / cols)
      throw py::value_error("Invalid native draw allocation size");
    const auto r = static_cast<py::ssize_t>(rows), c = static_cast<py::ssize_t>(cols);
    py::array_t<double> out({r, py::ssize_t(1), c}, {py::ssize_t(8), r*8, r*8});
    draw_into(out, 0, seed);
    return out;
  }
  py::bytes checkpoint() {
    std::array<char, 65536> error{};
    size_t n = 0;
    std::vector<uint8_t> bytes;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex_);
      if (export_(state_.get(), nullptr, 0, &n, error.data(), error.size()))
        throw std::runtime_error(error.data());
      if (!n || n > (size_t(1) << 30)) throw std::runtime_error("Invalid native checkpoint size");
      bytes.resize(n);
      if (export_(state_.get(), bytes.data(), bytes.size(), &n, error.data(), error.size()))
        throw std::runtime_error(error.data());
      if (n != bytes.size()) throw std::runtime_error("Native checkpoint changed during export");
    }
    return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  }
};

class Library {
#ifdef _WIN32
  HMODULE handle_;
#else
  void* handle_;
#endif
  const std::string path_;
  decltype(&ps_create) create_;
  decltype(&ps_destroy) destroy_;
  decltype(&ps_metadata) metadata_;
  decltype(&ps_run) run_;
  int derivative_order_;
  decltype(&ps_adaptation) adaptation_;
  decltype(&ps_num_params) num_params_;
  decltype(&ps_num_constrained) num_constrained_;
  decltype(&ps_evaluate) evaluate_;
  decltype(&ps_log_prob) log_prob_;
  decltype(&ps_hvp) hvp_;
  decltype(&ps_third_product) third_;
  decltype(&ps_unconstrain) unconstrain_;
  decltype(&ps_unconstrain_array) unconstrain_array_;
  decltype(&ps_constrain) constrain_;

  template<class T> T optional_symbol(const char* name) {
#ifdef _WIN32
    auto ptr = GetProcAddress(handle_, name);
#else
    auto ptr = dlsym(handle_, name);
#endif
    return reinterpret_cast<T>(ptr);
  }
  template<class T> T symbol(const char* name) {
    auto ptr = optional_symbol<T>(name);
    if (!ptr) throw std::runtime_error(std::string("Missing native symbol: ") + name);
    return ptr;
  }

  Model model(const std::string& data, uint32_t seed) const {
    std::array<char, 65536> error{};
    Model result(create_(data.c_str(), seed, error.data(), error.size()), destroy_);
    if (!result) throw std::runtime_error(std::string("Stan data/model error: ") + error.data());
    return result;
  }

 public:
  explicit Library(const py::str& path) : path_(path.cast<std::string>()) {
#ifdef _WIN32
    const auto wide = path.cast<std::wstring>();
    handle_ = LoadLibraryExW(wide.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle_) throw std::runtime_error("LoadLibraryExW failed: " + std::to_string(GetLastError()));
#else
    const auto name = path.cast<std::string>();
    handle_ = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) throw std::runtime_error(dlerror());
#endif
    try {
      if (symbol<decltype(&ps_abi_version)>("ps_abi_version")() != PS_ABI_VERSION)
        throw std::runtime_error("Incompatible cached model ABI");
      create_ = symbol<decltype(create_)>("ps_create");
      destroy_ = symbol<decltype(destroy_)>("ps_destroy");
      metadata_ = symbol<decltype(metadata_)>("ps_metadata");
      run_ = symbol<decltype(run_)>("ps_run");
      adaptation_ = symbol<decltype(adaptation_)>("ps_adaptation");
      num_params_ = symbol<decltype(num_params_)>("ps_num_params");
      num_constrained_ = symbol<decltype(num_constrained_)>("ps_num_constrained");
      evaluate_ = symbol<decltype(evaluate_)>("ps_evaluate");
      log_prob_ = symbol<decltype(log_prob_)>("ps_log_prob");
      hvp_ = symbol<decltype(hvp_)>("ps_hvp");
      third_ = optional_symbol<decltype(third_)>("ps_third_product");
      derivative_order_ = symbol<decltype(&ps_derivative_order)>("ps_derivative_order")();
      unconstrain_ = symbol<decltype(unconstrain_)>("ps_unconstrain");
      unconstrain_array_ = symbol<decltype(unconstrain_array_)>("ps_unconstrain_array");
      constrain_ = symbol<decltype(constrain_)>("ps_constrain");
    } catch (...) {
#ifdef _WIN32
      FreeLibrary(handle_);
#else
      dlclose(handle_);
#endif
      throw;
    }
  }
  // Deliberately keep successfully loaded modules resident. Stan/TBB may retain
  // thread-local state or callbacks; unloading a model while threads exist is unsafe.
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;

  const std::string& path() const { return path_; }
  bool supports_state_threads() {
    return optional_symbol<decltype(&ps_state_threads)>("ps_state_threads") != nullptr;
  }

  py::tuple pathfinder_resample(const Vector& ratios, uint32_t seed, size_t draws) {
    if (ratios.ndim() != 1 || ratios.size() == 0 || !draws ||
        draws > static_cast<size_t>((std::numeric_limits<int>::max)()))
      throw py::value_error("Invalid Pathfinder resampling shape");
    auto resample = symbol<decltype(&ps_pathfinder_resample)>("ps_pathfinder_resample");
    py::array_t<uint64_t> indices(draws);
    std::array<char, 65536> logs{}, error{};
    auto* out = indices.mutable_data();
    auto* values = ratios.data();
    const auto count = ratios.size();
    int code;
    {
      py::gil_scoped_release release;
      code = resample(values, count, seed, out, draws,
                      logs.data(), logs.size(), error.data(), error.size());
    }
    if (code) throw std::runtime_error(error.data());
    return py::make_tuple(indices, std::string(logs.data()));
  }

  std::unique_ptr<NativeAlgorithm> algorithm_state(const std::string& data, uint32_t seed,
      const py::dict& settings, const py::object& initial, const py::object& checkpoint) {
    ps_options o{};
#define PS_STATE_FIELD(x) o.x = settings[#x].cast<decltype(o.x)>()
    std::string metric_json;
    o.seed = seed; o.chain = 1;
    o.threads_per_chain = 1;
    if (settings.contains("threads_per_chain")) { PS_STATE_FIELD(threads_per_chain); }
    if (o.threads_per_chain < 1) throw py::value_error("threads_per_chain must be positive");
    if (o.threads_per_chain > 1 && !supports_state_threads())
      throw py::value_error("Rebuild the model for explicit-state threading");
    PS_STATE_FIELD(algorithm);
    if (o.algorithm == 0 || o.algorithm == 9) {
      if (o.algorithm == 9) { PS_STATE_FIELD(int_time); }
      PS_STATE_FIELD(metric); PS_STATE_FIELD(chain); PS_STATE_FIELD(stepsize);
      PS_STATE_FIELD(jitter); PS_STATE_FIELD(max_depth);
      PS_STATE_FIELD(warmup); PS_STATE_FIELD(adapt);
      // For explicit samplers only, reuse the ADVI-only option field.
      if (settings.contains("defer_stepsize_search"))
        o.adapt_iterations = settings["defer_stepsize_search"].cast<bool>() ? 1 : 0;
      PS_STATE_FIELD(delta); PS_STATE_FIELD(gamma); PS_STATE_FIELD(kappa); PS_STATE_FIELD(t0);
      PS_STATE_FIELD(init_buffer); PS_STATE_FIELD(term_buffer); PS_STATE_FIELD(window);
      if (!settings["inverse_metric_json"].is_none()) {
        metric_json = settings["inverse_metric_json"].cast<std::string>();
        o.inverse_metric_json = metric_json.c_str();
      }
    } else if (o.algorithm == 2 || o.algorithm == 3 || o.algorithm == 4) {
      PS_STATE_FIELD(jacobian); PS_STATE_FIELD(history_size);
      PS_STATE_FIELD(init_alpha); PS_STATE_FIELD(tol_obj); PS_STATE_FIELD(tol_rel_obj);
      PS_STATE_FIELD(tol_grad); PS_STATE_FIELD(tol_rel_grad); PS_STATE_FIELD(tol_param);
    } else if (o.algorithm == 8) {
      PS_STATE_FIELD(chain); PS_STATE_FIELD(history_size); PS_STATE_FIELD(elbo_samples);
      PS_STATE_FIELD(init_alpha); PS_STATE_FIELD(tol_obj); PS_STATE_FIELD(tol_rel_obj);
      PS_STATE_FIELD(tol_grad); PS_STATE_FIELD(tol_rel_grad); PS_STATE_FIELD(tol_param);
    } else if (o.algorithm == 5 || o.algorithm == 6) {
      PS_STATE_FIELD(eta); PS_STATE_FIELD(adapt); PS_STATE_FIELD(adapt_iterations);
      PS_STATE_FIELD(grad_samples); PS_STATE_FIELD(elbo_samples); PS_STATE_FIELD(eval_elbo);
    } else throw py::value_error("Unsupported explicit state algorithm");
#undef PS_STATE_FIELD
    // Resolve only when requested. Existing service-specific libraries and
    // small bridge fixtures do not need to implement explicit state symbols.
    auto create = symbol<decltype(&ps_state_create)>("ps_state_create");
    auto destroy = symbol<decltype(&ps_state_destroy)>("ps_state_destroy");
    auto step = symbol<decltype(&ps_state_step)>("ps_state_step");
    auto inspect = symbol<decltype(&ps_state_inspect)>("ps_state_inspect");
    auto save = symbol<decltype(&ps_state_export)>("ps_state_export");
    auto details = symbol<decltype(&ps_state_details)>("ps_state_details");
    auto draw = symbol<decltype(&ps_state_draw)>("ps_state_draw");
    if (initial.is_none() == checkpoint.is_none())
      throw py::value_error("Supply exactly one initial position or checkpoint");
    Vector x;
    std::string bytes;
    if (!initial.is_none()) x = initial.cast<Vector>();
    else bytes = checkpoint.cast<py::bytes>();
    const double* xp = initial.is_none() ? nullptr : x.data();
    const bool vector_shape = !xp || x.ndim() == 1;
    const size_t initial_size = xp ? static_cast<size_t>(x.size()) : 0;
    const uint8_t* bp = checkpoint.is_none() ? nullptr : reinterpret_cast<const uint8_t*>(bytes.data());
    std::array<char, 65536> error{};
    py::gil_scoped_release release;
    auto m = model(data, seed);
    size_t n = num_params_(m.get());
    if (xp && (!vector_shape || initial_size != n))
      throw std::invalid_argument("Wrong explicit algorithm initial shape");
    // Use RAII until ownership transfers to the wrapper, including on an
    // allocation failure. Move the owned model only after creation succeeds.
    std::unique_ptr<void, decltype(destroy)> state(
        create(m.get(), &o, xp, n, bp, bytes.size(), error.data(), error.size()), destroy);
    if (!state) throw std::runtime_error(error.data());
    if (auto threads = optional_symbol<decltype(&ps_state_threads)>("ps_state_threads")) {
      if (threads(state.get()) != o.threads_per_chain)
        throw std::runtime_error("Native state thread configuration mismatch");
    }
    auto result = std::make_unique<NativeAlgorithm>(std::move(m), state.get(), destroy,
                                                     step, inspect, save, details, draw, n,
                                                     optional_symbol<decltype(&ps_state_step_trace)>("ps_state_step_trace"),
                                                     optional_symbol<decltype(&ps_state_draw_trace)>("ps_state_draw_trace"),
                                                     optional_symbol<decltype(&ps_state_evaluate_steps)>("ps_state_evaluate_steps"),
                                                     optional_symbol<decltype(&ps_state_cursor)>("ps_state_cursor"),
                                                     optional_symbol<decltype(&ps_state_batch)>("ps_state_batch"));
    state.release();
    return result;
  }

  std::string describe(const std::string& data, uint32_t seed) const {
    py::gil_scoped_release release;
    auto m = model(data, seed);
    return metadata_(m.get());
  }

  std::unique_ptr<BoundModel> bind(const std::string& data, uint32_t seed) const {
    py::gil_scoped_release release;
    return std::make_unique<BoundModel>(model(data, seed), metadata_, num_params_,
      num_constrained_, evaluate_, log_prob_, hvp_, third_, derivative_order_, unconstrain_, unconstrain_array_, constrain_);
  }

  py::tuple run(const std::string& data, const std::string& init,
                  const py::dict& settings, py::array output, py::ssize_t chain_index,
                  Cancel& cancel, Progress* progress, const py::object& selection) const {
    ps_options o{};
    if (cancel.gated) { o.boundary = &Cancel::boundary; o.boundary_arg = &cancel; }
#define PS_FIELD(x) o.x = settings[#x].cast<decltype(o.x)>()
    PS_FIELD(seed); PS_FIELD(chain); PS_FIELD(warmup); PS_FIELD(samples);
    PS_FIELD(thin); PS_FIELD(save_warmup); PS_FIELD(algorithm); PS_FIELD(adapt);
    PS_FIELD(max_depth); PS_FIELD(init_radius); PS_FIELD(stepsize); PS_FIELD(jitter);
    PS_FIELD(delta); PS_FIELD(gamma); PS_FIELD(kappa); PS_FIELD(t0);
    PS_FIELD(init_buffer); PS_FIELD(term_buffer); PS_FIELD(window);
#undef PS_FIELD
#define PS_OPTION(x) if (settings.contains(#x)) o.x = settings[#x].cast<decltype(o.x)>()
    PS_OPTION(jacobian); PS_OPTION(history_size); PS_OPTION(grad_samples);
    PS_OPTION(elbo_samples); PS_OPTION(iterations); PS_OPTION(adapt_iterations);
    PS_OPTION(eval_elbo); PS_OPTION(calculate_lp); PS_OPTION(init_alpha);
    PS_OPTION(tol_obj); PS_OPTION(tol_rel_obj); PS_OPTION(tol_grad);
    PS_OPTION(tol_rel_grad); PS_OPTION(tol_param); PS_OPTION(eta);
    PS_OPTION(int_time); PS_OPTION(num_paths); PS_OPTION(path_draws);
    o.psis_resample = 1; PS_OPTION(psis_resample);
    o.threads_per_chain = 1; PS_OPTION(threads_per_chain);
    o.save_transformed = 1; PS_OPTION(save_transformed);
    o.save_generated = 1; PS_OPTION(save_generated);
    PS_OPTION(metric);
    if (o.threads_per_chain < 1) throw py::value_error("threads_per_chain must be positive");
#undef PS_OPTION
    if (output.ndim() != 3 || !output.dtype().is(py::dtype::of<double>()) ||
        !(output.flags() & py::array::f_style) || !output.writeable() ||
        chain_index < 0 || chain_index >= output.shape(1) ||
        output.shape(0) <= 0 || output.shape(2) <= 0)
      throw py::value_error("Expected a writable Fortran-order float64 (draw, chain, column) array");
    const auto rows = static_cast<size_t>(output.shape(0));
    const auto cols = static_cast<size_t>(output.shape(2));
    const auto stride = rows * static_cast<size_t>(output.shape(1));
    auto* ptr = static_cast<double*>(output.mutable_data()) + rows * chain_index;
    std::vector<size_t> selected;
    if (!selection.is_none()) {
      auto seq = selection.cast<py::sequence>();
      if (static_cast<size_t>(seq.size()) != cols) throw py::value_error("Wrong number of selected columns");
      selected.reserve(cols);
      for (auto item : seq) selected.push_back(item.cast<size_t>());
    }
    History local_history;
    auto& history = progress ? progress->history : local_history;
    const bool save_history = settings.contains("save_history") && settings["save_history"].cast<bool>();
    py::array history_buffer;
    {
      std::lock_guard<std::mutex> lock(history.mutex);
      history.disk_backed = false;
      history.mapped = nullptr;
      history.mapped_owner = py::none();
      history.count = 0;
      history.width = 0;
      history.max_rows = 0;
      history.values.clear();
    }
    if (settings.contains("history_buffer")) {
      if (!save_history || !py::isinstance<py::array>(settings["history_buffer"]))
        throw py::value_error("History buffer requires save_history and a NumPy array");
      history_buffer = settings["history_buffer"].cast<py::array>();
      if (history_buffer.ndim() != 2 || !history_buffer.dtype().is(py::dtype::of<double>()) ||
          !(history_buffer.flags() & py::array::c_style) || !history_buffer.writeable() ||
          history_buffer.shape(1) <= 0)
        throw py::value_error("Expected a writable C-order float64 history array");
      // Set before entering the plugin; history polling may run concurrently.
      std::lock_guard<std::mutex> lock(history.mutex);
      history.mapped_owner = history_buffer;
      history.disk_backed = true;
      history.mapped = static_cast<double*>(history_buffer.mutable_data());
      history.mapped_rows = static_cast<size_t>(history_buffer.shape(0));
      history.mapped_width = static_cast<size_t>(history_buffer.shape(1));
    }
    if (save_history) {
      if (o.algorithm >= 2 && o.algorithm <= 4) {
        if (rows != 1 || !selected.empty() || o.samples < 1)
          throw py::value_error("Optimizer history requires a complete point output and positive iteration limit");
        history.configure(cols, static_cast<size_t>(o.samples) + 1);
      } else if (o.algorithm == 5 || o.algorithm == 6) {
        if (o.iterations < 1 || o.eval_elbo < 1)
          throw py::value_error("ADVI history requires positive iteration and ELBO evaluation limits");
        history.configure(3, static_cast<size_t>(o.iterations / o.eval_elbo));
      } else if (o.algorithm == 7 || o.algorithm == 8 || o.algorithm == 10) {
        if ((o.algorithm == 8 || o.algorithm == 10) && o.iterations < 1)
          throw py::value_error("Pathfinder history requires a positive iteration limit");
        // Width is derived from the constructed native model below.
      } else {
        throw py::value_error("History capture is not supported by this service");
      }
      o.history = &History::append;
      o.history_arg = &history;
    }
    History local_trace, eta_history;
    auto& trace = progress ? progress->trace : local_trace;
    {
      std::lock_guard<std::mutex> lock(trace.mutex);
      trace.disk_backed = false;
      trace.mapped = nullptr;
      trace.mapped_owner = py::none();
      trace.count = trace.width = trace.max_rows = 0;
      trace.values.clear();
    }
    const bool save_eta_history = settings.contains("save_eta_history") && settings["save_eta_history"].cast<bool>();
    if (save_eta_history) {
      if (o.algorithm != 5 && o.algorithm != 6)
        throw py::value_error("Eta history requires ADVI");
      eta_history.configure(4, 7);
      o.eta_history = &History::append;
      o.eta_history_arg = &eta_history;
    }
    py::array trace_buffer;
    size_t trace_seen = 0;
    const bool save_trace = settings.contains("trace_limit");
    if (save_trace) {
      if (o.algorithm < 2 || o.algorithm == 7 || o.algorithm == 9 || o.algorithm > 10)
        throw py::value_error("Detailed tracing requires optimization, ADVI or Pathfinder");
      if (settings.contains("trace_matrices")) o.trace_matrices = settings["trace_matrices"].cast<int32_t>();
      o.trace_limit = settings["trace_limit"].cast<size_t>();
      o.trace_stride = settings["trace_stride"].cast<int32_t>();
      if (!o.trace_limit || o.trace_stride < 1)
        throw py::value_error("Invalid trace limit or stride");
      if (settings.contains("trace_buffer")) {
        if (!py::isinstance<py::array>(settings["trace_buffer"]))
          throw py::value_error("Trace buffer must be a NumPy array");
        trace_buffer = settings["trace_buffer"].cast<py::array>();
        if (trace_buffer.ndim() != 2 || !trace_buffer.dtype().is(py::dtype::of<double>()) ||
            !(trace_buffer.flags() & py::array::c_style) || !trace_buffer.writeable() ||
            trace_buffer.shape(1) <= 0)
          throw py::value_error("Expected a writable C-order float64 trace array");
        std::lock_guard<std::mutex> lock(trace.mutex);
        trace.mapped_owner = trace_buffer;
        trace.disk_backed = true;
        trace.mapped = static_cast<double*>(trace_buffer.mutable_data());
        trace.mapped_rows = static_cast<size_t>(trace_buffer.shape(0));
        trace.mapped_width = static_cast<size_t>(trace_buffer.shape(1));
      }
      o.trace = &History::append;
      o.trace_arg = &trace;
      o.trace_seen = &trace_seen;
    } else if (settings.contains("trace_buffer")) {
      throw py::value_error("Trace buffer requires a trace limit");
    }
    std::array<char, 65536> error{};
    int code;
    std::string adaptation;
    ps_profile timing{};
    ps_tuning tuning{};
    ps_initial initial{};
    std::vector<double> initial_u, initial_c;
    const bool return_initial = settings.contains("return_initial") && settings["return_initial"].cast<bool>();
    std::vector<double> metric_values;
    std::string metric_json;
    if (settings.contains("inverse_metric_json") && !settings["inverse_metric_json"].is_none()) {
      metric_json = settings["inverse_metric_json"].cast<std::string>();
      o.inverse_metric_json = metric_json.c_str();
    }
    const bool return_tuning = settings.contains("return_tuning") && settings["return_tuning"].cast<bool>();
    bool profile = settings.contains("profile") && settings["profile"].cast<bool>();
    o.profile = profile ? &timing : nullptr;
    using Clock = std::chrono::steady_clock;
    {
      py::gil_scoped_release release;
      auto start = profile ? Clock::now() : Clock::time_point{};
      auto m = model(data, o.seed);
      auto ready = profile ? Clock::now() : Clock::time_point{};
      if (save_trace) {
        const auto n = num_params_(m.get());
        const auto rank = (o.algorithm == 8 || o.algorithm == 10)
            ? ps::pathfinder_trace_rank(n, o.history_size, o.trace_matrices != 0) : 0;
        trace.configure(ps::trace_width(n, o.algorithm, rank), o.trace_limit);
      }
      if (save_history && o.algorithm == 7)
        history.configure(ps::laplace_history_width(num_params_(m.get())), 1);
      if (save_history && o.algorithm == 8)
        history.configure(ps::pathfinder_history_width(num_params_(m.get())),
                          static_cast<size_t>(o.iterations) + 2);
      if (save_history && o.algorithm == 10) {
        const auto limit = static_cast<size_t>(o.iterations) + 2;
        if (o.num_paths < 2 || static_cast<size_t>(o.num_paths) >
            std::numeric_limits<size_t>::max() / limit)
          throw std::invalid_argument("Invalid multipath history capacity");
        history.configure(ps::multipath_history_width(num_params_(m.get())),
                          limit * static_cast<size_t>(o.num_paths));
      }
      if (return_initial) {
        initial_u.resize(num_params_(m.get()));
        initial_c.resize(num_constrained_(m.get(), 0, 0));
        initial.unconstrained = initial_u.data();
        initial.unconstrained_size = initial_u.size();
        initial.constrained = initial_c.data();
        initial.constrained_size = initial_c.size();
        o.initial = &initial;
      }
      if (return_tuning && o.adapt) {
        const auto n = num_params_(m.get());
        if (o.metric == 2 && n && n > std::numeric_limits<size_t>::max() / n)
          throw std::overflow_error("Dense metric size overflow");
        metric_values.resize(o.metric == 2 ? n*n : n);
        if (o.metric == 1) {
          std::fill(metric_values.begin(), metric_values.end(), 1.0);
          tuning.has_metric = 1;
        }
        tuning.values = metric_values.data();
        tuning.length = metric_values.size();
        o.tuning = &tuning;
      }
      if (profile) timing.construction_seconds = std::chrono::duration<double>(ready - start).count();
      code = run_(m.get(), init.c_str(), &o, ptr, rows, cols, stride,
                  selected.empty() ? nullptr : selected.data(), &Cancel::check, &cancel, progress ? &Progress::publish : nullptr,
                  progress, error.data(), error.size());
      if (profile) timing.service_seconds = std::chrono::duration<double>(Clock::now() - ready).count();
      if (code == 0) adaptation = adaptation_(m.get());
    }
    if (code != 0) throw std::runtime_error("Stan service failed (" + std::to_string(code) + "): " + error.data());
    if (save_trace && (!trace_seen || trace.count != std::min(trace_seen, o.trace_limit)))
      throw std::runtime_error("Missing or inconsistent native algorithm trace; check instrumented build");
    if (save_eta_history && o.adapt && (eta_history.count < 3 || eta_history.count > 7))
      throw std::runtime_error("Missing or inconsistent native ADVI eta history");
    if (profile || return_tuning || save_history || return_initial || save_trace || save_eta_history) {
      py::dict result;
      if (save_history) {
        if (history.disk_backed) {
          // Return only committed rows as a view of the original mapping.
          result["history"] = history_buffer.attr("__getitem__")(
              py::slice(0, static_cast<py::ssize_t>(history.count), 1));
        } else result["history"] = history.since(0);
      }
      if (save_trace) {
        result["trace_seen"] = trace_seen;
        if (trace.disk_backed) {
          result["trace"] = trace_buffer.attr("__getitem__")(
              py::slice(0, static_cast<py::ssize_t>(trace.count), 1));
        } else result["trace"] = trace.since(0);
      }
      if (save_eta_history) result["eta_history"] = eta_history.since(0);
      if (return_initial && initial.seen) {
        py::array_t<double> unconstrained(initial_u.size()), constrained(initial_c.size());
        std::copy(initial_u.begin(), initial_u.end(), unconstrained.mutable_data());
        std::copy(initial_c.begin(), initial_c.end(), constrained.mutable_data());
        result["initial_unconstrained"] = unconstrained;
        result["initial_constrained"] = constrained;
      }
      if (profile) {
#define PS_TIME(x) result[#x] = timing.x
      PS_TIME(construction_seconds); PS_TIME(service_seconds); PS_TIME(initialization_seconds);
      PS_TIME(warmup_seconds); PS_TIME(sampling_seconds); PS_TIME(storage_seconds);
      PS_TIME(forward_seconds); PS_TIME(output_seconds); PS_TIME(forward_calls); PS_TIME(output_calls);
#undef PS_TIME
      }
      if (return_tuning && o.adapt) {
        if (!tuning.has_step || !tuning.has_metric)
          throw std::runtime_error("Stan did not report complete adapted tuning");
        py::array_t<double> values(metric_values.size());
        std::copy(metric_values.begin(), metric_values.end(), values.mutable_data());
        py::dict tuned;
        tuned["stepsize"] = tuning.stepsize;
        tuned["inverse_metric"] = values;
        result["tuning"] = tuned;
      }
      return py::make_tuple(std::string(error.data()), adaptation, result);
    }
    return py::make_tuple(std::string(error.data()), adaptation);
  }
};
}
PYBIND11_MODULE(_native, m) {
  m.doc() = "Private native Stan model loader and NumPy buffer bridge";
  py::class_<Cancel>(m, "Cancel").def(py::init<>()).def("request", &Cancel::request)
      .def("enable_pause", &Cancel::enable_pause).def("pause_status", &Cancel::pause_status)
      .def("grant", &Cancel::grant).def("release_all", &Cancel::release_all)
      .def_property_readonly("interrupted", [](const Cancel& c){ return c.observed.load(); });
  py::class_<Progress>(m, "Progress").def(py::init<>()).def("snapshot", &Progress::snapshot)
      .def("enable_draw_timing", &Progress::enable_draw_timing)
      .def("draw_timing", &Progress::draw_timing)
      .def("history_since", &Progress::history_since, py::arg("start"),
           py::arg("limit") = std::numeric_limits<size_t>::max())
      .def("trace_since", &Progress::trace_since, py::arg("start"),
           py::arg("limit") = std::numeric_limits<size_t>::max());
  py::class_<BoundModel>(m, "BoundModel")
      .def_readonly("metadata", &BoundModel::metadata)
      .def_readonly("num_params", &BoundModel::num_params)
      .def("num_constrained", &BoundModel::num_constrained)
      .def_readonly("derivative_order", &BoundModel::derivative_order)
      .def("evaluate", &BoundModel::evaluate, py::arg("theta"), py::arg("propto"),
           py::arg("jacobian"), py::arg("hessian"), py::arg("method") = 0)
      .def("hvp", &BoundModel::hvp)
      .def("third_product", &BoundModel::third_product)
      .def("hessian_batch", &BoundModel::hessian_batch)
      .def("product_batch", &BoundModel::product_batch)
      .def("third_columns", &BoundModel::third_columns)
      .def("hvp_batch", &BoundModel::hvp_batch)
      .def("hvp_columns", &BoundModel::hvp_columns)
      .def("log_prob", &BoundModel::log_prob)
      .def("gradient_into", &BoundModel::gradient_into)
      .def("batch", &BoundModel::batch)
      .def("unconstrain", &BoundModel::unconstrain)
      .def("unconstrain_array", &BoundModel::unconstrain_array)
      .def("unconstrain_batch", &BoundModel::unconstrain_batch)
      .def("constrain", &BoundModel::constrain)
      .def("generated_batch", &BoundModel::generated_batch);
  py::class_<NativeAlgorithm>(m, "NativeAlgorithm")
      .def("step", &NativeAlgorithm::step).def("step_trace", &NativeAlgorithm::step_trace)
      .def("inspect", &NativeAlgorithm::inspect)
      .def("checkpoint", &NativeAlgorithm::checkpoint)
      .def("details", &NativeAlgorithm::details).def("draw", &NativeAlgorithm::draw)
      .def("draw_into", &NativeAlgorithm::draw_into)
      .def("draw_into_trace", &NativeAlgorithm::draw_into_trace)
      .def("supports_trace", &NativeAlgorithm::supports_trace)
      .def("supports_evaluations", &NativeAlgorithm::supports_evaluations)
      .def("evaluate_steps", &NativeAlgorithm::evaluate_steps)
      .def("supports_cursor", &NativeAlgorithm::supports_cursor)
      .def("supports_batch", &NativeAlgorithm::supports_batch)
      .def("cursor", &NativeAlgorithm::cursor)
      .def("batch", &NativeAlgorithm::batch);
  py::class_<Library>(m, "Library")
      .def(py::init<const py::str&>()).def_property_readonly("path", &Library::path)
      .def_property_readonly("supports_state_threads", &Library::supports_state_threads)
      .def("optimizer", &Library::algorithm_state, py::keep_alive<0,1>())
      .def("algorithm_state", &Library::algorithm_state, py::keep_alive<0,1>())
      .def("pathfinder_resample", &Library::pathfinder_resample)
      .def("describe", &Library::describe).def("run", &Library::run, py::arg("data"), py::arg("init"), py::arg("settings"),
           py::arg("output"), py::arg("chain_index"), py::arg("cancel"),
           py::arg("progress") = nullptr, py::arg("selection") = py::none()).def("bind", &Library::bind);
}
