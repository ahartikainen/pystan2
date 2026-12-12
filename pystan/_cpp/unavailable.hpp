// GPL-3.0-only. Link-time stubs for services not included in a model variant.
// This header is included in exactly one generated translation unit per library.
#pragma once
#include "service_common.hpp"
#include <stdexcept>

namespace ps {
#ifndef PS_HAVE_STATIC_HMC
std::unique_ptr<AlgorithmState> make_sampler_static(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit static HMC is not compiled into this library");
}
int static_hmc(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("Static HMC service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_PATHFINDER_MULTI
int pathfinder_multi(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&) {
  throw std::runtime_error("Multi-path Pathfinder service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_NUTS
std::unique_ptr<AlgorithmState> make_sampler_diag(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit NUTS metric is not compiled into this library");
}
int nuts(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("NUTS service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_NUTS_UNIT
std::unique_ptr<AlgorithmState> make_sampler_unit(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit NUTS metric is not compiled into this library");
}
int nuts_unit(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("Unit NUTS service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_NUTS_DENSE
std::unique_ptr<AlgorithmState> make_sampler_dense(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit NUTS metric is not compiled into this library");
}
int nuts_dense(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("Dense NUTS service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_FIXED
int fixed(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("Fixed-parameter service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_OPTIMIZE
std::unique_ptr<AlgorithmState> make_optimizer(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit optimizer state is not compiled into this library");
}
int optimize(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&) {
  throw std::runtime_error("Optimization service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_VARIATIONAL
std::unique_ptr<AlgorithmState> make_variational(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit variational state is not compiled into this library");
}
int variational(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&) {
  throw std::runtime_error("Variational service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_LAPLACE
int laplace(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&) {
  throw std::runtime_error("Laplace service is not compiled into this library");
}
#endif
#ifndef PS_HAVE_PATHFINDER
void pathfinder_resample(const double*, size_t, uint32_t, uint64_t*, size_t, Logger&) {
  throw std::runtime_error("Pathfinder PSIS is not compiled into this library");
}
std::unique_ptr<AlgorithmState> make_pathfinder(Model&, const ps_options&,
    const double*, size_t, const uint8_t*, size_t) {
  throw std::runtime_error("Explicit Pathfinder state is not compiled into this library");
}
int pathfinder(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&) {
  throw std::runtime_error("Pathfinder service is not compiled into this library");
}
#endif
}
