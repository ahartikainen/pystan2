// GPL-3.0-only. Internal C++ interface; these objects use the same Stan toolchain.
#pragma once
#include "abi.h"
#include <stan/model/model_header.hpp>
#include <stan/io/var_context.hpp>
#include <stan/callbacks/interrupt.hpp>
#include <stan/callbacks/logger.hpp>
#include <stan/callbacks/writer.hpp>

namespace ps {
using Model = stan::model::model_base;
using Context = stan::io::var_context;
using Interrupt = stan::callbacks::interrupt;
using Logger = stan::callbacks::logger;
using Writer = stan::callbacks::writer;

int nuts(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int nuts_unit(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int nuts_dense(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int static_hmc(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int pathfinder_multi(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&);
int fixed(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int optimize(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&);
int variational(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&, Writer&);
int laplace(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&);
int pathfinder(Model&, Context&, const ps_options&, Interrupt&, Logger&, Writer&, Writer&);
}
