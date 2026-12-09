# Included AFTER CmdStan's makefile. Targets are relative to the CmdStan root.
# Stan sources are not compiled using the Python extension compiler.
# Optional per-recipe elapsed timing; does not change compiler arguments.
PS_RUN = $(if $(PS_TIMING_DIR),$(PS_TIMER) "$(PS_TIMING_DIR)" "$@" --,)
PS_FLAGS = -DPS_BUILD_PLUGIN -fvisibility=hidden -fvisibility-inlines-hidden $(PS_EXTRA_FLAGS)
ifeq ($(OS),Windows_NT)
  PS_LINK = -shared
else
  PS_FLAGS += -fPIC
  override CXXFLAGS_SUNDIALS += -fPIC
  ifeq ($(OS),Darwin)
    PS_LINK = -dynamiclib
  else
    PS_LINK = -shared -Wl,-z,defs
    ifeq ($(CXX_TYPE),gcc)
      PS_FLAGS += -fno-gnu-unique
    endif
  endif
endif

# Use a private PCH rather than CmdStan's executable PCH: it must be compiled
# with exactly the same flags (including PIC/visibility) as our shared objects.
# The explicit prerequisite prevents readers from seeing a partially built PCH.
ifeq ($(PS_PCH),true)
  ifeq ($(CXX_TYPE),clang)
    PS_HEADER = $(PS_COMMON)/model_pch.hpp.pch
    PS_USE_PCH = -include-pch $(PS_HEADER)
    PS_PCH_FLAGS = -fpch-instantiate-templates
  else
    PS_HEADER = $(PS_COMMON)/model_pch.hpp.gch
    PS_USE_PCH = -include $(PS_COMMON)/model_pch.hpp
    PS_FLAGS += -Werror=invalid-pch
  endif

$(PS_HEADER): $(PS_COMMON)/model_pch.hpp $(PS_COMMON)/bridge.mk
	$(PS_RUN) $(COMPILE.cpp) $(PS_FLAGS) $(PS_PCH_FLAGS) -x c++-header -o $@ $<
endif

PS_SERVICE_OBJECTS ?= services.o sample_nuts.o sample_fixed.o optimize.o variational.o laplace.o pathfinder.o sample_nuts_unit.o sample_nuts_dense.o sample_static.o pathfinder_multi.o
PS_OBJECTS = $(addprefix $(PS_COMMON)/,$(PS_SERVICE_OBJECTS))
.PHONY: ps_prepare ps_model
ps_prepare: bin/stanc$(EXE) $(SUNDIALS_TARGETS) $(TBB_TARGETS) $(PS_HEADER) $(PS_OBJECTS)

# Independent service translation units; Make schedules them after the PCH.
$(PS_OBJECTS): $(PS_COMMON)/%.o: $(PS_COMMON)/%.cpp $(PS_COMMON)/service_common.hpp $(PS_COMMON)/abi.h $(wildcard $(PS_COMMON)/*.hpp) $(PS_HEADER)
	$(PS_RUN) $(COMPILE.cpp) $(PS_FLAGS) $(PS_USE_PCH) -o $@ $<

ifneq ($(PS_MODEL),)
$(PS_MODEL)/model.o: $(PS_MODEL)/model.cpp $(PS_HEADER)
	$(PS_RUN) $(COMPILE.cpp) $(PS_FLAGS) $(PS_USE_PCH) -o $@ $<

# The cold path shares a single dependency graph with ps_prepare, so model.o
# and all independent service objects can compile in the same Make invocation.
$(PS_MODEL)/$(PS_LIB): $(PS_MODEL)/model.o $(PS_OBJECTS) $(SUNDIALS_TARGETS) $(TBB_TARGETS)
	$(PS_RUN) $(LINK.cpp) $(PS_LINK) $(PS_LINK_FLAGS) -o $@ $(PS_MODEL)/model.o $(PS_OBJECTS) $(SUNDIALS_TARGETS) $(TBB_TARGETS) $(LDLIBS)

ps_model: bin/stanc$(EXE) $(PS_MODEL)/$(PS_LIB)
endif

# Never leave a failed compile/link target that Make could mistake as complete.
.DELETE_ON_ERROR:
