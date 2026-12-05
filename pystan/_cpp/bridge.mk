# Included AFTER CmdStan's makefile. Targets are relative to the CmdStan root.
# Stan sources are not compiled using the Python extension compiler.
PS_FLAGS = -fvisibility=hidden -fvisibility-inlines-hidden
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
.PHONY: ps_prepare ps_model
ps_prepare: bin/stanc$(EXE) $(SUNDIALS_TARGETS) $(TBB_TARGETS) $(PS_COMMON)/services.o

$(PS_COMMON)/services.o: $(PS_COMMON)/services.cpp $(PS_COMMON)/abi.h
	$(COMPILE.cpp) $(PS_FLAGS) -o $@ $<

ifneq ($(PS_MODEL),)
$(PS_MODEL)/model.o: $(PS_MODEL)/model.cpp
	$(COMPILE.cpp) $(PS_FLAGS) -o $@ $<

$(PS_MODEL)/$(PS_LIB): $(PS_MODEL)/model.o $(PS_COMMON)/services.o $(SUNDIALS_TARGETS) $(TBB_TARGETS)
	$(LINK.cpp) $(PS_LINK) -o $@ $(PS_MODEL)/model.o $(PS_COMMON)/services.o $(SUNDIALS_TARGETS) $(TBB_TARGETS) $(LDLIBS)

ps_model: $(PS_MODEL)/$(PS_LIB)
endif
