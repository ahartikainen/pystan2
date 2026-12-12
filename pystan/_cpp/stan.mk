# Standalone Stan build: include only the library rules from pinned Stan Math.
# Like httpstan, we do not build a command-line executable or import an
# interface's Makefile. Paths are relative to the dedicated PyStan source root.
MATH := math/
INC_FIRST := $(if $(PS_COMMON),-I $(PS_COMMON)/trace-overlay -I $(PS_COMMON)) -I stan/src -I rapidjson/include
include $(MATH)make/compiler_flags
include $(MATH)make/libraries
