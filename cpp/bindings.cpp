// GPL-3.0-only. Small pybind11 bridge, intentionally independent of Stan headers.
#include "abi.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <atomic>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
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
  void request() noexcept { flag.store(true, std::memory_order_relaxed); }
  static int check(void* p) noexcept {
    return static_cast<Cancel*>(p)->flag.load(std::memory_order_relaxed) ? 1 : 0;
  }
};

class Library {
#ifdef _WIN32
  HMODULE handle_;
#else
  void* handle_;
#endif
  decltype(&ps_create) create_;
  decltype(&ps_destroy) destroy_;
  decltype(&ps_metadata) metadata_;
  decltype(&ps_run) run_;
  decltype(&ps_adaptation) adaptation_;

  template<class T> T symbol(const char* name) {
#ifdef _WIN32
    auto ptr = GetProcAddress(handle_, name);
#else
    auto ptr = dlsym(handle_, name);
#endif
    if (!ptr) throw std::runtime_error(std::string("Missing native symbol: ") + name);
    return reinterpret_cast<T>(ptr);
  }

  using Model = std::unique_ptr<void, decltype(&ps_destroy)>;
  Model model(const std::string& data, uint32_t seed) const {
    std::array<char, 65536> error{};
    Model result(create_(data.c_str(), seed, error.data(), error.size()), destroy_);
    if (!result) throw std::runtime_error(std::string("Stan data/model error: ") + error.data());
    return result;
  }

 public:
  explicit Library(const py::str& path) {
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

  std::string describe(const std::string& data, uint32_t seed) const {
    py::gil_scoped_release release;
    auto m = model(data, seed);
    return metadata_(m.get());
  }

  py::tuple run(const std::string& data, const std::string& init,
                  const py::dict& settings, py::array output, py::ssize_t chain_index,
                  Cancel& cancel) const {
    ps_options o{};
#define PS_FIELD(x) o.x = settings[#x].cast<decltype(o.x)>()
    PS_FIELD(seed); PS_FIELD(chain); PS_FIELD(warmup); PS_FIELD(samples);
    PS_FIELD(thin); PS_FIELD(save_warmup); PS_FIELD(algorithm); PS_FIELD(adapt);
    PS_FIELD(max_depth); PS_FIELD(init_radius); PS_FIELD(stepsize); PS_FIELD(jitter);
    PS_FIELD(delta); PS_FIELD(gamma); PS_FIELD(kappa); PS_FIELD(t0);
    PS_FIELD(init_buffer); PS_FIELD(term_buffer); PS_FIELD(window);
#undef PS_FIELD
    if (output.ndim() != 3 || !output.dtype().is(py::dtype::of<double>()) ||
        !(output.flags() & py::array::f_style) || !output.writeable() ||
        chain_index < 0 || chain_index >= output.shape(1) ||
        output.shape(0) <= 0 || output.shape(2) <= 0)
      throw py::value_error("Expected a writable Fortran-order float64 (draw, chain, column) array");
    const auto rows = static_cast<size_t>(output.shape(0));
    const auto cols = static_cast<size_t>(output.shape(2));
    const auto stride = rows * static_cast<size_t>(output.shape(1));
    auto* ptr = static_cast<double*>(output.mutable_data()) + rows * chain_index;
    std::array<char, 65536> error{};
    int code;
    std::string adaptation;
    {
      py::gil_scoped_release release;
      auto m = model(data, o.seed);
      code = run_(m.get(), init.c_str(), &o, ptr, rows, cols, stride,
                  &Cancel::check, &cancel, error.data(), error.size());
      if (code == 0) adaptation = adaptation_(m.get());
    }
    if (code != 0) throw std::runtime_error("Stan service failed (" + std::to_string(code) + "): " + error.data());
    return py::make_tuple(std::string(error.data()), adaptation);
  }
};
}
PYBIND11_MODULE(_native, m) {
  m.doc() = "Private native Stan model loader and NumPy buffer bridge";
  py::class_<Cancel>(m, "Cancel").def(py::init<>()).def("request", &Cancel::request);
  py::class_<Library>(m, "Library")
      .def(py::init<const py::str&>()).def("describe", &Library::describe).def("run", &Library::run);
}
