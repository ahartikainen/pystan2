// GPL-3.0-only. Own results outside the legacy TBB arena delegate.
#pragma once
#include <exception>
#include <memory>
#include <stdexcept>

namespace ps {
template<class T, class Arena, class Factory>
std::unique_ptr<T> make_owned_in_arena(Arena& arena, Factory&& factory) {
  // TBB 2020.3's non-void delegated_function can require copying the result
  // on Windows and unconditionally destroys its result storage even when the
  // callable threw before constructing it. Use the void specialization.
  std::unique_ptr<T> result;
  std::exception_ptr failure;
  arena.execute([&]() {
    try { result = factory(); }
    catch (...) { failure = std::current_exception(); }
  });
  // Propagate the original exception on the caller thread after the arena
  // returns. No exception or move-only result crosses the TBB delegate.
  if (failure) std::rethrow_exception(failure);
  if (!result) throw std::runtime_error("Native state factory returned no state");
  return result;
}
}
