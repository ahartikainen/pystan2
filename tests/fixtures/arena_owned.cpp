#include "arena_owned.hpp"
#include <cassert>
#include <string>
#include <type_traits>
#include <utility>

// Model the restrictive void delegate without a Stan or TBB installation.
// A non-void result or exception escaping the callback is a test failure.
struct VoidArena {
  unsigned calls = 0;
  template<class F> void execute(F&& f) {
    static_assert(std::is_void_v<decltype(f())>);
    ++calls;
    try { f(); }
    catch (...) { std::terminate(); }
  }
};
struct Owned {
  static inline int live = 0;
  Owned() { ++live; }
  ~Owned() { --live; }
  Owned(const Owned&) = delete;
  Owned& operator=(const Owned&) = delete;
};
struct RestoreError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
int main() {
  VoidArena arena;
  {
    auto state = ps::make_owned_in_arena<Owned>(arena, [] { return std::make_unique<Owned>(); });
    assert(state && Owned::live == 1);
  }
  assert(Owned::live == 0);
  for (int i = 0; i < 10; ++i) {
    bool caught = false;
    try {
      ps::make_owned_in_arena<Owned>(arena, []() -> std::unique_ptr<Owned> {
        auto partial = std::make_unique<Owned>();
        throw RestoreError("corrupt checkpoint");
      });
    } catch (const RestoreError& e) {
      caught = std::string(e.what()) == "corrupt checkpoint";
    }
    assert(caught && Owned::live == 0);
    auto recovered = ps::make_owned_in_arena<Owned>(arena, [] { return std::make_unique<Owned>(); });
    assert(recovered && Owned::live == 1);
  }
  bool caught = false;
  try { ps::make_owned_in_arena<Owned>(arena, [] { return std::unique_ptr<Owned>{}; }); }
  catch (const std::runtime_error&) { caught = true; }
  assert(caught && Owned::live == 0 && arena.calls == 22);
}
