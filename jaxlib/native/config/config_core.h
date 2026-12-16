/* Copyright 2024 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef JAXLIB_CONFIG_CORE_H_
#define JAXLIB_CONFIG_CORE_H_

#include <cstddef>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// Python- and nanobind-free configuration state.
//
// Algorithm derived from the pinned JAX 0.12.1 source
// `jax/jaxlib/config.cc` (f89b64d60e936e8612f15d8d5dd0c0003d5007fb): global
// registration order, per-thread overrides with global fallback, the distinct
// unset sentinel, and the JIT/trace/jaxpr snapshot lists. The upstream tree is
// left unmodified; this file is this project's Python-free equivalent.
//
// The algorithm is the one in the original `config.cc`: a process-wide
// registration table plus per-thread overrides, where a missing thread-local
// entry falls back to the global value and the "unset" sentinel is distinct
// from every value. Values themselves are owned by the embedding layer through
// an opaque, reference-counted handle, so this core never names a Python type.

namespace jax {
namespace config_core {

// Opaque value owned by the embedding layer. This core only stores pointers and
// forwards lifetime operations; it never dereferences a value.
struct Value;

struct ValueOps {
  // Adds a reference and returns the same pointer.
  Value* (*retain)(Value* value);
  // Drops a reference. The value may be destroyed by this call.
  void (*release)(Value* value);
};

// A value handle. `value == nullptr` is the unset sentinel; every non-null
// value carries the ops that own it.
struct Handle {
  Value* value = nullptr;
  const ValueOps* ops = nullptr;
};

inline bool IsUnset(const Handle& handle) { return handle.value == nullptr; }

// Raised when a context tuple does not match the registered key count. The
// messages are the original native diagnostics.
class ArityError : public std::exception {
 public:
  explicit ArityError(std::string message) : message_(std::move(message)) {}
  const char* what() const noexcept override { return message_.c_str(); }

 private:
  std::string message_;
};

// Process-wide configuration state.
class Core {
 public:
  static Core& Instance();

  Core(const Core&) = delete;
  Core& operator=(const Core&) = delete;

  // Registers a new option and returns its key. Registration order defines the
  // order of the JIT, trace-context, and jaxpr-equation-ctx snapshots.
  int Register(std::string name, Handle value, bool include_in_jit_key,
               bool include_in_trace_context,
               bool include_in_jaxpr_eqn_ctx);

  // Number of registered options.
  std::size_t Count() const;

  // Registered name. The returned reference stays valid for the process
  // lifetime because names are append-only.
  const std::string& Name(int key) const;

  // Thread-local value if set, otherwise the global value. Never unset for a
  // registered key.
  Handle Get(int key) const;
  Handle GetGlobal(int key) const;
  // Thread-local value, or `std::nullopt` when the thread-local entry is unset.
  std::optional<Handle> GetLocal(int key) const;

  void SetGlobal(int key, Handle value);
  // `std::nullopt` clears the thread-local entry.
  void SetLocal(int key, std::optional<Handle> value);
  // Installs `value` and returns the previous thread-local state.
  std::optional<Handle> SwapLocal(int key, std::optional<Handle> value);

  std::vector<Handle> JitConfigs() const;
  std::vector<std::string> JitConfigNames() const;
  std::vector<int> JitConfigKeys() const;
  std::vector<Handle> TraceContext() const;
  std::vector<std::string> TraceContextNames() const;
  std::vector<int> TraceContextKeys() const;
  std::vector<Handle> JaxprEqnCtxValues() const;
  std::vector<std::string> JaxprEqnCtxNames() const;
  std::vector<int> JaxprEqnCtxKeys() const;
  // Both context-tuple operations require exactly one entry per registered
  // key and otherwise throw `ArityError` with the original diagnostics.
  std::vector<std::optional<Handle>> SwapLocalJaxprEqnCtx(
      const std::vector<std::optional<Handle>>& values);
  void SetLocalJaxprEqnCtx(const std::vector<std::optional<Handle>>& values);

  // Streaming callbacks over a snapshot of `key`'s global and thread-local
  // values. The callback receives a borrowed value that stays alive for the
  // duration of the call; the core lock is not held while it runs.
  using VisitFn = int (*)(void* user, Value* value);
  int VisitValues(int key, void* user, VisitFn visit) const;

  // Releases every stored value for `key` (global and all threads) without
  // destroying the registration.
  void ClearValues(int key);

 private:
  Core() = default;

  struct ThreadState;

  static ThreadState& Current();
  void AddThreadState(ThreadState* state);
  void RemoveThreadState(ThreadState* state);
  std::vector<Handle> Snapshot(const std::vector<int>& keys) const;
  std::vector<std::string> SnapshotNames(const std::vector<int>& keys) const;

  mutable std::mutex entries_mu_;  // names_, entries_, include_* lists
  mutable std::mutex states_mu_;   // thread_states_
  std::unordered_set<ThreadState*> thread_states_;
  std::deque<std::string> names_;
  std::vector<Handle> entries_;
  std::vector<int> include_in_jit_key_;
  std::vector<int> include_in_trace_context_;
  std::vector<int> include_in_jaxpr_eqn_ctx_;
};

}  // namespace config_core
}  // namespace jax

#endif  // JAXLIB_CONFIG_CORE_H_
