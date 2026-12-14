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

#include "config_core.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace jax {
namespace config_core {

namespace {

constexpr const char kInvalidKey[] = "invalid configuration key";
constexpr const char kMissingOps[] = "configuration value requires lifetime ops";
constexpr const char kSwapEqnCtxArity[] =
    "Invalid tuple size for swap_local_jaxpr_eqn_ctx";
constexpr const char kSetEqnCtxArity[] =
    "Invalid tuple size for set_local_jaxpr_eqn_ctx";

Handle Retain(const Handle& handle) {
  if (handle.value == nullptr) {
    return Handle{};
  }
  if (handle.ops == nullptr || handle.ops->retain == nullptr ||
      handle.ops->release == nullptr) {
    throw std::invalid_argument(kMissingOps);
  }
  return Handle{handle.ops->retain(handle.value), handle.ops};
}

void Release(const Handle& handle) {
  if (handle.value != nullptr) {
    handle.ops->release(handle.value);
  }
}

}  // namespace

// Thread-local configuration state for one thread. The global state keeps a
// registry of these objects so a key can be visited and cleared across every
// thread, mirroring the native garbage-collection hooks.
struct Core::ThreadState {
  ThreadState() { Core::Instance().AddThreadState(this); }
  ~ThreadState() {
    // Unregister before touching entries so a concurrent visit or clear cannot
    // observe this object while it is being destroyed.
    Core::Instance().RemoveThreadState(this);
    for (Handle& entry : entries) {
      Release(entry);
      entry = Handle{};
    }
  }

  ThreadState(const ThreadState&) = delete;
  ThreadState& operator=(const ThreadState&) = delete;

  Handle* Find(int key) {
    return key >= 0 && static_cast<std::size_t>(key) < entries.size()
               ? &entries[key]
               : nullptr;
  }

  void Set(int key, Handle value) {
    if (key < 0) {
      throw std::out_of_range(kInvalidKey);
    }
    if (static_cast<std::size_t>(key) >= entries.size()) {
      entries.resize(static_cast<std::size_t>(key) + 1);
    }
    Handle previous = entries[key];
    entries[key] = value;
    Release(previous);
  }

  std::vector<Handle> entries;
};

Core::ThreadState& Core::Current() {
  thread_local auto state = std::make_unique<ThreadState>();
  return *state;
}

Core& Core::Instance() {
  static auto* instance = new Core();
  return *instance;
}

void Core::AddThreadState(ThreadState* state) {
  std::lock_guard<std::mutex> lock(states_mu_);
  thread_states_.insert(state);
}

void Core::RemoveThreadState(ThreadState* state) {
  std::lock_guard<std::mutex> lock(states_mu_);
  thread_states_.erase(state);
}

int Core::Register(std::string name, Handle value, bool include_in_jit_key,
                   bool include_in_trace_context,
                   bool include_in_jaxpr_eqn_ctx) {
  Handle retained = Retain(value);
  std::lock_guard<std::mutex> lock(entries_mu_);
  const int key = static_cast<int>(entries_.size());
  names_.push_back(std::move(name));
  entries_.push_back(retained);
  if (include_in_jit_key) {
    include_in_jit_key_.push_back(key);
  }
  if (include_in_trace_context) {
    include_in_trace_context_.push_back(key);
  }
  if (include_in_jaxpr_eqn_ctx) {
    include_in_jaxpr_eqn_ctx_.push_back(key);
  }
  return key;
}

std::size_t Core::Count() const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  return entries_.size();
}

const std::string& Core::Name(int key) const { return names_[key]; }

Handle Core::Get(int key) const {
  ThreadState& local = Current();
  if (Handle* entry = local.Find(key); entry != nullptr && entry->value != nullptr) {
    return Retain(*entry);
  }
  return GetGlobal(key);
}

Handle Core::GetGlobal(int key) const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  if (key < 0 || static_cast<std::size_t>(key) >= entries_.size()) {
    throw std::out_of_range(kInvalidKey);
  }
  return Retain(entries_[static_cast<std::size_t>(key)]);
}

std::optional<Handle> Core::GetLocal(int key) const {
  ThreadState& local = Current();
  Handle* entry = local.Find(key);
  if (entry == nullptr || entry->value == nullptr) {
    return std::nullopt;
  }
  return Retain(*entry);
}

void Core::SetGlobal(int key, Handle value) {
  Handle retained = Retain(value);
  Handle previous;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    if (key < 0 || static_cast<std::size_t>(key) >= entries_.size()) {
      Release(retained);
      throw std::out_of_range(kInvalidKey);
    }
    previous = entries_[static_cast<std::size_t>(key)];
    entries_[static_cast<std::size_t>(key)] = retained;
  }
  // The replaced value is released after the lock is dropped, as in the
  // original implementation.
  Release(previous);
}

void Core::SetLocal(int key, std::optional<Handle> value) {
  Handle retained = value.has_value() ? Retain(*value) : Handle{};
  Current().Set(key, retained);
}

std::optional<Handle> Core::SwapLocal(int key, std::optional<Handle> value) {
  Handle retained = value.has_value() ? Retain(*value) : Handle{};
  ThreadState& local = Current();
  if (key < 0) {
    Release(retained);
    throw std::out_of_range(kInvalidKey);
  }
  if (static_cast<std::size_t>(key) >= local.entries.size()) {
    local.entries.resize(static_cast<std::size_t>(key) + 1);
  }
  Handle previous = local.entries[static_cast<std::size_t>(key)];
  local.entries[static_cast<std::size_t>(key)] = retained;
  if (previous.value == nullptr) {
    return std::nullopt;
  }
  return previous;
}

std::vector<Handle> Core::Snapshot(const std::vector<int>& keys) const {
  ThreadState& local = Current();
  std::vector<Handle> result;
  result.reserve(keys.size());
  for (int key : keys) {
    Handle* entry = local.Find(key);
    if (entry != nullptr && entry->value != nullptr) {
      result.push_back(Retain(*entry));
      continue;
    }
    std::lock_guard<std::mutex> lock(entries_mu_);
    result.push_back(Retain(entries_[static_cast<std::size_t>(key)]));
  }
  return result;
}

std::vector<std::string> Core::SnapshotNames(const std::vector<int>& keys) const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  std::vector<std::string> result;
  result.reserve(keys.size());
  for (int key : keys) {
    result.push_back(names_[static_cast<std::size_t>(key)]);
  }
  return result;
}

std::vector<Handle> Core::JitConfigs() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jit_key_;
  }
  return Snapshot(keys);
}

std::vector<std::string> Core::JitConfigNames() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jit_key_;
  }
  return SnapshotNames(keys);
}

std::vector<int> Core::JitConfigKeys() const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  return include_in_jit_key_;
}

std::vector<int> Core::TraceContextKeys() const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  return include_in_trace_context_;
}

std::vector<int> Core::JaxprEqnCtxKeys() const {
  std::lock_guard<std::mutex> lock(entries_mu_);
  return include_in_jaxpr_eqn_ctx_;
}

std::vector<Handle> Core::TraceContext() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_trace_context_;
  }
  return Snapshot(keys);
}

std::vector<std::string> Core::TraceContextNames() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_trace_context_;
  }
  return SnapshotNames(keys);
}

std::vector<Handle> Core::JaxprEqnCtxValues() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jaxpr_eqn_ctx_;
  }
  return Snapshot(keys);
}

std::vector<std::string> Core::JaxprEqnCtxNames() const {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jaxpr_eqn_ctx_;
  }
  return SnapshotNames(keys);
}

std::vector<std::optional<Handle>> Core::SwapLocalJaxprEqnCtx(
    const std::vector<std::optional<Handle>>& values) {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jaxpr_eqn_ctx_;
  }
  if (values.size() != keys.size()) {
    throw ArityError(kSwapEqnCtxArity);
  }
  std::vector<std::optional<Handle>> previous;
  previous.reserve(keys.size());
  for (std::size_t index = 0; index < keys.size(); ++index) {
    // `SwapLocal` retains the incoming value, installs it, and hands back the
    // previous thread-local state with its reference transferred to the caller.
    previous.push_back(SwapLocal(keys[index], values[index]));
  }
  return previous;
}

void Core::SetLocalJaxprEqnCtx(
    const std::vector<std::optional<Handle>>& values) {
  std::vector<int> keys;
  {
    std::lock_guard<std::mutex> lock(entries_mu_);
    keys = include_in_jaxpr_eqn_ctx_;
  }
  if (values.size() != keys.size()) {
    throw ArityError(kSetEqnCtxArity);
  }
  ThreadState& local = Current();
  for (std::size_t index = 0; index < keys.size(); ++index) {
    Handle retained =
        values[index].has_value() ? Retain(*values[index]) : Handle{};
    local.Set(keys[index], retained);
  }
}

int Core::VisitValues(int key, void* user, VisitFn visit) const {
  std::vector<Handle> snapshot;
  {
    std::lock_guard<std::mutex> entries_lock(entries_mu_);
    if (key >= 0 && static_cast<std::size_t>(key) < entries_.size()) {
      snapshot.push_back(Retain(entries_[static_cast<std::size_t>(key)]));
    }
    std::lock_guard<std::mutex> states_lock(states_mu_);
    for (ThreadState* state : thread_states_) {
      if (Handle* entry = state->Find(key);
          entry != nullptr && entry->value != nullptr) {
        snapshot.push_back(Retain(*entry));
      }
    }
  }
  // Visitors must not run under the core locks: an embedding layer may need to
  // acquire locks of its own (Python's garbage collector does).
  int status = 0;
  for (const Handle& handle : snapshot) {
    if (handle.value == nullptr) {
      continue;
    }
    status = visit(user, handle.value);
    if (status != 0) {
      break;
    }
  }
  for (const Handle& handle : snapshot) {
    Release(handle);
  }
  return status;
}

void Core::ClearValues(int key) {
  std::vector<Handle> released;
  {
    std::lock_guard<std::mutex> entries_lock(entries_mu_);
    if (key < 0 || static_cast<std::size_t>(key) >= entries_.size()) {
      return;
    }
    std::lock_guard<std::mutex> states_lock(states_mu_);
    Handle& global = entries_[static_cast<std::size_t>(key)];
    if (global.value != nullptr) {
      released.push_back(global);
      global = Handle{};
    }
    for (ThreadState* state : thread_states_) {
      if (Handle* entry = state->Find(key);
          entry != nullptr && entry->value != nullptr) {
        released.push_back(*entry);
        *entry = Handle{};
      }
    }
  }
  for (const Handle& handle : released) {
    Release(handle);
  }
}

}  // namespace config_core
}  // namespace jax
