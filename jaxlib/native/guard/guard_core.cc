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

// Python-free extraction of jaxlib/guard_lib.cc at the pinned JAX revision.
#include "guard_core.h"
#include <algorithm>
#include <cstring>

#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
struct GuardState {
  std::optional<int> host_to_device;
  std::optional<int> device_to_device;
  std::optional<int> device_to_host;
  bool explicit_device_put = false;
  bool explicit_device_get = false;
  std::optional<int> garbage_collect_array;
  std::optional<std::thread::id> thread_id;
};
std::mutex global_mu;
GuardState global_state;
thread_local GuardState thread_local_state;
constexpr int kDefaultLevel = JAX_GUARD_ALLOW;
constexpr int kDefaultGc = JAX_GUARD_GC_ALLOW;

void WriteError(const char* text, char* error, size_t capacity) noexcept {
  if (error == nullptr || capacity == 0) return;
  const size_t length = text == nullptr ? 0 : std::strlen(text);
  const size_t n = std::min(length, capacity - 1);
  std::memcpy(error, text == nullptr ? "" : text, n);
  error[n] = '\0';
}
void WriteError(const std::string& text, char* error, size_t capacity) noexcept {
  WriteError(text.c_str(), error, capacity);
}
template <typename F>
int Catch(F&& f, char* error, size_t capacity) {
  try {
    return f();
  } catch (const std::invalid_argument& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  } catch (const std::runtime_error& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_FAILED_PRECONDITION;
  } catch (const std::exception& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INTERNAL;
  } catch (...) {
    WriteError("unknown guard exception", error, capacity);
    return JAX_GUARD_INTERNAL;
  }
}
bool IsTransferKind(int kind) {
  return kind >= JAX_GUARD_HOST_TO_DEVICE && kind <= JAX_GUARD_DEVICE_TO_HOST;
}
std::optional<int>* TransferSlot(GuardState& state, int kind) {
  switch (kind) {
    case JAX_GUARD_HOST_TO_DEVICE: return &state.host_to_device;
    case JAX_GUARD_DEVICE_TO_DEVICE: return &state.device_to_device;
    case JAX_GUARD_DEVICE_TO_HOST: return &state.device_to_host;
    default: return nullptr;
  }
}
const std::optional<int>* TransferSlot(const GuardState& state, int kind) {
  switch (kind) {
    case JAX_GUARD_HOST_TO_DEVICE: return &state.host_to_device;
    case JAX_GUARD_DEVICE_TO_DEVICE: return &state.device_to_device;
    case JAX_GUARD_DEVICE_TO_HOST: return &state.device_to_host;
    default: return nullptr;
  }
}
bool IsGlobal(const JaxGuardState* state) {
  return state == reinterpret_cast<const JaxGuardState*>(&global_state);
}
bool IsThreadLocal(const JaxGuardState* state) {
  return state == reinterpret_cast<const JaxGuardState*>(&thread_local_state);
}
bool IsKnown(const JaxGuardState* state) {
  return state != nullptr && (IsGlobal(state) || IsThreadLocal(state));
}
GuardState& Mutable(JaxGuardState* state) {
  return *reinterpret_cast<GuardState*>(state);
}
const GuardState& Const(const JaxGuardState* state) {
  return *reinterpret_cast<const GuardState*>(state);
}
template <typename F>
int ReadState(const JaxGuardState* state, F&& f, char* error, size_t capacity) {
  if (!IsKnown(state)) {
    WriteError("invalid guard state handle", error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  }
  try {
    if (IsGlobal(state)) {
      std::lock_guard<std::mutex> lock(global_mu);
      f(Const(state));
    } else {
      f(Const(state));
    }
    return JAX_GUARD_OK;
  } catch (const std::invalid_argument& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INTERNAL;
  } catch (...) {
    WriteError("unknown guard exception", error, capacity);
    return JAX_GUARD_INTERNAL;
  }
}
template <typename F>
int WriteState(JaxGuardState* state, F&& f, char* error, size_t capacity) {
  if (!IsKnown(state)) {
    WriteError("invalid guard state handle", error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  }
  try {
    if (IsGlobal(state)) {
      std::lock_guard<std::mutex> lock(global_mu);
      f(Mutable(state));
    } else {
      f(Mutable(state));
    }
    return JAX_GUARD_OK;
  } catch (const std::invalid_argument& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  } catch (const std::exception& e) {
    WriteError(e.what(), error, capacity);
    return JAX_GUARD_INTERNAL;
  } catch (...) {
    WriteError("unknown guard exception", error, capacity);
    return JAX_GUARD_INTERNAL;
  }
}
int ActionForLevel(int level, bool explicit_transfer) {
  switch (level) {
    case JAX_GUARD_ALLOW: return JAX_GUARD_ACTION_ALLOW;
    case JAX_GUARD_LOG: return explicit_transfer ? JAX_GUARD_ACTION_ALLOW : JAX_GUARD_ACTION_LOG;
    case JAX_GUARD_DISALLOW: return explicit_transfer ? JAX_GUARD_ACTION_ALLOW : JAX_GUARD_ACTION_DISALLOW;
    case JAX_GUARD_LOG_EXPLICIT: return JAX_GUARD_ACTION_LOG;
    case JAX_GUARD_DISALLOW_EXPLICIT: return JAX_GUARD_ACTION_DISALLOW;
    default: return JAX_GUARD_ACTION_DISALLOW;
  }
}
int EffectiveAction(int kind, bool explicit_transfer) {
  std::optional<int> level = *TransferSlot(thread_local_state, kind);
  if (!level.has_value()) { std::lock_guard<std::mutex> lock(global_mu); level = *TransferSlot(global_state, kind); }
  return ActionForLevel(level.value_or(kDefaultLevel), explicit_transfer);
}
const char* TransferName(int kind) {
  switch (kind) {
    case JAX_GUARD_HOST_TO_DEVICE: return "host-to-device";
    case JAX_GUARD_DEVICE_TO_DEVICE: return "device-to-device";
    case JAX_GUARD_DEVICE_TO_HOST: return "device-to-host";
    default: return "transfer";
  }
}
int Format(JaxGuardFormatterFn formatter, void* user, std::string* text, char* error, size_t capacity) {
  if (formatter == nullptr) { WriteError("transfer guard formatter is required", error, capacity); return JAX_GUARD_INVALID_ARGUMENT; }
  const char* data = nullptr; size_t length = 0; char callback_error[512] = {};
  if (formatter(user, &data, &length, callback_error, sizeof(callback_error)) != 0) {
    WriteError(callback_error[0] == '\0' ? "transfer guard formatter failed" : callback_error, error, capacity);
    return JAX_GUARD_CALLBACK_ERROR;
  }
  if (data == nullptr && length != 0) { WriteError("transfer guard formatter returned invalid text", error, capacity); return JAX_GUARD_CALLBACK_ERROR; }
  text->assign(data == nullptr ? "" : data, length);
  return JAX_GUARD_OK;
}
}  // namespace

extern "C" JaxGuardState* jax_guard_global_state(void) { return reinterpret_cast<JaxGuardState*>(&global_state); }
extern "C" JaxGuardState* jax_guard_thread_local_state(void) { return reinterpret_cast<JaxGuardState*>(&thread_local_state); }

extern "C" int jax_guard_state_get_transfer(const JaxGuardState* state, int kind, int* is_set, int* level, char* error, size_t capacity) {
  if (is_set == nullptr || level == nullptr) { WriteError("state_get_transfer requires output pointers", error, capacity); return JAX_GUARD_INVALID_ARGUMENT; }
  return ReadState(state, [&](const GuardState& value) {
    const auto* slot = TransferSlot(value, kind);
    if (slot == nullptr) throw std::invalid_argument("invalid transfer guard kind");
    *is_set = slot->has_value() ? 1 : 0; *level = slot->value_or(kDefaultLevel);
  }, error, capacity);
}
extern "C" int jax_guard_state_set_transfer(JaxGuardState* state, int kind, int is_set, int level, char* error, size_t capacity) {
  return WriteState(state, [&](GuardState& value) {
    auto* slot = TransferSlot(value, kind);
    if (slot == nullptr) throw std::invalid_argument("invalid transfer guard kind");
    if (is_set == 0) { slot->reset(); return; }
    if (level < JAX_GUARD_ALLOW || level > JAX_GUARD_DISALLOW_EXPLICIT) throw std::invalid_argument("invalid transfer guard level");
    *slot = level;
  }, error, capacity);
}
extern "C" int jax_guard_state_get_garbage_collection(const JaxGuardState* state, int* is_set, int* level, char* error, size_t capacity) {
  if (is_set == nullptr || level == nullptr) { WriteError("state_get_garbage_collection requires output pointers", error, capacity); return JAX_GUARD_INVALID_ARGUMENT; }
  return ReadState(state, [&](const GuardState& value) { *is_set = value.garbage_collect_array.has_value() ? 1 : 0; *level = value.garbage_collect_array.value_or(kDefaultGc); }, error, capacity);
}
extern "C" int jax_guard_state_set_garbage_collection(JaxGuardState* state, int is_set, int level, char* error, size_t capacity) {
  return WriteState(state, [&](GuardState& value) {
    if (is_set == 0) { value.garbage_collect_array.reset(); return; }
    if (level < JAX_GUARD_GC_ALLOW || level > JAX_GUARD_GC_FATAL) throw std::invalid_argument("invalid garbage collection guard level");
    value.garbage_collect_array = level;
  }, error, capacity);
}
extern "C" int jax_guard_state_get_explicit_device_put(const JaxGuardState* state, int* value, char* error, size_t capacity) {
  if (value == nullptr) { WriteError("state_get_explicit_device_put requires an output", error, capacity); return JAX_GUARD_INVALID_ARGUMENT; }
  return ReadState(state, [&](const GuardState& item) { *value = item.explicit_device_put ? 1 : 0; }, error, capacity);
}
extern "C" int jax_guard_state_set_explicit_device_put(JaxGuardState* state, int value, char* error, size_t capacity) {
  return WriteState(state, [&](GuardState& item) { item.explicit_device_put = value != 0; }, error, capacity);
}
extern "C" int jax_guard_state_get_explicit_device_get(const JaxGuardState* state, int* value, char* error, size_t capacity) {
  if (value == nullptr) { WriteError("state_get_explicit_device_get requires an output", error, capacity); return JAX_GUARD_INVALID_ARGUMENT; }
  return ReadState(state, [&](const GuardState& item) { *value = item.explicit_device_get ? 1 : 0; }, error, capacity);
}
extern "C" int jax_guard_state_set_explicit_device_get(JaxGuardState* state, int value, char* error, size_t capacity) {
  return WriteState(state, [&](GuardState& item) { item.explicit_device_get = value != 0; }, error, capacity);
}

extern "C" int jax_guard_get_transfer_action(int kind, int explicit_transfer) {
  if (!IsTransferKind(kind)) return JAX_GUARD_ACTION_DISALLOW;
  return EffectiveAction(kind, explicit_transfer != 0);
}
extern "C" int jax_guard_get_garbage_collection_level(void) {
  auto level = thread_local_state.garbage_collect_array;
  if (!level.has_value()) { std::lock_guard<std::mutex> lock(global_mu); level = global_state.garbage_collect_array; }
  return level.value_or(kDefaultGc);
}
extern "C" int jax_guard_apply_transfer(int kind, JaxGuardFormatterFn formatter,
                                          void* user, char* error,
                                          size_t capacity) {
  return Catch([&]() -> int {
    if (!IsTransferKind(kind)) {
      WriteError("invalid transfer guard kind", error, capacity);
      return JAX_GUARD_INVALID_ARGUMENT;
    }
    const bool explicit_transfer =
        kind == JAX_GUARD_DEVICE_TO_HOST ? thread_local_state.explicit_device_get
                                          : thread_local_state.explicit_device_put;
    const int action = EffectiveAction(kind, explicit_transfer);
    if (action == JAX_GUARD_ACTION_ALLOW) return JAX_GUARD_OK;
    std::string text;
    const int status = Format(formatter, user, &text, error, capacity);
    if (status != JAX_GUARD_OK) return status;
    if (action == JAX_GUARD_ACTION_LOG) {
      std::clog << TransferName(kind) << " transfer: " << text << std::endl;
      return JAX_GUARD_OK;
    }
    WriteError("Disallowed " + std::string(TransferName(kind)) +
                   " transfer: " + text,
               error, capacity);
    return JAX_GUARD_INVALID_ARGUMENT;
  }, error, capacity);
}

extern "C" int jax_guard_update_thread_guard(int enabled, char* error,
                                               size_t capacity) {
  return Catch([&]() -> int {
    std::lock_guard<std::mutex> lock(global_mu);
    if (enabled == 0) {
      global_state.thread_id.reset();
      return JAX_GUARD_OK;
    }
    const auto current = std::this_thread::get_id();
    if (global_state.thread_id.has_value() && *global_state.thread_id != current) {
      throw std::runtime_error(
          "The thread guard's global thread ID is already set. Nested thread "
          "guards in different threads are not supported.");
    }
    global_state.thread_id = current;
    return JAX_GUARD_OK;
  }, error, capacity);
}

extern "C" int jax_guard_check_thread_guard(JaxGuardProcessIndexFn probe,
                                               void* user, size_t count,
                                               char* error, size_t capacity) {
  return Catch([&]() -> int {
    std::lock_guard<std::mutex> lock(global_mu);
    if (!global_state.thread_id.has_value()) return JAX_GUARD_OK;
    if (probe == nullptr || count == 0) {
      WriteError("device list must not be empty", error, capacity);
      return JAX_GUARD_INVALID_ARGUMENT;
    }
    int32_t first = 0;
    char probe_error[512] = {};
    if (probe(user, 0, &first, probe_error, sizeof(probe_error)) != 0) {
      WriteError(probe_error[0] == '\0' ? "process index probe failed"
                                        : probe_error,
                 error, capacity);
      return JAX_GUARD_CALLBACK_ERROR;
    }
    bool is_multiprocess = false;
    for (size_t i = 0; i < count; ++i) {
      int32_t process_index = 0;
      std::memset(probe_error, 0, sizeof(probe_error));
      if (probe(user, i, &process_index, probe_error, sizeof(probe_error)) != 0) {
        WriteError(probe_error[0] == '\0' ? "process index probe failed"
                                          : probe_error,
                   error, capacity);
        return JAX_GUARD_CALLBACK_ERROR;
      }
      if (process_index != first) {
        is_multiprocess = true;
        break;
      }
    }
    if (!is_multiprocess || std::this_thread::get_id() == *global_state.thread_id) {
      return JAX_GUARD_OK;
    }
    std::ostringstream current;
    std::ostringstream owner;
    current << std::this_thread::get_id();
    owner << *global_state.thread_id;
    WriteError("A multi-process JAX operation was called from thread " +
                   current.str() +
                   ". This is not allowed because the thread guard was set in "
                   "thread " + owner.str() + ".",
               error, capacity);
    return JAX_GUARD_FAILED_PRECONDITION;
  }, error, capacity);
}
extern "C" JAX_GUARD_EXPORT const JaxGuardApi* jax_guard_api(void) {
  static const JaxGuardApi api = {
      sizeof(JaxGuardApi), 0, 1,
      jax_guard_global_state, jax_guard_thread_local_state,
      jax_guard_state_get_transfer, jax_guard_state_set_transfer,
      jax_guard_state_get_garbage_collection, jax_guard_state_set_garbage_collection,
      jax_guard_state_get_explicit_device_put, jax_guard_state_set_explicit_device_put,
      jax_guard_state_get_explicit_device_get, jax_guard_state_set_explicit_device_get,
      jax_guard_get_transfer_action, jax_guard_get_garbage_collection_level,
      jax_guard_apply_transfer, jax_guard_update_thread_guard,
      jax_guard_check_thread_guard};
  return &api;
}