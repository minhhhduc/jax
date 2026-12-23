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

#include "config_c_api.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config_core.h"

namespace config_core = ::jax::config_core;

namespace {

thread_local std::string last_error;

int32_t Fail(int32_t status, std::string message) {
  last_error = std::move(message);
  return status;
}

int32_t InvalidArgument(std::string message) {
  return Fail(JAX_CONFIG_ERROR_INVALID_ARGUMENT, std::move(message));
}

config_core::Handle ToCore(JaxConfigHandle handle) {
  config_core::Handle result;
  result.value = reinterpret_cast<config_core::Value*>(handle.value);
  result.ops =
      reinterpret_cast<const config_core::ValueOps*>(handle.ops);
  return result;
}

JaxConfigHandle FromCore(const config_core::Handle& handle) {
  JaxConfigHandle result;
  result.value = reinterpret_cast<JaxConfigValue*>(handle.value);
  result.ops = reinterpret_cast<const JaxConfigValueOps*>(handle.ops);
  return result;
}

JaxConfigHandle UnsetHandle() {
  JaxConfigHandle result;
  result.value = nullptr;
  result.ops = nullptr;
  return result;
}

void ReleaseAll(std::vector<config_core::Handle>* handles) {
  for (const config_core::Handle& handle : *handles) {
    if (handle.value != nullptr) {
      handle.ops->release(handle.value);
    }
  }
  handles->clear();
}

bool ValidKind(uint32_t kind) {
  return kind == JAX_CONFIG_SNAPSHOT_JIT || kind == JAX_CONFIG_SNAPSHOT_TRACE ||
         kind == JAX_CONFIG_SNAPSHOT_JAXPR_EQN_CTX;
}

std::vector<config_core::Handle> Snapshot(uint32_t kind) {
  auto& core = config_core::Core::Instance();
  switch (kind) {
    case JAX_CONFIG_SNAPSHOT_JIT:
      return core.JitConfigs();
    case JAX_CONFIG_SNAPSHOT_TRACE:
      return core.TraceContext();
    default:
      return core.JaxprEqnCtxValues();
  }
}

struct VisitAdapter {
  int (*visit)(void* user, JaxConfigValue* value);
  void* user;
};

int VisitThunk(void* user, config_core::Value* value) {
  auto* adapter = static_cast<VisitAdapter*>(user);
  return adapter->visit(adapter->user,
                        reinterpret_cast<JaxConfigValue*>(value));
}

}  // namespace

namespace {

int32_t Register(const char* name, JaxConfigHandle value,
                            uint8_t include_in_jit_key,
                            uint8_t include_in_trace_context,
                            uint8_t include_in_jaxpr_eqn_ctx,
                            int32_t* out_key) {
  if (name == nullptr || out_key == nullptr) {
    return InvalidArgument("register requires a name and an output key");
  }
  if (value.value != nullptr && value.ops == nullptr) {
    return InvalidArgument("configuration value requires lifetime ops");
  }
  try {
    *out_key = config_core::Core::Instance().Register(
        std::string(name), ToCore(value), include_in_jit_key != 0,
        include_in_trace_context != 0, include_in_jaxpr_eqn_ctx != 0);
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_ARGUMENT, error.what());
  }
}

size_t Count(void) {
  try {
    return config_core::Core::Instance().Count();
  } catch (const std::exception& error) {
    // No status channel exists for this query; report an empty registry and
    // keep the diagnostic available through `last_error`.
    Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
    return 0;
  }
}

const char* Name(int32_t key) {
  if (key < 0) {
    last_error = "invalid configuration key";
    return nullptr;
  }
  try {
    auto& core = config_core::Core::Instance();
    if (static_cast<size_t>(key) >= core.Count()) {
      last_error = "invalid configuration key";
      return nullptr;
    }
    return core.Name(key).c_str();
  } catch (const std::exception& error) {
    Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
    return nullptr;
  }
}

const char* LastError(void) {
  return last_error.empty() ? nullptr : last_error.c_str();
}

int32_t Get(int32_t key, JaxConfigHandle* out) {
  if (out == nullptr) {
    return InvalidArgument("get requires an output handle");
  }
  try {
    *out = FromCore(config_core::Core::Instance().Get(key));
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t GetGlobal(int32_t key, JaxConfigHandle* out) {
  if (out == nullptr) {
    return InvalidArgument("get_global requires an output handle");
  }
  try {
    *out = FromCore(config_core::Core::Instance().GetGlobal(key));
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t GetLocal(int32_t key, JaxConfigHandle* out,
                             uint8_t* out_is_set) {
  if (out == nullptr || out_is_set == nullptr) {
    return InvalidArgument("get_local requires an output handle and flag");
  }
  try {
    std::optional<config_core::Handle> local =
        config_core::Core::Instance().GetLocal(key);
    if (!local.has_value()) {
      *out_is_set = 0;
      return JAX_CONFIG_OK;
    }
    *out = FromCore(*local);
    *out_is_set = 1;
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t SetGlobal(int32_t key, JaxConfigHandle value) {
  if (value.value == nullptr) {
    return InvalidArgument("set_global requires a value; use unset only locally");
  }
  try {
    config_core::Core::Instance().SetGlobal(key, ToCore(value));
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t SetLocal(int32_t key, JaxConfigHandle value,
                             uint8_t is_set) {
  if (is_set != 0 && value.value == nullptr) {
    return InvalidArgument("set_local value is null while marked as set");
  }
  try {
    std::optional<config_core::Handle> incoming;
    if (is_set != 0) {
      incoming = ToCore(value);
    }
    config_core::Core::Instance().SetLocal(key, incoming);
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t SwapLocal(int32_t key, JaxConfigHandle value, uint8_t is_set,
                              JaxConfigHandle* out_previous,
                              uint8_t* out_previous_is_set) {
  if (out_previous == nullptr || out_previous_is_set == nullptr) {
    return InvalidArgument("swap_local requires previous-value outputs");
  }
  if (is_set != 0 && value.value == nullptr) {
    return InvalidArgument("swap_local value is null while marked as set");
  }
  try {
    std::optional<config_core::Handle> incoming;
    if (is_set != 0) {
      incoming = ToCore(value);
    }
    std::optional<config_core::Handle> previous =
        config_core::Core::Instance().SwapLocal(key, incoming);
    if (!previous.has_value()) {
      *out_previous = UnsetHandle();
      *out_previous_is_set = 0;
      return JAX_CONFIG_OK;
    }
    *out_previous = FromCore(*previous);
    *out_previous_is_set = 1;
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t SnapshotLen(uint32_t kind, size_t* out_len) {
  if (out_len == nullptr) {
    return InvalidArgument("snapshot_len requires an output length");
  }
  if (!ValidKind(kind)) {
    return InvalidArgument("unknown snapshot kind");
  }
  try {
    std::vector<config_core::Handle> handles = Snapshot(kind);
    *out_len = handles.size();
    ReleaseAll(&handles);
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INTERNAL, error.what());
  }
}

int32_t SnapshotCopy(uint32_t kind, JaxConfigHandle* out, size_t capacity,
                                size_t* out_len) {
  if (out_len == nullptr) {
    return InvalidArgument("snapshot requires an output length");
  }
  if (!ValidKind(kind)) {
    return InvalidArgument("unknown snapshot kind");
  }
  try {
    std::vector<config_core::Handle> handles = Snapshot(kind);
    *out_len = handles.size();
    if (handles.size() > capacity || (handles.size() > 0 && out == nullptr)) {
      ReleaseAll(&handles);
      return JAX_CONFIG_NEED_CAPACITY;
    }
    for (size_t index = 0; index < handles.size(); ++index) {
      out[index] = FromCore(handles[index]);
    }
    // Ownership moved into the caller's buffer.
    handles.clear();
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INTERNAL, error.what());
  }
}

int32_t SnapshotNames(uint32_t kind, const char** out,
                                  size_t capacity, size_t* out_len) {
  if (out_len == nullptr) {
    return InvalidArgument("snapshot_names requires an output length");
  }
  if (!ValidKind(kind)) {
    return InvalidArgument("unknown snapshot kind");
  }
  try {
    auto& core = config_core::Core::Instance();
    std::vector<int> keys;
    switch (kind) {
      case JAX_CONFIG_SNAPSHOT_JIT:
        keys = core.JitConfigKeys();
        break;
      case JAX_CONFIG_SNAPSHOT_TRACE:
        keys = core.TraceContextKeys();
        break;
      default:
        keys = core.JaxprEqnCtxKeys();
        break;
    }
    *out_len = keys.size();
    if (keys.size() > capacity || (keys.size() > 0 && out == nullptr)) {
      return JAX_CONFIG_NEED_CAPACITY;
    }
    // Registered names are append-only and stored in a deque, so these
    // borrowed pointers stay valid for the process lifetime.
    for (size_t index = 0; index < keys.size(); ++index) {
      out[index] = core.Name(keys[index]).c_str();
    }
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INTERNAL, error.what());
  }
}

int32_t SwapLocalJaxprEqnCtx(const JaxConfigHandle* values,
                                            size_t len,
                                            JaxConfigHandle* out_previous,
                                            size_t out_capacity) {
  if (len > 0 && (values == nullptr || out_previous == nullptr)) {
    return InvalidArgument("context swap requires input and output buffers");
  }
  if (out_capacity < len) {
    return InvalidArgument("context swap output buffer is too small");
  }
  std::vector<std::optional<config_core::Handle>> incoming;
  incoming.reserve(len);
  for (size_t index = 0; index < len; ++index) {
    if (values[index].value == nullptr && values[index].ops != nullptr) {
      return InvalidArgument("unset context slot carries lifetime ops");
    }
    if (values[index].value == nullptr) {
      incoming.push_back(std::nullopt);
    } else {
      incoming.push_back(ToCore(values[index]));
    }
  }
  try {
    std::vector<std::optional<config_core::Handle>> previous =
        config_core::Core::Instance().SwapLocalJaxprEqnCtx(incoming);
    for (size_t index = 0; index < previous.size(); ++index) {
      if (!previous[index].has_value()) {
        out_previous[index] = UnsetHandle();
      } else {
        out_previous[index] = FromCore(*previous[index]);
      }
    }
    return JAX_CONFIG_OK;
  } catch (const config_core::ArityError& error) {
    return Fail(JAX_CONFIG_ERROR_ARITY, error.what());
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_ARGUMENT, error.what());
  }
}

int32_t SetLocalJaxprEqnCtx(const JaxConfigHandle* values,
                                           size_t len) {
  if (len > 0 && values == nullptr) {
    return InvalidArgument("context set requires an input buffer");
  }
  std::vector<std::optional<config_core::Handle>> incoming;
  incoming.reserve(len);
  for (size_t index = 0; index < len; ++index) {
    if (values[index].value == nullptr && values[index].ops != nullptr) {
      return InvalidArgument("unset context slot carries lifetime ops");
    }
    if (values[index].value == nullptr) {
      incoming.push_back(std::nullopt);
    } else {
      incoming.push_back(ToCore(values[index]));
    }
  }
  try {
    config_core::Core::Instance().SetLocalJaxprEqnCtx(incoming);
    return JAX_CONFIG_OK;
  } catch (const config_core::ArityError& error) {
    return Fail(JAX_CONFIG_ERROR_ARITY, error.what());
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_ARGUMENT, error.what());
  }
}

int32_t VisitValues(int32_t key, void* user,
                                int (*visit)(void* user,
                                             JaxConfigValue* value)) {
  if (visit == nullptr) {
    return InvalidArgument("visit_values requires a callback");
  }
  VisitAdapter adapter{visit, user};
  try {
    config_core::Core::Instance().VisitValues(
        key, &adapter, [](void* state, config_core::Value* value) {
          return VisitThunk(state, value);
        });
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

int32_t ClearValues(int32_t key) {
  try {
    config_core::Core::Instance().ClearValues(key);
    return JAX_CONFIG_OK;
  } catch (const std::exception& error) {
    return Fail(JAX_CONFIG_ERROR_INVALID_KEY, error.what());
  }
}

}  // namespace

namespace {

const JaxConfigApi kApi = {
    sizeof(JaxConfigApi),
    JAX_CONFIG_API_MAJOR,
    JAX_CONFIG_API_MINOR,
    &Register,
    &Count,
    &Name,
    &LastError,
    &Get,
    &GetGlobal,
    &GetLocal,
    &SetGlobal,
    &SetLocal,
    &SwapLocal,
    &SnapshotLen,
    &SnapshotCopy,
    &SnapshotNames,
    &SwapLocalJaxprEqnCtx,
    &SetLocalJaxprEqnCtx,
    &VisitValues,
    &ClearValues,
};

}  // namespace

extern "C" JAX_CONFIG_EXPORT const JaxConfigApi* jax_config_api(void) {
  return &kApi;
}
