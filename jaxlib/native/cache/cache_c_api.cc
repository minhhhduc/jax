/* Copyright 2026 The JAX Authors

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

#include "cache_c_api.h"

#include <exception>
#include <string>

#include "cache_core.h"
#include "weak_cache_core.h"

namespace {
thread_local std::string g_last_error;

void SetError(const char* message) { g_last_error = message == nullptr ? "" : message; }
void SetError(const std::exception& error) { g_last_error = error.what(); }

jax::cache::ObjectKeyView ConvertKey(const JaxCacheKeyView& key) {
  return jax::cache::ObjectKeyView{key.context,
                                   key.kwnames,
                                   key.kwnames_len,
                                   key.args,
                                   key.args_len,
                                   key.treedef,
                                   key.has_treedef != 0 ? 1 : 0};
}

struct WeakHandle {
  jax::cache::WeakCache cache;
  WeakHandle(JaxCacheCallbacks callbacks, int64_t maxsize, uint32_t num_shards)
      : cache(jax::cache::Callbacks{callbacks.user, callbacks.hash,
                                    callbacks.equal, callbacks.value_retain,
                                    callbacks.value_release, callbacks.compute,
                                    callbacks.key_hash, callbacks.weak_hash,
                                    callbacks.weak_equal, callbacks.weak_retain,
                                    callbacks.weak_release, callbacks.object_equal,
                                    callbacks.object_retain,
                                    callbacks.object_release,
                                    callbacks.compute_key},
              maxsize, num_shards) {}
};
struct Handle {
  jax::cache::StrongCache cache;

  Handle(JaxCacheCallbacks callbacks, int64_t maxsize, uint32_t num_shards)
      : cache(jax::cache::Callbacks{callbacks.user, callbacks.hash,
                                    callbacks.equal, callbacks.value_retain,
                                    callbacks.value_release, callbacks.compute,
                                    callbacks.key_hash, nullptr, nullptr, nullptr, nullptr,
                                    callbacks.object_equal,
                                    callbacks.object_retain, callbacks.object_release,
                                    callbacks.compute_key},
              maxsize, num_shards) {}
};

int CreateStrong(const JaxCacheCallbacks* callbacks, int64_t maxsize,
                 uint32_t num_shards, void** out_cache) noexcept {
  try {
    if (callbacks == nullptr || out_cache == nullptr || num_shards == 0) {
      SetError("invalid strong cache creation argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_cache = new Handle(*callbacks, maxsize, num_shards);
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown strong cache creation failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

void Destroy(void* raw) noexcept {
  try {
    delete static_cast<Handle*>(raw);
  } catch (const std::exception& error) {
    SetError(error);
  } catch (...) {
    SetError("unknown cache destruction failure");
  }
}

int Lookup(void* raw, const uint8_t* data, size_t len,
           void** out_value) noexcept {
  try {
    if (raw == nullptr || out_value == nullptr) {
      SetError("invalid cache lookup argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_value = static_cast<Handle*>(raw)->cache.Lookup(data, len);
    return *out_value == nullptr ? JAX_CACHE_NOT_FOUND : JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache lookup failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int Insert(void* raw, const uint8_t* data, size_t len, void* value) noexcept {
  try {
    if (raw == nullptr || value == nullptr) {
      SetError("invalid cache insertion argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    static_cast<Handle*>(raw)->cache.Insert(data, len, value);
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache insertion failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int Call(void* raw, const uint8_t* data, size_t len,
         void** out_value) noexcept {
  try {
    if (raw == nullptr || out_value == nullptr) {
      SetError("invalid cache call argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_value = static_cast<Handle*>(raw)->cache.Call(data, len);
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache call failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int LookupKey(void* raw, const JaxCacheKeyView* key,
              void** out_value) noexcept {
  try {
    if (raw == nullptr || key == nullptr || out_value == nullptr) {
      SetError("invalid structured cache lookup argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_value = static_cast<Handle*>(raw)->cache.LookupObject(ConvertKey(*key));
    return *out_value == nullptr ? JAX_CACHE_NOT_FOUND : JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown structured cache lookup failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int InsertKey(void* raw, const JaxCacheKeyView* key, void* value) noexcept {
  try {
    if (raw == nullptr || key == nullptr || value == nullptr) {
      SetError("invalid structured cache insertion argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    static_cast<Handle*>(raw)->cache.InsertObject(ConvertKey(*key), value);
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown structured cache insertion failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int CallKey(void* raw, const JaxCacheKeyView* key,
            void** out_value) noexcept {
  try {
    if (raw == nullptr || key == nullptr || out_value == nullptr) {
      SetError("invalid structured cache call argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_value = static_cast<Handle*>(raw)->cache.CallObject(ConvertKey(*key));
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error);
    return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown structured cache call failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int CreateWeak(const JaxCacheCallbacks* callbacks, int64_t maxsize,
               uint32_t num_shards, void** out_cache) noexcept {
  try {
    if (callbacks == nullptr || out_cache == nullptr || num_shards == 0) {
      SetError("invalid weak cache creation argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_cache = new WeakHandle(*callbacks, maxsize, num_shards);
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache creation failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

void DestroyWeak(void* raw) noexcept {
  try {
    delete static_cast<WeakHandle*>(raw);
  } catch (const std::exception& error) {
    SetError(error);
  } catch (...) {
    SetError("unknown weak cache destruction failure");
  }
}

int LookupWeak(void* raw, const JaxCacheKeyView* key,
               const void* const* weak_keys, size_t weak_keys_len,
               void** out_value) noexcept {
  try {
    if (raw == nullptr || key == nullptr || out_value == nullptr) {
      SetError("invalid weak cache lookup argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_value = static_cast<WeakHandle*>(raw)->cache.Lookup(
        ConvertKey(*key), weak_keys, weak_keys_len);
    return *out_value == nullptr ? JAX_CACHE_NOT_FOUND : JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error); return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error); return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache lookup failure"); return JAX_CACHE_INTERNAL_ERROR;
  }
}

int InsertWeak(void* raw, const JaxCacheKeyView* key,
               const void* const* weak_keys, size_t weak_keys_len,
               void* value, int* out_inserted) noexcept {
  try {
    if (raw == nullptr || key == nullptr || value == nullptr ||
        out_inserted == nullptr) {
      SetError("invalid weak cache insertion argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    bool inserted = false;
    static_cast<WeakHandle*>(raw)->cache.Insert(
        ConvertKey(*key), weak_keys, weak_keys_len, value, &inserted);
    *out_inserted = inserted ? 1 : 0;
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error); return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error); return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache insertion failure"); return JAX_CACHE_INTERNAL_ERROR;
  }
}

int CallWeak(void* raw, const JaxCacheKeyView* key,
             const void* const* weak_keys, size_t weak_keys_len,
             void** out_value, int* out_inserted) noexcept {
  try {
    if (raw == nullptr || key == nullptr || out_value == nullptr ||
        out_inserted == nullptr) {
      SetError("invalid weak cache call argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    bool inserted = false;
    *out_value = static_cast<WeakHandle*>(raw)->cache.Call(
        ConvertKey(*key), weak_keys, weak_keys_len, &inserted);
    *out_inserted = inserted ? 1 : 0;
    return JAX_CACHE_OK;
  } catch (const jax::cache::CallbackError& error) {
    SetError(error); return JAX_CACHE_CALLBACK_ERROR;
  } catch (const std::exception& error) {
    SetError(error); return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache call failure"); return JAX_CACHE_INTERNAL_ERROR;
  }
}

int ExpireWeak(void* raw, void* weak_key) noexcept {
  try {
    if (raw == nullptr || weak_key == nullptr) {
      SetError("invalid weak cache expiration argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    static_cast<WeakHandle*>(raw)->cache.Expire(weak_key);
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error); return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache expiration failure"); return JAX_CACHE_INTERNAL_ERROR;
  }
}
int ClearWeak(void* raw) noexcept {
  try {
    if (raw == nullptr) {
      SetError("invalid weak cache clear argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    static_cast<WeakHandle*>(raw)->cache.Clear();
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown weak cache clear failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}
int Clear(void* raw) noexcept {
  try {
    if (raw == nullptr) {
      SetError("invalid cache clear argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    static_cast<Handle*>(raw)->cache.Clear();
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache clear failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

int Info(void* raw, JaxCacheInfo* out_info) noexcept {
  try {
    if (raw == nullptr || out_info == nullptr) {
      SetError("invalid cache info argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    auto info = static_cast<Handle*>(raw)->cache.Info();
    out_info->hits = info.hits;
    out_info->misses = info.misses;
    out_info->maxsize = info.maxsize;
    out_info->currsize = info.currsize;
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache info failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

const JaxCacheApi kApi = {sizeof(JaxCacheApi), 0, 7, &CreateStrong, &Destroy,
                          &Lookup, &Insert, &Call, &LookupKey, &InsertKey,
                          &CallKey, &CreateWeak, &DestroyWeak, &LookupWeak,
                          &InsertWeak, &CallWeak, &ExpireWeak, &ClearWeak, &Clear, &Info,
                          []() -> const char* { return g_last_error.c_str(); }};
}  // namespace

extern "C" JAX_CACHE_EXPORT const JaxCacheApi* jax_cache_api(void) {
  return &kApi;
}