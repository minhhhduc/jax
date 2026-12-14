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

#ifndef JAXLIB_CONFIG_C_API_H_
#define JAXLIB_CONFIG_C_API_H_

#include <stddef.h>
#include <stdint.h>

// Python-free C ABI over the configuration core.
//
// The surface is an immutable function table published through a single
// exported symbol, so a Rust consumer can use the same header whether the
// implementation is linked statically or loaded from a shared library.
//
// Values stay owned by the caller's runtime: the core stores opaque,
// reference-counted handles and only ever calls the supplied `retain` and
// `release` operations. Every handle this ABI returns is a new reference that
// the caller must release. A handle with `value == NULL` is the "unset"
// sentinel and must not carry ops.

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define JAX_CONFIG_EXPORT __declspec(dllexport)
#else
#define JAX_CONFIG_EXPORT __attribute__((visibility("default")))
#endif

typedef struct JaxConfigValue JaxConfigValue;

typedef struct JaxConfigValueOps {
  JaxConfigValue* (*retain)(JaxConfigValue* value);
  void (*release)(JaxConfigValue* value);
} JaxConfigValueOps;

typedef struct JaxConfigHandle {
  JaxConfigValue* value; /* NULL means unset */
  const JaxConfigValueOps* ops;
} JaxConfigHandle;

typedef enum JaxConfigSnapshotKind {
  JAX_CONFIG_SNAPSHOT_JIT = 0,
  JAX_CONFIG_SNAPSHOT_TRACE = 1,
  JAX_CONFIG_SNAPSHOT_JAXPR_EQN_CTX = 2
} JaxConfigSnapshotKind;

#define JAX_CONFIG_API_MAJOR 0
#define JAX_CONFIG_API_MINOR 1

#define JAX_CONFIG_OK 0
/* The caller's buffer was too small; the required length is reported. */
#define JAX_CONFIG_NEED_CAPACITY 1
#define JAX_CONFIG_ERROR_INVALID_KEY (-1)
#define JAX_CONFIG_ERROR_ARITY (-2)
#define JAX_CONFIG_ERROR_INVALID_ARGUMENT (-3)

typedef struct JaxConfigApi {
  size_t struct_size;
  uint32_t major;
  uint32_t minor;

  /* Registers an option; the core takes its own reference on `value`. */
  int32_t (*register_config)(const char* name, JaxConfigHandle value,
                             uint8_t include_in_jit_key,
                             uint8_t include_in_trace_context,
                             uint8_t include_in_jaxpr_eqn_ctx,
                             int32_t* out_key);

  /* Number of registered options. */
  size_t (*count)(void);

  /* Registered name, valid for the process lifetime. NULL for a bad key. */
  const char* (*name)(int32_t key);

  /* Message for the most recent failing call on this thread, or NULL. */
  const char* (*last_error)(void);

  /* Local-or-global value. */
  int32_t (*get)(int32_t key, JaxConfigHandle* out);
  /* Global value. */
  int32_t (*get_global)(int32_t key, JaxConfigHandle* out);
  /* Thread-local value; `*out_is_set == 0` leaves `*out` untouched. */
  int32_t (*get_local)(int32_t key, JaxConfigHandle* out, uint8_t* out_is_set);

  int32_t (*set_global)(int32_t key, JaxConfigHandle value);
  /* `is_set == 0` clears the thread-local entry. */
  int32_t (*set_local)(int32_t key, JaxConfigHandle value, uint8_t is_set);
  /* Installs `value` and returns the previous thread-local state. */
  int32_t (*swap_local)(int32_t key, JaxConfigHandle value, uint8_t is_set,
                        JaxConfigHandle* out_previous,
                        uint8_t* out_previous_is_set);

  /* Length of a snapshot without copying. */
  int32_t (*snapshot_len)(uint32_t kind, size_t* out_len);
  /* Copies `*out_len` handles, each a new reference owned by the caller. */
  int32_t (*snapshot)(uint32_t kind, JaxConfigHandle* out, size_t capacity,
                      size_t* out_len);
  /* Copies `*out_len` names as borrowed, process-lifetime strings. */
  int32_t (*snapshot_names)(uint32_t kind, const char** out, size_t capacity,
                            size_t* out_len);

  /* Exact-arity thread-local context swap; `out_previous` has `len` entries. */
  int32_t (*swap_local_jaxpr_eqn_ctx)(const JaxConfigHandle* values, size_t len,
                                      JaxConfigHandle* out_previous,
                                      size_t out_capacity);
  /* Exact-arity thread-local context installation. */
  int32_t (*set_local_jaxpr_eqn_ctx)(const JaxConfigHandle* values, size_t len);

  /* Visits every stored value for `key` without holding core locks. */
  int32_t (*visit_values)(int32_t key, void* user,
                          int (*visit)(void* user, JaxConfigValue* value));
  /* Releases every stored value for `key`; the registration survives. */
  int32_t (*clear_values)(int32_t key);
} JaxConfigApi;

/* The single exported entry point. */
JAX_CONFIG_EXPORT const JaxConfigApi* jax_config_api(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // JAXLIB_CONFIG_C_API_H_
