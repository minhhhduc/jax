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

// Python-free C ABI extraction of the pinned JAX guard core.
#ifndef JAXLIB_GUARD_CORE_H_
#define JAXLIB_GUARD_CORE_H_
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(_WIN32)
#define JAX_GUARD_EXPORT __declspec(dllexport)
#else
#define JAX_GUARD_EXPORT __attribute__((visibility("default")))
#endif

typedef struct JaxGuardState JaxGuardState;
typedef enum JaxGuardTransferKind { JAX_GUARD_HOST_TO_DEVICE = 0, JAX_GUARD_DEVICE_TO_DEVICE = 1, JAX_GUARD_DEVICE_TO_HOST = 2 } JaxGuardTransferKind;
typedef enum JaxGuardTransferLevel { JAX_GUARD_ALLOW = 0, JAX_GUARD_LOG = 1, JAX_GUARD_DISALLOW = 2, JAX_GUARD_LOG_EXPLICIT = 3, JAX_GUARD_DISALLOW_EXPLICIT = 4 } JaxGuardTransferLevel;
typedef enum JaxGuardTransferAction { JAX_GUARD_ACTION_ALLOW = 0, JAX_GUARD_ACTION_LOG = 1, JAX_GUARD_ACTION_DISALLOW = 2 } JaxGuardTransferAction;
typedef enum JaxGuardGarbageCollectionLevel { JAX_GUARD_GC_ALLOW = 0, JAX_GUARD_GC_LOG = 1, JAX_GUARD_GC_FATAL = 2 } JaxGuardGarbageCollectionLevel;
enum { JAX_GUARD_OK = 0, JAX_GUARD_INVALID_ARGUMENT = 1, JAX_GUARD_FAILED_PRECONDITION = 2, JAX_GUARD_INTERNAL = 3, JAX_GUARD_CALLBACK_ERROR = 4 };

/* data/length are borrowed until the formatter returns. */
typedef int (*JaxGuardFormatterFn)(void* user, const char** data, size_t* length, char* error, size_t error_capacity);
/* Probes one device lazily; the core never materializes a device list. */
typedef int (*JaxGuardProcessIndexFn)(void* user, size_t index, int32_t* process_index, char* error, size_t error_capacity);

JAX_GUARD_EXPORT JaxGuardState* jax_guard_global_state(void);
JAX_GUARD_EXPORT JaxGuardState* jax_guard_thread_local_state(void);
int jax_guard_state_get_transfer(const JaxGuardState*, int kind, int* is_set, int* level, char*, size_t);
int jax_guard_state_set_transfer(JaxGuardState*, int kind, int is_set, int level, char*, size_t);
int jax_guard_state_get_garbage_collection(const JaxGuardState*, int* is_set, int* level, char*, size_t);
int jax_guard_state_set_garbage_collection(JaxGuardState*, int is_set, int level, char*, size_t);
int jax_guard_state_get_explicit_device_put(const JaxGuardState*, int* value, char*, size_t);
int jax_guard_state_set_explicit_device_put(JaxGuardState*, int value, char*, size_t);
int jax_guard_state_get_explicit_device_get(const JaxGuardState*, int* value, char*, size_t);
int jax_guard_state_set_explicit_device_get(JaxGuardState*, int value, char*, size_t);
int jax_guard_get_transfer_action(int kind, int explicit_transfer);
int jax_guard_get_garbage_collection_level(void);
int jax_guard_apply_transfer(int kind, JaxGuardFormatterFn formatter, void* user, char*, size_t);
int jax_guard_update_thread_guard(int enabled, char*, size_t);
int jax_guard_check_thread_guard(JaxGuardProcessIndexFn probe, void* user, size_t count, char*, size_t);
typedef struct JaxGuardApi {
  size_t struct_size;
  uint32_t major;
  uint32_t minor;
  JaxGuardState* (*global_state)(void);
  JaxGuardState* (*thread_local_state)(void);
  int (*state_get_transfer)(const JaxGuardState*, int, int*, int*, char*, size_t);
  int (*state_set_transfer)(JaxGuardState*, int, int, int, char*, size_t);
  int (*state_get_garbage_collection)(const JaxGuardState*, int*, int*, char*, size_t);
  int (*state_set_garbage_collection)(JaxGuardState*, int, int, char*, size_t);
  int (*state_get_explicit_device_put)(const JaxGuardState*, int*, char*, size_t);
  int (*state_set_explicit_device_put)(JaxGuardState*, int, char*, size_t);
  int (*state_get_explicit_device_get)(const JaxGuardState*, int*, char*, size_t);
  int (*state_set_explicit_device_get)(JaxGuardState*, int, char*, size_t);
  int (*get_transfer_action)(int, int);
  int (*get_garbage_collection_level)(void);
  int (*apply_transfer)(int, JaxGuardFormatterFn, void*, char*, size_t);
  int (*update_thread_guard)(int, char*, size_t);
  int (*check_thread_guard)(JaxGuardProcessIndexFn, void*, size_t, char*, size_t);
} JaxGuardApi;

JAX_GUARD_EXPORT const JaxGuardApi* jax_guard_api(void);
#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // JAXLIB_GUARD_CORE_H_