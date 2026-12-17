#ifndef JAXLIB_NATIVE_CACHE_C_API_H_
#define JAXLIB_NATIVE_CACHE_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define JAX_CACHE_EXPORT __declspec(dllexport)
#else
#define JAX_CACHE_EXPORT __attribute__((visibility("default")))
#endif

enum {
  JAX_CACHE_OK = 0,
  JAX_CACHE_NOT_FOUND = 1,
  JAX_CACHE_CALLBACK_ERROR = -1,
  JAX_CACHE_INVALID_ARGUMENT = -2,
  JAX_CACHE_INTERNAL_ERROR = -3,
  JAX_CACHE_UNSUPPORTED = -4,
};

typedef struct JaxCacheCallbacks {
  void* user;
  int (*hash)(void* user, const uint8_t* data, size_t len, uint64_t* out_hash);
  int (*equal)(void* user, const uint8_t* left, size_t left_len,
               const uint8_t* right, size_t right_len, int* out_equal);
  void (*value_retain)(void* user, void* value);
  void (*value_release)(void* user, void* value);
  int (*compute)(void* user, const uint8_t* data, size_t len, void** out_value);
} JaxCacheCallbacks;

typedef struct JaxCacheInfo {
  int64_t hits;
  int64_t misses;
  int64_t maxsize;
  int64_t currsize;
} JaxCacheInfo;

typedef struct JaxCacheApi {
  size_t struct_size;
  uint32_t major;
  uint32_t minor;
  int (*create_strong)(const JaxCacheCallbacks* callbacks, int64_t maxsize,
                       uint32_t num_shards, void** out_cache);
  void (*destroy)(void* cache);
  int (*lookup)(void* cache, const uint8_t* data, size_t len,
                void** out_value);
  int (*insert)(void* cache, const uint8_t* data, size_t len, void* value);
  int (*call)(void* cache, const uint8_t* data, size_t len, void** out_value);
  int (*clear)(void* cache);
  int (*info)(void* cache, JaxCacheInfo* out_info);
  const char* (*last_error)(void);
} JaxCacheApi;

JAX_CACHE_EXPORT const JaxCacheApi* jax_cache_api(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // JAXLIB_NATIVE_CACHE_C_API_H_