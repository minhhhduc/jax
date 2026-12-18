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

typedef struct JaxCacheKeyView {
  void* context;
  const void* const* kwnames;
  size_t kwnames_len;
  const void* const* args;
  size_t args_len;
  void* treedef;
  int has_treedef;
} JaxCacheKeyView;

typedef struct JaxCacheCallbacks {
  void* user;
  int (*hash)(void* user, const uint8_t* data, size_t len, uint64_t* out_hash);
  int (*equal)(void* user, const uint8_t* left, size_t left_len,
               const uint8_t* right, size_t right_len, int* out_equal);
  void (*value_retain)(void* user, void* value);
  void (*value_release)(void* user, void* value);
  int (*compute)(void* user, const uint8_t* data, size_t len, void** out_value);
  int (*key_hash)(void* user, const JaxCacheKeyView* key, uint64_t* out_hash);
  int (*weak_hash)(void* user, const void* const* keys, size_t len, uint64_t* out_hash);
  int (*weak_equal)(void* user, void* left, void* right, int* out_equal);
  void (*weak_retain)(void* user, void* weak_handle);
  void (*weak_release)(void* user, void* weak_handle);
  int (*object_equal)(void* user, void* left, void* right, int* out_equal);
  void (*object_retain)(void* user, void* object);
  void (*object_release)(void* user, void* object);
  int (*compute_key)(void* user, const JaxCacheKeyView* key, void** out_value);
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
  int (*lookup_key)(void* cache, const JaxCacheKeyView* key,
                    void** out_value);
  int (*insert_key)(void* cache, const JaxCacheKeyView* key, void* value);
  int (*call_key)(void* cache, const JaxCacheKeyView* key, void** out_value);
  int (*create_weak)(const JaxCacheCallbacks* callbacks, int64_t maxsize,
                       uint32_t num_shards, void** out_cache);
  void (*destroy_weak)(void* cache);
  int (*lookup_weak)(void* cache, const JaxCacheKeyView* key,
                     const void* const* weak_keys, size_t weak_keys_len,
                     void** out_value);
  int (*insert_weak)(void* cache, const JaxCacheKeyView* key,
                     const void* const* weak_keys, size_t weak_keys_len,
                     void* value, int* out_inserted);
  int (*call_weak)(void* cache, const JaxCacheKeyView* key,
                   const void* const* weak_keys, size_t weak_keys_len,
                   void** out_value, int* out_inserted);
  int (*expire_weak)(void* cache, void* weak_key);
  int (*clear_weak)(void* cache);
  int (*clear)(void* cache);
  int (*info)(void* cache, JaxCacheInfo* out_info);
  const char* (*last_error)(void);
} JaxCacheApi;

JAX_CACHE_EXPORT const JaxCacheApi* jax_cache_api(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // JAXLIB_NATIVE_CACHE_C_API_H_