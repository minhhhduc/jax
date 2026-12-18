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

#ifndef JAXLIB_NATIVE_CACHE_CORE_H_
#define JAXLIB_NATIVE_CACHE_CORE_H_

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cache_c_api.h"
#include "reentrant_hash_map.h"

namespace jax::cache {

// Source attribution: adapted from the pinned jaxlib/strong_lru_cache.h
// StrongKeyView/StrongKey definitions (lines 31-112), with nanobind and
// PyTreeDef ownership represented by explicit C ABI callbacks.
using ObjectKeyView = JaxCacheKeyView;

struct Callbacks {
  void* user = nullptr;
  int (*hash)(void*, const uint8_t*, size_t, uint64_t*) = nullptr;
  int (*equal)(void*, const uint8_t*, size_t, const uint8_t*, size_t,
               int*) = nullptr;
  void (*value_retain)(void*, void*) = nullptr;
  void (*value_release)(void*, void*) = nullptr;
  int (*compute)(void*, const uint8_t*, size_t, void**) = nullptr;
  int (*key_hash)(void*, const ObjectKeyView*, uint64_t*) = nullptr;
  int (*weak_hash)(void*, const void* const*, size_t, uint64_t*) = nullptr;
  int (*weak_equal)(void*, void*, void*, int*) = nullptr;
  void (*weak_retain)(void*, void*) = nullptr;
  void (*weak_release)(void*, void*) = nullptr;
  int (*object_equal)(void*, void*, void*, int*) = nullptr;
  void (*object_retain)(void*, void*) = nullptr;
  void (*object_release)(void*, void*) = nullptr;
  int (*compute_key)(void*, const ObjectKeyView*, void**) = nullptr;
};

struct ObjectKeyParts {
  Callbacks callbacks;
  void* context = nullptr;
  std::vector<void*> kwnames;
  std::vector<void*> args;
  void* treedef = nullptr;
  bool has_treedef = false;
  ~ObjectKeyParts();
};

class CallbackError : public std::runtime_error {
 public:
  explicit CallbackError(const char* message) : std::runtime_error(message) {}
};

class StrongKey {
 public:
  StrongKey(std::vector<uint8_t> bytes, uint64_t hash)
      : bytes_(std::make_shared<const std::vector<uint8_t>>(std::move(bytes))),
        hash_(hash) {}
  StrongKey(std::shared_ptr<ObjectKeyParts> parts, uint64_t hash)
      : object_parts_(std::move(parts)), hash_(hash) {}

  const std::vector<uint8_t>& bytes() const { return *bytes_; }
  uint64_t hash() const { return hash_; }
  const void* identity() const { return bytes_.get(); }
  bool IsObject() const { return object_parts_ != nullptr; }
  const ObjectKeyParts* object_parts() const { return object_parts_.get(); }

  struct PointerStrongKey {
    std::shared_ptr<const std::vector<uint8_t>> bytes;
    uint64_t hash;
  };
  struct ObjectPointerKey {
    const ObjectKeyParts* parts;
    uint64_t hash;
  };

  struct CachedHash {
    size_t operator()(const StrongKey& key) const {
      return static_cast<size_t>(key.hash());
    }
    size_t operator()(const PointerStrongKey& key) const {
      return static_cast<size_t>(key.hash);
    }
    size_t operator()(const ObjectPointerKey& key) const {
      return static_cast<size_t>(key.hash);
    }
  };

  struct SafeEqual {
    Callbacks callbacks;
    bool operator()(StrongKey a, StrongKey b) const;
    bool operator()(StrongKey a, const PointerStrongKey& b) const {
      return a.hash() == b.hash && a.bytes_.get() == b.bytes.get();
    }
    bool operator()(StrongKey a, const ObjectPointerKey& b) const;
  };

 private:
  friend struct SafeEqual;
  friend class StrongCache;
  std::shared_ptr<const std::vector<uint8_t>> bytes_;
  std::shared_ptr<ObjectKeyParts> object_parts_;
  uint64_t hash_;
};

StrongKey MakeObjectKey(const ObjectKeyView& view, const Callbacks& callbacks);

struct CacheInfo {
  int64_t hits = 0;
  int64_t misses = 0;
  int64_t maxsize = 0;
  int64_t currsize = 0;
};

class StrongCache;

struct StrongCacheEntry {
  StrongCache* parent;
  StrongKey key;
  void* value = nullptr;
  std::condition_variable_any completion;
  bool completed = false;
  std::thread::id thread_id = std::this_thread::get_id();

  struct LRUNode {
    StrongCacheEntry* next = nullptr;
    LRUNode* prev = nullptr;
  } lru_node;

  StrongCacheEntry(StrongCache* parent, StrongKey key)
      : parent(parent), key(std::move(key)) {}
  ~StrongCacheEntry();

  bool IsLinked() const { return lru_node.prev != nullptr; }
  void Unlink();
};

class StrongCache {
 public:
  StrongCache(Callbacks callbacks, int64_t maxsize, size_t num_shards);
  StrongCache(const StrongCache&) = delete;
  StrongCache& operator=(const StrongCache&) = delete;
  ~StrongCache();

  void Insert(const uint8_t* data, size_t len, void* value);
  void* Call(const uint8_t* data, size_t len);
  void* Lookup(const uint8_t* data, size_t len);
  void InsertObject(const ObjectKeyView& view, void* value);
  void* CallObject(const ObjectKeyView& view);
  void* LookupObject(const ObjectKeyView& view);
  void Clear();
  CacheInfo Info() const;

 private:
  using EntryPtr = std::shared_ptr<StrongCacheEntry>;
  using Cache = ReentrantHashMap<StrongKey, EntryPtr, StrongKey::CachedHash,
                                 StrongKey::SafeEqual>;

  struct Shard {
    mutable std::recursive_mutex lock;
    Cache entries;
    int64_t lru_size = 0;
    StrongCacheEntry::LRUNode lru_head;
    int64_t misses = 0;
    int64_t total_queries = 0;

    explicit Shard(const StrongKey::SafeEqual& equal) : entries(0, {}, equal) {
      lru_head.prev = &lru_head;
    }
  };

  StrongKey MakeKey(const uint8_t* data, size_t len);
  void InsertKey(const StrongKey& key, void* value);
  void* LookupKey(const StrongKey& key);
  void* CallKey(const StrongKey& key, const ObjectKeyView* view,
                const uint8_t* data, size_t len);
  friend struct StrongCacheEntry;
  void Unlink(StrongCacheEntry* entry);
  void PushFront(Shard& shard, StrongCacheEntry* entry);
  void MoveToFront(Shard& shard, StrongCacheEntry* entry);
  EntryPtr EvictLeastRecentlyUsed(Shard& shard);
  void ClearShard(Shard& shard, std::vector<EntryPtr>& retired);

  Callbacks callbacks_;
  int64_t maxsize_;
  size_t num_shards_;
  std::vector<std::unique_ptr<Shard>> shards_;
};

}  // namespace jax::cache

#endif  // JAXLIB_NATIVE_CACHE_CORE_H_