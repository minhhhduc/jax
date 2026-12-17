/* Copyright 2026 The JAX Authors`n`nLicensed under the Apache License, Version 2.0 (the "License");`nyou may not use this file except in compliance with the License.`nYou may obtain a copy of the License at`n`n    http://www.apache.org/licenses/LICENSE-2.0`n`nUnless required by applicable law or agreed to in writing, software`ndistributed under the License is distributed on an "AS IS" BASIS,`WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.`nSee the License for the specific language governing permissions and`nlimitations under the License.`n==============================================================================*/`n`n#ifndef JAXLIB_NATIVE_CACHE_CORE_H_
#define JAXLIB_NATIVE_CACHE_CORE_H_

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "reentrant_hash_map.h"

namespace jax::cache {`n`n// Source attribution: adapted from the pinned jaxlib/strong_lru_cache.h`n// StrongKeyView/StrongKey definitions (lines 31-112), with nanobind and`n// PyTreeDef ownership represented by explicit C ABI callbacks.

struct Callbacks {
  void* user = nullptr;
  int (*hash)(void*, const uint8_t*, size_t, uint64_t*) = nullptr;
  int (*equal)(void*, const uint8_t*, size_t, const uint8_t*, size_t,
               int*) = nullptr;
  void (*value_retain)(void*, void*) = nullptr;
  void (*value_release)(void*, void*) = nullptr;
  int (*compute)(void*, const uint8_t*, size_t, void**) = nullptr;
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

  const std::vector<uint8_t>& bytes() const { return *bytes_; }
  uint64_t hash() const { return hash_; }
  const void* identity() const { return bytes_.get(); }

  struct PointerStrongKey {
    std::shared_ptr<const std::vector<uint8_t>> bytes;
    uint64_t hash;
  };

  struct CachedHash {
    size_t operator()(const StrongKey& key) const {
      return static_cast<size_t>(key.hash());
    }
    size_t operator()(const PointerStrongKey& key) const {
      return static_cast<size_t>(key.hash);
    }
  };


  struct SafeEqual {
    Callbacks callbacks;

    bool operator()(StrongKey a, StrongKey b) const;
    bool operator()(StrongKey a, const PointerStrongKey& b) const {
      return a.hash() == b.hash && a.bytes_.get() == b.bytes.get();
    }
  };

 private:
  friend struct SafeEqual;
  friend class StrongCache;
  std::shared_ptr<const std::vector<uint8_t>> bytes_;
  uint64_t hash_;
};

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