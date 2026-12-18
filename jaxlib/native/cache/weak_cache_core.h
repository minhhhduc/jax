/* Copyright 2026 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/

#ifndef JAXLIB_NATIVE_CACHE_WEAK_CACHE_CORE_H_
#define JAXLIB_NATIVE_CACHE_WEAK_CACHE_CORE_H_

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache_core.h"

namespace jax::cache {

// Source attribution: adapted from the pinned jaxlib/weakref_lru_cache.cc
// WeakKey, reverse-index and two-level cache machinery (lines 96-515).
// Weak-reference callbacks are represented by the explicit Expire() hook;
// generic C ABI handles do not expose a last-drop notification.
struct WeakKey {
  WeakKey() = default;
  explicit WeakKey(Callbacks callbacks) : callbacks(callbacks) {}
  WeakKey(const WeakKey& other);
  WeakKey& operator=(const WeakKey& other);
  WeakKey(WeakKey&& other) noexcept;
  WeakKey& operator=(WeakKey&& other) noexcept;
  ~WeakKey();

  void RetainTokens();
  void ReleaseTokens();

  std::vector<void*> tokens;
  uint64_t hash = 0;
  Callbacks callbacks;
};
struct PointerWeakKey;
struct WeakKeyHash {
  size_t operator()(const WeakKey& key) const {
    return static_cast<size_t>(key.hash);
  }
  size_t operator()(const PointerWeakKey& key) const;
};
struct PointerWeakKey {
  const WeakKey* key;
  uint64_t hash;
};
struct WeakKeyEqual {
  Callbacks callbacks;
  bool operator()(WeakKey left, WeakKey right) const;
  bool operator()(WeakKey left, const PointerWeakKey& right) const;
};
class WeakCache;
struct WeakCacheEntry {
  WeakCache* parent;
  WeakKey weak_key;
  StrongKey strong_key;
  void* value = nullptr;
  std::condition_variable_any completion;
  bool completed = true;
  std::thread::id thread_id = std::this_thread::get_id();

  struct LRUNode {
    WeakCacheEntry* next = nullptr;
    LRUNode* prev = nullptr;
  } lru_node;

  WeakCacheEntry(WeakCache* parent, WeakKey weak_key, StrongKey strong_key)
      : parent(parent), weak_key(std::move(weak_key)),
        strong_key(std::move(strong_key)) {}
  ~WeakCacheEntry();
  bool IsLinked() const { return lru_node.prev != nullptr; }
};

class WeakCache {
 public:
  WeakCache(Callbacks callbacks, int64_t maxsize, size_t num_shards);
  WeakCache(const WeakCache&) = delete;
  WeakCache& operator=(const WeakCache&) = delete;
  ~WeakCache();

  void Insert(const JaxCacheKeyView& view, const void* const* weak_keys,
              size_t weak_keys_len, void* value, bool* inserted);
  void* Lookup(const JaxCacheKeyView& view, const void* const* weak_keys,
               size_t weak_keys_len);
  void* Call(const JaxCacheKeyView& view, const void* const* weak_keys,
             size_t weak_keys_len, bool* inserted);
  void Expire(void* weak_token);
  void Clear();
  CacheInfo Info() const;

 private:
  friend struct WeakCacheEntry;
  using EntryPtr = std::shared_ptr<WeakCacheEntry>;
  using Inner = ReentrantHashMap<StrongKey, EntryPtr, StrongKey::CachedHash,
                                 StrongKey::SafeEqual>;
  struct Bucket {
    Inner entries;
    explicit Bucket(const StrongKey::SafeEqual& equal) : entries(0, {}, equal) {}
  };
  using BucketPtr = std::shared_ptr<Bucket>;
  using Outer = ReentrantHashMap<WeakKey, BucketPtr, WeakKeyHash, WeakKeyEqual>;

  struct Shard {
    mutable std::recursive_mutex lock;
    Outer buckets;
    std::unordered_map<void*, std::unordered_set<WeakCacheEntry*>> reverse;
    WeakCacheEntry::LRUNode lru_head;
    int64_t lru_size = 0;
    int64_t misses = 0;
    int64_t total_queries = 0;
    explicit Shard(const StrongKey::SafeEqual&,
                   const WeakKeyEqual& weak_equal)
        : buckets(0, {}, weak_equal) {
      lru_head.prev = &lru_head;
    }
  };

  WeakKey MakeWeakKey(const void* const* weak_keys, size_t weak_keys_len) const;
  EntryPtr FindEntry(Shard& shard, const WeakKey& weak_key,
                     const StrongKey& strong_key);
  void PushFront(Shard& shard, WeakCacheEntry* entry);
  void Unlink(Shard& shard, WeakCacheEntry* entry);
  EntryPtr EvictLeastRecentlyUsed(Shard& shard);
  void Register(Shard& shard, WeakCacheEntry* entry);
  void Unregister(Shard& shard, WeakCacheEntry* entry);
  void RemoveEntry(Shard& shard, const EntryPtr& entry);
  StrongKey MakeStrongKey(const JaxCacheKeyView& view) const;
  size_t ShardIndex(const WeakKey& key) const { return key.hash % num_shards_; }

  Callbacks callbacks_;
  int64_t maxsize_;
  size_t num_shards_;
  std::vector<std::unique_ptr<Shard>> shards_;
};

}  // namespace jax::cache

#endif  // JAXLIB_NATIVE_CACHE_WEAK_CACHE_CORE_H_
