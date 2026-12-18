/* Copyright 2026 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/

#include "weak_cache_core.h"
#include "absl/hash/hash.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace jax::cache {
namespace {
struct WeakHashSequence {
  const std::vector<uint64_t>& values;
  template <typename H>
  friend H AbslHashValue(H hash_state, const WeakHashSequence& sequence) {
    for (uint64_t value : sequence.values) {
      hash_state = H::combine(std::move(hash_state), value);
    }
    return hash_state;
  }
};
}  // namespace

void WeakKey::RetainTokens() {
  if (callbacks.weak_retain == nullptr) return;
  for (void* token : tokens) {
    callbacks.weak_retain(callbacks.user, token);
  }
}

void WeakKey::ReleaseTokens() {
  if (callbacks.weak_release == nullptr) return;
  for (void* token : tokens) {
    callbacks.weak_release(callbacks.user, token);
  }
}

WeakKey::WeakKey(const WeakKey& other)
    : tokens(other.tokens), hash(other.hash), callbacks(other.callbacks) {
  RetainTokens();
}

WeakKey& WeakKey::operator=(const WeakKey& other) {
  if (this == &other) return *this;
  ReleaseTokens();
  tokens = other.tokens;
  hash = other.hash;
  callbacks = other.callbacks;
  RetainTokens();
  return *this;
}

WeakKey::WeakKey(WeakKey&& other) noexcept
    : tokens(std::move(other.tokens)),
      hash(other.hash),
      callbacks(other.callbacks) {
  other.tokens.clear();
}

WeakKey& WeakKey::operator=(WeakKey&& other) noexcept {
  if (this == &other) return *this;
  ReleaseTokens();
  tokens = std::move(other.tokens);
  hash = other.hash;
  callbacks = other.callbacks;
  other.tokens.clear();
  return *this;
}

WeakKey::~WeakKey() { ReleaseTokens(); }
size_t WeakKeyHash::operator()(const PointerWeakKey& key) const {
  return static_cast<size_t>(key.hash);
}

bool WeakKeyEqual::operator()(WeakKey left, WeakKey right) const {
  if (left.hash != right.hash || left.tokens.size() != right.tokens.size()) {
    return false;
  }
  for (size_t i = 0; i < left.tokens.size(); ++i) {
    if (callbacks.weak_equal == nullptr) {
      throw CallbackError("weak cache equality callback is null");
    }
    int equal = 0;
    if (callbacks.weak_equal(callbacks.user, left.tokens[i], right.tokens[i],
                             &equal) != 0) {
      throw CallbackError("weak cache equality callback failed");
    }
    if (!equal) return false;
  }
  return true;
}

bool WeakKeyEqual::operator()(WeakKey left, const PointerWeakKey& right) const {
  return left.hash == right.hash && left.tokens == right.key->tokens;
}

namespace {
struct RetainedValue {
  Callbacks callbacks;
  void* value;
  bool active = false;
  RetainedValue(Callbacks callbacks, void* value)
      : callbacks(callbacks), value(value) {}
  ~RetainedValue() {
    if (active) callbacks.value_release(callbacks.user, value);
  }
  void Commit() { active = false; }
};
}

WeakCacheEntry::~WeakCacheEntry() {
  if (parent != nullptr && value != nullptr) {
    // The owning cache retires entries before destruction, outside its shard
    // lock, so a source-owned value may re-enter the cache safely here.
    parent->callbacks_.value_release(parent->callbacks_.user, value);
    value = nullptr;
  }
}

WeakCache::WeakCache(Callbacks callbacks, int64_t maxsize, size_t num_shards)
    : callbacks_(callbacks), maxsize_(maxsize), num_shards_(num_shards) {
  if (num_shards == 0) throw std::invalid_argument("num_shards must be positive");
  if (callbacks_.weak_hash == nullptr || callbacks_.key_hash == nullptr ||
      callbacks_.weak_equal == nullptr || callbacks_.object_retain == nullptr ||
      callbacks_.object_release == nullptr ||
      callbacks_.value_retain == nullptr || callbacks_.value_release == nullptr) {
    throw std::invalid_argument("weak cache callback is null");
  }
  StrongKey::SafeEqual equal{callbacks_};
  WeakKeyEqual weak_equal{callbacks_};
  shards_.reserve(num_shards_);
  for (size_t i = 0; i < num_shards_; ++i) {
    shards_.push_back(std::make_unique<Shard>(equal, weak_equal));
  }
}

WeakCache::~WeakCache() { Clear(); }

WeakKey WeakCache::MakeWeakKey(const void* const* weak_keys,
                               size_t weak_keys_len) const {
  if (weak_keys_len != 0 && weak_keys == nullptr) {
    throw std::invalid_argument("weak cache key array is null");
  }
  WeakKey key(callbacks_);
  key.tokens.reserve(weak_keys_len);
  for (size_t i = 0; i < weak_keys_len; ++i) {
    if (weak_keys[i] == nullptr) {
      throw std::invalid_argument("weak cache key handle is null");
    }
    key.tokens.push_back(const_cast<void*>(weak_keys[i]));
  }
  key.RetainTokens();
  std::vector<uint64_t> item_hashes;
  item_hashes.reserve(weak_keys_len);
  for (size_t i = 0; i < weak_keys_len; ++i) {
    uint64_t item_hash = 0;
    const void* item = weak_keys[i];
    if (callbacks_.weak_hash(callbacks_.user, &item, 1, &item_hash) != 0) {
      throw CallbackError("weak cache key hash callback failed");
    }
    item_hashes.push_back(item_hash);
  }
  key.hash = absl::HashOf(WeakHashSequence{item_hashes});
  return key;
}

StrongKey WeakCache::MakeStrongKey(const JaxCacheKeyView& view) const {
  return MakeObjectKey(view, callbacks_);
}

void WeakCache::PushFront(Shard& shard, WeakCacheEntry* entry) {
  entry->lru_node.next = shard.lru_head.next;
  entry->lru_node.prev = &shard.lru_head;
  if (shard.lru_head.next != nullptr) {
    shard.lru_head.next->lru_node.prev = &entry->lru_node;
  } else {
    shard.lru_head.prev = &entry->lru_node;
  }
  shard.lru_head.next = entry;
  ++shard.lru_size;
}

void WeakCache::Unlink(Shard& shard, WeakCacheEntry* entry) {
  if (!entry->IsLinked()) return;
  entry->lru_node.prev->next = entry->lru_node.next;
  if (entry->lru_node.next != nullptr) {
    entry->lru_node.next->lru_node.prev = entry->lru_node.prev;
  } else {
    shard.lru_head.prev = entry->lru_node.prev;
  }
  entry->lru_node.prev = nullptr;
  entry->lru_node.next = nullptr;
  --shard.lru_size;
}

void WeakCache::Register(Shard& shard, WeakCacheEntry* entry) {
  for (void* token : entry->weak_key.tokens) shard.reverse[token].insert(entry);
}

void WeakCache::Unregister(Shard& shard, WeakCacheEntry* entry) {
  for (void* token : entry->weak_key.tokens) {
    auto it = shard.reverse.find(token);
    if (it == shard.reverse.end()) continue;
    it->second.erase(entry);
    if (it->second.empty()) shard.reverse.erase(it);
  }
}

void WeakCache::RemoveEntry(Shard& shard, const EntryPtr& entry) {
  if (entry == nullptr) return;
  entry->completed = true;
  entry->completion.notify_all();
  Unregister(shard, entry.get());
  Unlink(shard, entry.get());
  auto bucket_it = shard.buckets.find(
      PointerWeakKey{&entry->weak_key, entry->weak_key.hash});
  if (bucket_it == shard.buckets.end()) return;
  auto& bucket = bucket_it->second;
  auto inner_it = bucket->entries.find(StrongKey::ObjectPointerKey{
      entry->strong_key.object_parts(), entry->strong_key.hash()});
  if (inner_it != bucket->entries.end()) bucket->entries.erase(inner_it);
  if (bucket->entries.empty()) shard.buckets.erase(bucket_it);
}

WeakCache::EntryPtr WeakCache::FindEntry(Shard& shard, const WeakKey& weak_key,
                                         const StrongKey& strong_key) {
  auto outer = shard.buckets.find(weak_key);
  if (outer == shard.buckets.end() || outer->second == nullptr) return {};
  auto inner = outer->second->entries.find(strong_key);
  if (inner == outer->second->entries.end()) return {};
  return inner->second;
}

WeakCache::EntryPtr WeakCache::EvictLeastRecentlyUsed(Shard& shard) {
  WeakCacheEntry* entry = shard.lru_head.prev == &shard.lru_head
                             ? nullptr
                             : shard.lru_head.prev->prev->next;
  if (entry == nullptr) return {};
  EntryPtr retired;
  auto outer = shard.buckets.find(
      PointerWeakKey{&entry->weak_key, entry->weak_key.hash});
  if (outer != shard.buckets.end() && outer->second != nullptr) {
    auto inner = outer->second->entries.find(StrongKey::ObjectPointerKey{
        entry->strong_key.object_parts(), entry->strong_key.hash()});
    if (inner != outer->second->entries.end()) {
      retired = inner->second;
      RemoveEntry(shard, retired);
    }
  }
  return retired;
}

void WeakCache::Insert(const JaxCacheKeyView& view,
                       const void* const* weak_keys, size_t weak_keys_len,
                       void* value, bool* inserted) {
  if (value == nullptr) throw std::invalid_argument("cache value is null");
  if (inserted != nullptr) *inserted = false;
  WeakKey weak_key = MakeWeakKey(weak_keys, weak_keys_len);
  StrongKey strong_key = MakeStrongKey(view);
  size_t shard_index = ShardIndex(weak_key);
  Shard& shard = *shards_[shard_index];
  RetainedValue retained(callbacks_, value);
  callbacks_.value_retain(callbacks_.user, value);
  retained.active = true;
  EntryPtr retired;
  void* old_value = nullptr;
  {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    auto outer = shard.buckets.find(weak_key);
    BucketPtr bucket;
    if (outer == shard.buckets.end()) {
      bucket = std::make_shared<Bucket>(StrongKey::SafeEqual{callbacks_});
      auto inserted_bucket = shard.buckets.try_emplace(weak_key, bucket);
      bucket = inserted_bucket.first->second;
    } else {
      bucket = outer->second;
    }
    EntryPtr fresh =
        std::make_shared<WeakCacheEntry>(this, weak_key, strong_key);
    auto [inner, inserted_entry] = bucket->entries.try_emplace(strong_key, fresh);
    EntryPtr entry;
    if (inserted_entry) {
      entry = std::move(fresh);
      entry->value = value;
      if (inserted != nullptr) *inserted = true;
      Register(shard, entry.get());
      if (maxsize_ > 0) PushFront(shard, entry.get());
    } else {
      entry = inner->second;
      if (entry == nullptr) throw std::runtime_error("weak cache entry placeholder");
      old_value = entry->value;
      entry->value = value;
      if (maxsize_ > 0) {
        Unlink(shard, entry.get());
        PushFront(shard, entry.get());
      }
    }
    retained.Commit();
    if (maxsize_ > 0) {
      int64_t shard_maxsize = maxsize_ / static_cast<int64_t>(num_shards_);
      if (maxsize_ % static_cast<int64_t>(num_shards_) != 0) ++shard_maxsize;
      if (shard.lru_size > shard_maxsize) retired = EvictLeastRecentlyUsed(shard);
    }
  }
  if (old_value != nullptr) callbacks_.value_release(callbacks_.user, old_value);
  retired.reset();
}

void* WeakCache::Lookup(const JaxCacheKeyView& view,
                        const void* const* weak_keys, size_t weak_keys_len) {
  WeakKey weak_key = MakeWeakKey(weak_keys, weak_keys_len);
  StrongKey strong_key = MakeStrongKey(view);
  Shard& shard = *shards_[ShardIndex(weak_key)];
  std::lock_guard<std::recursive_mutex> lock(shard.lock);
  ++shard.total_queries;
  EntryPtr entry = FindEntry(shard, weak_key, strong_key);
  if (entry == nullptr || !entry->completed || entry->value == nullptr) {
    ++shard.misses;
    return nullptr;
  }
  callbacks_.value_retain(callbacks_.user, entry->value);
  return entry->value;
}

void* WeakCache::Call(const JaxCacheKeyView& view,
                      const void* const* weak_keys, size_t weak_keys_len,
                      bool* inserted) {
  if (inserted != nullptr) *inserted = false;
  WeakKey weak_key = MakeWeakKey(weak_keys, weak_keys_len);
  StrongKey strong_key = MakeStrongKey(view);
  Shard& shard = *shards_[ShardIndex(weak_key)];
  EntryPtr entry;
  bool owner = false;
  {
    std::unique_lock<std::recursive_mutex> lock(shard.lock);
    ++shard.total_queries;
    auto outer = shard.buckets.find(weak_key);
    BucketPtr bucket;
    if (outer == shard.buckets.end()) {
      bucket = std::make_shared<Bucket>(StrongKey::SafeEqual{callbacks_});
      bucket = shard.buckets.try_emplace(weak_key, bucket).first->second;
    } else {
      bucket = outer->second;
    }
    auto [inner, inserted_entry] = bucket->entries.try_emplace(strong_key, nullptr);
    if (inserted_entry) {
      entry = std::make_shared<WeakCacheEntry>(this, weak_key, strong_key);
      entry->completed = false;
      entry->thread_id = std::this_thread::get_id();
      inner->second = entry;
      Register(shard, entry.get());
      if (maxsize_ > 0) PushFront(shard, entry.get());
      owner = true;
      if (inserted != nullptr) *inserted = true;
      ++shard.misses;
    } else {
      entry = inner->second;
      if (entry == nullptr) throw std::runtime_error("weak cache entry placeholder");
      if (entry->completed && entry->value != nullptr) {
        callbacks_.value_retain(callbacks_.user, entry->value);
        return entry->value;
      }
      if (entry->thread_id == std::this_thread::get_id()) {
        throw CallbackError("recursively calling weak cache entry");
      }
      entry->completion.wait(lock, [&entry] { return entry->completed; });
      if (entry->value != nullptr) {
        callbacks_.value_retain(callbacks_.user, entry->value);
        return entry->value;
      }
      lock.unlock();
      return Call(view, weak_keys, weak_keys_len, inserted);
    }
  }
  if (!owner) throw std::logic_error("weak cache call lost owner");
  void* produced = nullptr;
  int status = 0;
  try {
    if (callbacks_.compute_key == nullptr) {
      status = -1;
    } else {
      status = callbacks_.compute_key(callbacks_.user, &view, &produced);
    }
  } catch (...) {
    status = -1;
  }
  if (status != 0 || produced == nullptr) {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    entry->completed = true;
    RemoveEntry(shard, entry);
    entry->completion.notify_all();
    throw CallbackError("weak cache compute callback failed");
  }
  {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    entry->value = produced;
    entry->completed = true;
    callbacks_.value_retain(callbacks_.user, produced);
    entry->completion.notify_all();
    if (maxsize_ > 0) {
      int64_t shard_maxsize = maxsize_ / static_cast<int64_t>(num_shards_);
      if (maxsize_ % static_cast<int64_t>(num_shards_) != 0) ++shard_maxsize;
      if (shard.lru_size > shard_maxsize) {
        EntryPtr retired = EvictLeastRecentlyUsed(shard);
        retired.reset();
      }
    }
  }
  return produced;
}

void WeakCache::Expire(void* weak_token) {
  if (weak_token == nullptr) throw std::invalid_argument("weak cache token is null");
  std::vector<EntryPtr> retired;
  for (auto& shard_ptr : shards_) {
    Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    auto reverse = shard.reverse.find(weak_token);
    if (reverse == shard.reverse.end()) continue;
    std::vector<WeakCacheEntry*> entries(reverse->second.begin(), reverse->second.end());
    for (WeakCacheEntry* raw : entries) {
      auto outer = shard.buckets.find(
          PointerWeakKey{&raw->weak_key, raw->weak_key.hash});
      if (outer == shard.buckets.end() || outer->second == nullptr) continue;
      auto inner = outer->second->entries.find(StrongKey::ObjectPointerKey{
          raw->strong_key.object_parts(), raw->strong_key.hash()});
      if (inner != outer->second->entries.end() && inner->second.get() == raw) {
        retired.push_back(inner->second);
        RemoveEntry(shard, inner->second);
      }
    }
  }
  // Destruction and source callbacks happen after every shard lock is released.
  retired.clear();
}
void WeakCache::Clear() {
  std::vector<EntryPtr> retired;
  for (auto& shard_ptr : shards_) {
    Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    for (auto outer = shard.buckets.begin(); outer != shard.buckets.end(); ++outer) {
      for (auto inner = outer->second->entries.begin();
           inner != outer->second->entries.end(); ++inner) {
        Unlink(shard, inner->second.get());
        Unregister(shard, inner->second.get());
        retired.push_back(inner->second);
      }
    }
    shard.buckets.clear();
    shard.reverse.clear();
    shard.lru_head.next = nullptr;
    shard.lru_head.prev = &shard.lru_head;
    shard.lru_size = 0;
  }
  retired.clear();
}

CacheInfo WeakCache::Info() const {
  CacheInfo info;
  info.maxsize = maxsize_;
  for (const auto& shard_ptr : shards_) {
    const Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    info.currsize += static_cast<int64_t>(shard.lru_size);
    info.hits += shard.total_queries - shard.misses;
    info.misses += shard.misses;
  }
  return info;
}

}  // namespace jax::cache
