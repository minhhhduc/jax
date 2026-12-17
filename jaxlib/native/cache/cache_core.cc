/* Copyright 2026 The JAX Authors`n`nLicensed under the Apache License, Version 2.0 (the "License");`nyou may not use this file except in compliance with the License.`nYou may obtain a copy of the License at`n`n    http://www.apache.org/licenses/LICENSE-2.0`n`nUnless required by applicable law or agreed to in writing, software`ndistributed under the License is distributed on an "AS IS" BASIS,`WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.`nSee the License for the specific language governing permissions and`nlimitations under the License.`n==============================================================================*/`n`n#include "cache_core.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace jax::cache {`n`n// Source attribution: adapted from the pinned jaxlib/strong_lru_cache.cc`n// StrongKey/StrongCacheEntry/StrongLRUCache machinery (lines 169-459).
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

}  // namespace

bool StrongKey::SafeEqual::operator()(StrongKey a, StrongKey b) const {
  if (a.hash() != b.hash()) return false;
  if (callbacks.equal == nullptr) {
    throw CallbackError("cache equality callback is null");
  }
  int equal = 0;
  int status = callbacks.equal(callbacks.user, a.bytes().data(),
                               a.bytes().size(), b.bytes().data(),
                               b.bytes().size(), &equal);
  if (status != 0) {
    throw CallbackError("cache equality callback failed");
  }
  return equal != 0;
}

StrongCacheEntry::~StrongCacheEntry() {
  if (IsLinked()) Unlink();
  if (value != nullptr && parent != nullptr) {
    parent->callbacks_.value_release(parent->callbacks_.user, value);
    value = nullptr;
  }
}

void StrongCacheEntry::Unlink() {
  if (parent != nullptr) parent->Unlink(this);
}

StrongCache::StrongCache(Callbacks callbacks, int64_t maxsize,
                         size_t num_shards)
    : callbacks_(callbacks),
      maxsize_(maxsize),
      num_shards_(num_shards) {
  if (num_shards_ == 0) throw std::invalid_argument("num_shards must be positive");
  if (callbacks_.hash == nullptr || callbacks_.equal == nullptr ||
      callbacks_.value_retain == nullptr || callbacks_.value_release == nullptr) {
    throw std::invalid_argument("cache callback is null");
  }
  StrongKey::SafeEqual equal{callbacks_};
  shards_.reserve(num_shards_);
  for (size_t i = 0; i < num_shards_; ++i) {
    shards_.push_back(std::make_unique<Shard>(equal));
  }
}

StrongCache::~StrongCache() { Clear(); }

StrongKey StrongCache::MakeKey(const uint8_t* data, size_t len) {
  if (len != 0 && data == nullptr) {
    throw std::invalid_argument("cache key data is null");
  }
  uint64_t hash = 0;
  int status = callbacks_.hash(callbacks_.user, data, len, &hash);
  if (status != 0) {
    throw CallbackError("cache hash callback failed");
  }
  std::vector<uint8_t> bytes;
  if (len != 0) bytes.assign(data, data + len);
  return StrongKey(std::move(bytes), hash);
}

void StrongCache::Unlink(StrongCacheEntry* entry) {
  size_t shard_index = entry->key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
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

void StrongCache::PushFront(Shard& shard, StrongCacheEntry* entry) {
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

void StrongCache::MoveToFront(Shard& shard, StrongCacheEntry* entry) {
  if (!entry->IsLinked() || shard.lru_head.next == entry) return;
  entry->lru_node.prev->next = entry->lru_node.next;
  if (entry->lru_node.next != nullptr) {
    entry->lru_node.next->lru_node.prev = entry->lru_node.prev;
  } else {
    shard.lru_head.prev = entry->lru_node.prev;
  }
  entry->lru_node.next = shard.lru_head.next;
  entry->lru_node.prev = &shard.lru_head;
  shard.lru_head.next->lru_node.prev = &entry->lru_node;
  shard.lru_head.next = entry;
}

StrongCache::EntryPtr StrongCache::EvictLeastRecentlyUsed(Shard& shard) {
  if (shard.lru_head.prev == &shard.lru_head) return {};
  StrongCacheEntry* last = shard.lru_head.prev->prev->next;
  if (last == nullptr) return {};
  last->Unlink();
  StrongKey::PointerStrongKey pointer_key{last->key.bytes_, last->key.hash()};
  auto it = shard.entries.find(pointer_key);
  if (it == shard.entries.end()) return {};
  EntryPtr retired = it->second;
  shard.entries.erase(it);
  return retired;
}

void StrongCache::Insert(const uint8_t* data, size_t len, void* value) {
  if (value == nullptr) throw std::invalid_argument("cache value is null");
  StrongKey key = MakeKey(data, len);
  size_t shard_index = key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
  RetainedValue retained(callbacks_, value);
  callbacks_.value_retain(callbacks_.user, value);
  retained.active = true;
  EntryPtr retired;
  void* old_value = nullptr;
  {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    EntryPtr fresh = std::make_shared<StrongCacheEntry>(this, key);
    auto [it, inserted] = shard.entries.try_emplace(key, fresh);
    EntryPtr entry;
    if (inserted) {
      entry = std::move(fresh);
      entry->value = value;
      if (maxsize_ > 0) PushFront(shard, entry.get());
    } else {
      entry = it->second;
      if (entry == nullptr) throw std::runtime_error("cache entry placeholder");
      old_value = entry->value;
      entry->value = value;
      if (maxsize_ > 0) MoveToFront(shard, entry.get());
    }
    entry->completed = true;
    entry->completion.notify_all();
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

void* StrongCache::Call(const uint8_t* data, size_t len) {
  StrongKey key = MakeKey(data, len);
  size_t shard_index = key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
  EntryPtr entry;
  bool is_new = false;
  {
    std::unique_lock<std::recursive_mutex> lock(shard.lock);
    ++shard.total_queries;
    EntryPtr fresh = std::make_shared<StrongCacheEntry>(this, key);
    auto [it, inserted] = shard.entries.try_emplace(key, fresh);
    is_new = inserted;
    if (inserted) {
      entry = std::move(fresh);
      ++shard.misses;
      if (maxsize_ > 0) PushFront(shard, entry.get());
    } else {
      entry = it->second;
      if (entry == nullptr) throw std::runtime_error("cache entry placeholder");
      if (entry->completed) {
        if (entry->value != nullptr) {
          if (maxsize_ > 0) MoveToFront(shard, entry.get());
          void* value = entry->value;
          // Pin while the shard lock protects the entry; Insert may retire this value.
          callbacks_.value_retain(callbacks_.user, value);
          lock.unlock();
          return value;
        }
      } else if (entry->thread_id == std::this_thread::get_id()) {
        throw CallbackError("recursively calling cache entry");
      }
    }
  }
  if (!is_new) {
    std::unique_lock<std::recursive_mutex> lock(shard.lock);
    entry->completion.wait(lock, [&entry] { return entry->completed; });
    if (entry->value != nullptr) {
      void* value = entry->value;
      // Pin before releasing the lock; replacement can retire this value.
      callbacks_.value_retain(callbacks_.user, value);
      lock.unlock();
      return value;
    }
    lock.unlock();
    return Call(data, len);
  }
  void* produced = nullptr;
  int status = 0;
  try {
    if (callbacks_.compute == nullptr) {
      status = -1;
    } else {
      status = callbacks_.compute(callbacks_.user, data, len, &produced);
    }
  } catch (...) {
    status = -1;
  }
  if (status != 0 || produced == nullptr) {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    entry->completed = true;
    if (entry->IsLinked()) entry->Unlink();
    StrongKey::PointerStrongKey pointer_key{entry->key.bytes_, entry->key.hash()};
    auto it = shard.entries.find(pointer_key);
    if (it != shard.entries.end()) shard.entries.erase(it);
    entry->completion.notify_all();
    throw CallbackError("cache compute callback failed");
  }
  EntryPtr retired;
  {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    entry->value = produced;
    entry->completed = true;
    // The returned handle is pinned before another thread can replace it.
    callbacks_.value_retain(callbacks_.user, produced);
    entry->completion.notify_all();
    if (maxsize_ > 0) {
      int64_t shard_maxsize = maxsize_ / static_cast<int64_t>(num_shards_);
      if (maxsize_ % static_cast<int64_t>(num_shards_) != 0) ++shard_maxsize;
      if (shard.lru_size > shard_maxsize) retired = EvictLeastRecentlyUsed(shard);
    }
  }
  retired.reset();
  return produced;
}

void* StrongCache::Lookup(const uint8_t* data, size_t len) {
  StrongKey key = MakeKey(data, len);
  size_t shard_index = key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
  void* value = nullptr;
  EntryPtr entry;
  {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    ++shard.total_queries;
    auto it = shard.entries.find(key);
    if (it == shard.entries.end()) {
      ++shard.misses;
      return nullptr;
    }
    entry = it->second;
    if (entry == nullptr) throw std::runtime_error("cache entry placeholder");
    if (!entry->completed || entry->value == nullptr) {
      ++shard.misses;
      return nullptr;
    }
    if (maxsize_ > 0) MoveToFront(shard, entry.get());
    value = entry->value;
    // Pin under the shard lock so a concurrent Insert cannot release it.
    callbacks_.value_retain(callbacks_.user, value);
  }
  return value;
}

void StrongCache::ClearShard(Shard& shard,
                              std::vector<EntryPtr>& retired) {
  retired.reserve(retired.size() + shard.entries.size());
  for (auto& kv : shard.entries) {
    if (kv.second->IsLinked()) kv.second->Unlink();
    retired.push_back(kv.second);
  }
  shard.entries.clear();
  shard.lru_head.next = nullptr;
  shard.lru_head.prev = &shard.lru_head;
  shard.total_queries = 0;
  shard.misses = 0;
}

void StrongCache::Clear() {
  std::vector<EntryPtr> retired;
  for (auto& shard_ptr : shards_) {
    Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    ClearShard(shard, retired);
  }
  retired.clear();
}

CacheInfo StrongCache::Info() const {
  CacheInfo result;
  result.maxsize = maxsize_;
  for (const auto& shard_ptr : shards_) {
    const Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    result.misses += shard.misses;
    result.currsize += shard.lru_size;
    result.hits += shard.total_queries - shard.misses;
  }
  return result;
}

}  // namespace jax::cache
