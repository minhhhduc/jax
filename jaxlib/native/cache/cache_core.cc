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

#include "cache_core.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace jax::cache {

// Source attribution: adapted from the pinned jaxlib/strong_lru_cache.cc
// StrongKey/StrongCacheEntry/StrongLRUCache machinery (lines 169-459).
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

ObjectKeyParts::~ObjectKeyParts() {
  if (callbacks.object_release == nullptr) return;
  if (context != nullptr) callbacks.object_release(callbacks.user, context);
  for (void* object : kwnames) callbacks.object_release(callbacks.user, object);
  for (void* object : args) callbacks.object_release(callbacks.user, object);
  if (has_treedef && treedef != nullptr) {
    callbacks.object_release(callbacks.user, treedef);
  }
}

namespace {
uint64_t MixObjectHash(uint64_t state, uint64_t value) {
  state ^= value + UINT64_C(0x9e3779b97f4a7c15) + (state << 6) + (state >> 2);
  return state;
}

uint64_t HashObjectView(const ObjectKeyView& view, const Callbacks& callbacks) {
  if (callbacks.object_hash == nullptr) {
    throw CallbackError("cache object hash callback is null");
  }
  uint64_t result = UINT64_C(0x243f6a8885a308d3);
  auto hash_object = [&](void* object) {
    uint64_t value = 0;
    if (callbacks.object_hash(callbacks.user, object, &value) != 0) {
      throw CallbackError("cache object hash callback failed");
    }
    result = MixObjectHash(result, value);
  };
  if (view.context != nullptr) hash_object(view.context);
  for (size_t i = 0; i < view.kwnames_len; ++i) {
    result = MixObjectHash(
        result, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(view.kwnames[i])));
  }
  for (size_t i = 0; i < view.args_len; ++i) hash_object(const_cast<void*>(view.args[i]));
  if (view.has_treedef && view.treedef != nullptr) hash_object(view.treedef);
  return result;
}

bool EqualObject(void* left, void* right, const Callbacks& callbacks) {
  if (left == nullptr || right == nullptr) return left == right;
  if (callbacks.object_equal == nullptr) {
    throw CallbackError("cache object equality callback is null");
  }
  int equal = 0;
  if (callbacks.object_equal(callbacks.user, left, right, &equal) != 0) {
    throw CallbackError("cache object equality callback failed");
  }
  return equal != 0;
}

bool EqualObjectViews(const ObjectKeyView& left, const ObjectKeyView& right,
                      const Callbacks& callbacks, bool pointer_identity) {
  if (left.context == nullptr || right.context == nullptr) {
    if (left.context != right.context) return false;
  } else if (pointer_identity ? left.context != right.context
                              : !EqualObject(left.context, right.context, callbacks)) {
    return false;
  }
  if (left.kwnames_len != right.kwnames_len || left.args_len != right.args_len ||
      left.has_treedef != right.has_treedef) return false;
  for (size_t i = 0; i < left.kwnames_len; ++i) {
    if (left.kwnames[i] != right.kwnames[i]) return false;
  }
  for (size_t i = 0; i < left.args_len; ++i) {
    void* l = const_cast<void*>(left.args[i]);
    void* r = const_cast<void*>(right.args[i]);
    if (pointer_identity ? l != r : !EqualObject(l, r, callbacks)) return false;
  }
  if (left.has_treedef && !EqualObject(left.treedef, right.treedef, callbacks)) return false;
  return true;
}

ObjectKeyView ViewOf(const ObjectKeyParts& parts) {
  ObjectKeyView view;
  view.context = parts.context;
  view.kwnames = reinterpret_cast<const void* const*>(parts.kwnames.data());
  view.kwnames_len = parts.kwnames.size();
  view.args = reinterpret_cast<const void* const*>(parts.args.data());
  view.args_len = parts.args.size();
  view.treedef = parts.treedef;
  view.has_treedef = parts.has_treedef;
  return view;
}
}  // namespace
bool StrongKey::SafeEqual::operator()(StrongKey a, StrongKey b) const {
  if (a.hash() != b.hash()) return false;
  if (a.IsObject() || b.IsObject()) {
    if (!a.IsObject() || !b.IsObject()) return false;
    return EqualObjectViews(ViewOf(*a.object_parts()), ViewOf(*b.object_parts()),
                            callbacks, false);
  }
  if (callbacks.equal == nullptr) {
    throw CallbackError("cache equality callback is null");
  }
  int equal = 0;
  int status = callbacks.equal(callbacks.user, a.bytes().data(), a.bytes().size(),
                               b.bytes().data(), b.bytes().size(), &equal);
  if (status != 0) {
    throw CallbackError("cache equality callback failed");
  }
  return equal != 0;
}

bool StrongKey::SafeEqual::operator()(StrongKey a,
                                      const ObjectPointerKey& b) const {
  if (!a.IsObject() || a.hash() != b.hash) return false;
  return EqualObjectViews(ViewOf(*a.object_parts()), ViewOf(*b.parts), callbacks,
                          true);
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

StrongKey StrongCache::MakeObjectKey(const ObjectKeyView& view) {
  if ((view.kwnames_len != 0 && view.kwnames == nullptr) ||
      (view.args_len != 0 && view.args == nullptr)) {
    throw std::invalid_argument("cache object key array is null");
  }
  if (view.has_treedef && view.treedef == nullptr) {
    throw std::invalid_argument("cache treedef handle is null");
  }
  if (callbacks_.object_retain == nullptr || callbacks_.object_release == nullptr) {
    throw CallbackError("cache object retention callbacks are null");
  }
  uint64_t hash = HashObjectView(view, callbacks_);
  auto parts = std::make_shared<ObjectKeyParts>();
  parts->callbacks = callbacks_;
  parts->context = view.context;
  parts->has_treedef = view.has_treedef;
  if (view.context != nullptr) {
    callbacks_.object_retain(callbacks_.user, view.context);
  }
  try {
    parts->kwnames.reserve(view.kwnames_len);
    for (size_t i = 0; i < view.kwnames_len; ++i) {
      void* object = const_cast<void*>(view.kwnames[i]);
      callbacks_.object_retain(callbacks_.user, object);
      parts->kwnames.push_back(object);
    }
    parts->args.reserve(view.args_len);
    for (size_t i = 0; i < view.args_len; ++i) {
      void* object = const_cast<void*>(view.args[i]);
      callbacks_.object_retain(callbacks_.user, object);
      parts->args.push_back(object);
    }
    parts->treedef = view.treedef;
    if (view.has_treedef) callbacks_.object_retain(callbacks_.user, view.treedef);
  } catch (...) {
    if (view.context != nullptr) {
      callbacks_.object_release(callbacks_.user, view.context);
      parts->context = nullptr;
    }
    throw;
  }
  return StrongKey(std::move(parts), hash);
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
  auto it = last->key.IsObject()
                 ? shard.entries.find(StrongKey::ObjectPointerKey{last->key.object_parts(), last->key.hash()})
                 : shard.entries.find(StrongKey::PointerStrongKey{last->key.bytes_, last->key.hash()});
  if (it == shard.entries.end()) return {};
  EntryPtr retired = it->second;
  shard.entries.erase(it);
  return retired;
}

void StrongCache::InsertKey(const StrongKey& key, void* value) {
  if (value == nullptr) throw std::invalid_argument("cache value is null");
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

void* StrongCache::CallKey(const StrongKey& key, const ObjectKeyView* object_view,
                              const uint8_t* data, size_t len) {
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
    return CallKey(key, object_view, data, len);
  }
  void* produced = nullptr;
  int status = 0;
  try {
    if ((object_view == nullptr && callbacks_.compute == nullptr) ||
        (object_view != nullptr && callbacks_.compute_key == nullptr)) {
      status = -1;
    } else {
      status = object_view != nullptr
                    ? callbacks_.compute_key(callbacks_.user, object_view, &produced)
                    : callbacks_.compute(callbacks_.user, data, len, &produced);
    }
  } catch (...) {
    status = -1;
  }
  if (status != 0 || produced == nullptr) {
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    entry->completed = true;
    if (entry->IsLinked()) entry->Unlink();
    auto it = entry->key.IsObject()
                   ? shard.entries.find(StrongKey::ObjectPointerKey{entry->key.object_parts(), entry->key.hash()})
                   : shard.entries.find(StrongKey::PointerStrongKey{entry->key.bytes_, entry->key.hash()});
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

void* StrongCache::LookupKey(const StrongKey& key) {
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

void StrongCache::Insert(const uint8_t* data, size_t len, void* value) {
  InsertKey(MakeKey(data, len), value);
}

void StrongCache::InsertObject(const ObjectKeyView& view, void* value) {
  InsertKey(MakeObjectKey(view), value);
}

void* StrongCache::Call(const uint8_t* data, size_t len) {
  StrongKey key = MakeKey(data, len);
  return CallKey(key, nullptr, data, len);
}

void* StrongCache::CallObject(const ObjectKeyView& view) {
  StrongKey key = MakeObjectKey(view);
  return CallKey(key, &view, nullptr, 0);
}

void* StrongCache::Lookup(const uint8_t* data, size_t len) {
  return LookupKey(MakeKey(data, len));
}

void* StrongCache::LookupObject(const ObjectKeyView& view) {
  return LookupKey(MakeObjectKey(view));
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
