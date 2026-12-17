#include "cache_core.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace jax::cache {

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
    if (errors != nullptr) errors->message = "cache equality callback failed";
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
                         size_t num_shards, ErrorState* errors)
    : callbacks_(callbacks),
      maxsize_(maxsize),
      num_shards_(num_shards),
      errors_(errors) {
  if (num_shards_ == 0) throw std::invalid_argument("num_shards must be positive");
  if (callbacks_.hash == nullptr || callbacks_.equal == nullptr ||
      callbacks_.value_retain == nullptr || callbacks_.value_release == nullptr) {
    throw std::invalid_argument("cache callback is null");
  }
  StrongKey::SafeEqual equal{callbacks_, errors_};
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
    if (errors_ != nullptr) errors_->message = "cache hash callback failed";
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

void StrongCache::EvictLeastRecentlyUsed(Shard& shard) {
  if (shard.lru_head.prev == &shard.lru_head) return;
  StrongCacheEntry* last = shard.lru_head.prev->prev->next;
  if (last == nullptr) return;
  last->Unlink();
  StrongKey::PointerStrongKey pointer_key{last->key.bytes_, last->key.hash()};
  auto it = shard.entries.find(pointer_key);
  if (it != shard.entries.end()) {
    EntryPtr retired = it->second;
    shard.entries.erase(it);
  }
}

void StrongCache::Insert(const uint8_t* data, size_t len, void* value) {
  if (value == nullptr) throw std::invalid_argument("cache value is null");
  StrongKey key = MakeKey(data, len);
  size_t shard_index = key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
  callbacks_.value_retain(callbacks_.user, value);
  std::lock_guard<std::recursive_mutex> lock(shard.lock);
  auto [it, inserted] = shard.entries.try_emplace(key, nullptr);
  EntryPtr entry;
  if (inserted) {
    entry = std::make_shared<StrongCacheEntry>(this, key);
    entry->value = value;
    it->second = entry;
    if (maxsize_ > 0) PushFront(shard, entry.get());
  } else {
    entry = it->second;
    void* old = entry->value;
    entry->value = value;
    if (maxsize_ > 0) MoveToFront(shard, entry.get());
    if (old != nullptr) callbacks_.value_release(callbacks_.user, old);
  }
  if (maxsize_ > 0) {
    int64_t shard_maxsize = (maxsize_ + static_cast<int64_t>(num_shards_) - 1) /
                            static_cast<int64_t>(num_shards_);
    if (shard.lru_size > shard_maxsize) EvictLeastRecentlyUsed(shard);
  }
}

void* StrongCache::Lookup(const uint8_t* data, size_t len) {
  StrongKey key = MakeKey(data, len);
  size_t shard_index = key.hash() % num_shards_;
  Shard& shard = *shards_[shard_index];
  std::lock_guard<std::recursive_mutex> lock(shard.lock);
  ++shard.total_queries;
  auto it = shard.entries.find(key);
  if (it == shard.entries.end()) {
    ++shard.misses;
    return nullptr;
  }
  EntryPtr entry = it->second;
  if (maxsize_ > 0) MoveToFront(shard, entry.get());
  callbacks_.value_retain(callbacks_.user, entry->value);
  return entry->value;
}

void StrongCache::ClearShard(Shard& shard) {
  std::vector<EntryPtr> retired;
  retired.reserve(shard.entries.size());
  for (auto& kv : shard.entries) {
    if (kv.second->IsLinked()) {
      kv.second->Unlink();
    }
    retired.push_back(kv.second);
  }
  shard.entries.clear();
  shard.lru_head.next = nullptr;
  shard.lru_head.prev = &shard.lru_head;
  shard.total_queries = 0;
  shard.misses = 0;
}

void StrongCache::Clear() {
  for (auto& shard_ptr : shards_) {
    Shard& shard = *shard_ptr;
    std::lock_guard<std::recursive_mutex> lock(shard.lock);
    ClearShard(shard);
  }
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