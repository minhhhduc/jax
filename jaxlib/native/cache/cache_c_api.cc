#include "cache_c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <list>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

thread_local std::string g_last_error;

void SetError(const char* message) { g_last_error = message ? message : ""; }
void SetError(const std::exception& error) { g_last_error = error.what(); }

struct Entry {
  uint64_t id = 0;
  uint64_t hash = 0;
  std::vector<uint8_t> key;
  void* weak = nullptr;
  void* value = nullptr;
};

struct Candidate {
  uint64_t id;
  uint64_t hash;
  std::vector<uint8_t> key;
  void* weak;
};

class Cache {
 public:
  Cache(JaxCacheCallbacks callbacks, int64_t maxsize, bool weak)
      : callbacks_(callbacks), maxsize_(maxsize), weak_(weak) {}

  ~Cache() { Clear(); }

  int Lookup(const JaxCacheKey& key, void** out_value) {
    if (out_value == nullptr || !ValidKey(key)) {
      return Fail(JAX_CACHE_INVALID_ARGUMENT, "invalid cache lookup argument");
    }
    *out_value = nullptr;
    uint64_t hash = 0;
    int status = Hash(key, &hash);
    if (status != JAX_CACHE_OK) return status;

    for (;;) {
      Candidate candidate;
      status = FindMatch(key, hash, &candidate);
      if (status != JAX_CACHE_OK) return status;
      if (candidate.id == 0) {
        std::lock_guard<std::mutex> lock(mu_);
        ++misses_;
        return JAX_CACHE_NOT_FOUND;
      }

      void* value = nullptr;
      {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = FindIdLocked(candidate.id);
        if (it == entries_.end()) continue;
        value = it->value;
        if (value != nullptr) callbacks_.value_retain(callbacks_.user, value);
        if (maxsize_ > 0) entries_.splice(entries_.begin(), entries_, it);
        ++hits_;
      }
      *out_value = value;
      return JAX_CACHE_OK;
    }
  }

  int Insert(const JaxCacheKey& key, void* value) {
    if (!ValidKey(key) || value == nullptr || (weak_ && key.weak == nullptr)) {
      return Fail(JAX_CACHE_INVALID_ARGUMENT, "invalid cache insertion argument");
    }
    uint64_t hash = 0;
    int status = Hash(key, &hash);
    if (status != JAX_CACHE_OK) return status;

    // Retain before publishing the value. If a reentrant callback mutates this
    // cache, the extra reference still belongs to this insertion attempt.
    callbacks_.value_retain(callbacks_.user, value);
    for (;;) {
      Candidate candidate;
      status = FindMatch(key, hash, &candidate);
      if (status != JAX_CACHE_OK) {
        callbacks_.value_release(callbacks_.user, value);
        return status;
      }

      void* old_value = nullptr;
      void* retained_weak = nullptr;
      if (candidate.id != 0) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = FindIdLocked(candidate.id);
        if (it == entries_.end()) continue;
        old_value = it->value;
        it->value = value;
        if (maxsize_ > 0) entries_.splice(entries_.begin(), entries_, it);
      } else {
        if (weak_) {
          callbacks_.weak_retain(callbacks_.user, key.weak);
          retained_weak = key.weak;
        }
        Entry entry;
        entry.hash = hash;
        if (key.len != 0) entry.key.assign(key.data, key.data + key.len);
        entry.weak = retained_weak;
        entry.value = value;
        std::lock_guard<std::mutex> lock(mu_);
        entry.id = next_id_++;
        entries_.push_front(std::move(entry));
      }

      if (old_value != nullptr) callbacks_.value_release(callbacks_.user, old_value);
      EvictIfNeeded();
      return JAX_CACHE_OK;
    }
  }

  int Clear() {
    std::list<Entry> retired;
    {
      std::lock_guard<std::mutex> lock(mu_);
      retired.splice(retired.end(), entries_);
      hits_ = misses_ = 0;
    }
    ReleaseEntries(retired);
    return JAX_CACHE_OK;
  }

  int Info(JaxCacheInfo* out) const {
    if (out == nullptr) return Fail(JAX_CACHE_INVALID_ARGUMENT, "null cache info");
    std::lock_guard<std::mutex> lock(mu_);
    out->hits = hits_;
    out->misses = misses_;
    out->maxsize = maxsize_;
    out->currsize = static_cast<int64_t>(entries_.size());
    return JAX_CACHE_OK;
  }

 private:
  bool ValidKey(const JaxCacheKey& key) const {
    return key.len == 0 || key.data != nullptr;
  }

  int Fail(int status, const char* message) const {
    SetError(message);
    return status;
  }

  int Hash(const JaxCacheKey& key, uint64_t* out) const {
    if (callbacks_.hash == nullptr) return Fail(JAX_CACHE_INVALID_ARGUMENT, "cache hash callback is null");
    int status = callbacks_.hash(callbacks_.user, key.data, key.len, out);
    if (status != 0) {
      if (g_last_error.empty()) SetError("cache hash callback failed");
      return JAX_CACHE_CALLBACK_ERROR;
    }
    return JAX_CACHE_OK;
  }

  int Equal(const Candidate& candidate, const JaxCacheKey& key, bool* out) const {
    if (callbacks_.equal == nullptr) return Fail(JAX_CACHE_INVALID_ARGUMENT, "cache equality callback is null");
    int equal = 0;
    int status = callbacks_.equal(callbacks_.user, candidate.key.data(), candidate.key.size(),
                                  key.data, key.len, &equal);
    if (status != 0) {
      if (g_last_error.empty()) SetError("cache equality callback failed");
      return JAX_CACHE_CALLBACK_ERROR;
    }
    *out = equal != 0;
    return JAX_CACHE_OK;
  }

  int FindMatch(const JaxCacheKey& key, uint64_t hash, Candidate* out) {
    out->id = 0;
    std::vector<Candidate> candidates;
    {
      std::lock_guard<std::mutex> lock(mu_);
      candidates.reserve(entries_.size());
      for (const Entry& entry : entries_) {
        if (entry.hash == hash) {
          candidates.push_back(Candidate{entry.id, entry.hash, entry.key, entry.weak});
        }
      }
    }
    for (const Candidate& candidate : candidates) {
      if (weak_) {
        if (callbacks_.weak_alive == nullptr) return Fail(JAX_CACHE_INVALID_ARGUMENT, "cache weak-alive callback is null");
        int alive = 0;
        int status = callbacks_.weak_alive(candidate.weak, &alive);
        if (status != 0) {
          if (g_last_error.empty()) SetError("cache weak-alive callback failed");
          return JAX_CACHE_CALLBACK_ERROR;
        }
        if (!alive) {
          RetireId(candidate.id);
          continue;
        }
      }
      bool equal = false;
      int status = Equal(candidate, key, &equal);
      if (status != JAX_CACHE_OK) return status;
      if (equal) {
        *out = candidate;
        return JAX_CACHE_OK;
      }
    }
    return JAX_CACHE_OK;
  }

  std::list<Entry>::iterator FindIdLocked(uint64_t id) {
    return std::find_if(entries_.begin(), entries_.end(),
                        [id](const Entry& entry) { return entry.id == id; });
  }

  void RetireId(uint64_t id) {
    Entry retired;
    bool found = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = FindIdLocked(id);
      if (it != entries_.end()) {
        retired = std::move(*it);
        entries_.erase(it);
        found = true;
      }
    }
    if (found) ReleaseEntry(retired);
  }

  void EvictIfNeeded() {
    if (maxsize_ <= 0) return;
    for (;;) {
      Entry retired;
      bool found = false;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (static_cast<int64_t>(entries_.size()) <= maxsize_) return;
        retired = std::move(entries_.back());
        entries_.pop_back();
        found = true;
      }
      if (found) ReleaseEntry(retired);
    }
  }

  void ReleaseEntry(Entry& entry) const {
    if (entry.value != nullptr) callbacks_.value_release(callbacks_.user, entry.value);
    if (entry.weak != nullptr) callbacks_.weak_release(callbacks_.user, entry.weak);
    entry.value = nullptr;
    entry.weak = nullptr;
  }

  void ReleaseEntries(std::list<Entry>& entries) const {
    for (Entry& entry : entries) ReleaseEntry(entry);
  }

  JaxCacheCallbacks callbacks_;
  int64_t maxsize_;
  bool weak_;
  mutable std::mutex mu_;
  std::list<Entry> entries_;
  uint64_t next_id_ = 1;
  int64_t hits_ = 0;
  int64_t misses_ = 0;
};

int Create(const JaxCacheCallbacks* callbacks, int64_t maxsize, uint8_t weak,
           void** out_cache) noexcept {
  try {
    if (callbacks == nullptr || out_cache == nullptr || maxsize < -1 ||
        callbacks->value_retain == nullptr || callbacks->value_release == nullptr ||
        (weak != 0 && (callbacks->weak_alive == nullptr || callbacks->weak_retain == nullptr ||
                         callbacks->weak_release == nullptr))) {
      SetError("invalid cache creation argument");
      return JAX_CACHE_INVALID_ARGUMENT;
    }
    *out_cache = new Cache(*callbacks, maxsize, weak != 0);
    return JAX_CACHE_OK;
  } catch (const std::exception& error) {
    SetError(error);
    return JAX_CACHE_INTERNAL_ERROR;
  } catch (...) {
    SetError("unknown cache creation failure");
    return JAX_CACHE_INTERNAL_ERROR;
  }
}

void Destroy(void* cache) noexcept {
  try { delete static_cast<Cache*>(cache); }
  catch (...) { SetError("cache destruction failure"); }
}

int Lookup(void* cache, const JaxCacheKey* key, void** out_value) noexcept {
  try {
    if (cache == nullptr || key == nullptr) { SetError("invalid cache lookup handle"); return JAX_CACHE_INVALID_ARGUMENT; }
    return static_cast<Cache*>(cache)->Lookup(*key, out_value);
  } catch (const std::exception& error) { SetError(error); return JAX_CACHE_INTERNAL_ERROR; }
    catch (...) { SetError("unknown cache lookup failure"); return JAX_CACHE_INTERNAL_ERROR; }
}

int Insert(void* cache, const JaxCacheKey* key, void* value) noexcept {
  try {
    if (cache == nullptr || key == nullptr) { SetError("invalid cache insertion handle"); return JAX_CACHE_INVALID_ARGUMENT; }
    return static_cast<Cache*>(cache)->Insert(*key, value);
  } catch (const std::exception& error) { SetError(error); return JAX_CACHE_INTERNAL_ERROR; }
    catch (...) { SetError("unknown cache insertion failure"); return JAX_CACHE_INTERNAL_ERROR; }
}

int Clear(void* cache) noexcept {
  try {
    if (cache == nullptr) { SetError("invalid cache clear handle"); return JAX_CACHE_INVALID_ARGUMENT; }
    return static_cast<Cache*>(cache)->Clear();
  } catch (const std::exception& error) { SetError(error); return JAX_CACHE_INTERNAL_ERROR; }
    catch (...) { SetError("unknown cache clear failure"); return JAX_CACHE_INTERNAL_ERROR; }
}

int Info(void* cache, JaxCacheInfo* info) noexcept {
  try {
    if (cache == nullptr) { SetError("invalid cache info handle"); return JAX_CACHE_INVALID_ARGUMENT; }
    return static_cast<Cache*>(cache)->Info(info);
  } catch (const std::exception& error) { SetError(error); return JAX_CACHE_INTERNAL_ERROR; }
    catch (...) { SetError("unknown cache info failure"); return JAX_CACHE_INTERNAL_ERROR; }
}

const JaxCacheApi API = {
    sizeof(JaxCacheApi), 0, 1, &Create, &Destroy, &Lookup,
    &Insert, &Clear, &Info, []() -> const char* { return g_last_error.c_str(); }};

}  // namespace

extern "C" JAX_CACHE_EXPORT const JaxCacheApi* jax_cache_api(void) {
  return &API;
}
