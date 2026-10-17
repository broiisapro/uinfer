#include <uinfer/error.h>
#include <uinfer/kv_cache.h>

namespace uinfer {

KVCache::KVCache(const ModelConfig& config, int max_seq) {
  config_ = config;
  max_seq_ = max_seq;
  size_ = 0;
  k_.clear();
  v_.clear();
  throw Error("not implemented: uinfer::KVCache::KVCache");
}

float* KVCache::k(int, int, int) { throw Error("not implemented: uinfer::KVCache::k"); }

float* KVCache::v(int, int, int) { throw Error("not implemented: uinfer::KVCache::v"); }

int KVCache::size() const { throw Error("not implemented: uinfer::KVCache::size"); }

void KVCache::set_size(int) { throw Error("not implemented: uinfer::KVCache::set_size"); }

void KVCache::truncate(int) { throw Error("not implemented: uinfer::KVCache::truncate"); }

void KVCache::clear() { throw Error("not implemented: uinfer::KVCache::clear"); }

int KVCache::max_seq() const { throw Error("not implemented: uinfer::KVCache::max_seq"); }

const ModelConfig& KVCache::config() const {
  throw Error("not implemented: uinfer::KVCache::config");
}

}  // namespace uinfer
