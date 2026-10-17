#include <uinfer/kv_cache.h>

#include <uinfer/error.h>

#include <string>

namespace uinfer {

namespace {

size_t CacheIndex(const ModelConfig& config, int max_seq, int layer, int kv_head, int pos,
                  const char* what) {
  if (layer < 0 || layer >= config.n_layers) {
    throw Error(std::string(what) + ": layer " + std::to_string(layer) + " outside [0, " +
                std::to_string(config.n_layers) + ")");
  }
  if (kv_head < 0 || kv_head >= config.n_kv_heads) {
    throw Error(std::string(what) + ": kv_head " + std::to_string(kv_head) + " outside [0, " +
                std::to_string(config.n_kv_heads) + ")");
  }
  if (pos < 0 || pos >= max_seq) {
    throw Error(std::string(what) + ": pos " + std::to_string(pos) + " outside [0, " +
                std::to_string(max_seq) + ")");
  }
  return ((static_cast<size_t>(layer) * config.n_kv_heads + kv_head) * max_seq + pos) *
         config.head_dim;
}

}  // namespace

KVCache::KVCache(const ModelConfig& config, int max_seq) : config_(config) {
  if (config.n_layers < 1) {
    throw Error("KVCache: config.n_layers must be >= 1, got " + std::to_string(config.n_layers));
  }
  if (config.n_kv_heads < 1) {
    throw Error("KVCache: config.n_kv_heads must be >= 1, got " +
                std::to_string(config.n_kv_heads));
  }
  if (config.head_dim < 1) {
    throw Error("KVCache: config.head_dim must be >= 1, got " + std::to_string(config.head_dim));
  }
  if (max_seq < 1) {
    throw Error("KVCache: max_seq must be >= 1, got " + std::to_string(max_seq));
  }
  max_seq_ = max_seq;
  size_ = 0;
  const size_t count =
      static_cast<size_t>(config.n_layers) * config.n_kv_heads * max_seq * config.head_dim;
  k_.assign(count, 0.0f);
  v_.assign(count, 0.0f);
}

float* KVCache::k(int layer, int kv_head, int pos) {
  return k_.data() + CacheIndex(config_, max_seq_, layer, kv_head, pos, "KVCache::k");
}

float* KVCache::v(int layer, int kv_head, int pos) {
  return v_.data() + CacheIndex(config_, max_seq_, layer, kv_head, pos, "KVCache::v");
}

int KVCache::size() const { return size_; }

void KVCache::set_size(int n) {
  if (n < 0 || n > max_seq_) {
    throw Error("KVCache::set_size: " + std::to_string(n) + " outside [0, " +
                std::to_string(max_seq_) + "]");
  }
  size_ = n;
}

void KVCache::truncate(int n) {
  if (n < 0 || n > size_) {
    throw Error("KVCache::truncate: " + std::to_string(n) + " outside [0, " +
                std::to_string(size_) + "]");
  }
  size_ = n;
}

void KVCache::clear() { size_ = 0; }

int KVCache::max_seq() const { return max_seq_; }

const ModelConfig& KVCache::config() const { return config_; }

}  // namespace uinfer
