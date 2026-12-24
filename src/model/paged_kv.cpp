#include <uinfer/paged_kv.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>

#include <uinfer/error.h>

namespace uinfer {
namespace {

void RequirePositive(int value, const char* name) {
  if (value < 1) {
    throw Error(std::string("PagedKVPool: ") + name + " must be >= 1, got " +
                std::to_string(value));
  }
}

void RequireInRange(int value, int limit, const char* name) {
  if (value < 0 || value >= limit) {
    throw Error(std::string("PagedKVPool: ") + name + " " + std::to_string(value) +
                " outside [0, " + std::to_string(limit) + ")");
  }
}

}  // namespace

PagedKVPool::PagedKVPool(const ModelConfig& config, int n_blocks, int block_tokens)
    : config_(config), n_blocks_(n_blocks), block_tokens_(block_tokens) {
  RequirePositive(config.n_layers, "config.n_layers");
  RequirePositive(config.n_kv_heads, "config.n_kv_heads");
  RequirePositive(config.head_dim, "config.head_dim");
  RequirePositive(n_blocks, "n_blocks");
  RequirePositive(block_tokens, "block_tokens");
  size_t count = 1;
  for (const int factor :
       {n_blocks, config.n_layers, config.n_kv_heads, block_tokens, config.head_dim}) {
    if (count > std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<size_t>(factor)) {
      throw Error("PagedKVPool: " + std::to_string(n_blocks) + " blocks of " +
                  std::to_string(block_tokens) + " tokens are more than memory can address");
    }
    count *= static_cast<size_t>(factor);
  }
  // Left uninitialised, so a large pool costs memory only for the blocks used.
  k_ = std::make_unique_for_overwrite<float[]>(count);
  v_ = std::make_unique_for_overwrite<float[]>(count);
  in_use_.assign(static_cast<size_t>(n_blocks), 0);
  free_.reserve(static_cast<size_t>(n_blocks));
  for (int block = n_blocks - 1; block >= 0; --block) {
    free_.push_back(block);
  }
}

int PagedKVPool::alloc_block() {
  if (free_.empty()) {
    return -1;
  }
  const int block = free_.back();
  free_.pop_back();
  in_use_[static_cast<size_t>(block)] = 1;
  return block;
}

void PagedKVPool::free_block(int block) {
  RequireInRange(block, n_blocks_, "block");
  if (in_use_[static_cast<size_t>(block)] == 0) {
    throw Error("PagedKVPool: block " + std::to_string(block) + " is already free");
  }
  in_use_[static_cast<size_t>(block)] = 0;
  free_.push_back(block);
}

int PagedKVPool::free_blocks() const { return static_cast<int>(free_.size()); }

int PagedKVPool::total_blocks() const { return n_blocks_; }

int PagedKVPool::block_tokens() const { return block_tokens_; }

const ModelConfig& PagedKVPool::config() const { return config_; }

size_t PagedKVPool::index(int block, int layer, int kv_head, int slot) const {
  RequireInRange(block, n_blocks_, "block");
  RequireInRange(layer, config_.n_layers, "layer");
  RequireInRange(kv_head, config_.n_kv_heads, "kv_head");
  RequireInRange(slot, block_tokens_, "slot");
  return (((static_cast<size_t>(block) * config_.n_layers + layer) * config_.n_kv_heads + kv_head) *
              block_tokens_ +
          slot) *
         config_.head_dim;
}

float* PagedKVPool::k(int block, int layer, int kv_head, int slot) {
  return k_.get() + index(block, layer, kv_head, slot);
}

float* PagedKVPool::v(int block, int layer, int kv_head, int slot) {
  return v_.get() + index(block, layer, kv_head, slot);
}

}  // namespace uinfer
