#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "uinfer/config.h"

namespace uinfer {

/// The positions of one sequence inside a PagedKVPool.
///
/// Position `p` (0-based) lives in block `blocks[p / block_tokens]` at slot
/// `p % block_tokens`. `size` is the number of valid positions, and
/// `blocks.size() == ceil(size / block_tokens)`. A new sequence is a
/// default-constructed table. The blocks stay allocated until each is passed
/// to PagedKVPool::free_block; destroying a table frees nothing.
struct BlockTable {
  std::vector<int> blocks;
  int size = 0;
};

/// f32 key/value memory for many sequences, cut into blocks of `block_tokens`
/// consecutive positions of one sequence.
///
/// Layout: keys and values are stored apart. Inside a block each of them is
/// row-major `[layer][kv_head][slot][head_dim]`, so the positions of one KV
/// head in one block are contiguous: `k(b, l, h, 0)` points at
/// `block_tokens * head_dim` floats.
///
/// All memory is reserved by the constructor, but only touched when a block is
/// first written, so an unused block costs address space and no memory. Pointers
/// stay valid for the pool's lifetime. The contents of a freshly allocated block are unspecified.
/// Not safe for concurrent use, except that different threads may read and
/// write different positions through pointers they already have.
class PagedKVPool {
 public:
  /// Allocates `n_blocks` blocks of `block_tokens` positions for the layers, KV
  /// heads and head_dim of `config`; all of them start free. Throws Error when
  /// `n_blocks` or `block_tokens` is below 1.
  PagedKVPool(const ModelConfig& config, int n_blocks, int block_tokens = 16);

  PagedKVPool(const PagedKVPool&) = delete;
  PagedKVPool& operator=(const PagedKVPool&) = delete;

  /// Takes a free block and returns its id in [0, total_blocks()), or -1 when
  /// none is free. Which free block it is, is unspecified.
  int alloc_block();

  /// Gives one block back. Throws Error when `block` is out of range or already
  /// free.
  void free_block(int block);

  /// Number of blocks that alloc_block() could still return.
  int free_blocks() const;

  /// Number of blocks given at construction, free or not.
  int total_blocks() const;

  /// Positions per block.
  int block_tokens() const;

  /// The head_dim key (value) floats of one position. Throws Error when an
  /// index is out of range. A free block is not an error here.
  float* k(int block, int layer, int kv_head, int slot);
  float* v(int block, int layer, int kv_head, int slot);

  /// The config the pool was constructed with.
  const ModelConfig& config() const;

 private:
  /// Index of the first float of one position in `k_` and `v_`:
  /// `(((block * n_layers + layer) * n_kv_heads + kv_head) * block_tokens + slot)
  /// * head_dim`. Throws Error when an argument is out of range.
  size_t index(int block, int layer, int kv_head, int slot) const;

  ModelConfig config_;
  int n_blocks_ = 0;
  int block_tokens_ = 0;
  std::unique_ptr<float[]> k_, v_;
  /// Free block ids, used as a stack, and one flag per block that catches a block
  /// being freed twice.
  std::vector<int> free_;
  std::vector<uint8_t> in_use_;
};

}  // namespace uinfer
