#pragma once

#include <algorithm>

#include <uinfer/kv_cache.h>
#include <uinfer/paged_kv.h>

namespace uinfer::detail {

/// Where one sequence's keys and values live: a contiguous KVCache, or blocks
/// of a PagedKVPool listed in a BlockTable. Lets the forward pass read both the
/// same way. Borrows what it points to; cheap to copy.
class KvView {
 public:
  explicit KvView(KVCache& cache) : cache_(&cache) {}
  KvView(PagedKVPool& pool, const BlockTable& table) : pool_(&pool), table_(&table) {}

  /// The head_dim floats of one position.
  float* k(int layer, int kv_head, int pos) const {
    if (cache_ != nullptr) {
      return cache_->k(layer, kv_head, pos);
    }
    return pool_->k(block(pos), layer, kv_head, pos % pool_->block_tokens());
  }
  float* v(int layer, int kv_head, int pos) const {
    if (cache_ != nullptr) {
      return cache_->v(layer, kv_head, pos);
    }
    return pool_->v(block(pos), layer, kv_head, pos % pool_->block_tokens());
  }

  /// The end of the run of positions, starting at `pos` and at most `end`, that
  /// lies in one piece of memory after k(…, pos) and v(…, pos).
  int run_end(int pos, int end) const {
    if (cache_ != nullptr) {
      return end;
    }
    const int size = pool_->block_tokens();
    return std::min(end, (pos / size + 1) * size);
  }

 private:
  int block(int pos) const {
    return table_->blocks.at(static_cast<size_t>(pos / pool_->block_tokens()));
  }

  KVCache* cache_ = nullptr;
  PagedKVPool* pool_ = nullptr;
  const BlockTable* table_ = nullptr;
};

/// Where one input row belongs: its position in its sequence, and that
/// sequence's keys and values.
struct RowPlace {
  int pos = 0;
  KvView kv;
};

}  // namespace uinfer::detail
