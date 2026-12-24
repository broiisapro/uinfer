#include <uinfer/model.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>

#include "kv_view.h"
#include "qwen2_internal.h"
#include "rope_table.h"

namespace uinfer {
namespace detail {
namespace {

void ExpectElements(const std::vector<float>& values, int64_t expected, const std::string& name) {
  if (static_cast<int64_t>(values.size()) != expected) {
    throw Error("Qwen2Model: " + name + " has " + std::to_string(values.size()) +
                " elements, expected " + std::to_string(expected));
  }
}

void ValidateLoadOptions(const LoadOptions& options) {
  if (options.threads < 0) {
    throw Error("Qwen2Model: threads must be >= 0, got " + std::to_string(options.threads));
  }
  if (options.max_seq < 1) {
    throw Error("Qwen2Model: max_seq must be >= 1, got " + std::to_string(options.max_seq));
  }
}

const KernelTable* RequireKernels(Backend backend) {
  const KernelTable* kernels = kernels_for(backend);
  if (kernels == nullptr) {
    throw Error(std::string("Qwen2Model: backend ") + backend_name(backend) +
                " is not available in this build");
  }
  return kernels;
}

void ValidateConfigGeometry(const ModelConfig& config) {
  if (config.hidden < 1 || config.intermediate < 1 || config.n_layers < 1 || config.n_heads < 1 ||
      config.n_kv_heads < 1 || config.head_dim < 1 || config.vocab < 1 || config.max_pos < 1) {
    throw Error("Qwen2Model: config dimensions must all be positive");
  }
  if (config.n_heads % config.n_kv_heads != 0) {
    throw Error("Qwen2Model: n_heads must be divisible by n_kv_heads");
  }
  if (config.hidden != config.n_heads * config.head_dim) {
    throw Error("Qwen2Model: hidden must equal n_heads * head_dim");
  }
  if (!(config.rms_eps > 0.0f)) {
    throw Error("Qwen2Model: rms_eps must be positive");
  }
  if (!(config.rope_theta > 0.0)) {
    throw Error("Qwen2Model: rope_theta must be positive");
  }
}

void ExpectQ8Matrix(const Q8Matrix& matrix, int64_t rows, int64_t cols, const std::string& name) {
  if (matrix.rows != rows || matrix.cols != cols || matrix.group != 0 ||
      static_cast<int64_t>(matrix.scale.size()) != rows ||
      static_cast<int64_t>(matrix.q.size()) != rows * cols) {
    throw Error("Qwen2Model: " + name + " is not a " + std::to_string(rows) + "x" +
                std::to_string(cols) + " per-row-scaled q8 matrix");
  }
}

void ExpectF32MatricesEmpty(const LayerWeights& lw, const std::string& prefix) {
  const std::pair<const char*, const std::vector<float>&> matrices[] = {
      {"self_attn.q_proj.weight", lw.wq},  {"self_attn.k_proj.weight", lw.wk},
      {"self_attn.v_proj.weight", lw.wv},  {"self_attn.o_proj.weight", lw.wo},
      {"mlp.gate_proj.weight", lw.w_gate}, {"mlp.up_proj.weight", lw.w_up},
      {"mlp.down_proj.weight", lw.w_down},
  };
  for (const auto& matrix : matrices) {
    if (!matrix.second.empty()) {
      throw Error("Qwen2Model: " + prefix + matrix.first + " must be empty in int8 mode");
    }
  }
}

void ValidateF32Weights(const Weights& weights) {
  const ModelConfig& config = weights.config;
  const int64_t hidden = config.hidden;
  const int64_t q_dim = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;
  ExpectElements(weights.embed, static_cast<int64_t>(config.vocab) * hidden,
                 "model.embed_tokens.weight");
  ExpectElements(weights.final_norm, hidden, "model.norm.weight");
  if (static_cast<int64_t>(weights.layers.size()) != config.n_layers) {
    throw Error("Qwen2Model: expected " + std::to_string(config.n_layers) + " layers, got " +
                std::to_string(weights.layers.size()));
  }
  for (int layer = 0; layer < config.n_layers; ++layer) {
    const LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    const std::string prefix = "layer " + std::to_string(layer) + " ";
    ExpectElements(lw.attn_norm, hidden, prefix + "input_layernorm.weight");
    ExpectElements(lw.mlp_norm, hidden, prefix + "post_attention_layernorm.weight");
    ExpectElements(lw.wq, q_dim * hidden, prefix + "self_attn.q_proj.weight");
    ExpectElements(lw.wk, kv_dim * hidden, prefix + "self_attn.k_proj.weight");
    ExpectElements(lw.wv, kv_dim * hidden, prefix + "self_attn.v_proj.weight");
    ExpectElements(lw.wo, hidden * q_dim, prefix + "self_attn.o_proj.weight");
    ExpectElements(lw.bq, q_dim, prefix + "self_attn.q_proj.bias");
    ExpectElements(lw.bk, kv_dim, prefix + "self_attn.k_proj.bias");
    ExpectElements(lw.bv, kv_dim, prefix + "self_attn.v_proj.bias");
    ExpectElements(lw.w_gate, static_cast<int64_t>(config.intermediate) * hidden,
                   prefix + "mlp.gate_proj.weight");
    ExpectElements(lw.w_up, static_cast<int64_t>(config.intermediate) * hidden,
                   prefix + "mlp.up_proj.weight");
    ExpectElements(lw.w_down, hidden * config.intermediate, prefix + "mlp.down_proj.weight");
  }
}

void ValidateQ8Weights(const Weights& weights) {
  const ModelConfig& config = weights.config;
  const int64_t hidden = config.hidden;
  const int64_t q_dim = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;
  if (!weights.embed.empty()) {
    throw Error("Qwen2Model: model.embed_tokens.weight must be empty in int8 mode");
  }
  ExpectQ8Matrix(weights.q_embed, config.vocab, hidden, "model.embed_tokens.weight");
  ExpectElements(weights.final_norm, hidden, "model.norm.weight");
  if (static_cast<int64_t>(weights.layers.size()) != config.n_layers) {
    throw Error("Qwen2Model: expected " + std::to_string(config.n_layers) + " layers, got " +
                std::to_string(weights.layers.size()));
  }
  for (int layer = 0; layer < config.n_layers; ++layer) {
    const LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
    const std::string prefix = "layer " + std::to_string(layer) + " ";
    ExpectElements(lw.attn_norm, hidden, prefix + "input_layernorm.weight");
    ExpectElements(lw.mlp_norm, hidden, prefix + "post_attention_layernorm.weight");
    ExpectElements(lw.bq, q_dim, prefix + "self_attn.q_proj.bias");
    ExpectElements(lw.bk, kv_dim, prefix + "self_attn.k_proj.bias");
    ExpectElements(lw.bv, kv_dim, prefix + "self_attn.v_proj.bias");
    ExpectF32MatricesEmpty(lw, prefix);
    ExpectQ8Matrix(lw.q_wq, q_dim, hidden, prefix + "self_attn.q_proj.weight");
    ExpectQ8Matrix(lw.q_wk, kv_dim, hidden, prefix + "self_attn.k_proj.weight");
    ExpectQ8Matrix(lw.q_wv, kv_dim, hidden, prefix + "self_attn.v_proj.weight");
    ExpectQ8Matrix(lw.q_wo, hidden, q_dim, prefix + "self_attn.o_proj.weight");
    ExpectQ8Matrix(lw.q_gate, config.intermediate, hidden, prefix + "mlp.gate_proj.weight");
    ExpectQ8Matrix(lw.q_up, config.intermediate, hidden, prefix + "mlp.up_proj.weight");
    ExpectQ8Matrix(lw.q_down, hidden, config.intermediate, prefix + "mlp.down_proj.weight");
  }
}

void ValidateWeights(const Weights& weights) {
  ValidateConfigGeometry(weights.config);
  if (weights.is_q8) {
    ValidateQ8Weights(weights);
  } else {
    ValidateF32Weights(weights);
  }
}

void RequireInt8Kernels(const KernelTable& kernels) {
  if (kernels.gemv_q8 == nullptr || kernels.gemm_q8 == nullptr) {
    throw Error(std::string("Qwen2Model: backend ") + kernels.name +
                " has no int8 kernel path (gemv_q8/gemm_q8 are null); --quant int8 requires "
                "a backend with q8 support");
  }
}

}  // namespace

struct ForwardState {
  Weights weights;
  const KernelTable* kernels = nullptr;
  ThreadPool pool;
  RopeTable rope;
  ModelConfig config;

  std::vector<float> x;
  std::vector<float> xn;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> attn;
  std::vector<float> proj;
  std::vector<float> gate;
  std::vector<float> up;
  std::vector<float> act;
  std::vector<float> mlp;
  std::vector<float> scores;

  ForwardState(Weights model_weights, const KernelTable* table, int threads)
      : weights(std::move(model_weights)),
        kernels(table),
        pool(threads == 0 ? ThreadPool::default_threads() : threads),
        rope(weights.config.max_pos, weights.config.head_dim, weights.config.rope_theta),
        config(weights.config) {
    scores.resize(static_cast<size_t>(config.n_heads) * config.max_pos);
  }
};

std::shared_ptr<ForwardState> BuildForwardState(Weights weights, const LoadOptions& options) {
  ValidateLoadOptions(options);
  const KernelTable* kernels = RequireKernels(options.backend);
  if (options.quant == LoadOptions::Quant::Int8) {
    RequireInt8Kernels(*kernels);
    if (!weights.is_q8) {
      weights.quantize_q8();
    }
  } else if (weights.is_q8) {
    throw Error("Qwen2Model: q8 weights require LoadOptions::Quant::Int8");
  }
  ValidateWeights(weights);
  return std::make_shared<ForwardState>(std::move(weights), kernels, options.threads);
}

namespace {

// Checks everything about a call that does not depend on where the keys and
// values are stored, before anything is written.
void ValidateForwardCall(const ModelConfig& config, std::span<const int32_t> tokens, int pos0,
                         int max_seq, const ModelConfig& cache_config, size_t logits_size,
                         bool all_logits) {
  const int n = static_cast<int>(tokens.size());
  if (n < 1) {
    throw Error("Qwen2Model::forward: n must be >= 1, got " + std::to_string(n));
  }
  if (pos0 < 0) {
    throw Error("Qwen2Model::forward: pos0 must be >= 0, got " + std::to_string(pos0));
  }
  if (pos0 + n > max_seq) {
    throw Error("Qwen2Model::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(pos0 + n) + ") exceed cache.max_seq() " + std::to_string(max_seq));
  }
  if (pos0 + n > config.max_pos) {
    throw Error("Qwen2Model::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(pos0 + n) + ") exceed the RoPE table range " +
                std::to_string(config.max_pos));
  }
  const int64_t logits_needed = all_logits ? static_cast<int64_t>(n) * config.vocab : config.vocab;
  if (static_cast<int64_t>(logits_size) < logits_needed) {
    throw Error("Qwen2Model::forward: logits buffer has " + std::to_string(logits_size) +
                " elements, expected at least " + std::to_string(logits_needed));
  }
  if (cache_config.n_layers != config.n_layers || cache_config.n_kv_heads != config.n_kv_heads ||
      cache_config.head_dim != config.head_dim) {
    throw Error("Qwen2Model::forward: cache config does not match the model");
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config.vocab) {
      throw Error("Qwen2Model::forward: token id " + std::to_string(token) + " outside [0, vocab)");
    }
  }
}

// The forward pass over validated input. Reads and writes keys and values only
// through `kv`; the caller records the new sequence length.
void RunLayers(ForwardState& state, std::span<const int32_t> tokens, int pos0, const KvView& kv,
               std::span<float> logits, bool all_logits, std::vector<float>* hidden_states) {
  const ModelConfig& config = state.config;
  const KernelTable& kernels = *state.kernels;
  const int n = static_cast<int>(tokens.size());
  const int hidden = config.hidden;
  const int intermediate = config.intermediate;
  const int n_heads = config.n_heads;
  const int n_kv_heads = config.n_kv_heads;
  const int head_dim = config.head_dim;
  const int groups = config.n_kv_groups();
  const int q_dim = n_heads * head_dim;
  const int kv_dim = n_kv_heads * head_dim;
  const int64_t n64 = n;
  const bool q8 = state.weights.is_q8;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto matmul = [&](const float* x, const std::vector<float>& f32, const Q8Matrix& q,
                          const float* bias, float* y, int rows, int cols) {
    if (q8) {
      if (n > 1) {
        kernels.gemm_q8(x, q.view(), bias, y, n, state.pool);
      } else {
        kernels.gemv_q8(q.view(), x, bias, y, state.pool);
      }
      return;
    }
    if (n > 1) {
      kernels.gemm_f32(x, f32.data(), bias, y, n, rows, cols, state.pool);
    } else {
      kernels.gemv_f32(f32.data(), x, bias, y, rows, cols, state.pool);
    }
  };

  state.x.resize(static_cast<size_t>(n64 * hidden));
  state.xn.resize(static_cast<size_t>(n64 * hidden));
  state.q.resize(static_cast<size_t>(n64 * q_dim));
  state.k.resize(static_cast<size_t>(n64 * kv_dim));
  state.v.resize(static_cast<size_t>(n64 * kv_dim));
  state.attn.resize(static_cast<size_t>(n64 * q_dim));
  state.proj.resize(static_cast<size_t>(n64 * hidden));
  state.gate.resize(static_cast<size_t>(n64 * intermediate));
  state.up.resize(static_cast<size_t>(n64 * intermediate));
  state.act.resize(static_cast<size_t>(n64 * intermediate));
  state.mlp.resize(static_cast<size_t>(n64 * hidden));

  if (hidden_states != nullptr) {
    hidden_states->clear();
    hidden_states->reserve(static_cast<size_t>(config.n_layers + 1) * n64 * hidden);
  }

  for (int i = 0; i < n; ++i) {
    float* destination = state.x.data() + static_cast<int64_t>(i) * hidden;
    if (q8) {
      dequantize_row_q8(state.weights.q_embed.view(), tokens[i], destination);
    } else {
      const float* row = state.weights.embed.data() + static_cast<int64_t>(tokens[i]) * hidden;
      std::copy(row, row + hidden, destination);
    }
  }
  if (hidden_states != nullptr) {
    hidden_states->insert(hidden_states->end(), state.x.begin(), state.x.end());
  }

  for (int layer = 0; layer < config.n_layers; ++layer) {
    const LayerWeights& lw = state.weights.layers[static_cast<size_t>(layer)];

    for (int i = 0; i < n; ++i) {
      kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden, lw.attn_norm.data(),
                      state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    }
    matmul(state.xn.data(), lw.wq, lw.q_wq, lw.bq.data(), state.q.data(), q_dim, hidden);
    matmul(state.xn.data(), lw.wk, lw.q_wk, lw.bk.data(), state.k.data(), kv_dim, hidden);
    matmul(state.xn.data(), lw.wv, lw.q_wv, lw.bv.data(), state.v.data(), kv_dim, hidden);

    for (int i = 0; i < n; ++i) {
      const int pos = pos0 + i;
      float* q_row = state.q.data() + static_cast<int64_t>(i) * q_dim;
      float* k_row = state.k.data() + static_cast<int64_t>(i) * kv_dim;
      const float* cos = state.rope.cos(pos);
      const float* sin = state.rope.sin(pos);
      kernels.rope(q_row, n_heads, head_dim, pos, cos, sin);
      kernels.rope(k_row, n_kv_heads, head_dim, pos, cos, sin);
      for (int h = 0; h < n_kv_heads; ++h) {
        std::copy(k_row + h * head_dim, k_row + (h + 1) * head_dim, kv.k(layer, h, pos));
        std::copy(state.v.data() + static_cast<int64_t>(i) * kv_dim + h * head_dim,
                  state.v.data() + static_cast<int64_t>(i) * kv_dim + (h + 1) * head_dim,
                  kv.v(layer, h, pos));
      }
    }

    const auto attend_head = [&](int h, int i) {
      const int last = pos0 + i;
      const float* q_row = state.q.data() + static_cast<int64_t>(i) * q_dim;
      float* attn_row = state.attn.data() + static_cast<int64_t>(i) * q_dim;
      const int kv_head = h / groups;
      float* scores = state.scores.data() + static_cast<int64_t>(h) * config.max_pos;
      for (int begin = 0; begin <= last;) {
        const int end = kv.run_end(begin, last + 1);
        const float* k_run = kv.k(layer, kv_head, begin);
        for (int t = begin; t < end; ++t) {
          scores[t] = kernels.dot(q_row + h * head_dim,
                                  k_run + static_cast<int64_t>(t - begin) * head_dim, head_dim) *
                      attn_scale;
        }
        begin = end;
      }
      kernels.softmax(scores, last + 1);
      float* out = attn_row + h * head_dim;
      std::fill(out, out + head_dim, 0.0f);
      for (int begin = 0; begin <= last;) {
        const int end = kv.run_end(begin, last + 1);
        const float* v_run = kv.v(layer, kv_head, begin);
        for (int t = begin; t < end; ++t) {
          kernels.axpy(scores[t], v_run + static_cast<int64_t>(t - begin) * head_dim, out,
                       head_dim);
        }
        begin = end;
      }
    };
    if (n == 1) {
      state.pool.parallel_for(0, n_heads, 1, [&](int64_t begin, int64_t end) {
        for (int64_t head = begin; head < end; ++head) {
          attend_head(static_cast<int>(head), 0);
        }
      });
    } else {
      for (int i = 0; i < n; ++i) {
        for (int h = 0; h < n_heads; ++h) {
          attend_head(h, i);
        }
      }
    }

    matmul(state.attn.data(), lw.wo, lw.q_wo, nullptr, state.proj.data(), hidden, q_dim);
    for (int i = 0; i < n; ++i) {
      kernels.axpy(1.0f, state.proj.data() + static_cast<int64_t>(i) * hidden,
                   state.x.data() + static_cast<int64_t>(i) * hidden, hidden);
    }

    for (int i = 0; i < n; ++i) {
      kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden, lw.mlp_norm.data(),
                      state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    }
    matmul(state.xn.data(), lw.w_gate, lw.q_gate, nullptr, state.gate.data(), intermediate, hidden);
    matmul(state.xn.data(), lw.w_up, lw.q_up, nullptr, state.up.data(), intermediate, hidden);
    for (int i = 0; i < n; ++i) {
      kernels.silu_mul(state.gate.data() + static_cast<int64_t>(i) * intermediate,
                       state.up.data() + static_cast<int64_t>(i) * intermediate,
                       state.act.data() + static_cast<int64_t>(i) * intermediate, intermediate);
    }
    matmul(state.act.data(), lw.w_down, lw.q_down, nullptr, state.mlp.data(), hidden, intermediate);
    for (int i = 0; i < n; ++i) {
      kernels.axpy(1.0f, state.mlp.data() + static_cast<int64_t>(i) * hidden,
                   state.x.data() + static_cast<int64_t>(i) * hidden, hidden);
    }

    if (hidden_states != nullptr && layer < config.n_layers - 1) {
      hidden_states->insert(hidden_states->end(), state.x.begin(), state.x.end());
    }
  }

  for (int i = 0; i < n; ++i) {
    kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden,
                    state.weights.final_norm.data(),
                    state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
  }
  if (hidden_states != nullptr) {
    hidden_states->insert(hidden_states->end(), state.xn.begin(), state.xn.end());
  }

  if (all_logits) {
    if (q8) {
      kernels.gemm_q8(state.xn.data(), state.weights.q_embed.view(), nullptr, logits.data(), n,
                      state.pool);
    } else {
      kernels.gemm_f32(state.xn.data(), state.weights.embed.data(), nullptr, logits.data(), n,
                       config.vocab, hidden, state.pool);
    }
  } else {
    const float* last_hidden = state.xn.data() + static_cast<int64_t>(n - 1) * hidden;
    if (q8) {
      kernels.gemv_q8(state.weights.q_embed.view(), last_hidden, nullptr, logits.data(),
                      state.pool);
    } else {
      kernels.gemv_f32(state.weights.embed.data(), last_hidden, nullptr, logits.data(),
                       config.vocab, hidden, state.pool);
    }
  }
}

// Extends a sequence's block table to `positions` positions. Unless commit() is
// called, the destructor gives the new blocks back, so any error leaves both
// the table and the pool as they were.
class TableGrowth {
 public:
  TableGrowth(PagedKVPool& pool, BlockTable& table, int positions)
      : pool_(pool), table_(table), old_count_(table.blocks.size()) {
    const size_t needed =
        (static_cast<size_t>(positions) + pool.block_tokens() - 1) / pool.block_tokens();
    const size_t missing = needed > old_count_ ? needed - old_count_ : 0;
    if (missing > static_cast<size_t>(pool.free_blocks())) {
      throw Error("Qwen2Model::forward_paged: the KV pool is exhausted (" +
                  std::to_string(missing) + " blocks needed, " +
                  std::to_string(pool.free_blocks()) + " free)");
    }
    table_.blocks.reserve(old_count_ + missing);
    for (size_t i = 0; i < missing; ++i) {
      table_.blocks.push_back(pool_.alloc_block());
    }
  }
  ~TableGrowth() {
    if (committed_) {
      return;
    }
    while (table_.blocks.size() > old_count_) {
      pool_.free_block(table_.blocks.back());
      table_.blocks.pop_back();
    }
  }
  TableGrowth(const TableGrowth&) = delete;
  TableGrowth& operator=(const TableGrowth&) = delete;

  void commit() { committed_ = true; }

 private:
  PagedKVPool& pool_;
  BlockTable& table_;
  size_t old_count_;
  bool committed_ = false;
};

}  // namespace

void RunForward(ForwardState& state, std::span<const int32_t> tokens, int pos0, KVCache& cache,
                std::span<float> logits, bool all_logits, std::vector<float>* hidden_states) {
  ValidateForwardCall(state.config, tokens, pos0, cache.max_seq(), cache.config(), logits.size(),
                      all_logits);
  RunLayers(state, tokens, pos0, KvView(cache), logits, all_logits, hidden_states);
  cache.set_size(cache.size() + static_cast<int>(tokens.size()));
}

void RunForwardPaged(ForwardState& state, std::span<const int32_t> tokens, int pos0,
                     PagedKVPool& pool, BlockTable& table, std::span<float> logits,
                     bool all_logits) {
  ValidateForwardCall(state.config, tokens, pos0, state.config.max_pos, pool.config(),
                      logits.size(), all_logits);
  if (pos0 != table.size) {
    throw Error("Qwen2Model::forward_paged: pos0 " + std::to_string(pos0) +
                " must equal the table's size " + std::to_string(table.size));
  }
  const int new_size = pos0 + static_cast<int>(tokens.size());
  TableGrowth growth(pool, table, new_size);
  RunLayers(state, tokens, pos0, KvView(pool, table), logits, all_logits, nullptr);
  growth.commit();
  table.size = new_size;
}

const ModelConfig& ForwardStateConfig(const ForwardState& state) { return state.config; }

const KernelTable& ForwardStateKernels(const ForwardState& state) { return *state.kernels; }

ThreadPool& ForwardStatePool(ForwardState& state) { return state.pool; }

}  // namespace detail

struct Qwen2Model::Impl {
  std::shared_ptr<detail::ForwardState> state;
};

Qwen2Model::Qwen2Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen2Model::~Qwen2Model() = default;

std::unique_ptr<Qwen2Model> Qwen2Model::load(const std::filesystem::path& dir,
                                             const LoadOptions& options) {
  detail::ValidateLoadOptions(options);
  const KernelTable* kernels = detail::RequireKernels(options.backend);
  if (options.quant == LoadOptions::Quant::Int8) {
    detail::RequireInt8Kernels(*kernels);
  }
  const ModelConfig config = ModelConfig::from_json(dir / "config.json");
  Weights weights;
  {
    SafetensorsFile file = SafetensorsFile::open(dir / "model.safetensors");
    weights = Weights::from_safetensors(file, config, options.quant == LoadOptions::Quant::Int8);
  }
  return from_weights(std::move(weights), options);
}

std::unique_ptr<Qwen2Model> Qwen2Model::from_weights(Weights weights, const LoadOptions& options) {
  auto impl = std::make_unique<Impl>();
  impl->state = detail::BuildForwardState(std::move(weights), options);
  return std::unique_ptr<Qwen2Model>(new Qwen2Model(std::move(impl)));
}

const ModelConfig& Qwen2Model::config() const { return detail::ForwardStateConfig(*impl_->state); }

const KernelTable& Qwen2Model::kernels() const {
  return detail::ForwardStateKernels(*impl_->state);
}

ThreadPool& Qwen2Model::pool() { return detail::ForwardStatePool(*impl_->state); }

void Qwen2Model::forward(std::span<const int32_t> tokens, int pos0, KVCache& cache,
                         std::span<float> logits, bool all_logits) {
  detail::RunForward(*impl_->state, tokens, pos0, cache, logits, all_logits, nullptr);
}

void Qwen2Model::forward_paged(std::span<const int32_t> tokens, int pos0, PagedKVPool& pool,
                               BlockTable& table, std::span<float> logits, bool all_logits) {
  detail::RunForwardPaged(*impl_->state, tokens, pos0, pool, table, logits, all_logits);
}

}  // namespace uinfer
