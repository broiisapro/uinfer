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
#include "weight_format.h"
#include "weight_matrix.h"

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
  if (options.efficiency_threads < 0) {
    throw Error("Qwen2Model: efficiency_threads must be >= 0, got " +
                std::to_string(options.efficiency_threads));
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
  RequireTiedEmbeddings(config);
}

void ValidateWeights(Weights& weights) {
  const ModelConfig& config = weights.config;
  ValidateConfigGeometry(config);
  const int64_t hidden = config.hidden;
  const int64_t q_dim = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;
  if (weights.is_q8 != IsInt8Storage(weights.quant)) {
    throw Error(std::string("Qwen2Model: is_q8 does not match the weight format ") +
                quant_name(weights.quant));
  }
  CheckSlot(EmbeddingSlot(weights), EmbeddingQuant(weights));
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
    for (const MatrixSlot& slot : LayerSlots(weights, layer)) {
      CheckSlot(slot, weights.quant);
    }
  }
}

}  // namespace

// The matrices of one layer, ready to multiply.
struct LayerLinears {
  Linear wq, wk, wv, wo, gate, up, down;
};

struct ForwardState {
  Weights weights;
  Linear embed;
  std::vector<LayerLinears> linears;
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
  InputBuffer input;

  ForwardState(Weights model_weights, const KernelTable* table, const ThreadPoolOptions& threads)
      : weights(std::move(model_weights)),
        kernels(table),
        pool(threads),
        rope(weights.config.max_pos, weights.config.head_dim, weights.config.rope_theta),
        config(weights.config) {
    scores.resize(static_cast<size_t>(config.n_heads) * config.max_pos);
    embed = MakeLinear(EmbeddingSlot(weights), EmbeddingQuant(weights));
    for (int layer = 0; layer < config.n_layers; ++layer) {
      const std::vector<MatrixSlot> slots = LayerSlots(weights, layer);
      const auto linear = [&](size_t index) { return MakeLinear(slots[index], weights.quant); };
      linears.push_back(
          {linear(0), linear(1), linear(2), linear(3), linear(4), linear(5), linear(6)});
    }
  }
  // The matrices point into the weights.
  ForwardState(const ForwardState&) = delete;
  ForwardState& operator=(const ForwardState&) = delete;
};

std::shared_ptr<ForwardState> BuildForwardState(Weights weights, const LoadOptions& options) {
  ValidateLoadOptions(options);
  const KernelTable* kernels = RequireKernels(options.backend);
  RequireQuant(*kernels, options.quant);
  ValidateWeights(weights);
  if (weights.quant == LoadOptions::Quant::F32) {
    ConvertWeights(weights, options.quant);
  } else if (SameStorage(weights.quant, options.quant)) {
    weights.quant = options.quant;
  } else {
    throw Error(std::string("Qwen2Model: ") + quant_name(weights.quant) +
                " weights cannot be used as " + quant_name(options.quant));
  }
  RequireQuant(*kernels, EmbeddingQuant(weights));  // An int8 embedding needs its own kernels.
  const ThreadPoolOptions threads = {
      .threads = options.threads == 0 ? ThreadPool::default_threads() : options.threads,
      .efficiency_threads = options.efficiency_threads,
      .schedule = options.schedule,
  };
  return std::make_shared<ForwardState>(std::move(weights), kernels, threads);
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
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto prepare = [&](const float* x, int rows, int cols) {
    return PrepareInput(kernels, state.weights.quant, x, rows, cols, state.input);
  };
  const auto multiply = [&](const Linear& w, const LinearInput& input, const float* bias,
                            float* y) { Multiply(kernels, w, input, bias, y, n, state.pool); };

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
    CopyRow(state.embed, tokens[i], destination);
  }
  if (hidden_states != nullptr) {
    hidden_states->insert(hidden_states->end(), state.x.begin(), state.x.end());
  }

  for (int layer = 0; layer < config.n_layers; ++layer) {
    const LayerWeights& lw = state.weights.layers[static_cast<size_t>(layer)];
    const LayerLinears& linears = state.linears[static_cast<size_t>(layer)];

    for (int i = 0; i < n; ++i) {
      kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden, lw.attn_norm.data(),
                      state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    }
    const LinearInput attn_input = prepare(state.xn.data(), n, hidden);
    multiply(linears.wq, attn_input, lw.bq.data(), state.q.data());
    multiply(linears.wk, attn_input, lw.bk.data(), state.k.data());
    multiply(linears.wv, attn_input, lw.bv.data(), state.v.data());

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

    multiply(linears.wo, prepare(state.attn.data(), n, q_dim), nullptr, state.proj.data());
    for (int i = 0; i < n; ++i) {
      kernels.axpy(1.0f, state.proj.data() + static_cast<int64_t>(i) * hidden,
                   state.x.data() + static_cast<int64_t>(i) * hidden, hidden);
    }

    for (int i = 0; i < n; ++i) {
      kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden, lw.mlp_norm.data(),
                      state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    }
    const LinearInput mlp_input = prepare(state.xn.data(), n, hidden);
    multiply(linears.gate, mlp_input, nullptr, state.gate.data());
    multiply(linears.up, mlp_input, nullptr, state.up.data());
    for (int i = 0; i < n; ++i) {
      kernels.silu_mul(state.gate.data() + static_cast<int64_t>(i) * intermediate,
                       state.up.data() + static_cast<int64_t>(i) * intermediate,
                       state.act.data() + static_cast<int64_t>(i) * intermediate, intermediate);
    }
    multiply(linears.down, prepare(state.act.data(), n, intermediate), nullptr, state.mlp.data());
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
    multiply(state.embed, prepare(state.xn.data(), n, hidden), nullptr, logits.data());
  } else {
    const float* last_hidden = state.xn.data() + static_cast<int64_t>(n - 1) * hidden;
    Multiply(kernels, state.embed, prepare(last_hidden, 1, hidden), nullptr, logits.data(), 1,
             state.pool);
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
  detail::RequireSource(dir, options.quant);
  detail::RequireQuant(*detail::RequireKernels(options.backend), options.quant);
  return from_weights(detail::LoadWeights(dir, options.quant), options);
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
