#include <uinfer/model.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>

#include "kv_view.h"
#include "metal_session.h"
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

// The matrices of one layer, ready to multiply. q, k and v read the same input,
// and so do gate and up, so each set is one matrix with the rows of its parts
// below each other: one pass over the weights and one hand-over to the threads.
struct LayerLinears {
  MatrixStorage qkv_storage;
  MatrixStorage gate_up_storage;
  std::vector<float> qkv_bias;
  Linear qkv, wo, gate_up, down;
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
  std::vector<float> qkv;  // One row per token: q, then k, then v.
  std::vector<float> attn;
  std::vector<float> proj;
  std::vector<float> gate_up;  // One row per token: gate, then up.
  std::vector<float> act;
  std::vector<float> mlp;
  std::vector<float> scores;
  std::vector<int32_t> tokens;
  std::vector<RowPlace> places;
  InputBuffer input;

  ForwardState(Weights model_weights, const KernelTable* table, const ThreadPoolOptions& threads)
      : weights(std::move(model_weights)),
        kernels(table),
        pool(threads),
        rope(weights.config.max_pos, weights.config.head_dim, weights.config.rope_theta),
        config(weights.config) {
    scores.resize(static_cast<size_t>(config.n_heads) * config.max_pos);
    embed = MakeLinear(EmbeddingSlot(weights), EmbeddingQuant(weights));
    linears.resize(static_cast<size_t>(config.n_layers));
    for (int layer = 0; layer < config.n_layers; ++layer) {
      const std::vector<MatrixSlot> slots = LayerSlots(weights, layer);
      const LoadOptions::Quant quant = weights.quant;
      const std::string prefix = "model.layers." + std::to_string(layer) + ".";
      LayerWeights& lw = weights.layers[static_cast<size_t>(layer)];
      LayerLinears& fused = linears[static_cast<size_t>(layer)];
      fused.qkv = MakeLinear(StackRows(prefix + "self_attn.qkv", {slots[0], slots[1], slots[2]},
                                       quant, fused.qkv_storage),
                             quant);
      fused.wo = MakeLinear(slots[3], quant);
      fused.gate_up = MakeLinear(
          StackRows(prefix + "mlp.gate_up", {slots[4], slots[5]}, quant, fused.gate_up_storage),
          quant);
      fused.down = MakeLinear(slots[6], quant);
      for (std::vector<float>* bias : {&lw.bq, &lw.bk, &lw.bv}) {
        fused.qkv_bias.insert(fused.qkv_bias.end(), bias->begin(), bias->end());
        std::vector<float>().swap(*bias);
      }
    }
  }
  // The matrices point into the weights and into `linears`.
  ForwardState(const ForwardState&) = delete;
  ForwardState& operator=(const ForwardState&) = delete;
};

// Checks the weights and stores them as `quant`.
void PrepareWeights(Weights& weights, LoadOptions::Quant quant) {
  ValidateWeights(weights);
  if (weights.quant == LoadOptions::Quant::F32) {
    ConvertWeights(weights, quant);
  } else if (SameStorage(weights.quant, quant)) {
    weights.quant = quant;
  } else {
    throw Error(std::string("Qwen2Model: ") + quant_name(weights.quant) +
                " weights cannot be used as " + quant_name(quant));
  }
}

std::shared_ptr<ForwardState> BuildForwardState(Weights weights, const LoadOptions& options) {
  ValidateLoadOptions(options);
  const KernelTable* kernels = RequireKernels(options.backend);
  RequireQuant(*kernels, options.quant);
  PrepareWeights(weights, options.quant);
  RequireQuant(*kernels, EmbeddingQuant(weights));  // An int8 embedding needs its own kernels.
  const ThreadPoolOptions threads = {
      .threads = options.threads == 0 ? ThreadPool::default_threads() : options.threads,
      .efficiency_threads = options.efficiency_threads,
      .schedule = options.schedule,
  };
  return std::make_shared<ForwardState>(std::move(weights), kernels, threads);
}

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

namespace {

// The forward pass over validated input. Row i is tokens[i] at places[i]; rows of
// one sequence come in order of position. Reads and writes keys and values only
// through the places; the caller records the new sequence lengths.
void RunLayers(ForwardState& state, std::span<const int32_t> tokens,
               std::span<const RowPlace> places, std::span<float> logits, bool all_logits,
               std::vector<float>* hidden_states) {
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
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int64_t n64 = n;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  // Waking the threads takes about 10 us, longer than the small steps between the
  // matrices need for a whole batch. Those stay on this thread.
  const auto for_rows = [&](auto&& work) {
    for (int i = 0; i < n; ++i) {
      work(i);
    }
  };
  // For the activation, the one step that is worth sharing out.
  const auto for_shared_rows = [&](auto&& work) {
    constexpr int kMinSharedRows = 8;
    if (n < kMinSharedRows) {
      for_rows(work);
      return;
    }
    state.pool.parallel_for(0, n, 1, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        work(static_cast<int>(i));
      }
    });
  };
  const auto reserve = [&](const float* x, int cols) {
    return ReserveInput(state.weights.quant, x, n, cols, state.input);
  };
  const auto prepare_row = [&](const float* x, int row, int cols) {
    PrepareRow(kernels, state.weights.quant, x, row, cols, state.input);
  };
  const auto normalize_row = [&](const std::vector<float>& norm, int row) {
    PrepareNormalizedRow(kernels, state.weights.quant, state.x.data(), norm.data(), config.rms_eps,
                         row, hidden, state.xn.data(), state.input);
  };
  const auto add_to_x = [&](const std::vector<float>& y, int row) {
    const int64_t offset = static_cast<int64_t>(row) * hidden;
    kernels.axpy(1.0f, y.data() + offset, state.x.data() + offset, hidden);
  };
  const auto multiply = [&](const Linear& w, const LinearInput& input, const float* bias,
                            float* y) { Multiply(kernels, w, input, bias, y, n, state.pool); };

  state.x.resize(static_cast<size_t>(n64 * hidden));
  state.xn.resize(static_cast<size_t>(n64 * hidden));
  state.qkv.resize(static_cast<size_t>(n64 * qkv_dim));
  state.attn.resize(static_cast<size_t>(n64 * q_dim));
  state.proj.resize(static_cast<size_t>(n64 * hidden));
  state.gate_up.resize(static_cast<size_t>(n64 * intermediate * 2));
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

    LinearInput input = reserve(state.xn.data(), hidden);
    for_rows([&](int i) { normalize_row(lw.attn_norm, i); });
    multiply(linears.qkv, input, linears.qkv_bias.data(), state.qkv.data());

    for_rows([&](int i) {
      const auto& [pos, kv] = places[static_cast<size_t>(i)];
      float* q_row = state.qkv.data() + static_cast<int64_t>(i) * qkv_dim;
      float* k_row = q_row + q_dim;
      const float* v_row = k_row + kv_dim;
      const float* cos = state.rope.cos(pos);
      const float* sin = state.rope.sin(pos);
      kernels.rope(q_row, n_heads, head_dim, pos, cos, sin);
      kernels.rope(k_row, n_kv_heads, head_dim, pos, cos, sin);
      for (int h = 0; h < n_kv_heads; ++h) {
        std::copy(k_row + h * head_dim, k_row + (h + 1) * head_dim, kv.k(layer, h, pos));
        std::copy(v_row + h * head_dim, v_row + (h + 1) * head_dim, kv.v(layer, h, pos));
      }
    });

    const auto attend_head = [&](int h, int i) {
      const auto& [last, kv] = places[static_cast<size_t>(i)];
      const float* q_row = state.qkv.data() + static_cast<int64_t>(i) * qkv_dim;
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
    // Every head has its own `scores`, so heads can run at the same time.
    state.pool.parallel_for(0, n_heads, 1, [&](int64_t begin, int64_t end) {
      for (int64_t head = begin; head < end; ++head) {
        for (int i = 0; i < n; ++i) {
          attend_head(static_cast<int>(head), i);
        }
      }
    });

    input = reserve(state.attn.data(), q_dim);
    if (input.xq != nullptr) {
      for_rows([&](int i) { prepare_row(state.attn.data(), i, q_dim); });
    }
    multiply(linears.wo, input, nullptr, state.proj.data());

    input = reserve(state.xn.data(), hidden);
    for_rows([&](int i) {
      add_to_x(state.proj, i);
      normalize_row(lw.mlp_norm, i);
    });
    multiply(linears.gate_up, input, nullptr, state.gate_up.data());

    input = reserve(state.act.data(), intermediate);
    for_shared_rows([&](int i) {
      const float* gate = state.gate_up.data() + static_cast<int64_t>(i) * 2 * intermediate;
      kernels.silu_mul(gate, gate + intermediate,
                       state.act.data() + static_cast<int64_t>(i) * intermediate, intermediate);
      prepare_row(state.act.data(), i, intermediate);
    });
    multiply(linears.down, input, nullptr, state.mlp.data());
    for_rows([&](int i) { add_to_x(state.mlp, i); });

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
    multiply(state.embed,
             PrepareInput(kernels, state.weights.quant, state.xn.data(), n, hidden, state.input),
             nullptr, logits.data());
  } else {
    const float* last_hidden = state.xn.data() + static_cast<int64_t>(n - 1) * hidden;
    Multiply(kernels, state.embed,
             PrepareInput(kernels, state.weights.quant, last_hidden, 1, hidden, state.input),
             nullptr, logits.data(), 1, state.pool);
  }
}

// RunLayers for consecutive tokens of one sequence.
void RunSequence(ForwardState& state, std::span<const int32_t> tokens, int pos0, const KvView& kv,
                 std::span<float> logits, bool all_logits, std::vector<float>* hidden_states) {
  state.places.clear();
  for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
    state.places.push_back({pos0 + i, kv});
  }
  RunLayers(state, tokens, state.places, logits, all_logits, hidden_states);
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
  RunSequence(state, tokens, pos0, KvView(cache), logits, all_logits, hidden_states);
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
  RunSequence(state, tokens, pos0, KvView(pool, table), logits, all_logits, nullptr);
  growth.commit();
  table.size = new_size;
}

void RunForwardBatch(ForwardState& state, std::span<const BatchItem> items, PagedKVPool& pool,
                     std::span<float> logits) {
  if (items.empty()) {
    throw Error("Qwen2Model::forward_batch: needs at least one item");
  }
  std::set<const BlockTable*> tables;
  for (const BatchItem& item : items) {
    if (item.table == nullptr) {
      throw Error("Qwen2Model::forward_batch: an item has no table");
    }
    if (!tables.insert(item.table).second) {
      throw Error("Qwen2Model::forward_batch: two items share a table");
    }
    ValidateForwardCall(state.config, {&item.token, 1}, item.pos, state.config.max_pos,
                        pool.config(), logits.size(), false);
    if (item.pos != item.table->size) {
      throw Error("Qwen2Model::forward_batch: pos " + std::to_string(item.pos) +
                  " must equal the table's size " + std::to_string(item.table->size));
    }
  }
  if (logits.size() / static_cast<size_t>(state.config.vocab) < items.size()) {
    throw Error("Qwen2Model::forward_batch: logits buffer has " + std::to_string(logits.size()) +
                " elements, expected at least " +
                std::to_string(items.size() * static_cast<size_t>(state.config.vocab)));
  }
  // When a later sequence finds the pool empty, the earlier ones give back what
  // they took.
  std::deque<TableGrowth> growths;
  state.tokens.clear();
  state.places.clear();
  for (const BatchItem& item : items) {
    growths.emplace_back(pool, *item.table, item.pos + 1);
    state.tokens.push_back(item.token);
    state.places.push_back({item.pos, KvView(pool, *item.table)});
  }
  RunLayers(state, state.tokens, state.places, logits, true, nullptr);
  for (TableGrowth& growth : growths) {
    growth.commit();
  }
  for (const BatchItem& item : items) {
    ++item.table->size;
  }
}

const ModelConfig& ForwardStateConfig(const ForwardState& state) { return state.config; }

const KernelTable& ForwardStateKernels(const ForwardState& state) { return *state.kernels; }

ThreadPool& ForwardStatePool(ForwardState& state) { return state.pool; }

}  // namespace detail

// Exactly one member is set.
struct Qwen2Model::Impl {
  std::shared_ptr<detail::ForwardState> state;
  std::unique_ptr<detail::MetalSession> metal;

  // The state of a processor backend, for what the graphics backend can't do.
  detail::ForwardState& require_state(const char* what) const {
    if (state == nullptr) {
      throw Error(std::string("Qwen2Model::") + what +
                  " is not supported on the metal backend, which keeps one sequence");
    }
    return *state;
  }
};

Qwen2Model::Qwen2Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen2Model::~Qwen2Model() = default;

std::unique_ptr<Qwen2Model> Qwen2Model::load(const std::filesystem::path& dir,
                                             const LoadOptions& options) {
  detail::ValidateLoadOptions(options);
  if (options.backend == Backend::Metal) {
    detail::RequireMetal();
  }
  detail::RequireSource(dir, options.quant);
  if (options.backend != Backend::Metal) {
    detail::RequireQuant(*detail::RequireKernels(options.backend), options.quant);
  }
  return from_weights(detail::LoadWeights(dir, options.quant), options);
}

std::unique_ptr<Qwen2Model> Qwen2Model::from_weights(Weights weights, const LoadOptions& options) {
  auto impl = std::make_unique<Impl>();
  if (options.backend == Backend::Metal) {
    detail::ValidateLoadOptions(options);
    detail::RequireMetal();
    detail::PrepareWeights(weights, options.quant);
    impl->metal = std::make_unique<detail::MetalSession>(weights, options.max_seq);
  } else {
    impl->state = detail::BuildForwardState(std::move(weights), options);
  }
  return std::unique_ptr<Qwen2Model>(new Qwen2Model(std::move(impl)));
}

const ModelConfig& Qwen2Model::config() const {
  return impl_->metal ? impl_->metal->config() : detail::ForwardStateConfig(*impl_->state);
}

const KernelTable& Qwen2Model::kernels() const {
  return impl_->metal ? impl_->metal->kernels() : detail::ForwardStateKernels(*impl_->state);
}

ThreadPool& Qwen2Model::pool() {
  return impl_->metal ? impl_->metal->pool() : detail::ForwardStatePool(*impl_->state);
}

void Qwen2Model::forward(std::span<const int32_t> tokens, int pos0, KVCache& cache,
                         std::span<float> logits, bool all_logits) {
  if (impl_->metal) {
    impl_->metal->forward(tokens, pos0, cache, logits, all_logits);
    return;
  }
  detail::RunForward(*impl_->state, tokens, pos0, cache, logits, all_logits, nullptr);
}

void Qwen2Model::forward_paged(std::span<const int32_t> tokens, int pos0, PagedKVPool& pool,
                               BlockTable& table, std::span<float> logits, bool all_logits) {
  detail::RunForwardPaged(impl_->require_state("forward_paged"), tokens, pos0, pool, table, logits,
                          all_logits);
}

void Qwen2Model::forward_batch(std::span<const BatchItem> items, PagedKVPool& pool,
                               std::span<float> logits) {
  detail::RunForwardBatch(impl_->require_state("forward_batch"), items, pool, logits);
}

}  // namespace uinfer
