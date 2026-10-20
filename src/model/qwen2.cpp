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

void ValidateWeights(const Weights& weights) {
  if (weights.is_q8) {
    throw Error("Qwen2Model: int8 weights are not supported yet (Epic 2)");
  }
  const ModelConfig& config = weights.config;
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
        config(weights.config) {}
};

std::shared_ptr<ForwardState> BuildForwardState(Weights weights, const LoadOptions& options) {
  ValidateLoadOptions(options);
  if (options.quant != LoadOptions::Quant::F32) {
    throw Error("Qwen2Model: int8 quantization is not implemented yet (Epic 2)");
  }
  ValidateWeights(weights);
  const KernelTable* kernels = RequireKernels(options.backend);
  return std::make_shared<ForwardState>(std::move(weights), kernels, options.threads);
}

void RunForward(ForwardState& state, std::span<const int32_t> tokens, int pos0, KVCache& cache,
                std::span<float> logits, bool all_logits, std::vector<float>* hidden_states) {
  const ModelConfig& config = state.config;
  const KernelTable& kernels = *state.kernels;
  const int n = static_cast<int>(tokens.size());
  if (n < 1) {
    throw Error("Qwen2Model::forward: n must be >= 1, got " + std::to_string(n));
  }
  if (pos0 < 0) {
    throw Error("Qwen2Model::forward: pos0 must be >= 0, got " + std::to_string(pos0));
  }
  if (pos0 + n > cache.max_seq()) {
    throw Error("Qwen2Model::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(pos0 + n) + ") exceed cache.max_seq() " +
                std::to_string(cache.max_seq()));
  }
  if (pos0 + n > config.max_pos) {
    throw Error("Qwen2Model::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(pos0 + n) + ") exceed the RoPE table range " +
                std::to_string(config.max_pos));
  }
  const int64_t logits_needed = all_logits ? static_cast<int64_t>(n) * config.vocab : config.vocab;
  if (static_cast<int64_t>(logits.size()) < logits_needed) {
    throw Error("Qwen2Model::forward: logits buffer has " + std::to_string(logits.size()) +
                " elements, expected at least " + std::to_string(logits_needed));
  }
  const ModelConfig& cache_config = cache.config();
  if (cache_config.n_layers != config.n_layers || cache_config.n_kv_heads != config.n_kv_heads ||
      cache_config.head_dim != config.head_dim) {
    throw Error("Qwen2Model::forward: cache config does not match the model");
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config.vocab) {
      throw Error("Qwen2Model::forward: token id " + std::to_string(token) + " outside [0, vocab)");
    }
  }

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
  state.scores.resize(static_cast<size_t>(pos0 + n));

  if (hidden_states != nullptr) {
    hidden_states->clear();
    hidden_states->reserve(static_cast<size_t>(config.n_layers + 1) * n64 * hidden);
  }

  for (int i = 0; i < n; ++i) {
    const float* row = state.weights.embed.data() + static_cast<int64_t>(tokens[i]) * hidden;
    std::copy(row, row + hidden, state.x.data() + static_cast<int64_t>(i) * hidden);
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
    if (n > 1) {
      kernels.gemm_f32(state.xn.data(), lw.wq.data(), lw.bq.data(), state.q.data(), n, q_dim,
                       hidden, state.pool);
      kernels.gemm_f32(state.xn.data(), lw.wk.data(), lw.bk.data(), state.k.data(), n, kv_dim,
                       hidden, state.pool);
      kernels.gemm_f32(state.xn.data(), lw.wv.data(), lw.bv.data(), state.v.data(), n, kv_dim,
                       hidden, state.pool);
    } else {
      kernels.gemv_f32(lw.wq.data(), state.xn.data(), lw.bq.data(), state.q.data(), q_dim, hidden,
                       state.pool);
      kernels.gemv_f32(lw.wk.data(), state.xn.data(), lw.bk.data(), state.k.data(), kv_dim, hidden,
                       state.pool);
      kernels.gemv_f32(lw.wv.data(), state.xn.data(), lw.bv.data(), state.v.data(), kv_dim, hidden,
                       state.pool);
    }

    for (int i = 0; i < n; ++i) {
      const int pos = pos0 + i;
      float* q_row = state.q.data() + static_cast<int64_t>(i) * q_dim;
      float* k_row = state.k.data() + static_cast<int64_t>(i) * kv_dim;
      const float* cos = state.rope.cos(pos);
      const float* sin = state.rope.sin(pos);
      kernels.rope(q_row, n_heads, head_dim, pos, cos, sin);
      kernels.rope(k_row, n_kv_heads, head_dim, pos, cos, sin);
      for (int h = 0; h < n_kv_heads; ++h) {
        std::copy(k_row + h * head_dim, k_row + (h + 1) * head_dim, cache.k(layer, h, pos));
        std::copy(state.v.data() + static_cast<int64_t>(i) * kv_dim + h * head_dim,
                  state.v.data() + static_cast<int64_t>(i) * kv_dim + (h + 1) * head_dim,
                  cache.v(layer, h, pos));
      }
    }

    for (int i = 0; i < n; ++i) {
      const int last = pos0 + i;
      const float* q_row = state.q.data() + static_cast<int64_t>(i) * q_dim;
      float* attn_row = state.attn.data() + static_cast<int64_t>(i) * q_dim;
      for (int h = 0; h < n_heads; ++h) {
        const int kv_head = h / groups;
        const float* k_base = cache.k(layer, kv_head, 0);
        for (int t = 0; t <= last; ++t) {
          state.scores[static_cast<size_t>(t)] =
              kernels.dot(q_row + h * head_dim, k_base + static_cast<int64_t>(t) * head_dim,
                          head_dim) *
              attn_scale;
        }
        kernels.softmax(state.scores.data(), last + 1);
        float* out = attn_row + h * head_dim;
        std::fill(out, out + head_dim, 0.0f);
        const float* v_base = cache.v(layer, kv_head, 0);
        for (int t = 0; t <= last; ++t) {
          kernels.axpy(state.scores[static_cast<size_t>(t)],
                       v_base + static_cast<int64_t>(t) * head_dim, out, head_dim);
        }
      }
    }

    if (n > 1) {
      kernels.gemm_f32(state.attn.data(), lw.wo.data(), nullptr, state.proj.data(), n, hidden,
                       q_dim, state.pool);
    } else {
      kernels.gemv_f32(lw.wo.data(), state.attn.data(), nullptr, state.proj.data(), hidden, q_dim,
                       state.pool);
    }
    for (int i = 0; i < n; ++i) {
      kernels.axpy(1.0f, state.proj.data() + static_cast<int64_t>(i) * hidden,
                   state.x.data() + static_cast<int64_t>(i) * hidden, hidden);
    }

    for (int i = 0; i < n; ++i) {
      kernels.rmsnorm(state.x.data() + static_cast<int64_t>(i) * hidden, lw.mlp_norm.data(),
                      state.xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    }
    if (n > 1) {
      kernels.gemm_f32(state.xn.data(), lw.w_gate.data(), nullptr, state.gate.data(), n,
                       intermediate, hidden, state.pool);
      kernels.gemm_f32(state.xn.data(), lw.w_up.data(), nullptr, state.up.data(), n, intermediate,
                       hidden, state.pool);
    } else {
      kernels.gemv_f32(lw.w_gate.data(), state.xn.data(), nullptr, state.gate.data(), intermediate,
                       hidden, state.pool);
      kernels.gemv_f32(lw.w_up.data(), state.xn.data(), nullptr, state.up.data(), intermediate,
                       hidden, state.pool);
    }
    for (int i = 0; i < n; ++i) {
      kernels.silu_mul(state.gate.data() + static_cast<int64_t>(i) * intermediate,
                       state.up.data() + static_cast<int64_t>(i) * intermediate,
                       state.act.data() + static_cast<int64_t>(i) * intermediate, intermediate);
    }
    if (n > 1) {
      kernels.gemm_f32(state.act.data(), lw.w_down.data(), nullptr, state.mlp.data(), n, hidden,
                       intermediate, state.pool);
    } else {
      kernels.gemv_f32(lw.w_down.data(), state.act.data(), nullptr, state.mlp.data(), hidden,
                       intermediate, state.pool);
    }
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
    for (int i = 0; i < n; ++i) {
      kernels.gemv_f32(
          state.weights.embed.data(), state.xn.data() + static_cast<int64_t>(i) * hidden, nullptr,
          logits.data() + static_cast<int64_t>(i) * config.vocab, config.vocab, hidden, state.pool);
    }
  } else {
    kernels.gemv_f32(state.weights.embed.data(),
                     state.xn.data() + static_cast<int64_t>(n - 1) * hidden, nullptr, logits.data(),
                     config.vocab, hidden, state.pool);
  }

  cache.set_size(cache.size() + n);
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
  detail::RequireKernels(options.backend);
  if (options.quant != LoadOptions::Quant::F32) {
    throw Error("Qwen2Model: int8 quantization is not implemented yet (Epic 2)");
  }
  const ModelConfig config = ModelConfig::from_json(dir / "config.json");
  Weights weights;
  {
    SafetensorsFile file = SafetensorsFile::open(dir / "model.safetensors");
    weights = Weights::from_safetensors(file, config, false);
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

}  // namespace uinfer
