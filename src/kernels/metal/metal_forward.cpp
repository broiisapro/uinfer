#include <uinfer/metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>

#include "metal_engine.h"

namespace uinfer {
namespace {

using metal::Buffer;
using metal::Engine;
using metal::Matrix;
using metal::WeightType;
using Quant = LoadOptions::Quant;

// Tokens per command buffer. Longer prompts run in pieces, which bounds the
// memory of the intermediate results and changes no value.
constexpr int kMaxTokens = 128;

struct Layer {
  Matrix wq, wk, wv, wo, gate, up, down;
  Buffer bq, bk, bv, attn_norm, mlp_norm;
};

uint32_t U32(int64_t value) { return static_cast<uint32_t>(value); }

Buffer Upload(Engine& engine, const std::vector<float>& values, int64_t count, const char* name) {
  if (static_cast<int64_t>(values.size()) != count) {
    throw Error(std::string("metal: ") + name + " has " + std::to_string(values.size()) +
                " elements, expected " + std::to_string(count));
  }
  return engine.make_buffer(values.data(), values.size() * sizeof(float));
}

}  // namespace

struct MetalForward::Impl {
  Impl(Engine& device, const Weights& weights, int positions);

  Matrix upload_matrix(const std::vector<float>& f32, const Q8Matrix& q8, const BF16Matrix& bf16,
                       int64_t rows, int64_t cols, const char* name);
  void embed(int32_t token, float* out) const;
  // Runs up to kMaxTokens tokens. The logits of the last `n_logits` of them are
  // left in `logits`.
  void run(std::span<const int32_t> tokens, int n_logits);

  Engine& engine;
  ModelConfig config;
  int max_seq;
  int size = 0;
  WeightType type = WeightType::F32;

  Matrix embedding;
  Buffer final_norm;
  std::vector<Layer> layers;
  Buffer cos, sin;
  // [layer][kv_head][position][head_dim]
  Buffer cache_k, cache_v;
  // Intermediate results, [token][...].
  Buffer x, xn, q, k, v, attn, hidden, gate, up;
  Buffer logits;
};

MetalForward::Impl::Impl(Engine& device, const Weights& weights, int positions)
    : engine(device), config(weights.config), max_seq(positions) {
  if (weights.is_q8 && (weights.quant == Quant::F32 || weights.quant == Quant::Int8)) {
    type = WeightType::Q8;
  } else if (weights.quant == Quant::Bf16) {
    type = WeightType::Bf16;
  } else if (weights.is_q8 || weights.quant != Quant::F32) {
    throw Error(std::string("metal: cannot run weights stored as ") + quant_name(weights.quant) +
                "; use f32, bf16 or int8");
  }
  if (!weights.has_output_layer) {
    throw Error("metal: the weights have no output layer");
  }
  if (config.head_dim < 2 || config.head_dim % 2 != 0 || config.head_dim > metal::kMaxHeadDim) {
    throw Error("metal: head_dim must be even and from 2 to " + std::to_string(metal::kMaxHeadDim) +
                ", got " + std::to_string(config.head_dim));
  }
  if (static_cast<int>(weights.layers.size()) != config.n_layers) {
    throw Error("metal: expected " + std::to_string(config.n_layers) + " layers, got " +
                std::to_string(weights.layers.size()));
  }

  const int64_t dim = config.hidden;
  const int64_t q_dim = int64_t{config.n_heads} * config.head_dim;
  const int64_t kv_dim = int64_t{config.n_kv_heads} * config.head_dim;
  const int64_t wide = config.intermediate;
  embedding = upload_matrix(weights.embed, weights.q_embed, weights.bf_embed, config.vocab, dim,
                            "model.embed_tokens.weight");
  final_norm = Upload(engine, weights.final_norm, dim, "model.norm.weight");
  layers.reserve(weights.layers.size());
  for (const LayerWeights& from : weights.layers) {
    Layer to;
    to.wq = upload_matrix(from.wq, from.q_wq, from.bf_wq, q_dim, dim, "q_proj.weight");
    to.wk = upload_matrix(from.wk, from.q_wk, from.bf_wk, kv_dim, dim, "k_proj.weight");
    to.wv = upload_matrix(from.wv, from.q_wv, from.bf_wv, kv_dim, dim, "v_proj.weight");
    to.wo = upload_matrix(from.wo, from.q_wo, from.bf_wo, dim, q_dim, "o_proj.weight");
    to.gate = upload_matrix(from.w_gate, from.q_gate, from.bf_gate, wide, dim, "gate_proj.weight");
    to.up = upload_matrix(from.w_up, from.q_up, from.bf_up, wide, dim, "up_proj.weight");
    to.down = upload_matrix(from.w_down, from.q_down, from.bf_down, dim, wide, "down_proj.weight");
    to.bq = Upload(engine, from.bq, q_dim, "q_proj.bias");
    to.bk = Upload(engine, from.bk, kv_dim, "k_proj.bias");
    to.bv = Upload(engine, from.bv, kv_dim, "v_proj.bias");
    to.attn_norm = Upload(engine, from.attn_norm, dim, "input_layernorm.weight");
    to.mlp_norm = Upload(engine, from.mlp_norm, dim, "post_attention_layernorm.weight");
    layers.push_back(std::move(to));
  }

  // The same table as the CPU's: angles in double, stored as f32.
  const int half = config.head_dim / 2;
  const int rows = std::min(max_seq, config.max_pos);
  std::vector<float> cos_table(static_cast<size_t>(rows) * static_cast<size_t>(half));
  std::vector<float> sin_table(cos_table.size());
  for (int pos = 0; pos < rows; ++pos) {
    for (int i = 0; i < half; ++i) {
      const double angle =
          pos * std::pow(config.rope_theta, -2.0 * static_cast<double>(i) / config.head_dim);
      const size_t at =
          static_cast<size_t>(pos) * static_cast<size_t>(half) + static_cast<size_t>(i);
      cos_table[at] = static_cast<float>(std::cos(angle));
      sin_table[at] = static_cast<float>(std::sin(angle));
    }
  }
  cos = engine.make_buffer(cos_table.data(), cos_table.size() * sizeof(float));
  sin = engine.make_buffer(sin_table.data(), sin_table.size() * sizeof(float));

  const auto floats = [&](int64_t count) {
    return engine.make_buffer(static_cast<size_t>(count) * sizeof(float));
  };
  cache_k = floats(config.n_layers * kv_dim * max_seq);
  cache_v = floats(config.n_layers * kv_dim * max_seq);
  const int64_t tokens = std::min(max_seq, kMaxTokens);
  x = floats(tokens * dim);
  xn = floats(tokens * dim);
  q = floats(tokens * q_dim);
  k = floats(tokens * kv_dim);
  v = floats(tokens * kv_dim);
  attn = floats(tokens * q_dim);
  hidden = floats(tokens * dim);
  gate = floats(tokens * wide);
  up = floats(tokens * wide);
  logits = floats(config.vocab);
}

Matrix MetalForward::Impl::upload_matrix(const std::vector<float>& f32, const Q8Matrix& q8,
                                         const BF16Matrix& bf16, int64_t rows, int64_t cols,
                                         const char* name) {
  Matrix matrix;
  matrix.type = type;
  matrix.rows = U32(rows);
  matrix.cols = U32(cols);
  const size_t count = static_cast<size_t>(rows * cols);
  bool fits = false;
  switch (type) {
    case WeightType::Q8:
      fits = q8.group == 0 && q8.q.size() == count && q8.scale.size() == static_cast<size_t>(rows);
      if (fits) {
        matrix.w = engine.make_buffer(q8.q.data(), count);
        matrix.scale = engine.make_buffer(q8.scale.data(), q8.scale.size() * sizeof(float));
      }
      break;
    case WeightType::Bf16:
      fits = bf16.w.size() == count;
      if (fits) {
        matrix.w = engine.make_buffer(bf16.w.data(), count * sizeof(uint16_t));
      }
      break;
    default:
      fits = f32.size() == count;
      if (fits) {
        matrix.w = engine.make_buffer(f32.data(), count * sizeof(float));
      }
  }
  if (!fits) {
    throw Error(std::string("metal: ") + name + " is not a " + std::to_string(rows) + "x" +
                std::to_string(cols) + " matrix in the format of the other weights");
  }
  return matrix;
}

void MetalForward::Impl::embed(int32_t token, float* out) const {
  const size_t dim = embedding.cols;
  const size_t start = static_cast<size_t>(token) * dim;
  const void* data = embedding.w->contents();
  if (type == WeightType::F32) {
    std::memcpy(out, static_cast<const float*>(data) + start, dim * sizeof(float));
  } else if (type == WeightType::Q8) {
    const int8_t* row = static_cast<const int8_t*>(data) + start;
    const float scale = static_cast<const float*>(embedding.scale->contents())[token];
    for (size_t i = 0; i < dim; ++i) {
      out[i] = static_cast<float>(row[i]) * scale;
    }
  } else {
    const uint16_t* row = static_cast<const uint16_t*>(data) + start;
    for (size_t i = 0; i < dim; ++i) {
      const uint32_t bits = static_cast<uint32_t>(row[i]) << 16;
      std::memcpy(out + i, &bits, sizeof(bits));
    }
  }
}

void MetalForward::Impl::run(std::span<const int32_t> tokens, int n_logits) {
  const uint32_t n = U32(static_cast<int64_t>(tokens.size()));
  const uint32_t dim = U32(config.hidden);
  const uint32_t head_dim = U32(config.head_dim);
  const uint32_t heads = U32(config.n_heads);
  const uint32_t kv_heads = U32(config.n_kv_heads);
  const uint32_t pos0 = U32(size);
  const size_t residual = size_t{n} * dim;
  const metal::NormParams norm = {dim, config.rms_eps};
  // Keys and values of one head follow each other in the cache.
  const uint32_t head_stride = U32(int64_t{max_seq} * config.head_dim);

  for (uint32_t i = 0; i < n; ++i) {
    embed(tokens[i], static_cast<float*>(x->contents()) + size_t{i} * dim);
  }

  Engine::Pass pass(engine);
  for (size_t l = 0; l < layers.size(); ++l) {
    const Layer& layer = layers[l];
    const size_t cache_at = l * kv_heads * head_stride;
    pass.rmsnorm(x.get(), layer.attn_norm.get(), xn.get(), n, norm);
    pass.matmul(layer.wq, xn.get(), 0, layer.bq.get(), q.get(), n);
    pass.independent();
    pass.matmul(layer.wk, xn.get(), 0, layer.bk.get(), k.get(), n);
    pass.independent();
    pass.matmul(layer.wv, xn.get(), 0, layer.bv.get(), v.get(), n);
    pass.rope(q.get(), q.get(), 0, cos.get(), sin.get(), n,
              {heads, head_dim, pos0, 1, head_dim, heads * head_dim});
    const size_t cache_offset = cache_at + size_t{pos0} * head_dim;
    pass.independent();
    pass.rope(k.get(), cache_k.get(), cache_offset, cos.get(), sin.get(), n,
              {kv_heads, head_dim, pos0, 1, head_stride, head_dim});
    pass.independent();
    pass.rope(v.get(), cache_v.get(), cache_offset, cos.get(), sin.get(), n,
              {kv_heads, head_dim, pos0, 0, head_stride, head_dim});
    pass.attention(q.get(), cache_k.get(), cache_v.get(), cache_at, attn.get(), n,
                   {heads, heads / kv_heads, head_dim, pos0, head_stride});
    pass.matmul(layer.wo, attn.get(), 0, nullptr, hidden.get(), n);
    pass.add(x.get(), hidden.get(), residual);

    pass.rmsnorm(x.get(), layer.mlp_norm.get(), xn.get(), n, norm);
    pass.matmul(layer.gate, xn.get(), 0, nullptr, gate.get(), n);
    pass.independent();
    pass.matmul(layer.up, xn.get(), 0, nullptr, up.get(), n);
    pass.silu_mul(gate.get(), up.get(), gate.get(), size_t{n} * U32(config.intermediate));
    pass.matmul(layer.down, gate.get(), 0, nullptr, hidden.get(), n);
    pass.add(x.get(), hidden.get(), residual);
  }
  if (n_logits > 0) {
    pass.rmsnorm(x.get(), final_norm.get(), xn.get(), n, norm);
    pass.matmul(embedding, xn.get(), size_t{n - U32(n_logits)} * dim, nullptr, logits.get(),
                U32(n_logits));
  }
  pass.finish();
  size += static_cast<int>(n);
}

MetalForward::MetalForward(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalForward::~MetalForward() = default;

std::unique_ptr<MetalForward> MetalForward::create(const Weights& weights, int max_seq) {
  Engine& engine = metal::require_engine();
  if (max_seq < 1) {
    throw Error("MetalForward: max_seq must be >= 1, got " + std::to_string(max_seq));
  }
  return std::unique_ptr<MetalForward>(
      new MetalForward(std::make_unique<Impl>(engine, weights, max_seq)));
}

void MetalForward::forward(std::span<const int32_t> tokens, int pos0, std::span<float> logits,
                           bool all_logits) {
  Impl& impl = *impl_;
  const int64_t n = static_cast<int64_t>(tokens.size());
  const int64_t vocab = impl.config.vocab;
  if (n < 1) {
    throw Error("MetalForward::forward: n must be >= 1, got 0");
  }
  if (pos0 != impl.size) {
    throw Error("MetalForward::forward: pos0 must be the cache size " + std::to_string(impl.size) +
                ", got " + std::to_string(pos0));
  }
  const int limit = std::min(impl.max_seq, impl.config.max_pos);
  if (pos0 + n > limit) {
    throw Error("MetalForward::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(pos0 + n) + ") exceed " + std::to_string(limit));
  }
  const int64_t needed = all_logits ? n * vocab : vocab;
  if (static_cast<int64_t>(logits.size()) < needed) {
    throw Error("MetalForward::forward: logits buffer has " + std::to_string(logits.size()) +
                " elements, expected at least " + std::to_string(needed));
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= vocab) {
      throw Error("MetalForward::forward: token id " + std::to_string(token) +
                  " outside [0, vocab)");
    }
  }

  const size_t row = static_cast<size_t>(vocab) * sizeof(float);
  if (all_logits) {
    const size_t rows = static_cast<size_t>(std::min<int64_t>(n, kMaxTokens));
    if (impl.logits->length() < rows * row) {
      impl.logits = impl.engine.make_buffer(rows * row);
    }
  }
  try {
    for (int64_t done = 0; done < n; done += kMaxTokens) {
      const int64_t count = std::min<int64_t>(n - done, kMaxTokens);
      const bool last = done + count == n;
      const int wanted = all_logits ? static_cast<int>(count) : (last ? 1 : 0);
      impl.run(tokens.subspan(static_cast<size_t>(done), static_cast<size_t>(count)), wanted);
      if (wanted > 0) {
        std::memcpy(logits.data() + (all_logits ? done * vocab : 0), impl.logits->contents(),
                    static_cast<size_t>(wanted) * row);
      }
    }
  } catch (...) {
    impl.size = pos0;
    throw;
  }
}

void MetalForward::truncate(int n) {
  if (n < 0 || n > impl_->size) {
    throw Error("MetalForward::truncate: n must be in [0, " + std::to_string(impl_->size) +
                "], got " + std::to_string(n));
  }
  impl_->size = n;
}

int MetalForward::size() const { return impl_->size; }

}  // namespace uinfer
