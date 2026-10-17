#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "uinfer/config.h"
#include "uinfer/kernels.h"
#include "uinfer/kv_cache.h"
#include "uinfer/quant.h"
#include "uinfer/safetensors.h"
#include "uinfer/threadpool.h"

namespace uinfer {

/// One transformer layer's weights, all row-major with the HF `[out, in]`
/// orientation (an empty vector means "stored as q8_* instead").
///
/// Shapes (h = hidden, i = intermediate, nh = n_heads, nkv = n_kv_heads,
/// hd = head_dim):
///   attn_norm, mlp_norm: [h];
///   wq: [nh*hd, h], wk: [nkv*hd, h], wv: [nkv*hd, h], wo: [h, nh*hd];
///   w_gate, w_up: [i, h], w_down: [h, i];
///   bq: [nh*hd], bk: [nkv*hd], bv: [nkv*hd] (always f32; o_proj has no
///   bias). Biases are added to the projections before RoPE.
///   The q8_* matrices mirror wq/wk/wv/wo/w_gate/w_up/w_down and are filled
///   when the model was loaded with int8 weights, in which case the matching
///   f32 vectors are empty. Norm weights and biases always stay f32.
struct LayerWeights {
  std::vector<float> attn_norm, mlp_norm;
  std::vector<float> wq, wk, wv, wo, w_gate, w_up, w_down;
  std::vector<float> bq, bk, bv;
  Q8Matrix q_wq, q_wk, q_wv, q_wo, q_gate, q_up, q_down;
};

/// All weights of one Qwen2 model plus its config.
///
/// Embedding / LM head: `embed` holds the row-major `[vocab, hidden]` matrix
/// (empty when int8); when `config.tied_embeddings` is true the LM head reuses
/// it, otherwise the loader maps the separate lm_head tensor into it. The
/// embedding lookup copies (f32) or dequantizes (int8) exactly one row.
///
/// `is_q8` is true once the linears and the embedding are stored as q8
/// (f32 linears and `embed` empty). `final_norm` is the last RMSNorm weight
/// `[hidden]`, always f32.
struct Weights {
  ModelConfig config;
  std::vector<float> embed;
  Q8Matrix q_embed;
  std::vector<float> final_norm;
  std::vector<LayerWeights> layers;
  bool is_q8 = false;

  /// Maps the HF tensor names of a Qwen2 checkpoint into this struct:
  /// `model.embed_tokens.weight`, `model.layers.{i}.input_layernorm.weight`,
  /// `self_attn.{q,k,v,o}_proj.weight`, `self_attn.{q,k,v}_proj.bias`,
  /// `post_attention_layernorm.weight`, `mlp.{gate,up,down}_proj.weight`,
  /// `model.norm.weight`, and (when embeddings are untied) `lm_head.weight`.
  /// Every linear is read at its f32 value (BF16 inputs are widened exactly);
  /// any missing or unexpected tensor fails with an Error listing the names.
  /// When `quantize_q8` is true the int8 path converts and quantizes one
  /// tensor at a time (peak memory stays near one f32 tensor) and returns
  /// `is_q8 == true`; otherwise everything stays f32.
  static Weights from_safetensors(const SafetensorsFile& file, const ModelConfig& config,
                                  bool quantize_q8);

  /// Quantizes the in-memory f32 linears (wq/wk/wv/wo/w_gate/w_up/w_down) and
  /// the embedding to q8 with quantize_rows_q8, then frees the f32 buffers
  /// and sets `is_q8`. No-op if already q8. Used by tests and the loader's
  /// int8 path.
  void quantize_q8();
};

/// Options for Qwen2Model::load / from_weights.
struct LoadOptions {
  /// Kernel backend; Auto resolves through resolve_auto().
  Backend backend = Backend::Auto;
  /// Weight storage/compute format. Int8 is weight-only quantization
  /// (activations, norms and the KV cache stay f32).
  enum class Quant { F32, Int8 };
  Quant quant = Quant::F32;
  /// Worker threads; 0 means ThreadPool::default_threads().
  int threads = 0;
  /// KV cache capacity in positions (context window), >= 1.
  int max_seq = 2048;
};

/// A ready-to-run Qwen2 model: weights, kernel table, and a worker pool.
///
/// Construction is thread-safe and the resulting object is immutable except
/// for calls to forward(); forward() is not safe to call concurrently with
/// itself on one instance (it mutates the supplied KVCache), but different
/// model instances are independent.
class Qwen2Model {
 public:
  /// Loads a model directory: reads `config.json`, opens `model.safetensors`,
  /// converts weights according to `options.quant`, and selects the kernel
  /// table. Throws Error when a file is missing or malformed, when the
  /// selected backend is unavailable (kernels_for returns nullptr), when
  /// `--quant int8` is combined with a backend that has no q8 path
  /// (accelerate), or when options are out of range.
  static std::unique_ptr<Qwen2Model> load(const std::filesystem::path& dir,
                                          const LoadOptions& options);

  /// Builds a model from already-loaded weights (the tests' path). Same
  /// validation and backend rules as load().
  static std::unique_ptr<Qwen2Model> from_weights(Weights weights, const LoadOptions& options);

  /// The model's architecture parameters.
  const ModelConfig& config() const;

  /// The kernel table selected at construction (never nullptr).
  const KernelTable& kernels() const;

  /// The worker pool used by kernels (never nullptr; size >= 1).
  ThreadPool& pool();

  /// Runs the forward pass over `tokens[0..n-1]` (n >= 1) at positions
  /// `[pos0, pos0 + n)` (0-based; pos0 >= 0, pos0 + n <= cache.max_seq()).
  ///
  /// For every layer: keys and values are written into `cache` at position
  /// `pos0 + i` before attention reads them, attention is causal over
  /// `[0, pos0 + i]`, GQA maps query head h to KV head
  /// `h / config.n_kv_groups()`, and RoPE uses the non-interleaved
  /// rotate_half convention at the token's own position.
  ///
  /// `logits` must hold `vocab` floats when `all_logits == false` (the last
  /// token's logits) or `n * vocab` floats when true (one row per input
  /// token, in token order). Values are pre-softmax f32 (the LM head output
  /// after the final RMSNorm); a sampler applies temperature/top-p itself.
  ///
  /// The cache grows by n positions (cache.set_size(cache.size() + n)).
  /// Throws Error on invalid `tokens` size, out-of-range positions, or a
  /// short `logits` buffer.
  void forward(std::span<const int32_t> tokens, int pos0, KVCache& cache, std::span<float> logits,
               bool all_logits = false);

  ~Qwen2Model();

  Qwen2Model(const Qwen2Model&) = delete;
  Qwen2Model& operator=(const Qwen2Model&) = delete;

 private:
  /// Holds the weights, kernel table, thread pool and RoPE tables; defined in
  /// the implementation file.
  struct Impl;
  explicit Qwen2Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace uinfer
