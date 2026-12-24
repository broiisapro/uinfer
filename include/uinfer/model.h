#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "uinfer/config.h"
#include "uinfer/kernels.h"
#include "uinfer/kv_cache.h"
#include "uinfer/paged_kv.h"
#include "uinfer/quant.h"
#include "uinfer/safetensors.h"
#include "uinfer/threadpool.h"

namespace uinfer {

/// Options for Qwen2Model::load / from_weights.
struct LoadOptions {
  /// Kernel backend; Auto resolves through resolve_auto().
  Backend backend = Backend::Auto;

  /// How the linear layers and the embedding are stored and multiplied. Norm
  /// weights, biases, norms, attention and the KV cache are f32 in every
  /// format.
  ///
  /// | Value    | Storage                  | Kernels                      |
  /// |----------|--------------------------|------------------------------|
  /// | F32      | f32                      | gemv_f32, gemm_f32           |
  /// | Int8     | Q8Matrix, group 0        | gemv_q8, gemm_q8             |
  /// | Int8Dot  | Q8Matrix, group 0        | gemv_q8_dot, gemm_q8_dot     |
  /// | Int8G32  | Q8Matrix, group 32       | gemv_q8g, gemm_q8g           |
  /// | Int8G64  | Q8Matrix, group 64       | gemv_q8g, gemm_q8g           |
  /// | Int8G128 | Q8Matrix, group 128      | gemv_q8g, gemm_q8g           |
  /// | Bf16     | BF16Matrix               | gemv_bf16, gemm_bf16         |
  /// | Int4     | Q4Matrix                 | gemv_q4, gemm_q4             |
  /// | Int4Rtn  | Q4Matrix, group 128      | gemv_q4, gemm_q4             |
  ///
  /// Int8Dot is the only format that also quantizes activations (to int8, once
  /// per vector, with quantize_act_q8). Int4 holds codes chosen by GPTQ and
  /// loads only from a `.uinfer` file, because they cannot be computed from the
  /// weights alone; Int4Rtn rounds to the nearest code at load time with
  /// quantize_rows_q4_rtn.
  ///
  /// The embedding of Int4 and Int4Rtn may be int8 instead (Q8Matrix, group 0).
  /// It is then looked up and multiplied as in Int8, with gemv_q8 and gemm_q8 on
  /// f32 activations, so the backend needs those kernels too. A `.uinfer` file
  /// says which of the two it holds; Int4Rtn loaded from safetensors always
  /// quantizes the embedding to int8, with quantize_rows_q8.
  enum class Quant { F32, Int8, Int8Dot, Int8G32, Int8G64, Int8G128, Bf16, Int4, Int4Rtn };
  Quant quant = Quant::F32;
  /// Worker threads; 0 means ThreadPool::default_threads().
  int threads = 0;
  /// Extra worker threads for efficiency cores; 0 means none.
  int efficiency_threads = 0;
  /// How the kernels' work is handed to the threads; never changes any result.
  Schedule schedule = Schedule::Static;
  /// KV cache capacity in positions (context window), >= 1.
  int max_seq = 2048;
  /// Loads the Qwen2 decoder that a larger checkpoint keeps under other names.
  /// Empty (the default) means the standard names, and nothing else changes.
  ///
  /// Otherwise the prefix takes the place of the leading "model.": the standard
  /// tensor `model.X` is read from `<tensor_prefix>X`. For example, with
  /// "model.language_model." the tensor `model.layers.0.input_layernorm.weight`
  /// is read from `model.language_model.layers.0.input_layernorm.weight`. Then:
  ///  - tensors that do not start with the prefix are ignored, not refused; an
  ///    unexpected tensor under the prefix is still an Error;
  ///  - the number of layers is the number of consecutive `layers.{i}.` under
  ///    the prefix, counted from 0, and replaces the one in config.json;
  ///  - when config.json has a "decoder_config" object, the architecture is read
  ///    from that object instead of the top level;
  ///  - a missing `norm.weight` means that there is no final RMSNorm;
  ///  - there is no output layer: `embed_tokens.weight` is loaded as the
  ///    embedding whatever tie_word_embeddings says, forward_hidden() and
  ///    forward_embeddings() work, and every call that returns logits throws.
  std::string tensor_prefix;
};

/// Canonical name of a weight format, as the command line and `.uinfer` files
/// spell it: "f32", "int8", "int8-dot", "int8-g32", "int8-g64", "int8-g128",
/// "bf16", "int4", "int4-rtn". Returns a static string (never nullptr);
/// "unknown" for a value outside the enumerators.
inline const char* quant_name(LoadOptions::Quant quant) {
  switch (quant) {
    case LoadOptions::Quant::F32:
      return "f32";
    case LoadOptions::Quant::Int8:
      return "int8";
    case LoadOptions::Quant::Int8Dot:
      return "int8-dot";
    case LoadOptions::Quant::Int8G32:
      return "int8-g32";
    case LoadOptions::Quant::Int8G64:
      return "int8-g64";
    case LoadOptions::Quant::Int8G128:
      return "int8-g128";
    case LoadOptions::Quant::Bf16:
      return "bf16";
    case LoadOptions::Quant::Int4:
      return "int4";
    case LoadOptions::Quant::Int4Rtn:
      return "int4-rtn";
  }
  return "unknown";
}

/// The inverse of quant_name(). Case-sensitive, exact names only; returns
/// std::nullopt for anything else.
inline std::optional<LoadOptions::Quant> parse_quant(std::string_view name) {
  using Quant = LoadOptions::Quant;
  for (const Quant quant : {Quant::F32, Quant::Int8, Quant::Int8Dot, Quant::Int8G32, Quant::Int8G64,
                            Quant::Int8G128, Quant::Bf16, Quant::Int4, Quant::Int4Rtn}) {
    if (name == quant_name(quant)) {
      return quant;
    }
  }
  return std::nullopt;
}

/// One transformer layer's weights, all row-major with the HF `[out, in]`
/// orientation. Each linear layer is stored exactly once, in the member that
/// matches Weights::quant; its other members stay empty.
///
/// Shapes (h = hidden, i = intermediate, nh = n_heads, nkv = n_kv_heads,
/// hd = head_dim):
///   attn_norm, mlp_norm: [h];
///   wq: [nh*hd, h], wk: [nkv*hd, h], wv: [nkv*hd, h], wo: [h, nh*hd];
///   w_gate, w_up: [i, h], w_down: [h, i];
///   bq: [nh*hd], bk: [nkv*hd], bv: [nkv*hd] (always f32; o_proj has no
///   bias). Biases are added to the projections before RoPE.
///   The q_* (int8, per row or grouped), q4_* (int4) and bf_* (bf16) matrices
///   mirror wq/wk/wv/wo/w_gate/w_up/w_down with the same shapes. Norm weights
///   and biases always stay f32.
struct LayerWeights {
  std::vector<float> attn_norm, mlp_norm;
  std::vector<float> wq, wk, wv, wo, w_gate, w_up, w_down;
  std::vector<float> bq, bk, bv;
  Q8Matrix q_wq, q_wk, q_wv, q_wo, q_gate, q_up, q_down;
  Q4Matrix q4_wq, q4_wk, q4_wv, q4_wo, q4_gate, q4_up, q4_down;
  BF16Matrix bf_wq, bf_wk, bf_wv, bf_wo, bf_gate, bf_up, bf_down;
};

/// All weights of one Qwen2 model plus its config.
///
/// Embedding / LM head: a row-major `[vocab, hidden]` matrix in exactly one of
/// `embed` (f32), `q_embed` (int8), `q4_embed` (int4) and `bf_embed` (bf16). It
/// is stored like the linears, except that int4 linears may come with either
/// `q4_embed` or `q_embed`. The LM head reuses it. A model with a separate
/// output matrix (`config.tied_embeddings` false) would need two matrices, but
/// there is room for one, so Qwen2Model throws Error for such a model.
/// The embedding lookup copies (f32) or converts to f32 (the others) exactly
/// one row.
///
/// `quant` names the format; LoadOptions::Quant lists which members it fills.
/// `is_q8` is true when the linears and the embedding are in the `q_*` members
/// (every int8 format); it stays false for int4 linears, also with `q_embed`.
/// `final_norm` is the last RMSNorm weight `[hidden]`, always f32; empty means
/// that the model has no final norm.
///
/// `has_output_layer` is false for a decoder loaded with
/// LoadOptions::tensor_prefix. The embedding members then hold the input
/// embedding, and the model gives hidden states but no logits.
struct Weights {
  ModelConfig config;
  std::vector<float> embed;
  Q8Matrix q_embed;
  Q4Matrix q4_embed;
  BF16Matrix bf_embed;
  std::vector<float> final_norm;
  std::vector<LayerWeights> layers;
  bool is_q8 = false;
  LoadOptions::Quant quant = LoadOptions::Quant::F32;
  bool has_output_layer = true;

  /// Maps the HF tensor names of a Qwen2 checkpoint into this struct:
  /// `model.embed_tokens.weight`, `model.layers.{i}.input_layernorm.weight`,
  /// `self_attn.{q,k,v,o}_proj.weight`, `self_attn.{q,k,v}_proj.bias`,
  /// `post_attention_layernorm.weight`, `mlp.{gate,up,down}_proj.weight`,
  /// `model.norm.weight`, and (when embeddings are untied) `lm_head.weight`.
  /// Every linear is read at its f32 value (BF16 inputs are widened exactly);
  /// any missing or unexpected tensor fails with an Error listing the names.
  /// When `quantize_q8` is true every matrix is read, converted and quantized
  /// in blocks of rows, so no whole tensor is ever held in f32 and peak memory
  /// stays near the size of the int8 weights, and the result has
  /// `is_q8 == true`; otherwise everything stays f32.
  static Weights from_safetensors(const SafetensorsFile& file, const ModelConfig& config,
                                  bool quantize_q8);

  /// Quantizes the in-memory f32 linears (wq/wk/wv/wo/w_gate/w_up/w_down) and
  /// the embedding to q8 with quantize_rows_q8, then frees the f32 buffers
  /// and sets `is_q8`. No-op if already q8. Used by tests and the loader's
  /// int8 path.
  void quantize_q8();
};

/// One sequence's part of a Qwen2Model::forward_batch call.
struct BatchItem {
  /// The token to run.
  int32_t token = 0;
  /// Its position; must equal `table->size`.
  int pos = 0;
  /// The sequence's blocks (not null). Every item has its own table.
  BlockTable* table = nullptr;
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
  /// `options.quant` needs a kernel the backend does not have (for example
  /// int8 on accelerate), when `options.quant` is Int4 and `dir` holds
  /// safetensors weights, or when options are out of range.
  static std::unique_ptr<Qwen2Model> load(const std::filesystem::path& dir,
                                          const LoadOptions& options);

  /// Builds a model from already-loaded weights (the tests' path). Same
  /// validation and backend rules as load().
  static std::unique_ptr<Qwen2Model> from_weights(Weights weights, const LoadOptions& options);

  /// The model's architecture parameters.
  const ModelConfig& config() const;

  /// The most positions one sequence can have on this model: `config().max_pos`,
  /// and on the metal backend at most LoadOptions::max_seq, because the keys and
  /// values on the device are allocated once for that many.
  int max_positions() const;

  /// The kernel table selected at construction (never nullptr).
  const KernelTable& kernels() const;

  /// The worker pool used by kernels (never nullptr; size >= 1).
  ThreadPool& pool();

  /// Runs the forward pass over `tokens[0..n-1]` (n >= 1) at positions
  /// `[pos0, pos0 + n)` (0-based; pos0 >= 0, pos0 + n <= cache.max_seq(); on
  /// the metal backend also <= max_positions()).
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
  /// Afterwards `cache.size()` is `pos0 + n`. A `pos0` below the old size goes
  /// back to that position: what followed it is dropped.
  ///
  /// Throws Error on invalid `tokens` size, out-of-range positions, or a
  /// short `logits` buffer. These are checked before anything is computed, and
  /// the cache stays as it was.
  void forward(std::span<const int32_t> tokens, int pos0, KVCache& cache, std::span<float> logits,
               bool all_logits = false);

  /// forward() without the output layer: `hidden` receives the row-major
  /// `[n, config().hidden]` states of all n tokens after the last RMSNorm, or
  /// after the last layer when the model has no final norm. Positions, cache and
  /// errors are those of forward(); `hidden` must hold n * config().hidden
  /// floats.
  void forward_hidden(std::span<const int32_t> tokens, int pos0, KVCache& cache,
                      std::span<float> hidden);

  /// forward_hidden() on input vectors instead of token ids: `embeddings` is
  /// row-major `[n, config().hidden]` and takes the place of the embedding
  /// lookup, so passing the embedding rows of some tokens gives the same bits as
  /// forward_hidden() on those tokens. For decoders that continue from another
  /// model's hidden states. Throws Error when `embeddings` is empty or its size
  /// is not a multiple of config().hidden. `embeddings` and `hidden` may be the
  /// same memory.
  void forward_embeddings(std::span<const float> embeddings, int pos0, KVCache& cache,
                          std::span<float> hidden);

  /// forward() with the keys and values in blocks of a shared pool: the same
  /// computation and the same `logits`, bit for bit on `ref` and within the
  /// kernel tolerance on other backends.
  ///
  /// `pos0` must equal `table.size`. To go back to an earlier position, free the
  /// blocks that are no longer needed, drop them from the table and lower its
  /// size first. The blocks for the new positions are taken
  /// from `pool` and appended to `table`, whose size grows by n. The pool must
  /// have this model's layers, KV heads and head_dim, and `pos0 + n` must not
  /// exceed config().max_pos.
  ///
  /// Throws Error like forward(), and when the pool has too few free blocks. After
  /// an Error the table is unchanged and every block taken by this call is free
  /// again.
  void forward_paged(std::span<const int32_t> tokens, int pos0, PagedKVPool& pool,
                     BlockTable& table, std::span<float> logits, bool all_logits = false);

  /// Runs one token of each of B sequences (B = items.size() >= 1) in one pass
  /// that reads every weight matrix once.
  ///
  /// `logits` is row-major `[B, vocab]`; row b belongs to `items[b]`. Each table
  /// grows by one position, taking a block from `pool` when it needs one. Row b
  /// is what forward_paged() would give for `items[b]` alone: bit for bit on
  /// `ref`, within the kernel tolerance on other backends, because they may use
  /// a different kernel for one row than for several.
  ///
  /// Throws Error when two items share a table, a `pos` is not its table's size,
  /// a token is out of range, `logits` is too short, or the pool has too few
  /// free blocks for all items together. After an Error no table has changed and
  /// every block taken by this call is free again.
  void forward_batch(std::span<const BatchItem> items, PagedKVPool& pool, std::span<float> logits);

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
