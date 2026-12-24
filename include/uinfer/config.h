#pragma once

#include <filesystem>

namespace uinfer {

/// Architecture parameters of a Qwen2-style decoder, read from config.json.
///
/// Units and meaning (all derived from the HF config at load time):
///  - `hidden`        hidden_size, the residual stream width.
///  - `intermediate`  intermediate_size, the SwiGLU MLP width.
///  - `n_layers`      num_hidden_layers.
///  - `n_heads`       num_attention_heads (query heads).
///  - `n_kv_heads`    num_key_value_heads (grouped-query attention).
///  - `head_dim`      head_dim = hidden / n_heads; must divide exactly.
///  - `vocab`         vocab_size.
///  - `max_pos`       max_position_embeddings (largest supported RoPE
///                    position; positions are 0-based).
///  - `rms_eps`       rms_norm_eps, applied inside the square root:
///                    y_i = x_i / sqrt(mean(x^2) + eps) * w_i.
///  - `rope_theta`    RoPE base; inv_freq_i = rope_theta^(-2i/head_dim),
///                    computed in double precision.
///  - `tied_embeddings` tie_word_embeddings; when true the LM head reuses the
///                    embedding matrix and no lm_head.weight is required.
///                    Qwen2Model runs only models where it is true.
///
/// A default-constructed ModelConfig is all zeros / false and does not
/// describe a usable model; only from_json() (or a loader) produces a valid
/// one.
struct ModelConfig {
  int hidden = 0;
  int intermediate = 0;
  int n_layers = 0;
  int n_heads = 0;
  int n_kv_heads = 0;
  int head_dim = 0;
  int vocab = 0;
  int max_pos = 0;
  float rms_eps = 0;
  double rope_theta = 0;
  bool tied_embeddings = false;

  /// Query heads per KV head. Query head `h` reads KV head
  /// `h / n_kv_groups()`. Requires n_kv_heads > 0 (guaranteed by from_json).
  int n_kv_groups() const { return n_heads / n_kv_heads; }

  /// Parses a Hugging Face `config.json`.
  ///
  /// Required keys: hidden_size, intermediate_size, num_hidden_layers,
  /// num_attention_heads, num_key_value_heads, rms_norm_eps, rope_theta,
  /// vocab_size, tie_word_embeddings, max_position_embeddings. `head_dim` is
  /// derived as hidden_size / num_attention_heads and rejected unless it
  /// divides exactly. `use_sliding_window: true` and `use_mrope: true` are
  /// rejected with a clear message (Phase 1 supports neither).
  ///
  /// Throws Error on: unreadable/malformed JSON, a missing required key (the
  /// key name is in the message), a non-positive value, or a rejected flag.
  static ModelConfig from_json(const std::filesystem::path& path);
};

}  // namespace uinfer
