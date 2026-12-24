#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "uinfer/model.h"
#include "uinfer/paged_kv.h"

namespace uinfer::detail {

/// Forward-pass state owned by Qwen2Model: the validated weights, the kernel
/// table chosen at construction, the worker pool and the RoPE tables. It is
/// defined in qwen2.cpp and is opaque here.
///
/// Tests use BuildForwardState + RunForward directly so they can capture the
/// residual stream (the model's public forward() does not expose it); the
/// production forward() path is the same code.
struct ForwardState;

/// Builds a validated state: checks weight shapes and option ranges, resolves
/// the backend through kernels_for(), creates a pool of `options.threads`
/// workers (0 means ThreadPool::default_threads()) and the RoPE tables for
/// `config.max_pos`.
std::shared_ptr<ForwardState> BuildForwardState(Weights weights, const LoadOptions& options);

/// Checks everything about a forward call that does not depend on where the keys
/// and values are stored. Throws Error before anything is written.
void ValidateForwardCall(const ModelConfig& config, std::span<const int32_t> tokens, int pos0,
                         int max_seq, const ModelConfig& cache_config, size_t logits_size,
                         bool all_logits);

/// The part of ValidateForwardCall that concerns the `n` positions from `pos0`.
void ValidatePositions(const ModelConfig& config, int n, int pos0, int max_seq,
                       const ModelConfig& cache_config);

/// Runs the forward pass described by FR-1.8 over `tokens[0..n-1]` at
/// positions [pos0, pos0+n). When `hidden_states` is not null it is resized
/// and filled with `[n_layers + 1][n][hidden]` in the Hugging Face
/// hidden_states layout: the embedding output, the residual stream after each
/// layer except the last, and the post-final-norm hidden state (the last
/// entry, matching the tiny fixture's golden_hidden.npy and its
/// tie_last_hidden_states behaviour).
void RunForward(ForwardState& state, std::span<const int32_t> tokens, int pos0, KVCache& cache,
                std::span<float> logits, bool all_logits, std::vector<float>* hidden_states);

/// The pass without the output layer; `hidden` receives `[n, hidden]`. The first
/// form looks the tokens up, the second takes their place with given vectors.
void RunForwardHidden(ForwardState& state, std::span<const int32_t> tokens, int pos0,
                      KVCache& cache, std::span<float> hidden);
void RunForwardEmbeddings(ForwardState& state, std::span<const float> embeddings, int pos0,
                          KVCache& cache, std::span<float> hidden);

/// The same pass with the keys and values in blocks of `pool` listed in `table`.
/// `pos0` must equal `table.size`. On any error the table and the pool are left
/// as they were.
void RunForwardPaged(ForwardState& state, std::span<const int32_t> tokens, int pos0,
                     PagedKVPool& pool, BlockTable& table, std::span<float> logits,
                     bool all_logits);

/// One token of each sequence in `items` in one pass; row b of `logits` belongs
/// to `items[b]`. On any error no table and no block has changed.
void RunForwardBatch(ForwardState& state, std::span<const BatchItem> items, PagedKVPool& pool,
                     std::span<float> logits);

/// Accessors for the state's config, kernel table and pool (the same values
/// Qwen2Model exposes publicly).
const ModelConfig& ForwardStateConfig(const ForwardState& state);
const KernelTable& ForwardStateKernels(const ForwardState& state);
ThreadPool& ForwardStatePool(ForwardState& state);

}  // namespace uinfer::detail
