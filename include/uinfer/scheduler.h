#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "uinfer/model.h"
#include "uinfer/paged_kv.h"
#include "uinfer/sampler.h"

namespace uinfer {

/// One generation request.
struct GenRequest {
  /// Prompt token ids, at least one.
  std::vector<int32_t> prompt;
  /// Maximum number of tokens to generate, >= 1.
  int max_new_tokens = 1;
  /// Sampling parameters. The request has its own random stream, seeded with
  /// `sampler.seed`.
  SamplerConfig sampler;
  /// Generation ends when one of these is sampled.
  std::vector<int32_t> stop_ids;
};

/// Runs many requests on one model with continuous batching: requests join and
/// leave the batch between steps.
///
/// Each request's tokens are the ones it would get if it ran alone with the
/// same model and sampler settings. That holds bit for bit on `ref`; other
/// backends may differ where two logits are closer than their kernel tolerance.
///
/// Memory: a request that generates G tokens from a prompt of P tokens stores at
/// most P + G - 1 positions, because the last token is never fed back.
/// submit() reserves the blocks for that worst case, so an accepted request
/// always finishes. All of its blocks are back in the pool when it is finished
/// or cancelled.
///
/// Not thread-safe: a server calls every member under one lock or from one
/// thread. The model and the pool must outlive the scheduler, and nothing else
/// may allocate from the pool meanwhile.
class Scheduler {
 public:
  /// `max_batch` (>= 1) is the largest number of sequences in one step. Throws
  /// Error when it is below 1, when the pool's layers, KV heads or head_dim are
  /// not the model's, or when a block of the pool is already in use.
  Scheduler(Qwen2Model& model, PagedKVPool& pool, int max_batch);

  /// Frees the blocks of every unfinished request.
  ~Scheduler();

  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  /// Accepts a request and returns its id (unique for this scheduler, never
  /// reused), or std::nullopt when the blocks it may need are reserved by other
  /// requests at the moment; a server answers 503 then. Accepted requests wait
  /// in the order they came until the batch has room. No model work happens
  /// here.
  ///
  /// Throws Error when the request can never run: an empty prompt, a token id
  /// outside the vocabulary, max_new_tokens < 1, more than `config().max_pos`
  /// positions, or more blocks than the pool has in total.
  std::optional<uint64_t> submit(GenRequest request);

  /// Fills free places in the batch with waiting requests, runs their prompts,
  /// and decodes one token for every sequence that was already in the batch.
  /// Every sequence in the batch gets exactly one new token. The tokens of
  /// sequences that were already in the batch go to on_token before any new
  /// prompt runs. Returns the number of tokens produced; 0 only when idle().
  ///
  /// When the model or an allocation fails, the exception comes out of step()
  /// and the scheduler stays usable: no token is lost, repeated or changed by
  /// it, calling step() again goes on where this one stopped, and every request
  /// can still be cancelled.
  int step();

  /// True when no accepted request is waiting or running.
  bool idle() const;

  /// True when the request has generated its last token or was cancelled. Throws
  /// Error for an id that was never given out or whose output was taken.
  bool finished(uint64_t id) const;

  /// Returns the generated ids of a finished request, in order and including the
  /// stop token if one was sampled, and forgets the request. Throws Error when
  /// it is not finished or the id is unknown.
  std::vector<int32_t> take_output(uint64_t id);

  /// Ends a waiting or running request now and frees its blocks. It is finished
  /// afterwards, with the tokens generated so far as its output. No effect on a
  /// finished request; Error for an unknown id. Not to be called from the
  /// on_token callback.
  void cancel(uint64_t id);

  /// Sets the function step() calls, on its own thread, for every generated
  /// token except a stop token, in order within each request. It replaces the
  /// previous one; an empty function turns the calls off. The callback must not
  /// call the scheduler.
  ///
  /// When it throws, that token counts as delivered. The other calls of the step
  /// are still made, and step() throws the first exception at its end.
  void on_token(std::function<void(uint64_t id, int32_t token)> callback);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace uinfer
