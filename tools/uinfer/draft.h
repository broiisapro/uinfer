#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/speculative.h>

#include "../../src/runtime/generate_internal.h"
#include "cli.h"

namespace uinfer::cli {

/// The draft model of speculative decoding.
struct DraftOptions {
  /// Like the target's options, but with the draft's weights and format.
  ModelOptions model;
  /// Tokens proposed per round.
  int k = 4;
};

/// Parses --draft/--draft-quant/--spec-k; nothing without --draft. Throws
/// UsageError when one of the other two is given without it.
std::optional<DraftOptions> ParseDraftOptions(const CommandLine& command_line,
                                              const ModelOptions& target);

/// Generate() with a draft model; both caches must be empty. `decode_seconds`
/// is all the time after the first token, choosing tokens included, whereas
/// Generate() counts only the forward passes.
GenerateResult GenerateWithDraft(Qwen2Model& target, Qwen2Model& draft, KVCache& target_cache,
                                 KVCache& draft_cache, std::span<const int32_t> prompt,
                                 const GenerateOptions& options, int k, SpecStats& stats,
                                 const std::function<void(int32_t)>& on_token = {});

/// accepted / proposed, or 0 when nothing was proposed.
double AcceptanceRate(const SpecStats& stats);

}  // namespace uinfer::cli
