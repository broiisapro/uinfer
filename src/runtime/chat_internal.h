#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#include "generate_internal.h"

namespace uinfer {

/// One ChatML message.
struct ChatMessage {
  std::string role;
  std::string content;
};

/// Builds the Qwen2.5 ChatML prompt in C++ (no Jinja). The default system
/// message is inserted when the first message does not carry one; a first
/// system message is rendered once, followed by every message in order, and
/// `add_generation_prompt` appends "<|im_start|>assistant\n".
std::string BuildChatPrompt(std::span<const ChatMessage> messages,
                            bool add_generation_prompt = true);

/// Prompt continuation for a user turn in an existing conversation: the user
/// message plus the assistant generation prefix, without system or history.
std::string BuildChatTurnPrompt(std::string_view user_message);

/// Result of one chat turn.
struct ChatTurnResult {
  GenerateResult generation;
  /// Tokens prefilled for this turn (the new ones only when the KV cache is
  /// reused across turns).
  int prefill_tokens = 0;
};

/// Prefills `new_ids` at the current KV cache boundary, generates an answer,
/// then completes the cache for the next turn. The decode loop feeds the
/// previous token, so the last generated token is not in the cache yet: when it
/// is not a stop id (the answer hit the token limit) it is fed first, then
/// `closing_ids`. A stop token that is the first closing id (for example
/// `<|im_end|>`) is fed once, as part of the closing sequence.
ChatTurnResult RunChatTurn(Qwen2Model& model, KVCache& cache, std::span<const int32_t> new_ids,
                           std::span<const int32_t> closing_ids, const GenerateOptions& options,
                           const std::function<void(int32_t)>& on_token = {});

}  // namespace uinfer
