#include "chat_internal.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <uinfer/error.h>

namespace uinfer {
namespace {

constexpr std::string_view kDefaultSystem =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

bool IsSupportedRole(std::string_view role) {
  return role == "system" || role == "user" || role == "assistant";
}

void AppendMessage(std::string& prompt, const ChatMessage& message) {
  if (!IsSupportedRole(message.role)) {
    throw Error("BuildChatPrompt: unsupported role '" + message.role + "'");
  }
  prompt += "<|im_start|>";
  prompt += message.role;
  prompt += "\n";
  prompt += message.content;
  prompt += "<|im_end|>\n";
}

}  // namespace

std::string BuildChatPrompt(std::span<const ChatMessage> messages, bool add_generation_prompt) {
  std::string prompt;
  const bool first_is_system = !messages.empty() && messages.front().role == "system";
  if (first_is_system) {
    AppendMessage(prompt, messages.front());
  } else {
    AppendMessage(prompt, {"system", std::string(kDefaultSystem)});
  }
  for (size_t index = first_is_system ? 1 : 0; index < messages.size(); ++index) {
    AppendMessage(prompt, messages[index]);
  }
  if (add_generation_prompt) {
    prompt += "<|im_start|>assistant\n";
  }
  return prompt;
}

std::string BuildChatTurnPrompt(std::string_view user_message) {
  std::string prompt = "<|im_start|>user\n";
  prompt += user_message;
  prompt += "<|im_end|>\n<|im_start|>assistant\n";
  return prompt;
}

ChatTurnResult RunChatTurn(Qwen2Model& model, KVCache& cache, std::span<const int32_t> new_ids,
                           std::span<const int32_t> closing_ids, const GenerateOptions& options,
                           const std::function<void(int32_t)>& on_token) {
  ChatTurnResult turn;
  turn.prefill_tokens = static_cast<int>(new_ids.size());
  turn.generation = Generate(model, cache, new_ids, options, on_token);

  const bool last_is_stop = !turn.generation.ids.empty() &&
                            std::find(options.stop_ids.begin(), options.stop_ids.end(),
                                      turn.generation.ids.back()) != options.stop_ids.end();
  std::vector<int32_t> tail;
  if (!turn.generation.ids.empty() && !last_is_stop) {
    // The decode loop feeds the previous token, so an answer that hit the
    // token limit still owns its last token: put it into the cache before the
    // closing sequence.
    tail.push_back(turn.generation.ids.back());
  }
  tail.insert(tail.end(), closing_ids.begin(), closing_ids.end());
  if (!tail.empty()) {
    std::vector<float> logits(static_cast<size_t>(model.config().vocab));
    model.forward(tail, cache.size(), cache, logits, false);
  }
  return turn;
}

}  // namespace uinfer
