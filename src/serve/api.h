#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/scheduler.h>
#include <uinfer/tokenizer.h>

#include "../runtime/chat_internal.h"

// JSON in and out of the OpenAI-compatible endpoints. Nothing here knows about
// sockets or threads.
namespace uinfer::serving {

/// A request that is answered with an HTTP error status. what() is the message
/// the client sees.
struct ApiError : Error {
  ApiError(int http_status, std::string type_name, std::string message,
           std::optional<std::string> parameter = std::nullopt,
           std::optional<std::string> error_code = std::nullopt);

  int status;
  std::string type;
  /// The request field at fault, if there is one.
  std::optional<std::string> param;
  std::optional<std::string> code;
};

/// The parts of a chat completion request that decide the answer. The defaults
/// are those of the OpenAI API.
struct ChatRequest {
  std::vector<ChatMessage> messages;
  /// Absent: as many tokens as the longest allowed sequence has room for.
  std::optional<int> max_tokens;
  float temperature = 1.0f;
  float top_p = 1.0f;
  /// Absent: a random one, so that two equal requests may differ.
  std::optional<uint64_t> seed;
  /// Up to four texts that end the answer and are not part of it.
  std::vector<std::string> stop;
  bool stream = false;
  /// Send one more chunk with the token counts at the end of a stream.
  bool include_usage = false;
};

/// Parses a request body. Throws ApiError (400) for malformed JSON, wrong types,
/// values outside their range, and every option that would change the answer
/// but is not supported.
ChatRequest ParseChatRequest(std::string_view body);

/// Turns a chat request into a scheduler request, with the prompt `uinfer chat`
/// builds. Throws ApiError (400) when prompt and answer together need more than
/// `max_positions` positions.
GenRequest MakeGenRequest(const ChatRequest& request, const Tokenizer& tokenizer,
                          const std::vector<int32_t>& stop_ids, int max_positions);

/// The tokens that end an answer of `uinfer chat`. Throws Error when the
/// tokenizer has none of them.
std::vector<int32_t> ChatStopIds(const Tokenizer& tokenizer);

struct Usage {
  int prompt_tokens = 0;
  /// Every generated token, including a stop token.
  int completion_tokens = 0;
};

/// The fields every part of one answer shares.
struct ReplyHeader {
  std::string id;
  int64_t created = 0;
  std::string model;
};

/// A header with a new random id and the current time.
ReplyHeader MakeReplyHeader(std::string model);

std::string FormatCompletion(const ReplyHeader& header, std::string_view text,
                             std::string_view finish_reason, const Usage& usage);

/// The chunks of a stream, in the order they are sent. With `include_usage`,
/// every chunk before the usage chunk carries `"usage": null`, as the API
/// promises.
std::string FormatRoleChunk(const ReplyHeader& header, bool include_usage);
std::string FormatTextChunk(const ReplyHeader& header, std::string_view text, bool include_usage);
std::string FormatFinishChunk(const ReplyHeader& header, std::string_view finish_reason,
                              bool include_usage);
std::string FormatUsageChunk(const ReplyHeader& header, const Usage& usage);

std::string FormatModels(std::string_view model, int64_t created);
std::string FormatError(const ApiError& error);

/// One server-sent event. `data` must not contain a line break.
std::string ServerSentEvent(std::string_view data);

}  // namespace uinfer::serving
