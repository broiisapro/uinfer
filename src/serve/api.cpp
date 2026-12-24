#include "api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <utility>

#include <nlohmann/json.hpp>

namespace uinfer::serving {
namespace {

using nlohmann::json;

constexpr size_t kMaxStops = 4;
constexpr size_t kMaxStopBytes = 1024;

// Encoding takes time quadratic in the length of a run the tokenizer cannot
// split, such as 100,000 letters without a space, and it cannot be interrupted.
// This many byte pairs take one to two seconds.
constexpr uint64_t kMaxEncodeCost = uint64_t{16 * 1024} * (16 * 1024);

// Fields that do not change the text of an answer, so they can be ignored.
constexpr std::array<std::string_view, 11> kIgnored = {
    "model",
    "user",
    "metadata",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "parallel_tool_calls",  // Without tools there is nothing to call.
    "prediction",           // Only a hint that makes an answer faster.
    "stream_options",       // Read together with "stream".
};

[[noreturn]] void Bad(std::string message, std::string param, std::string code = "invalid_value") {
  throw ApiError(400, "invalid_request_error", std::move(message), std::move(param),
                 std::move(code));
}

[[noreturn]] void WrongType(const std::string& param, std::string_view expected) {
  Bad("'" + param + "' must be " + std::string(expected), param, "invalid_type");
}

// A field that is absent or null has its default.
const json* Find(const json& object, const char* name) {
  const auto found = object.find(name);
  return found == object.end() || found->is_null() ? nullptr : &*found;
}

bool Contains(std::span<const std::string_view> names, std::string_view name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

bool BoolField(const json& object, const char* name, const std::string& param) {
  const json* value = Find(object, name);
  if (value == nullptr) {
    return false;
  }
  if (!value->is_boolean()) {
    WrongType(param, "a boolean");
  }
  return value->get<bool>();
}

float NumberField(const json& object, const char* name, double fallback) {
  const json* value = Find(object, name);
  if (value == nullptr) {
    return static_cast<float>(fallback);
  }
  if (!value->is_number()) {
    WrongType(name, "a number");
  }
  return static_cast<float>(value->get<double>());
}

std::optional<int> CountField(const json& object, const char* name) {
  const json* value = Find(object, name);
  if (value == nullptr) {
    return std::nullopt;
  }
  if (!value->is_number_integer()) {
    WrongType(name, "an integer");
  }
  // A number that does not fit is far more than any model has room for; the
  // length check answers it.
  constexpr int kLargest = std::numeric_limits<int>::max();
  if (value->is_number_unsigned()) {
    const uint64_t count = value->get<uint64_t>();
    if (count > 0) {
      return count > static_cast<uint64_t>(kLargest) ? kLargest : static_cast<int>(count);
    }
  }
  Bad(std::string("'") + name + "' must be at least 1", name);
}

std::vector<ChatMessage> ParseMessages(const json& root) {
  const json* messages = Find(root, "messages");
  if (messages == nullptr) {
    Bad("'messages' is required", "messages", "missing_required_parameter");
  }
  if (!messages->is_array()) {
    WrongType("messages", "an array");
  }
  if (messages->empty()) {
    Bad("'messages' must hold at least one message", "messages");
  }
  std::vector<ChatMessage> parsed;
  for (size_t index = 0; index < messages->size(); ++index) {
    const json& message = (*messages)[index];
    const std::string param = "messages[" + std::to_string(index) + "]";
    if (!message.is_object()) {
      WrongType(param, "an object");
    }
    const json* role = Find(message, "role");
    if (role == nullptr || !role->is_string()) {
      WrongType(param + ".role", "a string");
    }
    const std::string& name = role->get_ref<const std::string&>();
    if (name != "system" && name != "user" && name != "assistant") {
      Bad("'" + param + ".role' must be system, user or assistant", param + ".role");
    }
    const json* content = Find(message, "content");
    if (content == nullptr || !content->is_string()) {
      WrongType(param + ".content", "a string");
    }
    // Clients send an answer back as they got it, with fields that are null or
    // empty. Anything else, such as a name or a tool call, would be lost.
    for (const auto& [key, value] : message.items()) {
      if (key != "role" && key != "content" && !value.is_null() &&
          !(value.is_array() && value.empty())) {
        Bad("'" + param + "." + key + "' is not supported", param + "." + key,
            "unsupported_parameter");
      }
    }
    parsed.push_back({name, content->get<std::string>()});
  }
  return parsed;
}

std::vector<std::string> ParseStop(const json& root) {
  const json* stop = Find(root, "stop");
  if (stop == nullptr) {
    return {};
  }
  std::vector<std::string> stops;
  if (stop->is_string()) {
    stops.push_back(stop->get<std::string>());
  } else if (stop->is_array()) {
    for (const json& entry : *stop) {
      if (!entry.is_string()) {
        WrongType("stop", "a string or an array of strings");
      }
      stops.push_back(entry.get<std::string>());
    }
  } else {
    WrongType("stop", "a string or an array of strings");
  }
  if (stops.size() > kMaxStops) {
    Bad("'stop' takes at most " + std::to_string(kMaxStops) + " texts", "stop");
  }
  for (const std::string& text : stops) {
    if (text.empty() || text.size() > kMaxStopBytes) {
      Bad("every text in 'stop' must have 1 to " + std::to_string(kMaxStopBytes) + " bytes",
          "stop");
    }
  }
  return stops;
}

bool IsZero(const json& value) { return value.is_number() && value.get<double>() == 0.0; }

// Fields that change the answer and are not implemented. Clients often send them
// with the value that means "off", which is fine.
bool IsOff(std::string_view name, const json& value) {
  if (value.is_null()) {
    return true;
  }
  if (name == "n") {
    return value.is_number_integer() && value == 1;
  }
  if (name == "frequency_penalty" || name == "presence_penalty" || name == "top_logprobs") {
    return IsZero(value);
  }
  if (name == "logprobs") {
    return value.is_boolean() && !value.get<bool>();
  }
  if (name == "logit_bias") {
    return value.is_object() && value.empty();
  }
  if (name == "tools" || name == "functions") {
    return value.is_array() && value.empty();
  }
  if (name == "tool_choice" || name == "function_call") {
    return value == "none" || value == "auto";
  }
  if (name == "response_format") {
    return value == json{{"type", "text"}};
  }
  if (name == "modalities") {
    return value == json::array({"text"});
  }
  return false;
}

// 'x' for a letter, 's' for white space, 'p' for punctuation, 0 for a byte that
// ends every run (a digit is always a word of its own), and '?' for a byte of a
// longer character, which can be any of them.
char ByteClass(char byte) {
  const auto value = static_cast<unsigned char>(byte);
  if (value >= 0x80) {
    return '?';
  }
  if (value >= '0' && value <= '9') {
    return 0;
  }
  if ((value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z')) {
    return 'x';
  }
  return value == ' ' || (value >= '\t' && value <= '\r') ? 's' : 'p';
}

// The sum of the squared lengths of the runs the tokenizer may have to handle in
// one piece.
uint64_t EncodeCost(std::string_view text) {
  uint64_t cost = 0;
  uint64_t run = 0;
  char current = '?';
  for (const char byte : text) {
    const char kind = ByteClass(byte);
    if (kind == 0 || (kind != current && kind != '?' && current != '?')) {
      cost += run * run;
      run = 0;
    }
    if (kind == 0) {
      current = '?';
      continue;
    }
    if (kind != '?') {
      current = kind;
    }
    ++run;
  }
  return cost + run * run;
}

// Text that is not valid UTF-8 can only come from the model's folder name.
std::string Dump(const json& document) {
  return document.dump(-1, ' ', false, json::error_handler_t::replace);
}

json UsageJson(const Usage& usage) {
  return {{"prompt_tokens", usage.prompt_tokens},
          {"completion_tokens", usage.completion_tokens},
          {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};
}

json HeaderJson(const ReplyHeader& header, const char* object) {
  return {
      {"id", header.id}, {"object", object}, {"created", header.created}, {"model", header.model}};
}

std::string FormatChunk(const ReplyHeader& header, json delta, json finish_reason,
                        bool include_usage) {
  json chunk = HeaderJson(header, "chat.completion.chunk");
  json choice;
  choice["index"] = 0;
  choice["delta"] = std::move(delta);
  choice["logprobs"] = nullptr;
  choice["finish_reason"] = std::move(finish_reason);
  chunk["choices"] = json::array({std::move(choice)});
  if (include_usage) {
    chunk["usage"] = nullptr;
  }
  return Dump(chunk);
}

}  // namespace

ApiError::ApiError(int http_status, std::string type_name, std::string message,
                   std::optional<std::string> parameter, std::optional<std::string> error_code)
    : Error(std::move(message)),
      status(http_status),
      type(std::move(type_name)),
      param(std::move(parameter)),
      code(std::move(error_code)) {}

ChatRequest ParseChatRequest(std::string_view body) {
  json root;
  try {
    root = json::parse(body);
  } catch (const json::exception&) {
    throw ApiError(400, "invalid_request_error", "the request body is not valid JSON");
  }
  if (!root.is_object()) {
    throw ApiError(400, "invalid_request_error", "the request body must be a JSON object");
  }

  ChatRequest request;
  request.messages = ParseMessages(root);
  if (const json* model = Find(root, "model"); model != nullptr && !model->is_string()) {
    WrongType("model", "a string");
  }

  // Both names mean the same limit; max_tokens is the older one.
  request.max_tokens = CountField(root, "max_completion_tokens");
  if (const std::optional<int> older = CountField(root, "max_tokens")) {
    if (request.max_tokens.has_value() && *request.max_tokens != *older) {
      Bad("'max_tokens' and 'max_completion_tokens' must not differ", "max_tokens");
    }
    request.max_tokens = older;
  }

  request.temperature = NumberField(root, "temperature", 1.0);
  if (!(request.temperature >= 0.0f && request.temperature <= 2.0f)) {
    Bad("'temperature' must be between 0 and 2", "temperature");
  }
  request.top_p = NumberField(root, "top_p", 1.0);
  if (!(request.top_p > 0.0f && request.top_p <= 1.0f)) {
    Bad("'top_p' must be greater than 0 and at most 1", "top_p");
  }
  if (const json* seed = Find(root, "seed")) {
    if (!seed->is_number_integer()) {
      WrongType("seed", "an integer");
    }
    // A negative seed is as good as any other: it keeps its 64 bits.
    request.seed = seed->is_number_unsigned() ? seed->get<uint64_t>()
                                              : static_cast<uint64_t>(seed->get<int64_t>());
  }
  request.stop = ParseStop(root);

  request.stream = BoolField(root, "stream", "stream");
  if (const json* options = Find(root, "stream_options")) {
    if (!options->is_object()) {
      WrongType("stream_options", "an object");
    }
    if (!request.stream) {
      Bad("'stream_options' needs 'stream' to be true", "stream_options");
    }
    request.include_usage = BoolField(*options, "include_usage", "stream_options.include_usage");
  }

  constexpr std::array<std::string_view, 8> kRead = {
      "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed",
      "stop",     "stream"};
  for (const auto& [name, value] : root.items()) {
    if (!Contains(kRead, name) && !Contains(kIgnored, name) && !IsOff(name, value)) {
      Bad("this server does not support '" + name + "' with this value", name,
          "unsupported_parameter");
    }
  }
  return request;
}

GenRequest MakeGenRequest(const ChatRequest& request, const Tokenizer& tokenizer,
                          const std::vector<int32_t>& stop_ids, int max_positions) {
  const std::string prompt = BuildChatPrompt(request.messages);
  if (EncodeCost(prompt) > kMaxEncodeCost) {
    Bad("the messages hold too many letters or signs in a row without a break", "messages");
  }
  GenRequest result;
  result.prompt = tokenizer.encode(prompt);
  // The last token of an answer is never fed back, so it needs no position.
  const int64_t room = int64_t{max_positions} - static_cast<int64_t>(result.prompt.size()) + 1;
  if (room < 1 || request.max_tokens.value_or(1) > room) {
    std::string message = "the longest sequence of this server is " +
                          std::to_string(max_positions) + " tokens, but the messages have " +
                          std::to_string(result.prompt.size());
    if (request.max_tokens.has_value()) {
      message += " and the answer may have " + std::to_string(*request.max_tokens);
    }
    Bad(std::move(message), "messages", "context_length_exceeded");
  }
  result.max_new_tokens = request.max_tokens.value_or(static_cast<int>(room));
  result.sampler.temperature = request.temperature;
  result.sampler.top_p = request.top_p;
  if (request.seed.has_value()) {
    result.sampler.seed = *request.seed;
  } else {
    std::random_device random;
    result.sampler.seed = (uint64_t{random()} << 32) | random();
  }
  result.stop_ids = stop_ids;
  return result;
}

std::vector<int32_t> ChatStopIds(const Tokenizer& tokenizer) {
  std::vector<int32_t> stop_ids;
  for (const std::string_view spelling : {"<|im_end|>", "<|endoftext|>"}) {
    if (const std::optional<int32_t> id = tokenizer.special_id(spelling)) {
      stop_ids.push_back(*id);
    }
  }
  if (stop_ids.empty()) {
    throw Error("tokenizer has neither <|im_end|> nor <|endoftext|>");
  }
  return stop_ids;
}

ReplyHeader MakeReplyHeader(std::string model) {
  constexpr std::string_view kDigits = "0123456789abcdef";
  std::random_device random;
  std::string id = "chatcmpl-";
  for (int word = 0; word < 4; ++word) {
    uint32_t bits = random();
    for (int digit = 0; digit < 8; ++digit) {
      id += kDigits[bits & 15];
      bits >>= 4;
    }
  }
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return {std::move(id), std::chrono::duration_cast<std::chrono::seconds>(now).count(),
          std::move(model)};
}

std::string FormatCompletion(const ReplyHeader& header, std::string_view text,
                             std::string_view finish_reason, const Usage& usage) {
  json document = HeaderJson(header, "chat.completion");
  json choice;
  choice["index"] = 0;
  choice["message"] = {{"role", "assistant"}, {"content", text}, {"refusal", nullptr}};
  choice["logprobs"] = nullptr;
  choice["finish_reason"] = finish_reason;
  document["choices"] = json::array({std::move(choice)});
  document["usage"] = UsageJson(usage);
  return Dump(document);
}

std::string FormatRoleChunk(const ReplyHeader& header, bool include_usage) {
  return FormatChunk(header, {{"role", "assistant"}, {"content", ""}}, nullptr, include_usage);
}

std::string FormatTextChunk(const ReplyHeader& header, std::string_view text, bool include_usage) {
  json delta;
  delta["content"] = text;
  return FormatChunk(header, std::move(delta), nullptr, include_usage);
}

std::string FormatFinishChunk(const ReplyHeader& header, std::string_view finish_reason,
                              bool include_usage) {
  return FormatChunk(header, json::object(), finish_reason, include_usage);
}

std::string FormatUsageChunk(const ReplyHeader& header, const Usage& usage) {
  json chunk = HeaderJson(header, "chat.completion.chunk");
  chunk["choices"] = json::array();
  chunk["usage"] = UsageJson(usage);
  return Dump(chunk);
}

std::string FormatModels(std::string_view model, int64_t created) {
  json entry;
  entry["id"] = model;
  entry["object"] = "model";
  entry["created"] = created;
  entry["owned_by"] = "uinfer";
  json document;
  document["object"] = "list";
  document["data"] = json::array({std::move(entry)});
  return Dump(document);
}

std::string FormatError(const ApiError& error) {
  json body;
  body["message"] = error.what();
  body["type"] = error.type;
  body["param"] = error.param.has_value() ? json(*error.param) : json(nullptr);
  body["code"] = error.code.has_value() ? json(*error.code) : json(nullptr);
  json document;
  document["error"] = std::move(body);
  return Dump(document);
}

std::string ServerSentEvent(std::string_view data) {
  std::string event = "data: ";
  event += data;
  event += "\n\n";
  return event;
}

}  // namespace uinfer::serving
