#include "../../src/serve/api.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "support.h"

namespace {

using nlohmann::json;
using uinfer::serving::ApiError;
using uinfer::serving::ChatRequest;
using uinfer::serving::ParseChatRequest;

constexpr int kEndOfText = 509;
constexpr int kMessageEnd = 511;

// A valid body with some fields replaced or added.
std::string Body(const json& fields = json::object()) {
  json body = {{"model", "any"}, {"messages", {{{"role", "user"}, {"content", "Hi"}}}}};
  body.update(fields);
  return body.dump();
}

std::optional<ApiError> ParseError(const std::string& body) {
  try {
    ParseChatRequest(body);
  } catch (const ApiError& error) {
    return error;
  }
  return std::nullopt;
}

ChatRequest UserSays(std::string text) {
  ChatRequest request;
  request.messages = {{"user", std::move(text)}};
  return request;
}

}  // namespace

TEST(ServeApi, DefaultsAreThoseOfTheOpenAIApi) {
  const ChatRequest request = ParseChatRequest(Body());
  ASSERT_EQ(request.messages.size(), 1u);
  EXPECT_EQ(request.messages[0].role, "user");
  EXPECT_EQ(request.messages[0].content, "Hi");
  EXPECT_FALSE(request.max_tokens.has_value());
  EXPECT_EQ(request.temperature, 1.0f);
  EXPECT_EQ(request.top_p, 1.0f);
  EXPECT_FALSE(request.seed.has_value());
  EXPECT_TRUE(request.stop.empty());
  EXPECT_FALSE(request.stream);
  EXPECT_FALSE(request.include_usage);
}

TEST(ServeApi, ReadsEveryField) {
  const ChatRequest request = ParseChatRequest(Body({
      {"messages",
       {{{"role", "system"}, {"content", "S"}},
        {{"role", "user"}, {"content", "\u00e9"}},
        {{"role", "assistant"}, {"content", ""}, {"refusal", nullptr}, {"tool_calls", nullptr}},
        {{"role", "user"}, {"content", "B"}}}},
      {"max_tokens", 7},
      {"temperature", 0},
      {"top_p", 0.5},
      {"seed", 18446744073709551615u},
      {"stop", {"a", "bc"}},
      {"stream", true},
      {"stream_options", {{"include_usage", true}}},
  }));
  ASSERT_EQ(request.messages.size(), 4u);
  EXPECT_EQ(request.messages[0].role, "system");
  EXPECT_EQ(request.messages[1].content, "\u00e9");
  EXPECT_EQ(request.messages[2].content, "");
  EXPECT_EQ(request.max_tokens, 7);
  EXPECT_EQ(request.temperature, 0.0f);
  EXPECT_EQ(request.top_p, 0.5f);
  EXPECT_EQ(request.seed, UINT64_MAX);
  EXPECT_EQ(request.stop, (std::vector<std::string>{"a", "bc"}));
  EXPECT_TRUE(request.stream);
  EXPECT_TRUE(request.include_usage);

  EXPECT_EQ(ParseChatRequest(Body({{"max_completion_tokens", 9}})).max_tokens, 9);
  EXPECT_EQ(ParseChatRequest(Body({{"max_completion_tokens", 9}, {"max_tokens", 9}})).max_tokens,
            9);
  EXPECT_EQ(ParseChatRequest(Body({{"seed", -1}})).seed, UINT64_MAX);
  EXPECT_EQ(ParseChatRequest(Body({{"stop", "x"}})).stop, std::vector<std::string>{"x"});
}

TEST(ServeApi, FieldsThatAreOffOrChangeNothingAreAccepted) {
  const std::vector<json> harmless = {
      {{"n", 1}},
      {{"frequency_penalty", 0}, {"presence_penalty", 0.0}},
      {{"logprobs", false}, {"top_logprobs", 0}},
      {{"logit_bias", json::object()}},
      {{"tools", json::array()}, {"tool_choice", "none"}},
      {{"response_format", {{"type", "text"}}}},
      {{"modalities", {"text"}}},
      {{"user", "me"}, {"metadata", {{"a", "b"}}}, {"store", false}},
      {{"temperature", nullptr}, {"stop", nullptr}, {"max_tokens", nullptr}, {"stream", nullptr}},
      {{"something_new", nullptr}},
  };
  for (const json& fields : harmless) {
    EXPECT_FALSE(ParseError(Body(fields)).has_value()) << fields;
  }
}

TEST(ServeApi, BadRequestsNameTheField) {
  const std::vector<std::pair<json, std::string>> bad = {
      {{{"messages", nullptr}}, "messages"},
      {{{"messages", json::array()}}, "messages"},
      {{{"messages", "Hi"}}, "messages"},
      {{{"messages", {"Hi"}}}, "messages[0]"},
      {{{"messages", {{{"content", "Hi"}}}}}, "messages[0].role"},
      {{{"messages", {{{"role", "tool"}, {"content", "Hi"}}}}}, "messages[0].role"},
      {{{"messages", {{{"role", "user"}}}}}, "messages[0].content"},
      {{{"messages", {{{"role", "user"}, {"content", {{{"type", "text"}, {"text", "Hi"}}}}}}}},
       "messages[0].content"},
      {{{"messages", {{{"role", "user"}, {"content", "Hi"}, {"name", "Al"}}}}}, "messages[0].name"},
      {{{"model", 1}}, "model"},
      {{{"max_tokens", 0}}, "max_tokens"},
      {{{"max_tokens", -3}}, "max_tokens"},
      {{{"max_tokens", 1.5}}, "max_tokens"},
      {{{"max_tokens", "5"}}, "max_tokens"},
      {{{"max_completion_tokens", true}}, "max_completion_tokens"},
      {{{"max_tokens", 1}, {"max_completion_tokens", 2}}, "max_tokens"},
      {{{"temperature", -0.1}}, "temperature"},
      {{{"temperature", 2.1}}, "temperature"},
      {{{"temperature", "hot"}}, "temperature"},
      {{{"top_p", 0}}, "top_p"},
      {{{"top_p", 1.1}}, "top_p"},
      {{{"seed", 1.5}}, "seed"},
      {{{"stop", 5}}, "stop"},
      {{{"stop", ""}}, "stop"},
      {{{"stop", {"a", 5}}}, "stop"},
      {{{"stop", {"a", "b", "c", "d", "e"}}}, "stop"},
      {{{"stream", 1}}, "stream"},
      {{{"stream", true}, {"stream_options", true}}, "stream_options"},
      {{{"stream_options", {{"include_usage", true}}}}, "stream_options"},
      {{{"stream", true}, {"stream_options", {{"include_usage", 1}}}},
       "stream_options.include_usage"},
      {{{"n", 2}}, "n"},
      {{{"frequency_penalty", 0.5}}, "frequency_penalty"},
      {{{"presence_penalty", 0.5}}, "presence_penalty"},
      {{{"logprobs", true}}, "logprobs"},
      {{{"logit_bias", {{"50", 1}}}}, "logit_bias"},
      {{{"tools", {{{"type", "function"}}}}}, "tools"},
      {{{"response_format", {{"type", "json_object"}}}}, "response_format"},
      {{{"top_k", 5}}, "top_k"},
  };
  for (const auto& [fields, param] : bad) {
    const std::optional<ApiError> error = ParseError(Body(fields));
    ASSERT_TRUE(error.has_value()) << fields;
    EXPECT_EQ(error->status, 400) << fields;
    EXPECT_EQ(error->type, "invalid_request_error") << fields;
    EXPECT_EQ(error->param, param) << fields;
    EXPECT_STRNE(error->what(), "") << fields;
  }
  for (const std::string body : {"", "{", "[]", "null", "{\"messages\": \"\xff\"}", "1e999"}) {
    const std::optional<ApiError> error = ParseError(body);
    ASSERT_TRUE(error.has_value()) << body;
    EXPECT_EQ(error->status, 400) << body;
    EXPECT_FALSE(error->param.has_value()) << body;
  }
}

TEST(ServeApi, ThePromptIsTheOneOfUinferChat) {
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  const std::vector<int32_t> stop_ids = uinfer::serving::ChatStopIds(tokenizer);
  EXPECT_EQ(stop_ids, (std::vector<int32_t>{kMessageEnd, kEndOfText}));
  ChatRequest chat = UserSays("the other one");
  chat.max_tokens = 5;
  chat.temperature = 0.25f;
  chat.top_p = 0.5f;
  chat.seed = 42;
  const uinfer::GenRequest request =
      uinfer::serving::MakeGenRequest(chat, tokenizer, stop_ids, 512);
  EXPECT_EQ(tokenizer.decode(request.prompt), uinfer::BuildChatPrompt(chat.messages));
  EXPECT_EQ(request.prompt, tokenizer.encode(uinfer::BuildChatPrompt(chat.messages)));
  EXPECT_EQ(request.max_new_tokens, 5);
  EXPECT_EQ(request.sampler.temperature, 0.25f);
  EXPECT_EQ(request.sampler.top_p, 0.5f);
  EXPECT_EQ(request.sampler.seed, 42u);
  EXPECT_EQ(request.stop_ids, stop_ids);

  // Without a seed, two requests are not the same.
  chat.seed.reset();
  EXPECT_NE(uinfer::serving::MakeGenRequest(chat, tokenizer, stop_ids, 512).sampler.seed,
            uinfer::serving::MakeGenRequest(chat, tokenizer, stop_ids, 512).sampler.seed);
}

TEST(ServeApi, TheLongestSequenceIsALimitAndTheDefault) {
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  ChatRequest chat = UserSays("the");
  const auto make = [&](int max_positions) {
    return uinfer::serving::MakeGenRequest(chat, tokenizer, {kMessageEnd}, max_positions);
  };
  const int prompt = static_cast<int>(make(512).prompt.size());
  EXPECT_EQ(make(prompt + 9).max_new_tokens, 10);
  EXPECT_EQ(make(prompt).max_new_tokens, 1);
  chat.max_tokens = 10;
  EXPECT_EQ(make(prompt + 9).max_new_tokens, 10);
  EXPECT_THROW(make(prompt + 8), ApiError);
  chat.max_tokens = INT32_MAX;
  EXPECT_THROW(make(prompt + 9), ApiError);
  chat.max_tokens.reset();
  try {
    make(prompt - 1);
    ADD_FAILURE() << "a prompt without room was accepted";
  } catch (const ApiError& error) {
    EXPECT_EQ(error.status, 400);
    EXPECT_EQ(error.code, "context_length_exceeded");
  }
}

TEST(ServeApi, LongTextWithoutABreakCountsOnlyByItsLength) {
  // Encoding cannot be interrupted, so the longest message has to be quick too.
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  const std::string letters(1'000'000, 'x');
  const auto start = std::chrono::steady_clock::now();
  EXPECT_GT(uinfer::serving::MakeGenRequest(UserSays(letters), tokenizer, {kMessageEnd}, 2'000'000)
                .prompt.size(),
            100'000u);
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(60));
  try {
    uinfer::serving::MakeGenRequest(UserSays(letters), tokenizer, {kMessageEnd}, 512);
    ADD_FAILURE() << "a prompt without room was accepted";
  } catch (const ApiError& error) {
    EXPECT_EQ(error.code, "context_length_exceeded");
  }
}

TEST(ServeApi, Responses) {
  const uinfer::serving::ReplyHeader header = {"chatcmpl-1", 1234, "tiny"};
  EXPECT_EQ(json::parse(uinfer::serving::FormatCompletion(header, "a\"\n\u00e9", "length", {5, 7})),
            json::parse(R"({"id": "chatcmpl-1", "object": "chat.completion", "created": 1234,
        "model": "tiny",
        "choices": [{"index": 0, "logprobs": null, "finish_reason": "length",
                     "message": {"role": "assistant", "content": "a\"\n\u00e9", "refusal": null}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}})"));

  const auto chunk = [](const std::string& delta, const std::string& finish) {
    return json::parse(R"({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1234,
      "model": "tiny", "choices": [{"index": 0, "logprobs": null, "delta": )" +
                       delta + R"(, "finish_reason": )" + finish + "}]}");
  };
  EXPECT_EQ(json::parse(uinfer::serving::FormatRoleChunk(header, false)),
            chunk(R"({"role": "assistant", "content": ""})", "null"));
  EXPECT_EQ(json::parse(uinfer::serving::FormatTextChunk(header, "x", false)),
            chunk(R"({"content": "x"})", "null"));
  EXPECT_EQ(json::parse(uinfer::serving::FormatFinishChunk(header, "stop", false)),
            chunk("{}", R"("stop")"));
  json with_usage = chunk(R"({"content": "x"})", "null");
  with_usage["usage"] = nullptr;
  EXPECT_EQ(json::parse(uinfer::serving::FormatTextChunk(header, "x", true)), with_usage);
  const json usage = json::parse(uinfer::serving::FormatUsageChunk(header, {5, 7}));
  EXPECT_EQ(usage.at("choices"), json::array());
  EXPECT_EQ(usage.at("usage").at("total_tokens"), 12);

  EXPECT_EQ(json::parse(uinfer::serving::FormatModels("tiny", 5)),
            json::parse(R"({"object": "list", "data": [
              {"id": "tiny", "object": "model", "created": 5, "owned_by": "uinfer"}]})"));
  EXPECT_EQ(json::parse(uinfer::serving::FormatError(ApiError(400, "t", "m", "p"))),
            json::parse(R"({"error": {"message": "m", "type": "t", "param": "p", "code": null}})"));

  // A line break inside an event would end it.
  const std::string event =
      uinfer::serving::ServerSentEvent(uinfer::serving::FormatTextChunk(header, "a\nb", false));
  EXPECT_TRUE(event.starts_with("data: {"));
  EXPECT_EQ(event.find('\n'), event.size() - 2);

  // A folder name does not have to be valid UTF-8.
  EXPECT_TRUE(json::accept(uinfer::serving::FormatModels("\xff", 5)));
  EXPECT_NE(uinfer::serving::MakeReplyHeader("m").id, uinfer::serving::MakeReplyHeader("m").id);
}
