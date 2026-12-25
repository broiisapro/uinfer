#include "../../src/serve/chat_server.h"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <uinfer/error.h>

#include "support.h"

namespace {

using nlohmann::json;
using uinfer::serving::ChatServer;
using uinfer::serving::Engine;
using uinfer::test::Answer;
using uinfer::test::AnswerAlone;

constexpr const char* kChat = "/v1/chat/completions";

// Waits for something another thread does. The limit only ends a test that has
// failed already.
bool WaitUntil(const std::function<bool()>& condition) {
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!condition()) {
    if (std::chrono::steady_clock::now() > limit) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

struct TestServer {
  uinfer::Tokenizer tokenizer;
  std::unique_ptr<uinfer::Qwen2Model> model = uinfer::test::TinyModel();
  std::unique_ptr<ChatServer> server;

  explicit TestServer(uinfer::ServeOptions options = {},
                      std::function<void(const Engine&)> before_step = {}, int text_tokens = 509,
                      std::chrono::milliseconds request_timeout = std::chrono::seconds(30),
                      bool started = true)
      : tokenizer(uinfer::test::TinyTokenizer(text_tokens)) {
    options.port = 0;
    server = std::make_unique<ChatServer>(options, *model, tokenizer, "tiny",
                                          std::move(before_step), request_timeout);
    if (!server->bind()) {
      throw std::runtime_error("cannot bind a free port");
    }
    if (started) {
      server->start();
    }
  }

  const Engine& engine() const { return server->engine(); }
  bool all_blocks_free() const { return engine().free_blocks() == engine().total_blocks(); }

  httplib::Client client() const {
    httplib::Client result("127.0.0.1", server->port());
    result.set_read_timeout(std::chrono::seconds(120));
    return result;
  }
};

json ChatBody(const std::string& message, int max_tokens, bool stream = false) {
  json body = {{"messages", {{{"role", "user"}, {"content", message}}}},
               {"max_tokens", max_tokens},
               {"temperature", 0},
               {"stream", stream}};
  if (stream) {
    body["stream_options"] = {{"include_usage", true}};
  }
  return body;
}

struct Reply {
  int status = 0;
  json body;  // Whole answers and errors.
  std::string text;
  std::string finish_reason;
  int completion_tokens = 0;
  int prompt_tokens = 0;
  std::vector<json> chunks;  // Streams, without the last "[DONE]".
  bool done = false;
};

void ReadUsage(const json& usage, Reply& reply) {
  reply.prompt_tokens = usage.at("prompt_tokens");
  reply.completion_tokens = usage.at("completion_tokens");
  EXPECT_EQ(usage.at("total_tokens"), reply.prompt_tokens + reply.completion_tokens);
}

void ReadStream(const std::string& events, Reply& reply) {
  size_t start = 0;
  for (size_t end; (end = events.find("\n\n", start)) != std::string::npos; start = end + 2) {
    const std::string event = events.substr(start, end - start);
    ASSERT_TRUE(event.starts_with("data: ")) << event;
    ASSERT_FALSE(reply.done) << "after [DONE]: " << event;
    if (event == "data: [DONE]") {
      reply.done = true;
      continue;
    }
    const json chunk = json::parse(event.substr(6));
    reply.chunks.push_back(chunk);
    if (!chunk.contains("choices")) {
      continue;
    }
    for (const json& choice : chunk.at("choices")) {
      reply.text += choice.at("delta").value("content", "");
      if (!choice.at("finish_reason").is_null()) {
        reply.finish_reason = choice.at("finish_reason");
      }
    }
    if (chunk.contains("usage") && !chunk.at("usage").is_null()) {
      ReadUsage(chunk.at("usage"), reply);
    }
  }
  EXPECT_EQ(start, events.size());
}

Reply Send(const TestServer& server, const json& body) {
  httplib::Client client = server.client();
  const httplib::Result result = client.Post(kChat, body.dump(), "application/json");
  Reply reply;
  if (!result) {
    return reply;  // Status 0: the connection broke.
  }
  reply.status = result->status;
  if (result->get_header_value("Content-Type") == "text/event-stream") {
    ReadStream(result->body, reply);
    return reply;
  }
  reply.body = json::parse(result->body);
  if (reply.status == 200) {
    const json& choice = reply.body.at("choices").at(0);
    reply.text = choice.at("message").at("content");
    reply.finish_reason = choice.at("finish_reason");
    ReadUsage(reply.body.at("usage"), reply);
  }
  return reply;
}

// A client that can stop in the middle of anything.
class RawClient {
 public:
  explicit RawClient(int port) : socket_(::socket(AF_INET, SOCK_STREAM, 0)) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
      throw std::runtime_error("cannot connect");
    }
  }
  ~RawClient() { ::close(socket_); }
  RawClient(const RawClient&) = delete;
  RawClient& operator=(const RawClient&) = delete;

  bool send(const std::string& bytes) {
    return ::send(socket_, bytes.data(), bytes.size(), 0) == static_cast<ssize_t>(bytes.size());
  }
  bool send_chat(const std::string& body, size_t announced_size) {
    return send(ChatHeader("Content-Length: " + std::to_string(announced_size)) + body);
  }
  static std::string ChatHeader(const std::string& framing) {
    return std::string("POST ") + kChat +
           " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" + framing +
           "\r\n\r\n";
  }

  /// Tells the server that nothing more will come. The answer can still be read.
  void end_sending() { ::shutdown(socket_, SHUT_WR); }

  /// The index of the first client that has something to read or was closed, or
  /// the number of clients when that takes too long.
  static size_t first_to_hear(const std::vector<std::unique_ptr<RawClient>>& clients) {
    std::vector<pollfd> sockets;
    for (const std::unique_ptr<RawClient>& client : clients) {
      sockets.push_back({client->socket_, POLLIN, 0});
    }
    ::poll(sockets.data(), static_cast<nfds_t>(sockets.size()), 60'000);
    const auto first = std::find_if(sockets.begin(), sockets.end(),
                                    [](const pollfd& socket) { return socket.revents != 0; });
    return static_cast<size_t>(first - sockets.begin());
  }

  /// Everything the server sends until it closes the connection.
  std::string receive_all() {
    std::string received;
    char buffer[4096];
    for (ssize_t count; (count = ::recv(socket_, buffer, sizeof(buffer), 0)) > 0;) {
      received.append(buffer, static_cast<size_t>(count));
    }
    return received;
  }

 private:
  int socket_;
};

}  // namespace

TEST(ChatServer, WholeStreamedAndSchedulerAloneAgree) {
  const TestServer server;
  const Answer alone = AnswerAlone(server.tokenizer, "Tell me the time", 60);
  ASSERT_FALSE(alone.text.empty());

  const Reply whole = Send(server, ChatBody("Tell me the time", 60));
  ASSERT_EQ(whole.status, 200);
  EXPECT_EQ(whole.text, alone.text);
  EXPECT_EQ(whole.prompt_tokens, alone.prompt_tokens);
  EXPECT_EQ(whole.completion_tokens, alone.completion_tokens);
  EXPECT_EQ(whole.finish_reason, alone.completion_tokens == 60 ? "length" : "stop");
  EXPECT_EQ(whole.body.at("model"), "tiny");

  const Reply streamed = Send(server, ChatBody("Tell me the time", 60, true));
  ASSERT_EQ(streamed.status, 200);
  EXPECT_TRUE(streamed.done);
  EXPECT_EQ(streamed.text, alone.text);
  EXPECT_EQ(streamed.prompt_tokens, alone.prompt_tokens);
  EXPECT_EQ(streamed.completion_tokens, alone.completion_tokens);
  EXPECT_EQ(streamed.finish_reason, whole.finish_reason);

  // Role first, then one text for a token at most, then the reason, the usage.
  ASSERT_GE(streamed.chunks.size(), 4u);
  EXPECT_EQ(streamed.chunks.front().at("choices").at(0).at("delta").at("role"), "assistant");
  EXPECT_LE(streamed.chunks.size() - 3, 60u);
  EXPECT_GT(streamed.chunks.size() - 3, 30u) << "tokens were sent together";
  for (size_t i = 1; i + 2 < streamed.chunks.size(); ++i) {
    EXPECT_NE(streamed.chunks[i].at("choices").at(0).at("delta").at("content"), "");
    EXPECT_EQ(streamed.chunks[i].at("id"), streamed.chunks.front().at("id"));
  }
  EXPECT_EQ(streamed.chunks.back().at("choices"), json::array());

  // Without the option there is no usage chunk.
  json body = ChatBody("Tell me the time", 3, true);
  body.erase("stream_options");
  const Reply plain = Send(server, body);
  EXPECT_TRUE(plain.done);
  EXPECT_EQ(plain.finish_reason, "length");
  EXPECT_FALSE(plain.chunks.back().contains("usage"));
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, StopTextEndsBothKindsOfAnswer) {
  const TestServer server;
  const std::string full = AnswerAlone(server.tokenizer, "Count", 80).text;
  // Four bytes of plain text from the middle, so that it spans tokens.
  std::string stop;
  for (size_t at = full.size() / 3; at + 4 <= full.size() && stop.empty(); ++at) {
    const std::string part = full.substr(at, 4);
    if (part.find_first_not_of("abcdefghijklmnopqrstuvwxyz ") == std::string::npos) {
      stop = part;
    }
  }
  ASSERT_FALSE(stop.empty()) << full;
  for (const bool stream : {false, true}) {
    json body = ChatBody("Count", 80, stream);
    body["stop"] = {"never in there", stop};
    const Reply reply = Send(server, body);
    EXPECT_EQ(reply.text, full.substr(0, full.find(stop)));
    EXPECT_EQ(reply.finish_reason, "stop");
    EXPECT_LT(reply.completion_tokens, 80);
    EXPECT_GT(reply.completion_tokens, 0);
  }
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, TextHeldBackForAStopIsSentAtTheEnd) {
  const TestServer server;
  const std::string full = AnswerAlone(server.tokenizer, "Count", 40).text;
  for (const bool stream : {false, true}) {
    json body = ChatBody("Count", 40, stream);
    body["stop"] = full.substr(full.size() - 3) + "never in there";
    const Reply reply = Send(server, body);
    EXPECT_EQ(reply.text, full);
    EXPECT_EQ(reply.finish_reason, "length");
    EXPECT_EQ(reply.completion_tokens, 40);
  }
}

TEST(ChatServer, AStopTokenEndsTheAnswer) {
  const TestServer server;
  uinfer::SamplerConfig sampler = {.temperature = 2.0f, .top_p = 1.0f, .seed = 0};
  Answer alone;
  do {
    ++sampler.seed;
    alone = AnswerAlone(server.tokenizer, "Hi", 200, sampler);
  } while (alone.completion_tokens == 200 && sampler.seed < 100);
  ASSERT_LT(alone.completion_tokens, 200) << "no seed samples a stop token";
  for (const bool stream : {false, true}) {
    json body = ChatBody("Hi", 200, stream);
    body.update({{"temperature", 2}, {"seed", sampler.seed}});
    const Reply reply = Send(server, body);
    EXPECT_EQ(reply.text, alone.text);
    EXPECT_EQ(reply.finish_reason, "stop");
    EXPECT_EQ(reply.completion_tokens, alone.completion_tokens);
  }
}

TEST(ChatServer, EightClientsGetTheAnswersTheyGetAlone) {
  constexpr int kClients = 8;
  uinfer::ServeOptions options;
  options.max_batch = 4;
  options.kv_blocks = 8 * 32;
  std::atomic<int> steps{0};
  std::atomic<int> most_blocks{0};
  const TestServer server(options, [&](const Engine& engine) {
    if (++steps == 1) {
      // Go on only when all the others are here.
      EXPECT_TRUE(WaitUntil([&] { return engine.active() + engine.queued() == kClients; }));
    }
    most_blocks = std::max(most_blocks.load(), engine.total_blocks() - engine.free_blocks());
  });

  std::vector<Reply> replies(kClients);
  std::vector<std::thread> clients;
  const auto body = [](int i) {
    json result = ChatBody("Question " + std::string(static_cast<size_t>(i) + 1, 'a'), 40 + 5 * i,
                           i % 2 == 1);
    if (i >= 4) {
      result.update({{"temperature", 0.75}, {"top_p", 0.9}, {"seed", 100 + i}});
    }
    return result;
  };
  for (int i = 0; i < kClients; ++i) {
    clients.emplace_back([&, i] { replies[static_cast<size_t>(i)] = Send(server, body(i)); });
  }
  for (std::thread& client : clients) {
    client.join();
  }
  // No request needs more than 12 blocks.
  EXPECT_GT(most_blocks, 12) << "the requests ran one after the other";

  for (int i = 0; i < kClients; ++i) {
    uinfer::SamplerConfig sampler;
    if (i >= 4) {
      sampler = {.temperature = 0.75f, .top_p = 0.9f, .seed = static_cast<uint64_t>(100 + i)};
    }
    const Answer alone = AnswerAlone(server.tokenizer, body(i).at("messages").at(0).at("content"),
                                     40 + 5 * i, sampler);
    const Reply& reply = replies[static_cast<size_t>(i)];
    EXPECT_EQ(reply.status, 200) << i;
    EXPECT_EQ(reply.text, alone.text) << i;
    EXPECT_EQ(reply.completion_tokens, alone.completion_tokens) << i;
  }
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, LeavingInTheMiddleOfAStreamFreesTheBlocks) {
  std::atomic<int> steps{0};
  std::atomic<bool> has_left{false};
  const TestServer server({}, [&](const Engine& engine) {
    // The client leaves after the first text. If the engine gets this far first,
    // it waits for that here, but not in a step of the request after it.
    if (++steps == 20 && !has_left) {
      EXPECT_TRUE(WaitUntil([&] { return engine.cancel_pending(); }))
          << "the engine was not told that the client has left";
    }
  });
  httplib::Client client = server.client();
  std::string received;
  const httplib::Result result =
      client.Post(kChat, httplib::Headers{}, ChatBody("Go on", 300, true).dump(),
                  "application/json", [&](const char* data, size_t size) {
                    received.append(data, size);
                    const size_t end = received.rfind("\n\n");
                    if (end == std::string::npos) {
                      return true;
                    }
                    Reply reply;
                    ReadStream(received.substr(0, end + 2), reply);
                    return reply.text.empty();
                  });
  EXPECT_FALSE(result);
  EXPECT_TRUE(WaitUntil([&] { return server.all_blocks_free(); }));
  has_left = true;
  EXPECT_GT(steps, 0);
  EXPECT_LE(steps, 20) << "the engine went on for nobody";
  EXPECT_EQ(Send(server, ChatBody("Still there?", 2)).status, 200);
}

TEST(ChatServer, LeavingBeforeAWholeAnswerFreesTheBlocks) {
  std::atomic<int> steps{0};
  std::atomic<bool> noticed{false};
  const TestServer server({}, [&](const Engine& engine) {
    if (++steps == 5) {
      noticed = WaitUntil([&] { return engine.cancel_pending(); });
    }
  });
  {
    RawClient client(server.server->port());
    const std::string body = ChatBody("Go on", 300).dump();
    ASSERT_TRUE(client.send_chat(body, body.size()));
    ASSERT_TRUE(WaitUntil([&] { return steps >= 5; }));
    EXPECT_FALSE(server.all_blocks_free());
  }
  EXPECT_TRUE(WaitUntil([&] { return server.all_blocks_free(); }));
  EXPECT_TRUE(noticed) << "the engine was not told that the client has left";
  EXPECT_EQ(steps, 5) << "the engine went on for nobody";
}

TEST(ChatServer, FullPoolIsA503UntilThereIsRoom) {
  uinfer::ServeOptions options;
  options.kv_blocks = 20;  // 320 positions.
  std::atomic<bool> hold{true};
  std::atomic<bool> running{false};
  const TestServer server(options, [&](const Engine&) {
    running = true;
    EXPECT_TRUE(WaitUntil([&] { return !hold; }));
  });
  Reply first;
  std::thread client([&] { first = Send(server, ChatBody("First", 200)); });
  EXPECT_TRUE(WaitUntil([&] { return running.load(); }));

  // The engine answers between two steps, so it has to go on for this.
  std::vector<Reply> refused(2);
  std::thread whole([&] { refused[0] = Send(server, ChatBody("Second", 200)); });
  std::thread streamed([&] { refused[1] = Send(server, ChatBody("Third", 200, true)); });
  EXPECT_TRUE(WaitUntil([&] { return server.engine().queued() == 2; }));
  hold = false;
  whole.join();
  streamed.join();
  client.join();
  for (const Reply& reply : refused) {
    EXPECT_EQ(reply.status, 503);
    EXPECT_EQ(reply.body.at("error").at("code"), "overloaded");
    EXPECT_EQ(reply.body.at("error").at("type"), "server_error");
  }
  EXPECT_EQ(first.status, 200);
  EXPECT_EQ(first.completion_tokens, AnswerAlone(server.tokenizer, "First", 200).completion_tokens);
  EXPECT_EQ(Send(server, ChatBody("Second", 200)).status, 200);
}

TEST(ChatServer, ModelsAndErrorsAreJson) {
  uinfer::ServeOptions options;
  options.max_seq = 128;
  const TestServer server(options);
  httplib::Client client = server.client();

  const httplib::Result models = client.Get("/v1/models");
  ASSERT_TRUE(models);
  EXPECT_EQ(models->status, 200);
  EXPECT_EQ(json::parse(models->body).at("data").size(), 1u);
  EXPECT_EQ(json::parse(models->body).at("data").at(0).at("id"), "tiny");

  const auto expect_error = [](const httplib::Result& result, int status) {
    ASSERT_TRUE(result);
    EXPECT_EQ(result->status, status) << result->body;
    EXPECT_EQ(result->get_header_value("Content-Type"), "application/json");
    const json error = json::parse(result->body).at("error");
    EXPECT_TRUE(error.at("message").is_string());
    EXPECT_TRUE(error.at("type").is_string());
    EXPECT_TRUE(error.contains("param") && error.contains("code"));
  };
  expect_error(client.Get("/v1/nothing"), 404);
  expect_error(client.Post("/v1/completions", "{}", "application/json"), 404);
  expect_error(client.Post(kChat, "{", "application/json"), 400);
  expect_error(client.Post(kChat, "", "application/json"), 400);
  expect_error(client.Post(kChat, R"({"messages": []})", "application/json"), 400);
  expect_error(client.Post(kChat, ChatBody("Hi", 129).dump(), "application/json"), 400);
  expect_error(client.Post(kChat, ChatBody("Hi", 129, true).dump(), "application/json"), 400);
  expect_error(client.Post(kChat, std::string(2 << 20, ' '), "application/json"), 413);
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, ATokenWithoutTextFailsOnlyItsOwnRequest) {
  // The model answers with ids this tokenizer does not have.
  const TestServer server({}, {}, 300);
  const Reply whole = Send(server, ChatBody("Hi", 100));
  EXPECT_EQ(whole.status, 500);
  EXPECT_EQ(whole.body.at("error").at("type"), "server_error");
  // The first token already fails. Whether the stream has begun by then is a
  // matter of time; if not, the error has a status of its own.
  const Reply streamed = Send(server, ChatBody("Hi", 100, true));
  if (streamed.status == 200) {
    EXPECT_FALSE(streamed.done);
    ASSERT_FALSE(streamed.chunks.empty());
    EXPECT_TRUE(streamed.chunks.back().contains("error"));
  } else {
    EXPECT_EQ(streamed.status, 500);
    ASSERT_TRUE(streamed.body.contains("error"));
    EXPECT_EQ(streamed.body.at("error").at("type"), "server_error");
  }
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, AnErrorAfterTheStreamBeganIsItsLastEvent) {
  std::atomic<bool> began{false};
  const TestServer server(
      {}, [&](const Engine&) { EXPECT_TRUE(WaitUntil([&] { return began.load(); })); }, 300);
  httplib::Request request;
  request.method = "POST";
  request.path = kChat;
  request.set_header("Content-Type", "application/json");
  request.body = ChatBody("Hi", 100, true).dump();
  request.response_handler = [&](const httplib::Response& response) {
    EXPECT_EQ(response.status, 200);
    began = true;
    return true;
  };
  httplib::Client client = server.client();
  const httplib::Result result = client.send(request);
  ASSERT_TRUE(result);
  Reply streamed;
  ReadStream(result->body, streamed);
  EXPECT_FALSE(streamed.done);
  ASSERT_FALSE(streamed.chunks.empty());
  EXPECT_TRUE(streamed.chunks.back().contains("error"));
  EXPECT_TRUE(server.all_blocks_free());
}

TEST(ChatServer, StopsWhileRequestsRunAndWait) {
  uinfer::ServeOptions options;
  options.max_batch = 2;
  std::atomic<int> steps{0};
  TestServer server(options, [&](const Engine& engine) {
    if (++steps == 5) {
      EXPECT_TRUE(WaitUntil([&] { return engine.stopping(); }));
    }
  });
  std::vector<Reply> replies(6);
  std::vector<std::thread> clients;
  for (size_t i = 0; i < 2; ++i) {
    clients.emplace_back([&, i] { replies[i] = Send(server, ChatBody("Go", 100, i % 2 == 1)); });
  }
  ASSERT_TRUE(WaitUntil([&] { return steps >= 5; }));
  for (size_t i = 2; i < replies.size(); ++i) {
    clients.emplace_back([&, i] { replies[i] = Send(server, ChatBody("Go", 100, i % 2 == 1)); });
  }
  ASSERT_TRUE(WaitUntil([&] { return server.engine().queued() >= 4; }));
  server.server->stop();
  for (std::thread& client : clients) {
    client.join();
  }
  EXPECT_EQ(steps, 5);
  EXPECT_TRUE(server.all_blocks_free());
  for (const Reply& reply : replies) {
    EXPECT_FALSE(reply.done);
    // A stream that had begun ends with an error event.
    const json error = reply.status == 200 ? reply.chunks.back() : reply.body;
    EXPECT_EQ(error.at("error").at("code"), "shutting_down");
  }
  EXPECT_FALSE(server.client().Get("/v1/models"));
  server.server->stop();
}

TEST(ChatServer, StopDoesNotWaitForAClientThatNeverFinishes) {
  TestServer server;
  RawClient client(server.server->port());
  ASSERT_TRUE(client.send_chat("{", 1'000'000));
  // Connections are taken in order, so the one above has its thread by now.
  ASSERT_TRUE(server.client().Get("/v1/models"));
  std::atomic<bool> closed{false};
  std::thread slow([&] {
    // Always fast enough for the read timeout, for as long as anyone listens.
    while (client.send(" ")) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    closed = true;
  });
  server.server->stop();
  EXPECT_TRUE(WaitUntil([&] { return closed.load(); }));
  slow.join();
}

// One thread for the sequence in the batch, 32 more, and 32 places to wait. All of
// them count, however slowly the threads start.
TEST(ChatServer, ABurstIsServedUpToTheLimitOfConnections) {
  constexpr size_t kRoom = 1 + 32 + 32;
  uinfer::ServeOptions options;
  options.max_batch = 1;
  options.kv_blocks = 1024;
  // Nobody is answered, and so makes room, before the burst is over.
  std::atomic<bool> over{false};
  const TestServer server(
      options, [&](const Engine&) { EXPECT_TRUE(WaitUntil([&] { return over.load(); })); }, 509,
      std::chrono::seconds(30), false);
  const std::string body = ChatBody("Go", 1).dump();
  std::vector<std::unique_ptr<RawClient>> clients;
  for (size_t i = 0; i < kRoom + 1; ++i) {
    clients.push_back(std::make_unique<RawClient>(server.server->port()));
    clients.back()->send_chat(body, body.size());
  }
  // All are there before the server takes the first one, which leaves its threads
  // hardly any time to start in between.
  server.server->start();
  // Connections are taken in order, so the last one is the one too many. The first
  // to hear anything is one that was refused.
  EXPECT_EQ(RawClient::first_to_hear(clients), kRoom);
  over = true;
  EXPECT_EQ(clients.back()->receive_all(), "");
  for (size_t i = 0; i < kRoom; ++i) {
    const std::string answer = clients[i]->receive_all();
    EXPECT_TRUE(answer.starts_with("HTTP/1.1 200 ")) << "client " << i << ": " << answer;
  }
  // They have made room again.
  EXPECT_TRUE(server.client().Get("/v1/models"));
}

// More clients than the server has threads, and each sends a byte often enough for
// the read timeout.
TEST(ChatServer, SlowRequestsDoNotKeepTheThreads) {
  const TestServer server({}, {}, 509, std::chrono::milliseconds(500));
  const std::string starts[] = {
      RawClient::ChatHeader("Content-Length: 1000000") + "{",
      RawClient::ChatHeader("Transfer-Encoding: chunked") + "5;a=",  // In a chunk's first line.
      std::string("POST ") + kChat + " HTTP/1.1\r\nX: "};            // In a header.
  std::vector<std::unique_ptr<RawClient>> clients;
  for (size_t i = 0; i < 45; ++i) {
    clients.push_back(std::make_unique<RawClient>(server.server->port()));
    ASSERT_TRUE(clients.back()->send(starts[i % std::size(starts)]));
  }
  std::atomic<bool> stop{false};
  std::thread sender([&] {
    while (!stop) {
      for (const std::unique_ptr<RawClient>& client : clients) {
        client->send("1");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });
  const httplib::Result models = server.client().Get("/v1/models");
  EXPECT_TRUE(models && models->status == 200) << httplib::to_string(models.error());
  // Each is closed while it is still sending.
  for (const std::unique_ptr<RawClient>& client : clients) {
    client->receive_all();
  }
  stop = true;
  sender.join();

  RawClient waits(server.server->port());
  ASSERT_TRUE(waits.send_chat("{", 1000));
  const std::string answer = waits.receive_all();
  EXPECT_TRUE(answer.starts_with("HTTP/1.1 408 ")) << answer;
  EXPECT_NE(answer.find("took too long"), std::string::npos) << answer;
}

TEST(ChatServer, TheTimeLimitIsForTheRequestAndNotForTheAnswer) {
  std::atomic<int> steps{0};
  const TestServer server(
      {},
      [&](const Engine&) {
        if (++steps == 3) {
          std::this_thread::sleep_for(std::chrono::milliseconds(600));
        }
      },
      509, std::chrono::milliseconds(200));
  const Answer expected = AnswerAlone(server.tokenizer, "Go", 20);
  for (const bool stream : {false, true}) {
    steps = 0;
    const Reply reply = Send(server, ChatBody("Go", 20, stream));
    EXPECT_EQ(reply.status, 200);
    EXPECT_EQ(reply.text, expected.text);
  }
}

TEST(ChatServer, RefusesWhatAWebPageCouldSend) {
  const TestServer server;
  const std::string body = ChatBody("Hi", 4).dump();
  const auto post = [&](const std::string& content_type, const std::string& text,
                        const std::string& host = "localhost:8080") {
    const httplib::Result result =
        server.client().Post(kChat, {{"Host", host}}, text, content_type);
    return result ? result->status : 0;
  };
  EXPECT_EQ(post("application/json", body), 200);
  EXPECT_EQ(post("Application/JSON; charset=utf-8", body), 200);
  EXPECT_EQ(post("text/plain", body), 415);
  EXPECT_EQ(post("application/x-www-form-urlencoded", body), 415);
  EXPECT_EQ(post("application/jsonp", body), 415);
  // The answer arrives although the server never reads these.
  EXPECT_EQ(post("application/x-www-form-urlencoded", std::string(9'000, ' ')), 415);
  EXPECT_EQ(post("text/plain", std::string(900'000, ' ')), 415);

  for (const char* host : {"127.0.0.1", "LocalHost", "[::1]:80", "127.0.0.1:1"}) {
    EXPECT_EQ(post("application/json", body, host), 200) << host;
  }
  for (const char* host : {"evil.example", "evil.example:8080", "127.0.0.1.evil.example",
                           "localhost.evil.example", "192.168.1.5"}) {
    EXPECT_EQ(post("application/json", body, host), 403) << host;
    const httplib::Result models =
        server.client().Get("/v1/models", httplib::Headers{{"Host", host}});
    ASSERT_TRUE(models);
    EXPECT_EQ(models->status, 403) << host;
  }

  // Other machines reach this one by names it does not know.
  uinfer::ServeOptions options;
  options.host = "0.0.0.0";
  const TestServer open(options);
  const httplib::Result models =
      open.client().Get("/v1/models", httplib::Headers{{"Host", "my-mac.example"}});
  ASSERT_TRUE(models);
  EXPECT_EQ(models->status, 200);
}

TEST(ChatServer, AClientThatClosesItsSendingSideGetsAnError) {
  const TestServer server;
  RawClient client(server.server->port());
  const std::string body = ChatBody("Go", 400).dump();
  ASSERT_TRUE(client.send_chat(body, body.size()));
  client.end_sending();
  const std::string answer = client.receive_all();
  EXPECT_TRUE(answer.starts_with("HTTP/1.1 400 ")) << answer;
  EXPECT_NE(answer.find("closed its side"), std::string::npos) << answer;
  EXPECT_TRUE(WaitUntil([&] { return server.all_blocks_free(); }));
}

TEST(ChatServer, APortInUseCannotBeBound) {
  const TestServer first;
  uinfer::ServeOptions options;
  options.port = first.server->port();
  const std::unique_ptr<uinfer::Qwen2Model> model = uinfer::test::TinyModel();
  ChatServer second(options, *model, first.tokenizer, "tiny");
  EXPECT_FALSE(second.bind());
}

TEST(ChatServer, OptionsOutsideTheirRangeAreErrors) {
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  const std::unique_ptr<uinfer::Qwen2Model> model = uinfer::test::TinyModel();
  const std::vector<std::function<void(uinfer::ServeOptions&)>> bad = {
      [](auto& options) { options.host = ""; },
      [](auto& options) { options.port = -1; },
      [](auto& options) { options.port = 65536; },
      [](auto& options) { options.max_batch = 0; },
      [](auto& options) { options.max_seq = 0; },
      [](auto& options) { options.kv_blocks = -1; },
      [](auto& options) { options.max_batch = INT32_MAX; },
  };
  for (const auto& change : bad) {
    uinfer::ServeOptions options;
    options.port = 0;
    change(options);
    EXPECT_THROW(uinfer::serve(options, *model, tokenizer, "tiny"), uinfer::Error);
  }
}

TEST(ChatServer, KnowsLoopbackAddresses) {
  for (const char* host : {"127.0.0.1", "127.8.9.1", "localhost", "::1"}) {
    EXPECT_TRUE(uinfer::serving::IsLoopback(host)) << host;
  }
  for (const char* host : {"0.0.0.0", "::", "192.168.1.5", "example.org", "fe80::1"}) {
    EXPECT_FALSE(uinfer::serving::IsLoopback(host)) << host;
  }
  const std::pair<const char*, const char*> headers[] = {{"LocalHost:80", "localhost"},
                                                         {"127.0.0.1", "127.0.0.1"},
                                                         {"[::1]:80", "::1"},
                                                         {"[::1]", "::1"},
                                                         {"[", ""},
                                                         {"", ""}};
  for (const auto& [header, name] : headers) {
    EXPECT_EQ(uinfer::serving::HostName(header), name) << header;
  }
  EXPECT_EQ(uinfer::serving::ServerUrl("127.0.0.1", 80), "http://127.0.0.1:80");
  EXPECT_EQ(uinfer::serving::ServerUrl("::1", 80), "http://[::1]:80");
}

TEST(Engine, AnUnreadAnswerHoldsNobodyUp) {
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  const std::unique_ptr<uinfer::Qwen2Model> model = uinfer::test::TinyModel();
  Engine engine(*model, tokenizer, {.max_batch = 2, .kv_blocks = 64});
  uinfer::GenRequest request;
  request.prompt = {1, 2, 3};
  request.max_new_tokens = 50;
  const auto unread = engine.submit(request, {});
  const auto read = engine.submit(request, {});
  const auto text_of = [](uinfer::serving::Generation& generation) {
    std::string text;
    uinfer::serving::Generation::Update update;
    do {
      update = generation.next(std::chrono::seconds(60));
      for (const std::string& piece : update.pieces) {
        text += piece;
      }
    } while (!update.last());
    return text;
  };
  const std::string text = text_of(*read);
  EXPECT_FALSE(text.empty());
  EXPECT_TRUE(WaitUntil([&] { return engine.free_blocks() == engine.total_blocks(); }));
  const uinfer::serving::Generation::Update all = unread->next(std::chrono::seconds(60));
  EXPECT_LE(all.pieces.size(), 51u);
  EXPECT_EQ(all.completion_tokens, 50);

  engine.stop();
  EXPECT_EQ(engine.submit(request, {})->next(std::chrono::seconds(60)).status,
            uinfer::serving::Generation::Status::ShutDown);
}
