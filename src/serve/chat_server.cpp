#include "chat_server.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

#include <httplib.h>

#include <uinfer/error.h>

#include "api.h"

namespace uinfer::serving {
namespace {

// The longest text that fits a model with 32,768 positions is far below this,
// also when every character is written as an escape.
constexpr size_t kMaxBodyBytes = 1024 * 1024;

// A thread belongs to one client until its answer is sent. There is one for each
// sequence that can be in the batch, and more for requests that wait or are
// refused.
constexpr int kExtraThreads = 32;
constexpr int kMaxThreads = 256;
// Connections that wait for a thread. Further ones are closed at once.
constexpr size_t kMaxWaitingConnections = 32;

// A client that sends or takes nothing for this long is given up.
constexpr std::chrono::seconds kReadTimeout{10};
constexpr std::chrono::seconds kWriteTimeout{30};

// How often a waiting thread looks whether its client is still there.
constexpr std::chrono::milliseconds kDisconnectCheck{50};

// What clients get to take the end of their answer when the server stops, once
// before and once after it closes the listening socket.
constexpr std::chrono::seconds kStopGrace{1};

constexpr const char* kJson = "application/json";

/// Knows the connections that are open, so that stop() can end those whose
/// client neither sends nor reads. It keeps a duplicate of every socket: httplib
/// closes its own, and the number could then already belong to something else.
class Connections {
 public:
  /// Called for a new connection on the accepting thread, followed by adopt() on
  /// the same thread. Returns false when there is no descriptor left.
  bool accept(int socket) {
    accepted_ = ::dup(socket);
    return accepted_ >= 0;
  }

  /// Registers the last accepted connection and returns its key for remove().
  int adopt() {
    const std::lock_guard lock(mutex_);
    open_.insert(accepted_);
    return accepted_;
  }

  void remove(int key) {
    const std::lock_guard lock(mutex_);
    open_.erase(key);
    ::close(key);
    changed_.notify_all();
  }

  /// Waits until all are closed, at most `timeout`.
  void wait_until_closed(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, timeout, [&] { return open_.empty(); });
  }

  /// Makes every read and write on the open connections return at once.
  void shut_down() {
    const std::lock_guard lock(mutex_);
    for (const int socket : open_) {
      ::shutdown(socket, SHUT_RDWR);
    }
  }

 private:
  int accepted_ = -1;  // Used by the accepting thread only.
  std::mutex mutex_;
  std::condition_variable changed_;
  std::set<int> open_;
};

/// httplib's thread pool, but its shutdown does not wait for slow clients.
class ConnectionThreads : public httplib::TaskQueue {
 public:
  ConnectionThreads(Connections& connections, int threads)
      : connections_(connections), pool_(1, static_cast<size_t>(threads), kMaxWaitingConnections) {}

  bool enqueue(std::function<void()> serve) override {
    const int key = connections_.adopt();
    const bool accepted = pool_.enqueue([this, key, serve = std::move(serve)] {
      serve();
      connections_.remove(key);
    });
    if (!accepted) {
      connections_.remove(key);
    }
    return accepted;
  }

  void shutdown() override {
    connections_.wait_until_closed(kStopGrace);
    connections_.shut_down();
    pool_.shutdown();
  }

 private:
  Connections& connections_;
  httplib::ThreadPool pool_;
};

/// Cancels the request when the last owner goes, whatever the reason: the answer
/// is complete, the client is gone, or an exception was thrown.
class Ticket {
 public:
  explicit Ticket(std::shared_ptr<Generation> generation) : generation_(std::move(generation)) {}
  ~Ticket() { generation_->cancel(); }
  Ticket(const Ticket&) = delete;
  Ticket& operator=(const Ticket&) = delete;

  Generation& operator*() const { return *generation_; }
  Generation* operator->() const { return generation_.get(); }

 private:
  std::shared_ptr<Generation> generation_;
};

using Status = Generation::Status;

const char* FinishReason(Status status) { return status == Status::Length ? "length" : "stop"; }

bool Completed(Status status) { return status == Status::Stopped || status == Status::Length; }

/// The error for a request that ended without a complete answer.
ApiError EndError(Status status, const std::string& error) {
  switch (status) {
    case Status::Busy:
      return {503, "server_error", "the server is busy; try again later", std::nullopt,
              "overloaded"};
    case Status::ShutDown:
      return {503, "server_error", "the server is shutting down", std::nullopt, "shutting_down"};
    case Status::Invalid:
      return {400, "invalid_request_error", error};
    default:
      return {500, "server_error", error};
  }
}

void SetError(httplib::Response& response, const ApiError& error) {
  response.status = error.status;
  response.set_content(FormatError(error), kJson);
}

void CheckOptions(const ServeOptions& options) {
  const auto check = [](bool good, const char* message) {
    if (!good) {
      throw Error(std::string("serve: ") + message);
    }
  };
  check(!options.host.empty(), "host must not be empty");
  check(options.port >= 0 && options.port <= 65535, "port must be between 0 and 65535");
  check(options.max_batch >= 1, "max_batch must be >= 1");
  check(options.max_seq >= 1, "max_seq must be >= 1");
  check(options.kv_blocks >= 0, "kv_blocks must be >= 0");
}

// Positions per block of a PagedKVPool that is made without another number.
constexpr int kBlockTokens = 16;

int PoolBlocks(const ServeOptions& options, int max_seq) {
  if (options.kv_blocks > 0) {
    return options.kv_blocks;
  }
  const int64_t each = (int64_t{max_seq} + kBlockTokens - 1) / kBlockTokens;
  const int64_t blocks = each * options.max_batch;
  if (blocks > std::numeric_limits<int>::max()) {
    throw Error("serve: max_batch times max_seq is too large");
  }
  return static_cast<int>(blocks);
}

/// One answer sent as server-sent events.
struct Stream {
  Ticket ticket;
  ReplyHeader header;
  Usage usage;
  bool include_usage = false;
  bool started = false;

  Stream(std::shared_ptr<Generation> generation, ReplyHeader reply, int prompt_tokens,
         bool with_usage)
      : ticket(std::move(generation)),
        header(std::move(reply)),
        usage{prompt_tokens, 0},
        include_usage(with_usage) {}

  /// Writes the next events. Returns false when the client is gone.
  bool write_next(httplib::DataSink& sink) {
    if (!started) {
      started = true;
      const std::string event = ServerSentEvent(FormatRoleChunk(header, include_usage));
      return sink.write(event.data(), event.size());
    }
    Generation::Update update = ticket->next(kDisconnectCheck);
    while (update.pieces.empty() && !update.last()) {
      if (!sink.is_writable()) {
        return false;
      }
      update = ticket->next(kDisconnectCheck);
    }

    std::string events;
    for (const std::string& piece : update.pieces) {
      events += ServerSentEvent(FormatTextChunk(header, piece, include_usage));
    }
    if (Completed(update.status)) {
      events +=
          ServerSentEvent(FormatFinishChunk(header, FinishReason(update.status), include_usage));
      if (include_usage) {
        usage.completion_tokens = update.completion_tokens;
        events += ServerSentEvent(FormatUsageChunk(header, usage));
      }
      events += ServerSentEvent("[DONE]");
    } else if (update.last()) {
      // The status line is long gone, so the error is an event, and the missing
      // [DONE] tells that the answer is not complete.
      events += ServerSentEvent(FormatError(EndError(update.status, update.error)));
    }
    if (!sink.write(events.data(), events.size())) {
      return false;
    }
    if (update.last()) {
      sink.done();
    }
    return true;
  }
};

}  // namespace

struct ChatServer::Impl {
  const ServeOptions options;
  const Tokenizer& tokenizer;
  const std::string model_id;
  const int64_t created;
  const std::vector<int32_t> stop_ids;
  /// Longest sequence that both the model and the pool have room for.
  int max_positions = 0;
  int bound_port = 0;
  Engine engine;
  // Everything below ends before the engine does.
  Connections connections;
  httplib::Server http;
  std::thread listener;

  Impl(const ServeOptions& serve_options, Qwen2Model& model, const Tokenizer& chat_tokenizer,
       std::string id, std::function<void(const Engine&)> before_step)
      : options((CheckOptions(serve_options), serve_options)),
        tokenizer(chat_tokenizer),
        model_id(std::move(id)),
        created(MakeReplyHeader({}).created),
        stop_ids(ChatStopIds(chat_tokenizer)),
        max_positions(std::min(serve_options.max_seq, model.config().max_pos)),
        engine(model, chat_tokenizer,
               {serve_options.max_batch, PoolBlocks(serve_options, max_positions),
                std::move(before_step)}) {
    const int64_t pool_positions = int64_t{engine.total_blocks()} * kBlockTokens;
    max_positions = static_cast<int>(std::min<int64_t>(max_positions, pool_positions));
    set_up_http();
  }

  void set_up_http() {
    const int threads = std::min(options.max_batch, kMaxThreads - kExtraThreads) + kExtraThreads;
    http.new_task_queue = [this, threads] { return new ConnectionThreads(connections, threads); };
    http.set_accept_handler([this](socket_t socket) { return connections.accept(socket); });
    // httplib's default would let a second server bind the same port.
    http.set_socket_options([](socket_t socket) {
      const int on = 1;
      ::setsockopt(socket, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    });
    http.set_tcp_nodelay(true);  // A token is a small packet that must not wait.
    http.set_payload_max_length(kMaxBodyBytes);
    http.set_read_timeout(kReadTimeout);
    http.set_write_timeout(kWriteTimeout);
    // One request for each connection: an idle one would keep a thread.
    http.set_keep_alive_max_count(1);

    http.Post("/v1/chat/completions",
              [this](const httplib::Request& request, httplib::Response& response) {
                try {
                  chat(request, response);
                } catch (const ApiError& error) {
                  SetError(response, error);
                }
              });
    http.Get("/v1/models", [this](const httplib::Request&, httplib::Response& response) {
      response.set_content(FormatModels(model_id, created), kJson);
    });
    http.set_exception_handler(
        [](const httplib::Request&, httplib::Response& response, std::exception_ptr) {
          SetError(response, ApiError(500, "server_error", "internal error"));
        });
    // Errors httplib finds by itself have no body yet.
    http.set_error_handler([](const httplib::Request& request, httplib::Response& response) {
      if (!response.body.empty()) {
        return;
      }
      std::string message = "the request is not valid HTTP";
      if (response.status == 404) {
        message = "unknown URL: " + request.method + " " + request.path;
      } else if (response.status == 413) {
        message = "the request body is larger than " + std::to_string(kMaxBodyBytes) + " bytes";
      }
      SetError(response, ApiError(response.status, "invalid_request_error", message));
    });
  }

  void chat(const httplib::Request& http_request, httplib::Response& response) {
    const ChatRequest request = ParseChatRequest(http_request.body);
    GenRequest generation_request = MakeGenRequest(request, tokenizer, stop_ids, max_positions);
    const int prompt_tokens = static_cast<int>(generation_request.prompt.size());
    const auto stream =
        std::make_shared<Stream>(engine.submit(std::move(generation_request), request.stop),
                                 MakeReplyHeader(model_id), prompt_tokens, request.include_usage);
    Generation& generation = *stream->ticket;

    // The status line depends on whether the engine takes the request.
    Status status = generation.wait_until_admitted(kDisconnectCheck);
    while (status == Status::Queued) {
      if (http_request.is_connection_closed()) {
        return;
      }
      status = generation.wait_until_admitted(kDisconnectCheck);
    }

    if (request.stream && (status == Status::Running || Completed(status))) {
      response.set_header("Cache-Control", "no-cache");
      response.set_chunked_content_provider(
          "text/event-stream",
          [stream](size_t, httplib::DataSink& sink) { return stream->write_next(sink); });
      return;
    }

    std::string text;
    while (true) {
      const Generation::Update update = generation.next(kDisconnectCheck);
      for (const std::string& piece : update.pieces) {
        text += piece;
      }
      if (Completed(update.status)) {
        stream->usage.completion_tokens = update.completion_tokens;
        response.set_content(
            FormatCompletion(stream->header, text, FinishReason(update.status), stream->usage),
            kJson);
        return;
      }
      if (update.last()) {
        throw EndError(update.status, update.error);
      }
      if (http_request.is_connection_closed()) {
        return;
      }
    }
  }
};

ChatServer::ChatServer(const ServeOptions& options, Qwen2Model& model, const Tokenizer& tokenizer,
                       std::string model_id, std::function<void(const Engine&)> before_step)
    : impl_(std::make_unique<Impl>(options, model, tokenizer, std::move(model_id),
                                   std::move(before_step))) {}

ChatServer::~ChatServer() { stop(); }

bool ChatServer::bind() {
  const std::string& host = impl_->options.host;
  const int port = impl_->options.port;
  if (port == 0) {
    impl_->bound_port = impl_->http.bind_to_any_port(host);
    return impl_->bound_port > 0;
  }
  impl_->bound_port = port;
  return impl_->http.bind_to_port(host, port);
}

int ChatServer::port() const { return impl_->bound_port; }

void ChatServer::start(std::function<void()> on_failure) {
  impl_->listener = std::thread([this, on_failure = std::move(on_failure)] {
    impl_->http.listen_after_bind();
    if (!impl_->engine.stopping() && on_failure) {
      on_failure();
    }
  });
}

void ChatServer::stop() {
  // The engine first: it ends every answer, so no thread waits for a token when
  // the server joins them.
  impl_->engine.stop();
  // httplib cuts streams off as soon as it stops. Let them send their last event.
  if (impl_->listener.joinable()) {
    impl_->connections.wait_until_closed(kStopGrace);
  }
  impl_->http.stop();
  if (impl_->listener.joinable()) {
    impl_->listener.join();
  }
}

const Engine& ChatServer::engine() const { return impl_->engine; }

std::string ServerUrl(const std::string& host, int port) {
  const bool ipv6 = host.find(':') != std::string::npos;
  return "http://" + (ipv6 ? "[" + host + "]" : host) + ":" + std::to_string(port);
}

bool IsLoopback(const std::string& host) {
  in_addr v4{};
  if (::inet_pton(AF_INET, host.c_str(), &v4) == 1) {
    return (ntohl(v4.s_addr) >> 24) == 127;
  }
  in6_addr v6{};
  if (::inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
    return IN6_IS_ADDR_LOOPBACK(&v6);
  }
  return host == "localhost";
}

}  // namespace uinfer::serving
