#include "chat_server.h"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <map>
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
/// client neither sends nor reads, and that a request that arrives too slowly can
/// be ended. It keeps a duplicate of every socket: httplib closes its own, and
/// the number could then already belong to something else.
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
    deadlines_.erase(key);
    late_.erase(key);
    ::close(key);
    changed_.notify_all();
  }

  /// Called on the thread that is going to serve the connection: its request has
  /// to arrive within `timeout`. httplib's own limit starts again with every byte.
  void expect_request(int key, std::chrono::milliseconds timeout) {
    served_here_ = key;
    const std::lock_guard lock(mutex_);
    deadlines_[key] = Clock::now() + timeout;
    changed_.notify_all();
  }

  /// Called on the same thread when the request is there. Returns false when it
  /// was too late.
  bool request_arrived() {
    const std::lock_guard lock(mutex_);
    deadlines_.erase(served_here_);
    return !late_.contains(served_here_);
  }

  /// Whether the request served on this thread was too late.
  bool request_was_late() {
    const std::lock_guard lock(mutex_);
    return late_.contains(served_here_);
  }

  /// Ends the reading of late requests until end_watch(). The thread that waits
  /// for the rest of such a request can still answer it.
  void watch() {
    std::unique_lock lock(mutex_);
    while (watching_) {
      const auto next =
          std::min_element(deadlines_.begin(), deadlines_.end(),
                           [](const auto& a, const auto& b) { return a.second < b.second; });
      if (next == deadlines_.end()) {
        changed_.wait(lock);
        continue;
      }
      if (const Clock::time_point deadline = next->second; Clock::now() < deadline) {
        changed_.wait_until(lock, deadline);
        continue;
      }
      ::shutdown(next->first, SHUT_RD);
      late_.insert(next->first);
      deadlines_.erase(next);
    }
  }

  void end_watch() {
    const std::lock_guard lock(mutex_);
    watching_ = false;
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
  using Clock = std::chrono::steady_clock;

  int accepted_ = -1;  // Used by the accepting thread only.
  static thread_local int served_here_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::set<int> open_;
  std::map<int, Clock::time_point> deadlines_;  // Of requests still arriving.
  std::set<int> late_;
  bool watching_ = true;
};

thread_local int Connections::served_here_ = -1;

/// httplib's thread pool, but slow clients neither keep its threads nor delay
/// its shutdown.
class ConnectionThreads : public httplib::TaskQueue {
 public:
  ConnectionThreads(Connections& connections, int threads,
                    std::chrono::milliseconds request_timeout)
      : connections_(connections),
        request_timeout_(request_timeout),
        pool_(1, static_cast<size_t>(threads), kMaxWaitingConnections),
        watcher_([this] { connections_.watch(); }) {}

  bool enqueue(std::function<void()> serve) override {
    const int key = connections_.adopt();
    const bool accepted = pool_.enqueue([this, key, serve = std::move(serve)] {
      connections_.expect_request(key, request_timeout_);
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
    connections_.end_watch();
    watcher_.join();
  }

 private:
  Connections& connections_;
  const std::chrono::milliseconds request_timeout_;
  httplib::ThreadPool pool_;
  std::thread watcher_;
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

std::string LowerCase(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
  });
  return text;
}

bool IsJson(const std::string& content_type) {
  std::string type = LowerCase(content_type.substr(0, content_type.find(';')));
  type.erase(type.find_last_not_of(" \t") + 1);
  return type == kJson;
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
       std::string id, std::function<void(const Engine&)> before_step,
       std::chrono::milliseconds request_timeout)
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
    set_up_http(request_timeout);
  }

  /// Refuses what a web page in the user's browser could send. A page may send
  /// other content types than JSON without asking first. And it may give its own
  /// name the address of this machine, but then that name is in the Host header.
  /// A server that other machines can reach has names it does not know.
  void check_origin(const httplib::Request& request) const {
    const std::string host = HostName(request.get_header_value("Host"));
    if (IsLoopback(options.host) && !IsLoopback(host) && host != LowerCase(options.host)) {
      throw ApiError(403, "invalid_request_error",
                     "the Host header must name this machine, for example localhost");
    }
    if (request.method == "POST" && !IsJson(request.get_header_value("Content-Type"))) {
      throw ApiError(415, "invalid_request_error", "the Content-Type must be application/json");
    }
  }

  void set_up_http(std::chrono::milliseconds request_timeout) {
    const int threads = std::min(options.max_batch, kMaxThreads - kExtraThreads) + kExtraThreads;
    http.new_task_queue = [this, threads, request_timeout] {
      return new ConnectionThreads(connections, threads, request_timeout);
    };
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

    // Runs before the body is read.
    http.set_pre_routing_handler(
        [this](const httplib::Request& request, httplib::Response& response) {
          try {
            check_origin(request);
          } catch (const ApiError& error) {
            SetError(response, error);
            return httplib::Server::HandlerResponse::Handled;
          }
          return httplib::Server::HandlerResponse::Unhandled;
        });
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
    http.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
      if (!response.body.empty()) {
        return;
      }
      if (connections.request_was_late()) {
        SetError(response, RequestTimeout());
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

  static ApiError RequestTimeout() {
    return {408, "invalid_request_error", "the request took too long to arrive"};
  }

  /// For a client that closed the connection, or only its sending side: that looks
  /// the same from here.
  static ApiError ClientGone() {
    return {400, "invalid_request_error",
            "the client closed its side of the connection before the answer was complete"};
  }

  void chat(const httplib::Request& http_request, httplib::Response& response) {
    if (!connections.request_arrived()) {
      throw RequestTimeout();
    }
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
        throw ClientGone();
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
        throw ClientGone();
      }
    }
  }
};

ChatServer::ChatServer(const ServeOptions& options, Qwen2Model& model, const Tokenizer& tokenizer,
                       std::string model_id, std::function<void(const Engine&)> before_step,
                       std::chrono::milliseconds request_timeout)
    : impl_(std::make_unique<Impl>(options, model, tokenizer, std::move(model_id),
                                   std::move(before_step), request_timeout)) {}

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

std::string HostName(const std::string& header) {
  if (header.starts_with('[')) {
    return LowerCase(header.substr(1, header.find(']') - 1));
  }
  return LowerCase(header.substr(0, header.find(':')));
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
