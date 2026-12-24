#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <string>

#include <uinfer/model.h>
#include <uinfer/serve.h>
#include <uinfer/tokenizer.h>

#include "engine.h"

namespace uinfer::serving {

/// The HTTP server without the process around it: no signals, no output on
/// stdout. serve() runs one until a signal comes, and the tests run it directly.
class ChatServer {
 public:
  /// Throws Error for options outside their range or a tokenizer without a chat
  /// end token. The model and the tokenizer must outlive the server.
  /// `before_step` is Engine::Options::before_step. A request that has not
  /// arrived completely `request_timeout` after its connection got a thread is
  /// refused with 408.
  ChatServer(const ServeOptions& options, Qwen2Model& model, const Tokenizer& tokenizer,
             std::string model_id, std::function<void(const Engine&)> before_step = {},
             std::chrono::milliseconds request_timeout = std::chrono::seconds(30));

  /// Calls stop().
  ~ChatServer();

  ChatServer(const ChatServer&) = delete;
  ChatServer& operator=(const ChatServer&) = delete;

  /// Binds the address. Clients can connect from here on, but are answered only
  /// after start(). Returns false when the address cannot be bound.
  bool bind();

  /// The bound port; the real one also when the options say 0.
  int port() const;

  /// Serves on threads of its own. `on_failure` is called on one of them when
  /// the system closes the listening socket without a call of stop().
  void start(std::function<void()> on_failure = {});

  /// Ends every request, answers or closes every connection and joins all
  /// threads. A client that neither sends nor reads delays that by at most two
  /// seconds, and a message of the largest size that has just arrived by about one
  /// more, until it is turned into tokens. Not to be called from two threads at the
  /// same time.
  void stop();

  const Engine& engine() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// "http://HOST:PORT", with brackets around an IPv6 address.
std::string ServerUrl(const std::string& host, int port);

/// True for localhost and for the addresses only this machine can reach.
bool IsLoopback(const std::string& host);

/// The host of a Host header in lower case, without port and brackets.
std::string HostName(const std::string& header);

}  // namespace uinfer::serving
