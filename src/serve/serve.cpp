#include <uinfer/serve.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <string>
#include <utility>

#include <uinfer/error.h>

#include "chat_server.h"

namespace uinfer {
namespace {

constexpr char kSignal = 's';
constexpr char kFailure = 'f';

std::atomic<int> g_wake_fd{-1};
static_assert(std::atomic<int>::is_always_lock_free);

// Runs on any thread at any moment, so all it does is write one byte.
extern "C" void OnStopSignal(int) {
  const int saved = errno;
  [[maybe_unused]] const ssize_t written = ::write(g_wake_fd.load(), &kSignal, 1);
  errno = saved;
}

/// Catches SIGINT and SIGTERM while it lives, and lets one thread wait for them.
class StopSignals {
 public:
  StopSignals() {
    // The pipe is made once and never closed, because a handler may still be
    // writing to it on another thread after the old handlers are back.
    static const int read_fd = [] {
      int fds[2];
      if (::pipe(fds) != 0) {
        throw Error("serve: cannot create a pipe");
      }
      for (const int fd : fds) {
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        ::fcntl(fd, F_SETFL, O_NONBLOCK);
      }
      g_wake_fd = fds[1];
      return fds[0];
    }();
    read_fd_ = read_fd;
    char stale = 0;
    while (::read(read_fd_, &stale, 1) == 1) {
    }

    struct sigaction action{};
    action.sa_handler = OnStopSignal;
    action.sa_flags = SA_RESTART;
    sigemptyset(&action.sa_mask);
    ::sigaction(SIGINT, &action, &old_int_);
    ::sigaction(SIGTERM, &action, &old_term_);
  }

  ~StopSignals() {
    ::sigaction(SIGINT, &old_int_, nullptr);
    ::sigaction(SIGTERM, &old_term_, nullptr);
  }

  StopSignals(const StopSignals&) = delete;
  StopSignals& operator=(const StopSignals&) = delete;

  /// Makes wait() return kFailure.
  static void fail() {
    [[maybe_unused]] const ssize_t written = ::write(g_wake_fd.load(), &kFailure, 1);
  }

  /// Returns kSignal after a signal and kFailure after fail().
  char wait() const {
    char reason = 0;
    while (::read(read_fd_, &reason, 1) != 1) {
      pollfd waiting{read_fd_, POLLIN, 0};
      ::poll(&waiting, 1, -1);
    }
    return reason;
  }

 private:
  int read_fd_ = -1;
  struct sigaction old_int_{};
  struct sigaction old_term_{};
};

}  // namespace

int serve(const ServeOptions& options, Qwen2Model& model, const Tokenizer& tokenizer,
          std::string model_id) {
  const StopSignals signals;
  serving::ChatServer server(options, model, tokenizer, std::move(model_id));
  if (!server.bind()) {
    std::fprintf(stderr, "uinfer serve: cannot listen on %s\n",
                 serving::ServerUrl(options.host, options.port).c_str());
    return 1;
  }
  if (!serving::IsLoopback(options.host)) {
    std::fprintf(stderr,
                 "uinfer serve: warning: %s can be reached from other machines, and there is no "
                 "authentication\n",
                 options.host.c_str());
  }
  server.start(&StopSignals::fail);
  std::printf("uinfer serve: listening on %s\n",
              serving::ServerUrl(options.host, server.port()).c_str());
  std::fflush(stdout);

  const char reason = signals.wait();
  server.stop();
  if (reason == kFailure) {
    throw Error("serve: the listening socket was closed");
  }
  return 0;
}

}  // namespace uinfer
