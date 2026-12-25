#pragma once

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <utility>

#include <httplib.h>

namespace uinfer::serving {

// Connections that wait for a thread. Further ones are closed at once.
constexpr size_t kMaxWaitingConnections = 32;

// What clients get to take the end of their answer when the server stops, once
// before and once after it closes the listening socket.
constexpr std::chrono::seconds kStopGrace{1};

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

  /// Registers the last accepted connection and returns its key for remove(), or
  /// returns nothing when `limit` connections are open already.
  std::optional<int> adopt(size_t limit) {
    const std::lock_guard lock(mutex_);
    if (open_.size() >= limit) {
      ::close(accepted_);
      return std::nullopt;
    }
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
  static inline thread_local int served_here_ = -1;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::set<int> open_;
  std::map<int, Clock::time_point> deadlines_;  // Of requests still arriving.
  std::set<int> late_;
  bool watching_ = true;
};

/// httplib's thread pool, but slow clients neither keep its threads nor delay
/// its shutdown, and it has room for one connection per thread and
/// kMaxWaitingConnections more. The pool's own limit would count connections as
/// waiting until their new threads really run, and so refuse some of a burst.
class ConnectionThreads : public httplib::TaskQueue {
 public:
  /// Makes the pool; `max_waiting` is httplib's limit, where 0 is none.
  using MakePool =
      std::function<std::unique_ptr<httplib::TaskQueue>(size_t threads, size_t max_waiting)>;

  ConnectionThreads(
      Connections& connections, size_t threads, std::chrono::milliseconds request_timeout,
      const MakePool& make_pool =
          [](size_t most, size_t max_waiting) {
            return std::make_unique<httplib::ThreadPool>(1, most, max_waiting);
          })
      : connections_(connections),
        request_timeout_(request_timeout),
        limit_(threads + kMaxWaitingConnections),
        pool_(make_pool(threads, 0)),
        watcher_([this] { connections_.watch(); }) {}

  /// Returns false, for httplib to close the connection, when there is no room.
  bool enqueue(std::function<void()> serve) override {
    const std::optional<int> key = connections_.adopt(limit_);
    if (!key.has_value()) {
      return false;
    }
    const bool accepted = pool_->enqueue([this, key = *key, serve = std::move(serve)] {
      connections_.expect_request(key, request_timeout_);
      serve();
      connections_.remove(key);
    });
    if (!accepted) {
      connections_.remove(*key);
    }
    return accepted;
  }

  void shutdown() override {
    connections_.wait_until_closed(kStopGrace);
    connections_.shut_down();
    pool_->shutdown();
    connections_.end_watch();
    watcher_.join();
  }

 private:
  Connections& connections_;
  const std::chrono::milliseconds request_timeout_;
  const size_t limit_;
  std::unique_ptr<httplib::TaskQueue> pool_;
  std::thread watcher_;
};

}  // namespace uinfer::serving
