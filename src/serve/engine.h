#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <uinfer/model.h>
#include <uinfer/paged_kv.h>
#include <uinfer/scheduler.h>
#include <uinfer/tokenizer.h>

#include "text_stream.h"

namespace uinfer::serving {

/// One request on its way through the Engine. The engine's thread writes to it
/// and one client thread reads from it; neither ever waits for the other to
/// catch up. It holds at most the text of the request's max_new_tokens tokens.
class Generation {
 public:
  enum class Status {
    Queued,    ///< The engine has not looked at it yet.
    Running,   ///< Accepted; text will follow.
    Stopped,   ///< Complete: a stop token or a stop text ended it.
    Length,    ///< Complete: it reached max_new_tokens.
    Busy,      ///< Refused: no free KV blocks at the moment.
    Invalid,   ///< Refused: it can never run; `error` says why.
    Failed,    ///< The engine could not go on with it.
    ShutDown,  ///< The engine was stopped first.
  };

  struct Update {
    Status status = Status::Queued;
    /// New text, one entry for each token that completed some.
    std::vector<std::string> pieces;
    /// Set in Stopped and Length: tokens generated, a stop token included.
    int completion_tokens = 0;
    std::string error;

    /// Nothing will follow.
    bool last() const { return status != Status::Queued && status != Status::Running; }
  };

  /// Waits until the engine has accepted or refused the request, at most
  /// `timeout`, and returns the status. Takes no text.
  Status wait_until_admitted(std::chrono::milliseconds timeout);

  /// Waits for new text or the end, at most `timeout`, and takes the text.
  Update next(std::chrono::milliseconds timeout);

  /// Tells the engine that nobody reads the answer any more. It frees the KV
  /// blocks before its next step. No effect on a request that has ended.
  void cancel() { cancelled_ = true; }

 private:
  friend class Engine;

  void add_piece(std::string piece);
  void set_status(Status status, int completion_tokens = 0, std::string error = {});

  std::mutex mutex_;
  std::condition_variable changed_;
  Update update_;
  std::atomic<bool> cancelled_{false};
};

/// Owns the scheduler and the one thread that uses it and the model. Other
/// threads hand requests over and read the answers from Generation.
class Engine {
 public:
  struct Options {
    int max_batch = 1;
    int kv_blocks = 1;
    /// Called on the engine's thread before every step; the tests use it to hold
    /// the engine at a known point.
    std::function<void(const Engine&)> before_step = {};
  };

  /// The model and the tokenizer must outlive the engine, and nothing else may
  /// use the model meanwhile. Throws Error for options out of range.
  Engine(Qwen2Model& model, const Tokenizer& tokenizer, Options options);

  /// Calls stop().
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  /// Hands a request to the engine's thread. `stops` are texts that end the
  /// answer. After stop(), the result is already in the status ShutDown.
  std::shared_ptr<Generation> submit(GenRequest request, std::vector<std::string> stops);

  /// Ends every request with the status ShutDown and joins the thread. That
  /// takes as long as the step that is running. Not to be called from two
  /// threads at the same time.
  void stop();

  /// True once stop() was called.
  bool stopping() const { return stopping_; }

  /// Free and total KV blocks, as of the end of the last step.
  int free_blocks() const { return free_blocks_; }
  int total_blocks() const { return pool_.total_blocks(); }

  /// Requests handed over that the engine has not looked at yet.
  size_t queued() const;

  /// Accepted requests that have not ended, and whether one of them was cancelled
  /// and still has its blocks. Only for `before_step`, on the engine's thread.
  size_t active() const { return active_.size(); }
  bool cancel_pending() const;

 private:
  struct Incoming {
    GenRequest request;
    std::vector<std::string> stops;
    std::shared_ptr<Generation> generation;
  };
  struct Active {
    std::shared_ptr<Generation> generation;
    TextStream text;
    std::vector<int32_t> stop_ids;
    bool failed = false;
  };

  void run();
  void admit(Incoming incoming);
  void on_token(uint64_t id, int32_t token);
  void drop_cancelled();
  void step();
  void finish_ended();
  /// Frees the request's blocks and returns the number of its tokens and whether
  /// the last one is a stop token.
  std::pair<int, bool> release(uint64_t id, const Active& active);
  void end_all(Generation::Status status, const std::string& error);

  const Tokenizer& tokenizer_;
  const std::function<void(const Engine&)> before_step_;
  PagedKVPool pool_;
  Scheduler scheduler_;                // Used by thread_ only.
  std::map<uint64_t, Active> active_;  // Used by thread_ only.
  std::atomic<int> free_blocks_;

  mutable std::mutex mutex_;  // Guards inbox_, and stopping_ against a late submit().
  std::condition_variable wake_;
  std::vector<Incoming> inbox_;
  std::atomic<bool> stopping_{false};

  std::thread thread_;  // Last: it uses everything above.
};

}  // namespace uinfer::serving
