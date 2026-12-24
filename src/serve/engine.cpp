#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <utility>

#include <uinfer/error.h>

namespace uinfer::serving {
namespace {

constexpr const char* kFailed = "the model could not answer this request";

}  // namespace

Generation::Status Generation::wait_until_admitted(std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, timeout, [&] { return update_.status != Status::Queued; });
  return update_.status;
}

Generation::Update Generation::next(std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, timeout, [&] { return !update_.pieces.empty() || update_.last(); });
  return {update_.status, std::exchange(update_.pieces, {}), update_.completion_tokens,
          update_.error};
}

void Generation::add_piece(std::string piece) {
  {
    const std::lock_guard lock(mutex_);
    update_.pieces.push_back(std::move(piece));
  }
  changed_.notify_one();
}

void Generation::set_status(Status status, int completion_tokens, std::string error) {
  {
    const std::lock_guard lock(mutex_);
    update_.status = status;
    update_.completion_tokens = completion_tokens;
    update_.error = std::move(error);
  }
  changed_.notify_one();
}

Engine::Engine(Qwen2Model& model, const Tokenizer& tokenizer, Options options)
    : tokenizer_(tokenizer),
      before_step_(std::move(options.before_step)),
      pool_(model.config(), options.kv_blocks),
      scheduler_(model, pool_, options.max_batch),
      free_blocks_(pool_.free_blocks()) {
  scheduler_.on_token([this](uint64_t id, int32_t token) { on_token(id, token); });
  thread_ = std::thread([this] { run(); });
}

Engine::~Engine() { stop(); }

std::shared_ptr<Generation> Engine::submit(GenRequest request, std::vector<std::string> stops) {
  auto generation = std::make_shared<Generation>();
  {
    const std::lock_guard lock(mutex_);
    if (!stopping_) {
      inbox_.push_back({std::move(request), std::move(stops), generation});
      wake_.notify_one();
      return generation;
    }
  }
  generation->set_status(Generation::Status::ShutDown);
  return generation;
}

void Engine::stop() {
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_one();
  if (thread_.joinable()) {
    thread_.join();
  }
}

size_t Engine::queued() const {
  const std::lock_guard lock(mutex_);
  return inbox_.size();
}

bool Engine::cancel_pending() const {
  return std::any_of(active_.begin(), active_.end(),
                     [](const auto& entry) { return entry.second.generation->cancelled_.load(); });
}

void Engine::run() {
  while (true) {
    std::vector<Incoming> incoming;
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stopping_ || !inbox_.empty() || !active_.empty(); });
      incoming.swap(inbox_);
    }
    if (stopping_) {
      for (const Incoming& request : incoming) {
        request.generation->set_status(Generation::Status::ShutDown);
      }
      end_all(Generation::Status::ShutDown, {});
      return;
    }
    for (Incoming& request : incoming) {
      admit(std::move(request));
    }
    if (before_step_ && !active_.empty()) {
      before_step_(*this);
    }
    drop_cancelled();
    step();
  }
}

void Engine::admit(Incoming incoming) {
  Generation& generation = *incoming.generation;
  if (generation.cancelled_) {
    return;
  }
  // Blocks of a client that has just left are free for this one.
  drop_cancelled();
  std::vector<int32_t> stop_ids = incoming.request.stop_ids;
  std::optional<uint64_t> id;
  try {
    id = scheduler_.submit(std::move(incoming.request));
  } catch (const Error& error) {
    generation.set_status(Generation::Status::Invalid, 0, error.what());
    return;
  }
  if (!id.has_value()) {
    generation.set_status(Generation::Status::Busy);
    return;
  }
  active_.emplace(*id,
                  Active{incoming.generation, TextStream(tokenizer_, std::move(incoming.stops)),
                         std::move(stop_ids), false});
  generation.set_status(Generation::Status::Running);
}

void Engine::on_token(uint64_t id, int32_t token) {
  Active& active = active_.at(id);
  if (active.failed) {
    return;
  }
  // The model can have more output rows than the tokenizer has tokens. Sampling
  // such a row must end this one request and not the others.
  try {
    std::string piece = active.text.push(token);
    if (!piece.empty()) {
      active.generation->add_piece(std::move(piece));
    }
  } catch (const Error& error) {
    std::fprintf(stderr, "uinfer serve: %s\n", error.what());
    active.failed = true;
  }
}

void Engine::drop_cancelled() {
  for (auto entry = active_.begin(); entry != active_.end();) {
    if (entry->second.generation->cancelled_) {
      release(entry->first, entry->second);
      entry = active_.erase(entry);
    } else {
      ++entry;
    }
  }
}

void Engine::step() {
  try {
    scheduler_.step();
  } catch (const std::exception& error) {
    // The same step would fail again, so every request in it has to go.
    std::fprintf(stderr, "uinfer serve: %s\n", error.what());
    end_all(Generation::Status::Failed, kFailed);
    return;
  }
  finish_ended();
}

void Engine::finish_ended() {
  for (auto entry = active_.begin(); entry != active_.end();) {
    auto& [id, active] = *entry;
    if (!active.failed && !active.text.stopped() && !scheduler_.finished(id)) {
      ++entry;
      continue;
    }
    const auto [tokens, on_stop_token] = release(id, active);
    if (active.failed) {
      active.generation->set_status(Generation::Status::Failed, 0, kFailed);
    } else {
      std::string rest = active.text.finish();
      if (!rest.empty()) {
        active.generation->add_piece(std::move(rest));
      }
      const bool stopped = on_stop_token || active.text.stopped();
      active.generation->set_status(
          stopped ? Generation::Status::Stopped : Generation::Status::Length, tokens);
    }
    entry = active_.erase(entry);
  }
  free_blocks_ = pool_.free_blocks();
}

std::pair<int, bool> Engine::release(uint64_t id, const Active& active) {
  scheduler_.cancel(id);  // Nothing happens when it has finished by itself.
  const std::vector<int32_t> tokens = scheduler_.take_output(id);
  // Before the client hears of it, so that whoever has an answer also sees the
  // blocks it has given back.
  free_blocks_ = pool_.free_blocks();
  const bool on_stop_token =
      !tokens.empty() && std::find(active.stop_ids.begin(), active.stop_ids.end(), tokens.back()) !=
                             active.stop_ids.end();
  return {static_cast<int>(tokens.size()), on_stop_token};
}

void Engine::end_all(Generation::Status status, const std::string& error) {
  for (const auto& [id, active] : active_) {
    release(id, active);
    active.generation->set_status(status, 0, error);
  }
  active_.clear();
}

}  // namespace uinfer::serving
