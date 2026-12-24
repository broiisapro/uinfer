#include <uinfer/scheduler.h>

#include <algorithm>
#include <cstddef>
#include <deque>
#include <exception>
#include <map>
#include <span>
#include <string>
#include <utility>

#include <uinfer/error.h>

namespace uinfer {
namespace {

struct Sequence {
  GenRequest request;
  Sampler sampler;
  int reserved_blocks = 0;
  BlockTable table;
  std::vector<int32_t> output;
  bool finished = false;
};

}  // namespace

struct Scheduler::Impl {
  Qwen2Model& model;
  PagedKVPool& pool;
  int max_batch;
  std::map<uint64_t, Sequence> sequences;
  std::deque<uint64_t> waiting;
  std::vector<uint64_t> running;  // In the order they joined.
  int reserved_blocks = 0;        // Over all unfinished requests.
  uint64_t next_id = 1;
  std::function<void(uint64_t, int32_t)> on_token;
  std::vector<float> logits;

  int vocab() const { return model.config().vocab; }

  const Sequence& find(uint64_t id) const {
    const auto found = sequences.find(id);
    if (found == sequences.end()) {
      throw Error("Scheduler: unknown request " + std::to_string(id));
    }
    return found->second;
  }
  Sequence& find(uint64_t id) { return const_cast<Sequence&>(std::as_const(*this).find(id)); }

  // Gives back the blocks and the reservation. The output stays.
  void finish(Sequence& sequence) {
    for (const int block : sequence.table.blocks) {
      pool.free_block(block);
    }
    sequence.table = {};
    reserved_blocks -= sequence.reserved_blocks;
    sequence.reserved_blocks = 0;
    sequence.finished = true;
  }

  // Drops the positions of a pass whose token was never sampled.
  void rewind(Sequence& sequence) {
    const int size =
        sequence.output.empty()
            ? 0
            : static_cast<int>(sequence.request.prompt.size() + sequence.output.size() - 1);
    const size_t blocks =
        (static_cast<size_t>(size) + pool.block_tokens() - 1) / pool.block_tokens();
    while (sequence.table.blocks.size() > blocks) {
      pool.free_block(sequence.table.blocks.back());
      sequence.table.blocks.pop_back();
    }
    sequence.table.size = size;
  }

  // Passes the newest token on. A callback that throws must not keep the other
  // requests from their tokens, so the first exception is only noted here.
  void deliver(uint64_t id, std::exception_ptr& failure) {
    const Sequence& sequence = find(id);
    const int32_t token = sequence.output.back();
    if (!on_token || is_stop(sequence, token)) {
      return;
    }
    try {
      on_token(id, token);
    } catch (...) {
      if (failure == nullptr) {
        failure = std::current_exception();
      }
    }
  }

  // Samples the sequence's next token and finishes it when that was the last.
  // Only the sampling can throw: submit() reserved the output.
  void add_token(Sequence& sequence, std::span<const float> row) {
    const int32_t token = sequence.sampler.sample(row);
    sequence.output.push_back(token);
    if (is_stop(sequence, token) ||
        static_cast<int>(sequence.output.size()) == sequence.request.max_new_tokens) {
      finish(sequence);
    }
  }

  static bool is_stop(const Sequence& sequence, int32_t token) {
    const std::vector<int32_t>& stop_ids = sequence.request.stop_ids;
    return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
  }
};

Scheduler::Scheduler(Qwen2Model& model, PagedKVPool& pool, int max_batch)
    : impl_(new Impl{model, pool, max_batch, {}, {}, {}, 0, 1, {}, {}}) {
  if (max_batch < 1) {
    throw Error("Scheduler: max_batch must be >= 1, got " + std::to_string(max_batch));
  }
  const ModelConfig& ours = model.config();
  const ModelConfig& theirs = pool.config();
  if (ours.n_layers != theirs.n_layers || ours.n_kv_heads != theirs.n_kv_heads ||
      ours.head_dim != theirs.head_dim) {
    throw Error("Scheduler: the KV pool does not match the model");
  }
  if (pool.free_blocks() != pool.total_blocks()) {
    throw Error("Scheduler: " + std::to_string(pool.total_blocks() - pool.free_blocks()) +
                " blocks of the KV pool are already in use");
  }
  // Each running sequence holds at least one block.
  impl_->running.reserve(static_cast<size_t>(std::min(max_batch, pool.total_blocks())));
}

Scheduler::~Scheduler() {
  for (auto& [id, sequence] : impl_->sequences) {
    if (!sequence.finished) {
      impl_->finish(sequence);
    }
  }
}

std::optional<uint64_t> Scheduler::submit(GenRequest request) {
  if (request.prompt.empty()) {
    throw Error("Scheduler: the prompt must contain at least one token");
  }
  if (request.max_new_tokens < 1) {
    throw Error("Scheduler: max_new_tokens must be >= 1, got " +
                std::to_string(request.max_new_tokens));
  }
  for (const int32_t token : request.prompt) {
    if (token < 0 || token >= impl_->vocab()) {
      throw Error("Scheduler: token id " + std::to_string(token) + " outside [0, vocab)");
    }
  }
  // The last token is never fed back, so it needs no position.
  const int64_t positions =
      static_cast<int64_t>(request.prompt.size()) + request.max_new_tokens - 1;
  const int max_pos = impl_->model.config().max_pos;
  if (positions > max_pos) {
    throw Error("Scheduler: the request needs " + std::to_string(positions) +
                " positions, but the model has " + std::to_string(max_pos));
  }
  const int size = impl_->pool.block_tokens();
  const int blocks = static_cast<int>((positions + size - 1) / size);
  const int total = impl_->pool.total_blocks();
  if (blocks > total) {
    throw Error("Scheduler: the request needs " + std::to_string(blocks) +
                " KV blocks, but the pool has " + std::to_string(total));
  }
  if (impl_->reserved_blocks + blocks > total) {
    return std::nullopt;
  }

  const uint64_t id = impl_->next_id++;
  const SamplerConfig sampler = request.sampler;
  std::vector<int32_t> output;
  output.reserve(static_cast<size_t>(request.max_new_tokens));
  impl_->waiting.push_back(id);
  try {
    impl_->sequences.emplace(id, Sequence{std::move(request), Sampler(sampler), blocks,
                                          BlockTable{}, std::move(output), false});
  } catch (...) {
    impl_->waiting.pop_back();
    throw;
  }
  impl_->reserved_blocks += blocks;
  return id;
}

// An exception leaves every request where it was before the pass that failed, so
// calling step() again goes on from there. Memory for the bookkeeping is
// therefore reserved before a pass, and nothing after sample() can throw.
int Scheduler::step() {
  Impl& s = *impl_;
  const size_t row = static_cast<size_t>(s.vocab());
  const size_t places = static_cast<size_t>(s.max_batch) - s.running.size();
  int produced = 0;
  std::exception_ptr failure;  // The first one. Thrown when the state is in order.

  // One token for every sequence already in the batch, in one pass. They are
  // delivered before the new prompts run, which can take much longer.
  if (!s.running.empty()) {
    size_t done = 0;
    try {
      std::vector<BatchItem> items;
      items.reserve(s.running.size());
      for (const uint64_t id : s.running) {
        Sequence& sequence = s.find(id);
        items.push_back({sequence.output.back(), sequence.table.size, &sequence.table});
      }
      s.logits.resize(items.size() * row);
      s.model.forward_batch(items, s.pool, s.logits);
      for (; done < s.running.size(); ++done) {
        s.add_token(s.find(s.running[done]),
                    std::span<const float>(s.logits).subspan(done * row, row));
      }
    } catch (...) {
      failure = std::current_exception();
      for (size_t i = done; i < s.running.size(); ++i) {
        s.rewind(s.find(s.running[i]));
      }
    }
    const bool failed = failure != nullptr;
    for (size_t i = 0; i < done; ++i) {
      s.deliver(s.running[i], failure);
    }
    produced = static_cast<int>(done);
    std::erase_if(s.running, [&](uint64_t id) { return s.find(id).finished; });
    if (failed) {
      std::rethrow_exception(failure);
    }
  }

  // New sequences take the places that were free, in the order they came.
  for (size_t place = 0; place < places && !s.waiting.empty(); ++place) {
    const uint64_t id = s.waiting.front();
    Sequence& sequence = s.find(id);
    try {
      s.logits.resize(row);
      s.model.forward_paged(sequence.request.prompt, 0, s.pool, sequence.table, s.logits);
      s.add_token(sequence, s.logits);
    } catch (...) {
      s.rewind(sequence);
      if (failure == nullptr) {
        failure = std::current_exception();
      }
      break;
    }
    s.waiting.pop_front();
    if (!sequence.finished) {
      s.running.push_back(id);
    }
    ++produced;
    s.deliver(id, failure);
  }

  if (failure != nullptr) {
    std::rethrow_exception(failure);
  }
  return produced;
}

bool Scheduler::idle() const { return impl_->waiting.empty() && impl_->running.empty(); }

bool Scheduler::finished(uint64_t id) const { return std::as_const(*impl_).find(id).finished; }

std::vector<int32_t> Scheduler::take_output(uint64_t id) {
  Sequence& sequence = impl_->find(id);
  if (!sequence.finished) {
    throw Error("Scheduler: request " + std::to_string(id) + " is not finished");
  }
  std::vector<int32_t> output = std::move(sequence.output);
  impl_->sequences.erase(id);
  return output;
}

void Scheduler::cancel(uint64_t id) {
  Sequence& sequence = impl_->find(id);
  if (sequence.finished) {
    return;
  }
  impl_->finish(sequence);
  std::erase(impl_->waiting, id);
  std::erase(impl_->running, id);
}

void Scheduler::on_token(std::function<void(uint64_t id, int32_t token)> callback) {
  impl_->on_token = std::move(callback);
}

}  // namespace uinfer
