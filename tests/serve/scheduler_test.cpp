#include <uinfer/scheduler.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/paged_kv.h>

#include "../../src/runtime/generate_internal.h"
#include "../model/fixture.h"

namespace {

using uinfer::GenRequest;
using uinfer::PagedKVPool;
using uinfer::Scheduler;

std::unique_ptr<uinfer::Qwen2Model> TinyModel(int threads = 1) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = threads;
  return uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
}

GenRequest Request(std::vector<int32_t> prompt, int max_new_tokens) {
  GenRequest request;
  request.prompt = std::move(prompt);
  request.max_new_tokens = max_new_tokens;
  return request;
}

// The request on its own, on a contiguous cache, as `uinfer run` does it.
std::vector<int32_t> Alone(uinfer::Qwen2Model& model, const GenRequest& request) {
  uinfer::KVCache cache(model.config(),
                        static_cast<int>(request.prompt.size()) + request.max_new_tokens);
  uinfer::GenerateOptions options;
  options.max_new_tokens = request.max_new_tokens;
  options.sampler = request.sampler;
  options.stop_ids = request.stop_ids;
  return uinfer::Generate(model, cache, request.prompt, options).ids;
}

void RunToEnd(Scheduler& scheduler) {
  while (!scheduler.idle()) {
    ASSERT_GT(scheduler.step(), 0);
  }
  EXPECT_EQ(scheduler.step(), 0);
}

}  // namespace

TEST(Scheduler, PoolFullyFreed) {
  for (const int threads : {1, 4}) {
    const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel(threads);
    const int vocab = model->config().vocab;
    std::mt19937 random(5);
    const auto between = [&](int low, int high) {
      return low + static_cast<int>(random() % static_cast<unsigned>(high - low + 1));
    };
    std::vector<GenRequest> requests;
    for (int i = 0; i < 32; ++i) {
      std::vector<int32_t> prompt(static_cast<size_t>(between(1, 40)));
      for (int32_t& token : prompt) {
        token = between(0, vocab - 1);
      }
      GenRequest request = Request(std::move(prompt), between(1, 40));
      if (i % 2 == 1) {
        request.sampler = {.temperature = 0.9f, .top_p = 0.95f, .seed = static_cast<uint64_t>(i)};
      }
      if (i % 4 >= 2) {
        // A token this request really produces, so that it ends early.
        const std::vector<int32_t> tokens = Alone(*model, request);
        request.stop_ids = {tokens[tokens.size() / 2]};
      }
      requests.push_back(std::move(request));
    }

    // Too small for all of them at once: some have to be turned away and retried.
    PagedKVPool pool(model->config(), 36, 8);
    Scheduler scheduler(*model, pool, 6);
    std::map<uint64_t, std::vector<int32_t>> streamed;
    scheduler.on_token([&](uint64_t id, int32_t token) { streamed[id].push_back(token); });
    std::map<uint64_t, size_t> ids;
    size_t next = 0;
    int refused = 0;
    int largest_step = 0;
    while (next < requests.size() || !scheduler.idle()) {
      while (next < requests.size()) {
        const std::optional<uint64_t> id = scheduler.submit(requests[next]);
        if (!id.has_value()) {
          ++refused;
          break;
        }
        EXPECT_TRUE(ids.emplace(*id, next).second);
        ++next;
      }
      const int produced = scheduler.step();
      ASSERT_GT(produced, 0);
      largest_step = std::max(largest_step, produced);
    }
    EXPECT_GT(refused, 0);
    EXPECT_EQ(largest_step, 6);
    ASSERT_EQ(ids.size(), requests.size());

    for (const auto& [id, index] : ids) {
      const GenRequest& request = requests[index];
      ASSERT_TRUE(scheduler.finished(id));
      std::vector<int32_t> output = scheduler.take_output(id);
      EXPECT_EQ(output, Alone(*model, request)) << "request " << index;
      EXPECT_THROW(scheduler.finished(id), uinfer::Error);
      // The stream leaves out the stop token.
      if (!request.stop_ids.empty() && output.back() == request.stop_ids[0]) {
        output.pop_back();
      }
      EXPECT_EQ(streamed[id], output) << "request " << index;
    }
    EXPECT_EQ(pool.free_blocks(), pool.total_blocks());
  }
}

TEST(Scheduler, SubmitReservesTheWorstCase) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 4, 8);
  Scheduler scheduler(*model, pool, 4);
  // 8 + 9 - 1 = 16 positions: exactly two blocks each, though a prompt needs one.
  const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::optional<uint64_t> a = scheduler.submit(Request(prompt, 9));
  const std::optional<uint64_t> b = scheduler.submit(Request(prompt, 9));
  ASSERT_TRUE(a.has_value() && b.has_value());
  EXPECT_FALSE(scheduler.submit(Request({1}, 1)).has_value());
  EXPECT_EQ(pool.free_blocks(), 4) << "submit must not run the model";

  // Cancelling frees the reservation at once, waiting or running.
  scheduler.cancel(*b);
  EXPECT_TRUE(scheduler.finished(*b));
  EXPECT_TRUE(scheduler.take_output(*b).empty());
  EXPECT_EQ(scheduler.step(), 1);
  EXPECT_EQ(scheduler.step(), 1);
  EXPECT_EQ(pool.free_blocks(), 2);
  scheduler.cancel(*a);
  scheduler.cancel(*a);
  EXPECT_EQ(pool.free_blocks(), 4);
  EXPECT_TRUE(scheduler.idle());
  EXPECT_EQ(scheduler.take_output(*a).size(), 2u);
  EXPECT_TRUE(scheduler.submit(Request(prompt, 25)).has_value());
}

TEST(Scheduler, WaitingRequestsJoinInOrder) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 32, 8);
  Scheduler scheduler(*model, pool, 2);
  std::vector<uint64_t> started;
  std::set<uint64_t> seen;
  scheduler.on_token([&](uint64_t id, int32_t) {
    if (seen.insert(id).second) {
      started.push_back(id);
    }
  });
  std::vector<uint64_t> ids;
  for (const int length : {5, 2, 3, 1, 4}) {
    ids.push_back(scheduler.submit(Request({7, 8, 9}, length)).value());
  }
  EXPECT_EQ(scheduler.step(), 2);
  EXPECT_FALSE(scheduler.finished(ids[1]));
  EXPECT_THROW(scheduler.take_output(ids[1]), uinfer::Error);
  EXPECT_EQ(scheduler.step(), 2);
  EXPECT_TRUE(scheduler.finished(ids[1]));
  RunToEnd(scheduler);
  EXPECT_EQ(started, ids);
}

TEST(Scheduler, RequestsThatCanNeverRunAreErrors) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  const int vocab = model->config().vocab;
  const int max_pos = model->config().max_pos;
  PagedKVPool pool(model->config(), 4, 8);
  Scheduler scheduler(*model, pool, 2);
  EXPECT_THROW(scheduler.submit(Request({}, 1)), uinfer::Error);
  EXPECT_THROW(scheduler.submit(Request({1}, 0)), uinfer::Error);
  EXPECT_THROW(scheduler.submit(Request({vocab}, 1)), uinfer::Error);
  EXPECT_THROW(scheduler.submit(Request({-1}, 1)), uinfer::Error);
  EXPECT_THROW(scheduler.submit(Request({1}, max_pos + 1)), uinfer::Error);
  EXPECT_THROW(scheduler.submit(Request({1}, 33)), uinfer::Error);  // Five blocks.
  EXPECT_THROW(scheduler.finished(1), uinfer::Error);
  EXPECT_THROW(scheduler.cancel(1), uinfer::Error);
  EXPECT_TRUE(scheduler.idle());
  EXPECT_TRUE(scheduler.submit(Request({1}, 32)).has_value());

  EXPECT_THROW(Scheduler(*model, pool, 0), uinfer::Error);
  uinfer::ModelConfig other = model->config();
  other.n_kv_heads = 1;
  PagedKVPool wrong(other, 4, 8);
  EXPECT_THROW(Scheduler(*model, wrong, 1), uinfer::Error);
  // submit() counts on every block of the pool.
  PagedKVPool used(model->config(), 4, 8);
  const int block = used.alloc_block();
  EXPECT_THROW(Scheduler(*model, used, 1), uinfer::Error);
  used.free_block(block);
  EXPECT_NO_THROW(Scheduler(*model, used, 1));
}

TEST(Scheduler, FailingCallbackCostsNobodyElseATokenAndNothingIsRepeated) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 16, 8);
  Scheduler scheduler(*model, pool, 3);
  const std::vector<GenRequest> requests = {Request({3, 1, 4}, 6), Request({2, 7, 1}, 6),
                                            Request({5}, 4)};
  std::vector<uint64_t> ids;
  for (const GenRequest& request : requests) {
    ids.push_back(scheduler.submit(request).value());
  }
  std::map<uint64_t, std::vector<int32_t>> streamed;
  scheduler.on_token([&](uint64_t id, int32_t token) {
    streamed[id].push_back(token);
    if (id != ids[2]) {
      throw std::runtime_error(id == ids[0] ? "first" : "second");
    }
  });
  int failures = 0;
  while (!scheduler.idle()) {
    try {
      scheduler.step();
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ(error.what(), "first");
      ++failures;
    }
  }
  EXPECT_EQ(failures, 6);
  for (size_t i = 0; i < ids.size(); ++i) {
    const std::vector<int32_t> output = scheduler.take_output(ids[i]);
    EXPECT_EQ(output, Alone(*model, requests[i]));
    EXPECT_EQ(streamed[ids[i]], output);
  }
  EXPECT_EQ(pool.free_blocks(), pool.total_blocks());
}

// Something else takes the pool's blocks, which is not allowed, but makes the
// model fail at a known place.
TEST(Scheduler, StepCanBeRepeatedAfterThePromptOfAnotherRequestFailed) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 6, 8);
  Scheduler scheduler(*model, pool, 3);
  std::map<uint64_t, std::vector<int32_t>> streamed;
  scheduler.on_token([&](uint64_t id, int32_t token) { streamed[id].push_back(token); });
  const GenRequest ends = Request({3, 1, 4}, 2);
  const GenRequest fails = Request(std::vector<int32_t>(33, 5), 3);
  const uint64_t a = scheduler.submit(ends).value();
  EXPECT_EQ(scheduler.step(), 1);
  const uint64_t b = scheduler.submit(fails).value();
  std::vector<int> taken = {pool.alloc_block(), pool.alloc_block()};

  // `a` gets its last token in the step that fails, and only that one.
  for (int i = 0; i < 3; ++i) {
    EXPECT_THROW(scheduler.step(), uinfer::Error);
    EXPECT_TRUE(scheduler.finished(a));
    EXPECT_FALSE(scheduler.finished(b));
    EXPECT_EQ(pool.free_blocks(), 4);
  }
  EXPECT_EQ(streamed[a], Alone(*model, ends));
  EXPECT_EQ(scheduler.take_output(a), Alone(*model, ends));

  for (const int block : taken) {
    pool.free_block(block);
  }
  RunToEnd(scheduler);
  EXPECT_EQ(streamed[b], Alone(*model, fails));
  EXPECT_EQ(scheduler.take_output(b), Alone(*model, fails));
  EXPECT_EQ(pool.free_blocks(), pool.total_blocks());
}

TEST(Scheduler, RunningRequestsGetTheirTokensBeforeNewPromptsRun) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 32, 8);
  Scheduler scheduler(*model, pool, 3);
  const uint64_t running = scheduler.submit(Request({3, 1, 4}, 8)).value();
  scheduler.step();
  ASSERT_TRUE(scheduler.submit(Request(std::vector<int32_t>(40, 5), 2)).has_value());
  ASSERT_TRUE(scheduler.submit(Request(std::vector<int32_t>(40, 6), 2)).has_value());
  const int before = pool.free_blocks();
  std::vector<std::pair<uint64_t, int>> calls;  // With the blocks taken by then.
  scheduler.on_token(
      [&](uint64_t id, int32_t) { calls.emplace_back(id, before - pool.free_blocks()); });
  EXPECT_EQ(scheduler.step(), 3);
  EXPECT_EQ(calls, (std::vector<std::pair<uint64_t, int>>{
                       {running, 0}, {running + 1, 5}, {running + 2, 10}}));
}

TEST(Scheduler, DestructorAndFailingCallbackLoseNoBlocks) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 16, 8);
  {
    Scheduler scheduler(*model, pool, 2);
    const GenRequest request = Request({3, 1, 4, 1, 5}, 12);
    const uint64_t a = scheduler.submit(request).value();
    const uint64_t b = scheduler.submit(request).value();
    scheduler.on_token([](uint64_t, int32_t) { throw std::runtime_error("client gone"); });
    EXPECT_THROW(scheduler.step(), std::runtime_error);
    EXPECT_THROW(scheduler.step(), std::runtime_error);
    scheduler.on_token({});
    RunToEnd(scheduler);
    EXPECT_EQ(scheduler.take_output(a), Alone(*model, request));
    EXPECT_EQ(scheduler.take_output(b), Alone(*model, request));

    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(scheduler.submit(request).has_value());
    }
    scheduler.step();
    EXPECT_LT(pool.free_blocks(), pool.total_blocks());
  }
  EXPECT_EQ(pool.free_blocks(), pool.total_blocks());
}
