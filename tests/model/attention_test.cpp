#include <uinfer/model.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>

#include "../../src/model/qwen2_internal.h"
#include "../../src/model/rope_table.h"
#include "../thresholds.h"
#include "fixture.h"

namespace {

double MaxAbsDiff(const std::vector<float>& actual, const std::vector<float>& expected,
                  size_t offset, size_t count) {
  double max_diff = 0.0;
  for (size_t i = 0; i < count; ++i) {
    max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[offset + i]) -
                                            static_cast<double>(expected[offset + i])));
  }
  return max_diff;
}

/// Independent layer-0 recomputation: embedding, attention, o_proj and the
/// residual add, using the ref kernels directly. `mod_mapping` selects the
/// wrong GQA mapping (query head h reads KV head h % n_kv_heads) used to prove
/// the model's h / n_kv_groups mapping matters.
std::vector<float> ManualLayer0(const uinfer::Weights& weights, std::span<const int32_t> ids,
                                bool mod_mapping) {
  const uinfer::ModelConfig& config = weights.config;
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  uinfer::ThreadPool pool(1);
  const int n = static_cast<int>(ids.size());
  const int hidden = config.hidden;
  const int n_heads = config.n_heads;
  const int n_kv_heads = config.n_kv_heads;
  const int head_dim = config.head_dim;
  const int groups = config.n_kv_groups();
  const int q_dim = n_heads * head_dim;
  const int kv_dim = n_kv_heads * head_dim;
  const uinfer::LayerWeights& lw = weights.layers[0];
  const uinfer::RopeTable rope(config.max_pos, head_dim, config.rope_theta);

  std::vector<float> x(static_cast<size_t>(n) * hidden);
  std::vector<float> xn(static_cast<size_t>(n) * hidden);
  std::vector<float> q(static_cast<size_t>(n) * q_dim);
  std::vector<float> k(static_cast<size_t>(n) * kv_dim);
  std::vector<float> v(static_cast<size_t>(n) * kv_dim);
  std::vector<float> attn(static_cast<size_t>(n) * q_dim);
  std::vector<float> proj(static_cast<size_t>(n) * hidden);
  std::vector<float> scores(config.max_pos);

  for (int i = 0; i < n; ++i) {
    const float* row = weights.embed.data() + static_cast<int64_t>(ids[i]) * hidden;
    std::copy(row, row + hidden, x.data() + static_cast<int64_t>(i) * hidden);
  }
  for (int i = 0; i < n; ++i) {
    ref->rmsnorm(x.data() + static_cast<int64_t>(i) * hidden, lw.attn_norm.data(),
                 xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    ref->gemv_f32(lw.wq.data(), xn.data() + static_cast<int64_t>(i) * hidden, lw.bq.data(),
                  q.data() + static_cast<int64_t>(i) * q_dim, q_dim, hidden, pool);
    ref->gemv_f32(lw.wk.data(), xn.data() + static_cast<int64_t>(i) * hidden, lw.bk.data(),
                  k.data() + static_cast<int64_t>(i) * kv_dim, kv_dim, hidden, pool);
    ref->gemv_f32(lw.wv.data(), xn.data() + static_cast<int64_t>(i) * hidden, lw.bv.data(),
                  v.data() + static_cast<int64_t>(i) * kv_dim, kv_dim, hidden, pool);
  }
  for (int i = 0; i < n; ++i) {
    ref->rope(q.data() + static_cast<int64_t>(i) * q_dim, n_heads, head_dim, i, rope.cos(i),
              rope.sin(i));
    ref->rope(k.data() + static_cast<int64_t>(i) * kv_dim, n_kv_heads, head_dim, i, rope.cos(i),
              rope.sin(i));
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for (int i = 0; i < n; ++i) {
    const float* q_row = q.data() + static_cast<int64_t>(i) * q_dim;
    float* attn_row = attn.data() + static_cast<int64_t>(i) * q_dim;
    for (int h = 0; h < n_heads; ++h) {
      const int kv_head = mod_mapping ? h % n_kv_heads : h / groups;
      for (int t = 0; t <= i; ++t) {
        const float* k_row = k.data() + static_cast<int64_t>(t) * kv_dim + kv_head * head_dim;
        scores[static_cast<size_t>(t)] = ref->dot(q_row + h * head_dim, k_row, head_dim) * scale;
      }
      ref->softmax(scores.data(), i + 1);
      float* out = attn_row + h * head_dim;
      std::fill(out, out + head_dim, 0.0f);
      for (int t = 0; t <= i; ++t) {
        const float* v_row = v.data() + static_cast<int64_t>(t) * kv_dim + kv_head * head_dim;
        ref->axpy(scores[static_cast<size_t>(t)], v_row, out, head_dim);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    ref->gemv_f32(lw.wo.data(), attn.data() + static_cast<int64_t>(i) * q_dim, nullptr,
                  proj.data() + static_cast<int64_t>(i) * hidden, hidden, q_dim, pool);
    ref->axpy(1.0f, proj.data() + static_cast<int64_t>(i) * hidden,
              x.data() + static_cast<int64_t>(i) * hidden, hidden);
  }

  const int intermediate = config.intermediate;
  std::vector<float> gate(static_cast<size_t>(n) * intermediate);
  std::vector<float> up(static_cast<size_t>(n) * intermediate);
  std::vector<float> act(static_cast<size_t>(n) * intermediate);
  std::vector<float> down(static_cast<size_t>(n) * hidden);
  for (int i = 0; i < n; ++i) {
    ref->rmsnorm(x.data() + static_cast<int64_t>(i) * hidden, lw.mlp_norm.data(),
                 xn.data() + static_cast<int64_t>(i) * hidden, hidden, config.rms_eps);
    ref->gemv_f32(lw.w_gate.data(), xn.data() + static_cast<int64_t>(i) * hidden, nullptr,
                  gate.data() + static_cast<int64_t>(i) * intermediate, intermediate, hidden, pool);
    ref->gemv_f32(lw.w_up.data(), xn.data() + static_cast<int64_t>(i) * hidden, nullptr,
                  up.data() + static_cast<int64_t>(i) * intermediate, intermediate, hidden, pool);
    ref->silu_mul(gate.data() + static_cast<int64_t>(i) * intermediate,
                  up.data() + static_cast<int64_t>(i) * intermediate,
                  act.data() + static_cast<int64_t>(i) * intermediate, intermediate);
    ref->gemv_f32(lw.w_down.data(), act.data() + static_cast<int64_t>(i) * intermediate, nullptr,
                  down.data() + static_cast<int64_t>(i) * hidden, hidden, intermediate, pool);
    ref->axpy(1.0f, down.data() + static_cast<int64_t>(i) * hidden,
              x.data() + static_cast<int64_t>(i) * hidden, hidden);
  }
  return x;
}

}  // namespace

TEST(Attention, GqaHeadMapping) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const uinfer::ModelConfig config = fixture.weights.config;
  ASSERT_EQ(config.n_heads, 4);
  ASSERT_EQ(config.n_kv_heads, 2);
  const std::vector<int32_t>& ids = fixture.prompts[0];

  uinfer::Weights engine_weights = fixture.weights;
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::shared_ptr<uinfer::detail::ForwardState> state =
      uinfer::detail::BuildForwardState(std::move(engine_weights), options);

  uinfer::KVCache cache(config, 512);
  std::vector<float> logits(ids.size() * static_cast<size_t>(config.vocab));
  std::vector<float> captured;
  uinfer::detail::RunForward(*state, ids, 0, cache, logits, true, &captured);

  const size_t block = ids.size() * static_cast<size_t>(config.hidden);
  const std::vector<float> model_layer0(captured.begin() + static_cast<long>(block),
                                        captured.begin() + static_cast<long>(2 * block));

  const std::vector<float> correct = ManualLayer0(fixture.weights, ids, false);
  const std::vector<float> wrong = ManualLayer0(fixture.weights, ids, true);
  const double correct_diff = MaxAbsDiff(correct, model_layer0, 0, block);
  const double wrong_diff = MaxAbsDiff(wrong, model_layer0, 0, block);
  std::printf("[uinfer] Attention.GqaHeadMapping correct=%.3e mod_mapping=%.3e\n", correct_diff,
              wrong_diff);
  EXPECT_LE(correct_diff, 1e-5) << "h / n_kv_groups must reproduce the model's attention";
  EXPECT_GT(wrong_diff, 1e-3) << "h % n_kv_heads must not match the model's attention";
}

TEST(Attention, CausalMaskPrefill) {
  uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  const int vocab = fixture.weights.config.vocab;
  const std::vector<int32_t>& ids = fixture.prompts[0];

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.threads = 1;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model =
      uinfer::Qwen2Model::from_weights(std::move(fixture.weights), options);

  uinfer::KVCache prefill_cache(model->config(), 512);
  std::vector<float> all_logits(ids.size() * static_cast<size_t>(vocab));
  model->forward(ids, 0, prefill_cache, all_logits, true);

  double max_diff = 0.0;
  for (size_t length = 1; length <= ids.size(); ++length) {
    uinfer::KVCache prefix_cache(model->config(), 512);
    std::vector<float> prefix_logits(static_cast<size_t>(vocab));
    model->forward(std::span<const int32_t>(ids.data(), length), 0, prefix_cache, prefix_logits,
                   false);
    EXPECT_EQ(prefix_cache.size(), static_cast<int>(length));
    const size_t offset = (length - 1) * static_cast<size_t>(vocab);
    for (int k = 0; k < vocab; ++k) {
      const double expected = static_cast<double>(all_logits[offset + static_cast<size_t>(k)]);
      const double diff =
          std::fabs(static_cast<double>(prefix_logits[static_cast<size_t>(k)]) - expected);
      max_diff = std::max(max_diff, diff);
      EXPECT_LE(diff,
                uinfer::thresholds::CAUSAL_PREFILL_REL_TOL * std::max(1.0, std::fabs(expected)))
          << "prefix length " << length << " element " << k;
    }
  }
  std::printf("[uinfer] Attention.CausalMaskPrefill max|delta|=%.3e\n", max_diff);
}
