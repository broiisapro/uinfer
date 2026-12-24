#include <uinfer/metal.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <uinfer/config.h>
#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/quant.h>
#include <uinfer/safetensors.h>

#include "../../src/kernels/metal/metal_engine.h"
#include "../thresholds.h"

namespace {

using uinfer::metal::Buffer;
using uinfer::metal::Engine;
using uinfer::metal::WeightType;

const uinfer::KernelTable& Ref() { return *uinfer::kernels_for(uinfer::Backend::Ref); }

std::vector<float> Random(int64_t n, uint32_t seed, float low = -1.0f, float high = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(static_cast<size_t>(n));
  for (float& value : values) {
    value = dist(rng);
  }
  return values;
}

void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                const std::vector<double>& magnitude, double tolerance) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance * std::max(1.0, magnitude[i])) << "element " << i;
  }
}

const std::vector<std::pair<int, int>> kShapes = {{1, 1},   {1, 15},    {3, 17},    {5, 4},
                                                  {17, 17}, {896, 896}, {896, 4864}};

void GemvF32() {
  uinfer::ThreadPool pool(4);
  for (const auto& [m, k] : kShapes) {
    for (const bool with_bias : {true, false}) {
      SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(k));
      const auto w = Random(int64_t{m} * k, 1);
      const auto x = Random(k, 2);
      const auto bias = Random(m, 3);
      const float* b = with_bias ? bias.data() : nullptr;
      std::vector<float> want(static_cast<size_t>(m)), got(want.size());
      std::vector<double> magnitude(want.size());
      Ref().gemv_f32(w.data(), x.data(), b, want.data(), m, k, pool);
      uinfer::metal_gemv_f32(w.data(), x.data(), b, got.data(), m, k);
      for (int r = 0; r < m; ++r) {
        for (int j = 0; j < k; ++j) {
          magnitude[static_cast<size_t>(r)] +=
              std::fabs(double{w[static_cast<size_t>(r) * k + j]} * x[j]);
        }
      }
      ExpectNear(got, want, magnitude, uinfer::thresholds::KERNEL_REL_TOL);
    }
  }
}

void GemvQ8() {
  uinfer::ThreadPool pool(4);
  for (const auto& [m, k] : kShapes) {
    SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(k));
    std::vector<int8_t> q(static_cast<size_t>(m) * k);
    std::mt19937 rng(4);
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = static_cast<int8_t>(i % 7 == 0 ? (i % 2 == 0 ? 127 : -127)
                                            : static_cast<int>(rng() % 255) - 127);
    }
    const auto scale = Random(m, 5, 0.001f, 0.02f);
    const auto x = Random(k, 6);
    const auto bias = Random(m, 7);
    uinfer::QMatrix8 w;
    w.q = q.data();
    w.scale = scale.data();
    w.rows = m;
    w.cols = k;
    std::vector<float> want(static_cast<size_t>(m)), got(want.size());
    std::vector<double> magnitude(want.size());
    Ref().gemv_q8(w, x.data(), bias.data(), want.data(), pool);
    uinfer::metal_gemv_q8(w, x.data(), bias.data(), got.data());
    for (int r = 0; r < m; ++r) {
      for (int j = 0; j < k; ++j) {
        magnitude[static_cast<size_t>(r)] +=
            std::fabs(double{x[j]} * q[static_cast<size_t>(r) * k + j] * scale[r]);
      }
    }
    ExpectNear(got, want, magnitude, uinfer::thresholds::INT8_KERNEL_REL_TOL);
  }
}

void RmsNorm() {
  for (const int n : {1, 3, 16, 17, 896, 4864}) {
    for (const float size : {1.0f, 0.0f, 1e-3f, 1e18f}) {
      SCOPED_TRACE("n=" + std::to_string(n) + " size=" + std::to_string(size));
      auto x = Random(n, 8);
      for (float& value : x) {
        value *= size;
      }
      const auto w = Random(n, 9);
      std::vector<float> want(x.size()), got(x.size());
      Ref().rmsnorm(x.data(), w.data(), want.data(), n, 1e-6f);
      uinfer::metal_rmsnorm(x.data(), w.data(), got.data(), n, 1e-6f);
      ExpectNear(got, want, std::vector<double>(x.size()), uinfer::thresholds::KERNEL_REL_TOL);
    }
  }
}

void Rope() {
  for (const int heads : {1, 2, 14}) {
    for (const int head_dim : {2, 6, 64, 128}) {
      const auto cos = Random(head_dim / 2, 10);
      const auto sin = Random(head_dim / 2, 11);
      auto want = Random(int64_t{heads} * head_dim, 12);
      auto got = want;
      Ref().rope(want.data(), heads, head_dim, 7, cos.data(), sin.data());
      uinfer::metal_rope(got.data(), heads, head_dim, cos.data(), sin.data());
      ExpectNear(got, want, std::vector<double>(got.size()), uinfer::thresholds::KERNEL_REL_TOL);
    }
  }
}

void SiluMul() {
  for (const int n : {0, 1, 17, 4864}) {
    auto gate = Random(n, 13, -8.0f, 8.0f);
    const auto up = Random(n, 14, -2.0f, 2.0f);
    if (n > 2) {
      gate[0] = -200.0f;
      gate[1] = 200.0f;
    }
    std::vector<float> want(gate.size()), got(gate.size());
    std::vector<double> magnitude(gate.size());
    Ref().silu_mul(gate.data(), up.data(), want.data(), n);
    uinfer::metal_silu_mul(gate.data(), up.data(), got.data(), n);
    for (size_t i = 0; i < want.size(); ++i) {
      magnitude[i] = std::fabs(want[i]);
    }
    ExpectNear(got, want, magnitude, uinfer::thresholds::KERNEL_REL_TOL);
  }
}

void Attention() {
  for (const auto& [heads, kv_heads] : {std::pair{1, 1}, {4, 2}, {14, 2}}) {
    for (const int positions : {1, 2, 31, 33, 700}) {
      SCOPED_TRACE(std::to_string(heads) + " heads, " + std::to_string(positions) + " positions");
      constexpr int kDim = 64;
      const auto q = Random(int64_t{heads} * kDim, 15, -3.0f, 3.0f);
      const auto k = Random(int64_t{kv_heads} * positions * kDim, 16, -3.0f, 3.0f);
      const auto v = Random(int64_t{kv_heads} * positions * kDim, 17);
      std::vector<float> want(static_cast<size_t>(heads) * kDim), got(want.size());
      std::vector<float> scores(static_cast<size_t>(positions));
      for (int h = 0; h < heads; ++h) {
        const size_t at =
            static_cast<size_t>(h / (heads / kv_heads)) * static_cast<size_t>(positions) * kDim;
        for (int p = 0; p < positions; ++p) {
          scores[static_cast<size_t>(p)] =
              Ref().dot(q.data() + h * kDim, k.data() + at + p * kDim, kDim) / 8.0f;
        }
        Ref().softmax(scores.data(), positions);
        for (int p = 0; p < positions; ++p) {
          Ref().axpy(scores[static_cast<size_t>(p)], v.data() + at + p * kDim,
                     want.data() + h * kDim, kDim);
        }
      }
      uinfer::metal_attention(q.data(), k.data(), v.data(), heads, kv_heads, kDim, positions,
                              got.data());
      ExpectNear(got, want, std::vector<double>(got.size()), uinfer::thresholds::KERNEL_REL_TOL);
    }
  }
}

struct KernelCase {
  const char* name;
  void (*check)();
};

class Metal : public testing::TestWithParam<KernelCase> {
 protected:
  void SetUp() override {
    if (!uinfer::metal_available()) {
      GTEST_SKIP() << "this system has no Metal device";
    }
  }
};

TEST_P(Metal, KernelsMatchRef) { GetParam().check(); }

INSTANTIATE_TEST_SUITE_P(
    Each, Metal,
    testing::Values(KernelCase{"gemv_f32", GemvF32}, KernelCase{"gemv_q8", GemvQ8},
                    KernelCase{"rmsnorm", RmsNorm}, KernelCase{"rope", Rope},
                    KernelCase{"silu_mul", SiluMul}, KernelCase{"attention", Attention}),
    [](const testing::TestParamInfo<KernelCase>& info) { return std::string(info.param.name); });

class MetalDevice : public testing::Test {
 protected:
  void SetUp() override {
    if (!uinfer::metal_available()) {
      GTEST_SKIP() << "this system has no Metal device";
    }
  }
};

// The matrix product for several tokens, in every weight format. The weights are
// multiples of 1/64, which all formats hold exactly, so all must give one answer.
TEST_F(MetalDevice, MatmulMatchesRefInEveryFormat) {
  Engine& engine = uinfer::metal::require_engine();
  uinfer::ThreadPool pool(4);
  for (const auto& [m, k] : {std::pair{1, 1}, {3, 5}, {7, 18}, {64, 64}, {130, 257}}) {
    std::vector<int8_t> q(static_cast<size_t>(m) * k);
    std::mt19937 rng(18);
    for (int8_t& value : q) {
      value = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    }
    const std::vector<float> scale(static_cast<size_t>(m), 0.015625f);
    std::vector<float> f32(q.size());
    std::vector<uint16_t> f16(q.size()), bf16(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
      f32[i] = static_cast<float>(q[i]) * 0.015625f;
      f16[i] = uinfer::f32_to_f16(f32[i]);
      bf16[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(f32[i]) >> 16);
    }
    const auto bias = Random(m, 19);
    const Buffer bias_buffer = engine.make_buffer(bias.data(), bias.size() * 4);
    for (const int n : {1, 3, 4, 9}) {
      SCOPED_TRACE(std::to_string(n) + " tokens, " + std::to_string(m) + "x" + std::to_string(k));
      const auto x = Random(int64_t{n} * k, 20);
      std::vector<float> want(static_cast<size_t>(n) * m), first;
      Ref().gemm_f32(x.data(), f32.data(), bias.data(), want.data(), n, m, k, pool);
      const Buffer in = engine.make_buffer(x.data(), x.size() * 4);
      for (const WeightType type :
           {WeightType::F32, WeightType::F16, WeightType::Bf16, WeightType::Q8}) {
        SCOPED_TRACE("weight type " + std::to_string(static_cast<int>(type)));
        uinfer::metal::Matrix w;
        w.type = type;
        w.rows = static_cast<uint32_t>(m);
        w.cols = static_cast<uint32_t>(k);
        w.w = type == WeightType::F32    ? engine.make_buffer(f32.data(), f32.size() * 4)
              : type == WeightType::F16  ? engine.make_buffer(f16.data(), f16.size() * 2)
              : type == WeightType::Bf16 ? engine.make_buffer(bf16.data(), bf16.size() * 2)
                                         : engine.make_buffer(q.data(), q.size());
        if (type == WeightType::Q8) {
          w.scale = engine.make_buffer(scale.data(), scale.size() * 4);
        }
        const Buffer out = engine.make_buffer(want.size() * 4);
        Engine::Pass pass(engine);
        pass.matmul(w, in.get(), 0, bias_buffer.get(), out.get(), static_cast<uint32_t>(n));
        pass.finish();
        std::vector<float> got(want.size());
        std::memcpy(got.data(), out->contents(), got.size() * 4);
        ExpectNear(got, want, std::vector<double>(got.size(), k),
                   uinfer::thresholds::KERNEL_REL_TOL);
        if (type == WeightType::F32) {
          first = got;
        }
        EXPECT_EQ(std::memcmp(got.data(), first.data(), got.size() * 4), 0);
      }
    }
  }
}

// A long product followed by a tiny sum that reads it: without a barrier the sum
// runs first and sees zeros.
TEST_F(MetalDevice, CallsSeeTheResultsBeforeThem) {
  Engine& engine = uinfer::metal::require_engine();
  constexpr uint32_t kCols = 1 << 20;
  const std::vector<float> ones(size_t{4} * kCols, 1.0f), zeros(4, 0.0f);
  uinfer::metal::Matrix w;
  w.w = engine.make_buffer(ones.data(), ones.size() * 4);
  w.rows = 4;
  w.cols = kCols;
  const Buffer x = engine.make_buffer(ones.data(), size_t{kCols} * 4);
  const Buffer y = engine.make_buffer(zeros.data(), zeros.size() * 4);
  const Buffer sum = engine.make_buffer(zeros.data(), zeros.size() * 4);
  Engine::Pass pass(engine);
  pass.matmul(w, x.get(), 0, nullptr, y.get(), 1);
  pass.add(sum.get(), y.get(), 4);
  pass.finish();
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(static_cast<const float*>(sum->contents())[i], static_cast<float>(kCols)) << i;
  }
}

class MetalModel : public MetalDevice {
 protected:
  static uinfer::Weights Load(bool q8) {
    const std::filesystem::path dir = std::filesystem::path(UINFER_FIXTURES_DIR) / "tiny-qwen2";
    return uinfer::Weights::from_safetensors(
        uinfer::SafetensorsFile::open(dir / "model.safetensors"),
        uinfer::ModelConfig::from_json(dir / "config.json"), q8);
  }

  static std::vector<int32_t> Tokens(int n) {
    std::mt19937 rng(21);
    std::vector<int32_t> tokens(static_cast<size_t>(n));
    for (int32_t& token : tokens) {
      token = static_cast<int32_t>(rng() % 512);
    }
    return tokens;
  }

  static std::vector<float> Run(uinfer::MetalForward& model, std::span<const int32_t> tokens,
                                int pos0) {
    std::vector<float> logits(tokens.size() * 512);
    model.forward(tokens, pos0, logits, true);
    return logits;
  }
};

// 300 tokens cross two block boundaries.
TEST_F(MetalModel, ForwardMatchesRef) {
  for (const bool q8 : {false, true}) {
    SCOPED_TRACE(q8 ? "int8" : "f32");
    const auto tokens = Tokens(300);
    uinfer::LoadOptions options;
    options.backend = uinfer::Backend::Ref;
    options.quant = q8 ? uinfer::LoadOptions::Quant::Int8 : uinfer::LoadOptions::Quant::F32;
    options.max_seq = 512;
    const auto cpu = uinfer::Qwen2Model::from_weights(Load(q8), options);
    uinfer::KVCache cache(cpu->config(), 512);
    std::vector<float> want(tokens.size() * 512);
    cpu->forward(tokens, 0, cache, want, true);

    const auto gpu = uinfer::MetalForward::create(Load(q8), 512);
    const auto got = Run(*gpu, tokens, 0);
    EXPECT_EQ(gpu->size(), 300);
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(double{got[i]} - want[i]));
    }
    EXPECT_LE(worst, uinfer::thresholds::METAL_MAX_ABS);
    RecordProperty("max_abs_diff", std::to_string(worst));
  }
}

// bf16 weights run like the same values stored as f32, bit for bit, and like ref.
TEST_F(MetalModel, Bf16MatchesTheSameWeightsInF32) {
  uinfer::Weights f32 = Load(false);
  uinfer::Weights bf16 = f32;
  bf16.quant = uinfer::LoadOptions::Quant::Bf16;
  const auto round = [](std::vector<float>& from, uinfer::BF16Matrix& to, int64_t cols) {
    to = uinfer::to_bf16_matrix(from.data(),
                                static_cast<int>(static_cast<int64_t>(from.size()) / cols),
                                static_cast<int>(cols));
    for (size_t i = 0; i < from.size(); ++i) {
      from[i] = std::bit_cast<float>(static_cast<uint32_t>(to.w[i]) << 16);
    }
  };
  const int64_t hidden = f32.config.hidden;
  const int64_t q_dim = int64_t{f32.config.n_heads} * f32.config.head_dim;
  round(f32.embed, bf16.bf_embed, hidden);
  bf16.embed.clear();
  for (size_t l = 0; l < f32.layers.size(); ++l) {
    uinfer::LayerWeights& from = f32.layers[l];
    uinfer::LayerWeights& to = bf16.layers[l];
    round(from.wq, to.bf_wq, hidden);
    round(from.wk, to.bf_wk, hidden);
    round(from.wv, to.bf_wv, hidden);
    round(from.wo, to.bf_wo, q_dim);
    round(from.w_gate, to.bf_gate, hidden);
    round(from.w_up, to.bf_up, hidden);
    round(from.w_down, to.bf_down, f32.config.intermediate);
    for (auto* unused : {&to.wq, &to.wk, &to.wv, &to.wo, &to.w_gate, &to.w_up, &to.w_down}) {
      unused->clear();
    }
  }
  const auto tokens = Tokens(140);
  const auto got = Run(*uinfer::MetalForward::create(bf16, 512), tokens, 0);
  const auto same = Run(*uinfer::MetalForward::create(f32, 512), tokens, 0);
  EXPECT_EQ(std::memcmp(got.data(), same.data(), got.size() * 4), 0);

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.max_seq = 512;
  const auto cpu = uinfer::Qwen2Model::from_weights(std::move(f32), options);
  uinfer::KVCache cache(cpu->config(), 512);
  std::vector<float> want(got.size());
  cpu->forward(tokens, 0, cache, want, true);
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    worst = std::max(worst, std::fabs(double{got[i]} - want[i]));
  }
  EXPECT_LE(worst, uinfer::thresholds::METAL_MAX_ABS);
}

// Damaged weights must not look like a valid result.
TEST_F(MetalModel, NanInAWeightReachesEveryLogit) {
  auto weights = Load(false);
  weights.layers[0].wq[0] = std::numeric_limits<float>::quiet_NaN();
  const auto logits = Run(*uinfer::MetalForward::create(weights, 512), Tokens(3), 0);
  EXPECT_TRUE(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isnan(v); }));
}

TEST_F(MetalDevice, RmsNormKeepsNan) {
  const std::vector<float> w(20, 0.5f);
  for (const size_t broken : {size_t{1}, size_t{20}}) {
    std::vector<float> x(20, 1.0f), y(20);
    std::fill_n(x.begin(), broken, std::numeric_limits<float>::quiet_NaN());
    uinfer::metal_rmsnorm(x.data(), w.data(), y.data(), 20, 1e-6f);
    EXPECT_TRUE(std::all_of(y.begin(), y.end(), [](float v) { return std::isnan(v); })) << broken;
  }
}

// One token at a time, all at once, and the last position only: the same bits.
TEST_F(MetalModel, StepsMatchOnePass) {
  const auto tokens = Tokens(140);
  const auto weights = Load(false);
  const auto whole = uinfer::MetalForward::create(weights, 512);
  const auto want = Run(*whole, tokens, 0);
  const auto steps = uinfer::MetalForward::create(weights, 512);
  std::vector<float> last(512);
  steps->forward(std::span(tokens).first(130), 0, last);
  EXPECT_EQ(std::memcmp(last.data(), want.data() + 129 * 512, 512 * 4), 0);
  for (int pos = 130; pos < 140; ++pos) {
    steps->forward(std::span(tokens).subspan(static_cast<size_t>(pos), 1), pos, last);
    EXPECT_EQ(std::memcmp(last.data(), want.data() + pos * 512, 512 * 4), 0) << pos;
  }
}

TEST_F(MetalModel, TruncateMatchesFreshRun) {
  const auto weights = Load(false);
  const auto tokens = Tokens(60);
  auto other = tokens;
  std::reverse(other.begin(), other.end());
  const auto model = uinfer::MetalForward::create(weights, 512);
  Run(*model, tokens, 0);
  model->truncate(20);
  EXPECT_EQ(model->size(), 20);
  const auto got = Run(*model, std::span(other).subspan(20), 20);

  auto joined = tokens;
  std::copy(other.begin() + 20, other.end(), joined.begin() + 20);
  const auto fresh = uinfer::MetalForward::create(weights, 512);
  const auto want = Run(*fresh, joined, 0);
  EXPECT_EQ(std::memcmp(got.data(), want.data() + 20 * 512, got.size() * 4), 0);
}

TEST_F(MetalModel, RejectsBadCallsAndKeepsTheCache) {
  const auto model = uinfer::MetalForward::create(Load(false), 8);
  const auto tokens = Tokens(9);
  std::vector<float> logits(9 * 512);
  EXPECT_THROW(model->forward({}, 0, logits), uinfer::Error);
  EXPECT_THROW(model->forward(tokens, 0, logits), uinfer::Error);
  EXPECT_THROW(model->forward(std::span(tokens).first(2), 1, logits), uinfer::Error);
  EXPECT_THROW(model->forward(std::span(tokens).first(2), 0, std::span(logits).first(9)),
               uinfer::Error);
  EXPECT_THROW(model->forward(std::vector<int32_t>{512}, 0, logits), uinfer::Error);
  EXPECT_THROW(model->truncate(1), uinfer::Error);
  EXPECT_EQ(model->size(), 0);
  EXPECT_THROW(uinfer::MetalForward::create(Load(false), 0), uinfer::Error);
  auto odd = Load(false);
  odd.config.head_dim = 15;
  try {
    uinfer::MetalForward::create(odd, 8);
    ADD_FAILURE() << "an odd head_dim was accepted";
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find("head_dim must be even"), std::string::npos);
  }
  auto dot = Load(true);
  dot.quant = uinfer::LoadOptions::Quant::Int8Dot;
  EXPECT_THROW(uinfer::MetalForward::create(dot, 8), uinfer::Error);
}

}  // namespace
