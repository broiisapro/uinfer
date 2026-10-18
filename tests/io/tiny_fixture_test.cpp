#include <uinfer/safetensors.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <uinfer/config.h>
#include <uinfer/error.h>
#include <uinfer/npy.h>

namespace {

std::filesystem::path TinyFixture(const std::string& name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "tiny-qwen2" / name;
}

// HF Qwen2 naming and shapes derived from the fixture's config.json; the
// fixture is tied, so there is no lm_head.weight.
std::map<std::string, std::vector<int64_t>> ExpectedShapes(const uinfer::ModelConfig& config) {
  const int64_t hidden = config.hidden;
  const int64_t intermediate = config.intermediate;
  const int64_t vocab = config.vocab;
  const int64_t q_width = static_cast<int64_t>(config.n_heads) * config.head_dim;
  const int64_t kv_width = static_cast<int64_t>(config.n_kv_heads) * config.head_dim;

  std::map<std::string, std::vector<int64_t>> shapes;
  shapes["model.embed_tokens.weight"] = {vocab, hidden};
  for (int layer = 0; layer < config.n_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    shapes[prefix + ".input_layernorm.weight"] = {hidden};
    shapes[prefix + ".self_attn.q_proj.weight"] = {q_width, hidden};
    shapes[prefix + ".self_attn.q_proj.bias"] = {q_width};
    shapes[prefix + ".self_attn.k_proj.weight"] = {kv_width, hidden};
    shapes[prefix + ".self_attn.k_proj.bias"] = {kv_width};
    shapes[prefix + ".self_attn.v_proj.weight"] = {kv_width, hidden};
    shapes[prefix + ".self_attn.v_proj.bias"] = {kv_width};
    shapes[prefix + ".self_attn.o_proj.weight"] = {hidden, q_width};
    shapes[prefix + ".post_attention_layernorm.weight"] = {hidden};
    shapes[prefix + ".mlp.gate_proj.weight"] = {intermediate, hidden};
    shapes[prefix + ".mlp.up_proj.weight"] = {intermediate, hidden};
    shapes[prefix + ".mlp.down_proj.weight"] = {hidden, intermediate};
  }
  shapes["model.norm.weight"] = {hidden};
  return shapes;
}

int64_t CountParameters(const std::map<std::string, std::vector<int64_t>>& shapes) {
  int64_t total = 0;
  for (const auto& [name, shape] : shapes) {
    int64_t count = 1;
    for (const int64_t dim : shape) {
      count *= dim;
    }
    total += count;
  }
  return total;
}

}  // namespace

TEST(Safetensors, TinyFixtureMatchesNpy) {
  const uinfer::ModelConfig config = uinfer::ModelConfig::from_json(TinyFixture("config.json"));
  const uinfer::SafetensorsFile file =
      uinfer::SafetensorsFile::open(TinyFixture("model.safetensors"));
  const std::map<std::string, std::vector<int64_t>> expected = ExpectedShapes(config);

  std::vector<std::string> expected_names;
  expected_names.reserve(expected.size());
  for (const auto& [name, shape] : expected) {
    expected_names.push_back(name);
  }
  EXPECT_EQ(file.names(), expected_names);
  EXPECT_EQ(file.find("lm_head.weight"), nullptr);

  for (const auto& [name, shape] : expected) {
    SCOPED_TRACE(name);
    const uinfer::TensorView* view = file.find(name);
    ASSERT_NE(view, nullptr);
    EXPECT_EQ(view->dtype, uinfer::DType::BF16);
    EXPECT_EQ(view->shape, shape);

    std::vector<float> converted(static_cast<size_t>(view->numel()));
    uinfer::bf16_to_f32(reinterpret_cast<const uint16_t*>(view->data), converted.data(),
                        converted.size());
    const uinfer::NpyF32 golden = uinfer::read_npy_f32(TinyFixture("npy/" + name + ".npy"));
    ASSERT_EQ(golden.shape, shape);
    ASSERT_EQ(golden.data.size(), converted.size());
    // Bit-exact: the npy copies hold the BF16 values widened to f32.
    EXPECT_EQ(std::memcmp(golden.data.data(), converted.data(), converted.size() * sizeof(float)),
              0);
  }
}

TEST(Safetensors, TinyFixtureDtypesAreBf16) {
  const uinfer::SafetensorsFile file =
      uinfer::SafetensorsFile::open(TinyFixture("model.safetensors"));
  ASSERT_FALSE(file.names().empty());
  for (const std::string& name : file.names()) {
    const uinfer::TensorView* view = file.find(name);
    ASSERT_NE(view, nullptr);
    EXPECT_EQ(view->dtype, uinfer::DType::BF16) << name;
    EXPECT_EQ(view->nbytes, static_cast<size_t>(view->numel()) * sizeof(uint16_t)) << name;
  }
}

TEST(Safetensors, TinyFixtureParameterCount) {
  const uinfer::ModelConfig config = uinfer::ModelConfig::from_json(TinyFixture("config.json"));
  const uinfer::SafetensorsFile file =
      uinfer::SafetensorsFile::open(TinyFixture("model.safetensors"));

  int64_t from_file = 0;
  for (const std::string& name : file.names()) {
    from_file += file.find(name)->numel();
  }
  const int64_t from_config = CountParameters(ExpectedShapes(config));
  EXPECT_EQ(from_file, from_config);
  // The committed tiny fixture's documented total (seed 1234, tied LM head).
  EXPECT_EQ(from_file, 107072);
}
