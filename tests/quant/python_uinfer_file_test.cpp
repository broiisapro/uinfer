// The int4 `.uinfer` file written by Python (python/uinfer_validate/gptq.py,
// see int4_fixtures.py): read_uinfer must accept it, and its matrices must be
// the ones quantize_rows_q4_rtn makes from the same checkpoint.

#include <uinfer/format.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

#include <uinfer/model.h>
#include <uinfer/quant.h>
#include <uinfer/safetensors.h>

namespace {

void ExpectRounded(const std::string& name, const std::vector<float>& weights, int cols,
                   const uinfer::Q4Matrix& read) {
  SCOPED_TRACE(name);
  ASSERT_EQ(read.cols, cols);
  ASSERT_EQ(read.group, 32);
  ASSERT_EQ(static_cast<size_t>(read.rows) * static_cast<size_t>(read.cols), weights.size());
  const uinfer::Q4Matrix expected =
      uinfer::quantize_rows_q4_rtn(weights.data(), read.rows, read.cols, read.group);
  EXPECT_EQ(read.q, expected.q);
  EXPECT_EQ(read.scale_f16, expected.scale_f16);
}

TEST(PythonUinferFile, MatchesTheRoundingInCpp) {
  const std::filesystem::path fixtures = UINFER_FIXTURES_DIR;
  const std::filesystem::path tiny = fixtures / "tiny-qwen2";
  const uinfer::ModelConfig config = uinfer::ModelConfig::from_json(tiny / "config.json");
  const uinfer::Weights f32 = uinfer::Weights::from_safetensors(
      uinfer::SafetensorsFile::open(tiny / "model.safetensors"), config, false);

  const uinfer::Weights read =
      uinfer::read_uinfer(fixtures / "int4" / "tiny-qwen2-int4-rtn.uinfer");

  EXPECT_EQ(read.quant, uinfer::LoadOptions::Quant::Int4Rtn);
  ExpectRounded("embed", f32.embed, config.hidden, read.q4_embed);
  EXPECT_EQ(read.final_norm, f32.final_norm);
  ASSERT_EQ(read.layers.size(), f32.layers.size());
  for (size_t index = 0; index < f32.layers.size(); ++index) {
    SCOPED_TRACE("layer " + std::to_string(index));
    const uinfer::LayerWeights& want = f32.layers[index];
    const uinfer::LayerWeights& got = read.layers[index];
    ExpectRounded("q", want.wq, config.hidden, got.q4_wq);
    ExpectRounded("k", want.wk, config.hidden, got.q4_wk);
    ExpectRounded("v", want.wv, config.hidden, got.q4_wv);
    ExpectRounded("o", want.wo, config.hidden, got.q4_wo);
    ExpectRounded("gate", want.w_gate, config.hidden, got.q4_gate);
    ExpectRounded("up", want.w_up, config.hidden, got.q4_up);
    ExpectRounded("down", want.w_down, config.intermediate, got.q4_down);
    EXPECT_EQ(got.bq, want.bq);
    EXPECT_EQ(got.bk, want.bk);
    EXPECT_EQ(got.bv, want.bv);
    EXPECT_EQ(got.attn_norm, want.attn_norm);
    EXPECT_EQ(got.mlp_norm, want.mlp_norm);
  }
}

}  // namespace
