// Writing and reading `.uinfer` files. The layout checks and the damaged files
// take the file apart with the code in this test, following the description in
// uinfer/format.h, and not with anything the reader or the writer uses.

#include <uinfer/format.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <nlohmann/json.hpp>

#include "test_temp_dir.h"

namespace {

using Json = nlohmann::json;
using Quant = uinfer::LoadOptions::Quant;

// Fills a vector with every kind of bit pattern, NaNs included: a file format
// has to move bits, not values.
class Bits {
 public:
  template <typename T>
  std::vector<T> make(int64_t count) {
    std::vector<T> values(static_cast<size_t>(count));
    std::vector<unsigned char> bytes(values.size() * sizeof(T));
    for (unsigned char& byte : bytes) {
      state_ = state_ * 1664525u + 1013904223u;
      byte = static_cast<unsigned char>(state_ >> 24);
    }
    if (!bytes.empty()) {
      std::memcpy(values.data(), bytes.data(), bytes.size());
    }
    return values;
  }

 private:
  uint32_t state_ = 2026u;
};

int GroupFor(Quant quant) {
  switch (quant) {
    case Quant::Int8G32:
      return 32;
    case Quant::Int8G64:
    case Quant::Int4Rtn:
      return 64;
    case Quant::Int8G128:
    case Quant::Int4:
      return 128;
    default:
      return 0;
  }
}

uinfer::Weights MakeWeights(Quant quant, bool tied = true) {
  uinfer::Weights weights;
  uinfer::ModelConfig& config = weights.config;
  config.hidden = 128;
  config.intermediate = 256;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.head_dim = 32;
  config.vocab = 7;  // Odd, so that several blocks need padding.
  config.max_pos = 512;
  config.rms_eps = 1e-6f;
  config.rope_theta = 1000000.0;
  config.tied_embeddings = tied;
  weights.quant = quant;
  weights.is_q8 = std::string(uinfer::quant_name(quant)).starts_with("int8");

  Bits bits;
  const int group = GroupFor(quant);
  const auto matrix = [&](int rows, int cols, std::vector<float>& f32, uinfer::Q8Matrix& q8,
                          uinfer::Q4Matrix& q4, uinfer::BF16Matrix& bf16) {
    const int64_t elements = static_cast<int64_t>(rows) * cols;
    if (quant == Quant::F32) {
      f32 = bits.make<float>(elements);
    } else if (quant == Quant::Bf16) {
      bf16 = {bits.make<uint16_t>(elements), rows, cols};
    } else if (quant == Quant::Int4 || quant == Quant::Int4Rtn) {
      q4 = {bits.make<uint8_t>(elements / 2), bits.make<uint16_t>(elements / group), rows, cols,
            group};
    } else {
      q8 = {bits.make<int8_t>(elements), bits.make<float>(group == 0 ? rows : elements / group),
            rows, cols, group};
    }
  };
  matrix(config.vocab, 128, weights.embed, weights.q_embed, weights.q4_embed, weights.bf_embed);
  weights.final_norm = bits.make<float>(128);
  weights.layers.resize(2);
  for (uinfer::LayerWeights& layer : weights.layers) {
    layer.attn_norm = bits.make<float>(128);
    layer.mlp_norm = bits.make<float>(128);
    layer.bq = bits.make<float>(128);
    layer.bk = bits.make<float>(64);
    layer.bv = bits.make<float>(64);
    matrix(128, 128, layer.wq, layer.q_wq, layer.q4_wq, layer.bf_wq);
    matrix(64, 128, layer.wk, layer.q_wk, layer.q4_wk, layer.bf_wk);
    matrix(64, 128, layer.wv, layer.q_wv, layer.q4_wv, layer.bf_wv);
    matrix(128, 128, layer.wo, layer.q_wo, layer.q4_wo, layer.bf_wo);
    matrix(256, 128, layer.w_gate, layer.q_gate, layer.q4_gate, layer.bf_gate);
    matrix(256, 128, layer.w_up, layer.q_up, layer.q4_up, layer.bf_up);
    matrix(128, 256, layer.w_down, layer.q_down, layer.q4_down, layer.bf_down);
  }
  return weights;
}

// Int4 linears with the embedding in int8, one scale per row.
uinfer::Weights MakeInt8EmbeddingWeights(Quant quant, bool tied = true) {
  uinfer::Weights weights = MakeWeights(quant, tied);
  Bits bits;
  weights.q4_embed = {};
  weights.q_embed = {bits.make<int8_t>(7 * 128), bits.make<float>(7), 7, 128, 0};
  return weights;
}

template <typename T>
bool SameBits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool Same(const uinfer::Q8Matrix& a, const uinfer::Q8Matrix& b) {
  return a.rows == b.rows && a.cols == b.cols && a.group == b.group && SameBits(a.q, b.q) &&
         SameBits(a.scale, b.scale);
}

bool Same(const uinfer::Q4Matrix& a, const uinfer::Q4Matrix& b) {
  return a.rows == b.rows && a.cols == b.cols && a.group == b.group && SameBits(a.q, b.q) &&
         SameBits(a.scale_f16, b.scale_f16);
}

bool Same(const uinfer::BF16Matrix& a, const uinfer::BF16Matrix& b) {
  return a.rows == b.rows && a.cols == b.cols && SameBits(a.w, b.w);
}

void ExpectSameWeights(const uinfer::Weights& a, const uinfer::Weights& b) {
  EXPECT_EQ(a.config.hidden, b.config.hidden);
  EXPECT_EQ(a.config.intermediate, b.config.intermediate);
  EXPECT_EQ(a.config.n_layers, b.config.n_layers);
  EXPECT_EQ(a.config.n_heads, b.config.n_heads);
  EXPECT_EQ(a.config.n_kv_heads, b.config.n_kv_heads);
  EXPECT_EQ(a.config.head_dim, b.config.head_dim);
  EXPECT_EQ(a.config.vocab, b.config.vocab);
  EXPECT_EQ(a.config.max_pos, b.config.max_pos);
  EXPECT_EQ(a.config.rms_eps, b.config.rms_eps);
  EXPECT_EQ(a.config.rope_theta, b.config.rope_theta);
  EXPECT_EQ(a.config.tied_embeddings, b.config.tied_embeddings);
  EXPECT_EQ(a.is_q8, b.is_q8);
  EXPECT_TRUE(SameBits(a.embed, b.embed));
  EXPECT_TRUE(Same(a.q_embed, b.q_embed));
  EXPECT_TRUE(Same(a.q4_embed, b.q4_embed));
  EXPECT_TRUE(Same(a.bf_embed, b.bf_embed));
  EXPECT_TRUE(SameBits(a.final_norm, b.final_norm));
  ASSERT_EQ(a.layers.size(), b.layers.size());
  for (size_t i = 0; i < a.layers.size(); ++i) {
    SCOPED_TRACE("layer " + std::to_string(i));
    const uinfer::LayerWeights& x = a.layers[i];
    const uinfer::LayerWeights& y = b.layers[i];
    EXPECT_TRUE(SameBits(x.attn_norm, y.attn_norm) && SameBits(x.mlp_norm, y.mlp_norm));
    EXPECT_TRUE(SameBits(x.bq, y.bq) && SameBits(x.bk, y.bk) && SameBits(x.bv, y.bv));
    EXPECT_TRUE(SameBits(x.wq, y.wq) && Same(x.q_wq, y.q_wq) && Same(x.q4_wq, y.q4_wq) &&
                Same(x.bf_wq, y.bf_wq));
    EXPECT_TRUE(SameBits(x.wk, y.wk) && Same(x.q_wk, y.q_wk) && Same(x.q4_wk, y.q4_wk) &&
                Same(x.bf_wk, y.bf_wk));
    EXPECT_TRUE(SameBits(x.wv, y.wv) && Same(x.q_wv, y.q_wv) && Same(x.q4_wv, y.q4_wv) &&
                Same(x.bf_wv, y.bf_wv));
    EXPECT_TRUE(SameBits(x.wo, y.wo) && Same(x.q_wo, y.q_wo) && Same(x.q4_wo, y.q4_wo) &&
                Same(x.bf_wo, y.bf_wo));
    EXPECT_TRUE(SameBits(x.w_gate, y.w_gate) && Same(x.q_gate, y.q_gate) &&
                Same(x.q4_gate, y.q4_gate) && Same(x.bf_gate, y.bf_gate));
    EXPECT_TRUE(SameBits(x.w_up, y.w_up) && Same(x.q_up, y.q_up) && Same(x.q4_up, y.q4_up) &&
                Same(x.bf_up, y.bf_up));
    EXPECT_TRUE(SameBits(x.w_down, y.w_down) && Same(x.q_down, y.q_down) &&
                Same(x.q4_down, y.q4_down) && Same(x.bf_down, y.bf_down));
  }
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  EXPECT_TRUE(stream) << path;
  return std::string{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void WriteFile(const std::filesystem::path& path, const std::string& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream << bytes;
  stream.close();
  ASSERT_TRUE(stream) << path;
}

uint32_t U32At(const std::string& bytes, size_t offset) {
  uint32_t value = 0;
  for (size_t i = 4; i-- > 0;) {
    value = (value << 8) | static_cast<unsigned char>(bytes.at(offset + i));
  }
  return value;
}

std::string U32(uint32_t value) {
  std::string bytes;
  for (int i = 0; i < 4; ++i) {
    bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
  }
  return bytes;
}

size_t DataStart(const std::string& bytes) { return (12 + U32At(bytes, 8) + 63) / 64 * 64; }

// A file with its header taken apart, so that a test can change one thing.
struct Parts {
  Json header;
  std::string data;

  explicit Parts(const std::string& bytes)
      : header(Json::parse(bytes.substr(12, U32At(bytes, 8)))),
        data(bytes.substr(DataStart(bytes))) {}

  std::string join() const {
    const std::string text = header.dump();
    std::string bytes = "UINF" + U32(1) + U32(static_cast<uint32_t>(text.size())) + text;
    bytes.resize((bytes.size() + 63) / 64 * 64, '\0');
    return bytes + data;
  }

  Json& tensor(const std::string& name) {
    for (Json& entry : header["tensors"]) {
      if (entry["name"] == name) {
        return entry;
      }
    }
    throw std::runtime_error("no tensor " + name);
  }
};

void ExpectReadError(const std::filesystem::path& path, const std::vector<std::string>& needles) {
  try {
    uinfer::read_uinfer(path);
    FAIL() << "expected uinfer::Error";
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find(path.string()), std::string::npos) << message;
    for (const std::string& needle : needles) {
      EXPECT_NE(message.find(needle), std::string::npos)
          << "'" << needle << "' is not in: " << message;
    }
  }
}

size_t FilesIn(const std::filesystem::path& dir) {
  return static_cast<size_t>(std::distance(std::filesystem::directory_iterator(dir),
                                           std::filesystem::directory_iterator()));
}

const std::string kQ = "model.layers.0.self_attn.q_proj.weight";
const std::string kNorm = "model.norm.weight";
const std::string kEmbedding = "model.embed_tokens.weight";

class Convert : public ::testing::TestWithParam<Quant> {};

std::string QuantTestName(const ::testing::TestParamInfo<Quant>& param_info) {
  std::string name = uinfer::quant_name(param_info.param);
  std::replace(name.begin(), name.end(), '-', '_');
  return name;
}

// Each test changes a good int8-g32 file in one way.
class DamagedUinferFile : public ::testing::Test {
 protected:
  void SetUp() override {
    uinfer::write_uinfer(path_, MakeWeights(Quant::Int8G32), Quant::Int8G32);
    good_ = ReadFile(path_);
  }

  void ExpectError(const std::function<void(Parts&)>& damage,
                   const std::vector<std::string>& needles) {
    Parts parts(good_);
    damage(parts);
    WriteFile(path_, parts.join());
    ExpectReadError(path_, needles);
  }

  uinfer_test::TempDir dir_;
  std::filesystem::path path_ = dir_.path() / "model.uinfer";
  std::string good_;
};

}  // namespace

TEST_P(Convert, RoundTripBitExact) {
  const uinfer_test::TempDir dir;
  for (const bool tied : {true, false}) {
    SCOPED_TRACE(tied ? "tied" : "untied");
    const uinfer::Weights weights = MakeWeights(GetParam(), tied);
    const std::filesystem::path first = dir.path() / "first.uinfer";
    uinfer::write_uinfer(first, weights, GetParam());
    const uinfer::Weights loaded = uinfer::read_uinfer(first);
    EXPECT_EQ(loaded.quant, GetParam());
    ExpectSameWeights(weights, loaded);

    // Writing what was read gives the same file, byte for byte.
    const std::filesystem::path second = dir.path() / "second.uinfer";
    uinfer::write_uinfer(second, loaded, GetParam());
    EXPECT_TRUE(ReadFile(first) == ReadFile(second));
  }
  EXPECT_EQ(FilesIn(dir.path()), 2u);  // No temporary file is left behind.
}

TEST_P(Convert, LayoutIsTheDocumentedOne) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  const uinfer::Weights weights = MakeWeights(GetParam());
  uinfer::write_uinfer(path, weights, GetParam());
  const std::string bytes = ReadFile(path);
  ASSERT_GT(bytes.size(), 12u);
  EXPECT_EQ(bytes.substr(0, 4), "UINF");
  EXPECT_EQ(U32At(bytes, 4), 1u);

  const Parts parts(bytes);
  EXPECT_EQ(parts.header.at("quant"), uinfer::quant_name(GetParam()));
  EXPECT_EQ(parts.header.at("config").size(), 10u);
  EXPECT_EQ(parts.header.at("config").at("hidden_size"), 128);
  EXPECT_EQ(parts.header.at("config").at("tie_word_embeddings"), true);
  ASSERT_EQ(parts.header.at("tensors").size(), 2u + 2u * 12u);

  // Blocks follow each other in table order at multiples of 64, and every byte
  // that belongs to no block is zero.
  size_t cursor = 0;
  std::string padding = bytes.substr(12 + U32At(bytes, 8), DataStart(bytes) - 12 - U32At(bytes, 8));
  const auto block = [&](const Json& offset, const Json& size) {
    const size_t start = (cursor + 63) / 64 * 64;
    EXPECT_EQ(offset, start);
    ASSERT_LE(start, parts.data.size());
    padding += parts.data.substr(cursor, start - cursor);
    cursor = start + size.get<size_t>();
  };
  for (const Json& entry : parts.header.at("tensors")) {
    SCOPED_TRACE(entry.dump());
    EXPECT_EQ(entry.size(), 8u);
    block(entry.at("data_offset"), entry.at("data_bytes"));
    if (entry.at("scale_bytes") != 0) {
      block(entry.at("scale_offset"), entry.at("scale_bytes"));
    } else {
      EXPECT_EQ(entry.at("scale_offset"), 0);
    }
  }
  EXPECT_EQ(cursor, parts.data.size());
  EXPECT_EQ(padding.find_first_not_of('\0'), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(Formats, Convert,
                         ::testing::Values(Quant::F32, Quant::Int8, Quant::Int8Dot, Quant::Int8G32,
                                           Quant::Int8G64, Quant::Int8G128, Quant::Bf16,
                                           Quant::Int4, Quant::Int4Rtn),
                         QuantTestName);

TEST(UinferFile, BlocksHoldTheDocumentedBytes) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  const uinfer::Weights weights = MakeWeights(Quant::Int4);
  uinfer::write_uinfer(path, weights, Quant::Int4);
  Parts parts(ReadFile(path));

  const Json& entry = parts.tensor(kQ);
  EXPECT_EQ(entry.at("kind"), "q4_group");
  EXPECT_EQ(entry.at("shape"), (Json{128, 128}));
  EXPECT_EQ(entry.at("group"), 128);
  EXPECT_EQ(entry.at("data_bytes"), 128 * 64);
  EXPECT_EQ(entry.at("scale_bytes"), 128 * 2);
  const uinfer::Q4Matrix& matrix = weights.layers[0].q4_wq;
  EXPECT_EQ(std::memcmp(parts.data.data() + entry.at("data_offset").get<size_t>(), matrix.q.data(),
                        matrix.q.size()),
            0);
  EXPECT_EQ(std::memcmp(parts.data.data() + entry.at("scale_offset").get<size_t>(),
                        matrix.scale_f16.data(), matrix.scale_f16.size() * 2),
            0);

  const Json& norm = parts.tensor(kNorm);
  EXPECT_EQ(norm.at("kind"), "f32");
  EXPECT_EQ(norm.at("shape"), (Json{128}));
  EXPECT_EQ(norm.at("group"), 0);
  EXPECT_EQ(norm.at("data_bytes"), 512);
}

TEST(UinferFile, OneEmbeddingUnderTheRightName) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  for (const bool tied : {true, false}) {
    uinfer::write_uinfer(path, MakeWeights(Quant::Bf16, tied), Quant::Bf16);
    Parts parts(ReadFile(path));
    EXPECT_NO_THROW(parts.tensor(tied ? "model.embed_tokens.weight" : "lm_head.weight"));
    EXPECT_THROW(parts.tensor(tied ? "lm_head.weight" : "model.embed_tokens.weight"),
                 std::runtime_error);
  }
}

TEST(UinferFile, PerRowInt8CanBeEitherInt8Format) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  uinfer::write_uinfer(path, MakeWeights(Quant::Int8), Quant::Int8Dot);
  const uinfer::Weights loaded = uinfer::read_uinfer(path);
  EXPECT_EQ(loaded.quant, Quant::Int8Dot);
  EXPECT_TRUE(loaded.is_q8);
}

TEST(UinferFile, RefusedWeightsLeaveTheOldFileAlone) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  WriteFile(path, "old");
  const auto expect_error = [&path](const uinfer::Weights& weights, Quant quant,
                                    const std::string& needle) {
    try {
      uinfer::write_uinfer(path, weights, quant);
      FAIL() << "expected uinfer::Error with '" << needle << "'";
    } catch (const uinfer::Error& error) {
      EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
    }
  };

  expect_error(MakeWeights(Quant::Int4Rtn), Quant::Int4, "int4-rtn cannot be written as int4");
  expect_error(MakeWeights(Quant::F32), Quant::Int8, "f32 cannot be written as int8");

  uinfer::Weights weights = MakeWeights(Quant::Int8G32);
  weights.layers[1].q_up.scale.pop_back();
  expect_error(weights, Quant::Int8G32, "model.layers.1.mlp.up_proj.weight");

  weights = MakeWeights(Quant::Int8G32);
  weights.layers[0].q_wq.group = 64;
  expect_error(weights, Quant::Int8G32, "expected 32");

  weights = MakeWeights(Quant::Int4);
  weights.layers[0].q4_wo.group = 64;
  weights.layers[0].q4_wo.scale_f16.resize(256);
  expect_error(weights, Quant::Int4, "differs from the other tensors'");

  // Int4 takes its embedding from exactly one of two members.
  weights = MakeInt8EmbeddingWeights(Quant::Int4);
  weights.q4_embed = MakeWeights(Quant::Int4).q4_embed;
  expect_error(weights, Quant::Int4, "both in int4 and in int8");
  weights.q4_embed = {};
  weights.q_embed = {};
  expect_error(weights, Quant::Int4, "neither in int4 nor in int8");
  weights = MakeInt8EmbeddingWeights(Quant::Int4);
  weights.q_embed.group = 32;
  weights.q_embed.scale.resize(7 * 4);
  expect_error(weights, Quant::Int4, "expected 0");

  weights = MakeWeights(Quant::Bf16);
  std::swap(weights.layers[0].bf_gate.rows, weights.layers[0].bf_gate.cols);
  expect_error(weights, Quant::Bf16, "expected [256, 128]");

  weights = MakeWeights(Quant::F32);
  weights.layers.pop_back();
  expect_error(weights, Quant::F32, "1 layers");

  weights = MakeWeights(Quant::F32);
  weights.config.rms_eps = 0.0f;
  expect_error(weights, Quant::F32, "rms_norm_eps");

  EXPECT_EQ(ReadFile(path), "old");
  EXPECT_EQ(FilesIn(dir.path()), 1u);
}

TEST(UinferFile, WeightsTheReaderWouldRefuseAreNotWritten) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  const auto expect = [&](const uinfer::Weights& weights, const std::string& needle) {
    try {
      uinfer::write_uinfer(path, weights, Quant::Int8G32);
      ADD_FAILURE() << "expected uinfer::Error with '" << needle << "'";
    } catch (const uinfer::Error& error) {
      EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
    }
    EXPECT_EQ(FilesIn(dir.path()), 0u);
  };

  uinfer::Weights weights = MakeWeights(Quant::Int8G32);
  weights.config.head_dim = 16;
  expect(weights, "head_dim");

  weights = MakeWeights(Quant::Int8G32);
  weights.config.hidden = 132;
  weights.config.head_dim = 33;
  weights.q_embed.cols = 132;
  expect(weights, "132 columns are not a multiple of group 32");

  // The file has no place to say that the output layer is missing.
  weights = MakeWeights(Quant::Int8G32);
  weights.has_output_layer = false;
  expect(weights, "without an output layer");
}

TEST(UinferFile, AFailedWriteLeavesNothingBehind) {
  const uinfer_test::TempDir dir;
  const uinfer::Weights weights = MakeWeights(Quant::Int8);
  EXPECT_THROW(uinfer::write_uinfer(dir.path() / "missing" / "m.uinfer", weights, Quant::Int8),
               uinfer::Error);
  // The last step, the rename, can't replace a folder.
  const std::filesystem::path folder = dir.path() / "folder";
  std::filesystem::create_directory(folder);
  EXPECT_THROW(uinfer::write_uinfer(folder, weights, Quant::Int8), uinfer::Error);
  EXPECT_EQ(FilesIn(dir.path()), 1u);
}

TEST_F(DamagedUinferFile, TheTestCanRebuildAGoodFile) {
  WriteFile(path_, Parts(good_).join());
  ExpectSameWeights(MakeWeights(Quant::Int8G32), uinfer::read_uinfer(path_));
}

TEST_F(DamagedUinferFile, MissingOrNotAFile) {
  ExpectReadError(dir_.path() / "nothing.uinfer", {"cannot open"});
  ExpectReadError(dir_.path(), {"regular file"});
}

TEST_F(DamagedUinferFile, MagicAndVersion) {
  std::string bytes = good_;
  bytes[0] = 'X';
  WriteFile(path_, bytes);
  ExpectReadError(path_, {"magic"});
  for (const uint32_t version : {0u, 2u, 0x01000000u}) {
    WriteFile(path_, good_.substr(0, 4) + U32(version) + good_.substr(8));
    ExpectReadError(path_, {"version " + std::to_string(version)});
  }
}

TEST_F(DamagedUinferFile, CutOffAnywhere) {
  std::vector<size_t> lengths = {0, 1, 4, 8, 11, 12, 13, DataStart(good_), good_.size() - 1};
  for (size_t length = 14; length < good_.size(); length += good_.size() / 97) {
    lengths.push_back(length);
  }
  for (const size_t length : lengths) {
    SCOPED_TRACE("cut to " + std::to_string(length) + " of " + std::to_string(good_.size()));
    WriteFile(path_, good_.substr(0, length));
    ExpectReadError(path_, {});
  }
}

TEST_F(DamagedUinferFile, HeaderLength) {
  for (const uint32_t length : {0xFFFFFFFFu, static_cast<uint32_t>(good_.size() - 11)}) {
    WriteFile(path_, good_.substr(0, 8) + U32(length) + good_.substr(12));
    ExpectReadError(path_, {"cut off"});
  }
  WriteFile(path_, good_.substr(0, 8) + U32(0) + good_.substr(12));
  ExpectReadError(path_, {"JSON"});
  WriteFile(path_, good_.substr(0, 8) + U32(U32At(good_, 8) - 1) + good_.substr(12));
  ExpectReadError(path_, {"JSON"});
}

TEST_F(DamagedUinferFile, HeaderFields) {
  ExpectError([](Parts& p) { p.header = Json::array(); }, {"JSON object"});
  ExpectError([](Parts& p) { p.header.erase("config"); }, {"missing 'config'"});
  ExpectError([](Parts& p) { p.header.erase("quant"); }, {"missing 'quant'"});
  ExpectError([](Parts& p) { p.header.erase("tensors"); }, {"missing 'tensors'"});
  ExpectError([](Parts& p) { p.header["quant"] = 8; }, {"'quant' must be a string"});
  ExpectError([](Parts& p) { p.header["quant"] = "int3"; }, {"unknown quant 'int3'"});
  ExpectError([](Parts& p) { p.header["tensors"] = Json::object(); }, {"'tensors'", "array"});
  ExpectError([](Parts& p) { p.header["tensors"][0] = 1; }, {"'tensors'", "object"});
  ExpectError([](Parts& p) { p.header["config"] = 1; }, {"config", "object"});
  ExpectError([](Parts& p) { p.header["config"].erase("vocab_size"); }, {"vocab_size"});
  ExpectError([](Parts& p) { p.header["config"]["hidden_size"] = -128; }, {"hidden_size"});
}

TEST_F(DamagedUinferFile, ConfigThatAsksForTooMuch) {
  // A made-up count must fail before it is used to allocate anything.
  ExpectError([](Parts& p) { p.header["config"]["num_hidden_layers"] = 2147483647; },
              {"2147483647 layers"});
  ExpectError([](Parts& p) { p.header["config"]["num_hidden_layers"] = 3; },
              {"missing tensor 'model.layers.2."});
  ExpectError([](Parts& p) { p.header["config"]["num_hidden_layers"] = 1; },
              {"unexpected tensor 'model.layers.1."});
  ExpectError(
      [](Parts& p) {
        p.header["config"]["vocab_size"] = 2147483647;
        p.tensor("model.embed_tokens.weight")["shape"] = {2147483647, 128};
      },
      {"model.embed_tokens.weight", "past the end"});
  // 2^31-ish rows and columns: four bytes per element would overflow 64 bits.
  ExpectError(
      [](Parts& p) {
        p.header["config"]["vocab_size"] = 2147483647;
        p.header["config"]["hidden_size"] = 2147483584;
        p.header["config"]["num_attention_heads"] = 4;
        p.tensor("model.embed_tokens.weight")["shape"] = {2147483647, 2147483584};
      },
      {"model.embed_tokens.weight", "past the end"});
}

TEST_F(DamagedUinferFile, TensorTable) {
  ExpectError([](Parts& p) { p.header["tensors"].erase(1); }, {"missing tensor"});
  ExpectError([](Parts& p) { p.tensor(kQ)["name"] = "extra"; },
              {"missing tensor '" + kQ + "'", "unexpected tensor 'extra'"});
  ExpectError([](Parts& p) { p.header["tensors"].push_back(p.tensor(kQ)); }, {kQ, "listed twice"});
  for (const char* key :
       {"kind", "shape", "group", "data_offset", "data_bytes", "scale_offset", "scale_bytes"}) {
    ExpectError([key](Parts& p) { p.tensor(kQ).erase(key); },
                {kQ, "missing '" + std::string(key) + "'"});
    ExpectError([key](Parts& p) { p.tensor(kQ)[key] = nullptr; }, {kQ, key});
  }
  for (const char* key : {"group", "data_offset", "data_bytes", "scale_offset", "scale_bytes"}) {
    for (const Json& value : {Json(-64), Json(64.0), Json("64"), Json(18446744073709551615ull)}) {
      ExpectError([&](Parts& p) { p.tensor(kQ)[key] = value; }, {kQ, key, "non-negative integer"});
    }
  }
}

TEST_F(DamagedUinferFile, KindGroupAndShape) {
  ExpectError([](Parts& p) { p.tensor(kQ)["kind"] = "q8_row"; }, {kQ, "expected 'q8_group'"});
  ExpectError([](Parts& p) { p.tensor(kNorm)["kind"] = "bf16"; }, {kNorm, "expected 'f32'"});
  ExpectError([](Parts& p) { p.header["quant"] = "int8-g64"; }, {"expected 64"});
  ExpectError([](Parts& p) { p.tensor(kQ)["group"] = 64; }, {kQ, "expected 32"});
  ExpectError([](Parts& p) { p.tensor(kNorm)["group"] = 32; }, {kNorm, "expected 0"});
  ExpectError([](Parts& p) { p.tensor(kQ)["group"] = 4294967328ll; }, {kQ, "expected 32"});
  ExpectError([](Parts& p) { p.tensor(kQ)["shape"] = {128}; }, {kQ, "shape"});
  ExpectError([](Parts& p) { p.tensor(kQ)["shape"] = {64, 256}; }, {kQ, "shape"});
  ExpectError([](Parts& p) { p.tensor(kQ)["shape"] = {128, -128}; }, {kQ, "shape"});
}

TEST_F(DamagedUinferFile, OffsetsAndSizes) {
  const auto size = [this] { return Parts(good_).data.size(); };
  const int64_t past = static_cast<int64_t>((size() + 63) / 64 * 64);
  for (const std::string block : {"data", "scale"}) {
    const std::string offset = block + "_offset";
    const std::string bytes = block + "_bytes";
    ExpectError([&](Parts& p) { p.tensor(kQ)[offset] = past; }, {kQ, "past the end"});
    ExpectError([&](Parts& p) { p.tensor(kQ)[offset] = past - 64; }, {kQ, "past the end"});
    // The largest multiple of 64 a signed 64-bit integer holds: adding to it
    // must not wrap around to something small.
    ExpectError([&](Parts& p) { p.tensor(kQ)[offset] = 9223372036854775744ll; },
                {kQ, "past the end"});
    ExpectError([&](Parts& p) { p.tensor(kQ)[offset] = p.tensor(kQ)[offset].get<int64_t>() + 4; },
                {kQ, "multiple of 64"});
    ExpectError([&](Parts& p) { p.tensor(kQ)[bytes] = p.tensor(kQ)[bytes].get<int64_t>() + 1; },
                {kQ, bytes});
    ExpectError([&](Parts& p) { p.tensor(kQ)[bytes] = 0; }, {kQ, bytes});
  }
  ExpectError([](Parts& p) { p.tensor(kQ)["data_offset"] = 0; }, {"overlaps", kQ});
  ExpectError([](Parts& p) { p.tensor(kQ)["scale_offset"] = p.tensor(kQ)["data_offset"]; },
              {"overlaps", kQ});
  ExpectError([](Parts& p) { p.tensor(kNorm)["scale_offset"] = 64; }, {kNorm, "no scale block"});
  ExpectError([](Parts& p) { p.tensor(kNorm)["scale_bytes"] = 4; }, {kNorm, "no scale block"});
}

TEST(UinferFile, Int4GroupsMustAllBeEqual) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  uinfer::write_uinfer(path, MakeWeights(Quant::Int4), Quant::Int4);
  const std::string good = ReadFile(path);
  for (const int group : {0, 16, 256}) {
    Parts parts(good);
    parts.tensor(kQ)["group"] = group;
    WriteFile(path, parts.join());
    ExpectReadError(path, {kQ, "group " + std::to_string(group)});
  }
  Parts parts(good);
  parts.tensor(kQ)["group"] = 64;
  parts.tensor(kQ)["scale_bytes"] = 512;
  WriteFile(path, parts.join());
  ExpectReadError(path, {kQ, "differs from the other tensors'"});
}

TEST(UinferFile, Int4RoundTripWithInt8Embedding) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path first = dir.path() / "first.uinfer";
  const std::filesystem::path second = dir.path() / "second.uinfer";
  for (const Quant quant : {Quant::Int4, Quant::Int4Rtn}) {
    for (const bool tied : {true, false}) {
      SCOPED_TRACE(std::string(uinfer::quant_name(quant)) + (tied ? " tied" : " untied"));
      const uinfer::Weights weights = MakeInt8EmbeddingWeights(quant, tied);
      uinfer::write_uinfer(first, weights, quant);
      Parts parts(ReadFile(first));
      const Json& entry = parts.tensor(tied ? kEmbedding : "lm_head.weight");
      EXPECT_EQ(entry.at("kind"), "q8_row");
      EXPECT_EQ(entry.at("group"), 0);
      EXPECT_EQ(entry.at("data_bytes"), 7 * 128);
      EXPECT_EQ(entry.at("scale_bytes"), 7 * 4);
      EXPECT_EQ(parts.tensor(kQ).at("kind"), "q4_group");

      const uinfer::Weights loaded = uinfer::read_uinfer(first);
      EXPECT_EQ(loaded.quant, quant);
      EXPECT_FALSE(loaded.is_q8);
      ExpectSameWeights(weights, loaded);
      uinfer::write_uinfer(second, loaded, quant);
      EXPECT_TRUE(ReadFile(first) == ReadFile(second));
    }
  }
}

TEST(UinferFile, OnlyTheEmbeddingOfInt4MayBeInt8) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  uinfer::write_uinfer(path, MakeInt8EmbeddingWeights(Quant::Int4), Quant::Int4);
  const std::string good = ReadFile(path);
  const auto expect_error = [&](const std::string& bytes, const std::string& tensor,
                                const char* key, const Json& value, const std::string& needle) {
    Parts parts(bytes);
    parts.tensor(tensor)[key] = value;
    WriteFile(path, parts.join());
    ExpectReadError(path, {tensor, needle});
  };
  expect_error(good, kQ, "kind", "q8_row", "expected 'q4_group'");
  expect_error(good, kEmbedding, "kind", "q8_group", "expected 'q4_group' or 'q8_row'");
  expect_error(good, kEmbedding, "kind", "f32", "expected 'q4_group' or 'q8_row'");
  expect_error(good, kEmbedding, "group", 32, "expected 0");
  expect_error(good, kEmbedding, "scale_bytes", 14, "scale_bytes");

  // The linears still need one common group, whatever the embedding has.
  Parts parts(good);
  parts.tensor(kQ)["group"] = 64;
  parts.tensor(kQ)["scale_bytes"] = 512;
  WriteFile(path, parts.join());
  ExpectReadError(path, {"differs from the other tensors'"});

  // No other quant has the choice.
  uinfer::write_uinfer(path, MakeWeights(Quant::Int8G32), Quant::Int8G32);
  expect_error(ReadFile(path), kEmbedding, "kind", "q8_row", "expected 'q8_group'");
}

TEST_F(DamagedUinferFile, UnknownHeaderKeysAreIgnored) {
  Parts parts(good_);
  parts.header["note"] = "from a later writer";
  parts.tensor(kQ)["note"] = 1;
  WriteFile(path_, parts.join());
  ExpectSameWeights(MakeWeights(Quant::Int8G32), uinfer::read_uinfer(path_));
}

TEST_F(DamagedUinferFile, RandomHeaderDamageNeverCrashes) {
  // Most of these fail, a few still describe a valid file. Either is fine; what
  // counts is that nothing but uinfer::Error comes out and, in the sanitizer
  // build, that no byte outside a buffer is touched.
  const size_t header_end = 12 + U32At(good_, 8);
  uint32_t state = 77u;
  const auto next = [&state](size_t bound) {
    state = state * 1664525u + 1013904223u;
    return static_cast<size_t>(state >> 8) % bound;
  };
  int refused = 0;
  constexpr int kRounds = 400;
  for (int round = 0; round < kRounds; ++round) {
    std::string bytes = good_;
    for (size_t change = 0; change <= next(3); ++change) {
      const size_t at = 8 + next(header_end - 8);
      // Half the time a digit, which keeps the JSON valid more often.
      bytes[at] = static_cast<char>(next(2) == 0 ? '0' + next(10) : next(256));
    }
    WriteFile(path_, bytes);
    try {
      uinfer::read_uinfer(path_);
    } catch (const uinfer::Error&) {
      ++refused;
    }
  }
  EXPECT_GT(refused, kRounds / 2);
}
