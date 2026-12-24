#include <uinfer/config.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>

#include "test_temp_dir.h"

namespace {

std::filesystem::path Fixture(const char* name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / name;
}

// The tiny Qwen2 values, all required keys present.
std::vector<std::pair<std::string, std::string>> BaseFields() {
  return {
      {"hidden_size", "64"},           {"intermediate_size", "128"},
      {"num_hidden_layers", "2"},      {"num_attention_heads", "4"},
      {"num_key_value_heads", "2"},    {"rms_norm_eps", "1e-06"},
      {"rope_theta", "1000000.0"},     {"vocab_size", "512"},
      {"tie_word_embeddings", "true"}, {"max_position_embeddings", "512"},
      {"use_sliding_window", "false"}, {"use_mrope", "false"},
  };
}

// The ten keys from_json requires; use_sliding_window / use_mrope are optional.
const std::vector<std::string>& RequiredKeys() {
  static const std::vector<std::string> keys = {
      "hidden_size",         "intermediate_size",
      "num_hidden_layers",   "num_attention_heads",
      "num_key_value_heads", "rms_norm_eps",
      "rope_theta",          "vocab_size",
      "tie_word_embeddings", "max_position_embeddings",
  };
  return keys;
}

std::string JsonConfig(const std::vector<std::pair<std::string, std::string>>& changes = {},
                       const std::string& omit = std::string()) {
  std::string text = "{\n";
  bool first = true;
  for (auto [key, value] : BaseFields()) {
    if (!omit.empty() && key == omit) {
      continue;
    }
    for (const auto& [changed_key, changed_value] : changes) {
      if (key == changed_key) {
        value = changed_value;
      }
    }
    if (!first) {
      text += ",\n";
    }
    first = false;
    text += "  \"" + key + "\": " + value;
  }
  text += "\n}\n";
  return text;
}

void WriteConfig(const std::filesystem::path& path, const std::string& text) {
  std::ofstream stream(path);
  stream << text;
}

void ExpectConfigError(const std::filesystem::path& path,
                       std::initializer_list<const char*> needles) {
  try {
    const uinfer::ModelConfig config = uinfer::ModelConfig::from_json(path);
    FAIL() << path << ": expected uinfer::Error, got hidden=" << config.hidden;
  } catch (const uinfer::Error& error) {
    const std::string message = error.what();
    for (const char* needle : needles) {
      EXPECT_NE(message.find(needle), std::string::npos) << message;
    }
  }
}

}  // namespace

TEST(Config, Qwen25_05B) {
  const uinfer::ModelConfig config =
      uinfer::ModelConfig::from_json(Fixture("qwen2.5-0.5b-config") / "config.json");
  EXPECT_EQ(config.hidden, 896);
  EXPECT_EQ(config.intermediate, 4864);
  EXPECT_EQ(config.n_layers, 24);
  EXPECT_EQ(config.n_heads, 14);
  EXPECT_EQ(config.n_kv_heads, 2);
  EXPECT_EQ(config.head_dim, 64);
  EXPECT_EQ(config.n_kv_groups(), 7);
  EXPECT_FLOAT_EQ(config.rms_eps, 1e-6f);
  EXPECT_DOUBLE_EQ(config.rope_theta, 1e6);
  EXPECT_EQ(config.vocab, 151936);
  EXPECT_TRUE(config.tied_embeddings);
  EXPECT_EQ(config.max_pos, 32768);
}

TEST(Config, TinyFixture) {
  const uinfer::ModelConfig config =
      uinfer::ModelConfig::from_json(Fixture("tiny-qwen2") / "config.json");
  EXPECT_EQ(config.hidden, 64);
  EXPECT_EQ(config.intermediate, 128);
  EXPECT_EQ(config.n_layers, 2);
  EXPECT_EQ(config.n_heads, 4);
  EXPECT_EQ(config.n_kv_heads, 2);
  EXPECT_EQ(config.head_dim, 16);
  EXPECT_EQ(config.n_kv_groups(), 2);
  EXPECT_FLOAT_EQ(config.rms_eps, 1e-6f);
  EXPECT_DOUBLE_EQ(config.rope_theta, 1e6);
  EXPECT_EQ(config.vocab, 512);
  EXPECT_TRUE(config.tied_embeddings);
  EXPECT_EQ(config.max_pos, 512);
}

TEST(Config, MissingKeyNamed) {
  const uinfer_test::TempDir dir;
  for (const std::string& key : RequiredKeys()) {
    const std::filesystem::path path = dir.path() / (key + ".json");
    WriteConfig(path, JsonConfig({}, key));
    ExpectConfigError(path, {key.c_str()});
  }
}

TEST(Config, RejectsSlidingWindow) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "sliding.json";
  WriteConfig(path, JsonConfig({{"use_sliding_window", "true"}}));
  ExpectConfigError(path, {"use_sliding_window"});
}

TEST(Config, RejectsMrope) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "mrope.json";
  WriteConfig(path, JsonConfig({{"use_mrope", "true"}}));
  ExpectConfigError(path, {"use_mrope"});
}

TEST(Config, RejectsBadHeadDivision) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "bad_heads.json";
  WriteConfig(path, JsonConfig({{"hidden_size", "63"}}));
  ExpectConfigError(path, {"num_attention_heads", "63"});
}

TEST(Config, RejectsBadKvDivision) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "bad_kv.json";
  // hidden 60 / heads 6 divides exactly, but 6 % 4 != 0.
  WriteConfig(path, JsonConfig({{"hidden_size", "60"},
                                {"num_attention_heads", "6"},
                                {"num_key_value_heads", "4"}}));
  ExpectConfigError(path, {"num_key_value_heads"});
}

TEST(Config, RejectsNonPositiveValue) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "zero.json";
  WriteConfig(path, JsonConfig({{"hidden_size", "0"}}));
  ExpectConfigError(path, {"hidden_size", "positive"});

  const std::filesystem::path negative = dir.path() / "negative.json";
  WriteConfig(negative, JsonConfig({{"rms_norm_eps", "-1e-6"}}));
  ExpectConfigError(negative, {"rms_norm_eps", "positive"});
}

TEST(Config, RejectsValuesOfTheWrongTypeOrSize) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "config.json";
  const auto expect = [&](const char* key, const char* value, const char* message) {
    SCOPED_TRACE(std::string(key) + " = " + value);
    WriteConfig(path, JsonConfig({{key, value}}));
    ExpectConfigError(path, {key, message});
  };
  // 2^32 + 512 would be 512 again in 32 bits.
  expect("vocab_size", "4294967808", "too large");
  expect("vocab_size", "18446744073709551615", "too large");
  expect("vocab_size", "512.0", "must be an integer");
  expect("rope_theta", "\"1e6\"", "must be a number");
  expect("tie_word_embeddings", "1", "must be a boolean");
  expect("use_sliding_window", "0", "must be a boolean");
  // Fine as doubles, but infinite and zero in the f32 that is stored.
  expect("rms_norm_eps", "1e300", "is out of range");
  expect("rms_norm_eps", "1e-300", "is out of range");
  WriteConfig(path, "{\"hidden_size\": ");
  ExpectConfigError(path, {"malformed JSON"});
}
