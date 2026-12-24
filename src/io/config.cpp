#include <uinfer/config.h>

#include <fstream>
#include <limits>
#include <string>

#include <uinfer/error.h>
#include <nlohmann/json.hpp>

#include "config_json.h"

namespace uinfer {

namespace {

std::string ConfigError(const std::string& source, const std::string& detail) {
  return source + ": " + detail;
}

const nlohmann::json& RequireKey(const nlohmann::json& document, const std::string& source,
                                 const char* key) {
  const auto it = document.find(key);
  if (it == document.end()) {
    throw Error(ConfigError(source, "missing required key '" + std::string(key) + "'"));
  }
  return *it;
}

int RequirePositiveInt(const nlohmann::json& document, const std::string& source, const char* key) {
  const nlohmann::json& value = RequireKey(document, source, key);
  int64_t number = 0;
  if (value.is_number_unsigned()) {
    const uint64_t unsigned_number = value.get<uint64_t>();
    if (unsigned_number > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      throw Error(ConfigError(source, "key '" + std::string(key) + "' is too large"));
    }
    number = static_cast<int64_t>(unsigned_number);
  } else if (value.is_number_integer()) {
    number = value.get<int64_t>();
  } else {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be an integer"));
  }
  if (number <= 0) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be positive"));
  }
  if (number > std::numeric_limits<int>::max()) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' is too large"));
  }
  return static_cast<int>(number);
}

double RequirePositiveNumber(const nlohmann::json& document, const std::string& source,
                             const char* key) {
  const nlohmann::json& value = RequireKey(document, source, key);
  if (!value.is_number()) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be a number"));
  }
  const double number = value.get<double>();
  if (!(number > 0.0)) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be positive"));
  }
  return number;
}

// As above, for a value that is stored as f32: it must not become 0 or infinite.
float RequirePositiveFloat(const nlohmann::json& document, const std::string& source,
                           const char* key) {
  const double number = RequirePositiveNumber(document, source, key);
  if (number > std::numeric_limits<float>::max() || !(static_cast<float>(number) > 0.0f)) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' is out of range"));
  }
  return static_cast<float>(number);
}

bool RequireBool(const nlohmann::json& document, const std::string& source, const char* key) {
  const nlohmann::json& value = RequireKey(document, source, key);
  if (!value.is_boolean()) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be a boolean"));
  }
  return value.get<bool>();
}

// Phase 1 supports neither flag; anything but false (or absent) is rejected.
void RejectEnabledFlag(const nlohmann::json& document, const std::string& source, const char* key) {
  const auto it = document.find(key);
  if (it == document.end()) {
    return;
  }
  if (!it->is_boolean()) {
    throw Error(ConfigError(source, "key '" + std::string(key) + "' must be a boolean"));
  }
  if (it->get<bool>()) {
    throw Error(ConfigError(source, std::string(key) +
                                        " is not supported (Phase 1 supports neither sliding "
                                        "window nor mrope attention)"));
  }
}

}  // namespace

ModelConfig ParseModelConfig(const nlohmann::json& document, const std::string& source) {
  if (!document.is_object()) {
    throw Error(ConfigError(source, "top-level value must be an object"));
  }

  ModelConfig config;
  config.hidden = RequirePositiveInt(document, source, "hidden_size");
  config.intermediate = RequirePositiveInt(document, source, "intermediate_size");
  config.n_layers = RequirePositiveInt(document, source, "num_hidden_layers");
  config.n_heads = RequirePositiveInt(document, source, "num_attention_heads");
  config.n_kv_heads = RequirePositiveInt(document, source, "num_key_value_heads");
  config.vocab = RequirePositiveInt(document, source, "vocab_size");
  config.max_pos = RequirePositiveInt(document, source, "max_position_embeddings");
  config.rms_eps = RequirePositiveFloat(document, source, "rms_norm_eps");
  config.rope_theta = RequirePositiveNumber(document, source, "rope_theta");
  config.tied_embeddings = RequireBool(document, source, "tie_word_embeddings");

  if (config.n_heads % config.n_kv_heads != 0) {
    throw Error(ConfigError(source, "num_attention_heads (" + std::to_string(config.n_heads) +
                                        ") must be a multiple of num_key_value_heads (" +
                                        std::to_string(config.n_kv_heads) + ")"));
  }
  if (config.hidden % config.n_heads != 0) {
    throw Error(ConfigError(source, "hidden_size (" + std::to_string(config.hidden) +
                                        ") must be divisible by num_attention_heads (" +
                                        std::to_string(config.n_heads) + ")"));
  }
  config.head_dim = config.hidden / config.n_heads;

  RejectEnabledFlag(document, source, "use_sliding_window");
  RejectEnabledFlag(document, source, "use_mrope");
  return config;
}

ModelConfig ModelConfig::from_json(const std::filesystem::path& path) {
  const std::string source = "config '" + path.string() + "'";
  std::ifstream stream(path);
  if (!stream) {
    throw Error(ConfigError(source, "cannot open file"));
  }
  nlohmann::json document;
  try {
    stream >> document;
  } catch (const nlohmann::json::exception&) {
    throw Error(ConfigError(source, "malformed JSON"));
  }
  return ParseModelConfig(document, source);
}

}  // namespace uinfer
