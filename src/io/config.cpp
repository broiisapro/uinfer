#include <uinfer/config.h>

#include <fstream>
#include <limits>
#include <string>

#include <uinfer/error.h>
#include <nlohmann/json.hpp>

namespace uinfer {

namespace {

std::string ConfigError(const std::filesystem::path& path, const std::string& detail) {
  return "config '" + path.string() + "': " + detail;
}

const nlohmann::json& RequireKey(const nlohmann::json& document, const std::filesystem::path& path,
                                 const char* key) {
  const auto it = document.find(key);
  if (it == document.end()) {
    throw Error(ConfigError(path, "missing required key '" + std::string(key) + "'"));
  }
  return *it;
}

int RequirePositiveInt(const nlohmann::json& document, const std::filesystem::path& path,
                       const char* key) {
  const nlohmann::json& value = RequireKey(document, path, key);
  int64_t number = 0;
  if (value.is_number_unsigned()) {
    const uint64_t unsigned_number = value.get<uint64_t>();
    if (unsigned_number > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      throw Error(ConfigError(path, "key '" + std::string(key) + "' is too large"));
    }
    number = static_cast<int64_t>(unsigned_number);
  } else if (value.is_number_integer()) {
    number = value.get<int64_t>();
  } else {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be an integer"));
  }
  if (number <= 0) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be positive"));
  }
  if (number > std::numeric_limits<int>::max()) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' is too large"));
  }
  return static_cast<int>(number);
}

double RequirePositiveNumber(const nlohmann::json& document, const std::filesystem::path& path,
                             const char* key) {
  const nlohmann::json& value = RequireKey(document, path, key);
  if (!value.is_number()) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be a number"));
  }
  const double number = value.get<double>();
  if (!(number > 0.0)) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be positive"));
  }
  return number;
}

bool RequireBool(const nlohmann::json& document, const std::filesystem::path& path,
                 const char* key) {
  const nlohmann::json& value = RequireKey(document, path, key);
  if (!value.is_boolean()) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be a boolean"));
  }
  return value.get<bool>();
}

// Phase 1 supports neither flag; anything but false (or absent) is rejected.
void RejectEnabledFlag(const nlohmann::json& document, const std::filesystem::path& path,
                       const char* key) {
  const auto it = document.find(key);
  if (it == document.end()) {
    return;
  }
  if (!it->is_boolean()) {
    throw Error(ConfigError(path, "key '" + std::string(key) + "' must be a boolean"));
  }
  if (it->get<bool>()) {
    throw Error(ConfigError(path, std::string(key) +
                                      " is not supported (Phase 1 supports neither sliding "
                                      "window nor mrope attention)"));
  }
}

}  // namespace

ModelConfig ModelConfig::from_json(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw Error(ConfigError(path, "cannot open file"));
  }
  nlohmann::json document;
  try {
    stream >> document;
  } catch (const nlohmann::json::exception&) {
    throw Error(ConfigError(path, "malformed JSON"));
  }
  if (!document.is_object()) {
    throw Error(ConfigError(path, "top-level value must be an object"));
  }

  ModelConfig config;
  config.hidden = RequirePositiveInt(document, path, "hidden_size");
  config.intermediate = RequirePositiveInt(document, path, "intermediate_size");
  config.n_layers = RequirePositiveInt(document, path, "num_hidden_layers");
  config.n_heads = RequirePositiveInt(document, path, "num_attention_heads");
  config.n_kv_heads = RequirePositiveInt(document, path, "num_key_value_heads");
  config.vocab = RequirePositiveInt(document, path, "vocab_size");
  config.max_pos = RequirePositiveInt(document, path, "max_position_embeddings");
  config.rms_eps = static_cast<float>(RequirePositiveNumber(document, path, "rms_norm_eps"));
  config.rope_theta = RequirePositiveNumber(document, path, "rope_theta");
  config.tied_embeddings = RequireBool(document, path, "tie_word_embeddings");

  if (config.n_heads % config.n_kv_heads != 0) {
    throw Error(ConfigError(path, "num_attention_heads (" + std::to_string(config.n_heads) +
                                      ") must be a multiple of num_key_value_heads (" +
                                      std::to_string(config.n_kv_heads) + ")"));
  }
  if (config.hidden % config.n_heads != 0) {
    throw Error(ConfigError(path, "hidden_size (" + std::to_string(config.hidden) +
                                      ") must be divisible by num_attention_heads (" +
                                      std::to_string(config.n_heads) + ")"));
  }
  config.head_dim = config.hidden / config.n_heads;

  RejectEnabledFlag(document, path, "use_sliding_window");
  RejectEnabledFlag(document, path, "use_mrope");
  return config;
}

}  // namespace uinfer
