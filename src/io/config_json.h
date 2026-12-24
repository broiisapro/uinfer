#pragma once

#include <string>

#include <uinfer/config.h>
#include <nlohmann/json.hpp>

namespace uinfer {

/// ModelConfig::from_json for a document that is already parsed. `source` says
/// where it came from and starts every error message.
ModelConfig ParseModelConfig(const nlohmann::json& document, const std::string& source);

}  // namespace uinfer
