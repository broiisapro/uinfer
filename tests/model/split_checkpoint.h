#pragma once

// The tiny model cut into a checkpoint like that of a speech model: two
// decoders under their own names, next to tensors of other parts.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace uinfer::test {

inline constexpr const char* kFirstPrefix = "model.first.";
inline constexpr const char* kSecondPrefix = "model.second.";

/// Writes config.json and model.safetensors to `folder`. Layer 0 of the tiny
/// model becomes the first decoder, without a final norm; layer 1 and the norm
/// become the second. Both have the embedding. `extra` is the name of one more
/// tensor.
inline void WriteSplitCheckpoint(const std::filesystem::path& tiny,
                                 const std::filesystem::path& folder,
                                 const std::string& extra = "speech_head.weight") {
  std::ifstream input(tiny / "model.safetensors", std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(input)), {});
  uint64_t length = 0;
  if (file.size() < sizeof(length)) {
    throw std::runtime_error("cannot read the tiny model");
  }
  std::memcpy(&length, file.data(), sizeof(length));
  const nlohmann::json from = nlohmann::json::parse(file.substr(sizeof(length), length));
  const std::string bytes = file.substr(sizeof(length) + length);

  nlohmann::json header;
  std::string data;
  const auto add = [&](const std::string& name, const nlohmann::json& tensor) {
    const size_t begin = tensor["data_offsets"][0].get<size_t>();
    const size_t size = tensor["data_offsets"][1].get<size_t>() - begin;
    header[name] = {{"dtype", tensor["dtype"]},
                    {"shape", tensor["shape"]},
                    {"data_offsets", {data.size(), data.size() + size}}};
    data += bytes.substr(begin, size);
  };
  const std::string layers = "model.layers.";
  for (const auto& [name, tensor] : from.items()) {
    if (name.rfind(layers + "0.", 0) == 0) {
      add(kFirstPrefix + name.substr(std::strlen("model.")), tensor);
    } else if (name.rfind(layers + "1.", 0) == 0) {
      add(kSecondPrefix + ("layers.0." + name.substr(layers.size() + 2)), tensor);
    }
  }
  for (const char* prefix : {kFirstPrefix, kSecondPrefix}) {
    add(std::string(prefix) + "embed_tokens.weight", from["model.embed_tokens.weight"]);
  }
  add(std::string(kSecondPrefix) + "norm.weight", from["model.norm.weight"]);
  add(extra, from["model.norm.weight"]);

  std::string text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');
  length = text.size();
  std::filesystem::create_directories(folder);
  std::ofstream output(folder / "model.safetensors", std::ios::binary);
  output.write(reinterpret_cast<const char*>(&length), sizeof(length));
  output << text << data;

  // As in the real checkpoint, the number of layers fits neither decoder.
  nlohmann::json config = nlohmann::json::parse(std::ifstream(tiny / "config.json"));
  config["num_hidden_layers"] = 24;
  config["tie_word_embeddings"] = false;
  std::ofstream(folder / "config.json")
      << nlohmann::json{{"model_type", "speech"}, {"decoder_config", config}}.dump();
}

}  // namespace uinfer::test
