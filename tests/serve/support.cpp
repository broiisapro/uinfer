#include "support.h"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/paged_kv.h>

#include "../../src/runtime/chat_internal.h"
#include "../model/fixture.h"

namespace uinfer::test {

Tokenizer TinyTokenizer(int text_tokens) {
  static const nlohmann::json full = [] {
    std::ifstream input(std::filesystem::path(UINFER_FIXTURES_DIR) / "qwen2.5-tokenizer" /
                        "tokenizer.json");
    return nlohmann::json::parse(input);
  }();
  nlohmann::json small;
  for (const char* section : {"normalizer", "pre_tokenizer", "decoder"}) {
    small[section] = full.at(section);
  }
  small["model"] = {{"type", "BPE"}};
  nlohmann::json& vocab = small["model"]["vocab"] = nlohmann::json::object();
  for (const auto& [text, id] : full.at("model").at("vocab").items()) {
    if (id.get<int>() < text_tokens) {
      vocab[text] = id;
    }
  }
  // The ids after the 256 bytes are the results of the merges, in their order.
  const nlohmann::json& merges = full.at("model").at("merges");
  small["model"]["merges"] = nlohmann::json(merges.begin(), merges.begin() + (text_tokens - 256));
  int next = 509;
  for (const char* text : {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}) {
    small["added_tokens"].push_back({{"id", next++}, {"content", text}, {"special", true}});
  }

  std::string name = (std::filesystem::temp_directory_path() / "uinfer_serve_test_XXXXXX").string();
  const int file = ::mkstemp(name.data());
  if (file < 0) {
    throw std::runtime_error("mkstemp failed for " + name);
  }
  ::close(file);
  std::ofstream(name) << small.dump();
  Tokenizer tokenizer = Tokenizer::from_file(name);
  std::filesystem::remove(name);
  return tokenizer;
}

std::unique_ptr<Qwen2Model> TinyModel() {
  LoadOptions options;
  options.backend = Backend::Ref;
  options.threads = 1;
  return Qwen2Model::from_weights(LoadTinyFixture().weights, options);
}

Answer AnswerAlone(const Tokenizer& tokenizer, const std::string& user_message, int max_tokens,
                   const SamplerConfig& sampler) {
  const std::unique_ptr<Qwen2Model> model = TinyModel();
  PagedKVPool pool(model->config(), 32);
  Scheduler scheduler(*model, pool, 1);
  const std::vector<ChatMessage> messages = {{"user", user_message}};
  GenRequest request;
  request.prompt = tokenizer.encode(BuildChatPrompt(messages));
  request.max_new_tokens = max_tokens;
  request.sampler = sampler;
  request.stop_ids = {*tokenizer.special_id("<|im_end|>"), *tokenizer.special_id("<|endoftext|>")};
  Answer answer;
  answer.prompt_tokens = static_cast<int>(request.prompt.size());
  const std::vector<int32_t> stop_ids = request.stop_ids;
  const uint64_t id = scheduler.submit(std::move(request)).value();
  while (!scheduler.idle()) {
    scheduler.step();
  }
  std::vector<int32_t> tokens = scheduler.take_output(id);
  answer.completion_tokens = static_cast<int>(tokens.size());
  if (std::find(stop_ids.begin(), stop_ids.end(), tokens.back()) != stop_ids.end()) {
    tokens.pop_back();
  }
  answer.text = tokenizer.decode(tokens);
  return answer;
}

}  // namespace uinfer::test
