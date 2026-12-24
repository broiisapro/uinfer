#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/config.h>
#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/npy.h>
#include <uinfer/safetensors.h>

#include "../../src/model/qwen2_internal.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintDumpHelp() {
  std::printf(
      "Usage: uinfer dump-logits --model DIR --ids 1,2,3 --out FILE.npy [options]\n"
      "\n"
      "Writes float32 logits in NumPy .npy format: [1, vocab] (the last position)\n"
      "or [n, vocab] with --all. With --hidden DIR, writes DIR/hidden_<layer>.npy\n"
      "for every layer as float32 [n_positions, hidden]; layer 0 is the embedding\n"
      "output and the last layer the post-final-norm hidden state.\n"
      "\n"
      "Options:\n"
      "  --all            write every input position, not just the last one\n"
      "  --hidden DIR     also write per-layer hidden states\n"
      "  --backend B      ref, neon, accelerate, avx2, sme, metal or auto\n"
      "                   (default: auto)\n"
      "  --quant Q        weight format: f32, int8, int8-dot, int8-g32, int8-g64,\n"
      "                   int8-g128, bf16, int4 or int4-rtn (default: f32, or what\n"
      "                   a .uinfer file holds); see 'uinfer info'\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --threads-e N    extra threads for efficiency cores (default: 0)\n"
      "  --schedule S     static or dynamic (default: dynamic with --threads-e,\n"
      "                   else static); never changes any result\n"
      "  --max-seq L      KV cache capacity in positions (default: 2048)\n");
}

std::filesystem::path HiddenPath(const std::filesystem::path& directory, int layer) {
  char name[32] = {};
  std::snprintf(name, sizeof(name), "hidden_%02d.npy", layer);
  return directory / name;
}

}  // namespace

int RunDumpLogits(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "ids", "out", "hidden", "backend", "quant", "threads",
                                  "threads-e", "schedule", "max-seq"},
                                 {"all", "help"});
  if (command_line.Has("help")) {
    PrintDumpHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const std::vector<int32_t> ids = ParseIds(command_line.Require("ids"));
  const std::filesystem::path output = command_line.Require("out");
  const bool all_positions = command_line.Has("all");
  const std::optional<std::string> hidden_option = command_line.Find("hidden");

  // The internal forward state is the same path Qwen2Model::forward runs and
  // exposes the residual stream, which the public forward() does not.
  ModelConfig config = ModelConfig::from_json(options.model / "config.json");
  Weights weights;
  {
    SafetensorsFile file = SafetensorsFile::open(options.model / "model.safetensors");
    weights = Weights::from_safetensors(file, config, options.quant == LoadOptions::Quant::Int8);
  }
  LoadOptions load;
  load.backend = options.backend;
  load.quant = options.quant;
  load.threads = options.threads;
  load.max_seq = options.max_seq;
  std::shared_ptr<detail::ForwardState> state = detail::BuildForwardState(std::move(weights), load);

  const int n = static_cast<int>(ids.size());
  const int vocab = config.vocab;
  KVCache cache(detail::ForwardStateConfig(*state), options.max_seq);
  std::vector<float> logits(static_cast<size_t>(all_positions ? n : 1) * vocab);
  std::vector<float> hidden;
  std::vector<float>* hidden_output = hidden_option.has_value() ? &hidden : nullptr;
  detail::RunForward(*state, ids, 0, cache, logits, all_positions, hidden_output);

  write_npy_f32(output, logits, {all_positions ? n : 1, vocab});

  if (hidden_option.has_value()) {
    const std::filesystem::path hidden_directory = *hidden_option;
    std::error_code error;
    std::filesystem::create_directories(hidden_directory, error);
    if (error) {
      throw Error("cannot create hidden-state directory '" + hidden_directory.string() +
                  "': " + error.message());
    }
    const int layers = config.n_layers + 1;
    const int hidden_size = config.hidden;
    const int row_offset = all_positions ? 0 : n - 1;
    const int rows = all_positions ? n : 1;
    for (int layer = 0; layer < layers; ++layer) {
      const float* begin =
          hidden.data() + (static_cast<int64_t>(layer) * n + row_offset) * hidden_size;
      write_npy_f32(HiddenPath(hidden_directory, layer),
                    std::span<const float>(begin, rows * hidden_size), {rows, hidden_size});
    }
  }
  return 0;
}

}  // namespace uinfer::cli
