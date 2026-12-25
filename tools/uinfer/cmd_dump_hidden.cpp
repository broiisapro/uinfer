#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/npy.h>

#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintDumpHiddenHelp() {
  std::printf(
      "Usage: uinfer dump-hidden --model DIR (--ids 1,2,3 | --embeddings FILE.npy)\n"
      "                          --out FILE.npy [options]\n"
      "\n"
      "Writes the model's last hidden states, before the output layer, as float32\n"
      "[n, hidden] in NumPy .npy format.\n"
      "\n"
      "Options:\n"
      "  --tensor-prefix P  load the decoder that a larger checkpoint keeps under\n"
      "                     this name, for example model.language_model.\n"
      "  --embeddings FILE  float32 [n, hidden] vectors to start from instead of\n"
      "                     token ids\n"
      "  --backend B        ref, neon, accelerate, avx2, sme or auto\n"
      "                     (default: auto)\n"
      "  --quant Q          weight format; see 'uinfer info' (default: f32)\n"
      "  --threads K        worker threads, 0 = performance cores (default: 0)\n"
      "  --threads-e N      extra threads for efficiency cores (default: 0)\n"
      "  --schedule S       static or dynamic (default: dynamic with --threads-e,\n"
      "                     else static); never changes any result\n");
}

}  // namespace

int RunDumpHidden(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "tensor-prefix", "ids", "embeddings", "out", "backend",
                                  "quant", "threads", "threads-e", "schedule"},
                                 {"help"});
  if (command_line.Has("help")) {
    PrintDumpHiddenHelp();
    return 0;
  }
  const ModelOptions options = ParseModelOptions(command_line, true);
  const std::filesystem::path output = command_line.Require("out");
  const std::optional<std::string> ids_text = command_line.Find("ids");
  const std::optional<std::string> embeddings_file = command_line.Find("embeddings");
  if (ids_text.has_value() == embeddings_file.has_value()) {
    throw UsageError("give either '--ids' or '--embeddings'");
  }
  std::vector<int32_t> ids;
  NpyF32 embeddings;
  if (ids_text.has_value()) {
    ids = ParseIds(*ids_text);
  } else {
    embeddings = read_npy_f32(*embeddings_file);
  }

  RequireNpyTarget(output);
  std::error_code ignored;
  if (embeddings_file.has_value() &&
      std::filesystem::equivalent(*embeddings_file, output, ignored)) {
    throw Error("'--out' names the same file as '--embeddings'");
  }

  LoadOptions load = ToLoadOptions(options);
  load.tensor_prefix = command_line.Find("tensor-prefix").value_or("");
  const std::unique_ptr<Qwen2Model> model = Qwen2Model::load(options.model, load);
  const int64_t hidden = model->config().hidden;
  if (embeddings_file.has_value() &&
      (embeddings.shape.size() != 2 || embeddings.shape[1] != hidden)) {
    throw Error("'" + *embeddings_file + "' must hold [n, " + std::to_string(hidden) +
                "] values for this model");
  }
  const int64_t n = ids_text.has_value() ? static_cast<int64_t>(ids.size()) : embeddings.shape[0];
  if (n > model->config().max_pos) {
    throw Error("the input has " + std::to_string(n) + " positions, but the model has " +
                std::to_string(model->config().max_pos));
  }
  KVCache cache(model->config(), static_cast<int>(n));
  std::vector<float> states(static_cast<size_t>(n * hidden));
  if (ids_text.has_value()) {
    model->forward_hidden(ids, 0, cache, states);
  } else {
    model->forward_embeddings(embeddings.data, 0, cache, states);
  }
  write_npy_f32(output, states, {n, hidden});
  return 0;
}

}  // namespace uinfer::cli
