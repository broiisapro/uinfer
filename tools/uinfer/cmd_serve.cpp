#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include <uinfer/model.h>
#include <uinfer/serve.h>
#include <uinfer/tokenizer.h>

#include "../../src/model/weight_format.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintServeHelp() {
  std::printf(
      "Usage: uinfer serve --model DIR [options]\n"
      "\n"
      "OpenAI-compatible HTTP server: POST /v1/chat/completions, whole or streamed,\n"
      "and GET /v1/models. Requests that run at the same time share each decoding\n"
      "step. Stops on Ctrl-C or SIGTERM.\n"
      "\n"
      "Options:\n"
      "  --host H         address to listen on (default: 127.0.0.1, this machine\n"
      "                   only). There is no authentication.\n"
      "  --port P         TCP port, 0 = any free one (default: 8080)\n"
      "  --max-batch B    most sequences decoded together (default: 8)\n"
      "  --max-seq L      longest prompt and answer together, in positions\n"
      "                   (default: 2048)\n"
      "  --tokenizer DIR  folder with tokenizer.json (default: next to the weights)\n"
      "  --backend B      ref, neon, accelerate, avx2, sme or auto\n"
      "                   (default: auto)\n"
      "  --quant Q        weight format: f32, int8, int8-dot, int8-g32, int8-g64,\n"
      "                   int8-g128, bf16, int4 or int4-rtn (default: f32, or what\n"
      "                   a .uinfer file holds); see 'uinfer info'\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --threads-e N    extra threads for efficiency cores (default: 0)\n"
      "  --schedule S     static or dynamic (default: dynamic with --threads-e,\n"
      "                   else static); never changes any result\n");
}

// The name clients see: the model folder's, or the file's without its ending.
std::string ModelId(const std::filesystem::path& model) {
  std::filesystem::path path = std::filesystem::absolute(model).lexically_normal();
  if (!path.has_filename()) {
    path = path.parent_path();  // It ended in a slash.
  }
  const std::string name = (detail::IsUinferFile(model) ? path.stem() : path.filename()).string();
  return name.empty() ? "uinfer" : name;
}

}  // namespace

int RunServe(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "tokenizer", "backend", "quant", "threads", "threads-e",
                                  "schedule", "host", "port", "max-batch", "max-seq"},
                                 {"help"});
  if (command_line.Has("help")) {
    PrintServeHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  if (options.backend == Backend::Metal) {
    throw UsageError("serve does not support the metal backend, which runs one sequence at a time");
  }
  ServeOptions serve_options;
  serve_options.max_seq = options.max_seq;
  if (const std::optional<std::string> host = command_line.Find("host")) {
    if (host->empty()) {
      throw UsageError("invalid value for '--host': must not be empty");
    }
    serve_options.host = *host;
  }
  if (const std::optional<std::string> port = command_line.Find("port")) {
    serve_options.port = ParseCount(*port, "--port", 0);
    if (serve_options.port > 65535) {
      throw UsageError("invalid value for '--port': must be <= 65535");
    }
  }
  if (const std::optional<std::string> max_batch = command_line.Find("max-batch")) {
    serve_options.max_batch = ParseCount(*max_batch, "--max-batch", 1);
  }

  const std::unique_ptr<Qwen2Model> model = LoadModel(options);
  const Tokenizer tokenizer = LoadTokenizer(options);
  return serve(serve_options, *model, tokenizer, ModelId(options.model));
}

}  // namespace uinfer::cli
