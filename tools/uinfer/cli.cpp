#include "cli.h"
#include "../../src/model/weight_format.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <system_error>

#include <uinfer/error.h>
#include <uinfer/kernels.h>

namespace uinfer::cli {
namespace {

constexpr std::string_view kValuePrefix = "--";

std::string Trim(std::string_view text) {
  const size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) {
    return {};
  }
  const size_t last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

int ParseInt(std::string_view text, std::string_view name) {
  int value = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const std::from_chars_result result = std::from_chars(begin, end, value);
  if (text.empty() || result.ec != std::errc() || result.ptr != end) {
    throw UsageError("invalid value for '" + std::string(name) + "': '" + std::string(text) +
                     "' is not an integer");
  }
  return value;
}

double ParseDouble(std::string_view text, std::string_view name) {
  if (text.empty()) {
    throw UsageError("invalid value for '" + std::string(name) + "': empty number");
  }
  char* end = nullptr;
  const std::string copy(text);
  const double value = std::strtod(copy.c_str(), &end);
  if (end != copy.c_str() + copy.size() || !std::isfinite(value)) {
    throw UsageError("invalid value for '" + std::string(name) + "': '" + copy +
                     "' is not a finite number");
  }
  return value;
}

uint64_t ParseSeed(std::string_view text) {
  uint64_t value = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const std::from_chars_result result = std::from_chars(begin, end, value);
  if (text.empty() || result.ec != std::errc() || result.ptr != end) {
    throw UsageError("invalid value for '--seed': '" + std::string(text) +
                     "' is not an unsigned integer");
  }
  return value;
}

}  // namespace

CommandLine::CommandLine(std::span<const std::string> arguments,
                         std::initializer_list<std::string_view> value_options,
                         std::initializer_list<std::string_view> flag_options) {
  std::set<std::string> value_names;
  for (const std::string_view name : value_options) {
    value_names.insert(std::string(name));
  }
  std::set<std::string> flag_names;
  for (const std::string_view name : flag_options) {
    flag_names.insert(std::string(name));
  }

  for (size_t index = 0; index < arguments.size(); ++index) {
    std::string argument = arguments[index];
    if (argument.starts_with(kValuePrefix)) {
      argument.erase(0, kValuePrefix.size());
    } else if (argument.size() > 1 && argument.front() == '-') {
      argument.erase(0, 1);
    } else {
      throw UsageError("unexpected argument '" + argument + "'");
    }
    std::string value;
    bool has_inline_value = false;
    const size_t equals = argument.find('=');
    if (equals != std::string::npos) {
      value = argument.substr(equals + 1);
      argument.resize(equals);
      has_inline_value = true;
    }
    if (flag_names.contains(argument)) {
      if (has_inline_value) {
        throw UsageError("option '--" + argument + "' takes no value");
      }
      flags_.insert(argument);
      continue;
    }
    if (!value_names.contains(argument)) {
      throw UsageError("unknown option '--" + argument + "'");
    }
    if (!has_inline_value) {
      if (index + 1 >= arguments.size()) {
        throw UsageError("option '--" + argument + "' requires a value");
      }
      value = arguments[++index];
    }
    values_[argument] = value;
  }
}

bool CommandLine::Has(std::string_view name) const { return flags_.contains(std::string(name)); }

std::optional<std::string> CommandLine::Find(std::string_view name) const {
  const auto it = values_.find(std::string(name));
  if (it == values_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::string CommandLine::Require(std::string_view name) const {
  const std::optional<std::string> value = Find(name);
  if (!value.has_value()) {
    throw UsageError("option '--" + std::string(name) + "' is required");
  }
  return *value;
}

std::string QuantChoices() {
  const std::vector<LoadOptions::Quant>& quants = detail::AllQuants();
  std::string text;
  for (size_t index = 0; index < quants.size(); ++index) {
    if (index > 0) {
      text += index + 1 == quants.size() ? " or " : ", ";
    }
    text += quant_name(quants[index]);
  }
  return text;
}

LoadOptions::Quant ParseQuantOption(std::string_view text, const char* option) {
  const std::optional<LoadOptions::Quant> quant = parse_quant(text);
  if (!quant.has_value()) {
    throw UsageError("invalid value for '" + std::string(option) + "': '" + std::string(text) +
                     "' (expected " + QuantChoices() + ")");
  }
  return *quant;
}

ModelOptions ParseModelOptions(const CommandLine& command_line, bool require_model) {
  ModelOptions options;
  if (const std::optional<std::string> model = command_line.Find("model")) {
    options.model = *model;
  }
  if (const std::optional<std::string> tokenizer = command_line.Find("tokenizer")) {
    options.tokenizer = *tokenizer;
  }
  if (require_model && options.model.empty()) {
    throw UsageError("option '--model' is required");
  }
  if (const std::optional<std::string> backend = command_line.Find("backend")) {
    const std::optional<Backend> parsed = parse_backend(*backend);
    if (!parsed.has_value()) {
      throw UsageError("invalid value for '--backend': '" + *backend +
                       "' (expected ref, neon, accelerate, avx2, sme, metal or auto)");
    }
    options.backend = *parsed;
  }
  if (const std::optional<std::string> quant = command_line.Find("quant")) {
    options.quant = ParseQuantOption(*quant);
  } else if (detail::IsUinferFile(options.model)) {
    options.quant = detail::ReadUinferQuant(options.model);
  }
  if (options.quant != LoadOptions::Quant::F32 && options.backend == Backend::Accelerate) {
    const std::string subject = command_line.Find("quant").has_value()
                                    ? std::string("--quant ") + quant_name(options.quant) + " is"
                                    : "'" + options.model.string() + "' holds " +
                                          quant_name(options.quant) + " weights, which are";
    throw UsageError(subject + " not supported by the accelerate backend (it runs f32 only)");
  }
  if (const std::optional<std::string> threads = command_line.Find("threads")) {
    options.threads = ParseInt(*threads, "--threads");
    if (options.threads < 0) {
      throw UsageError("invalid value for '--threads': must be >= 0");
    }
  }
  if (const std::optional<std::string> efficiency = command_line.Find("threads-e")) {
    options.efficiency_threads = ParseCount(*efficiency, "--threads-e", 0);
  }
  if (const std::optional<std::string> schedule = command_line.Find("schedule")) {
    if (*schedule == "static") {
      options.schedule = Schedule::Static;
    } else if (*schedule == "dynamic") {
      options.schedule = Schedule::Dynamic;
    } else {
      throw UsageError("invalid value for '--schedule': '" + *schedule +
                       "' (expected static or dynamic)");
    }
  } else if (options.efficiency_threads > 0) {
    // Equal fixed shares would make the fast cores wait for the slow ones.
    options.schedule = Schedule::Dynamic;
  }
  if (const std::optional<std::string> max_seq = command_line.Find("max-seq")) {
    options.max_seq = ParseInt(*max_seq, "--max-seq");
    if (options.max_seq < 1) {
      throw UsageError("invalid value for '--max-seq': must be >= 1");
    }
  }
  return options;
}

std::vector<int32_t> ParseIds(std::string_view text) {
  std::vector<int32_t> ids;
  size_t start = 0;
  while (start <= text.size()) {
    const size_t comma = text.find(',', start);
    const std::string_view piece =
        comma == std::string_view::npos ? text.substr(start) : text.substr(start, comma - start);
    const std::string token = Trim(piece);
    if (!token.empty()) {
      int value = 0;
      const char* begin = token.data();
      const char* end = token.data() + token.size();
      const std::from_chars_result result = std::from_chars(begin, end, value);
      if (result.ec != std::errc() || result.ptr != end || value < 0) {
        throw UsageError("invalid token id in '--ids': '" + token + "'");
      }
      ids.push_back(static_cast<int32_t>(value));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  if (ids.empty()) {
    throw UsageError("option '--ids' must list at least one token id");
  }
  return ids;
}

LoadOptions ToLoadOptions(const ModelOptions& options) {
  LoadOptions load;
  load.backend = options.backend;
  load.quant = options.quant;
  load.threads = options.threads;
  load.efficiency_threads = options.efficiency_threads;
  load.schedule = options.schedule;
  load.max_seq = options.max_seq;
  return load;
}

std::unique_ptr<Qwen2Model> LoadModel(const ModelOptions& options) {
  return Qwen2Model::load(options.model, ToLoadOptions(options));
}

void RequireNpyTarget(const std::filesystem::path& path) {
  std::error_code ignored;
  if (!std::filesystem::is_regular_file(path, ignored) ||
      std::filesystem::file_size(path, ignored) == 0) {
    return;
  }
  constexpr std::string_view kMagic = "\x93NUMPY";
  char start[kMagic.size()] = {};
  std::ifstream input(path, std::ios::binary);
  if (!input.read(start, sizeof(start)) || std::string_view(start, sizeof(start)) != kMagic) {
    throw Error("'" + path.string() + "' exists and is not a .npy file, so it is not replaced");
  }
}

std::filesystem::path TokenizerFile(const ModelOptions& options) {
  std::filesystem::path folder = options.tokenizer;
  if (folder.empty()) {
    folder = detail::IsUinferFile(options.model) ? options.model.parent_path() : options.model;
  }
  return folder / "tokenizer.json";
}

Tokenizer LoadTokenizer(const ModelOptions& options) {
  const std::filesystem::path file = TokenizerFile(options);
  if (options.tokenizer.empty() && detail::IsUinferFile(options.model) &&
      !std::filesystem::exists(file)) {
    throw Error("no tokenizer.json next to '" + options.model.string() +
                "'; pass the model folder that has it with --tokenizer DIR");
  }
  return Tokenizer::from_file(file);
}

const char* ScheduleName(Schedule schedule) {
  return schedule == Schedule::Dynamic ? "dynamic" : "static";
}

std::string ResolvedBackend(const Qwen2Model& model) { return model.kernels().name; }

double ParseTemperature(std::string_view text) {
  const double value = ParseDouble(text, "--temp");
  if (value < 0.0) {
    throw UsageError("invalid value for '--temp': must be >= 0");
  }
  return value;
}

double ParseTopP(std::string_view text) {
  const double value = ParseDouble(text, "--top-p");
  if (value <= 0.0) {
    throw UsageError("invalid value for '--top-p': must be > 0");
  }
  return value;
}

int ParseCount(std::string_view text, std::string_view name, int minimum) {
  const int value = ParseInt(text, name);
  if (value < minimum) {
    throw UsageError("invalid value for '" + std::string(name) +
                     "': must be >= " + std::to_string(minimum));
  }
  return value;
}

uint64_t ParseSeedOption(std::string_view text) { return ParseSeed(text); }

}  // namespace uinfer::cli
