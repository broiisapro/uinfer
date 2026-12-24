#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <uinfer/model.h>
#include <uinfer/tokenizer.h>

namespace uinfer::cli {

/// Version reported by `uinfer --version`, `uinfer info` and the records.
inline constexpr std::string_view kVersion = "0.1.0";

/// Exit code for invalid command-line input (unknown flag, bad value, missing
/// required option); runtime failures use 1.
inline constexpr int kUsageExit = 2;

/// Invalid command-line input. main() prints what() and exits with kUsageExit.
class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Parsed options shared by every model command.
struct ModelOptions {
  /// A model folder or a .uinfer file.
  std::filesystem::path model;
  /// Folder with tokenizer.json; empty means next to the weights.
  std::filesystem::path tokenizer;
  Backend backend = Backend::Auto;
  LoadOptions::Quant quant = LoadOptions::Quant::F32;
  int threads = 0;
  int efficiency_threads = 0;
  Schedule schedule = Schedule::Static;
  int max_seq = 2048;
};

/// A parsed command line: value options (`--name value`, `--name=value`) and
/// boolean flags (`--flag`). Unknown options and stray positional arguments
/// throw UsageError.
class CommandLine {
 public:
  CommandLine(std::span<const std::string> arguments,
              std::initializer_list<std::string_view> value_options,
              std::initializer_list<std::string_view> flag_options);

  bool Has(std::string_view name) const;
  std::optional<std::string> Find(std::string_view name) const;
  /// The option's value; throws UsageError when it is missing.
  std::string Require(std::string_view name) const;

 private:
  std::map<std::string, std::string> values_;
  std::set<std::string> flags_;
};

/// "f32, int8, ... or int4-rtn", for messages and help texts.
std::string QuantChoices();

/// Parses a --quant value; throws UsageError listing the choices.
LoadOptions::Quant ParseQuantOption(std::string_view text, const char* option = "--quant");

/// Parses --model/--tokenizer/--backend/--quant/--threads/--threads-e/--schedule/
/// --max-seq. Without --quant, a .uinfer model selects the format it holds.
/// Without --schedule, any --threads-e above 0 selects the dynamic schedule.
/// Throws UsageError for bad values or (when require_model) a missing --model.
ModelOptions ParseModelOptions(const CommandLine& command_line, bool require_model);

/// Comma-separated token ids, e.g. "1,2,3"; whitespace around ids is ignored.
std::vector<int32_t> ParseIds(std::string_view text);

/// Strict typed option values; throw UsageError naming the option on bad input.
double ParseTemperature(std::string_view text);
double ParseTopP(std::string_view text);
int ParseCount(std::string_view text, std::string_view name, int minimum);
uint64_t ParseSeedOption(std::string_view text);

/// The options that load() and from_weights() take.
LoadOptions ToLoadOptions(const ModelOptions& options);

/// Loads the model directory with the parsed options.
std::unique_ptr<Qwen2Model> LoadModel(const ModelOptions& options);

/// Where tokenizer.json is expected: in the --tokenizer folder, else in the
/// model folder or next to the .uinfer file.
std::filesystem::path TokenizerFile(const ModelOptions& options);

/// Loads TokenizerFile().
Tokenizer LoadTokenizer(const ModelOptions& options);

/// Throws Error when `path` is a file that is neither empty nor a .npy file, so
/// that a dump cannot replace something of another kind, such as the weights.
void RequireNpyTarget(const std::filesystem::path& path);

/// "static" or "dynamic", matching the CLI values and the benchmark record.
const char* ScheduleName(Schedule schedule);

/// Resolved backend name of a loaded model ("ref", "neon", ...).
std::string ResolvedBackend(const Qwen2Model& model);

int RunInfo(std::span<const std::string> arguments);
int RunDumpLogits(std::span<const std::string> arguments);
int RunDumpHidden(std::span<const std::string> arguments);
int RunPpl(std::span<const std::string> arguments);
int RunRun(std::span<const std::string> arguments);
int RunChat(std::span<const std::string> arguments);
int RunServe(std::span<const std::string> arguments);
int RunBench(std::span<const std::string> arguments);
int RunConvert(std::span<const std::string> arguments);

}  // namespace uinfer::cli
