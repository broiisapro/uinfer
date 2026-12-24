#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/kernels.h>
#include <uinfer/kv_cache.h>
#include <uinfer/metal.h>
#include <uinfer/model.h>
#include <uinfer/npy.h>
#include <uinfer/tokenizer.h>

#include "../../src/runtime/generate_internal.h"
#include "../model/split_checkpoint.h"
#include "../thresholds.h"

#ifdef UINFER_BIN_DIR

namespace {

// A private temporary directory for one test run: mkdtemp under the system
// temp directory, with the PID in the name, removed by the destructor.
// CI jobs and several local worktrees run tests concurrently as one user, so
// shared fixed file names in the temp directory are never safe.
class TempDir {
 public:
  TempDir() {
    const std::string pattern = (std::filesystem::temp_directory_path() /
                                 ("uinfer_cli_test_" + std::to_string(::getpid()) + "_XXXXXX"))
                                    .string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const char* created = ::mkdtemp(buffer.data());
    if (created == nullptr) {
      throw std::runtime_error("mkdtemp failed for " + pattern);
    }
    path_ = created;
  }

  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&&) = delete;
  TempDir& operator=(TempDir&&) = delete;

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

int RunWithOutput(const std::string& arguments, const std::filesystem::path& stdout_path,
                  const std::filesystem::path& stderr_path) {
  const std::string command = std::string(UINFER_BIN_DIR) + "/uinfer " + arguments + " >" +
                              stdout_path.string() + " 2>" + stderr_path.string();
  const int status = std::system(command.c_str());
  if (status == -1) {
    return -1;
  }
  return WEXITSTATUS(status);
}

std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream stream(path);
  std::ostringstream contents;
  contents << stream.rdbuf();
  return contents.str();
}

std::filesystem::path TinyFixtureDir() {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "tiny-qwen2";
}

std::string IdsString(const std::vector<int32_t>& ids) {
  std::string text;
  for (size_t index = 0; index < ids.size(); ++index) {
    if (index > 0) {
      text += ",";
    }
    text += std::to_string(ids[index]);
  }
  return text;
}

double MaxAbsDiff(const std::vector<float>& got, size_t got_offset,
                  const std::vector<float>& expected, size_t expected_offset, size_t count) {
  double worst = 0.0;
  for (size_t index = 0; index < count; ++index) {
    worst = std::max(worst, std::fabs(static_cast<double>(got[got_offset + index]) -
                                      static_cast<double>(expected[expected_offset + index])));
  }
  return worst;
}

struct Prompt {
  std::vector<int32_t> ids;
  int64_t offset = 0;
  int64_t length = 0;
};

Prompt FirstPrompt() {
  std::ifstream input(TinyFixtureDir() / "golden_ids.json");
  if (!input) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json document;
  input >> document;
  const nlohmann::json& prompt = document.at("prompts").at(0);
  Prompt first;
  first.ids = prompt.at("ids").get<std::vector<int32_t>>();
  first.offset = prompt.at("offset").get<int64_t>();
  first.length = prompt.at("length").get<int64_t>();
  return first;
}

std::vector<int32_t> FirstPromptGreedy() {
  std::ifstream input(TinyFixtureDir() / "golden_ids.json");
  if (!input) {
    throw std::runtime_error("cannot open golden_ids.json");
  }
  nlohmann::json document;
  input >> document;
  return document.at("prompts").at(0).at("greedy32").get<std::vector<int32_t>>();
}

// A model directory that can be loaded by Qwen2Model::load: the committed tiny
// fixture plus (optionally) the pinned Qwen tokenizer, which the text commands
// need. The tiny fixture itself has no tokenizer.json.
std::filesystem::path MakeTinyModelDir(const TempDir& dir, bool with_tokenizer) {
  const std::filesystem::path model = dir.path() / "model";
  std::filesystem::create_directories(model);
  std::filesystem::copy_file(TinyFixtureDir() / "config.json", model / "config.json");
  std::filesystem::copy_file(TinyFixtureDir() / "model.safetensors", model / "model.safetensors");
  if (with_tokenizer) {
    std::filesystem::copy_file(
        std::filesystem::path(UINFER_FIXTURES_DIR) / "qwen2.5-tokenizer" / "tokenizer.json",
        model / "tokenizer.json");
  }
  return model;
}

// Perplexity computed from the committed golden logits with the same windowing
// as `uinfer ppl`: the logits at window position p predict token p + 1, so the
// first token of a window is context only and the last row is not scored.
double GoldenPerplexity(const std::vector<int32_t>& ids, int64_t golden_offset, int ctx,
                        int stride) {
  const uinfer::NpyF32 golden = uinfer::read_npy_f32(TinyFixtureDir() / "golden_logits.npy");
  const int vocab = static_cast<int>(golden.shape.at(1));
  double nll = 0.0;
  int64_t scored = 0;
  for (int start = 0; start < static_cast<int>(ids.size()); start += stride) {
    const int count = std::min(ctx, static_cast<int>(ids.size()) - start);
    if (count < 2) {
      continue;
    }
    for (int position = 0; position + 1 < count; ++position) {
      const float* row = golden.data.data() + (golden_offset + start + position) * vocab;
      double maximum = row[0];
      for (int index = 1; index < vocab; ++index) {
        maximum = std::max(maximum, static_cast<double>(row[index]));
      }
      double sum = 0.0;
      for (int index = 0; index < vocab; ++index) {
        sum += std::exp(static_cast<double>(row[index]) - maximum);
      }
      nll += maximum + std::log(sum) -
             static_cast<double>(row[static_cast<size_t>(ids[start + position + 1])]);
      ++scored;
    }
  }
  return std::exp(nll / static_cast<double>(scored));
}

}  // namespace

TEST(Cli, Version) {
  const TempDir dir;
  EXPECT_EQ(RunWithOutput("--version", dir.path() / "out", dir.path() / "err"), 0);
  EXPECT_EQ(ReadAll(dir.path() / "out"), "uinfer 0.1.0\n");
  EXPECT_EQ(ReadAll(dir.path() / "err"), "");
}

TEST(Cli, MissingCommand) {
  const TempDir dir;
  EXPECT_EQ(RunWithOutput("", dir.path() / "out", dir.path() / "err"), 2);
  EXPECT_EQ(ReadAll(dir.path() / "err"), "uinfer: missing command\n");
}

TEST(Cli, UnknownCommand) {
  const TempDir dir;
  EXPECT_EQ(RunWithOutput("frobnicate", dir.path() / "out", dir.path() / "err"), 2);
  EXPECT_NE(ReadAll(dir.path() / "err").find("unknown command"), std::string::npos);
}

TEST(Cli, HelpIsPerCommand) {
  const TempDir dir;
  for (const std::string command :
       {"run", "chat", "bench", "dump-logits", "dump-hidden", "ppl", "info", "convert"}) {
    EXPECT_EQ(RunWithOutput(command + " --help", dir.path() / "out", dir.path() / "err"), 0)
        << command;
    EXPECT_NE(ReadAll(dir.path() / "out").find("Usage: uinfer " + command), std::string::npos)
        << command;
    EXPECT_EQ(ReadAll(dir.path() / "err"), "") << command;
  }
  EXPECT_EQ(RunWithOutput("--help", dir.path() / "out", dir.path() / "err"), 0);
  EXPECT_NE(ReadAll(dir.path() / "out").find("Usage: uinfer"), std::string::npos);
}

TEST(Cli, UnknownFlagsAndBadValuesExitTwo) {
  const TempDir dir;
  const std::string tiny = TinyFixtureDir().string();
  const std::vector<std::string> bad = {
      "run --frobnicate",
      "run --model " + tiny + " --ids 1 --backend gpu",
      "run --model " + tiny + " --ids 1 --quant q4",
      "run --model " + tiny + " --ids 1 --threads -1",
      "run --model " + tiny + " --ids 1 --spec-k 4",
      "run --model " + tiny + " --ids 1 --draft-quant int8",
      "run --model " + tiny + " --ids 1 --draft " + tiny + " --spec-k 0",
      "bench --model " + tiny + " --pp 4 --prompts file",
      "run --model " + tiny + " --ids 1 --threads-e -1",
      "run --model " + tiny + " --ids 1 --threads-e many",
      "run --model " + tiny + " --ids 1 --threads-e 2 --schedule guided",
      "dump-logits --model " + tiny + " --ids 1,x --out " + (dir.path() / "x.npy").string(),
      "dump-logits --model " + tiny + " --ids 1 --out " + (dir.path() / "x.npy").string() +
          " --max-seq 0",
      "ppl --model " + tiny + " --file " + (dir.path() / "x.txt").string() + " --ctx 1",
      "ppl --model " + tiny,
      "ppl --model " + tiny + " --file " + (dir.path() / "x.txt").string() + " --ids 1",
      "info --json --backend ref",
      "convert --model " + tiny + " --quant int8",
      "convert --quant int8 --out " + (dir.path() / "x.uinfer").string(),
      "convert --model " + tiny + " --out " + (dir.path() / "x.uinfer").string(),
      "convert --model " + tiny + " --quant q4 --out " + (dir.path() / "x.uinfer").string(),
      "run --model " + tiny + " --ids 1 --backend accelerate --quant bf16",
  };
  for (const std::string& arguments : bad) {
    const int code = RunWithOutput(arguments, dir.path() / "out", dir.path() / "err");
    const std::string error = ReadAll(dir.path() / "err");
    EXPECT_EQ(code, 2) << arguments << " stderr: " << error;
    EXPECT_FALSE(error.empty()) << arguments;
    EXPECT_EQ(ReadAll(dir.path() / "out"), "") << arguments;
  }
}

TEST(Cli, InfoJson) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("info --json", dir.path() / "out", dir.path() / "err"), 0);
  EXPECT_EQ(ReadAll(dir.path() / "err"), "");
  const nlohmann::json document = nlohmann::json::parse(ReadAll(dir.path() / "out"));
  ASSERT_TRUE(document.contains("backends"));
  ASSERT_TRUE(document.at("backends").is_array());
  EXPECT_FALSE(document.at("backends").empty());
  bool has_ref = false;
  for (const auto& backend : document.at("backends")) {
    ASSERT_TRUE(backend.is_string());
    has_ref = has_ref || backend.get<std::string>() == "ref";
  }
  EXPECT_TRUE(has_ref);
  EXPECT_EQ(document.at("version").get<std::string>(), "0.1.0");
  EXPECT_EQ(document.at("auto_backend").get<std::string>(),
            std::string(uinfer::backend_name(uinfer::resolve_auto())));
  EXPECT_FALSE(document.at("cpu").at("brand").get<std::string>().empty());
  EXPECT_LE(0, document.at("cpu").at("p_cores").get<int>());
}

TEST(Cli, InfoHumanReadable) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("info", dir.path() / "out", dir.path() / "err"), 0);
  const std::string output = ReadAll(dir.path() / "out");
  EXPECT_NE(output.find("backends:"), std::string::npos);
  EXPECT_NE(output.find("auto backend:"), std::string::npos);
  EXPECT_NE(output.find("features:"), std::string::npos);
}

TEST(Cli, DumpLogitsAllMatchesGolden) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::filesystem::path out = dir.path() / "logits.npy";
  const std::string arguments = "dump-logits --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) + " --out " + out.string() +
                                " --all --backend ref --quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");

  const uinfer::NpyF32 got = uinfer::read_npy_f32(out);
  const uinfer::NpyF32 golden = uinfer::read_npy_f32(TinyFixtureDir() / "golden_logits.npy");
  ASSERT_EQ(got.shape, (std::vector<int64_t>{prompt.length, 512}));
  ASSERT_EQ(golden.shape.size(), 2u);
  const size_t count = static_cast<size_t>(prompt.length) * 512;
  const double worst =
      MaxAbsDiff(got.data, 0, golden.data, static_cast<size_t>(prompt.offset) * 512, count);
  EXPECT_LE(worst, uinfer::thresholds::TINY_LOGITS_MAX_ABS);
}

TEST(Cli, DumpLogitsFinalPositionMatchesLastRow) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::filesystem::path out = dir.path() / "logits.npy";
  const std::string arguments = "dump-logits --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) + " --out " + out.string() +
                                " --backend ref --quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");

  const uinfer::NpyF32 got = uinfer::read_npy_f32(out);
  const uinfer::NpyF32 golden = uinfer::read_npy_f32(TinyFixtureDir() / "golden_logits.npy");
  ASSERT_EQ(got.shape, (std::vector<int64_t>{1, 512}));
  const size_t offset = static_cast<size_t>(prompt.offset + prompt.length - 1) * 512;
  EXPECT_LE(MaxAbsDiff(got.data, 0, golden.data, offset, 512),
            uinfer::thresholds::TINY_LOGITS_MAX_ABS);
}

TEST(Cli, DumpLogitsHiddenMatchesGolden) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::filesystem::path out = dir.path() / "logits.npy";
  const std::filesystem::path hidden = dir.path() / "hidden";
  const std::string arguments = "dump-logits --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) + " --out " + out.string() +
                                " --all --hidden " + hidden.string() +
                                " --backend ref --quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");

  const uinfer::NpyF32 golden = uinfer::read_npy_f32(TinyFixtureDir() / "golden_hidden.npy");
  ASSERT_EQ(golden.shape.size(), 3u);
  const int64_t layers = golden.shape[0];
  const int64_t positions = golden.shape[1];
  const int64_t width = golden.shape[2];
  const size_t count = static_cast<size_t>(prompt.length) * static_cast<size_t>(width);
  for (const int64_t layer : {int64_t{0}, layers - 1}) {
    const std::filesystem::path path =
        hidden / ("hidden_" + (layer < 10 ? std::string("0") : std::string()) +
                  std::to_string(layer) + ".npy");
    ASSERT_TRUE(std::filesystem::is_regular_file(path)) << path;
    const uinfer::NpyF32 got = uinfer::read_npy_f32(path);
    ASSERT_EQ(got.shape, (std::vector<int64_t>{prompt.length, width})) << path;
    const size_t offset =
        static_cast<size_t>(layer * positions + prompt.offset) * static_cast<size_t>(width);
    EXPECT_LE(MaxAbsDiff(got.data, 0, golden.data, offset, count),
              uinfer::thresholds::TINY_HIDDEN_MAX_ABS)
        << "layer " << layer;
  }
}

// A tokenizer for the tiny model's 512 ids: one token per ASCII character, the
// three markers, and a different pair of letters for every other id, so that
// answers of the model can be told apart.
void WriteTinyTokenizer(const std::filesystem::path& folder) {
  nlohmann::json vocab;
  int next_unprintable = 256;
  for (int id = 0; id < 512; ++id) {
    std::string token = {static_cast<char>('a' + id / 26), static_cast<char>('a' + id % 26)};
    if (id >= 33 && id <= 126) {
      token = static_cast<char>(id);
    } else if (id < 128) {
      // GPT-2's table: the others stand for the characters from U+0100 on.
      const int code = id < 33 ? next_unprintable++ : 0x121;
      token = {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))};
    }
    if (id < 256 || id > 258) {
      vocab[token] = id;
    }
  }
  nlohmann::json document = nlohmann::json::parse(
      ReadAll(std::filesystem::path(UINFER_FIXTURES_DIR) / "qwen2.5-tokenizer" / "tokenizer.json"));
  document["model"]["vocab"] = vocab;
  document["model"]["merges"] = nlohmann::json::array();
  nlohmann::json added = nlohmann::json::array();
  for (const char* marker : {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}) {
    added.push_back({{"id", 256 + added.size()}, {"content", marker}, {"special", true}});
  }
  document["added_tokens"] = added;
  std::ofstream(folder / "tokenizer.json") << document.dump();
}

// The second turn goes on in the cache of the first. Its answer must be the one
// that the whole conversation gives when it is read at once.
TEST(Cli, ChatKeepsTheConversation) {
  const TempDir dir;
  const std::filesystem::path model_dir = MakeTinyModelDir(dir, false);
  WriteTinyTokenizer(model_dir);
  const uinfer::Tokenizer tokenizer = uinfer::Tokenizer::from_file(model_dir / "tokenizer.json");
  uinfer::LoadOptions load;
  load.backend = uinfer::Backend::Ref;
  load.threads = 1;
  const auto model = uinfer::Qwen2Model::load(model_dir, load);

  std::vector<int32_t> conversation;
  const auto answer = [&](const std::string& prompt) {
    const std::vector<int32_t> ids = tokenizer.encode(prompt);
    conversation.insert(conversation.end(), ids.begin(), ids.end());
    uinfer::GenerateOptions options;
    options.max_new_tokens = 7;
    // The same draws in both turns: only the conversation makes a difference.
    options.sampler = {.temperature = 1.5f, .top_p = 1.0f, .seed = 3};
    options.stop_ids = {257, 258};
    uinfer::KVCache cache(model->config(), 512);
    std::vector<int32_t> out = uinfer::Generate(*model, cache, conversation, options).ids;
    if (out.back() == 257 || out.back() == 258) {
      out.pop_back();
    }
    conversation.insert(conversation.end(), out.begin(), out.end());
    return tokenizer.decode(out);
  };
  const std::string system =
      "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
      "assistant.<|im_end|>\n";
  const std::string first =
      answer(system + "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
  const std::string second =
      answer("<|im_end|>\n<|im_start|>user\nand you?<|im_end|>\n<|im_start|>assistant\n");
  EXPECT_NE(first, second);

  const std::string chat = "chat --model " + model_dir.string() +
                           " --backend ref --threads 1 -n 7 --temp 1.5 --top-p 1 --seed 3";
  const std::filesystem::path input = dir.path() / "input";
  const auto run = [&](const std::string& arguments, const std::string& typed) {
    std::ofstream(input) << typed;
    EXPECT_EQ(RunWithOutput(chat + arguments + " <" + input.string(), dir.path() / "out",
                            dir.path() / "err"),
              0)
        << ReadAll(dir.path() / "err");
    return ReadAll(dir.path() / "out");
  };
  EXPECT_EQ(run(" --prompt hello", "never read\n"), first + "\n");
  // An empty line asks again, and nothing after /exit is read.
  EXPECT_EQ(run("", "hello\n\nand you?\n/exit\nhello\n"),
            "> " + first + "\n> > " + second + "\n> ");
  EXPECT_EQ(run("", "hello\n"), "> " + first + "\n> \n");
  EXPECT_EQ(run("", ""), "> \n");
}

TEST(Cli, SamplingOptionsReachTheSampler) {
  const TempDir dir;
  const auto ids = [&](const std::string& options) {
    EXPECT_EQ(
        RunWithOutput("run --model " + TinyFixtureDir().string() +
                          " --ids 5,80,13 -n 16 --print-ids --backend ref --threads 1 " + options,
                      dir.path() / "out", dir.path() / "err"),
        0)
        << ReadAll(dir.path() / "err");
    return ReadAll(dir.path() / "out");
  };
  const std::string greedy = ids("--temp 0");
  const std::string sampled = ids("--temp 1.5 --seed 5");
  EXPECT_NE(sampled, greedy);
  EXPECT_EQ(ids("--temp=1.5 --seed=5"), sampled);
  EXPECT_NE(ids("--temp 1.5 --seed 6"), sampled);
  EXPECT_EQ(ids("--temp 1.5 --seed 5 --top-p 1"), sampled);
  // Only the likeliest token is left.
  EXPECT_EQ(ids("--temp 1.5 --seed 5 --top-p 0.000001"), greedy);
}

TEST(Cli, PplWithNothingToScoreIsAnError) {
  const TempDir dir;
  EXPECT_EQ(RunWithOutput("ppl --model " + TinyFixtureDir().string() + " --ids 5 --backend ref",
                          dir.path() / "out", dir.path() / "err"),
            1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("no scored tokens"), std::string::npos);
  EXPECT_EQ(ReadAll(dir.path() / "out"), "");
}

TEST(Cli, PplPrintsFiniteValueAndScoredCount) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, true);

  // Every id of this text is below the tiny model's 512-token vocabulary.
  const std::filesystem::path text = dir.path() / "text.txt";
  {
    std::ofstream output(text);
    output << "a b c d e f g h a b c d e f g h\n";
  }
  const std::string arguments = "ppl --model " + model.string() + " --file " + text.string() +
                                " --ctx 8 --stride 8 --backend ref --quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  const std::string output = ReadAll(dir.path() / "stdout");
  EXPECT_NE(output.find("ppl="), std::string::npos) << output;
  EXPECT_NE(output.find("n_scored=14"), std::string::npos) << output;

  ASSERT_EQ(RunWithOutput(arguments + " --json", dir.path() / "stdout2", dir.path() / "stderr2"),
            0);
  const nlohmann::json document = nlohmann::json::parse(ReadAll(dir.path() / "stdout2"));
  EXPECT_EQ(document.at("n_scored").get<int>(), 14);
  const double ppl = document.at("ppl").get<double>();
  EXPECT_TRUE(std::isfinite(ppl));
  EXPECT_GT(ppl, 0.0);
  EXPECT_FALSE(document.contains("top1_vs_f32"));
}

TEST(Cli, PplScoresNextTokenFromGoldenLogits) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  ASSERT_EQ(prompt.ids.size(), 16u);
  ASSERT_EQ(prompt.offset, 0);

  const std::string arguments = "ppl --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) +
                                " --ctx 16 --stride 16 --backend ref --quant f32 --threads 1"
                                " --json";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  const nlohmann::json document = nlohmann::json::parse(ReadAll(dir.path() / "stdout"));
  EXPECT_EQ(document.at("n_scored").get<int>(), 15);

  const double expected = GoldenPerplexity(prompt.ids, prompt.offset, 16, 16);
  const double got = document.at("ppl").get<double>();
  EXPECT_TRUE(std::isfinite(got)) << got;
  EXPECT_NEAR(got / expected, 1.0, 1e-5) << "uinfer=" << got << " golden=" << expected;
}

TEST(Cli, PplInt8JsonHasTop1VsF32) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::string arguments = "ppl --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) +
                                " --ctx 16 --stride 16 --backend ref --quant int8 --threads 1"
                                " --json";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  const nlohmann::json document = nlohmann::json::parse(ReadAll(dir.path() / "stdout"));
  ASSERT_TRUE(document.contains("ppl"));
  ASSERT_TRUE(document.contains("n_scored"));
  ASSERT_TRUE(document.contains("top1_vs_f32"));
  EXPECT_EQ(document.at("n_scored").get<int>(), 15);
  const double ppl = document.at("ppl").get<double>();
  const double top1 = document.at("top1_vs_f32").get<double>();
  EXPECT_TRUE(std::isfinite(ppl));
  EXPECT_GT(ppl, 1.0);
  EXPECT_TRUE(std::isfinite(top1));
  EXPECT_GE(top1, 0.0);
  EXPECT_LE(top1, 100.0);
  // The tiny fixture's int8 weights keep the f32 top-1 at every scored position.
  EXPECT_GE(top1, uinfer::thresholds::INT8_TOP1_VS_F32_PCT);
}

TEST(Cli, DumpLogitsInt8MatchesInProcessForward) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::filesystem::path out = dir.path() / "int8_logits.npy";
  const std::string arguments = "dump-logits --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) + " --out " + out.string() +
                                " --all --backend ref --quant int8 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");

  const uinfer::NpyF32 got = uinfer::read_npy_f32(out);
  ASSERT_EQ(got.shape, (std::vector<int64_t>{prompt.length, 512}));

  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.quant = uinfer::LoadOptions::Quant::Int8;
  options.threads = 1;
  options.max_seq = 512;
  std::unique_ptr<uinfer::Qwen2Model> model = uinfer::Qwen2Model::load(TinyFixtureDir(), options);
  uinfer::KVCache cache(model->config(), 512);
  std::vector<float> expected(prompt.ids.size() * static_cast<size_t>(model->config().vocab));
  model->forward(prompt.ids, 0, cache, expected, true);
  EXPECT_LE(MaxAbsDiff(got.data, 0, expected, 0, expected.size()), 1e-6);
}

TEST(Cli, RunInt8PrintIds) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::vector<int32_t> greedy = FirstPromptGreedy();
  const std::string arguments = "run --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) +
                                " -n 4 --temp 0 --print-ids --backend ref --quant int8 "
                                "--threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  EXPECT_EQ(ReadAll(dir.path() / "stdout"),
            IdsString(std::vector<int32_t>(greedy.begin(), greedy.begin() + 4)) + "\n");
  EXPECT_NE(ReadAll(dir.path() / "stderr").find("quant=int8"), std::string::npos)
      << ReadAll(dir.path() / "stderr");
}

TEST(Cli, RunPromptStreamsText) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, true);
  // Every id of this prompt and of the tiny vocabulary is below 512.
  const std::string arguments = "run --model " + model.string() +
                                " --prompt 'a b c d e f g h' -n 4 --temp 0 --backend ref "
                                "--quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  EXPECT_FALSE(ReadAll(dir.path() / "stdout").empty());
  const std::regex pattern(
      R"(^\[uinfer\] prompt=8 tok \(\d+\.\d tok/s\) gen=\d+ tok \(\d+\.\d tok/s\) backend=ref quant=f32 threads=1\n$)");
  EXPECT_TRUE(std::regex_match(ReadAll(dir.path() / "stderr"), pattern))
      << ReadAll(dir.path() / "stderr");
}

TEST(Cli, RunTakesTheTokenizerFromItsOwnFolder) {
  const TempDir with;
  const TempDir without;
  const std::filesystem::path tokenizer = MakeTinyModelDir(with, true);
  const std::filesystem::path model = MakeTinyModelDir(without, false);
  const std::string tail = " --prompt 'a b c d' -n 4 --temp 0 --backend ref --threads 1";
  ASSERT_EQ(RunWithOutput("run --model " + tokenizer.string() + tail, with.path() / "expected",
                          with.path() / "stderr"),
            0);
  ASSERT_EQ(
      RunWithOutput("run --model " + model.string() + " --tokenizer " + tokenizer.string() + tail,
                    without.path() / "stdout", without.path() / "stderr"),
      0)
      << ReadAll(without.path() / "stderr");
  EXPECT_EQ(ReadAll(without.path() / "stdout"), ReadAll(with.path() / "expected"));

  EXPECT_EQ(RunWithOutput("run --model " + model.string() + tail, without.path() / "stdout",
                          without.path() / "stderr"),
            1);
  EXPECT_NE(ReadAll(without.path() / "stderr").find("--tokenizer"), std::string::npos)
      << ReadAll(without.path() / "stderr");
}

#if !UINFER_HAVE_METAL
TEST(Cli, MetalSaysThatThisBuildHasNone) {
  const TempDir dir;
  for (const std::string quant : {"f32", "int8"}) {
    EXPECT_EQ(RunWithOutput("run --model " + TinyFixtureDir().string() +
                                " --ids 1,2 -n 1 --print-ids --backend metal --quant " + quant,
                            dir.path() / "stdout", dir.path() / "stderr"),
              1);
    EXPECT_NE(ReadAll(dir.path() / "stderr").find("metal backend unavailable: "), std::string::npos)
        << ReadAll(dir.path() / "stderr");
  }
}
#endif

TEST(Cli, DumpHiddenRunsOneDecoderAfterTheOther) {
  const TempDir dir;
  const std::filesystem::path split = dir.path() / "split";
  uinfer::test::WriteSplitCheckpoint(TinyFixtureDir(), split);
  const auto run = [&](const std::string& arguments) {
    return RunWithOutput(arguments + " --backend ref --threads 1", dir.path() / "stdout",
                         dir.path() / "stderr");
  };
  const std::string ids = " --ids 5,80,13,42,7";
  const std::string first = (dir.path() / "first.npy").string();
  const std::string second = (dir.path() / "second.npy").string();
  const std::string whole = (dir.path() / "whole.npy").string();
  const std::string command = "dump-hidden --model " + split.string();
  ASSERT_EQ(
      run(command + " --tensor-prefix " + uinfer::test::kFirstPrefix + ids + " --out " + first), 0)
      << ReadAll(dir.path() / "stderr");
  ASSERT_EQ(run(command + " --tensor-prefix " + uinfer::test::kSecondPrefix + " --embeddings " +
                first + " --out " + second),
            0)
      << ReadAll(dir.path() / "stderr");
  ASSERT_EQ(run("dump-hidden --model " + TinyFixtureDir().string() + ids + " --out " + whole), 0)
      << ReadAll(dir.path() / "stderr");
  const uinfer::NpyF32 chained = uinfer::read_npy_f32(second);
  EXPECT_EQ(chained.shape, (std::vector<int64_t>{5, 64}));
  EXPECT_EQ(chained.data, uinfer::read_npy_f32(whole).data);

  EXPECT_EQ(run(command + " --out " + whole), 2);
  EXPECT_EQ(run(command + ids + " --embeddings " + first + " --out " + whole), 2);
  EXPECT_EQ(run(command + " --tensor-prefix model.none." + ids + " --out " + whole), 1);
  EXPECT_NE(ReadAll(dir.path() / "stderr").find("model.none."), std::string::npos);
}

TEST(Cli, DumpsReplaceOnlyNpyFiles) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, true);
  const std::string command = " --model " + model.string() + " --ids 1,2 --backend ref --out ";
  const auto run = [&](const std::string& arguments) {
    return RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr");
  };
  for (const std::string name : {"dump-logits", "dump-hidden"}) {
    for (const std::string victim : {"model.safetensors", "config.json"}) {
      const std::string before = ReadAll(model / victim);
      EXPECT_EQ(run(name + command + (model / victim).string()), 1) << name << " " << victim;
      EXPECT_NE(ReadAll(dir.path() / "stderr").find("is not replaced"), std::string::npos);
      EXPECT_TRUE(ReadAll(model / victim) == before) << name << " " << victim;
    }
    const std::filesystem::path out = dir.path() / (name + ".npy");
    std::ofstream{out};  // An empty file, as a program that wants a free name makes.
    EXPECT_EQ(run(name + command + out.string()), 0) << ReadAll(dir.path() / "stderr");
    EXPECT_EQ(run(name + command + out.string()), 0) << ReadAll(dir.path() / "stderr");
  }

  const std::filesystem::path hidden = dir.path() / "hidden";
  std::filesystem::create_directory(hidden);
  std::ofstream(hidden / "hidden_01.npy") << "notes";
  const std::filesystem::path logits = dir.path() / "new.npy";
  EXPECT_EQ(run("dump-logits" + command + logits.string() + " --hidden " + hidden.string()), 1);
  EXPECT_EQ(ReadAll(hidden / "hidden_01.npy"), "notes");
  EXPECT_FALSE(std::filesystem::exists(logits));

  const std::string states = (dir.path() / "dump-hidden.npy").string();
  EXPECT_EQ(run("dump-hidden --model " + model.string() + " --backend ref --embeddings " + states +
                " --out " + states),
            1);
}

TEST(Cli, DumpLogitsRunsOnMetalOrSaysWhyNot) {
  const TempDir dir;
  const std::string command =
      "dump-logits --model " + TinyFixtureDir().string() + " --ids 5,80,13 --all --out ";
  const auto run = [&](const std::string& arguments) {
    return RunWithOutput(command + arguments, dir.path() / "stdout", dir.path() / "stderr");
  };
  const std::string ref = (dir.path() / "ref.npy").string();
  const std::string metal = (dir.path() / "metal.npy").string();
  EXPECT_EQ(run(metal + " --backend metal --hidden " + dir.path().string()), 2);
  const int code = run(metal + " --backend metal");
  if (!uinfer::metal_available()) {
    EXPECT_EQ(code, 1);
    EXPECT_NE(ReadAll(dir.path() / "stderr").find("metal backend unavailable: "),
              std::string::npos);
    return;
  }
  ASSERT_EQ(code, 0) << ReadAll(dir.path() / "stderr");
  ASSERT_EQ(run(ref + " --backend ref"), 0) << ReadAll(dir.path() / "stderr");
  const uinfer::NpyF32 expected = uinfer::read_npy_f32(ref);
  const uinfer::NpyF32 actual = uinfer::read_npy_f32(metal);
  ASSERT_EQ(actual.shape, expected.shape);
  for (size_t i = 0; i < expected.data.size(); ++i) {
    ASSERT_NEAR(actual.data[i], expected.data[i], 1e-3) << i;
  }
}

TEST(Cli, ConvertedFileStopsWhereItsModelFolderStops) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, false);
  const std::filesystem::path file = dir.path() / "converted" / "tiny.uinfer";
  std::filesystem::create_directories(file.parent_path());
  ASSERT_EQ(
      RunWithOutput("convert --model " + model.string() + " --quant f32 --out " + file.string(),
                    dir.path() / "out", dir.path() / "err"),
      0)
      << ReadAll(dir.path() / "err");
  const auto ids_of = [&](const std::string& options) {
    EXPECT_EQ(
        RunWithOutput("run " + options + " --ids 1,2,3 -n 8 --print-ids --backend ref --threads 1",
                      dir.path() / "out", dir.path() / "err"),
        0)
        << options << "\n"
        << ReadAll(dir.path() / "err");
    return ReadAll(dir.path() / "out");
  };

  // Without a tokenizer nothing stops the run.
  const std::string all = ids_of("--model " + model.string());
  ASSERT_EQ(ids_of("--model " + file.string()), all);
  std::vector<int32_t> ids;
  std::istringstream stream(all);
  for (std::string id; std::getline(stream, id, ',');) {
    ids.push_back(std::stoi(id));
  }
  ASSERT_EQ(ids.size(), 8u) << all;

  // A tokenizer whose end-of-text token is one the model generates: it trades
  // ids with the vocabulary entry that had this one.
  const auto end = std::find_if(ids.begin(), ids.end(), [&](int32_t id) { return id != ids[0]; });
  ASSERT_LT(end - ids.begin(), 6) << "the stop must come before the last token: " << all;
  nlohmann::json tokenizer = nlohmann::json::parse(
      ReadAll(std::filesystem::path(UINFER_FIXTURES_DIR) / "qwen2.5-tokenizer" / "tokenizer.json"));
  int32_t old_end = -1;
  for (nlohmann::json& token : tokenizer.at("added_tokens")) {
    if (token.at("content") == "<|endoftext|>") {
      old_end = token.at("id").get<int32_t>();
      token["id"] = *end;
    }
  }
  ASSERT_GE(old_end, 0);
  for (auto& [text, id] : tokenizer.at("model").at("vocab").items()) {
    if (id == *end) {
      id = old_end;
    }
  }
  const std::filesystem::path folder = dir.path() / "tokenizer";
  std::filesystem::create_directories(folder);
  std::ofstream(folder / "tokenizer.json") << tokenizer.dump();

  const std::string option = " --tokenizer " + folder.string();
  const std::string stopped = ids_of("--model " + model.string() + option);
  EXPECT_LT(stopped.size(), all.size()) << stopped;
  EXPECT_EQ(ids_of("--model " + file.string() + option), stopped);

  // Next to the .uinfer file it is found without --tokenizer.
  std::filesystem::copy_file(folder / "tokenizer.json", file.parent_path() / "tokenizer.json");
  EXPECT_EQ(ids_of("--model " + file.string()), stopped);
}

TEST(Cli, RunPrintIdsAndSummaryLine) {
  const TempDir dir;
  const Prompt prompt = FirstPrompt();
  const std::vector<int32_t> greedy = FirstPromptGreedy();
  const std::string arguments = "run --model " + TinyFixtureDir().string() + " --ids " +
                                IdsString(prompt.ids) +
                                " -n 4 --temp 0 --print-ids --backend ref --quant f32 --threads 1";
  ASSERT_EQ(RunWithOutput(arguments, dir.path() / "stdout", dir.path() / "stderr"), 0)
      << ReadAll(dir.path() / "stderr");
  EXPECT_EQ(ReadAll(dir.path() / "stdout"),
            IdsString(std::vector<int32_t>(greedy.begin(), greedy.begin() + 4)) + "\n");

  const std::string error = ReadAll(dir.path() / "stderr");
  const std::regex pattern(
      R"(^\[uinfer\] prompt=16 tok \(\d+\.\d tok/s\) gen=4 tok \(\d+\.\d tok/s\) backend=ref quant=f32 threads=1\n$)");
  EXPECT_TRUE(std::regex_match(error, pattern)) << error;
}

TEST(Cli, BenchRunsEveryThreadMix) {
  const TempDir dir;
  struct Case {
    std::string options;
    int threads;
    int efficiency;
    std::string schedule;
  };
  const std::vector<Case> cases = {
      {"--threads 2", 2, 0, "static"},
      {"--threads 2 --threads-e 2 --schedule static", 4, 2, "static"},
      {"--threads 2 --threads-e 2", 4, 2, "dynamic"},
      {"--threads 2 --schedule dynamic", 2, 0, "dynamic"},
  };
  for (const Case& mix : cases) {
    const std::string arguments = "bench --model " + TinyFixtureDir().string() +
                                  " --backend ref --pp 8 --tg 4 --reps 1 --max-seq 64 --json " +
                                  mix.options;
    ASSERT_EQ(RunWithOutput(arguments, dir.path() / "out", dir.path() / "err"), 0)
        << ReadAll(dir.path() / "err");
    const nlohmann::json record = nlohmann::json::parse(ReadAll(dir.path() / "out"));
    EXPECT_EQ(record.at("threads").get<int>(), mix.threads) << mix.options;
    EXPECT_EQ(record.at("threads_e").get<int>(), mix.efficiency) << mix.options;
    EXPECT_EQ(record.at("schedule").get<std::string>(), mix.schedule) << mix.options;
  }
}

TEST(Cli, ThreadMixDoesNotChangeTheOutput) {
  const TempDir dir;
  const std::string base = "run --model " + TinyFixtureDir().string() +
                           " --ids 1,2,3,4 -n 8 --temp 0 --print-ids --backend ref";
  std::string expected;
  for (const std::string mix :
       {" --threads 1", " --threads 2 --threads-e 3", " --threads 4 --schedule dynamic"}) {
    ASSERT_EQ(RunWithOutput(base + mix, dir.path() / "out", dir.path() / "err"), 0)
        << ReadAll(dir.path() / "err");
    const std::string output = ReadAll(dir.path() / "out");
    ASSERT_FALSE(output.empty());
    if (expected.empty()) {
      expected = output;
    }
    EXPECT_EQ(output, expected) << mix;
  }
}

namespace {

const std::vector<std::string> kFormats = {"f32",       "int8", "int8-dot", "int8-g32", "int8-g64",
                                           "int8-g128", "bf16", "int4",     "int4-rtn"};

// A file with a `.uinfer` start and the given header, but no tensors.
std::filesystem::path WriteUinferStub(const std::filesystem::path& path, uint32_t version,
                                      const std::string& header, uint32_t header_length) {
  std::ofstream output(path, std::ios::binary);
  output << "UINF";
  for (const uint32_t value : {version, header_length}) {
    for (int shift = 0; shift < 32; shift += 8) {
      output.put(static_cast<char>((value >> shift) & 0xff));
    }
  }
  output << header;
  return path;
}

std::filesystem::path WriteUinferStub(const std::filesystem::path& path,
                                      const std::string& header) {
  return WriteUinferStub(path, 1, header, static_cast<uint32_t>(header.size()));
}

}  // namespace

TEST(Cli, EveryFormatRunsOrSaysWhyNot) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("info --json", dir.path() / "out", dir.path() / "err"), 0);
  const nlohmann::json info = nlohmann::json::parse(ReadAll(dir.path() / "out"));
  for (const auto& backend : info.at("backends")) {
    const auto& formats = info.at("formats").at(backend.get<std::string>());
    EXPECT_EQ(formats.at(0).get<std::string>(), "f32") << backend;
  }
  const auto supported = info.at("formats").at("ref").get<std::vector<std::string>>();
  EXPECT_NE(std::find(supported.begin(), supported.end(), "int8"), supported.end());

  for (const std::string& format : kFormats) {
    const std::string arguments = "run --model " + TinyFixtureDir().string() +
                                  " --ids 1,2 -n 1 --temp 0 --print-ids --backend ref --quant " +
                                  format;
    const int code = RunWithOutput(arguments, dir.path() / "out", dir.path() / "err");
    const std::string error = ReadAll(dir.path() / "err");
    if (format == "f32" || format == "int8") {
      EXPECT_EQ(code, 0) << format << ": " << error;
      continue;
    }
    // A known name is never a usage error, and a refusal names the format.
    EXPECT_NE(code, 2) << format << ": " << error;
    if (format == "int4") {
      EXPECT_EQ(code, 1);
      EXPECT_NE(error.find(".uinfer"), std::string::npos) << error;
      EXPECT_NE(error.find("GPTQ"), std::string::npos) << error;
    } else if (std::find(supported.begin(), supported.end(), format) == supported.end()) {
      EXPECT_EQ(code, 1);
      EXPECT_NE(error.find(format), std::string::npos) << error;
      EXPECT_NE(error.find("supports f32, int8"), std::string::npos) << error;
    }
  }
}

TEST(Cli, InfoListsFormatsPerBackend) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("info", dir.path() / "out", dir.path() / "err"), 0);
  const std::string output = ReadAll(dir.path() / "out");
  EXPECT_NE(output.find("formats on ref: f32 int8"), std::string::npos) << output;
}

TEST(Cli, BenchReportsLoadTime) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("bench --model " + TinyFixtureDir().string() +
                              " --backend ref --pp 4 --tg 2 --reps 1 --max-seq 16 --json",
                          dir.path() / "out", dir.path() / "err"),
            0)
      << ReadAll(dir.path() / "err");
  const nlohmann::json record = nlohmann::json::parse(ReadAll(dir.path() / "out"));
  EXPECT_GT(record.at("load_ms").get<double>(), 0.0);
}

TEST(Cli, DraftModelKeepsTheGreedyOutput) {
  const TempDir dir;
  const std::string tiny = TinyFixtureDir().string();
  const auto run = [&](const std::string& options) {
    EXPECT_EQ(RunWithOutput("run --model " + tiny + " --ids 5,80,13,42 -n 40 --print-ids" +
                                " --backend ref --threads 1" + options,
                            dir.path() / "out", dir.path() / "err"),
              0)
        << ReadAll(dir.path() / "err");
    return ReadAll(dir.path() / "out");
  };
  const std::string alone = run("");
  EXPECT_EQ(ReadAll(dir.path() / "err").find("draft:"), std::string::npos);
  // The model as its own draft: every guess is right.
  EXPECT_EQ(run(" --draft " + tiny), alone);
  EXPECT_NE(ReadAll(dir.path() / "err").find("(100.0%)"), std::string::npos)
      << ReadAll(dir.path() / "err");
  EXPECT_EQ(run(" --draft " + tiny + " --draft-quant int8 --spec-k 7"), alone);
  EXPECT_NE(ReadAll(dir.path() / "err").find("draft: accepted "), std::string::npos);
}

TEST(Cli, WrongDraftFormatsAreNamedBeforeAModelIsLoaded) {
  const TempDir dir;
  const auto error_of = [&](const std::string& options) {
    EXPECT_EQ(RunWithOutput("run --model missing --ids 1 --draft missing " + options,
                            dir.path() / "out", dir.path() / "err"),
              2)
        << options;
    return ReadAll(dir.path() / "err");
  };
  EXPECT_NE(error_of("--draft-quant q4").find("'--draft-quant'"), std::string::npos);
  const std::string accelerate = error_of("--backend accelerate --draft-quant int8");
  EXPECT_NE(accelerate.find("draft model with int8"), std::string::npos) << accelerate;
}

TEST(Cli, BenchMeasuresPromptsWithAndWithoutADraftModel) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, false);
  const std::filesystem::path tokenizer =
      std::filesystem::path(UINFER_FIXTURES_DIR) / "qwen2.5-tokenizer";
  const std::filesystem::path prompts = dir.path() / "prompts.txt";
  std::ofstream(prompts) << "Hello\n\nCount to three.\r\n";
  const std::string bench = "bench --model " + model.string() +
                            " --backend ref --threads 1 --tg 6 --reps 1 --max-seq 128 --json";
  const auto record = [&](const std::string& options) {
    EXPECT_EQ(RunWithOutput(bench + options, dir.path() / "out", dir.path() / "err"), 0)
        << ReadAll(dir.path() / "err");
    return nlohmann::json::parse(ReadAll(dir.path() / "out"));
  };
  const nlohmann::json plain = record(" --pp 4");
  EXPECT_EQ(plain.at("spec_k"), 0);
  EXPECT_EQ(plain.at("prompts"), 0);
  EXPECT_FALSE(plain.contains("draft"));
  const nlohmann::json drafted = record(" --pp 4 --draft " + model.string() + " --spec-k 3");
  EXPECT_EQ(drafted.at("spec_k"), 3);
  EXPECT_EQ(drafted.at("draft"), "f32");
  EXPECT_EQ(drafted.at("acceptance_rate"), 1.0);
  EXPECT_GT(drafted.at("tg_tps").at("median").get<double>(), 0.0);

  // The tiny model's vocabulary is smaller than the tokenizer's, so the prompts
  // are read and turned into ids, and the model then refuses the ids.
  EXPECT_EQ(
      RunWithOutput(bench + " --prompts " + prompts.string() + " --tokenizer " + tokenizer.string(),
                    dir.path() / "out", dir.path() / "err"),
      1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("token id"), std::string::npos)
      << ReadAll(dir.path() / "err");
  std::ofstream(prompts) << "\n";
  EXPECT_EQ(
      RunWithOutput(bench + " --prompts " + prompts.string() + " --tokenizer " + tokenizer.string(),
                    dir.path() / "out", dir.path() / "err"),
      1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("has no prompts"), std::string::npos)
      << ReadAll(dir.path() / "err");
}

TEST(Cli, ConvertWritesEveryFormatItsHelpOffers) {
  const TempDir dir;
  ASSERT_EQ(RunWithOutput("convert --help", dir.path() / "out", dir.path() / "err"), 0);
  const std::string help = ReadAll(dir.path() / "out");
  const std::string option = "--quant Q  ";  // Not the usage line.
  const size_t begin = help.find(option);
  ASSERT_NE(begin, std::string::npos) << help;
  const size_t start = begin + option.size();
  std::istringstream line(help.substr(start, help.find('\n', start) - start));
  std::set<std::string> offered;
  for (std::string format; line >> format;) {
    format.erase(std::remove(format.begin(), format.end(), ','), format.end());
    offered.insert(format);
  }
  EXPECT_EQ(offered, (std::set<std::string>{"f32", "int8", "int8-dot", "int8-g32", "int8-g64",
                                            "int8-g128", "bf16", "int4-rtn"}));

  for (const std::string& format : offered) {
    const std::filesystem::path out = dir.path() / (format + ".uinfer");
    const int code = RunWithOutput("convert --model " + TinyFixtureDir().string() + " --quant " +
                                       format + " --out " + out.string(),
                                   dir.path() / "out", dir.path() / "err");
    if (format == "int8-g128" || format == "int4-rtn") {
      // Only this model, with its 64 columns, is too narrow for them.
      EXPECT_EQ(code, 1);
      EXPECT_NE(ReadAll(dir.path() / "err").find("cannot cut into groups of 128"),
                std::string::npos);
    } else {
      EXPECT_EQ(code, 0) << ReadAll(dir.path() / "err");
      EXPECT_EQ(ReadAll(out).substr(0, 4), "UINF");
    }
  }
}

TEST(Cli, ConvertWritesAFileOrSaysWhyNot) {
  const TempDir dir;
  const std::string tiny = TinyFixtureDir().string();
  const std::filesystem::path out = dir.path() / "tiny.uinfer";
  for (const std::string format : {"f32", "int8", "int8-dot"}) {
    ASSERT_EQ(
        RunWithOutput("convert --model " + tiny + " --quant " + format + " --out " + out.string(),
                      dir.path() / "out", dir.path() / "err"),
        0)
        << ReadAll(dir.path() / "err");
    EXPECT_EQ(ReadAll(out).substr(0, 4), "UINF");
    EXPECT_NE(ReadAll(dir.path() / "out").find("quant=" + format), std::string::npos);
    std::filesystem::remove(out);
  }

  EXPECT_EQ(RunWithOutput("convert --model " + tiny + " --quant int4 --out " + out.string(),
                          dir.path() / "out", dir.path() / "err"),
            1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("uinfer-gptq"), std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(out));

  const std::filesystem::path source =
      WriteUinferStub(dir.path() / "source.uinfer", R"({"quant": "int8"})");
  EXPECT_EQ(
      RunWithOutput("convert --model " + source.string() + " --quant int8 --out " + out.string(),
                    dir.path() / "out", dir.path() / "err"),
      1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("already a .uinfer file"), std::string::npos);
}

TEST(Cli, ConvertReplacesOnlyUinferFiles) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, true);
  const auto convert = [&](const std::filesystem::path& out) {
    return RunWithOutput(
        "convert --model " + model.string() + " --quant int8 --out " + out.string(),
        dir.path() / "out", dir.path() / "err");
  };
  const std::filesystem::path weights = model / "model.safetensors";
  const std::filesystem::path link = dir.path() / "link.uinfer";
  std::filesystem::create_symlink(weights, link);
  const std::string original = ReadAll(weights);
  for (const std::filesystem::path& out :
       {weights, link, model / "config.json", model / "tokenizer.json", model}) {
    const std::string before = ReadAll(out);
    EXPECT_EQ(convert(out), 1) << out;
    EXPECT_NE(ReadAll(dir.path() / "err").find("is not replaced"), std::string::npos)
        << ReadAll(dir.path() / "err");
    EXPECT_TRUE(ReadAll(out) == before) << out;
  }
  EXPECT_TRUE(ReadAll(weights) == original);

  const std::filesystem::path file = dir.path() / "tiny.uinfer";
  EXPECT_EQ(convert(file), 0) << ReadAll(dir.path() / "err");
  EXPECT_EQ(convert(file), 0) << ReadAll(dir.path() / "err");
}

TEST(Cli, ModelAndTokenizerProblemsAreNamed) {
  const TempDir dir;
  const std::filesystem::path model = MakeTinyModelDir(dir, false);
  const auto error_of = [&](const std::string& arguments, int code) {
    EXPECT_EQ(RunWithOutput("run --ids 1 -n 2 --print-ids " + arguments, dir.path() / "out",
                            dir.path() / "err"),
              code)
        << arguments;
    return ReadAll(dir.path() / "err");
  };
  // The option is at fault, not the folder.
  const std::string accelerate =
      error_of("--model " + model.string() + " --quant int8 --backend accelerate", 2);
  EXPECT_NE(accelerate.find("--quant int8 is not supported"), std::string::npos) << accelerate;
  EXPECT_EQ(accelerate.find("holds"), std::string::npos) << accelerate;

  const std::string missing = (dir.path() / "typo.uinfer").string();
  for (const std::string quant : {"", " --quant int4", " --quant int8"}) {
    const std::string error = error_of("--model " + missing + quant + " --backend ref", 1);
    EXPECT_NE(error.find("typo.uinfer' does not exist"), std::string::npos) << error;
  }

  // Not needed to print ids, but it was asked for.
  const std::string tokenizer =
      error_of("--model " + model.string() + " --backend ref --tokenizer " + missing, 1);
  EXPECT_NE(tokenizer.find("typo.uinfer"), std::string::npos) << tokenizer;
}

TEST(Cli, UinferFileProblemsAreNamed) {
  const TempDir dir;
  const std::filesystem::path file = dir.path() / "model.uinfer";
  const auto error_of = [&](const std::string& options) {
    EXPECT_EQ(RunWithOutput("run --model " + file.string() + " --ids 1 --backend ref " + options,
                            dir.path() / "out", dir.path() / "err"),
              1)
        << options;
    return ReadAll(dir.path() / "err");
  };

  // Without --quant the file decides, so this gets as far as the backend check
  // or the reader, never to a format mismatch.
  WriteUinferStub(file, R"({"quant": "int8-g32"})");
  EXPECT_EQ(error_of("").find("cannot be loaded as"), std::string::npos);
  EXPECT_NE(error_of("--quant f32").find("holds int8-g32 weights and cannot be loaded as f32"),
            std::string::npos);

  // int8 and int8-dot share their storage.
  WriteUinferStub(file, R"({"quant": "int8"})");
  EXPECT_EQ(error_of("--quant int8-dot").find("cannot be loaded as"), std::string::npos);
  EXPECT_NE(error_of("--quant int4").find("holds int8 weights"), std::string::npos);

  // The message names the file when --quant was not given.
  EXPECT_EQ(RunWithOutput("run --model " + file.string() + " --ids 1 --backend accelerate",
                          dir.path() / "out", dir.path() / "err"),
            2);
  EXPECT_NE(ReadAll(dir.path() / "err").find("holds int8 weights"), std::string::npos);
  EXPECT_EQ(ReadAll(dir.path() / "err").find("--quant int8"), std::string::npos);

  WriteUinferStub(file, R"({"quant": "int3"})");
  EXPECT_NE(error_of("").find("int3"), std::string::npos);
  WriteUinferStub(file, "[]");
  EXPECT_NE(error_of("").find("not a JSON object"), std::string::npos);
  WriteUinferStub(file, 2, "{}", 2);
  EXPECT_NE(error_of("").find("version 2"), std::string::npos);
  WriteUinferStub(file, 1, "{}", 0xffffffffu);
  EXPECT_NE(error_of("").find("cut off"), std::string::npos);
  std::ofstream(file, std::ios::binary | std::ios::trunc) << "UINF";
  EXPECT_NE(error_of("").find("cut off"), std::string::npos);
  std::ofstream(file, std::ios::binary | std::ios::trunc) << "something else";
  EXPECT_NE(error_of("").find("neither a model folder nor a .uinfer file"), std::string::npos);
}

TEST(Cli, ServeHelpAndBadOptions) {
  const TempDir dir;
  EXPECT_EQ(RunWithOutput("serve --help", dir.path() / "out", dir.path() / "err"), 0);
  EXPECT_NE(ReadAll(dir.path() / "out").find("Usage: uinfer serve"), std::string::npos);
  EXPECT_EQ(ReadAll(dir.path() / "err"), "");

  const std::string model = "serve --model " + TinyFixtureDir().string();
  for (const std::string& arguments :
       {std::string("serve"), model + " --port 65536", model + " --port -1", model + " --port x",
        model + " --max-batch 0", model + " --max-seq 0", model + " --host=", model + " --temp 1",
        model + " --backend metal"}) {
    EXPECT_EQ(RunWithOutput(arguments, dir.path() / "out", dir.path() / "err"), 2) << arguments;
    EXPECT_NE(ReadAll(dir.path() / "err"), "") << arguments;
    EXPECT_EQ(ReadAll(dir.path() / "out"), "") << arguments;
  }
}

TEST(Cli, ServePrintsItsAddressAndEndsWithZeroOnASignal) {
  const TempDir dir;
  const std::string model = MakeTinyModelDir(dir, true).string();
  const std::string out = (dir.path() / "out").string();
  const std::string err = (dir.path() / "err").string();
  for (const std::string signal : {"INT", "TERM"}) {
    // The shell waits for the printed line for as long as the server lives.
    const std::string script = std::string(UINFER_BIN_DIR) + "/uinfer serve --model " + model +
                               " --backend ref --threads 1 --port 0 >" + out + " 2>" + err +
                               " & pid=$!; while ! grep -q listening " + out +
                               " && kill -0 $pid; do sleep 0.05; done; kill -" + signal +
                               " $pid; wait $pid";
    const int status = std::system(script.c_str());
    EXPECT_TRUE(WIFEXITED(status)) << signal;
    EXPECT_EQ(WEXITSTATUS(status), 0) << signal << ReadAll(err);
    EXPECT_TRUE(std::regex_match(
        ReadAll(out), std::regex("uinfer serve: listening on http://127\\.0\\.0\\.1:[1-9]\\d*\n")))
        << ReadAll(out);
    EXPECT_EQ(ReadAll(err), "") << "no warning is needed for a loopback address";
  }
}

TEST(Cli, ServeWarnsAboutAPublicAddressAndReportsAFailedBind) {
  const TempDir dir;
  const std::string model = MakeTinyModelDir(dir, true).string();
  // 192.0.2.0/24 is reserved for documentation; no machine has such an address.
  EXPECT_EQ(RunWithOutput("serve --model " + model + " --backend ref --host 192.0.2.1 --port 0",
                          dir.path() / "out", dir.path() / "err"),
            1);
  EXPECT_NE(ReadAll(dir.path() / "err").find("cannot listen on http://192.0.2.1:0"),
            std::string::npos);
  EXPECT_NE(ReadAll(dir.path() / "err").find("there is no authentication"), std::string::npos);
  EXPECT_EQ(ReadAll(dir.path() / "out"), "");
}

#else
TEST(Cli, BinaryUnavailable) { GTEST_SKIP() << "UINFER_BIN_DIR is not defined"; }
#endif
