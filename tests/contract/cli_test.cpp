#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#ifdef UINFER_BIN_DIR

namespace {

std::filesystem::path TempFile(const char* name) {
  return std::filesystem::temp_directory_path() / name;
}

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

}  // namespace

TEST(Contract, CliVersionAndSubcommand) {
  const std::filesystem::path out = TempFile("uinfer_cli_test_stdout.txt");
  const std::filesystem::path err = TempFile("uinfer_cli_test_stderr.txt");

  EXPECT_EQ(RunWithOutput("--version", out, err), 0);
  EXPECT_EQ(ReadAll(out), "uinfer 0.1.0\n");
  EXPECT_EQ(ReadAll(err), "");

  EXPECT_EQ(RunWithOutput("run --prompt hi", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: run: not implemented\n");

  EXPECT_EQ(RunWithOutput("dump-logits --ids 1", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: dump-logits: not implemented\n");

  EXPECT_EQ(RunWithOutput("", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: missing command\n");

  std::error_code ignored;
  std::filesystem::remove(out, ignored);
  std::filesystem::remove(err, ignored);
}

#else
TEST(Contract, CliVersionAndSubcommand) { GTEST_SKIP() << "UINFER_BIN_DIR is not defined"; }
#endif
