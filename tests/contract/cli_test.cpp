#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef UINFER_BIN_DIR

namespace {

// A private temporary directory for one test run: mkdtemp under the system
// temp directory, with the PID in the name, removed by the destructor.
// CI jobs and several local worktrees run tests concurrently as one user, so
// shared fixed file names in the temp directory are never safe (D-TEST-1).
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

}  // namespace

TEST(Contract, CliVersionAndSubcommand) {
  const TempDir dir;
  const std::filesystem::path out = dir.path() / "stdout.txt";
  const std::filesystem::path err = dir.path() / "stderr.txt";

  EXPECT_EQ(RunWithOutput("--version", out, err), 0);
  EXPECT_EQ(ReadAll(out), "uinfer 0.1.0\n");
  EXPECT_EQ(ReadAll(err), "");

  EXPECT_EQ(RunWithOutput("run --prompt hi", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: run: not implemented\n");

  EXPECT_EQ(RunWithOutput("dump-logits --ids 1", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: dump-logits: not implemented\n");

  EXPECT_EQ(RunWithOutput("", out, err), 2);
  EXPECT_EQ(ReadAll(err), "uinfer: missing command\n");
}

#else
TEST(Contract, CliVersionAndSubcommand) { GTEST_SKIP() << "UINFER_BIN_DIR is not defined"; }
#endif
