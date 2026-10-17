#include <cstdio>
#include <string_view>

namespace {

constexpr std::string_view kVersionLine = "uinfer 0.1.0";

}  // namespace

int main(int argc, char** argv) {
  const std::string_view command = argc >= 2 ? std::string_view(argv[1]) : std::string_view();
  if (command == "--version") {
    std::printf("%.*s\n", static_cast<int>(kVersionLine.size()), kVersionLine.data());
    return 0;
  }
  if (command.empty()) {
    std::fprintf(stderr, "uinfer: missing command\n");
    return 2;
  }
  std::fprintf(stderr, "uinfer: %.*s: not implemented\n", static_cast<int>(command.size()),
               command.data());
  return 2;
}
