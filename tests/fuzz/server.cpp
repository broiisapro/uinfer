#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

#include <nlohmann/json.hpp>

#include <uinfer/model.h>
#include <uinfer/serve.h>
#include <uinfer/tokenizer.h>

#include "../../src/serve/chat_server.h"
#include "../serve/support.h"
#include "targets.h"

namespace uinfer_fuzz {
namespace {

using std::chrono::milliseconds;

// Room for the chat template and a short message with a token for every byte.
constexpr int kMaxPositions = 256;

::uinfer::ServeOptions AnyPort() {
  ::uinfer::ServeOptions options;
  options.port = 0;
  options.max_batch = 2;
  options.max_seq = kMaxPositions;
  return options;
}

/// The real server with the tiny model, one for the whole process.
struct RunningServer {
  std::unique_ptr<::uinfer::Qwen2Model> model = ::uinfer::test::TinyModel();
  ::uinfer::Tokenizer tokenizer = ::uinfer::test::TinyTokenizer();
  // A request that never gets complete is answered after a quarter of a second.
  ::uinfer::serving::ChatServer server{AnyPort(), *model, tokenizer, "tiny", {}, milliseconds(250)};

  RunningServer() {
    Check(server.bind(), "the server can bind a free port");
    server.start();
  }
};

bool SameLetters(std::string_view a, std::string_view b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](unsigned char x, unsigned char y) {
    return std::tolower(x) == std::tolower(y);
  });
}

/// The value of a header in "name: value\r\n" lines, or nothing.
std::string_view Header(std::string_view lines, std::string_view name) {
  while (!lines.empty()) {
    const std::string_view line = lines.substr(0, lines.find("\r\n"));
    lines.remove_prefix(std::min(lines.size(), line.size() + 2));
    const size_t colon = line.find(':');
    if (colon != std::string_view::npos && SameLetters(line.substr(0, colon), name)) {
      std::string_view value = line.substr(colon + 1);
      value.remove_prefix(std::min(value.size(), value.find_first_not_of(' ')));
      return value;
    }
  }
  return {};
}

size_t Number(std::string_view text, int base) {
  size_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  Check(error == std::errc() && end == text.data() + text.size(), "a length is a number");
  return value;
}

/// Repeats a call that a signal interrupted: libFuzzer's timer sends one every few
/// seconds.
template <typename Call>
ssize_t Uninterrupted(const Call& call) {
  ssize_t result = 0;
  do {
    result = call();
  } while (result < 0 && errno == EINTR);
  return result;
}

/// Sends the bytes and returns everything the server answers. `complete` says
/// that no more bytes are expected; otherwise the client closes its side, or the
/// server would wait for them.
std::string Exchange(int port, std::string_view bytes, bool complete) {
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  Check(client >= 0, "the test can open a socket");
  const timeval patience{20, 0};
  ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof(patience));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(port));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  int failure = ::connect(client, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0
                    ? 0
                    : errno;
  if (failure == EINTR) {  // It goes on by itself and must not be called again.
    pollfd connected{client, POLLOUT, 0};
    Uninterrupted([&] { return ::poll(&connected, 1, 20000); });
    socklen_t size = sizeof(failure);
    ::getsockopt(client, SOL_SOCKET, SO_ERROR, &failure, &size);
    failure = connected.revents == 0 ? ETIMEDOUT : failure;
  }
  Check(failure == 0, "the server still accepts connections");
  // The server may answer and close before it has everything: not an error. httplib
  // ignores SIGPIPE for the whole process.
  while (!bytes.empty()) {
    const ssize_t sent =
        Uninterrupted([&] { return ::send(client, bytes.data(), bytes.size(), 0); });
    if (sent <= 0) {
      break;
    }
    bytes.remove_prefix(static_cast<size_t>(sent));
  }
  if (!complete) {
    ::shutdown(client, SHUT_WR);
  }
  std::string answer;
  char buffer[4096];
  ssize_t received = 0;
  while ((received = Uninterrupted([&] { return ::recv(client, buffer, sizeof(buffer), 0); })) >
         0) {
    answer.append(buffer, static_cast<size_t>(received));
  }
  // A server that closes before it has read everything resets the connection, and
  // that can destroy the end of its answer.
  const bool reset = received < 0 && errno == ECONNRESET;
  Check(received == 0 || reset, "the server answers and closes within 20 seconds");
  ::close(client);
  return reset ? std::string() : answer;
}

/// The body without its chunk lengths.
std::string Joined(std::string_view chunks) {
  std::string body;
  while (true) {
    const size_t line = chunks.find("\r\n");
    Check(line != std::string_view::npos, "a stream ends with an empty chunk");
    const size_t size = Number(chunks.substr(0, line), 16);
    chunks.remove_prefix(line + 2);
    Check(chunks.size() >= size + 2 && chunks.substr(size, 2) == "\r\n", "a chunk is complete");
    if (size == 0) {
      return body;
    }
    body += chunks.substr(0, size);
    chunks.remove_prefix(size + 2);
  }
}

nlohmann::json Parsed(std::string_view text) {
  nlohmann::json value = nlohmann::json::parse(text, nullptr, false);
  Check(value.is_object(), "every message of the server is a JSON object");
  return value;
}

void CheckEvents(std::string_view events) {
  bool ended = false;
  while (!events.empty()) {
    const size_t end = events.find("\n\n");
    Check(end != std::string_view::npos && events.starts_with("data: "), "an event is complete");
    Check(!ended, "nothing follows the last event");
    const std::string_view data = events.substr(6, end - 6);
    events.remove_prefix(end + 2);
    if (data == "[DONE]") {
      ended = true;
    } else {
      Check(Parsed(data).contains("choices"), "a stream of a sound server has no error");
    }
  }
  Check(ended, "a stream ends with [DONE]");
}

/// Checks one answer and returns its status.
size_t CheckAnswer(std::string_view answer, bool head_only) {
  size_t status = 0;
  std::string_view headers;
  do {  // An "Expect" header gets an answer of its own first.
    Check(answer.starts_with("HTTP/1.1 ") && answer.size() > 12, "an answer starts with a status");
    status = Number(answer.substr(9, 3), 10);
    const size_t end = answer.find("\r\n\r\n");
    Check(end != std::string_view::npos, "the headers of an answer are complete");
    headers = answer.substr(0, end + 2);
    answer.remove_prefix(end + 4);
  } while (status == 100);
  // 206 answers a "Range" header, and 501 an unknown "Transfer-Encoding".
  Check(status == 200 || status == 206 || status == 501 || (status >= 400 && status < 500),
        "no input causes a server error");
  if (head_only) {
    return status;
  }
  if (SameLetters(Header(headers, "Transfer-Encoding"), "chunked")) {
    Check(status == 200, "only an accepted request gets a stream");
    CheckEvents(Joined(answer));
    return status;
  }
  if (Header(headers, "Content-Type") == "text/event-stream") {
    // An HTTP/1.0 client does not know chunks: the closed connection ends its stream.
    Check(status == 200 && Header(headers, "Connection") == "close",
          "a stream has chunks or ends with the connection");
    CheckEvents(answer);
    return status;
  }
  Check(Number(Header(headers, "Content-Length"), 10) == answer.size(), "the body is complete");
  if (status == 206) {
    return status;  // A part of the JSON.
  }
  if (status != 200) {
    Check(Parsed(answer).at("error").at("message").is_string(), "an error says what is wrong");
  } else {
    Parsed(answer);
  }
  return status;
}

/// Whether the bytes hold as much as their own headers announce.
bool IsComplete(std::string_view bytes) {
  const size_t end = bytes.find("\r\n\r\n");
  if (end == std::string_view::npos) {
    return false;
  }
  const std::string_view length = Header(bytes.substr(0, end + 2), "Content-Length");
  size_t size = 0;
  std::from_chars(length.data(), length.data() + length.size(), size);
  return bytes.size() - end - 4 >= size;
}

}  // namespace

// An input that starts with a brace is the body of a chat request and gets correct
// headers. Anything else is sent as it is.
bool fuzz_server(Input input) {
  static RunningServer running;
  std::string request(input.begin(), input.end());
  if (request.starts_with('{')) {
    request =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nContent-Length: " +
        std::to_string(request.size()) + "\r\n\r\n" + request;
  }
  const std::string answer = Exchange(running.server.port(), request, IsComplete(request));

  // The blocks of the request are free again soon after its answer.
  const ::uinfer::serving::Engine& engine = running.server.engine();
  for (int waited = 0; engine.free_blocks() != engine.total_blocks() || engine.queued() != 0;
       ++waited) {
    Check(waited < 5000, "a finished request gives its memory back");
    std::this_thread::sleep_for(milliseconds(1));
  }
  if (answer.empty()) {
    return false;  // Closed without a word, which is fine for what is not HTTP.
  }
  return CheckAnswer(answer, request.starts_with("HEAD ")) == 200;
}

}  // namespace uinfer_fuzz
