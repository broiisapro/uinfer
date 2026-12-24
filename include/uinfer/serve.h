#pragma once

#include <string>

#include "uinfer/model.h"
#include "uinfer/tokenizer.h"

namespace uinfer {

/// Options of the HTTP server.
struct ServeOptions {
  /// Address to bind. The default is reachable from this machine only.
  std::string host = "127.0.0.1";
  /// TCP port, 0 to 65535; 0 lets the system choose a free one.
  int port = 8080;
  /// Largest number of sequences decoded together, >= 1.
  int max_batch = 8;
  /// Longest sequence in positions, prompt and answer together, >= 1. A request
  /// that asks for more gets a 400.
  int max_seq = 2048;
  /// Blocks in the KV pool; 0 means enough for `max_batch` sequences of
  /// `max_seq` positions.
  int kv_blocks = 0;
};

/// Runs an OpenAI-compatible HTTP server until the process receives SIGINT or
/// SIGTERM, and returns the process exit code: 0 after a clean stop, 1 when the
/// address cannot be bound.
///
/// `POST /v1/chat/completions` answers as a whole or, with `"stream": true`, as
/// server-sent events, from the same prompt template as `uinfer chat`.
/// `GET /v1/models` lists one model, `model_id`. A request that cannot be
/// admitted at the moment gets a 503, a malformed one a 400. A client that
/// disconnects frees its KV blocks.
///
/// Once the server accepts connections it prints one line to standard output and
/// flushes it, with the real port also when `options.port` was 0:
///   uinfer serve: listening on http://HOST:PORT
///
/// Throws Error for options outside their range. The model and the tokenizer
/// must outlive the call, and nothing else may use the model meanwhile.
int serve(const ServeOptions& options, Qwen2Model& model, const Tokenizer& tokenizer,
          std::string model_id);

}  // namespace uinfer
