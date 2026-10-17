#pragma once

#include <stdexcept>
#include <string>

namespace uinfer {

/// The only exception type uinfer throws (everything also catchable as
/// std::runtime_error). `what()` carries a human-readable description of the
/// invalid input or failed precondition, for example the offending tensor name
/// for a safetensors file, the field name for a config.json problem, or
/// "not implemented: <qualified function name>" for APIs that are declared but
/// not yet implemented in this phase.
///
/// Contract: functions throw Error only for invalid caller input, malformed
/// files or unavailable resources. Normal control flow (a missing tensor,
/// an absent backend) is signalled through return values such as nullptr or
/// std::optional. Messages are English, do not include trailing newlines and
/// never contain absolute local paths beyond the path the caller supplied.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace uinfer
