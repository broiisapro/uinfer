#include <uinfer/config.h>

#include <cmath>

#include "targets.h"

namespace uinfer_fuzz {

bool fuzz_config(Input input) {
  const std::filesystem::path path = write_input(input);
  const auto config = Accepted([&] { return ::uinfer::ModelConfig::from_json(path); });
  if (!config) {
    return false;
  }
  Check(config->hidden > 0 && config->intermediate > 0 && config->n_layers > 0 &&
            config->n_heads > 0 && config->n_kv_heads > 0 && config->head_dim > 0 &&
            config->vocab > 0 && config->max_pos > 0,
        "every size is positive");
  Check(config->rms_eps > 0 && std::isfinite(config->rms_eps),
        "rms_norm_eps is positive and finite as a float");
  Check(config->rope_theta > 0 && std::isfinite(config->rope_theta),
        "rope_theta is positive and finite");
  Check(config->hidden == config->n_heads * config->head_dim,
        "the heads divide the hidden size exactly");
  Check(config->n_heads == config->n_kv_heads * config->n_kv_groups(),
        "the KV heads divide the heads exactly");
  return true;
}

}  // namespace uinfer_fuzz
