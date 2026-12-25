#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "uinfer/kernels.h"
#include "uinfer/model.h"

namespace uinfer::detail {

/// Every weight format, in the order of the enumerators.
const std::vector<LoadOptions::Quant>& AllQuants();

/// Whether the model can run `quant` with the kernels of `table`.
bool SupportsQuant(const KernelTable& table, LoadOptions::Quant quant);

/// Throws Error, naming the backend, the format and the formats that do work,
/// unless SupportsQuant().
void RequireQuant(const KernelTable& table, LoadOptions::Quant quant);

/// Whether two formats store weights the same way. Int8 and Int8Dot do; they
/// differ only in the kernels.
bool SameStorage(LoadOptions::Quant a, LoadOptions::Quant b);

/// Throws Error when the model has a separate output matrix. Weights holds only
/// one matrix for the token lookup and the output, so such a model would run
/// with the wrong one and give wrong text without any warning.
void RequireTiedEmbeddings(const ModelConfig& config);

/// Whether `path` is a regular file that starts with the `.uinfer` magic.
bool IsUinferFile(const std::filesystem::path& path);

/// The format named in the header of a `.uinfer` file. Reads only the header;
/// throws Error when it is cut off or malformed.
LoadOptions::Quant ReadUinferQuant(const std::filesystem::path& file);

/// Throws Error when `model` can never provide weights as `quant`, whatever the
/// backend: int4 from a model folder, or a `.uinfer` file that holds another
/// format, or one combined with a tensor prefix.
void RequireSource(const std::filesystem::path& model, LoadOptions::Quant quant,
                   const std::string& tensor_prefix = {});

/// Loads the weights of `model`, stored the way `quant` needs. `model` is a
/// `.uinfer` file, or a folder with config.json and model.safetensors, whose
/// weights are converted while loading. Calls RequireSource() first.
Weights LoadWeights(const std::filesystem::path& model, LoadOptions::Quant quant,
                    const std::string& tensor_prefix = {});

}  // namespace uinfer::detail
