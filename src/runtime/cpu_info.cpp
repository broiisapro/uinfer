#include <uinfer/cpu_info.h>
#include <uinfer/error.h>

namespace uinfer {

const CpuInfo& CpuInfo::get() { throw Error("not implemented: uinfer::CpuInfo::get"); }

}  // namespace uinfer
