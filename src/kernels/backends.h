#pragma once

// Internal backend entry points. registry.cpp calls these through the
// UINFER_HAVE_* guards; each implementation file fills its own table and never
// references another backend's entries. This header is not part of the public
// interface (nothing under include/uinfer includes it).

#include <uinfer/kernels.h>

namespace uinfer {

/// Scalar oracle table, always present and complete.
const KernelTable& ref_kernels();

#if UINFER_HAVE_NEON
/// arm64 NEON table, complete for the f32 and q8 kernel sets.
const KernelTable& neon_kernels();
#endif

#if UINFER_HAVE_ACCELERATE
/// Apple Accelerate table (f32 only, no q8 entries).
const KernelTable& accelerate_kernels();
#endif

#if UINFER_HAVE_AVX2
/// x86_64 AVX2+FMA table, complete for the f32 and q8 kernel sets.
const KernelTable& avx2_kernels();
#endif

#if UINFER_HAVE_SME
/// Experimental arm64 SME table, only in builds with UINFER_SME=ON.
const KernelTable& sme_kernels();
#endif

}  // namespace uinfer
