# Build options and backend availability detection (included from the top level).

option(UINFER_OPENMP "Use OpenMP (Homebrew libomp on macOS) behind the thread pool interface" OFF)
option(UINFER_BUILD_TESTS "Build the unit tests" ON)
option(UINFER_BUILD_BENCH "Build the microbenchmarks" ON)
option(UINFER_WERROR "Treat compiler warnings as errors" OFF)
option(UINFER_METAL "Build the Metal backend when its sources exist (Apple only)" OFF)
option(UINFER_SME "Build the experimental arm64 SME backend when its sources exist" OFF)
option(UINFER_FUZZ "Build the libFuzzer programs in tests/fuzz (clang with libFuzzer only)" OFF)
option(UINFER_X86_FMA "Compile the AVX2 backend with -mfma" ON)

set(UINFER_COMPILE_DEFINITIONS "")

# Target architecture. On macOS CMAKE_SYSTEM_PROCESSOR describes the host, so a
# cross build (CMAKE_OSX_ARCHITECTURES=x86_64 on Apple silicon) must override it.
set(UINFER_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  list(LENGTH CMAKE_OSX_ARCHITECTURES UINFER_OSX_ARCH_COUNT)
  if(NOT UINFER_OSX_ARCH_COUNT EQUAL 1)
    message(FATAL_ERROR
      "uinfer builds one architecture at a time; got CMAKE_OSX_ARCHITECTURES="
      "'${CMAKE_OSX_ARCHITECTURES}'.")
  endif()
  set(UINFER_TARGET_ARCH "${CMAKE_OSX_ARCHITECTURES}")
endif()

# Backend availability. NEON on arm64, AVX2 on x86_64, Accelerate on Apple.
if(UINFER_TARGET_ARCH MATCHES "^(arm64|aarch64)$")
  set(UINFER_HAVE_NEON ON)
else()
  set(UINFER_HAVE_NEON OFF)
endif()

if(UINFER_TARGET_ARCH MATCHES "^(x86_64|AMD64|amd64)$")
  set(UINFER_HAVE_AVX2 ON)
else()
  set(UINFER_HAVE_AVX2 OFF)
endif()

if(APPLE)
  set(UINFER_HAVE_ACCELERATE ON)
else()
  set(UINFER_HAVE_ACCELERATE OFF)
endif()

# SME is opt-in, and its sources may not be in the tree yet.
set(UINFER_HAVE_SME OFF)
if(UINFER_SME)
  if(NOT UINFER_HAVE_NEON)
    message(FATAL_ERROR "UINFER_SME=ON needs an arm64 target, got '${UINFER_TARGET_ARCH}'.")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../src/kernels/sme/CMakeLists.txt")
    set(UINFER_HAVE_SME ON)
  else()
    message(STATUS "uinfer: UINFER_SME=ON, but src/kernels/sme does not exist; not built")
  endif()
endif()

# Metal is opt-in too. Without its sources the option still configures, and the
# binary reports the backend as unavailable.
set(UINFER_HAVE_METAL OFF)
if(UINFER_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "UINFER_METAL=ON needs an Apple platform.")
  endif()
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../src/kernels/metal/CMakeLists.txt")
    set(UINFER_HAVE_METAL ON)
  else()
    message(STATUS "uinfer: UINFER_METAL=ON, but src/kernels/metal does not exist; not built")
  endif()
endif()

if(NOT UINFER_HAVE_NEON AND NOT UINFER_HAVE_AVX2)
  message(WARNING
    "uinfer: target architecture '${UINFER_TARGET_ARCH}' has no SIMD backend; only ref is built.")
endif()

if(UINFER_HAVE_NEON)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_NEON=1)
endif()
if(UINFER_HAVE_ACCELERATE)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_ACCELERATE=1)
endif()
if(UINFER_HAVE_AVX2)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_AVX2=1)
endif()
if(UINFER_HAVE_SME)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_SME=1)
endif()
if(UINFER_HAVE_METAL)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_METAL=1)
endif()

if(UINFER_OPENMP)
  if(APPLE)
    # Apple clang ships no OpenMP runtime and Homebrew libomp is keg-only, so
    # FindOpenMP needs explicit flags and library hints (Kitware issue #24097).
    set(UINFER_LIBOMP_ROOT "" CACHE PATH
      "Prefix of the libomp installation used when UINFER_OPENMP=ON")
    if(NOT UINFER_LIBOMP_ROOT)
      find_program(UINFER_BREW_EXECUTABLE brew)
      if(UINFER_BREW_EXECUTABLE)
        execute_process(
          COMMAND "${UINFER_BREW_EXECUTABLE}" --prefix libomp
          OUTPUT_VARIABLE UINFER_LIBOMP_ROOT
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
          RESULT_VARIABLE UINFER_BREW_RESULT)
        if(NOT UINFER_BREW_RESULT EQUAL 0)
          set(UINFER_LIBOMP_ROOT "")
        endif()
      endif()
    endif()
    if(NOT UINFER_LIBOMP_ROOT OR NOT EXISTS "${UINFER_LIBOMP_ROOT}/include/omp.h")
      message(FATAL_ERROR
        "UINFER_OPENMP=ON requires Homebrew libomp (brew install libomp); no omp.h found "
        "under '${UINFER_LIBOMP_ROOT}'. Set -DUINFER_LIBOMP_ROOT=<prefix> to override.")
    endif()
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${UINFER_LIBOMP_ROOT}/include")
    set(OpenMP_CXX_LIB_NAMES omp)
    set(OpenMP_omp_LIBRARY "${UINFER_LIBOMP_ROOT}/lib/libomp.dylib")
  endif()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  list(APPEND UINFER_COMPILE_DEFINITIONS UINFER_HAVE_OPENMP=1)
endif()

message(STATUS "uinfer: target architecture ${UINFER_TARGET_ARCH}; "
  "NEON=${UINFER_HAVE_NEON} Accelerate=${UINFER_HAVE_ACCELERATE} AVX2=${UINFER_HAVE_AVX2} "
  "SME=${UINFER_HAVE_SME} Metal=${UINFER_HAVE_METAL} "
  "OpenMP=${UINFER_OPENMP} WERROR=${UINFER_WERROR}")
