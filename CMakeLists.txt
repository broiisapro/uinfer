cmake_minimum_required(VERSION 3.28)

project(uinfer VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# uinfer uses no C++20 modules; keep dependency scanning (and its clang-scan-deps
# requirement on Linux clang + Ninja) out of the build.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# On Linux, clang links the sanitizer runtime into the program, where the copy of
# operator new in ThreadSanitizer collides with a test that replaces it. The
# linux-tsan preset links the shared runtime instead; clang does not record where
# that library is.
if(CMAKE_EXE_LINKER_FLAGS MATCHES "-shared-libsan")
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -print-runtime-dir
    OUTPUT_VARIABLE UINFER_SANITIZER_RUNTIME_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  # In the linker flags rather than CMAKE_BUILD_RPATH: the programs that
  # dependencies run while configuring need it too.
  string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,-rpath,${UINFER_SANITIZER_RUNTIME_DIR}")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Options)
include(Warnings)
include(Dependencies)

# Shared build configuration for every first-party target: include directory and
# backend availability compile definitions.
add_library(uinfer_build_config INTERFACE)
target_include_directories(uinfer_build_config INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_definitions(uinfer_build_config INTERFACE ${UINFER_COMPILE_DEFINITIONS})

# Umbrella interface target: consumers link uinfer::uinfer and get the public
# include directory, the compile definitions and every first-party library.
add_library(uinfer_interface INTERFACE)
add_library(uinfer::uinfer ALIAS uinfer_interface)
target_link_libraries(uinfer_interface INTERFACE uinfer_build_config)

add_subdirectory(src/io)
add_subdirectory(src/tokenizer)
add_subdirectory(src/kernels)
add_subdirectory(src/quant)
add_subdirectory(src/model)
add_subdirectory(src/runtime)
# The HTTP server and speculative decoding are built as soon as their folders
# exist. Each defines the library named here.
set(UINFER_HAVE_SERVE OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/serve/CMakeLists.txt")
  set(UINFER_HAVE_SERVE ON)
  add_subdirectory(src/serve)  # uinfer_serve
endif()
set(UINFER_HAVE_SPEC OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/spec/CMakeLists.txt")
  set(UINFER_HAVE_SPEC ON)
  add_subdirectory(src/spec)  # uinfer_spec
endif()
add_subdirectory(tools/uinfer)

if(UINFER_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(UINFER_BUILD_BENCH)
  add_subdirectory(bench/micro)
endif()

set(UINFER_LINK_LIBRARIES
  uinfer_io
  uinfer_tokenizer
  uinfer_kernels_ref
  uinfer_quant
  uinfer_model
  uinfer_runtime)
if(UINFER_HAVE_NEON)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_kernels_neon)
endif()
if(UINFER_HAVE_ACCELERATE)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_kernels_accelerate)
endif()
if(UINFER_HAVE_AVX2)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_kernels_avx2)
endif()
if(UINFER_HAVE_SME)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_kernels_sme)
endif()
if(UINFER_HAVE_METAL)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_kernels_metal)
endif()
if(UINFER_HAVE_SERVE)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_serve)
endif()
if(UINFER_HAVE_SPEC)
  list(APPEND UINFER_LINK_LIBRARIES uinfer_spec)
endif()
target_link_libraries(uinfer_interface INTERFACE ${UINFER_LINK_LIBRARIES})
