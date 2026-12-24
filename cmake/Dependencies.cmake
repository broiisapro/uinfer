# Pinned third-party dependencies. Fetched as archives (not git clones) and
# verified with URL_HASH SHA256, so Rosetta, Linux and Docker builds need no git.
# github.com only redirects archive downloads to codeload.github.com, so that
# server is listed as a second address and one bad answer does not end a build.
include(FetchContent)

# GoogleTest v1.18.0
set(UINFER_GTEST_TAG "v1.18.0")
set(UINFER_GTEST_COMMIT "063de7e9578f82b369302001269680b4b1553359")
set(UINFER_GTEST_URL
  "https://github.com/google/googletest/archive/${UINFER_GTEST_COMMIT}.tar.gz"
  "https://codeload.github.com/google/googletest/tar.gz/${UINFER_GTEST_COMMIT}")
set(UINFER_GTEST_SHA256 "623fe05d283020f37a579a8985ba338091ac7229da62b5591ff40acdf05b95e2")

# Google Benchmark v1.9.5
set(UINFER_BENCHMARK_TAG "v1.9.5")
set(UINFER_BENCHMARK_COMMIT "192ef10025eb2c4cdd392bc502f0c852196baa48")
set(UINFER_BENCHMARK_URL
  "https://github.com/google/benchmark/archive/${UINFER_BENCHMARK_COMMIT}.tar.gz"
  "https://codeload.github.com/google/benchmark/tar.gz/${UINFER_BENCHMARK_COMMIT}")
set(UINFER_BENCHMARK_SHA256 "f82705a2726d8f6cdcda274b841f6314dbfc6f731cdda06c946f310ec1cc3ad9")

# nlohmann/json v3.12.0 (the release asset is the official tag archive)
set(UINFER_JSON_TAG "v3.12.0")
set(UINFER_JSON_COMMIT "55f93686c01528224f448c19128836e7df245f72")
set(UINFER_JSON_URL "https://github.com/nlohmann/json/releases/download/${UINFER_JSON_TAG}/json.tar.xz")
set(UINFER_JSON_SHA256 "42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa")

# utf8proc v2.12.0
set(UINFER_UTF8PROC_TAG "v2.12.0")
set(UINFER_UTF8PROC_COMMIT "79cdd5ab40c79afa559f689ffc13b76812dee1ac")
set(UINFER_UTF8PROC_URL
  "https://github.com/JuliaStrings/utf8proc/archive/${UINFER_UTF8PROC_COMMIT}.tar.gz"
  "https://codeload.github.com/JuliaStrings/utf8proc/tar.gz/${UINFER_UTF8PROC_COMMIT}")
set(UINFER_UTF8PROC_SHA256 "e8fadfcd531d65525cbef157b866c5408e2e3f0d7c0f3aefb0bce01a7a08e35d")

# cpp-httplib v0.72.0 (MIT; only the HTTP server library links it)
set(UINFER_HTTPLIB_TAG "v0.72.0")
set(UINFER_HTTPLIB_COMMIT "573302761d94ac186b892938e112fec4e337f6da")
set(UINFER_HTTPLIB_URL
  "https://github.com/yhirose/cpp-httplib/archive/${UINFER_HTTPLIB_COMMIT}.tar.gz"
  "https://codeload.github.com/yhirose/cpp-httplib/tar.gz/${UINFER_HTTPLIB_COMMIT}")
set(UINFER_HTTPLIB_SHA256 "3e3045d98cdd4885c5fb36172ab73041a78ab80dd8d712df29b218d59ee48db0")

# metal-cpp for macOS 27.0.1 (Apache 2.0, LICENSE.txt in the archive)
set(UINFER_METALCPP_TAG "release/metal-cpp_macOS27.0.1_iOS27.0.1")
set(UINFER_METALCPP_COMMIT "8cdde68ae36a636c84cbb48ebcbc8f3b60251ea0")
set(UINFER_METALCPP_URL
  "https://github.com/apple/metal-cpp/archive/${UINFER_METALCPP_COMMIT}.tar.gz"
  "https://codeload.github.com/apple/metal-cpp/tar.gz/${UINFER_METALCPP_COMMIT}")
set(UINFER_METALCPP_SHA256 "c2f3d57088cef7264feb68c9fc552ce46e269979360db9877b16e251af368a08")

# Optional shared download/extract cache: $UINFER_FETCHCONTENT_DIR/<preset name>.
# Every preset sets UINFER_PRESET_NAME; manual configurations fall back to "manual".
set(UINFER_PRESET_NAME "manual" CACHE STRING
  "Preset name; selects the subdirectory under UINFER_FETCHCONTENT_DIR")
if(DEFINED ENV{UINFER_FETCHCONTENT_DIR})
  set(FETCHCONTENT_BASE_DIR "$ENV{UINFER_FETCHCONTENT_DIR}/${UINFER_PRESET_NAME}")
endif()

# ccache is a compiler launcher only when it is installed.
find_program(UINFER_CCACHE_EXECUTABLE ccache)
if(UINFER_CCACHE_EXECUTABLE)
  set(CMAKE_C_COMPILER_LAUNCHER "${UINFER_CCACHE_EXECUTABLE}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${UINFER_CCACHE_EXECUTABLE}")
endif()

FetchContent_Declare(googletest
  URL ${UINFER_GTEST_URL}
  DOWNLOAD_NAME gtest.tar.gz
  URL_HASH "SHA256=${UINFER_GTEST_SHA256}")

FetchContent_Declare(googlebenchmark
  URL ${UINFER_BENCHMARK_URL}
  DOWNLOAD_NAME benchmark.tar.gz
  URL_HASH "SHA256=${UINFER_BENCHMARK_SHA256}")

FetchContent_Declare(nlohmann_json
  URL "${UINFER_JSON_URL}"
  URL_HASH "SHA256=${UINFER_JSON_SHA256}")

FetchContent_Declare(utf8proc
  URL ${UINFER_UTF8PROC_URL}
  DOWNLOAD_NAME utf8proc.tar.gz
  URL_HASH "SHA256=${UINFER_UTF8PROC_SHA256}")

FetchContent_Declare(httplib
  URL ${UINFER_HTTPLIB_URL}
  DOWNLOAD_NAME httplib.tar.gz
  URL_HASH "SHA256=${UINFER_HTTPLIB_SHA256}")

FetchContent_Declare(metalcpp
  URL ${UINFER_METALCPP_URL}
  DOWNLOAD_NAME metalcpp.tar.gz
  URL_HASH "SHA256=${UINFER_METALCPP_SHA256}")

# Third-party tests and install rules stay disabled.
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
set(UTF8PROC_INSTALL OFF CACHE BOOL "" FORCE)
set(UTF8PROC_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
set(HTTPLIB_TEST OFF CACHE BOOL "" FORCE)
# Plain HTTP only: nothing on the build machine may change what gets linked.
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_NON_BLOCKING_GETADDRINFO OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(nlohmann_json utf8proc)

if(UINFER_BUILD_TESTS)
  FetchContent_MakeAvailable(googletest)
endif()
if(UINFER_BUILD_BENCH)
  FetchContent_MakeAvailable(googlebenchmark)
endif()
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../src/serve/CMakeLists.txt")
  FetchContent_MakeAvailable(httplib)
endif()
if(UINFER_METAL)
  # Headers only, without a build file of their own. SYSTEM keeps their warnings
  # out of a build that treats warnings as errors.
  FetchContent_MakeAvailable(metalcpp)
  add_library(metal_cpp INTERFACE)
  target_include_directories(metal_cpp SYSTEM INTERFACE "${metalcpp_SOURCE_DIR}")
  target_link_libraries(metal_cpp INTERFACE
    "-framework Metal" "-framework Foundation" "-framework QuartzCore")
endif()
