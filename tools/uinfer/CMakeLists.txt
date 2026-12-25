file(GLOB UINFER_CLI_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_executable(uinfer ${UINFER_CLI_SOURCES})
# uinfer_runtime (the thread pool) and uinfer_model/uinfer_kernels_* reference
# each other. ld64 on macOS resolves that in one pass through the umbrella
# target; GNU ld needs every archive in a rescan group, so there the CLI links
# the libraries directly.
if(APPLE)
  target_link_libraries(uinfer PRIVATE uinfer::uinfer)
else()
  set(UINFER_CLI_LIBRARIES
    uinfer_io
    uinfer_tokenizer
    uinfer_kernels_ref
    uinfer_quant
    uinfer_model
    uinfer_runtime
    uinfer_spec)
  if(UINFER_HAVE_NEON)
    list(APPEND UINFER_CLI_LIBRARIES uinfer_kernels_neon)
  endif()
  if(UINFER_HAVE_ACCELERATE)
    list(APPEND UINFER_CLI_LIBRARIES uinfer_kernels_accelerate)
  endif()
  if(UINFER_HAVE_AVX2)
    list(APPEND UINFER_CLI_LIBRARIES uinfer_kernels_avx2)
  endif()
  if(UINFER_HAVE_SERVE)
    list(APPEND UINFER_CLI_LIBRARIES uinfer_serve)
  endif()
  target_link_libraries(uinfer PRIVATE
    "-Wl,--start-group" ${UINFER_CLI_LIBRARIES} "-Wl,--end-group")
endif()
uinfer_set_warnings(uinfer)

# The benchmark record names the exact commit the binary was built from. A
# source archive without .git reports "unknown" instead of failing the build.
execute_process(
  COMMAND git rev-parse HEAD
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE UINFER_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE UINFER_GIT_SHA_RESULT
  ERROR_QUIET)
if(NOT UINFER_GIT_SHA_RESULT EQUAL 0 OR UINFER_GIT_SHA STREQUAL "")
  set(UINFER_GIT_SHA "unknown")
endif()
target_compile_definitions(uinfer PRIVATE UINFER_GIT_SHA="${UINFER_GIT_SHA}")
