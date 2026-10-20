file(GLOB UINFER_CLI_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_executable(uinfer ${UINFER_CLI_SOURCES})
target_link_libraries(uinfer PRIVATE uinfer::uinfer)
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
