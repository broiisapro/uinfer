enable_testing()
include(GoogleTest)

# uinfer_add_test(<name> SOURCES <files...> LIBS <targets...>)
# Builds one test executable per directory and registers its tests with CTest.
# PRE_TEST discovery runs each binary (under Rosetta or a sanitizer as needed)
# at test time to enumerate its cases.
function(uinfer_add_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "uinfer_add_test(${name}): SOURCES is required")
  endif()
  add_executable(${name} ${ARG_SOURCES})
  target_link_libraries(${name} PRIVATE ${ARG_LIBS} GTest::gtest_main)
  target_compile_definitions(${name} PRIVATE
    UINFER_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/tests/fixtures"
    UINFER_BIN_DIR="${CMAKE_BINARY_DIR}/bin")
  uinfer_set_warnings(${name})
  gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
endfunction()

add_subdirectory(io)
add_subdirectory(tokenizer)
add_subdirectory(kernels)
add_subdirectory(model)
add_subdirectory(runtime)
add_subdirectory(quant)
add_subdirectory(contract)
add_subdirectory(fuzz)

# Test folders of parts that may not be in the tree yet. tests/metal is built
# only when the Metal backend is.
foreach(folder serve spec)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${folder}/CMakeLists.txt")
    add_subdirectory(${folder})
  endif()
endforeach()
if(UINFER_HAVE_METAL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/metal/CMakeLists.txt")
  add_subdirectory(metal)
endif()
