file(GLOB UINFER_CONTRACT_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
if(UINFER_CONTRACT_TEST_SOURCES)
  uinfer_add_test(uinfer_contract_tests SOURCES ${UINFER_CONTRACT_TEST_SOURCES} LIBS uinfer::uinfer)
endif()

# Every public header must compile on its own: one source file per header that
# includes it first, and a second time to check its include guard.
file(GLOB UINFER_PUBLIC_HEADERS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/include/uinfer/*.h")
set(UINFER_HEADER_SOURCES "")
foreach(header ${UINFER_PUBLIC_HEADERS})
  get_filename_component(name "${header}" NAME_WE)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/headers/${name}.cpp")
  file(CONFIGURE OUTPUT "${source}"
    CONTENT "#include <uinfer/${name}.h>\n#include <uinfer/${name}.h>\n")
  list(APPEND UINFER_HEADER_SOURCES "${source}")
endforeach()
add_library(uinfer_header_check OBJECT ${UINFER_HEADER_SOURCES})
target_link_libraries(uinfer_header_check PRIVATE uinfer_build_config)
uinfer_set_warnings(uinfer_header_check)
