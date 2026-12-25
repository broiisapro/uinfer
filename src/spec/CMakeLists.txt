file(GLOB UINFER_SPEC_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_spec STATIC ${UINFER_SPEC_SOURCES})
target_link_libraries(uinfer_spec PUBLIC
  uinfer_build_config
  uinfer_model
  uinfer_runtime)
uinfer_set_warnings(uinfer_spec)
