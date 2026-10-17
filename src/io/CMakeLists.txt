file(GLOB UINFER_IO_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_io STATIC ${UINFER_IO_SOURCES})
target_link_libraries(uinfer_io PUBLIC uinfer_build_config nlohmann_json::nlohmann_json)
uinfer_set_warnings(uinfer_io)
