file(GLOB UINFER_CLI_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_executable(uinfer ${UINFER_CLI_SOURCES})
target_link_libraries(uinfer PRIVATE uinfer::uinfer)
uinfer_set_warnings(uinfer)
