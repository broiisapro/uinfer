file(GLOB UINFER_SERVE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_serve STATIC ${UINFER_SERVE_SOURCES})
target_link_libraries(uinfer_serve PUBLIC
  uinfer_build_config
  uinfer_model
  uinfer_runtime
  uinfer_tokenizer
  nlohmann_json::nlohmann_json)
target_link_libraries(uinfer_serve PRIVATE httplib::httplib)
uinfer_set_warnings(uinfer_serve)
