file(GLOB UINFER_TOKENIZER_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(uinfer_tokenizer STATIC ${UINFER_TOKENIZER_SOURCES})
target_link_libraries(uinfer_tokenizer PUBLIC
  uinfer_build_config
  nlohmann_json::nlohmann_json
  utf8proc::utf8proc)
uinfer_set_warnings(uinfer_tokenizer)
