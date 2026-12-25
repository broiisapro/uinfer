file(GLOB UINFER_TOKENIZER_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
if(UINFER_TOKENIZER_TEST_SOURCES)
  uinfer_add_test(uinfer_tokenizer_tests SOURCES ${UINFER_TOKENIZER_TEST_SOURCES} LIBS uinfer::uinfer
                  utf8proc::utf8proc)
endif()
