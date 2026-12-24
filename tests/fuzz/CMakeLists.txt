set(UINFER_FUZZ_TARGETS safetensors config tokenizer uinfer npy)

add_library(uinfer_fuzz_targets STATIC input_file.cpp)
foreach(target ${UINFER_FUZZ_TARGETS})
  target_sources(uinfer_fuzz_targets PRIVATE ${target}.cpp)
endforeach()
target_link_libraries(uinfer_fuzz_targets PUBLIC uinfer_build_config uinfer_io uinfer_tokenizer)
uinfer_set_warnings(uinfer_fuzz_targets)

uinfer_add_test(uinfer_fuzz_corpus_tests SOURCES corpus_test.cpp LIBS uinfer_fuzz_targets)
target_compile_definitions(uinfer_fuzz_corpus_tests PRIVATE
  UINFER_FUZZ_CORPUS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/corpus")

# The programs that make up new inputs: bin/uinfer_fuzz_<target>. libFuzzer comes
# with clang, but not with Apple's.
if(UINFER_FUZZ)
  add_custom_target(uinfer_fuzzers)
  foreach(target ${UINFER_FUZZ_TARGETS})
    add_executable(uinfer_fuzz_${target} libfuzzer_main.cpp)
    target_link_libraries(uinfer_fuzz_${target} PRIVATE uinfer_fuzz_targets)
    target_compile_definitions(uinfer_fuzz_${target} PRIVATE UINFER_FUZZ_TARGET=${target})
    target_link_options(uinfer_fuzz_${target} PRIVATE -fsanitize=fuzzer)
    uinfer_set_warnings(uinfer_fuzz_${target})
    add_dependencies(uinfer_fuzzers uinfer_fuzz_${target})
  endforeach()
endif()
