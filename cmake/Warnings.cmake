# Compiler warnings for first-party targets. Third-party targets fetched through
# FetchContent are never passed to uinfer_set_warnings().
#
# Exceptions list (each needs a one-line reason; none so far):
#   none

function(uinfer_set_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    if(UINFER_WERROR)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  endif()
endfunction()
