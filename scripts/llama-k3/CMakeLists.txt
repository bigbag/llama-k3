cmake_minimum_required(VERSION 3.20)
project(llama-k3-a100 LANGUAGES C CXX)

# The native ISA assumes VLEN >= 1024. Never install these libraries globally.
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_compile_options(-mcpu=spacemit-a100)
add_subdirectory("${LLAMA_SOURCE}/ggml" ggml)

# ggml-cpu appends a generic -march, overriding the GCC CPU profile.
get_target_property(cpu_flags ggml-cpu COMPILE_OPTIONS)
list(FILTER cpu_flags EXCLUDE REGEX "^-march=")
set_property(TARGET ggml-cpu PROPERTY COMPILE_OPTIONS "${cpu_flags}")
