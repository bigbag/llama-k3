cmake_minimum_required(VERSION 3.20)
project(llama-k3-a100 LANGUAGES C CXX)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mcpu=spacemit-a100")
check_cxx_source_compiles("
    #if __riscv_v_min_vlen < 1024 || !defined(__riscv_zvfbfwma) || !defined(__riscv_xsmtvdotii)
    #error Missing K3 A100 vector extensions
    #endif
    int main() { return 0; }
" K3_NATIVE_PROFILE)
unset(CMAKE_REQUIRED_FLAGS)
if (NOT K3_NATIVE_PROFILE)
    message(FATAL_ERROR "Use Bianbu's SpacemiT GCC with the spacemit-a100 profile")
endif()

# The native ISA assumes VLEN >= 1024. Never install these libraries globally.
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_compile_options(-mcpu=spacemit-a100)
add_subdirectory("${LLAMA_SOURCE}/ggml" ggml)
if (NOT SPACEMIT_RISCV_COMPILER_SUPPORT_VMADOT_S4 OR
    NOT SPACEMIT_RISCV_COMPILER_SUPPORT_VPACK OR
    NOT SPACEMIT_RISCV_COMPILER_SUPPORT_VNPACK)
    message(FATAL_ERROR "GGML cannot build the SpacemiT IME2 kernels with this compiler")
endif()

# ggml-cpu appends a generic -march, overriding the GCC CPU profile.
get_target_property(cpu_flags ggml-cpu COMPILE_OPTIONS)
list(FILTER cpu_flags EXCLUDE REGEX "^-march=")
set_property(TARGET ggml-cpu PROPERTY COMPILE_OPTIONS "${cpu_flags}")
