cmake_minimum_required(VERSION 3.24)
project(rdna2_llm_kernels VERSION 0.1.0 LANGUAGES C CXX)

# Standalone RDNA2 LLM Kernel Pack build (no external language-runtime dependency).
# Configure with the ROCm clang C/C++ compilers and a Windows RC compiler, e.g.:
#   cmake -S . -B build -G Ninja ^
#     -DCMAKE_C_COMPILER=C:/Rocm10/lib/llvm/bin/clang.exe ^
#     -DCMAKE_CXX_COMPILER=C:/Rocm10/lib/llvm/bin/clang++.exe ^
#     -DCMAKE_RC_COMPILER=".../rc.exe" ^
#     -DRDNA2_ROCM_ROOT=C:/Rocm10 -DRDNA2_HIP_ARCH=gfx1031
# The ROCm root is discovered from RDNA2_ROCM_ROOT, ROCM_PATH, HIP_PATH or C:/Rocm10.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(RDNA2_HIP_ARCH "gfx1031" CACHE STRING "RDNA2 target architecture for Phase 0 smoke kernels")
set(RDNA2_BUILD_TESTS ON CACHE BOOL "Build Phase 0 ABI/device smoke tests")

if(NOT DEFINED RDNA2_ROCM_ROOT OR RDNA2_ROCM_ROOT STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(RDNA2_ROCM_ROOT "$ENV{ROCM_PATH}")
    elseif(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
        set(RDNA2_ROCM_ROOT "$ENV{HIP_PATH}")
    else()
        set(RDNA2_ROCM_ROOT "C:/Rocm10")
    endif()
endif()
file(TO_CMAKE_PATH "${RDNA2_ROCM_ROOT}" RDNA2_ROCM_ROOT)
set(RDNA2_ROCM_ROOT "${RDNA2_ROCM_ROOT}" CACHE PATH "ROCm installation root" FORCE)

set(RDNA2_HIP_INCLUDE "${RDNA2_ROCM_ROOT}/include")
set(RDNA2_HIP_LIB_DIR "${RDNA2_ROCM_ROOT}/lib")
set(RDNA2_CLANGXX "${RDNA2_ROCM_ROOT}/lib/llvm/bin/clang++.exe" CACHE FILEPATH "ROCm clang++ used for HIP sources")
if(NOT EXISTS "${RDNA2_CLANGXX}")
    find_program(RDNA2_CLANGXX_FOUND NAMES clang++ HINTS "${RDNA2_ROCM_ROOT}/lib/llvm/bin" "${RDNA2_ROCM_ROOT}/bin")
    if(RDNA2_CLANGXX_FOUND)
        set(RDNA2_CLANGXX "${RDNA2_CLANGXX_FOUND}" CACHE FILEPATH "ROCm clang++ used for HIP sources" FORCE)
    endif()
endif()
set(RDNA2_HIP_DEVICE_LIB "${RDNA2_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
if(NOT EXISTS "${RDNA2_HIP_INCLUDE}/hip/hip_runtime.h")
    message(FATAL_ERROR "ROCm HIP headers not found under ${RDNA2_HIP_INCLUDE}; set RDNA2_ROCM_ROOT")
endif()

# Build metadata (compiler, ROCm/HIP version, arch, flags, git commit).
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" --version RESULT_VARIABLE _ccrc OUTPUT_VARIABLE _ccout ERROR_VARIABLE _ccerr)
string(STRIP "${_ccout}" _ccver)
string(REPLACE "\n" " " _ccver "${_ccver}")
string(REPLACE "\r" " " _ccver "${_ccver}")
string(REPLACE "\"" "'" _ccver "${_ccver}")
string(REPLACE "\\" "/" _ccver "${_ccver}")
if(_ccver STREQUAL "")
    set(_ccver "clang (version unavailable)")
endif()
set(_hipver "ROCm (hipconfig unavailable)")
if(WIN32)
    execute_process(COMMAND cmd /c "${RDNA2_ROCM_ROOT}/bin/hipconfig.bat" --version RESULT_VARIABLE _hrc OUTPUT_VARIABLE _hout ERROR_VARIABLE _herr)
else()
    execute_process(COMMAND "${RDNA2_ROCM_ROOT}/bin/hipconfig" --version RESULT_VARIABLE _hrc OUTPUT_VARIABLE _hout ERROR_VARIABLE _herr)
endif()
if(_hrc EQUAL 0)
    string(STRIP "${_hout}" _hipver)
    string(REPLACE "\n" " " _hipver "${_hipver}")
    string(REPLACE "\r" " " _hipver "${_hipver}")
    string(REPLACE "\"" "'" _hipver "${_hipver}")
    string(REPLACE "\\" "/" _hipver "${_hipver}")
    string(REGEX MATCH "[0-9]+\\.[0-9]+[0-9A-Za-z.\\-]*" _hipnum "${_hipver}")
    if(NOT _hipnum STREQUAL "")
        set(_hipver "ROCm ${_hipnum}")
    endif()
endif()
execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" RESULT_VARIABLE _grc OUTPUT_VARIABLE _gitout ERROR_VARIABLE _giterr)
string(STRIP "${_gitout}" _gitrev)
if(NOT _grc EQUAL 0 OR _gitrev STREQUAL "")
    set(_gitrev "unknown")
endif()
string(REPLACE "\\" "/" _gitrev "${_gitrev}")
set(RDNA2_BUILD_FLAGS_STR "ABI=1 ARCH=${RDNA2_HIP_ARCH} OPT=${CMAKE_BUILD_TYPE}")
set(RDNA2_BUILD_METADATA "project=rdna2-llm-kernels\nversion=${PROJECT_VERSION}\nabi_version=1\narch=${RDNA2_HIP_ARCH}\ncompiler=${_ccver}\nrocm=${_hipver}\ngit_commit=${_gitrev}\nflags=${RDNA2_BUILD_FLAGS_STR}\ngenerator=${CMAKE_GENERATOR}\n")

# Public library (Phase 0: ABI/version/device/capability/registry/format queries + unsupported stubs).
add_library(rdna2_llm_kernels SHARED
    src/runtime/error.cpp
    src/runtime/hip_context.cpp
    src/runtime/device_query.cpp
    src/host/registry.cpp
    src/host/dispatch.cpp)
target_include_directories(rdna2_llm_kernels
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>" "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${RDNA2_HIP_INCLUDE}")
target_compile_definitions(rdna2_llm_kernels PRIVATE
    RDNA2_LLM_BUILDING=1
    __HIP_PLATFORM_AMD__=1
    _CRT_SECURE_NO_WARNINGS=1
    "RDNA2_BUILD_COMPILER=\"${_ccver}\""
    "RDNA2_BUILD_ROCM=\"${_hipver}\""
    "RDNA2_BUILD_ARCH=\"${RDNA2_HIP_ARCH}\""
    "RDNA2_BUILD_GIT=\"${_gitrev}\""
    "RDNA2_BUILD_FLAGS=\"${RDNA2_BUILD_FLAGS_STR}\"")
target_link_directories(rdna2_llm_kernels PRIVATE "${RDNA2_HIP_LIB_DIR}")
if(NOT WIN32)
    target_link_libraries(rdna2_llm_kernels PRIVATE amdhip64)
endif()
set_target_properties(rdna2_llm_kernels PROPERTIES
    OUTPUT_NAME "rdna2_llm_kernels"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/build_metadata.txt" "${RDNA2_BUILD_METADATA}")

# Install/package rules.
include(GNUInstallDirs)
install(TARGETS rdna2_llm_kernels EXPORT rdna2_llm_kernelsTargets
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT rdna2_llm_kernelsTargets NAMESPACE rdna2_llm::
    FILE rdna2_llm_kernelsConfig.cmake
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/rdna2_llm_kernels")

if(RDNA2_BUILD_TESTS)
    enable_testing()

    # Tiny HIP smoke-test library: gfx1031 vector-add kernel with caller stream.
    add_library(rdna2_llm_smoke SHARED tests/smoke_vector_add.hip)
    set_source_files_properties(tests/smoke_vector_add.hip PROPERTIES
        LANGUAGE CXX
        COMPILE_OPTIONS "-x;hip;--offload-arch=${RDNA2_HIP_ARCH};--rocm-device-lib-path=${RDNA2_HIP_DEVICE_LIB};-I${RDNA2_HIP_INCLUDE};-Wno-ignored-attributes")
    target_include_directories(rdna2_llm_smoke PRIVATE "${RDNA2_HIP_INCLUDE}")
    target_link_directories(rdna2_llm_smoke PRIVATE "${RDNA2_HIP_LIB_DIR}")
    target_link_libraries(rdna2_llm_smoke PRIVATE amdhip64)
    set_target_properties(rdna2_llm_smoke PROPERTIES OUTPUT_NAME "rdna2_llm_smoke" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

    add_executable(test_abi_c tests/test_abi_c.c)
    target_link_libraries(test_abi_c PRIVATE rdna2_llm_kernels)
    set_target_properties(test_abi_c PROPERTIES LINKER_LANGUAGE CXX)

    add_executable(test_abi_cpp tests/test_abi_cpp.cpp)
    target_link_libraries(test_abi_cpp PRIVATE rdna2_llm_kernels)

    add_executable(test_smoke tests/smoke_driver.cpp)
    target_compile_definitions(test_smoke PRIVATE __HIP_PLATFORM_AMD__=1)
    target_include_directories(test_smoke PRIVATE "${RDNA2_HIP_INCLUDE}")
    target_link_directories(test_smoke PRIVATE "${RDNA2_HIP_LIB_DIR}")
    target_link_libraries(test_smoke PRIVATE rdna2_llm_kernels rdna2_llm_smoke amdhip64)

    # On Windows the system directory may contain a different amdhip64 DLL that
    # cannot see gfx1031; place the ROCm runtime beside the test executables so
    # the loader resolves it before System32. The main library also loads the
    # ROCm runtime explicitly by path (RDNA2_HIP_DLL / ROCM_PATH / HIP_PATH).
    if(WIN32)
        if(EXISTS "${RDNA2_ROCM_ROOT}/bin/amdhip64_7.dll")
            configure_file("${RDNA2_ROCM_ROOT}/bin/amdhip64_7.dll" "${CMAKE_CURRENT_BINARY_DIR}/amdhip64_7.dll" COPYONLY)
        endif()
    endif()

    add_test(NAME abi_c COMMAND test_abi_c)
    add_test(NAME abi_cpp COMMAND test_abi_cpp)
    add_test(NAME smoke_vector_add COMMAND test_smoke)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME standalone_dependency_check
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_standalone_dependency.py" "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()
