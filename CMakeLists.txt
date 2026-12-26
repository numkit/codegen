cmake_minimum_required(VERSION 3.21)
project(numkit_codegen VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    add_compile_options(/MP /bigobj)
else()
    add_compile_options(-Wall -Wextra -fPIC)
endif()

option(NUMKIT_WITH_SIMD       "Enable Highway SIMD acceleration" ON)
option(NUMKIT_BUILD_CLI       "Build numkit_codegen command-line executable" ON)
option(NUMKIT_BUILD_TESTS     "Build GoogleTest suite for numkit_codegen" ON)
option(NUMKIT_BUILD_BENCHMARKS "Build Google Benchmark suite for numkit_codegen" OFF)

include(FetchContent)

# ── Dependency: numkit (and transitive value / sys / math) ───────────────
if(NOT TARGET numkit)
    if(NOT TARGET numkit_value)
        find_package(numkitSdk QUIET CONFIG)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/CMakeLists.txt")
        message(STATUS "Using local numkit/engine from ${CMAKE_CURRENT_SOURCE_DIR}/../engine")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../engine" _deps/engine)
    else()
        FetchContent_Declare(
            numkit
            GIT_REPOSITORY https://github.com/numkit/engine.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit)
    endif()
    if(TARGET numkit_engine AND NOT TARGET numkit)
        add_library(numkit ALIAS numkit_engine)
    endif()
endif()

# ── AOT Compiler Configuration ───────────────────────────────────────────
set(NUMKIT_CODEGEN_AOT_AVAILABLE 0)
set(NUMKIT_CODEGEN_AOT_IS_MSVC 0)
set(NUMKIT_CODEGEN_ABI_MSVC 0)
if(MSVC)
    set(NUMKIT_CODEGEN_ABI_MSVC 1)
endif()
set(NUMKIT_CODEGEN_AOT_VCVARS "")
set(NUMKIT_CODEGEN_AOT_CXX "${CMAKE_CXX_COMPILER}")
if(MSVC AND CMAKE_GENERATOR_INSTANCE)
    set(_numkit_vcvars "${CMAKE_GENERATOR_INSTANCE}/VC/Auxiliary/Build/vcvars64.bat")
    if(EXISTS "${_numkit_vcvars}")
        set(NUMKIT_CODEGEN_AOT_AVAILABLE 1)
        set(NUMKIT_CODEGEN_AOT_IS_MSVC 1)
        set(NUMKIT_CODEGEN_AOT_VCVARS "${_numkit_vcvars}")
    endif()
elseif(NOT MSVC AND CMAKE_CXX_COMPILER)
    set(NUMKIT_CODEGEN_AOT_AVAILABLE 1)
endif()
get_filename_component(NUMKIT_CODEGEN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" ABSOLUTE)
get_filename_component(NUMKIT_BUNDLE_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(NUMKIT_CODEGEN_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}" ABSOLUTE)
set(NUMKIT_CODEGEN_PREBUILT_DIR "")
set(NUMKIT_KEEL_INCLUDE_DIR "")
if(TARGET keel)
    get_target_property(_keel_src_dir keel SOURCE_DIR)
    if(_keel_src_dir AND EXISTS "${_keel_src_dir}/include/keel/core.h")
        get_filename_component(NUMKIT_KEEL_INCLUDE_DIR "${_keel_src_dir}/include" ABSOLUTE)
    endif()
endif()
if(NOT NUMKIT_KEEL_INCLUDE_DIR)
    foreach(_keel_cand
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/keel/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/keel/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/include"
    )
        if(EXISTS "${_keel_cand}/keel/core.h")
            get_filename_component(NUMKIT_KEEL_INCLUDE_DIR "${_keel_cand}" ABSOLUTE)
            break()
        endif()
    endforeach()
endif()
set(NUMKIT_KEEL_VMATH_INCLUDE_DIR "")
if(TARGET keel_vmath)
    get_target_property(_keel_vmath_src_dir keel_vmath SOURCE_DIR)
    if(_keel_vmath_src_dir AND EXISTS "${_keel_vmath_src_dir}/include/keel/vmath.h")
        get_filename_component(NUMKIT_KEEL_VMATH_INCLUDE_DIR "${_keel_vmath_src_dir}/include" ABSOLUTE)
    endif()
endif()
if(NOT NUMKIT_KEEL_VMATH_INCLUDE_DIR)
    foreach(_keel_vmath_cand
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/vmath/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/vmath/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/vmath/include"
    )
        if(EXISTS "${_keel_vmath_cand}/keel/vmath.h")
            get_filename_component(NUMKIT_KEEL_VMATH_INCLUDE_DIR "${_keel_vmath_cand}" ABSOLUTE)
            break()
        endif()
    endforeach()
endif()
set(NUMKIT_KEEL_LINALG_INCLUDE_DIR "")
if(TARGET keel_linalg)
    get_target_property(_keel_linalg_src_dir keel_linalg SOURCE_DIR)
    if(_keel_linalg_src_dir AND EXISTS "${_keel_linalg_src_dir}/include/keel/linalg/blas3.h")
        get_filename_component(NUMKIT_KEEL_LINALG_INCLUDE_DIR "${_keel_linalg_src_dir}/include" ABSOLUTE)
    endif()
endif()
if(NOT NUMKIT_KEEL_LINALG_INCLUDE_DIR)
    foreach(_keel_linalg_cand
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/linalg/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/linalg/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/include"
    )
    if(EXISTS "${_keel_linalg_cand}/keel/linalg/blas3.h")
        get_filename_component(NUMKIT_KEEL_LINALG_INCLUDE_DIR "${_keel_linalg_cand}" ABSOLUTE)
        break()
    endif()
endforeach()
endif()
function(_nk_find_dep_inc out_var target_name sub_path header_rel)
    set(_found "")
    if(TARGET ${target_name})
        get_target_property(_sd ${target_name} SOURCE_DIR)
        if(_sd AND EXISTS "${_sd}/include/${header_rel}")
            get_filename_component(_found "${_sd}/include" ABSOLUTE)
        endif()
    endif()
    if(NOT _found)
        foreach(_cand
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../../${sub_path}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../${sub_path}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../${sub_path}/include"
        )
            if(EXISTS "${_cand}/${header_rel}")
                get_filename_component(_found "${_cand}" ABSOLUTE)
                break()
            endif()
        endforeach()
    endif()
    set(${out_var} "${_found}" PARENT_SCOPE)
endfunction()
_nk_find_dep_inc(NUMKIT_KEEL_JSON_INCLUDE_DIR   keel_json   "keelcpp/json"   "keel/json.h")
_nk_find_dep_inc(NUMKIT_KEEL_FFT_INCLUDE_DIR    keel_fft    "keelcpp/fft"    "keel/fft.h")
_nk_find_dep_inc(NUMKIT_KEEL_RANDOM_INCLUDE_DIR keel_random "keelcpp/random" "keel/random.h")
_nk_find_dep_inc(NUMKIT_STEM_SIGNAL_INCLUDE_DIR stem_signal "stemcpp/signal" "stem/signal.h")
get_filename_component(NUMKIT_ENGINE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../engine/include" ABSOLUTE)
get_filename_component(NUMKIT_BUNDLE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include" ABSOLUTE)
set(NUMKIT_CODEGEN_LINK_CURL 0)
if(TARGET keel_http)
    get_target_property(_keel_http_defs keel_http COMPILE_DEFINITIONS)
    if(_keel_http_defs AND "KEEL_HTTP_HAS_CURL=1" IN_LIST _keel_http_defs)
        set(NUMKIT_CODEGEN_LINK_CURL 1)
    endif()
endif()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/aot_config.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/generated/numkit/codegen/aot_config.hpp
    @ONLY
)

# ── Library: numkit_codegen_core ─────────────────────────────────────────
file(GLOB_RECURSE NUMKIT_CODEGEN_SOURCES CONFIGURE_DEPENDS
    "src/*.cpp"
)

add_library(numkit_codegen_core STATIC ${NUMKIT_CODEGEN_SOURCES})
add_library(numkit::codegen ALIAS numkit_codegen_core)

target_include_directories(numkit_codegen_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<$<BOOL:${NUMKIT_KEEL_VMATH_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_KEEL_VMATH_INCLUDE_DIR}>>
        $<$<BOOL:${NUMKIT_KEEL_LINALG_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_KEEL_LINALG_INCLUDE_DIR}>>
        $<$<BOOL:${NUMKIT_KEEL_JSON_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_KEEL_JSON_INCLUDE_DIR}>>
        $<$<BOOL:${NUMKIT_KEEL_FFT_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_KEEL_FFT_INCLUDE_DIR}>>
        $<$<BOOL:${NUMKIT_KEEL_RANDOM_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_KEEL_RANDOM_INCLUDE_DIR}>>
        $<$<BOOL:${NUMKIT_STEM_SIGNAL_INCLUDE_DIR}>:$<BUILD_INTERFACE:${NUMKIT_STEM_SIGNAL_INCLUDE_DIR}>>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
)

if(NOT TARGET keel::crypto)
    find_package(keel_crypto QUIET CONFIG)
    if(TARGET keel::keel_crypto AND NOT TARGET keel::crypto)
        add_library(keel::crypto ALIAS keel::keel_crypto)
    endif()
endif()
if(NOT TARGET keel::crypto)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_CRYPTO)
        foreach(_kc_cand
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/crypto"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/crypto"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/crypto"
        )
            if(EXISTS "${_kc_cand}/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_KEEL_CRYPTO "${_kc_cand}" CACHE PATH "")
                break()
            endif()
        endforeach()
    endif()
    set(KEEL_CRYPTO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel_crypto
        GIT_REPOSITORY https://github.com/keelcpp/crypto.git
        GIT_TAG        71440c13e50e0bb06518abda8192e1d79ec0ecbd
    )
    FetchContent_MakeAvailable(keel_crypto)
endif()

target_link_libraries(numkit_codegen_core
    PUBLIC
        numkit
        $<$<TARGET_EXISTS:keel_vmath>:keel_vmath>
        $<$<TARGET_EXISTS:keel_linalg>:keel_linalg>
        $<$<TARGET_EXISTS:keel_json>:keel_json>
        $<$<TARGET_EXISTS:keel_fft>:keel_fft>
        $<$<TARGET_EXISTS:keel_random>:keel_random>
        $<$<TARGET_EXISTS:stem_signal>:stem_signal>
    PRIVATE
        keel::crypto
)

if(COMMAND keel_enforce_guidelines)
    keel_enforce_guidelines(numkit_codegen_core BAN_STL ON BAN_RAW_INTS ALL BAN_RAW_FLOATS ALL)
endif()

# ── Executable: numkit_codegen CLI ───────────────────────────────────────
if(NUMKIT_BUILD_CLI AND NOT EMSCRIPTEN)
    add_executable(numkit_codegen apps/numkit_codegen/main.cpp)
    set_target_properties(numkit_codegen PROPERTIES
        ARCHIVE_OUTPUT_NAME numkit_codegen_cli
    )
    target_link_libraries(numkit_codegen PRIVATE numkit_codegen_core)
    if(COMMAND keel_enforce_guidelines)
        keel_enforce_guidelines(numkit_codegen BAN_STL ON BAN_RAW_INTS ALL BAN_RAW_FLOATS ALL)
    endif()
endif()

# ── GoogleTest Suite ─────────────────────────────────────────────────────
if(NUMKIT_BUILD_TESTS AND NOT EMSCRIPTEN)
    enable_testing()

    if(NOT TARGET GTest::gtest_main)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    set(NUMKIT_CODEGEN_TEST_SOURCES
        tests/type_lattice_test.cpp
        tests/transfer_test.cpp
        tests/transfer_diff_test.cpp
        tests/inference_test.cpp
        tests/indexing_test.cpp
        tests/aot_test.cpp
        tests/monomorphize_test.cpp
        tests/classinfo_test.cpp
        tests/driver_test.cpp
        tests/tiered_test.cpp
        tests/wave_c1_foundation_test.cpp
        tests/wave_c2_ir_test.cpp
        tests/wave_c3_emitter_test.cpp
        tests/wave_c4_differential_e2e_test.cpp
        tests/wave_c5_polish_test.cpp
        tests/nk_aot_e2e_test.cpp
        tests/nk_aot_zero_alloc_test.cpp
        tests/nk_aot_task_ffi_test.cpp
    )

    add_executable(numkit_codegen_test ${NUMKIT_CODEGEN_TEST_SOURCES})
    if(TARGET nk_ffi_testlib)
        add_dependencies(numkit_codegen_test nk_ffi_testlib)
        target_compile_definitions(numkit_codegen_test PRIVATE
            NK_FFI_TESTLIB_PATH="$<TARGET_FILE:nk_ffi_testlib>"
        )
    endif()
    target_include_directories(numkit_codegen_test PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    target_link_libraries(numkit_codegen_test PRIVATE
        numkit_codegen_core
        numkit
        GTest::gtest_main
    )
    if(TARGET numkit_stage_plugins)
        add_dependencies(numkit_codegen_test numkit_stage_plugins)
    endif()
    add_test(NAME numkit_codegen_test COMMAND numkit_codegen_test)
endif()

# ── Google Benchmark Suite ───────────────────────────────────────────────
if(NUMKIT_BUILD_BENCHMARKS AND NOT EMSCRIPTEN)
    if(NOT TARGET benchmark::benchmark)
        find_package(benchmark QUIET CONFIG)
    endif()
    if(NOT TARGET benchmark::benchmark)
        set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
        set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            benchmark
            GIT_REPOSITORY https://github.com/google/benchmark.git
            GIT_TAG v1.8.4
        )
        FetchContent_MakeAvailable(benchmark)
    endif()
    add_executable(numkit_biquad_codegen_bench benchmarks/biquad_codegen_bench.cpp)
    target_link_libraries(numkit_biquad_codegen_bench PRIVATE
        numkit_codegen_core
        numkit
        benchmark::benchmark_main
    )
    if(COMMAND keel_enforce_guidelines)
        keel_enforce_guidelines(numkit_biquad_codegen_bench BAN_STL ON BAN_RAW_INTS ALL BAN_RAW_FLOATS ALL)
    endif()
endif()

# ── Standalone Install Rules ─────────────────────────────────────────────
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    include(GNUInstallDirs)
    install(TARGETS numkit_codegen_core
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    if(TARGET numkit_codegen)
        install(TARGETS numkit_codegen
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
    endif()
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
endif()
