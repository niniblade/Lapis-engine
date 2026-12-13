cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

project(lapis_core VERSION 0.1.0 LANGUAGES C CXX)

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Third-party dependencies (vendored, pinned)
# ---------------------------------------------------------------------------
set(LAPIS_CHESS_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/chess-library")
set(LAPIS_FATHOM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/fathom")

if(NOT EXISTS "${LAPIS_CHESS_LIB_DIR}/chess.hpp")
    message(FATAL_ERROR "Missing vendored Disservin/chess-library at ${LAPIS_CHESS_LIB_DIR}/chess.hpp")
endif()
if(NOT EXISTS "${LAPIS_FATHOM_DIR}/tbprobe.c")
    message(FATAL_ERROR "Missing vendored Fathom at ${LAPIS_FATHOM_DIR}/tbprobe.c")
endif()

# Compile Fathom via the single-TU C wrapper (tb_lapis.c) with
# -fno-strict-aliasing so upstream pointer casts in tbprobe.c remain safe at -O3,
# and keep upstream warning suppressions isolated from our C++20 targets.
add_library(lapis_fathom OBJECT
    "${LAPIS_FATHOM_DIR}/tb_lapis.c"
)
set_target_properties(lapis_fathom PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(lapis_fathom PRIVATE
    "${LAPIS_FATHOM_DIR}"
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(lapis_fathom PRIVATE
        $<$<NOT:$<CONFIG:Debug>>:-O3>
        -fno-strict-aliasing
        -Wall
        -Wextra
        -Wno-sign-compare
        -Wno-unused-but-set-variable
        -Wno-unused-variable
        -Wno-unused-function
    )
endif()

# ---------------------------------------------------------------------------
# lapis_core static library (C++20, Linux x86_64 + Android NDK arm64-v8a)
# ---------------------------------------------------------------------------
add_library(lapis_core STATIC
    src/encoder.cpp
    src/syzygy.cpp
    $<TARGET_OBJECTS:lapis_fathom>
)

target_compile_features(lapis_core PUBLIC cxx_std_20)
set_target_properties(lapis_core PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(lapis_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SYSTEM PUBLIC
        "${LAPIS_CHESS_LIB_DIR}"
    PRIVATE
        "${LAPIS_FATHOM_DIR}"
)

target_link_libraries(lapis_core
    PUBLIC
        Threads::Threads
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(lapis_core PRIVATE
        $<$<NOT:$<CONFIG:Debug>>:-O3>
        -Wall
        -Wextra
        -Werror=return-type
    )
endif()

# ---------------------------------------------------------------------------
# Unit & parity tests (disabled by default during Android cross-compilation)
# ---------------------------------------------------------------------------
if(ANDROID)
    set(_lapis_tests_default OFF)
else()
    set(_lapis_tests_default ON)
endif()
option(LAPIS_BUILD_TESTS "Build lapis_core verification executables" ${_lapis_tests_default})

if(LAPIS_BUILD_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        get_filename_component(LAPIS_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
        set(LAPIS_DEFAULT_PARITY_FIXTURE "${LAPIS_REPO_ROOT}/mobile/fixtures/parity_100.bin")
        set(LAPIS_DEFAULT_SYZYGY_DIR "${LAPIS_REPO_ROOT}/assets/syzygy")

        add_executable(test_parity
            tests/test_parity.cpp
        )
        target_link_libraries(test_parity PRIVATE lapis_core)
        set_target_properties(test_parity PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        target_compile_definitions(test_parity PRIVATE
            LAPIS_DEFAULT_PARITY_FIXTURE="${LAPIS_DEFAULT_PARITY_FIXTURE}"
            LAPIS_DEFAULT_SYZYGY_DIR="${LAPIS_DEFAULT_SYZYGY_DIR}"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(test_parity PRIVATE
                $<$<NOT:$<CONFIG:Debug>>:-O3>
                -Wall
                -Wextra
            )
        endif()
        add_test(NAME test_parity COMMAND test_parity)

        add_executable(test_syzygy
            tests/test_syzygy.cpp
        )
        target_link_libraries(test_syzygy PRIVATE lapis_core)
        set_target_properties(test_syzygy PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        target_compile_definitions(test_syzygy PRIVATE
            LAPIS_DEFAULT_PARITY_FIXTURE="${LAPIS_DEFAULT_PARITY_FIXTURE}"
            LAPIS_DEFAULT_SYZYGY_DIR="${LAPIS_DEFAULT_SYZYGY_DIR}"
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(test_syzygy PRIVATE
                $<$<NOT:$<CONFIG:Debug>>:-O3>
                -Wall
                -Wextra
            )
        endif()
        add_test(NAME test_syzygy COMMAND test_syzygy)
    endif()
endif()

# --- Phase 2 (Run 2): Neural Evaluator, Batched PUCT MCTS, and UCI CLI ---
option(LAPIS_ENABLE_EXECUTORCH "Link ExecuTorch C++ runtime into lapis_core" OFF)

target_sources(lapis_core PRIVATE
    src/nn_executorch.cpp
    src/mcts.cpp
)

if(LAPIS_ENABLE_EXECUTORCH)
    find_package(executorch CONFIG REQUIRED)
    target_compile_definitions(lapis_core PUBLIC LAPIS_ENABLE_EXECUTORCH=1)
    target_link_libraries(lapis_core PUBLIC executorch extension_module_static extension_tensor)
endif()

add_executable(lapis_uci_cli src/uci_cli.cpp)
target_link_libraries(lapis_uci_cli PRIVATE lapis_core)

if(BUILD_TESTING)
    add_executable(test_mcts tests/test_mcts.cpp)
    target_link_libraries(test_mcts PRIVATE lapis_core)
    add_test(NAME test_mcts COMMAND test_mcts WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)

    if(LAPIS_ENABLE_EXECUTORCH)
        add_executable(test_nn_parity tests/test_nn_parity.cpp)
        target_link_libraries(test_nn_parity PRIVATE lapis_core)
        add_test(NAME test_nn_parity COMMAND test_nn_parity WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
    endif()
endif()
