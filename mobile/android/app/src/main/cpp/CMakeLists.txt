cmake_minimum_required(VERSION 3.22.1)
project(lapis_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Reuse the verified C++20 core engine without duplicating source files
add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../lapis-core
    ${CMAKE_CURRENT_BINARY_DIR}/lapis_core_build
)

add_library(lapis_jni SHARED
    lapis_jni.cpp
)

target_link_libraries(lapis_jni PRIVATE
    lapis_core
    android
    log
)

# Android 15+ 16 KB page-size alignment compliance
target_link_options(lapis_jni PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)
