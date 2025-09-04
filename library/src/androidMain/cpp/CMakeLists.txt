cmake_minimum_required(VERSION 3.22.1)
project(inferkt-android)

# Configure the llama.cpp submodule build
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

# Add the llama.cpp submodule
add_subdirectory(../../native/llama.cpp ../../native/llama.cpp/build)

# Build the Inferkt JNI wrapper library
add_library(
        inferkt-android
        SHARED
        infer-android.cpp
)

# Tell our wrapper where to find the llama.cpp headers
target_include_directories(inferkt-android
    PUBLIC
        ../../native/llama.cpp/include
)

# Link everything together
target_link_libraries(inferkt-android
        llama
        log
        android
        )