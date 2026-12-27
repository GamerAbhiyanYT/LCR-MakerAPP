cmake_minimum_required(VERSION 3.22.1)
project(lrc_whisper)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(FetchContent)
# arm64: build one CPU engine per instruction-set level (baseline, dotprod, fp16, i8mm...) and let
# ggml load the best one the phone supports. Baseline-only builds are much slower on newer chips.
if(ANDROID_ABI STREQUAL "arm64-v8a")
  set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
  set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
endif()
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
FetchContent_Declare(whisper_cpp
  GIT_REPOSITORY https://github.com/ggml-org/whisper.cpp.git
  GIT_TAG v1.9.6
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(whisper_cpp)
# whisper.cpp redirects its libraries to its own bin/ folder, but Gradle only packages the ones
# in the directory it passed in, including the CPU variants that nothing links against.
if(GGML_BACKEND_DL AND CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  foreach(lib whisper ggml ggml-base ${GGML_AVAILABLE_BACKENDS})
    set_target_properties(${lib} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
  endforeach()
endif()
add_library(lrc_whisper SHARED offline_whisper.cpp)
find_library(log-lib log)
target_link_libraries(lrc_whisper PRIVATE whisper ggml ${log-lib})
