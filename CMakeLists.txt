cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
endif()
if(WIN32 AND NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
endif()
if(WIN32)
    set(CMAKE_CXX_FLAGS_INIT "/utf-8")
endif()
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
project(uma_ai_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

option(UMA_ENABLE_ONNXRUNTIME "Enable ONNX Runtime C++ backend" OFF)
option(UMA_ENABLE_CUDA "Enable ONNX Runtime CUDA EP" OFF)

add_library(uma_core STATIC
    src/core/database.cpp
    src/core/support_card_effect.cpp
    src/core/core_rules.cpp
    src/core/calibrator.cpp
    src/scenarios/ura/ura_scenario.cpp
    src/scenarios/uaf/uaf_scenario.cpp
    src/scenarios/larc/larc_scenario.cpp
    src/nn/uaf_features.cpp
    src/nn/larc_features.cpp
    src/nn/onnx_evaluator.cpp
    src/nn/selfplay.cpp
    src/server/http_server.cpp
)

target_include_directories(uma_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_link_libraries(uma_core PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(uma_core PUBLIC ws2_32 dxgi)
endif()

if(UMA_ENABLE_ONNXRUNTIME)
    if(NOT DEFINED ONNXRUNTIME_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
        set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
    endif()
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include"
    )
    find_library(ORT_LIBRARY onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib"
    )
    if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
        target_compile_definitions(uma_core PUBLIC UMA_ENABLE_ONNXRUNTIME)
        target_include_directories(uma_core PUBLIC ${ORT_INCLUDE_DIR})
        target_link_libraries(uma_core PUBLIC ${ORT_LIBRARY})
        if(EXISTS "${ORT_INCLUDE_DIR}/dml_provider_factory.h")
            target_compile_definitions(uma_core PUBLIC UMA_ORT_HAS_DIRECTML)
        endif()
        get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
        if(UMA_ENABLE_CUDA OR EXISTS "${ORT_LIB_DIR}/onnxruntime_providers_cuda.dll" OR EXISTS "${ORT_LIB_DIR}/libonnxruntime_providers_cuda.so")
            target_compile_definitions(uma_core PUBLIC UMA_ORT_HAS_CUDA)
        endif()
        if(WIN32)
            file(GLOB ORT_RUNTIME_DLLS "${ORT_LIB_DIR}/onnxruntime*.dll")
        endif()
    else()
        message(WARNING "UMA_ENABLE_ONNXRUNTIME is ON, but ONNX Runtime headers/lib were not found; building pure MCTS fallback.")
    endif()
endif()

if(MSVC)
    target_compile_options(uma_core PUBLIC
        /utf-8
        /W4
        /DNOMINMAX
        /D_CRT_SECURE_NO_WARNINGS
        $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:/O2>
    )
else()
    target_compile_options(uma_core PUBLIC
        -Wall
        -Wextra
        $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-O3>
    )
endif()

add_executable(uma_engine src/main.cpp)
target_link_libraries(uma_engine PRIVATE uma_core)

enable_testing()
add_executable(uma_tests tests/test_core_formulas.cpp)
target_link_libraries(uma_tests PRIVATE uma_core)
add_test(NAME uma_core_tests COMMAND uma_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(WIN32 AND ORT_RUNTIME_DLLS)
    foreach(_uma_target uma_engine uma_tests)
        add_custom_command(TARGET ${_uma_target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${_uma_target}>"
            COMMENT "Copying ONNX Runtime DLLs for ${_uma_target}"
        )
    endforeach()
endif()
