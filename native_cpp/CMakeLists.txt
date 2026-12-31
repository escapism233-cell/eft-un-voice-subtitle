cmake_minimum_required(VERSION 3.20)
project(eft_voice_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(
        /O2
        /MD
        /utf-8
        /fp:precise
        /GS
        /guard:cf
        /W3
        /EHsc
        /DUNICODE
        /D_UNICODE
        /DNOMINMAX
        /DWIN32_LEAN_AND_MEAN
    )
    add_link_options(
        /DYNAMICBASE
        /HIGHENTROPYVA
        /NXCOMPAT
        /INCREMENTAL:NO
        /OPT:REF
        /OPT:ICF
        /GUARD:CF
    )
endif()

set(ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include")

add_library(eft_voice_core STATIC
    src/audio_features.cpp
    src/json_lite.cpp
    src/labels_store.cpp
    src/onnx_engine.cpp
    src/trigger_guard.cpp
    src/wasapi_loopback.cpp
    src/web_server.cpp
    src/wav_reader.cpp
    src/config.cpp
)
target_include_directories(eft_voice_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ORT_INCLUDE_DIR}"
)
target_link_libraries(eft_voice_core PUBLIC
    ole32
    mmdevapi
    avrt
    propsys
    bcrypt
    ws2_32
    iphlpapi
    shlwapi
)

add_executable(eft_voice_overlay WIN32
    src/ui_app.cpp
    src/main.cpp
    resources/app.rc
)
target_link_libraries(eft_voice_overlay PRIVATE
    eft_voice_core
    gdiplus
    dwmapi
    user32
    gdi32
    comctl32
    shell32
)
set_target_properties(eft_voice_overlay PROPERTIES
    LINK_FLAGS "/MANIFEST:EMBED /MANIFESTINPUT:\"${CMAKE_CURRENT_SOURCE_DIR}/resources/app.manifest\""
)

add_executable(eft_voice_verify
    src/verify_cli.cpp
)
target_link_libraries(eft_voice_verify PRIVATE
    eft_voice_core
)
