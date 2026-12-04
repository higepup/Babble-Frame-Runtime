# Host (x86_64 / any Linux) build of the parts of the runtime that do not need the Steam Frame:
# the remap engine, the OSC router and monitor, the web UI, and a simulator that feeds them fake tracking data.
#
#   docker build -t babble-host host
#   host/build.sh            (builds and runs the tests in Docker)
#   host/run_sim.sh          (runs the simulator; open http://localhost:8099/)
cmake_minimum_required(VERSION 3.24)
project(babble_host CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(RT ${ROOT}/runtime)
set(THIRD_PARTY ${ROOT}/third_party)
set(BABBLE_GENERATED_DIR ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${BABBLE_GENERATED_DIR})

# The same generated defaults.json as the device build (dev profile).
include(${ROOT}/cmake/babble_profile.cmake)
babble_profile_generate(${ROOT} ${BABBLE_GENERATED_DIR})
file(READ ${BABBLE_GENERATED_DIR}/defaults.json BABBLE_DEFAULTS_JSON)
configure_file(${RT}/src/core/defaults_json.h.in ${BABBLE_GENERATED_DIR}/defaults_json.h @ONLY)

# The web UI's static files are embedded into the binary.
include(${RT}/cmake/embed_web.cmake)
babble_embed_web(${RT}/web ${BABBLE_GENERATED_DIR}/web_assets.cpp)

add_library(babble_host_core STATIC
    ${RT}/src/core/config.cpp
    ${RT}/src/core/log.cpp
    ${RT}/src/core/metrics.cpp
    ${RT}/src/core/paths.cpp
    ${RT}/src/core/threading.cpp
    ${RT}/src/state/expression_state.cpp
    ${RT}/src/sink/osc.cpp
    ${RT}/src/sink/osc_sink.cpp
    ${RT}/src/model/postprocess/one_euro.cpp
    ${RT}/src/model/model_spec.cpp
    ${RT}/src/model/onnx_runner.cpp
    ${RT}/src/model/image_ops.cpp
    ${RT}/src/platform/process.cpp
    ${RT}/src/train/trainer.cpp
    ${RT}/src/train/eye_calib.cpp
)
# ONNX Runtime headers (the folder next to the repository, as on the device); the x86 library is optional, and the
# ONNX tests skip without it.
set(BABBLE_ONNXRUNTIME_DIR "${ROOT}/../onnxruntime-1.32.0" CACHE PATH "ONNX Runtime folder with include/ and lib/")
if(EXISTS "${BABBLE_ONNXRUNTIME_DIR}/include/onnxruntime_c_api.h")
    target_include_directories(babble_host_core SYSTEM PRIVATE ${BABBLE_ONNXRUNTIME_DIR}/include)
endif()
# The new modules add their sources here (each list file is optional while the module is being written).
foreach(mod remap osc_router web)
    file(GLOB mod_src CONFIGURE_DEPENDS ${RT}/src/${mod}/*.cpp)
    target_sources(babble_host_core PRIVATE ${mod_src})
endforeach()
target_sources(babble_host_core PRIVATE ${BABBLE_GENERATED_DIR}/web_assets.cpp)
# Temporary stand-ins for modules that are not merged yet (removed at integration).
file(GLOB stub_src CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/stubs/*.cpp)
target_sources(babble_host_core PRIVATE ${stub_src})
target_compile_definitions(babble_host_core PUBLIC BABBLE_FRUNK_MOUTH=1 BABBLE_DEV_FEATURES=1 BABBLE_HOST=1)
target_include_directories(babble_host_core
    PUBLIC ${RT}/src ${BABBLE_GENERATED_DIR}
    SYSTEM PUBLIC ${THIRD_PARTY}/nlohmann_json/single_include ${THIRD_PARTY}/stb)
target_compile_options(babble_host_core PUBLIC -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(babble_host_core PUBLIC pthread ${CMAKE_DL_LIBS})

add_executable(babble_sim ${CMAKE_CURRENT_SOURCE_DIR}/sim/babble_sim.cpp)
target_link_libraries(babble_sim PRIVATE babble_host_core)

enable_testing()
file(GLOB host_tests CONFIGURE_DEPENDS ${RT}/tests/test_remap*.cpp ${RT}/tests/test_osc_router*.cpp
     ${RT}/tests/test_web*.cpp ${RT}/tests/test_model_spec.cpp ${RT}/tests/test_onnx_runner.cpp
     ${RT}/tests/test_trainer.cpp ${RT}/tests/test_eye_calib.cpp)
add_executable(babble_host_tests ${RT}/tests/main.cpp ${host_tests} ${RT}/tests/test_mailbox.cpp
               ${RT}/tests/test_rate_limiter.cpp)
target_include_directories(babble_host_tests PRIVATE SYSTEM ${THIRD_PARTY}/doctest)
target_link_libraries(babble_host_tests PRIVATE babble_host_core)
add_test(NAME babble_host_tests COMMAND babble_host_tests)
