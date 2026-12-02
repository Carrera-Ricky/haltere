cmake_minimum_required(VERSION 3.20)
project(DroneLearning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(drone_headless
    src/DroneSimulator.cpp
    src/DroneRecorder.cpp
    src/DroneSensorModel.cpp
    src/DroneInputAdapter.cpp
    src/main_headless.cpp
)

target_include_directories(drone_headless PRIVATE include)

add_executable(controller_test
    src/DroneInputAdapter.cpp
    src/XInputController.cpp
    src/main_controller_test.cpp
)

target_include_directories(controller_test PRIVATE include)
target_link_libraries(controller_test PRIVATE xinput)
