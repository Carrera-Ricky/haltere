cmake_minimum_required(VERSION 3.20)
project(DroneLearning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    SDL2
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG release-2.30.9
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(SDL2)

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
    src/SDLController.cpp
    src/main_controller_test.cpp
)

target_include_directories(controller_test PRIVATE include)
target_link_libraries(controller_test PRIVATE SDL2::SDL2-static)
