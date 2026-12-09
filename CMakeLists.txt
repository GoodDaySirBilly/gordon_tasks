cmake_minimum_required(VERSION 3.20)
project(gordon_tasks LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_executable(float_task src/float_task.c)
target_link_libraries(float_task PRIVATE m)

add_executable(msb_task src/msb_task.c src/my_msb.c)

add_executable(mtx_task src/mtx.c src/mtx_main.c)
target_link_libraries(mtx_task PRIVATE m)

target_compile_options(mtx_task PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
)