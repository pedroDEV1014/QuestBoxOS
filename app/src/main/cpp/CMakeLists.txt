cmake_minimum_required(VERSION 3.22.1)

project(questboxos_native LANGUAGES CXX)

add_library(
    questboxos_native
    SHARED
    native-lib.cpp
    one_euro_filter.h
    kalman_filter.h
    hand_tracker_native.h
)

find_library(log-lib log)
find_library(android-lib android)

target_compile_definitions(questboxos_native PRIVATE QUESTBOXOS_NATIVE=1)

target_compile_options(questboxos_native PRIVATE -Wall -Wextra -O3 -ffast-math)

target_link_libraries(
    questboxos_native
    ${log-lib}
    ${android-lib}
    m
)
