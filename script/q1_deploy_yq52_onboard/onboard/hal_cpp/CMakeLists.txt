cmake_minimum_required(VERSION 3.16)
project(yq52_hal_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(aimdk_msgs REQUIRED)

add_library(yq52_hal_cpp SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../code/yq52_hal_cpp.cpp)
target_compile_options(yq52_hal_cpp PRIVATE -O3 -Wall -Wextra -Werror)
ament_target_dependencies(yq52_hal_cpp rclcpp sensor_msgs aimdk_msgs)
