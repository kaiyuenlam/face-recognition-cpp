cmake_minimum_required(VERSION 3.16)

project(face_recognition
    DESCRIPTION "Real-time face recognition with OpenCV (YuNet + SFace)"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV 4.5 REQUIRED)

add_executable(face_recognition
    src/main.cpp
    src/face_engine.cpp
    src/gallery.cpp
)

target_compile_options(face_recognition PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(face_recognition PRIVATE ${OpenCV_LIBS})
