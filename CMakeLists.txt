cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

# Enable C++ and CUDA
project(NBodySimulator LANGUAGES CXX CUDA)

# Enforce modern standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target the Nvidia RTX 4060
set(CMAKE_CUDA_ARCHITECTURES 89)

# Locate dependencies
find_package(OpenGL REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Fetch GLFW from source
include(FetchContent)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)
FetchContent_MakeAvailable(glfw)

# Define Source Files
set(SOURCES
    src/main.cpp
    src/glad.c
    src/Physics/PhysicsEngine.cu
    src/Shader.cpp
    src/Camera.cpp
    src/Renderer.cpp
    src/ParticleGenerator.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

# Force MSVC to use the modern standard-conforming preprocessor
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE 
        "$<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>" 
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
    )
endif()

# Enable extended lambdas for Thrust device algorithms
target_compile_options(${PROJECT_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")

# Safe CUDA math flags: FMA is more precise (single rounding), FTZ is safe with SOFTENING >= 3.0
# NOTE: Do NOT use --use-fast-math — it breaks Velocity Verlet symplecticity (see analysis.md)
target_compile_options(${PROJECT_NAME} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=true>"
)

target_include_directories(${PROJECT_NAME} PRIVATE include)

target_link_libraries(${PROJECT_NAME} PRIVATE
    glfw
    OpenGL::GL
    CUDA::cudart
)

# Copy shaders directory to the target binary directory
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/shaders $<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders
)