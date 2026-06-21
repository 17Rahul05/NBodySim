#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <ctime>
#include "kernel.cuh"
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#ifdef _WIN32
#include <windows.h>
extern "C" {
    __declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
}
#endif

// Camera State
// ==================================

glm::vec3 cameraPos     = glm::vec3(0.0f, 150.0f, 250.0f);
glm::vec3 cameraFront   = glm::vec3(0.0f, -0.5f, -1.0f);
glm::vec3 cameraUp      = glm::vec3(0.0f, 1.0f, 0.0f);

float cameraSpeed = 100.0f;

// ==================================

// Vertex and Fragment Shader Sources
// ==================================

const char* vertexShaderSource = R"(
    #version 330 core
    layout (location = 0) in vec4 particleData;

    uniform mat4 view;
    uniform mat4 projection;
    out float v_mass;

    void main() {
        vec4 actualPosition = vec4(particleData.xyz, 1.0);
        v_mass = particleData.w;

        gl_Position = projection * view * actualPosition;

        // base size scaled by mass (logarithmic scaling)
        float baseSize = 3.0 + log(v_mass) * 3.0;

        // Divide by depth(w) for perspective scaling
        gl_PointSize = baseSize * (100.0 / gl_Position.w);
    }
)";

const char* fragmentShaderSource = R"(
    #version 330 core
    in float v_mass;
    out vec4 FragColor;

    void main() {
        vec2 circCoord = 2.0 * gl_PointCoord - 1.0;
        if (dot(circCoord, circCoord) > 1.0) {
            discard;
        }

        float alpha = 1.0 - length(circCoord);
        FragColor = vec4(0.0, 1.0, 1.0, alpha);
    }
)";

// Helper to compile shader
unsigned int compileShader(unsigned int type, const char* source) {
    unsigned int id = glCreateShader(type);
    glShaderSource(id, 1, &source, nullptr);
    glCompileShader(id);

    int result;
    glGetShaderiv(id, GL_COMPILE_STATUS, &result);
    if (result == GL_FALSE) {
        int length;
        glGetShaderiv(id, GL_INFO_LOG_LENGTH, &length);
        std::vector<char> message(length);
        glGetShaderInfoLog(id, length, &length, &message[0]);
        std::cerr << "Failed to compile shader!" << std::endl;
        std::cerr << &message[0] << std::endl;
        glDeleteShader(id);
        return 0;
    }
    return id;
}

// Helper to link the vertex and fragment shaders into a full program
unsigned int createShaderProgram(const char* vertexSrc, const char* fragmentSrc) {
    unsigned int program = glCreateProgram();
    unsigned int vs = compileShader(GL_VERTEX_SHADER, vertexSrc);
    unsigned int fs = compileShader(GL_FRAGMENT_SHADER, fragmentSrc);

    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glValidateProgram(program);

    // Clean up the individual shaders once linked
    glDeleteShader(vs);
    glDeleteShader(fs);

    return program;
}

// ==================================

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);
}

void processInput(GLFWwindow* window, float dt) {
    // Escape to Close
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    float velocity = cameraSpeed * dt;

    // WASD Movement
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += velocity * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= velocity * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * velocity;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * velocity;

    // EQ for vertical movement
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
        cameraPos += velocity * cameraUp;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
        cameraPos -= velocity * cameraUp;
}

int main() {
    std::cout << "=== N-Body Simulator ===\n" << std::endl;

    // Test GLFW/OpenGL Linking
    std::cout << "[OpenGL] Initializing GLFW..." << std::endl;
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW!" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(800, 600, "NBodySim", NULL, NULL);
    if (!window) {
        std::cerr << "Failed to create GLFW Window!" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);

    // Test GLAD Linking
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD!" << std::endl;
        return -1;
    }

    std::cout << "[OpenGL] Version: " << glGetString(GL_VERSION) << std::endl;
    // std::cout << "\nBuild Successful! Close the graphics window to exit." << std::endl;

    // GL STATES
    // ============================
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.05f, 0.05f, 0.05f, 1.0f);
    // ============================

    // Initial random positions (in the CPU)
    size_t bufferSize = NUM_PARTICLES * sizeof(float) * 4;
    float* initialPositions = new float[NUM_PARTICLES * 4];
    float* initialVelocities = new float[NUM_PARTICLES * 4];

    float G             = 0.5f;     // Must match in kernel.cu
    float blackHoleMass = 50000.0f;

    glm::vec3 upVector(0.0f, 1.0f, 0.0f);

    for (int i = 0; i < NUM_PARTICLES; i++) {
        if (i == 0) {
            // SuperMassive Black Hole (acts as anchor of the Universe)
            initialPositions[0] = 0.0f;
            initialPositions[1] = 0.0f;
            initialPositions[2] = 0.0f;
            initialPositions[3] = blackHoleMass;
            initialVelocities[0] = 0.0f;
            initialVelocities[1] = 0.0f;
            initialVelocities[2] = 0.0f;
            initialVelocities[3] = 0.0f;
        } else {
            // The Stars
            float x    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float y    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float z    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float mass = ((float)rand() / RAND_MAX) * 4.0f + 1.0f;
    
            y *= 0.1f; // flatten y axis to make the universe more like a galactic disk
    
            initialPositions[i * 4 + 0] = x;
            initialPositions[i * 4 + 1] = y;
            initialPositions[i * 4 + 2] = z;
            initialPositions[i * 4 + 3] = mass;
    
            glm::vec3 pos(x, y, z);
            glm::vec3 tangent(0.0f);
            float distance = glm::length(pos);
    
            if (distance > 0.1f) {
                glm::vec3 dir = glm::normalize(pos);
                tangent = glm::cross(upVector, dir);
                tangent = glm::normalize(tangent);
            }
    
            float speed = std::sqrt((G * blackHoleMass) / distance);
    
            initialVelocities[i * 4 + 0] = tangent.x * speed;
            initialVelocities[i * 4 + 1] = tangent.y * speed;
            initialVelocities[i * 4 + 2] = tangent.z * speed;
            initialVelocities[i * 4 + 3] = 0.0f;  // padding
        }
    }

    // Create OpenGL VBO
    unsigned int VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialPositions, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    // Send VBO to CUDA and clean up RAM
    initCuda(VBO, initialVelocities);
    delete[] initialPositions;
    delete[] initialVelocities;

    // Compile and Link Shaders
    unsigned int shaderProgram = createShaderProgram(vertexShaderSource, fragmentShaderSource);
    glUseProgram(shaderProgram);
    int viewLoc = glGetUniformLocation(shaderProgram, "view");
    int projLoc = glGetUniformLocation(shaderProgram, "projection");
    glm::mat4 projection = glm::perspective(glm::radians(45.0f), 800.0f / 600.0f, 0.1f, 1000.0f);
    
    srand(static_cast<unsigned int>(time(nullptr)));

    // Render Loop
    float lastFrameTime = glfwGetTime();
    std::cout << "[OpenGL] Entering render loop..." << std::endl;
    while (!glfwWindowShouldClose(window)) {

        float currentFrameTime = glfwGetTime();
        float dt               = currentFrameTime - lastFrameTime;
        lastFrameTime = currentFrameTime;
        
        processInput(window, dt);
        runPhysicsStep(dt);

        glm::mat4 view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(shaderProgram);
        glBindVertexArray(VAO);
        glUniformMatrix4fv(viewLoc, 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(projLoc, 1, GL_FALSE, glm::value_ptr(projection));
        glDrawArrays(GL_POINTS, 0, NUM_PARTICLES);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanupCuda();
    glDeleteProgram(shaderProgram);
    glfwTerminate();
    return 0;
}