#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <ctime>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "kernel.cuh"
#include "Shader.h"
#include "Camera.h"

#ifdef _WIN32
#include <windows.h>
extern "C" {
    __declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
}
#endif

// Camera
Camera camera(glm::vec3(0.0f, 150.0f, 250.0f), glm::vec3(0.0f, 1.0f, 0.0f), -90.0f, -26.5f);
float lastX = 800.0f / 2.0f;
float lastY = 600.0f / 2.0f;
bool firstMouse = true;

// Timing
float deltaTime = 0.0f;
float lastFrameTime = 0.0f;

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);
}

void mouse_callback(GLFWwindow* window, double xposIn, double yposIn) {
    float xpos = static_cast<float>(xposIn);
    float ypos = static_cast<float>(yposIn);

    if (firstMouse) {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos; // reversed since y-coordinates go from bottom to top

    lastX = xpos;
    lastY = ypos;

    camera.ProcessMouseMovement(xoffset, yoffset);
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
    camera.ProcessMouseScroll(static_cast<float>(yoffset));
}

void processInput(GLFWwindow* window) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        camera.ProcessKeyboard(FORWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        camera.ProcessKeyboard(BACKWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        camera.ProcessKeyboard(LEFT, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        camera.ProcessKeyboard(RIGHT, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
        camera.ProcessKeyboard(UP, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
        camera.ProcessKeyboard(DOWN, deltaTime);
}

int main() {
    std::cout << "=== N-Body Simulator ===\n" << std::endl;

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
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);

    // Capture our mouse
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD!" << std::endl;
        return -1;
    }

    std::cout << "[OpenGL] Version: " << glGetString(GL_VERSION) << std::endl;

    // GL STATES
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.05f, 0.05f, 0.05f, 1.0f);

    // Initial random positions
    size_t bufferSize = NUM_PARTICLES * sizeof(float) * 4;
    float* initialPositions = new float[NUM_PARTICLES * 4];
    float* initialVelocities = new float[NUM_PARTICLES * 4];

    float G             = 0.5f;     // Must match in kernel.cu
    float blackHoleMass = 50000.0f;

    glm::vec3 upVector(0.0f, 1.0f, 0.0f);

    for (int i = 0; i < NUM_PARTICLES; i++) {
        if (i == 0) {
            initialPositions[0] = 0.0f;
            initialPositions[1] = 0.0f;
            initialPositions[2] = 0.0f;
            initialPositions[3] = blackHoleMass;
            initialVelocities[0] = 0.0f;
            initialVelocities[1] = 0.0f;
            initialVelocities[2] = 0.0f;
            initialVelocities[3] = 0.0f;
        } else {
            float x    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float y    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float z    = (((float)rand() / RAND_MAX) - 0.5f) * 200.0f;
            float mass = ((float)rand() / RAND_MAX) * 4.0f + 1.0f;
    
            y *= 0.1f; 
    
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
            initialVelocities[i * 4 + 3] = 0.0f; 
        }
    }

    unsigned int VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialPositions, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    initCuda(VBO, initialVelocities);
    delete[] initialPositions;
    delete[] initialVelocities;

    Shader particleShader("shaders/particle.vert", "shaders/particle.frag");

    srand(static_cast<unsigned int>(time(nullptr)));
    lastFrameTime = glfwGetTime();

    std::cout << "[OpenGL] Entering render loop..." << std::endl;
    while (!glfwWindowShouldClose(window)) {

        float currentFrameTime = glfwGetTime();
        deltaTime              = currentFrameTime - lastFrameTime;
        lastFrameTime          = currentFrameTime;
        
        processInput(window);
        runPhysicsStep(deltaTime);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        particleShader.use();

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom), 800.0f / 600.0f, 0.1f, 1000.0f);
        glm::mat4 view = camera.GetViewMatrix();
        particleShader.setMat4("projection", projection);
        particleShader.setMat4("view", view);

        glBindVertexArray(VAO);
        glDrawArrays(GL_POINTS, 0, NUM_PARTICLES);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanupCuda();
    glfwTerminate();
    return 0;
}