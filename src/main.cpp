#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <ctime>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>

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
int frameCount = 0;

const float FIXED_DT = 0.025f;
float physicsAccumulator = 0.0f;

// particle count
int activeParticles = NUM_PARTICLES;

// Box-Muller Transform
void boxMuller(float& z0, float& z1) {
    float u1 = (float)rand() / RAND_MAX;
    float u2 = (float)rand() / RAND_MAX;
    if (u1 <= 0) u1 = 1e-7f;

    float mag = std::sqrt(-2.0f * std::log(u1));
    float ang = 2.0f * glm::pi<float>() * u2;
    z0 = mag * std::cos(ang);
    z1 = mag * std::sin(ang);
}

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
    float yoffset = lastY - ypos;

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

    float G               = 0.5f;     // Must match in kernel.cu
    float blackHoleMass   = 50000.0f;
    float diskInnerRadius = 15.0f;
    float diskOuterRadius = 150.0f;
    float diskScaleHeight = 4.0f;

    initialPositions[0] = 0.0f;
    initialPositions[1] = 0.0f;
    initialPositions[2] = 0.0f;
    initialPositions[3] = blackHoleMass;
    initialVelocities[0] = 0.0f;
    initialVelocities[1] = 0.0f;
    initialVelocities[2] = 0.0f;
    initialVelocities[3] = 0.0f;

    struct diskParticle {
        int index;
        float r;
        float theta;
        float mass;
    };

    std::vector<diskParticle> disk;
    disk.reserve(activeParticles - 1);

    for (int i = 1; i < NUM_PARTICLES; i++) {
        // Positions in polar coords
        float theta  = ((float)rand() / RAND_MAX) * 2.0f * glm::pi<float>();
        float u      = (float)rand()  / RAND_MAX;
        float rMinSq = diskInnerRadius * diskInnerRadius;
        float rMaxSq = diskOuterRadius * diskOuterRadius;
        float r      = std::sqrt(rMinSq + u * (rMaxSq - rMinSq));

        float x = r * std::cos(theta);
        float z = r * std::sin(theta);

        // Height via Box-Muller: a soft Gaussian thickness transform
        float g0, g1;
        boxMuller(g0, g1);
        float y    = g0 * diskScaleHeight;
        float mass = ((float)rand() / RAND_MAX) * 0.4f + 0.05f;

        initialPositions[i * 4 + 0] = x;
        initialPositions[i * 4 + 1] = y;
        initialPositions[i * 4 + 2] = z;
        initialPositions[i * 4 + 3] = mass;
        initialVelocities[i * 4 + 1] =  g1 * (diskScaleHeight * 0.05f);
        disk.push_back({i, r, theta, mass});
    }

    float velocityDispersionFrac = 0.10f; // For Toomre Stability
    float enclosedDiskMass       = 0.0f;

    std::vector<int> order(disk.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&disk](int a, int b) {
        return disk[a].r < disk[b].r;
    });

    for (int k : order) {
        const diskParticle& d = disk[k];
        float enclosedMass = blackHoleMass + enclosedDiskMass;
        enclosedDiskMass += d.mass;

        float vCirc = std::sqrtf((G * enclosedMass) / d.r);

        float rg0, rg1;
        boxMuller(rg0, rg1);
        float vRadial     = rg0 * vCirc * velocityDispersionFrac;
        float vTangential = rg1 * vCirc * velocityDispersionFrac * 0.5f + vCirc;

        float vx = vRadial * std::cos(d.theta) - vTangential * std::sin(d.theta);
        float vz = vRadial * std::sin(d.theta) + vTangential * std::cos(d.theta);

        initialVelocities[d.index * 4 + 0] = vx;
        initialVelocities[d.index * 4 + 2] = vz;
        initialVelocities[d.index * 4 + 3] = 0.0f;
    }

    unsigned int VAO, VBO_pos, VBO_vel;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO_pos);
    glGenBuffers(1, &VBO_vel);

    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO_pos);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialPositions, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glBindBuffer(GL_ARRAY_BUFFER, VBO_vel);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, initialVelocities, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);

    initCuda(VBO_pos, VBO_vel);
    delete[] initialPositions;
    delete[] initialVelocities;

    Shader particleShader("shaders/particle.vert", "shaders/particle.frag");

    srand(static_cast<unsigned int>(time(nullptr)));
    lastFrameTime = glfwGetTime();
    
    float fpsLastTime = lastFrameTime;
    int fpsFrames = 0;

    std::cout << "[OpenGL] Entering render loop..." << std::endl;
    while (!glfwWindowShouldClose(window)) {

        float currentFrameTime = glfwGetTime();
        deltaTime              = currentFrameTime - lastFrameTime;
        lastFrameTime          = currentFrameTime;
        
        processInput(window);

        physicsAccumulator += deltaTime;
        if (physicsAccumulator > 0.1f) physicsAccumulator = 0.1f;

        int stepsThisFrame = 0;
        while (physicsAccumulator > FIXED_DT && stepsThisFrame < 1) {
            runPhysicsStep(FIXED_DT, activeParticles);
            physicsAccumulator -= FIXED_DT;
            stepsThisFrame++;
        }
        frameCount++;
        fpsFrames++;

        if (currentFrameTime - fpsLastTime >= 1.0f) {
            std::string title = "NBodySim - FPS: " + std::to_string(fpsFrames) + " | Particles: " + std::to_string(activeParticles);
            glfwSetWindowTitle(window, title.c_str());
            fpsFrames = 0;
            fpsLastTime += 1.0f;
        }

        if (frameCount % 60 == 0) { // Running GC once a second
            runGC(activeParticles);
        }

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        particleShader.use();

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom), 800.0f / 600.0f, 0.1f, 1000.0f);
        glm::mat4 view = camera.GetViewMatrix();
        particleShader.setMat4("projection", projection);
        particleShader.setMat4("view", view);

        glBindVertexArray(VAO);
        glDrawArrays(GL_POINTS, 0, activeParticles);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanupCuda();
    glfwTerminate();
    return 0;
}