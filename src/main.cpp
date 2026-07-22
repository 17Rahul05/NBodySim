#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>
#include <ctime>

#include "Physics/PhysicsEngine.cuh"
#include "Camera.h"
#include "PhysicsConstants.h"
#include "Renderer.h"
#include "ParticleGenerator.h"

#include <algorithm>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
extern "C" {
    __declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
}
#endif

struct AppState {
    Camera camera{glm::vec3(0.0f, 150.0f, 250.0f), glm::vec3(0.0f, 1.0f, 0.0f), -90.0f, -26.5f};
    Renderer* renderer = nullptr;
    
    float lastX = 800.0f / 2.0f;
    float lastY = 600.0f / 2.0f;
    float deltaTime = 0.0f;
    float exposure = 0.0f;
    
    unsigned int SCR_WIDTH = 800;
    unsigned int SCR_HEIGHT = 600;
    
    float blendFactor = 0.20f;
    bool enablebloom = true;
    bool bloomchanged = false;
    bool firstMouse = true;
    
    bool isPaused = false;
    bool pauseKeyPressed = false;
};

// Timing
float lastFrameTime = 0.0f;
int   frameCount    = 0;
float physicsAccumulator = 0.0f;

// Simulation Config
const int NUM_PARTICLES = 100000;

// particle count
int activeParticles = NUM_PARTICLES;

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    if (width == 0 || height == 0) return; // Ignore resize when minimized
    glViewport(0, 0, width, height);
    AppState* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (state) {
        state->SCR_WIDTH = width;
        state->SCR_HEIGHT = height;
        if (state->renderer) {
            state->renderer->Resize(width, height);
        }
    }
}

void mouse_callback(GLFWwindow* window, double xposIn, double yposIn) {
    AppState* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state) return;

    float xpos = static_cast<float>(xposIn);
    float ypos = static_cast<float>(yposIn);

    if (state->firstMouse) {
        state->lastX = xpos;
        state->lastY = ypos;
        state->firstMouse = false;
    }

    float xoffset = xpos - state->lastX;
    float yoffset = state->lastY - ypos;

    state->lastX = xpos;
    state->lastY = ypos;

    state->camera.ProcessMouseMovement(xoffset, yoffset);
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
    AppState* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (state) {
        state->camera.ProcessMouseScroll(static_cast<float>(yoffset));
    }
}

void processInput(GLFWwindow* window) {
    AppState* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (!state) return;

    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) { state->camera.ProcessKeyboard(FORWARD, state->deltaTime); }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) { state->camera.ProcessKeyboard(BACKWARD, state->deltaTime); }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) { state->camera.ProcessKeyboard(LEFT, state->deltaTime); }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) { state->camera.ProcessKeyboard(RIGHT, state->deltaTime); }
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) { state->camera.ProcessKeyboard(UP, state->deltaTime); }
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) { state->camera.ProcessKeyboard(DOWN, state->deltaTime); }

    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)
        state->blendFactor = std::min(1.0f, state->blendFactor + 0.5f * state->deltaTime);
    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)
        state->blendFactor = std::max(0.0f, state->blendFactor - 0.5f * state->deltaTime);
    
    if (glfwGetKey(window, GLFW_KEY_B) == GLFW_PRESS) {
        if (!state->bloomchanged) {
            state->enablebloom = !state->enablebloom;
            state->bloomchanged = true;
        }
    } else state->bloomchanged = false;

    if (glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS) {
        if (!state->pauseKeyPressed) {
            state->isPaused = !state->isPaused;
            state->pauseKeyPressed = true;
        }
    } else {
        state->pauseKeyPressed = false;
    }
}

int main() {
    std::cout << "=== N-Body Simulator ===\n" << std::endl;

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

    AppState appState;
    glfwSetWindowUserPointer(window, &appState);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD!" << std::endl;
        return -1;
    }

    std::cout << "[OpenGL] Version: " << glGetString(GL_VERSION) << std::endl;

    unsigned int VAO, VBO_pos, VBO_vel;
    ParticleGenerator::SetupParticles(VAO, VBO_pos, VBO_vel, activeParticles);

    appState.renderer = new Renderer(appState.SCR_WIDTH, appState.SCR_HEIGHT);

    srand(static_cast<unsigned int>(time(nullptr)));
    lastFrameTime = glfwGetTime();
    
    float fpsLastTime = lastFrameTime;
    int fpsFrames = 0;

    std::cout << "[OpenGL] Entering render loop..." << std::endl;
    while (!glfwWindowShouldClose(window)) {

        float currentFrameTime = glfwGetTime();
        appState.deltaTime     = currentFrameTime - lastFrameTime;
        lastFrameTime          = currentFrameTime;
        
        processInput(window);

        physicsAccumulator += appState.deltaTime;
        if (physicsAccumulator > 0.1f) physicsAccumulator = 0.1f;

        if (!appState.isPaused) {
            int stepsThisFrame = 0;
            while (physicsAccumulator > FIXED_DT && stepsThisFrame < 2) {
                runPhysicsStep(FIXED_DT, activeParticles);
                physicsAccumulator -= FIXED_DT;
                stepsThisFrame++;
            }
        } else {
            physicsAccumulator = 0.0f; // Prevent accumulator from building up while paused
        }
        frameCount++;
        fpsFrames++;

        if (currentFrameTime - fpsLastTime >= 1.0f) {
            std::string title = "NBodySim - FPS: " + std::to_string(fpsFrames) + " | Particles: " + std::to_string(activeParticles);
            glfwSetWindowTitle(window, title.c_str());
            fpsFrames = 0;
            fpsLastTime += 1.0f;
        }

        if (frameCount % 60 == 0) {
            runGC(activeParticles);
        }

        appState.renderer->RenderParticles(VAO, activeParticles, physicsAccumulator, appState.camera);
        appState.renderer->ApplyTemporalAccumulation(appState.blendFactor, appState.deltaTime);
        appState.renderer->CalculateAutoExposure(appState.deltaTime, appState.exposure);
        appState.renderer->ApplyBloom();
        appState.renderer->DrawToScreen(appState.exposure, appState.enablebloom);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanupCuda();
    delete appState.renderer;
    glfwTerminate();
    return 0;
}