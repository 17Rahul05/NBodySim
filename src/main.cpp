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
#include "Vertices.h"
#include "Constants.h"

#ifdef _WIN32
#include <windows.h>
extern "C" {
    __declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
}
#endif

struct AppState {
    Camera camera{glm::vec3(0.0f, 150.0f, 250.0f), glm::vec3(0.0f, 1.0f, 0.0f), -90.0f, -26.5f};
    float lastX = 800.0f / 2.0f;
    float lastY = 600.0f / 2.0f;
    
    float deltaTime = 0.0f;
    float exposure = 0.0f;
    
    unsigned int SCR_WIDTH = 800;
    unsigned int SCR_HEIGHT = 600;
    
    unsigned int hdrFBO = 0;
    unsigned int hdrCB  = 0;
    unsigned int hdrRBO = 0;
    
    unsigned int accumFBO[2] = {0, 0};
    unsigned int accumCB[2]  = {0, 0};
    float blendFactor = 0.20f;
    int pingpong = 0;

    unsigned int bloomFBO  = 0;
    unsigned int bloomCB   = 0;
    const int    bloomMips = 5;
    unsigned int mipFBO[5] = {0};
    unsigned int mipCB[5]  = {0};
    glm::vec2    mipSizes[5];

    unsigned int luminanceFBO = 0;
    unsigned int luminanceCB  = 0;
    
    bool enablebloom = true;
    bool bloomchanged = false;
    bool firstMouse = true;
};

// Timing
float lastFrameTime = 0.0f;
int   frameCount    = 0;

float physicsAccumulator = 0.0f;

// particle count
int activeParticles = NUM_PARTICLES;

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);
    AppState* state = static_cast<AppState*>(glfwGetWindowUserPointer(window));
    if (state) {
        state->SCR_WIDTH = width;
        state->SCR_HEIGHT = height;
        
        if (state->hdrCB != 0) {
            glBindTexture(GL_TEXTURE_2D, state->hdrCB);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
        }
        if (state->hdrRBO != 0) {
            glBindRenderbuffer(GL_RENDERBUFFER, state->hdrRBO);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, width, height);
        }
        for (unsigned int i = 0; i < 2; i++) {
            if (state->accumCB[i] != 0) {
                glBindFramebuffer(GL_FRAMEBUFFER, state->accumFBO[i]);
                glBindTexture(GL_TEXTURE_2D, state->accumCB[i]);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
                glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT);
            }
        }
        
        if (state->bloomCB != 0) {
            glBindTexture(GL_TEXTURE_2D, state->bloomCB);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
        }
        
        glm::vec2 currSize((float)width, (float)height);
        for (int i = 0; i < state->bloomMips; i++) {
            if (state->mipCB[i] != 0) {
                currSize /= 2.0f;
                state->mipSizes[i] = currSize;
                glBindTexture(GL_TEXTURE_2D, state->mipCB[i]);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (int)currSize.x, (int)currSize.y, 0, GL_RGBA, GL_FLOAT, NULL);
            }
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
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

    // if (glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS)
    //     state->exposure = std::max(0.001f, state->exposure * 0.98f);
    // if (glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS)
    //     state->exposure = std::min(5.0f, state->exposure * 1.02f);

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

    AppState appState;
    glfwSetWindowUserPointer(window, &appState);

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
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

    unsigned int VAO, VBO_pos, VBO_vel;
    setupParticles(VAO, VBO_pos, VBO_vel, activeParticles);

    unsigned int quadVAO, quadVBO;
    setupQuad(quadVAO, quadVBO);

    setupHDRBuffer(appState.hdrFBO, appState.hdrCB, appState.hdrRBO, appState.accumFBO, appState.accumCB, appState.SCR_WIDTH, appState.SCR_HEIGHT);
    setupBloomBuffers(appState.bloomFBO, appState.bloomCB, appState.mipFBO, appState.mipCB, appState.mipSizes, appState.SCR_WIDTH, appState.SCR_HEIGHT);
    setupLuminBuffers(appState.luminanceFBO, appState.luminanceCB);

    Shader particleShader   ("shaders/particle.vert", "shaders/particle.frag");
    Shader screenShader     ("shaders/screen.vert",   "shaders/screen.frag");
    Shader motionblurShader ("shaders/screen.vert",   "shaders/motionblur.frag");
    Shader bloomExtract     ("shaders/screen.vert",   "shaders/bloomextract.frag");
    Shader kawaseDownSamp   ("shaders/screen.vert",   "shaders/kawasedown.frag");
    Shader kawaseUpSamp     ("shaders/screen.vert",   "shaders/kawaseup.frag");
    Shader lumaExtract      ("shaders/screen.vert",   "shaders/lumaextract.frag");

    motionblurShader.use();
    motionblurShader.setInt("currentFrame", 0);
    motionblurShader.setInt("historyFrame", 1);

    screenShader.use();
    screenShader.setInt("hdrBuffer", 0);
    screenShader.setInt("bloomBlur", 1);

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

        int stepsThisFrame = 0;
        while (physicsAccumulator > FIXED_DT && stepsThisFrame < 2) {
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

        // ==================================================
        // Render particles into HDRBuffer
        // ==================================================
        glBindFramebuffer(GL_FRAMEBUFFER, appState.hdrFBO);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);

        particleShader.use();
        particleShader.setFloat("timeRemainder", physicsAccumulator);
        glm::mat4 view       = appState.camera.GetViewMatrix();
        glm::mat4 projection = glm::perspective(glm::radians(appState.camera.Zoom), (float)appState.SCR_WIDTH / (float)appState.SCR_HEIGHT, 0.1f, 5000.0f);
        particleShader.setMat4("projection", projection);
        particleShader.setMat4("view", view);

        glBindVertexArray(VAO);
        glDrawArrays(GL_POINTS, 0, activeParticles);

        // ==================================================
        // Temporal Accumulation
        // ==================================================
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glBindFramebuffer(GL_FRAMEBUFFER, appState.accumFBO[appState.pingpong]);

        // static glm::mat4 lastView = appState.camera.GetViewMatrix();
        // glm::mat4 currentView = appState.camera.GetViewMatrix();
        // float dynamicBlend = (currentView != lastView) ? 1.0f : appState.blendFactor;
        // lastView = currentView;

        motionblurShader.use();
        // motionblurShader.setFloat("blendFactor", dynamicBlend);
        motionblurShader.setFloat("blendFactor", appState.blendFactor);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, appState.hdrCB); // Current Frame
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, appState.accumCB[1 - appState.pingpong]); // History Frame

        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        // ==================================================
        // Auto-Exposure
        // ==================================================
        glBindFramebuffer(GL_FRAMEBUFFER, appState.luminanceFBO);
        glViewport(0, 0, 256, 256);

        lumaExtract.use();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, appState.accumCB[appState.pingpong]);
        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        glBindTexture(GL_TEXTURE_2D, appState.luminanceCB);
        glGenerateMipmap(GL_TEXTURE_2D);

        float avgPixel[4];
        glGetTexImage(GL_TEXTURE_2D, 8, GL_RGBA, GL_FLOAT, &avgPixel);

        float dilutedLuma        = avgPixel[0];
        float litPixelPercentage = avgPixel[3];
        float avgLuma            = 0.001f;
        if (litPixelPercentage > 0.001) avgLuma = dilutedLuma / litPixelPercentage;

        float targetExposure = TARGET_LUMINANCE / avgLuma;
        appState.exposure = glm::mix(appState.exposure, targetExposure, appState.deltaTime * ADAPTATION_SPEED);
        appState.exposure = glm::clamp(appState.exposure, 0.05f, 10.0f);
        glViewport(0, 0, appState.SCR_WIDTH, appState.SCR_HEIGHT);

        // ==================================================
        // Bloom Application
        // ==================================================
        glBindFramebuffer(GL_FRAMEBUFFER, appState.bloomFBO);
        bloomExtract.use();
        bloomExtract.setFloat("threshold", 1.0f);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, appState.accumCB[appState.pingpong]);
        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        kawaseDownSamp.use();
        for (unsigned int i = 0; i < appState.bloomMips; ++i) {
            glBindFramebuffer(GL_FRAMEBUFFER, appState.mipFBO[i]);
            glViewport(0, 0, (int)appState.mipSizes[i].x, (int)appState.mipSizes[i].y);

            kawaseDownSamp.setVec2("resolution", i ? appState.mipSizes[i-1] : glm::vec2(appState.SCR_WIDTH, appState.SCR_HEIGHT));
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, i ? appState.mipCB[i-1] : appState.bloomCB);
            glBindVertexArray(quadVAO);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }


        kawaseUpSamp.use();
        kawaseUpSamp.setFloat("radius", 1.0f);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = appState.bloomMips - 1; i > 0; --i) {
            glBindFramebuffer(GL_FRAMEBUFFER, appState.mipFBO[i-1]);
            glViewport(0, 0, (int)appState.mipSizes[i-1].x, (int)appState.mipSizes[i-1].y);

            kawaseUpSamp.setVec2("resolution", appState.mipSizes[i-1]);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, appState.mipCB[i]);
            glBindVertexArray(quadVAO);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        glDisable(GL_BLEND);
        glViewport(0, 0, appState.SCR_WIDTH, appState.SCR_HEIGHT);

        // ==================================================
        // Render result to Screen
        // ==================================================
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glClear(GL_COLOR_BUFFER_BIT);

        screenShader.use();
        screenShader.setFloat("exposure", appState.exposure);
        screenShader.setBool("enablebloom", appState.enablebloom);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, appState.accumCB[appState.pingpong]);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, appState.mipCB[0]);
        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        appState.pingpong = 1 - appState.pingpong;
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanupCuda();
    glfwTerminate();
    return 0;
}