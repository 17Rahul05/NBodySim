#include "Renderer.h"
#include <iostream>

Renderer::Renderer(unsigned int width, unsigned int height) 
    : SCR_WIDTH(width), SCR_HEIGHT(height), pingpong(0),
      particleShader("shaders/particle.vert", "shaders/particle.frag"),
      screenShader("shaders/screen.vert", "shaders/screen.frag"),
      motionblurShader("shaders/screen.vert", "shaders/motionblur.frag"),
      bloomExtract("shaders/screen.vert", "shaders/bloomextract.frag"),
      kawaseDownSamp("shaders/screen.vert", "shaders/kawasedown.frag"),
      kawaseUpSamp("shaders/screen.vert", "shaders/kawaseup.frag"),
      lumaExtract("shaders/screen.vert", "shaders/lumaextract.frag")
{
    SetupQuad();
    SetupHDRBuffer();
    SetupBloomBuffers();
    SetupLuminBuffers();

    motionblurShader.use();
    motionblurShader.setInt("currentFrame", 0);
    motionblurShader.setInt("historyFrame", 1);

    screenShader.use();
    screenShader.setInt("hdrBuffer", 0);
    screenShader.setInt("bloomBlur", 1);
}

Renderer::~Renderer() {
    // We could delete OpenGL buffers here, but for this simulation we exit anyway
}

void Renderer::SetupQuad() {
    float quadVertices[] = {
        // positions   // textures
        -1.0f,  1.0f,  0.0f, 1.0f,
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f, -1.0f,  1.0f, 0.0f,

        -1.0f,  1.0f,  0.0f, 1.0f,
         1.0f, -1.0f,  1.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f
    };

    glGenVertexArrays(1, &quadVAO);
    glGenBuffers(1, &quadVBO);

    glBindVertexArray(quadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
}

void Renderer::SetupHDRBuffer() {
    glGenFramebuffers(1, &hdrFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, hdrFBO);

    glGenTextures(1, &hdrCB);
    glBindTexture(GL_TEXTURE_2D, hdrCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, SCR_WIDTH, SCR_HEIGHT, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, hdrCB, 0);

    glGenRenderbuffers(1, &hdrRBO);
    glBindRenderbuffer(GL_RENDERBUFFER, hdrRBO);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, SCR_WIDTH, SCR_HEIGHT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, hdrRBO);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::cout << "HDR FRAMEBUFFER FAILED" << std::endl;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenFramebuffers(2, accumFBO);
    glGenTextures(2, accumCB);
    for (unsigned int i = 0; i < 2; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, accumFBO[i]);
        glBindTexture(GL_TEXTURE_2D, accumCB[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, SCR_WIDTH, SCR_HEIGHT, 0, GL_RGBA, GL_FLOAT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, accumCB[i], 0);
        
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::SetupBloomBuffers() {
    glGenFramebuffers(1, &bloomFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO);
    glGenTextures(1, &bloomCB);
    glBindTexture(GL_TEXTURE_2D, bloomCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, SCR_WIDTH, SCR_HEIGHT, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomCB, 0);

    glm::vec2 currSize((float)SCR_WIDTH, (float)SCR_HEIGHT);
    for (int i = 0; i < bloomMips; ++i) {
        currSize /= 2.0f;
        mipSizes[i] = currSize;

        glGenFramebuffers(1, &mipFBO[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, mipFBO[i]);
        glGenTextures(1, &mipCB[i]);
        glBindTexture(GL_TEXTURE_2D, mipCB[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (int)currSize.x, (int)currSize.y, 0, GL_RGBA, GL_FLOAT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, mipCB[i], 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::SetupLuminBuffers() {
    glGenFramebuffers(1, &luminanceFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, luminanceFBO);
    glGenTextures(1, &luminanceCB);
    glBindTexture(GL_TEXTURE_2D, luminanceCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 256, 256, 0, GL_RGBA, GL_FLOAT, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glGenerateMipmap(GL_TEXTURE_2D);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, luminanceCB, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::Resize(unsigned int width, unsigned int height) {
    SCR_WIDTH = width;
    SCR_HEIGHT = height;
    
    glBindTexture(GL_TEXTURE_2D, hdrCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
    
    glBindRenderbuffer(GL_RENDERBUFFER, hdrRBO);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, width, height);
    
    for (unsigned int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, accumFBO[i]);
        glBindTexture(GL_TEXTURE_2D, accumCB[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    
    glBindTexture(GL_TEXTURE_2D, bloomCB);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, NULL);
    
    glm::vec2 currSize((float)width, (float)height);
    for (int i = 0; i < bloomMips; i++) {
        currSize /= 2.0f;
        mipSizes[i] = currSize;
        glBindTexture(GL_TEXTURE_2D, mipCB[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, (int)currSize.x, (int)currSize.y, 0, GL_RGBA, GL_FLOAT, NULL);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::RenderParticles(unsigned int VAO, int activeParticles, float physicsAccumulator, Camera& camera) {
    glBindFramebuffer(GL_FRAMEBUFFER, hdrFBO);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    glEnable(GL_PROGRAM_POINT_SIZE);

    particleShader.use();
    particleShader.setFloat("timeRemainder", physicsAccumulator);
    glm::mat4 view = camera.GetViewMatrix();
    glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom), (float)SCR_WIDTH / (float)SCR_HEIGHT, 0.1f, 5000.0f);
    particleShader.setMat4("projection", projection);
    particleShader.setMat4("view", view);

    glBindVertexArray(VAO);
    glDrawArrays(GL_POINTS, 0, activeParticles);
}

void Renderer::ApplyTemporalAccumulation(float blendFactor, float deltaTime) {
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, accumFBO[pingpong]);

    motionblurShader.use();
    motionblurShader.setFloat("blendFactor", blendFactor);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hdrCB); 
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, accumCB[1 - pingpong]);

    glBindVertexArray(quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

void Renderer::CalculateAutoExposure(float deltaTime, float& exposure) {
    glBindFramebuffer(GL_FRAMEBUFFER, luminanceFBO);
    glViewport(0, 0, 256, 256);

    lumaExtract.use();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, accumCB[pingpong]);
    glBindVertexArray(quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glBindTexture(GL_TEXTURE_2D, luminanceCB);
    glGenerateMipmap(GL_TEXTURE_2D);

    float avgPixel[4];
    glGetTexImage(GL_TEXTURE_2D, 8, GL_RGBA, GL_FLOAT, &avgPixel);

    float dilutedLuma        = avgPixel[0];
    float litPixelPercentage = avgPixel[3];
    float avgLuma            = 0.001f;
    if (litPixelPercentage > 0.001) avgLuma = dilutedLuma / litPixelPercentage;

    float targetExposure = TARGET_LUMINANCE / avgLuma;
    exposure = glm::mix(exposure, targetExposure, deltaTime * ADAPTATION_SPEED);
    exposure = glm::clamp(exposure, 0.05f, 10.0f);
    glViewport(0, 0, SCR_WIDTH, SCR_HEIGHT);
}

void Renderer::ApplyBloom() {
    glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO);
    bloomExtract.use();
    bloomExtract.setFloat("threshold", 1.0f);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, accumCB[pingpong]);
    glBindVertexArray(quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    kawaseDownSamp.use();
    for (int i = 0; i < bloomMips; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, mipFBO[i]);
        glViewport(0, 0, (int)mipSizes[i].x, (int)mipSizes[i].y);

        kawaseDownSamp.setVec2("resolution", i ? mipSizes[i-1] : glm::vec2(SCR_WIDTH, SCR_HEIGHT));
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, i ? mipCB[i-1] : bloomCB);
        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    kawaseUpSamp.use();
    kawaseUpSamp.setFloat("radius", 1.0f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (int i = bloomMips - 1; i > 0; --i) {
        glBindFramebuffer(GL_FRAMEBUFFER, mipFBO[i-1]);
        glViewport(0, 0, (int)mipSizes[i-1].x, (int)mipSizes[i-1].y);

        kawaseUpSamp.setVec2("resolution", mipSizes[i-1]);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, mipCB[i]);
        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_BLEND);
    glViewport(0, 0, SCR_WIDTH, SCR_HEIGHT);
}

void Renderer::DrawToScreen(float exposure, bool enableBloom) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClear(GL_COLOR_BUFFER_BIT);

    screenShader.use();
    screenShader.setFloat("exposure", exposure);
    screenShader.setBool("enablebloom", enableBloom);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, accumCB[pingpong]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, mipCB[0]);
    glBindVertexArray(quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    pingpong = 1 - pingpong;
}
