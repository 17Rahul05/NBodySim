#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "Shader.h"
#include "Camera.h"
#include "RenderConstants.h"

class Renderer {
public:
    Renderer(unsigned int width, unsigned int height);
    ~Renderer();

    void Resize(unsigned int width, unsigned int height);

    void RenderParticles(unsigned int VAO, int activeParticles, float physicsAccumulator, Camera& camera);
    void ApplyTemporalAccumulation(float blendFactor, float deltaTime);
    void CalculateAutoExposure(float deltaTime, float& exposure);
    void ApplyBloom();
    void DrawToScreen(float exposure, bool enableBloom);

private:
    void SetupQuad();
    void SetupHDRBuffer();
    void SetupBloomBuffers();
    void SetupLuminBuffers();

    unsigned int SCR_WIDTH;
    unsigned int SCR_HEIGHT;

    unsigned int quadVAO;
    unsigned int quadVBO;

    unsigned int hdrFBO;
    unsigned int hdrCB;
    unsigned int hdrRBO;

    unsigned int accumFBO[2];
    unsigned int accumCB[2];
    int pingpong;

    unsigned int bloomFBO;
    unsigned int bloomCB;
    static const int bloomMips = 5;
    unsigned int mipFBO[5];
    unsigned int mipCB[5];
    glm::vec2 mipSizes[5];

    unsigned int luminanceFBO;
    unsigned int luminanceCB;

    Shader particleShader;
    Shader screenShader;
    Shader motionblurShader;
    Shader bloomExtract;
    Shader kawaseDownSamp;
    Shader kawaseUpSamp;
    Shader lumaExtract;
};
