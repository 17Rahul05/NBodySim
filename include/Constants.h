#pragma once

// Core Simulation Constants
constexpr int   NUM_PARTICLES = 100000;
constexpr float G = 0.5f;
constexpr float FIXED_DT = 0.016f;
constexpr float SOFTENING = 3.0f;                 // ideal 3.0
constexpr float THETA = 0.75f;                    // opening angle (0.5 = accurate, 0.75 = fast, used in GADGET)
constexpr float SCALE_FACTOR = 0.05f;
constexpr float SIMULATION_TIME_FACTOR = 0.5f;

// Galaxy Initial Generation Constants
constexpr float BLACK_HOLE_MASS = 150000.0f;
constexpr float DISK_INNER_RADIUS = 15.0f;
constexpr float DISK_OUTER_RADIUS = 150.0f;
constexpr float DISK_SCALE_HEIGHT = 4.0f;
constexpr float VELOCITY_DISPERSION_FRAC = 0.1f; // ideal 0.10

// Viusal Constants
constexpr float TARGET_LUMINANCE = 0.2f;
constexpr float ADAPTATION_SPEED = 2.0f;