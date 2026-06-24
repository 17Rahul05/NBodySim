#pragma once

// Core Simulation Constants
constexpr int NUM_PARTICLES = 30000;
constexpr float GRAVITY_CONSTANT = 0.5f;
constexpr float FIXED_DT = 0.025f;
constexpr float SOFTENING = 3.0f;
constexpr float SIMULATION_TIME_FACTOR = 0.5f;

// Galaxy Initial Generation Constants
constexpr float BLACK_HOLE_MASS = 50000.0f;
constexpr float DISK_INNER_RADIUS = 15.0f;
constexpr float DISK_OUTER_RADIUS = 150.0f;
constexpr float DISK_SCALE_HEIGHT = 4.0f;
constexpr float VELOCITY_DISPERSION_FRAC = 0.10f;