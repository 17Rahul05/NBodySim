# 🌌 NBodySim: High-Performance Gravitational Simulation

![C++](https://img.shields.io/badge/C++-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![OpenGL](https://img.shields.io/badge/OpenGL-FFFFFF?style=for-the-badge&logo=opengl)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey?style=for-the-badge)

> A computationally intensive physics engine designed to simulate the gravitational interactions and orbital mechanics of N-particles in 3D space, completely rendered in real-time.

## 🎬 Simulation in Action

*[Note: Drag and drop your .mp4 here. If using YouTube, paste the thumbnail link here]*

---

## ⚡ Core Features

* **Massive Parallel Computation:** Leverages Nvidia CUDA and a parallel Radix Tree implementation to compute gravitational forces, reducing complexity from $O(N^2)$ to $O(N \log N)$.
* **Inelastic Collisions:** Tree-accelerated spatial collision detection where particles dynamically merge, conserving mass and momentum.
* **Precision Physics:** Accurate implementations of Newtonian gravitational formulas utilizing Velocity-Verlet symplectic integration for long-term orbital stability.
* **Advanced Graphics Pipeline:** Custom OpenGL HDR rendering pipeline with Temporal Accumulation, Auto-Exposure, and Kawase Bloom.

---

## 🌳 The Karras Radix Tree (Barnes-Hut)

To solve the $O(N^2)$ bottleneck of naive N-body simulations, this engine implements the Barnes-Hut algorithm but constructed entirely in parallel on the GPU using the method described by Tero Karras. 

Instead of building an Octree sequentially on the CPU, the GPU constructs a Radix Tree in parallel:
1. **Morton Codes (Z-Order Curve):** Every particle's 3D position is mapped to a 1D Morton code, which spatially sorts the particles.
2. **Parallel Radix Tree:** Using the sorted Morton codes, a Radix tree is built entirely in parallel. The hierarchy implicitly defines the bounding volume hierarchy (BVH).
3. **Center of Mass:** A bottom-up traversal calculates the total mass and center of mass for every internal node.
4. **Multipole Acceptance:** When calculating forces, distant tree nodes are approximated as single massive super-particles, skipping thousands of redundant force calculations.

*For further reading on this highly parallel GPU implementation, refer to the official Nvidia research paper by Tero Karras: [Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees (2012)](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees).*

---

## 💥 Collision Detection & Mergers

Particles in this simulation have a physical radius dynamically calculated based on their mass ($r \propto \sqrt[3]{mass}$).

Instead of checking every particle against every other particle ($O(N^2)$), the engine utilizes the built Radix Tree to rapidly query spatial neighbors:
1. **Tree Traversal:** A CUDA kernel traverses the Radix Tree. If a node's bounding sphere (plus the maximum possible particle radius within that node) does not intersect the current particle, the entire branch is discarded.
2. **Inelastic Mergers:** When two particles physically intersect, they undergo a perfectly inelastic collision. To prevent race conditions on the GPU, tie-breaking logic ensures the heavier particle "eats" the lighter one.
3. **Conservation:** Using atomic operations, the surviving particle absorbs the mass and momentum of the consumed particle, growing larger in real-time.

---

## 🎨 Advanced Graphics Pipeline

The visualizer isn't just drawing dots; it utilizes a modern post-processing stack implemented in `src/Renderer.cpp` and custom shaders to achieve a cinematic look:

1. **HDR Rendering & Point Sprites:** Particles are drawn to a High Dynamic Range (RGBA16F) framebuffer.
2. **Temporal Accumulation (Motion Blur):** A ping-pong framebuffer setup blends the current frame with the history frame to create smooth, physically accurate light streaks and motion blur for fast-moving bodies.
3. **Kawase Bloom:** An efficient multi-mip downsample and upsample Kawase filter is applied to extract and blur high-luminance pixels, giving stars their intense glow.
4. **Auto-Exposure (Eye Adaptation):** The engine downsamples the scene's luminance into a 1x1 mipmap to find the average brightness, smoothly adjusting the camera's exposure over time when gazing into bright galactic cores versus dark space.

---

## 📂 Codebase Deep Dive

The architecture isolates CPU-bound logic from the GPU compute kernels. Here is a detailed breakdown of the project files:

* `src/main.cpp`: The entry point. Handles GLFW window creation, input polling, and the main simulation loop (triggering physics steps, rendering, and periodic garbage collection for dead particles).
* `src/ParticleGenerator.cpp`: Uses Gaussian distributions (Box-Muller transform) and orbital mechanics to generate distinct, mathematically stable galactic initial states (Spiral, Elliptical, Ring Galaxies, and Collisions).
* `src/Renderer.cpp` & `src/Shader.cpp`: The entire graphics and post-processing pipeline detailed above. Manages OpenGL state, FBOs, and shader dispatches.
* `src/Physics/PhysicsEngine.cu`: The host-side bridge for the CUDA compute pipeline. Handles memory allocation (VBO interop) and launches the kernel grid.
* `include/Physics/BHTree.cuh`: Contains the device kernels for assigning Morton codes, sorting, and building the Karras Radix Tree and center of mass hierarchies.
* `include/Physics/Collisions.cuh`: Contains the device kernels for traversing the tree to detect intersections and executing atomic momentum-conserving mergers.
* `include/Physics/Integrator.cuh`: Executes the symplectic Velocity-Verlet integration, cleanly stepping particle positions and velocities forward in time.

---

## 🚀 Getting Started

### Prerequisites
Before building, ensure you have the following installed:
* A modern C++17 compliant compiler (MSVC, GCC, or Clang)
* CMake (Version 3.18 or higher)
* Nvidia CUDA Toolkit (Targeting Compute Capability 8.9 / RTX 40-series)
* Git

### Build Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/NBodySim.git
   cd NBodySim
   ```

2. **Generate the build files with CMake:**
   ```bash
   mkdir build
   cd build
   cmake ..
   ```

3. **Compile the project:**
   ```bash
   cmake --build . --config Release
   ```

### Running the Simulation

After a successful compilation, you can launch the simulation. The shaders directory will be automatically copied to the executable's folder.

* **On Windows (with MSVC):**
  ```bash
  .\Release\NBodySimulator.exe
  ```

* **On Linux / Windows (with Ninja/Make):**
  ```bash
  ./NBodySimulator
  ```