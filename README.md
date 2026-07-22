# 🌌 NBodySim: High-Performance Gravitational Simulation

![C++](https://img.shields.io/badge/C++-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey?style=for-the-badge)

> A computationally intensive physics engine designed to simulate the gravitational interactions and orbital mechanics of N-particles in 3D space. 

## 🎬 Simulation in Action

*[Note: If using Method 1, drag and drop your .mp4 here. If using YouTube, paste the thumbnail link here]*

---

## ⚡ Core Features

* **High-Throughput Computation:** Optimized to handle thousands of interacting bodies by isolating memory management from mathematical execution.
* **Scalable Architecture:** Designed from the ground up in C/C++ to allow for future integration with CUDA computing platforms.
* **Precision Physics:** Accurate implementations of Newtonian gravitational formulas and velocity-Verlet integration.
* **Graphics-Ready:** Structured directory tree prepared for future visual rendering using OpenGL/Vulkan pipelines.

## 🛠️ System Architecture

The simulation isolates CPU-bound control logic from the mathematical compute kernels to prevent bottlenecks:

1. **Host Control:** Manages initial state generation, configuration parsing, and file I/O operations.
2. **Compute Pipeline:** Processes the $O(N^2)$ force calculations and particle updates.
3. **Memory Management:** Minimizes latency during data transfers and state updates.

### Hardware Profile
This simulation is profiled and tested against modern multi-core architectures and discrete graphics configurations:
* **Target CPU:** Multi-core processors (e.g., AMD Ryzen 7 or equivalent)
* **Target GPU:** NVIDIA RTX 40-series (Optimized for RTX 4060 workflows)
* **Memory:** Minimum 16 GB RAM recommended for large particle counts

## 🚀 Getting Started

### Prerequisites
* A standard C++ compiler (GCC, Clang, or MSVC)
* Visual Studio Code
* Git

### Build Instructions

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/NBodySim.git](https://github.com/yourusername/NBodySim.git)
   cd NBodySim