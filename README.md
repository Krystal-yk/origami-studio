 # Origami Studio: Research Summary

Towards an Origami-to-Robot Design Pipeline

## Live Demo

[https://origamistudiorobo.netlify.app](https://origamistudiooooo.netlify.app)

## Gallery

### Origami Studio Interface

![UI](ui.png)

### Closed-loop Folding Challenge

![Loop Closure](loop-closure.jpg)

## Research Summary

[Research Summary PDF](research-summary.pdf)

## Motivation

Rigid origami structures are fundamentally defined by crease patterns rather than traditional mechanical assemblies.

While CAD tools such as SolidWorks provide powerful geometric modeling capabilities, they are not specifically designed for crease-pattern-based design workflows.

Origami Studio was developed to explore a lightweight workflow that directly connects 2D crease-pattern design, rigid-folding simulation, and robotic deployment.

In the long term, the project aims to make origami-inspired robotic design accessible on lightweight devices such as tablets and mobile platforms, enabling rapid design exploration beyond traditional desktop CAD environments.

## Project Goal

The goal of Origami Studio is to establish a unified design pipeline that connects crease-pattern design, rigid-folding simulation, and robotic deployment for origami-inspired robotic systems.

The project also explores accessible and lightweight design tools that lower the barrier to origami-based robotic prototyping.

## Overview

Origami Studio is a web-based platform for crease-pattern design, rigid-folding simulation, and origami-inspired robotic design.

The project explores how geometric morphology can serve as a computational resource for robotic design and embodied intelligence.

Current capabilities include facet decomposition, rigid-folding simulation, collision detection, and tablet-optimized interaction.

The long-term goal is to establish an integrated pipeline connecting origami design, geometric simulation, and robotic deployment.

## Research Challenges

- **Closed-loop Rigid Folding**
How can complex closed-loop origami structures be reconstructed while satisfying geometric closure constraints?Current tree-based folding approaches struggle to satisfy multiple closure constraints simultaneously under large folding angles.
- **Topology-aware Facet Detection**
How can arbitrary crease patterns be automatically decomposed into valid rigid-folding facets?Non-manifold structures and numerical inaccuracies often lead to ambiguous facet decomposition.
- **Origami-to-Robot Pipeline**
How can folding trajectories be converted into deployable robotic actuation parameters?The mapping between geometric folding behavior and physical actuation parameters remains largely unexplored.

## Future Directions

- **Advanced Kinematic Solvers**: Implement robust non-linear constraint solvers (e.g., Jacobian pseudo-inverse) to perfectly resolve multi-degree-of-freedom closed-loop structures.
- **Topology Auto-repair**: Enhance the facet detection algorithm's tolerance for non-manifold structures and coordinate inaccuracies.
- **Performance Optimization**: Offload heavy kinematic calculations and collision detection for complex patterns to Web Workers or WebAssembly.
- **Robotic Deployment Export**: Export folding trajectories, joint angles, and actuator parameters for real-world robotic control and fabrication.

## Research Interests

- Origami Robotics
- Morphological Intelligence
- Embodied Intelligence
- Humanoid Robotics
- Human-Robot Interaction

