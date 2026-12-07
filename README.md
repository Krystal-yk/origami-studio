# Origami Studio

### Exploring Geometric Morphology for Embodied Intelligence

**Towards an Origami-to-Robot Design Pipeline**

## Live Demo

[Open Origami Studio](https://origamistudiooooo.netlify.app)

## Project Overview

Origami Studio is a web-based research prototype for crease-pattern design and rigid-folding simulation.

This project explores a central question in embodied intelligence:

> **How can a robot's geometry and physical structure contribute to its behavior, and can geometric constraints reduce the burden on control?**

Origami structures are defined by their crease patterns and folding geometry. This makes them a useful platform for studying how morphology can shape motion. I am interested in whether geometric constraints can encode useful movement, help robots adapt to confined environments, and reduce the amount of active control required.

The current platform focuses on computational design and simulation. Physical actuation and robotic deployment are future research directions.

## Resch Structures with Different Unit Counts

<table>
  <tr>
    <td align="center"><strong>2 units</strong><br><img src="./2unit%20resch.png" width="240" alt="Resch structure with 2 units"></td>
    <td align="center"><strong>6 units</strong><br><img src="./6unit%20resch.png" width="240" alt="Resch structure with 6 units"></td>
    <td align="center"><strong>8 units</strong><br><img src="./8unit%20resch.png" width="240" alt="Resch structure with 8 units"></td>
  </tr>
  <tr>
    <td align="center"><strong>12 units</strong><br><img src="./12unit%20resch.png" width="240" alt="Resch structure with 12 units"></td>
    <td align="center"><strong>20 units</strong><br><img src="./20unit%20resch.png" width="240" alt="Resch structure with 20 units"></td>
    <td></td>
  </tr>
</table>

## Video Demonstrations

### Demonstration of Resch Structures with Varying Numbers of Units

[Watch the demonstration](https://github.com/user-attachments/assets/e65df2a9-00b6-4f74-8099-9b9a33f1038e)

### Interactive Design of an Alternative Origami Structure

[Watch the demonstration](https://github.com/user-attachments/assets/1180c3c2-4637-4603-a1cf-d350bf6e700b)

## Research Motivation

A robot's body is more than a structure that carries its actuators. Its geometry and mechanical constraints can shape which movements are possible and how much computation is needed to produce them.

Origami-inspired structures provide a way to explore the relationship between morphology, motion, and control. The long-term goal is to investigate how geometry can support robotic systems designed for tasks such as movement through confined spaces.

## Research Questions

- **Morphology and control:** Can geometric constraints encode useful motion or reduce control complexity?
- **Closed-loop rigid folding:** How can multi-unit structures satisfy closure constraints while preserving panel rigidity?
- **Design for robotic behavior:** How do unit count and geometry affect motion, clearance, and potential task performance?
- **Origami-to-robot deployment:** How can simulated folding trajectories be translated into actuator parameters for physical testing?

## Current Capabilities

- 2D crease-pattern design
- Facet decomposition
- Rigid-folding simulation
- Collision detection
- Exploration of Resch structures with multiple unit counts
- Tablet-oriented interaction

## Future Directions

- Improve closed-loop solving for larger and more complex folding structures.
- Compare geometries using task-relevant measures such as motion range and clearance.
- Connect folding trajectories to actuator parameters.
- Evaluate origami-inspired structures in physical robotic prototypes.

## Research Summary

[Read the research summary](./research-summary.pdf)

## Research Interests

- Embodied Intelligence
- Morphological Intelligence and Morphological Computation
- Origami Robotics
- Robot Learning
- Soft Robotics
- Geometry-driven robotic design
