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

A robot's body is more than a passive frame that carries actuators. Its geometry and mechanical constraints shape which motions are kinematically feasible and how much computation is required to generate them.

Origami-inspired structures offer a compact testbed for studying how morphology governs motion and control. The long-term goal is to understand how geometric constraints can support robotic systems operating in confined spaces where compactness, deployability, and structural compliance matter.

## Research Questions

- **Morphology and control:** How can geometric constraints encode useful motion and reduce active control complexity?
- **Closed-loop rigid folding:** How can multi-unit origami assemblies satisfy loop-closure constraints while keeping facets rigid and avoiding self-collision?
- **Geometry and task performance:** How do unit count, crease geometry, and folding state affect reachable workspace, clearance, and deployability?
- **Simulation-to-hardware transfer:** How can simulated folding trajectories be mapped into physical actuation parameters and self-locking mechanisms for hardware prototypes?

## Current Capabilities

- Parametric 2D crease-pattern construction and facet decomposition
- Rigid-folding simulation with loop-closure enforcement and collision checks
- Multi-unit Resch origami exploration across different unit counts
- Interactive web and tablet-oriented inspection workflow

## Future Directions

- Scale closed-loop rigid-folding solvers to larger and more complex multi-unit assemblies
- Benchmark candidate geometries using task metrics such as motion range, clearance, and folding efficiency
- Translate simulated kinematics into actuation trajectories and mechanical constraints for physical prototypes
- Validate origami-inspired mechanisms on physical hardware in narrow-space scenarios

## Research Summary

- [Read the research summary](Origami_Studio_Research_Summary.pdf)

## Keywords

Morphological Computation · Embodied Intelligence · Origami Robotics · Rigid Folding · Geometry-Driven Design
