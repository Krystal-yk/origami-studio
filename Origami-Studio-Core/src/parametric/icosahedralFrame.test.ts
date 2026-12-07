import { describe, expect, it } from 'vitest';
import { applyMat3 } from '../origami/se3';
import { foldPentagonFromTheta } from '../origami/pentagonalReschKinematics';
import { kabschAlign } from '../origami/reschUnitKinematics';
import {
  alignPentagonRadialPose,
  icosahedronFrameField,
  sandwichTrianglePose,
} from './MultiUnitAssembler';

describe('icosahedral frame field', () => {
  it('extracts 12 vertices and 20 face centers with 5-valent stars', () => {
    const edge = 20;
    const field = icosahedronFrameField(edge);
    expect(field.vertices).toHaveLength(12);
    expect(field.faceCenters).toHaveLength(20);
    expect(field.vertexFaces).toHaveLength(12);
    expect(field.faceVertices).toHaveLength(20);
    expect(field.vertexFaces.every((fs) => fs.length === 5)).toBe(true);
    expect(field.faceVertices.every((vs) => vs.length === 3)).toBe(true);
    const valence = new Array(12).fill(0);
    for (const vs of field.faceVertices) {
      for (const v of vs) valence[v] += 1;
      expect(Math.hypot(
        field.vertices[vs[0]][0] - field.vertices[vs[1]][0],
        field.vertices[vs[0]][1] - field.vertices[vs[1]][1],
        field.vertices[vs[0]][2] - field.vertices[vs[1]][2],
      )).toBeCloseTo(edge, 6);
    }
    expect(valence.every((c) => c === 5)).toBe(true);
    const r0 = Math.hypot(...field.vertices[0]);
    for (const v of field.vertices) {
      expect(Math.hypot(...v)).toBeCloseTo(r0, 9);
    }
    let min = Infinity;
    for (let i = 0; i < 12; i++) {
      for (let j = i + 1; j < 12; j++) {
        const d = Math.hypot(
          field.vertices[i][0] - field.vertices[j][0],
          field.vertices[i][1] - field.vertices[j][1],
          field.vertices[i][2] - field.vertices[j][2],
        );
        if (d > 1 && d < min) min = d;
      }
    }
    expect(min).toBeCloseTo(edge, 6);
  });

  it('aligns a pentagon star axis to the vertex radial and phases flaps to face centers', () => {
    const field = icosahedronFrameField(20);
    const frame = foldPentagonFromTheta(20, [0.3, 0.3, 0.3, 0.3, 0.3], 4);
    const k = 0;
    const centers = field.vertexFaces[k].map((f) => field.faceCenters[f]);
    const placed = alignPentagonRadialPose([...frame.q], field.vertices[k], centers);
    const axis = applyMat3(placed.pose.rotation, [0, 0, 1]);
    const radial = field.vertexNormals[k];
    const align = Math.abs(
      axis[0] * radial[0] + axis[1] * radial[1] + axis[2] * radial[2],
    );
    expect(align).toBeGreaterThan(0.999);
    expect(placed.pose.translation).toEqual(field.vertices[k]);
    expect(placed.alignment).toBeGreaterThan(0.3);
  });

  it('sandwiches three triangle q slots onto three target tips by Kabsch', () => {
    const src: Array<[number, number, number]> = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const R = [0, -1, 0, 1, 0, 0, 0, 0, 1];
    const t: [number, number, number] = [3, -2, 5];
    const dst = src.map((p) => [
      R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0],
      R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1],
      R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2],
    ] as [number, number, number]);
    const sandwich = sandwichTrianglePose(src, dst);
    expect(sandwich.residual).toBeLessThan(1e-12);
    const fit = kabschAlign(src, dst);
    expect(fit.residual).toBeLessThan(1e-12);
  });
});
