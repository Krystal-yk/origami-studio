import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import {
  buildFaceTopology,
  computeFaceNormal,
  computeLocalFaceNormals,
  facesForEdge,
  signedDihedralRad,
} from './faceTopology';
import type { Vec3 } from './se3';

function rotateX([x, y, z]: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [x, c * y - s * z, s * y + c * z];
}

function rotateZ([x, y, z]: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * x - s * y, s * x + c * y, z];
}

describe('stable face topology and local normals', () => {
  it('indexes adjacent faces by stable endpoint IDs and computes oriented normals', () => {
    const model = new OrigamiModel();
    model.addVertex(0, 0, 'a');
    model.addVertex(1, 0, 'b');
    model.addVertex(0, 1, 'c');
    model.addVertex(0, -1, 'd');
    model.addFace(['a', 'b', 'c'], 'face-a');
    model.addFace(['b', 'a', 'd'], 'face-b');
    const topology = buildFaceTopology(model);
    expect(facesForEdge(topology, 'a', 'b')).toEqual(['face-a', 'face-b']);
    expect(facesForEdge(topology, 'b', 'a')).toEqual(['face-a', 'face-b']);
    expect(computeLocalFaceNormals(model).get('face-a')?.normal).toEqual([0, 0, 1]);
    expect(computeLocalFaceNormals(model).get('face-b')?.normal).toEqual([0, 0, 1]);
  });

  it('measures signed positive/negative dihedrals and is invariant under rigid rotation', () => {
    const angle = 0.63;
    const normalA: Vec3 = [0, 0, 1];
    const positiveB = rotateX(normalA, angle);
    const negativeB = rotateX(normalA, -angle);
    const axis: Vec3 = [1, 0, 0];
    expect(signedDihedralRad(normalA, positiveB, axis)).toBeCloseTo(angle, 12);
    expect(signedDihedralRad(normalA, negativeB, axis)).toBeCloseTo(-angle, 12);
    expect(signedDihedralRad(
      rotateZ(normalA, 0.8),
      rotateZ(positiveB, 0.8),
      rotateZ(axis, 0.8),
    )).toBeCloseTo(angle, 12);
  });

  it('uses vertex winding for normal sign and preserves the corresponding signed angle', () => {
    const positions = new Map<string, Vec3>([
      ['a', [0, 0, 0]],
      ['b', [1, 0, 0]],
      ['c', [0, 1, 0]],
      ['d', [0, -1, 0]],
    ]);
    const angle = 0.63;
    positions.set('d', rotateX([0, -1, 0], angle));
    const normalA = computeFaceNormal({ id: 'a', vertexIds: ['a', 'b', 'c'] }, positions).normal!;
    const normalB = computeFaceNormal({ id: 'b', vertexIds: ['b', 'a', 'd'] }, positions).normal!;
    const reversedB = computeFaceNormal({ id: 'b-reversed', vertexIds: ['d', 'a', 'b'] }, positions).normal!;
    expect(signedDihedralRad(normalA, normalB, [1, 0, 0])).toBeCloseTo(angle, 12);
    const expectedReversed = Math.atan2(Math.sin(angle + Math.PI), Math.cos(angle + Math.PI));
    expect(signedDihedralRad(normalA, reversedB, [1, 0, 0])).toBeCloseTo(expectedReversed, 12);
  });

  it('uses each face panel coordinate set instead of shared global vertex positions', () => {
    const model = new OrigamiModel();
    model.addVertex(0, 0, 'a');
    model.addVertex(1, 0, 'b');
    model.addVertex(0, 1, 'c');
    model.addVertex(0, -1, 'd');
    model.addFace(['a', 'b', 'c'], 'face-a');
    model.addFace(['b', 'a', 'd'], 'face-b');
    const angle = 0.63;
    const globalPositions = new Map<string, Vec3>([
      ['a', [0, 0, 0]],
      ['b', [1, 0, 0]],
      ['c', [0, 1, 0]],
      ['d', [0, -1, 0]],
    ]);
    const facePositions = new Map<string, ReadonlyMap<string, Vec3>>([
      ['face-a', new Map([
        ['a', [0, 0, 0]],
        ['b', [1, 0, 0]],
        ['c', [0, 1, 0]],
      ])],
      ['face-b', new Map([
        ['b', [1, 0, 0]],
        ['a', [0, 0, 0]],
        ['d', rotateX([0, -1, 0], angle)],
      ])],
    ]);
    const normals = computeLocalFaceNormals(model, globalPositions, facePositions);
    const normalA = normals.get('face-a')?.normal;
    const normalB = normals.get('face-b')?.normal;
    expect(normalA).not.toBeNull();
    expect(normalB).not.toBeNull();
    expect(signedDihedralRad(normalA!, normalB!, [1, 0, 0])).toBeCloseTo(angle, 12);
  });

  it('marks repeated, missing, non-finite, and degenerate faces invalid without NaNs', () => {
    const vertices = new Map<string, Vec3>([
      ['a', [0, 0, 0]],
      ['b', [1, 0, 0]],
      ['c', [2, 0, 0]],
      ['bad', [Number.NaN, 0, 0]],
    ]);
    expect(computeFaceNormal({ id: 'repeat', vertexIds: ['a', 'b', 'a'] }, vertices).issue)
      .toBe('duplicate-vertices');
    expect(computeFaceNormal({ id: 'missing', vertexIds: ['a', 'b', 'absent'] }, vertices).issue)
      .toBe('missing-vertex');
    expect(computeFaceNormal({ id: 'nonfinite', vertexIds: ['a', 'b', 'bad'] }, vertices).issue)
      .toBe('non-finite-vertex');
    const degenerate = computeFaceNormal({ id: 'flat', vertexIds: ['a', 'b', 'c'] }, vertices);
    expect(degenerate.issue).toBe('degenerate');
    expect(degenerate.normal).toBeNull();
    expect(signedDihedralRad([0, 0, 0], [0, 0, 1], [1, 0, 0])).toBeNull();
  });
});
