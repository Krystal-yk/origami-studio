import { describe, expect, it } from 'vitest';
import type { FoldResult } from '../origami/foldTo3D';
import {
  assemblyDirections,
  buildArrayedFoldMesh,
  buildArrayedLineSegments,
  estimateFoldAxis,
  evaluateArrayedFold,
  getWeldedAssemblyMesh,
  inspectAssemblyTopology,
  identifyConnectingBorders,
  neighborUnitPairs,
  connectingHingeAngle,
} from './MultiUnitAssembler';
import {
  applyCenterSymmetricClosureAngles,
  closureDriveFraction,
  designFoldAmplitude,
} from '../origami/centerSymmetricClosure';
import { OrigamiModel } from '../origami/OrigamiModel';
import { stampReschUnit, stampRttMinimumUnit } from '../origami/shapes';
import { rebuildFaces } from '../origami/facetDetection';
import { foldTo3D } from '../origami/foldTo3D';
import { eulerShellInfo, type ReschUnitCount } from './TopologyPreset';
import { extractUnitRim, liftUnitRim } from '../origami/unitRim';

const COUNTS: ReschUnitCount[] = [2, 6, 8, 12, 20];

const triangleFold: FoldResult = {
  positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]),
  normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  indices: new Uint32Array([0, 1, 2]),
  faceIds: ['face-0'],
  faceRanges: [{ faceId: 'face-0', start: 0, count: 3 }],
  vertexPositions: new Map(),
  creaseEndpoints: new Map(),
  facePanels: [{
    faceId: 'face-0',
    centroid: [0, -1 / 3, 0],
    normal: [0, 0, 1],
    midPlaneVerts: [[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
    inPlaneRadius: 4 / 3,
  }],
};

describe('multi-unit topology directions', () => {
  for (const count of COUNTS) {
    it(`provides ${count} unique unit directions`, () => {
      const directions = assemblyDirections(count);
      expect(directions).toHaveLength(count);
      const unique = new Set(
        directions.map((v) => v.map((n) => n.toFixed(6)).join(',')),
      );
      expect(unique.size).toBe(count);
      for (const direction of directions) {
        expect(Math.hypot(...direction)).toBeCloseTo(1, 8);
      }
    });
  }
});

describe('active fold array pipeline', () => {
  it('derives the source orientation from folded panel normals', () => {
    expect(estimateFoldAxis(triangleFold)).toEqual([0, 0, 1]);
  });

  for (const count of COUNTS) {
    it(`duplicates the authored fold into a visible ${count}-unit array`, () => {
      const mesh = buildArrayedFoldMesh(triangleFold, count);
      expect(mesh.positions.length).toBe(triangleFold.positions.length * count);
      expect(mesh.indices.length).toBe(triangleFold.indices.length * count);

      const centroids = new Set<string>();
      for (let instance = 0; instance < count; instance++) {
        const offset = instance * triangleFold.positions.length;
        let x = 0, y = 0, z = 0;
        for (let v = 0; v < 3; v++) {
          x += mesh.positions[offset + v * 3];
          y += mesh.positions[offset + v * 3 + 1];
          z += mesh.positions[offset + v * 3 + 2];
        }
        centroids.add([x / 3, y / 3, z / 3].map((n) => n.toFixed(4)).join(','));
      }
      expect(centroids.size).toBe(count);

      const metrics = evaluateArrayedFold(triangleFold, count);
      expect(metrics.omegaTarget).toBeCloseTo((4 * Math.PI) / count, 10);
      expect(Number.isFinite(metrics.omegaGlobalResidual)).toBe(true);
      expect(Number.isFinite(metrics.radialEpsilon)).toBe(true);

      const lines = buildArrayedLineSegments(
        new Float32Array([-1, 0, 0, 1, 0, 0]),
        triangleFold.positions,
        count,
      );
      expect(lines.length).toBe(6 * count);
    });
  }

  it('places copies from in-plane radius, ignoring fold height', () => {
    const tallFold: FoldResult = {
      ...triangleFold,
      positions: new Float32Array([
        -1, -1, 0, 1, -1, 0, 0, 1, 0,
        -1, -1, 40, 1, -1, 40, 0, 1, 40,
      ]),
      normals: new Float32Array([
        0, 0, 1, 0, 0, 1, 0, 0, 1,
        0, 0, 1, 0, 0, 1, 0, 0, 1,
      ]),
      indices: new Uint32Array([0, 1, 2]),
    };
    const mesh = buildArrayedFoldMesh(tallFold, 6);
    const centroid = (instance: number) => {
      const offset = instance * tallFold.positions.length;
      let x = 0, y = 0, z = 0;
      const verts = tallFold.positions.length / 3;
      for (let v = 0; v < verts; v++) {
        x += mesh.positions[offset + v * 3];
        y += mesh.positions[offset + v * 3 + 1];
        z += mesh.positions[offset + v * 3 + 2];
      }
      return Math.hypot(x / verts, y / verts, z / verts);
    };
    expect(centroid(0)).toBeLessThan(4);
  });

  it('sums signed solid angle of the welded mid-plane from the origin', () => {
    const metrics = evaluateArrayedFold(triangleFold, 6);
    expect(metrics.omegaTotal).toBeGreaterThan(0);
    expect(metrics.omegaTotal).toBeLessThan(4 * Math.PI);
    expect(metrics.omegaGlobalResidual).toBeCloseTo(Math.abs(metrics.omegaTotal - 4 * Math.PI), 8);
  });

  it('keeps fallback array geometry separate from rigid closure evidence', () => {
    const fallbackMesh = buildArrayedFoldMesh(triangleFold, 2);
    const metrics = evaluateArrayedFold(triangleFold, 2, fallbackMesh);
    expect(fallbackMesh.indices.length).toBeGreaterThan(0);
    expect(metrics.closureEvidence).toBe('none');
    expect(metrics.isKinematicallyClosed).toBe(false);
  });
});

describe('welded assembly topology', () => {
  it('reports boundary edges on an open triangle array', () => {
    const welded = getWeldedAssemblyMesh(triangleFold, 6);
    const topology = inspectAssemblyTopology(welded);
    expect(welded.indices.length).toBeGreaterThan(0);
    expect(topology.boundaryEdgeCount).toBeGreaterThan(0);
    expect(topology.isWatertight).toBe(false);
  });

  it('arrays a stamped Resch unit into distinct copies around the origin', () => {
    const model = new OrigamiModel(0.05);
    stampReschUnit(model, { x: 0, y: 0 }, 10);
    rebuildFaces(model);
    const fold = foldTo3D(model, 0.15);
    const axis = estimateFoldAxis(fold);
    const mesh = buildArrayedFoldMesh(fold, 8, axis);
    expect(mesh.positions.length).toBe(fold.positions.length * 8);

    const centroids = new Set<string>();
    const verts = fold.positions.length / 3;
    for (let instance = 0; instance < 8; instance++) {
      let x = 0, y = 0, z = 0;
      for (let v = 0; v < verts; v++) {
        const offset = (instance * verts + v) * 3;
        x += mesh.positions[offset];
        y += mesh.positions[offset + 1];
        z += mesh.positions[offset + 2];
      }
      centroids.add([x / verts, y / verts, z / verts].map((n) => n.toFixed(3)).join(','));
    }
    expect(centroids.size).toBe(8);

    const metrics = evaluateArrayedFold(fold, 8, undefined, axis);
    expect(Number.isFinite(metrics.omegaTotal)).toBe(true);
    expect(Number.isFinite(metrics.radialEpsilon)).toBe(true);
  });
});

describe('center-symmetric connecting hinges', () => {
  it('pairs cube faces along 12 polyhedral edges', () => {
    expect(neighborUnitPairs(6)).toHaveLength(12);
    expect(connectingHingeAngle(6)).toBeCloseTo(Math.PI / 2, 5);
  });

  it('rewrites mountain/valley amplitudes to the solved closure angle', () => {
    const model = new OrigamiModel(0.05);
    stampReschUnit(model, { x: 0, y: 0 }, 10);
    rebuildFaces(model);
    const theta = applyCenterSymmetricClosureAngles(model, 8);
    expect(theta).toBeCloseTo(2 * Math.acos(1 - 2 / 8), 8);
    for (const crease of model.creases.values()) {
      if (crease.type === 'mountain') expect(crease.foldAngle).toBeCloseTo(Math.PI / 2, 8);
      if (crease.type === 'valley') expect(crease.foldAngle).toBeCloseTo(-Math.PI / 2, 8);
      if (crease.type === 'border') expect(crease.foldAngle).toBe(0);
    }
    const fraction = closureDriveFraction(8, designFoldAmplitude(model));
    expect(fraction).toBeGreaterThan(0.2);
    expect(fraction).toBeLessThan(0.99);
  });

  it('identifies border creases of neighbouring Resch copies as connecting hinges', () => {
    const model = new OrigamiModel(0.05);
    stampReschUnit(model, { x: 0, y: 0 }, 10);
    rebuildFaces(model);
    applyCenterSymmetricClosureAngles(model, 6);
    const fold = foldTo3D(model, 0.92);
    const axis = estimateFoldAxis(fold);
    const border: number[] = [];
    for (const crease of model.creases.values()) {
      if (crease.type !== 'border') continue;
      const ends = fold.creaseEndpoints.get(crease.id);
      if (ends) border.push(...ends.p1, ...ends.p2);
    }
    const identified = identifyConnectingBorders(
      new Float32Array(border),
      fold.positions,
      6,
      axis,
    );
    expect(identified.connectingEdgeCount).toBeGreaterThan(0);
    const metrics = evaluateArrayedFold(
      fold,
      6,
      undefined,
      axis,
      new Float32Array(border),
    );
    expect(metrics.connectingEdgeCount).toBe(identified.connectingEdgeCount);
    expect(metrics.connectingHingeAngle).toBeCloseTo(Math.PI / 2, 5);
  });
});

describe('2-unit mirror and N-unit centrosymmetry', () => {
  it('places 2 units as flip-then-mirror copies, not a plain z-mirror', () => {
    const mesh = buildArrayedFoldMesh(triangleFold, 2);
    const n = triangleFold.positions.length / 3;
    let maxXyDiff = 0;
    for (let v = 0; v < n; v++) {
      const a = v * 3;
      const b = (n + v) * 3;
      maxXyDiff = Math.max(
        maxXyDiff,
        Math.hypot(mesh.positions[a] - mesh.positions[b], mesh.positions[a + 1] - mesh.positions[b + 1]),
      );
    }
    expect(maxXyDiff).toBeGreaterThan(0.2);
  });

  it('adsorbs the 2-unit pair by cyclic point correspondence', () => {
    const cyclicMean = (mesh: ReturnType<typeof buildArrayedFoldMesh>) => {
      const n = triangleFold.positions.length / 3;
      const A = Array.from({ length: n }, (_, v) => [
        mesh.positions[v * 3],
        mesh.positions[v * 3 + 1],
        mesh.positions[v * 3 + 2],
      ] as [number, number, number]);
      const B = Array.from({ length: n }, (_, v) => [
        mesh.positions[(n + v) * 3],
        mesh.positions[(n + v) * 3 + 1],
        mesh.positions[(n + v) * 3 + 2],
      ] as [number, number, number]);
      let best = Infinity;
      for (let s = 0; s < n; s++) {
        let sum = 0;
        for (let i = 0; i < n; i++) {
          const j = (i + s) % n;
          sum += Math.hypot(A[i][0] - B[j][0], A[i][1] - B[j][1], A[i][2] - B[j][2]);
        }
        best = Math.min(best, sum / n);
      }
      return best;
    };
    const open = cyclicMean(buildArrayedFoldMesh(triangleFold, 2, [0, 0, 1], 0));
    const closed = cyclicMean(buildArrayedFoldMesh(triangleFold, 2, [0, 0, 1], 1));
    expect(closed).toBeLessThan(open);
    expect(closed).toBeGreaterThan(0.05);
  });

  it('uses inversion-closed axes for the 8-unit shell', () => {
    const dirs = assemblyDirections(8);
    let pairs = 0;
    const used = dirs.map(() => false);
    for (let i = 0; i < dirs.length; i++) {
      if (used[i]) continue;
      for (let j = i + 1; j < dirs.length; j++) {
        if (used[j]) continue;
        const s = Math.hypot(
          dirs[i][0] + dirs[j][0],
          dirs[i][1] + dirs[j][1],
          dirs[i][2] + dirs[j][2],
        );
        if (s < 1e-6) {
          used[i] = used[j] = true;
          pairs += 1;
          break;
        }
      }
    }
    expect(pairs).toBe(4);
  });
});

describe('array adsorb', () => {
  const triangleOutline = new Float32Array([
    -1, -1, 0, 1, -1, 0,
    1, -1, 0, 0, 1, 0,
    0, 1, 0, -1, -1, 0,
  ]);

  function instanceSegs(lines: Float32Array, count: number) {
    const per = lines.length / count;
    return Array.from({ length: count }, (_, instance) => {
      const segs: Array<{ a: [number, number, number]; b: [number, number, number] }> = [];
      const offset = instance * per;
      for (let i = 0; i + 5 < per; i += 6) {
        segs.push({
          a: [lines[offset + i], lines[offset + i + 1], lines[offset + i + 2]],
          b: [lines[offset + i + 3], lines[offset + i + 4], lines[offset + i + 5]],
        });
      }
      return segs;
    });
  }

  function endpointGap(
    a: { a: [number, number, number]; b: [number, number, number] },
    b: { a: [number, number, number]; b: [number, number, number] },
  ) {
    const d = (p: [number, number, number], q: [number, number, number]) =>
      Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    return Math.min(
      d(a.a, b.a) + d(a.b, b.b),
      d(a.a, b.b) + d(a.b, b.a),
    );
  }

  function meanBestNeighborEdgeGap(lines: Float32Array, count: ReschUnitCount) {
    const instances = instanceSegs(lines, count);
    const pairs = neighborUnitPairs(count);
    let sum = 0;
    for (const [ia, ib] of pairs) {
      let best = Infinity;
      for (const sa of instances[ia]) {
        for (const sb of instances[ib]) {
          best = Math.min(best, endpointGap(sa, sb));
        }
      }
      sum += best;
    }
    return sum / pairs.length;
  }

  it('snaps neighbouring outline edges together instead of only shrinking radius', () => {
    const open = buildArrayedLineSegments(
      triangleOutline,
      triangleFold.positions,
      8,
      [0, 0, 1],
      0,
      triangleOutline,
      triangleFold.indices,
    );
    const closed = buildArrayedLineSegments(
      triangleOutline,
      triangleFold.positions,
      8,
      [0, 0, 1],
      1,
      triangleOutline,
      triangleFold.indices,
    );
    const openGap = meanBestNeighborEdgeGap(open, 8);
    const closedGap = meanBestNeighborEdgeGap(closed, 8);
    expect(closedGap).toBeLessThan(openGap * 0.45);
    expect(closedGap).toBeLessThan(0.35);
  });

  it('arrays the 30-60-90 RTT unit without adding pentagons', () => {
    const model = new OrigamiModel(0.05);
    stampRttMinimumUnit(model, { x: 0, y: 0 }, 20);
    rebuildFaces(model);
    expect(model.vertices.size).toBe(6);
    expect(model.faces.size).toBe(4);
    const fold = foldTo3D(model, 0.2);
    const mesh = buildArrayedFoldMesh(fold, 8, estimateFoldAxis(fold), 1);
    expect(mesh.positions.length).toBe(fold.positions.length * 8);
  });
});

describe('20-unit icosahedral Euler and edge fits', () => {
  it('closes χ=2 with 20 triangles and no extra tiles on the unit', () => {
    const info = eulerShellInfo(20);
    expect(info.polyhedron).toBe('icosahedron');
    expect(info.faces).toBe(20);
    expect(info.vertices).toBe(12);
    expect(info.edges).toBe(30);
    expect(info.chi).toBe(2);
    expect(info.neighborsPerUnit).toBe(3);
    expect(info.extraTilesOnUnit).toBe(false);
  });

  it('pairs named exterior arrays a↔a or b↔b of neighbouring RTT units', () => {
    const model = new OrigamiModel(0.05);
    stampRttMinimumUnit(model, { x: 0, y: 0 }, 20);
    rebuildFaces(model);
    applyCenterSymmetricClosureAngles(model, 20);
    const fold = foldTo3D(model, 0.22);
    const axis = estimateFoldAxis(fold);
    const rim = extractUnitRim(model);
    expect(rim).not.toBeNull();
    const lifted = liftUnitRim(model, rim!, fold);
    expect(lifted).not.toBeNull();
    expect(lifted!.edges.map((e) => e.slot).sort()).toEqual(['a1', 'a2', 'a3', 'b1', 'b2', 'b3']);

    const identified = identifyConnectingBorders(
      new Float32Array(0),
      fold.positions,
      20,
      axis,
      undefined,
      1,
      fold.indices,
      lifted,
    );
    expect(identified.connectingEdgeCount).toBe(30);
    expect(identified.edgeFits).toHaveLength(30);
    for (const fit of identified.edgeFits) {
      expect(fit.kind === 'a' || fit.kind === 'b').toBe(true);
      expect(fit.slotA?.[0]).toBe(fit.kind);
      expect(fit.slotB?.[0]).toBe(fit.kind);
      expect(fit.unitA).not.toBe(fit.unitB);
    }

    const atRest = identifyConnectingBorders(
      new Float32Array(0),
      fold.positions,
      20,
      axis,
      undefined,
      0,
      fold.indices,
      lifted,
    );
    expect(atRest.connectingEdgeCount).toBe(30);
    expect(atRest.edgeFits.every((f) => f.slotA && f.slotB)).toBe(true);
  });

  it('fits 2 units by cyclic q1–q3 correspondence', () => {
    const model = new OrigamiModel(0.05);
    stampRttMinimumUnit(model, { x: 0, y: 0 }, 20);
    rebuildFaces(model);
    const fold = foldTo3D(model, 0.22);
    const lifted = liftUnitRim(model, extractUnitRim(model)!, fold);
    const identified = identifyConnectingBorders(
      new Float32Array(0),
      fold.positions,
      2,
      estimateFoldAxis(fold),
      undefined,
      1,
      fold.indices,
      lifted,
    );
    expect(identified.connectingEdgeCount).toBe(3);
    expect(identified.edgeFits.every((f) => f.kind === 'q')).toBe(true);
    expect(identified.edgeFits.map((f) => f.slotA).sort()).toEqual(['q1', 'q2', 'q3']);
  });
});
