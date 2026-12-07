import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import {
  detectInterUnitZeroThicknessCollisions,
  detectPanelFaceProximityCollisions,
  screenInterUnitSweptPanels,
  screenInterUnitSweptTriangles,
  screenZeroThicknessSweptPanels,
} from './interference';
import type { FacePanelInfo, FoldResult } from './foldTo3D';
import type { UnitConnection } from './connectionTable';
import { identityPose, type RigidPose } from './se3';

function foldWithPanels(facePanels: FacePanelInfo[]): FoldResult {
  return {
    positions: new Float32Array(),
    normals: new Float32Array(),
    indices: new Uint32Array(),
    faceIds: facePanels.map((panel) => panel.faceId),
    faceRanges: [],
    vertexPositions: new Map(),
    creaseEndpoints: new Map(),
    facePanels,
  };
}

function panel(faceId: string, midPlaneVerts: FacePanelInfo['midPlaneVerts']): FacePanelInfo {
  return {
    faceId,
    centroid: [0, 0, 0],
    normal: [0, 0, 1],
    midPlaneVerts,
    inPlaneRadius: 1,
  };
}

function modelWithTwoFaces(thickness = 0): OrigamiModel {
  const model = new OrigamiModel(thickness);
  const points = [
    model.addVertex(0, 0),
    model.addVertex(1, 0),
    model.addVertex(0, 1),
    model.addVertex(0, 0),
    model.addVertex(1, 0),
    model.addVertex(0, 1),
  ];
  model.addFace(points.slice(0, 3).map((point) => point.id), 'first');
  model.addFace(points.slice(3, 6).map((point) => point.id), 'second');
  return model;
}

describe('zero-thickness panel collision', () => {
  it('does not treat nearby disjoint mid-planes as collisions', () => {
    const model = modelWithTwoFaces(0.1);
    const result = foldWithPanels([
      panel('first', [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
      panel('second', [[0, 0, 0.01], [1, 0, 0.01], [0, 1, 0.01]]),
    ]);

    expect(detectPanelFaceProximityCollisions(model, result, true)).toEqual(new Set());
  });

  it('detects intersecting zero-thickness panels', () => {
    const model = modelWithTwoFaces();
    const result = foldWithPanels([
      panel('first', [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]),
      panel('second', [[0, -0.5, -1], [0, 0.5, 1], [0, 1, -1]]),
    ]);

    expect(detectPanelFaceProximityCollisions(model, result)).toEqual(
      new Set(['first', 'second']),
    );
  });

  it('does not fill the concave notch when testing panel intersections', () => {
    const model = modelWithTwoFaces();
    const uPanel: FacePanelInfo['midPlaneVerts'] = [
      [0, 0, 0], [3, 0, 0], [3, 3, 0], [2, 3, 0],
      [2, 1, 0], [1, 1, 0], [1, 3, 0], [0, 3, 0],
    ];
    const inNotch = [[1.4, 1.8, 0], [1.6, 1.8, 0], [1.5, 2.1, 0]] as const;
    const result = foldWithPanels([
      panel('first', uPanel),
      panel('second', inNotch),
    ]);

    expect(detectPanelFaceProximityCollisions(model, result, true)).toEqual(new Set());
  });

  it('proves swept AABB separation and leaves overlap as inconclusive', () => {
    const model = modelWithTwoFaces();
    const result = foldWithPanels([
      panel('first', [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
      panel('second', [[3, 0, 0], [4, 0, 0], [3, 1, 0]]),
    ]);

    expect(screenZeroThicknessSweptPanels(model, result, 0.2)).toEqual({
      separatedPairCount: 1,
      possiblePairs: [],
    });
    expect(screenZeroThicknessSweptPanels(model, result, 1.1).possiblePairs).toEqual([
      ['first', 'second'],
    ]);
  });
});

describe('inter-unit zero-thickness collision', () => {
  function setup() {
    const model = new OrigamiModel();
    const qA = model.addVertex(0, 0);
    const qB = model.addVertex(1, 0);
    const third = model.addVertex(0, 1);
    model.addFace([qA.id, qB.id, third.id], 'unit-face');
    const fold = foldWithPanels([
      panel('unit-face', [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
    ]);
    fold.vertexPositions.set(qA.id, [0, 0, 0]);
    fold.vertexPositions.set(qB.id, [1, 0, 0]);
    const contact: UnitConnection = {
      id: 'point-contact',
      unitA: 0,
      unitB: 1,
      slotA: 'q1',
      slotB: 'q2',
      kind: 'vertex-q',
      source: 'authored',
      flip: false,
    };
    const poses: RigidPose[] = [identityPose(), {
      rotation: [...identityPose().rotation],
      translation: [-1, 0, 0],
      center: [0, 0, 0],
    }];
    return { model, fold, qPointIds: [qA.id, qB.id], contact, poses };
  }

  it('allows a shared q point while retaining checks for the rest of each panel', () => {
    const { model, fold, qPointIds, contact, poses } = setup();

    expect(detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
    )).toEqual({
      checkedUnitPairCount: 1,
      collidingUnitPairs: [],
      collidingPanelPairs: [],
      maxQContactGap: 0,
    });
  });

  it('normalizes reverse-ordered connections to the collision pair orientation', () => {
    const { model, fold, qPointIds, contact, poses } = setup();
    const reverseContact: UnitConnection = {
      ...contact,
      unitA: 1,
      unitB: 0,
      slotA: contact.slotB,
      slotB: contact.slotA,
    };

    const report = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qPointIds,
      [reverseContact],
      1e-8,
    );
    expect(report.collidingUnitPairs).toEqual([]);
  });

  it('reports overlap extending beyond a valid q contact', () => {
    const { model, fold, qPointIds, contact, poses } = setup();
    poses[1] = {
      rotation: [
        -0.5, Math.sqrt(3) / 2, 0,
        -Math.sqrt(3) / 2, -0.5, 0,
        0, 0, 1,
      ],
      translation: [0.5, Math.sqrt(3) / 2, 0],
      center: [0, 0, 0],
    };

    const report = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
    );
    expect(report.maxQContactGap).toBeLessThan(1e-12);
    expect(report.collidingUnitPairs).toEqual([[0, 1]]);
  });

  it('does not exempt an edge-length coplanar overlap as a point contact', () => {
    const { model, fold, qPointIds, contact, poses } = setup();
    poses[1] = {
      rotation: [-1, 0, 0, 0, -1, 0, 0, 0, 1],
      translation: [1, 0, 0],
      center: [0, 0, 0],
    };

    const report = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
    );
    expect(report.maxQContactGap).toBeLessThan(1e-12);
    expect(report.collidingUnitPairs).toEqual([[0, 1]]);
  });

  it('reports a q-contact gap beyond tolerance as a collision', () => {
    const { model, fold, qPointIds, contact, poses } = setup();
    poses[1] = {
      ...poses[1]!,
      translation: [-1 + 1e-4, 0, 0],
    };

    const report = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
    );
    expect(report.maxQContactGap).toBeCloseTo(1e-4, 10);
    expect(report.collidingUnitPairs).toEqual([[0, 1]]);
  });

  it('detects overlap for a non-contacting unit pair', () => {
    const { model, fold, poses } = setup();
    poses[1] = identityPose();

    const report = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      [],
      [],
      1e-8,
    );
    expect(report.collidingUnitPairs).toEqual([[0, 1]]);
  });

  it('proves pairwise swept separation and leaves expanded overlap inconclusive', () => {
    const { fold, poses } = setup();
    poses[1] = {
      ...poses[1]!,
      translation: [3, 0, 0],
    };

    expect(screenInterUnitSweptPanels(fold, poses, 0.1)).toEqual({
      separatedUnitPairCount: 1,
      possibleUnitPairs: [],
    });
    expect(screenInterUnitSweptPanels(fold, poses, 1.1).possibleUnitPairs).toEqual([
      [0, 1],
    ]);
  });

  it('proves a q-point-only contact safe over the interval without exempting overlaps', () => {
    const { model, fold, qPointIds, contact, poses } = setup();
    const separatedContact = screenInterUnitSweptTriangles(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
      0,
    );
    expect(separatedContact.possibleUnitPairs).toEqual([]);
    expect(separatedContact.separatedUnitPairCount).toBe(1);

    poses[1] = {
      rotation: [
        -0.5, Math.sqrt(3) / 2, 0,
        -Math.sqrt(3) / 2, -0.5, 0,
        0, 0, 1,
      ],
      translation: [0.5, Math.sqrt(3) / 2, 0],
      center: [0, 0, 0],
    };
    const overlappingContact = screenInterUnitSweptTriangles(
      model,
      fold,
      poses,
      qPointIds,
      [contact],
      1e-8,
      0,
    );
    expect(overlappingContact.possibleUnitPairs).toEqual([[0, 1]]);
  });

  it('keeps a pair unresolved when its swept displacement envelope reaches a separated sample', () => {
    const { model, fold, poses } = setup();
    poses[1] = {
      ...poses[1]!,
      translation: [3, 0, 0],
    };
    const sweep = screenInterUnitSweptTriangles(
      model,
      fold,
      poses,
      [],
      [],
      1e-8,
      3,
    );
    expect(sweep.possibleUnitPairs).toEqual([[0, 1]]);
  });
});
