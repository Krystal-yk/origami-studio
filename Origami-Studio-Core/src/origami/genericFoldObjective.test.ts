import { describe, expect, it } from 'vitest';
import {
  createGenericSphericalPoseSeed,
  evaluateGenericFoldObjective,
  fitGenericUnitPoses,
} from './genericFoldObjective';
import { applyPose, type Vec3 } from './se3';

describe('generic fold objective', () => {
  it('measures equal-area cube faces from the shared center origin', () => {
    const qFaces: Vec3[][] = [
      [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]],
      [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]],
      [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]],
      [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]],
      [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
      [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]],
    ];
    const centers: Vec3[] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];

    const objective = evaluateGenericFoldObjective(qFaces, centers);

    expect(objective).not.toBeNull();
    expect(objective!.origin).toEqual([0, 0, 0]);
    expect(objective!.targetSolidAngle).toBeCloseTo((2 * Math.PI) / 3, 12);
    expect(objective!.maxSolidAngleResidual).toBeLessThan(1e-12);
    expect(objective!.maxRelativeCenterRadiusResidual).toBeLessThan(1e-12);
    expect(objective!.cost).toBeLessThan(1e-24);
  });

  it('penalizes unequal center radii and rejects incomplete or non-finite data', () => {
    const qLoops: Vec3[][] = [
      [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
      [[1, 1, 0], [-1, 1, 0], [0, 0, -1]],
    ];
    const centers: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 2, 0]];

    const objective = evaluateGenericFoldObjective(qLoops, centers);

    expect(objective).not.toBeNull();
    expect(objective!.maxRelativeCenterRadiusResidual).toBeGreaterThan(0);
    expect(objective!.cost).toBeGreaterThan(0);
    expect(evaluateGenericFoldObjective(qLoops, [[0, 0, 0]])).toBeNull();
    expect(evaluateGenericFoldObjective(
      [[[Number.NaN, 0, 0]], [[0, 0, 0]], [[0, 1, 0]]],
      [[1, 0, 0], [-1, 0, 0], [0, 1, 0]],
    )).toBeNull();
  });

  it.each([8, 12, 20])('seeds %i units across the sphere at equal center radius', (unitCount) => {
    const qLoop: Vec3[] = [[0, 6, 0], [6, 0, 0], [0, -6, 0], [-6, 0, 0]];
    const center: Vec3 = [0, 0, 0];
    const poses = createGenericSphericalPoseSeed(qLoop, center, unitCount);

    expect(poses).not.toBeNull();
    const objective = evaluateGenericFoldObjective(
      poses!.map((pose) => qLoop.map((point) => applyPose(point, pose))),
      poses!.map((pose) => applyPose(center, pose)),
    );

    expect(objective).not.toBeNull();
    expect(objective!.maxSolidAngleResidual).toBeLessThan(1e-8);
    expect(objective!.maxRelativeCenterRadiusResidual).toBeLessThan(1e-12);
    const centers = poses!.map((pose) => applyPose(center, pose));
    const [a, b, c, d] = centers;
    const ab: Vec3 = [b![0] - a![0], b![1] - a![1], b![2] - a![2]];
    const ac: Vec3 = [c![0] - a![0], c![1] - a![1], c![2] - a![2]];
    const ad: Vec3 = [d![0] - a![0], d![1] - a![1], d![2] - a![2]];
    const volume6 = Math.abs(
      (ab[1] * ac[2] - ab[2] * ac[1]) * ad[0]
      + (ab[2] * ac[0] - ab[0] * ac[2]) * ad[1]
      + (ab[0] * ac[1] - ab[1] * ac[0]) * ad[2],
    );
    expect(volume6).toBeGreaterThan(1e-6);
  });

  it.each([8, 12, 20])('fits a synthetic %i-unit cyclic q contact graph', (unitCount) => {
    const qLoop: Vec3[] = [[0, 6, 0], [6, 0, 0], [0, -6, 0], [-6, 0, 0]];
    const center: Vec3 = [0, 0, 0];
    const connections = Array.from({ length: unitCount }, (_, index) => ({
      id: `c${index + 1}`,
      unitA: index,
      slotA: 'q1',
      unitB: (index + 1) % unitCount,
      slotB: 'q2',
      kind: 'vertex-q' as const,
      source: 'authored' as const,
      flip: false,
    }));
    const fits = [0, 0.5].map((phase) => {
      const poses = createGenericSphericalPoseSeed(qLoop, center, unitCount, phase);
      return poses && fitGenericUnitPoses(
        Array.from({ length: unitCount }, () => qLoop),
        Array.from({ length: unitCount }, () => center),
        poses,
        connections,
      );
    }).filter((fit) => fit !== null);
    const fit = fits.sort((a, b) => a!.objective.cost - b!.objective.cost)[0];

    expect(fit).not.toBeNull();
    expect(fit!.maxContactGap).toBeLessThan(1e-8);
    expect(fit!.objective.maxSolidAngleResidual).toBeLessThan(1e-3);
    expect(fit!.objective.maxRelativeCenterRadiusResidual).toBeLessThan(1e-3);
  });

  it('keeps authored point contacts fitted while optimizing free unit poses', () => {
    const qLoop: Vec3[] = [
      [-1, -1, 0],
      [1, -1, 0],
      [1, 1, 0],
      [-1, 1, 0],
    ];
    const connection = (
      id: string,
      unitA: number,
      slotA: string,
      unitB: number,
      slotB: string,
    ) => ({
      id,
      unitA,
      slotA,
      unitB,
      slotB,
      kind: 'vertex-q' as const,
      source: 'authored' as const,
      flip: false,
    });

    const fit = fitGenericUnitPoses(
      [qLoop, qLoop, qLoop],
      [[0, 0, 1], [0, 0, 1], [0, 0, 1]],
      [
        { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [0, 0, 0], center: [0, 0, 0] },
        { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [2, 0, 0], center: [0, 0, 0] },
        { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [4, 0, 0], center: [0, 0, 0] },
      ],
      [
        connection('a', 0, 'q1', 1, 'q2'),
        connection('b', 1, 'q3', 2, 'q4'),
      ],
    );

    expect(fit).not.toBeNull();
    expect(fit!.maxContactGap).toBeLessThan(1e-8);
    expect(fit!.poses).toHaveLength(3);
    expect(fit!.objective.unitSolidAngles).toHaveLength(3);
  });

  it('fits a four-q six-unit cube contact graph from generic spherical seeds', () => {
    const qLoop: Vec3[] = [[0, 6, 0], [6, 0, 0], [0, -6, 0], [-6, 0, 0]];
    const pairs = [
      [2, 1, 4, 1], [2, 1, 6, 1], [4, 1, 6, 1],
      [1, 4, 4, 4], [1, 4, 6, 2], [4, 4, 6, 2],
      [2, 4, 4, 2], [2, 4, 5, 4], [4, 2, 5, 4],
      [1, 1, 4, 3], [1, 1, 5, 3], [4, 3, 5, 3],
      [2, 2, 3, 4], [2, 2, 6, 4], [3, 4, 6, 4],
      [1, 3, 3, 1], [1, 3, 6, 3], [3, 1, 6, 3],
      [2, 3, 3, 3], [2, 3, 5, 1], [3, 3, 5, 1],
      [1, 2, 3, 2], [1, 2, 5, 2], [3, 2, 5, 2],
    ];
    const connections = pairs.map(([unitA, pointA, unitB, pointB], index) => ({
      id: `cube-${index}`,
      unitA: unitA! - 1,
      slotA: `q${pointA}` as `q${number}`,
      unitB: unitB! - 1,
      slotB: `q${pointB}` as `q${number}`,
      kind: 'vertex-q' as const,
      source: 'authored' as const,
      flip: false,
    }));
    const genericSeeds = [0, 0.5].map((phase) =>
      createGenericSphericalPoseSeed(qLoop, [0, 0, 0], 6, phase),
    ).filter((seed) => seed !== null);
    const fits = genericSeeds.map((seed) => fitGenericUnitPoses(
      Array.from({ length: 6 }, () => qLoop),
      Array.from({ length: 6 }, () => [0, 0, 0]),
      seed!,
      connections,
    )).filter((fit) => fit !== null);
    const fit = fits.sort((a, b) => a!.objective.cost - b!.objective.cost)[0];

    expect(fit).not.toBeNull();
    expect(fit!.maxContactGap).toBeLessThan(1e-8);
    expect(fit!.objective.maxSolidAngleResidual).toBeLessThan(1e-3);
    expect(fit!.objective.maxRelativeCenterRadiusResidual).toBeLessThan(1e-3);
  });

});
