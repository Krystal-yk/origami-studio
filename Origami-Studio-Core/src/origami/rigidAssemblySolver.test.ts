import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { traceRigidFoldPath } from './rigidFoldPathSolver';
import { alphaC, COMPACT_OMEGA_T } from './alphaDrive';
import { makeDiagnosticRttModel, diagnoseUnit } from './geometryDiagnostics';
import { inverseDriveForSolidAngle, platonicSolidAngle } from './reschUnitKinematics';
import {
  buildPointContactLoopConnectionTable,
  buildRuleBasedConnectionTable,
  inferPointAssemblyTemplate,
  inspectConnectionGraph,
  snapshotGreedyConnectionTable,
} from './connectionTable';
import {
  DIAG_TOL,
  createAssemblyPoseCacheEntry,
  createRigidAssemblyPoseCacheKey,
  deriveClosureEvidence,
  isUsableAssemblyPreview,
  makeIncompatibleTable,
  measureAssemblyPoseContinuity,
  readCompatibleAssemblyPoseCache,
  connectionResiduals,
  solveRigidAssembly,
} from './rigidAssemblySolver';
import { add, applyMat3, cross, det3, dot, identityPose, normalise, scale, sub } from './se3';
import { buildFaceTopology, facesForEdge } from './faceTopology';
import { foldUnitKinematic } from './unitKinematics';
import { extractUnitRim, liftUnitRim, rimEdgeVertexIds } from './unitRim';
import { foldTo3DCore } from './foldTo3D';
import {
  certifyAnalyticTrianglePointConstruction,
  certifyAnalyticTrianglePointPath,
  certifyTwentyUnitPointAssembly,
} from './intervalPointAssembly';
import { realizeConstraints } from './constraintEntities';

function rotationAroundAxis(axis: [number, number, number], angle: number): number[] {
  const [x, y, z] = normalise(axis);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  return [
    t * x * x + c, t * x * y - s * z, t * x * z + s * y,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c,
  ];
}

function poseRotatingAround(rotation: number[], pivot: [number, number, number]) {
  const rotatedPivot = applyMat3(rotation, pivot);
  return {
    rotation,
    translation: [
      pivot[0] - rotatedPivot[0],
      pivot[1] - rotatedPivot[1],
      pivot[2] - rotatedPivot[2],
    ] as [number, number, number],
    center: [0, 0, 0] as [number, number, number],
  };
}

describe('alphaC formula anchors', () => {
  it('matches the three reference poses', () => {
    expect(alphaC(0)).toBeCloseTo(0, 10);
    expect(alphaC(COMPACT_OMEGA_T)).toBeCloseTo(Math.PI / 3, 10);
    expect(alphaC(Math.PI)).toBeCloseTo(Math.PI / 2, 10);
  });
});

describe('assembly closure evidence and preview state', () => {
  const completeEvidence = {
    topologyVerified: true,
    rigidConstraintsSatisfied: true,
    loopConstraintsSatisfied: true,
    collisionFree: true,
  };

  it('requires every independent evidence flag for complete closure', () => {
    expect(deriveClosureEvidence({ residualClosed: true, ...completeEvidence })).toMatchObject({
      closureEvidence: 'closed',
      isKinematicallyClosed: true,
      cadReadiness: 'theoretically-verified',
    });

    for (const flag of Object.keys(completeEvidence) as Array<keyof typeof completeEvidence>) {
      const evidence = { ...completeEvidence, [flag]: false };
      const derived = deriveClosureEvidence({ residualClosed: true, ...evidence });
      expect(derived.closureEvidence).not.toBe('closed');
      expect(derived.isKinematicallyClosed).toBe(false);
    }

    const insufficientResidual = deriveClosureEvidence({ residualClosed: false, ...completeEvidence });
    expect(insufficientResidual.closureEvidence).not.toBe('closed');
    expect(insufficientResidual.isKinematicallyClosed).toBe(false);

  });

  it('keeps spherical coverage evidence separate from point-contact kinematic closure', () => {
    const derived = deriveClosureEvidence({
      residualClosed: true,
      ...completeEvidence,
      omegaRigidClosed: false,
    });
    expect(derived.isKinematicallyClosed).toBe(true);
    expect(derived.closureEvidence).toBe('closed');
  });

  it('keeps an accepted intermediate rigid pose previewable without closure evidence', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: COMPACT_OMEGA_T, table });
    const intermediate = {
      ...solved,
      diagnostics: {
        ...solved.diagnostics,
        closureEvidence: 'none' as const,
        isKinematicallyClosed: false,
      },
    };
    expect(isUsableAssemblyPreview(intermediate, 2)).toBe(true);
    const invalidTransform = {
      ...intermediate,
      poses: intermediate.poses.map((pose, index) => index === 0
        ? { ...pose, rotation: new Array<number>(9).fill(0) }
        : pose),
    };
    expect(isUsableAssemblyPreview(invalidTransform, 2)).toBe(false);

    const failed = {
      ...intermediate,
      diagnostics: {
        ...intermediate.diagnostics,
        solver: { ...intermediate.diagnostics.solver, ok: false, status: 'incompatible' as const },
      },
    };
    expect(isUsableAssemblyPreview(failed, 2)).toBe(false);
    expect(isUsableAssemblyPreview({ ...intermediate, poses: intermediate.poses.slice(0, 1) }, 2)).toBe(false);
  });
});

describe('declared joint residual semantics', () => {
  it('keeps a point joint to one point and leaves the adjacent edge unconstrained', () => {
    const { model } = makeDiagnosticRttModel(20);
    const rim = extractUnitRim(model);
    expect(rim).not.toBeNull();
    const lifted = liftUnitRim(model, rim!, foldUnitKinematic(model, 0));
    expect(lifted).not.toBeNull();
    const base = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const pointTable = {
      ...base,
      connections: [{ ...base.connections[0], kind: 'vertex-q' as const, slotA: 'q1' as const, slotB: 'q1' as const }],
    };
    const pointPose = poseRotatingAround(rotationAroundAxis([0, 0, 1], 0.7), lifted!.q[0]);
    const poses = [identityPose(), pointPose];
    const pointResidual = connectionResiduals(pointTable, lifted!, poses);
    expect(pointResidual).toHaveLength(3);
    expect(Math.hypot(...pointResidual)).toBeLessThan(1e-10);

    const edgeTable = {
      ...base,
      connections: [{ ...base.connections[0], kind: 'edge-a' as const, slotA: 'a1' as const, slotB: 'a1' as const, flip: false }],
    };
    expect(Math.hypot(...connectionResiduals(edgeTable, lifted!, poses))).toBeGreaterThan(1e-3);

    const sharedEdgeTable = {
      ...base,
      connections: [{
        ...base.connections[0],
        kind: 'shared-edge' as const,
        slotA: 'a1' as const,
        slotB: 'a1' as const,
        flip: false,
      }],
    };
    expect(connectionResiduals(sharedEdgeTable, lifted!, [identityPose(), identityPose()])).toHaveLength(6);
  });

  it('allows an edge hinge to rotate about its matched axis', () => {
    const { model } = makeDiagnosticRttModel(20);
    const rim = extractUnitRim(model);
    expect(rim).not.toBeNull();
    const lifted = liftUnitRim(model, rim!, foldUnitKinematic(model, 0));
    expect(lifted).not.toBeNull();
    const edge = lifted!.edges.find((candidate) => candidate.slot === 'a1')!;
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const hingeTable = {
      ...table,
      connections: [{
        ...table.connections[0],
        kind: 'edge-a' as const,
        slotA: 'a1' as const,
        slotB: 'a1' as const,
        flip: false,
      }],
    };
    const rotation = rotationAroundAxis(sub(edge.b, edge.a), 0.7);
    const poses = [identityPose(), poseRotatingAround(rotation, edge.a)];
    expect(Math.hypot(...connectionResiduals(hingeTable, lifted!, poses))).toBeLessThan(1e-9);

    const targetedHingeTable = {
      ...hingeTable,
      connections: hingeTable.connections.map((connection) => ({ ...connection, restHingeRad: Math.PI / 2 })),
    };
    const targeted = solveRigidAssembly({
      model,
      unitCount: 2,
      omegaT: COMPACT_OMEGA_T,
      table: targetedHingeTable,
    });
    expect(Number.isFinite(targeted.diagnostics.maxHingeError)).toBe(true);
    expect(targeted.diagnostics.connections[0].currentHingeRad).not.toBeNull();
    expect(targeted.diagnostics.connections[0].referenceHingeRad).toBe(Math.PI / 2);
    expect(targeted.diagnostics.connections[0].targetHingeRad).toBeNull();
    expect(targeted.diagnostics.connections[0].hingeError).toBeGreaterThan(0);
    expect(targeted.diagnostics.connections[0].hingeGeometryStatus).toBe('valid');
    const edgeIds = rimEdgeVertexIds(rim!, 'a1')!;
    const adjacentFaces = facesForEdge(buildFaceTopology(model), edgeIds[0], edgeIds[1]);
    expect(targeted.diagnostics.connections[0].hingeFaceIds)
      .toEqual([adjacentFaces[0], adjacentFaces[0]]);
    const unreferenced = solveRigidAssembly({
      model,
      unitCount: 2,
      omegaT: COMPACT_OMEGA_T,
      table: hingeTable,
    });
    expect(targeted.diagnostics.solver.residualCount).toBe(unreferenced.diagnostics.solver.residualCount);
    expect(targeted.diagnostics.solver.residualNorm).toBeCloseTo(unreferenced.diagnostics.solver.residualNorm, 12);
  });
});

describe('rigid pose warm-start cache compatibility', () => {
  it('keys model content and connection semantics, not object references', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const originalKey = createRigidAssemblyPoseCacheKey(model, 2, table, false);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: 0, table });
    const cacheEntry = createAssemblyPoseCacheEntry(solved, originalKey, 2);
    expect(cacheEntry).not.toBeNull();

    const clonedModelKey = createRigidAssemblyPoseCacheKey(model.clone(), 2, table, false);
    expect(clonedModelKey).toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, clonedModelKey, 2)).toHaveLength(2);

    const recreatedTableKey = createRigidAssemblyPoseCacheKey(model, 2, {
      ...table,
      connections: table.connections.map((connection) => ({ ...connection })),
    }, false);
    expect(recreatedTableKey).toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, recreatedTableKey, 2)).toHaveLength(2);

    const reorderedPropertiesKey = createRigidAssemblyPoseCacheKey(model, 2, {
      ...table,
      connections: table.connections.map((connection) => (
        Object.fromEntries(Object.entries(connection).reverse()) as typeof connection
      )),
    }, false);
    expect(reorderedPropertiesKey).toBe(originalKey);

    const changedConnectionTable = {
      ...table,
      connections: table.connections.map((connection, index) => index === 0
        ? { ...connection, flip: !connection.flip }
        : { ...connection }),
    };
    const changedConnectionKey = createRigidAssemblyPoseCacheKey(model, 2, changedConnectionTable, false);
    expect(changedConnectionKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedConnectionKey, 2)).toBeNull();
    const heterogeneousKey = createRigidAssemblyPoseCacheKey(model, 2, table, true);
    expect(heterogeneousKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, heterogeneousKey, 2)).toBeNull();
    expect(createRigidAssemblyPoseCacheKey(model, 8, table, false)).not.toBe(originalKey);

    const relatedConstraintModel = model.clone();
    const [vertexA, vertexB] = [...relatedConstraintModel.vertices.keys()];
    relatedConstraintModel.addClosedLoopWeld(vertexA, vertexB, 0.6);
    const changedConstraintKey = createRigidAssemblyPoseCacheKey(relatedConstraintModel, 2, table, false);
    expect(changedConstraintKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedConstraintKey, 2)).toBeNull();

    const motorModel = model.clone();
    const creaseId = motorModel.creases.keys().next().value!;
    motorModel.addMotor(creaseId, Math.PI / 3);
    const changedMotorKey = createRigidAssemblyPoseCacheKey(motorModel, 2, table, false);
    expect(changedMotorKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedMotorKey, 2)).toBeNull();

    const groupModel = model.clone();
    const groupCreaseId = groupModel.creases.keys().next().value!;
    const group = groupModel.addGroup('warm-start test', [groupCreaseId]);
    groupModel.setGroupMaster(group.id, 0.8);
    const changedGroupKey = createRigidAssemblyPoseCacheKey(groupModel, 2, table, false);
    expect(changedGroupKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedGroupKey, 2)).toBeNull();

    const topologyModel = model.clone();
    topologyModel.addFace([...topologyModel.vertices.keys()].slice(0, 3), 'cache-test-face');
    const changedTopologyKey = createRigidAssemblyPoseCacheKey(topologyModel, 2, table, false);
    expect(changedTopologyKey).not.toBe(originalKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedTopologyKey, 2)).toBeNull();

    const inPlaceModel = model.clone();
    const inPlaceKey = createRigidAssemblyPoseCacheKey(inPlaceModel, 2, table, false);
    const vertex = inPlaceModel.vertices.values().next().value;
    vertex.x += 0.25;
    const changedInPlaceKey = createRigidAssemblyPoseCacheKey(inPlaceModel, 2, table, false);
    expect(changedInPlaceKey).not.toBe(inPlaceKey);
    expect(readCompatibleAssemblyPoseCache(cacheEntry, changedInPlaceKey, 2)).toBeNull();
  });

  it('reuses a valid solved pose on a changed drive frame', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const key = createRigidAssemblyPoseCacheKey(model, 2, table, false);
    const first = solveRigidAssembly({ model, unitCount: 2, omegaT: 0, table });
    const entry = createAssemblyPoseCacheEntry(first, key, 2);
    expect(entry).not.toBeNull();

    const nextOmegaT = COMPACT_OMEGA_T / 2;
    const warmStart = readCompatibleAssemblyPoseCache(entry, key, 2);
    expect(warmStart).toHaveLength(2);
    const next = solveRigidAssembly({ model, unitCount: 2, omegaT: nextOmegaT, table, initPoses: warmStart });
    expect(next.diagnostics.solver.continuationSteps).toBe(1);
    expect(createRigidAssemblyPoseCacheKey(model, 2, table, false)).toBe(key);
  });

  it('does not cache failed, partial, non-finite, or non-rigid poses', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const key = createRigidAssemblyPoseCacheKey(model, 2, table, false);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: COMPACT_OMEGA_T, table });
    expect(createAssemblyPoseCacheEntry(solved, key, 2)).not.toBeNull();

    const failed = {
      ...solved,
      diagnostics: {
        ...solved.diagnostics,
        solver: { ...solved.diagnostics.solver, ok: false },
      },
    };
    expect(createAssemblyPoseCacheEntry(failed, key, 2)).toBeNull();
    expect(createAssemblyPoseCacheEntry({ ...solved, poses: solved.poses.slice(0, 1) }, key, 2)).toBeNull();

    const nonFinite = {
      ...solved,
      poses: solved.poses.map((pose, index) => index === 0
        ? { ...pose, translation: [Number.NaN, pose.translation[1], pose.translation[2]] as [number, number, number] }
        : pose),
    };
    expect(createAssemblyPoseCacheEntry(nonFinite, key, 2)).toBeNull();

    const nonRigid = {
      ...solved,
      poses: solved.poses.map((pose, index) => index === 0
        ? { ...pose, rotation: new Array<number>(9).fill(0) }
        : pose),
    };
    expect(createAssemblyPoseCacheEntry(nonRigid, key, 2)).toBeNull();
  });
});

describe('generic path-sample point assembly preview', () => {
  it('keeps point-loop preview contacts exact at the selected analytic drive', () => {
    const { model } = makeDiagnosticRttModel(20);
    const unitCount = 6;
    const table = buildPointContactLoopConnectionTable(model, unitCount);
    const solved = solveRigidAssembly({ model, unitCount, omegaT: COMPACT_OMEGA_T, table });

    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(
      solved.diagnostics.pointAssembly?.pointContactsClosed,
      JSON.stringify({
        table: table.verificationNote,
        pointAssembly: solved.diagnostics.pointAssembly,
      }),
    ).toBe(true);
    expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeLessThan(1e-8);
  });

  it('assembles the supplied local fold sample while keeping closure evidence seed-only', () => {
    const model = new OrigamiModel();
    model.assemblyPointCount = 3;
    const q1 = model.addVertex(0, 0);
    const q2 = model.addVertex(2, 0);
    const q3 = model.addVertex(1, Math.sqrt(3));
    const d = model.addVertex(1, -Math.sqrt(3));
    q1.rimRole = 'q1';
    q2.rimRole = 'q2';
    q3.rimRole = 'q3';
    model.addFace([q2.id, q1.id, d.id], 'root');
    model.addFace([q1.id, q2.id, q3.id], 'moving');
    const hinge = model.addCrease(q1.id, q2.id, 'mountain', 0);
    model.addCrease(q2.id, d.id, 'border');
    model.addCrease(d.id, q1.id, 'border');
    model.addCrease(q1.id, q3.id, 'border');
    model.addCrease(q3.id, q2.id, 'border');
    const path = traceRigidFoldPath(model, {
      groups: [{ id: 'drive', creaseIds: [hinge.id] }],
      driverGroupId: 'drive',
      driveAngles: [Math.PI / 3],
      maxStepRad: Math.PI / 3,
    });
    expect(path.status, path.message).toBe('completed');
    const foldSample = path.samples.at(-1)!.fold;

    for (const unitCount of [8, 20] as const) {
      const table = buildRuleBasedConnectionTable(model, unitCount, 0);
      const solved = solveRigidAssembly({
        model,
        unitCount,
        omegaT: 0,
        table,
        foldPoseOverride: foldSample,
      });
      const tracked = solveRigidAssembly({
        model,
        unitCount,
        omegaT: 0,
        table,
        initPoses: solved.poses,
        foldPoseOverride: foldSample,
      });

      expect(table.verification).toBe('verified');
      expect(solved.diagnostics.solver.status).toBe('point-seeded');
      expect(solved.diagnostics.pointAssembly?.unitFoldPoseVerified).toBe(true);
      expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
      expect(solved.diagnostics.closureEvidence).toBe('residuals-pass');
      expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
      expect(solved.mesh.positions).toHaveLength(foldSample.positions.length * unitCount);
      expect(tracked.diagnostics.pointAssembly?.poseWarmStartAccepted).toBe(true);
      expect(measureAssemblyPoseContinuity(solved.poses, tracked.poses)).toMatchObject({
        unitCount,
        maxOriginDisplacement: 0,
        maxRotationStepRad: 0,
        parityChangedUnits: 0,
      });
    }
    const table20 = buildRuleBasedConnectionTable(model, 20, 0);
    const firstSample = path.samples[0]!.fold;
    const firstAssembly = solveRigidAssembly({
      model,
      unitCount: 20,
      omegaT: 0,
      table: table20,
      foldPoseOverride: firstSample,
    });
    const nextAssembly = solveRigidAssembly({
      model,
      unitCount: 20,
      omegaT: 0,
      table: table20,
      initPoses: firstAssembly.poses,
      foldPoseOverride: foldSample,
    });
    expect(nextAssembly.diagnostics.pointAssembly?.poseWarmStartAccepted).toBe(false);
    expect(nextAssembly.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
    expect(measureAssemblyPoseContinuity(firstAssembly.poses, nextAssembly.poses)?.maxRotationStepRad)
      .toBeGreaterThan(0);

    let sequencePoses: ReturnType<typeof solveRigidAssembly>['poses'] | null = null;
    let sequenceQPointOrders: number[][] | undefined;
    let sequenceSteps = 0;
    for (const sample of path.samples) {
      const sequenceAssembly = solveRigidAssembly({
        model,
        unitCount: 20,
        omegaT: 0,
        table: table20,
        initPoses: sequencePoses ?? undefined,
        referenceQPointOrders: sequenceQPointOrders,
        foldPoseOverride: sample.fold,
      });
      expect(sequenceAssembly.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
      if (sequenceQPointOrders) {
        expect(sequenceAssembly.diagnostics.pointAssembly?.faceQPointOrders).toEqual(sequenceQPointOrders);
      }
      if (sequencePoses) {
        expect(measureAssemblyPoseContinuity(sequencePoses, sequenceAssembly.poses)).not.toBeNull();
        sequenceSteps++;
      }
      sequencePoses = sequenceAssembly.poses;
      sequenceQPointOrders = sequenceAssembly.diagnostics.pointAssembly?.faceQPointOrders;
    }
    expect(sequenceSteps).toBe(path.samples.length - 1);
    expect(model.getCrease(hinge.id)?.foldAngle).toBe(0);
  });
});

describe('assembly pose continuity diagnostics', () => {
  it('measures rigid translation, rotation, and parity changes', () => {
    const before = identityPose();
    const after = {
      rotation: rotationAroundAxis([0, 0, 1], Math.PI / 3),
      translation: [1, 0, 0] as [number, number, number],
      center: [0, 0, 0] as [number, number, number],
    };
    expect(measureAssemblyPoseContinuity([before], [after])).toMatchObject({
      unitCount: 1,
      maxOriginDisplacement: 1,
      parityChangedUnits: 0,
      possibleBranchJump: false,
    });
    expect(measureAssemblyPoseContinuity([before], [after])?.maxRotationStepRad)
      .toBeCloseTo(Math.PI / 3, 12);
    const correspondence = [[0, 1, 2]];
    expect(measureAssemblyPoseContinuity(
      [before],
      [after],
      correspondence,
      correspondence,
    )?.qPointCorrespondencePreserved).toBe(true);
    expect(measureAssemblyPoseContinuity(
      [before],
      [after],
      correspondence,
      [[1, 0, 2]],
    )).toMatchObject({
      qPointCorrespondencePreserved: false,
      possibleBranchJump: true,
    });

    const reflection = {
      ...before,
      rotation: [-1, 0, 0, 0, 1, 0, 0, 0, 1],
    };
    expect(measureAssemblyPoseContinuity([before], [reflection])).toMatchObject({
      parityChangedUnits: 1,
      maxRotationStepRad: Math.PI,
      possibleBranchJump: true,
    });
  });
});

describe('RTT unit rigidity', () => {
  it('keeps triangle edge lengths and shared vertices at compact', () => {
    const { model } = makeDiagnosticRttModel(20);
    const u = diagnoseUnit(model, COMPACT_OMEGA_T);
    expect(u.faceCount).toBe(4);
    expect(u.rigidTree).toBe(true);
    expect(u.maxRelEdgeError).toBeLessThan(1e-12);
    expect(u.maxSharedSplit).toBeLessThan(1e-12);
    expect(u.maxInteriorAngleError).toBeLessThan(1e-9);
  });
});

describe('2U rigid assembly', () => {
  it('registers three q points with an opposed proper pose', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    expect(table.unit1Flipped).toBe(false);
    expect(table.unit1Mirrored).toBe(false);
    expect(table.chirality?.permutation).toEqual([0, 2, 1]);
    expect(table.connections.map((c) => `${c.slotA}-${c.slotB}`)).toEqual([
      'q1-q1',
      'q2-q3',
      'q3-q2',
    ]);
    const poses = [0, COMPACT_OMEGA_T / 2, COMPACT_OMEGA_T];
    let prev = null as ReturnType<typeof solveRigidAssembly> | null;
    for (const wt of poses) {
      const solved = solveRigidAssembly({
        model,
        unitCount: 2,
        omegaT: wt,
        table,
        initPoses: prev?.poses,
      });
      expect(solved.table.connections).toEqual(table.connections);
      const rim = extractUnitRim(model)!;
      const lifted = liftUnitRim(model, rim, foldUnitKinematic(model, wt))!;
      const R = solved.poses[1].rotation;
      const det =
        R[0] * (R[4] * R[8] - R[5] * R[7]) -
        R[1] * (R[3] * R[8] - R[5] * R[6]) +
        R[2] * (R[3] * R[7] - R[4] * R[6]);
      expect(det).toBeCloseTo(1, 8);
      expect(solved.diagnostics.unit.rigidTree).toBe(true);
      expect(solved.diagnostics.topologyVerified).toBe(true);
      expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
      expect(Math.hypot(...connectionResiduals(table, lifted, solved.poses))).toBeLessThan(1e-8);
      expect(solved.diagnostics.squareHole.defined).toBe(false);
      if (wt === COMPACT_OMEGA_T) {
        const p1World = lifted.p.map((point) =>
          add(applyMat3(R, point), solved.poses[1].translation),
        ) as typeof lifted.p;
        const centroid = (points: typeof lifted.p) =>
          scale(add(add(points[0], points[1]), points[2]), 1 / 3);
        const qCentroid = centroid(lifted.q);
        const p0Centroid = centroid(lifted.p);
        const p1Centroid = centroid(p1World);
        const qNormal = normalise(cross(
          sub(lifted.q[1], lifted.q[0]),
          sub(lifted.q[2], lifted.q[0]),
        ));
        const p0Normal = normalise(cross(
          sub(lifted.p[1], lifted.p[0]),
          sub(lifted.p[2], lifted.p[0]),
        ));
        const p1Normal = normalise(cross(
          sub(p1World[1], p1World[0]),
          sub(p1World[2], p1World[0]),
        ));
        const side0 = dot(qNormal, sub(p0Centroid, qCentroid));
        const side1 = dot(qNormal, sub(p1Centroid, qCentroid));
        expect(dot(p0Normal, p1Normal)).toBeLessThan(-0.99);
        expect(side0 * side1).toBeLessThan(0);
      }
      prev = solved;
    }
    expect(prev!.diagnostics.isWatertight).toBe(false);
    expect(prev!.diagnostics.se3LoopResidual).toBeLessThan(DIAG_TOL.loop * 8);
    expect(prev!.diagnostics.closureEvidence).toBe('closed');
    expect(prev!.diagnostics.isKinematicallyClosed).toBe(true);
  });

});

describe('20U connection graph and solver', () => {
  it('is 3-regular, connected, 30 undirected edges, and does not invent paper slots', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 20, 0, 0);
    const g = inspectConnectionGraph(table);
    expect(g.edgeCount).toBe(30);
    expect(g.minDegree).toBe(3);
    expect(g.maxDegree).toBe(3);
    expect(g.connected).toBe(true);
    expect(g.duplicateEdges).toBe(0);
    expect(table.verification).toBe('unverified');
  });

  it('keeps the frozen table while reporting residuals (may fail to close)', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 20, 0, 0);
    const flat = solveRigidAssembly({ model, unitCount: 20, omegaT: 0, table });
    const compact = solveRigidAssembly({
      model,
      unitCount: 20,
      omegaT: COMPACT_OMEGA_T,
      table,
      initPoses: flat.poses,
    });
    expect(compact.table.connections.map((c) => c.id)).toEqual(table.connections.map((c) => c.id));
    expect(compact.diagnostics.topologyVerified).toBe(false);
    expect(compact.diagnostics.isKinematicallyClosed).toBe(false);
    expect(compact.diagnostics.closureEvidence).not.toBe('closed');
    expect(compact.diagnostics.solver.status).not.toBe('topological-interference');
    expect(compact.diagnostics.topologicalInterference.blocked).toBe(false);
    expect(compact.diagnostics.solver.iterations).toBeGreaterThan(0);
    expect(Number.isFinite(compact.diagnostics.maxEndpointError)).toBe(true);
    expect(compact.diagnostics.isWatertight).toBe(false);
  });
});

describe('watertight vs kinematics are independent', () => {
  it('does not treat a watertight mesh as closed or residuals as watertight', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: COMPACT_OMEGA_T, table });
    expect(solved.diagnostics.isWatertight).toBe(false);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(true);
    expect(solved.diagnostics.closureEvidence).toBe('closed');
  });
});

describe('8U/20U declared-constraint solve', () => {
  it('constructively certifies complete equilateral point assemblies for 6U, 8U, 12U, and 20U', () => {
    const { model } = makeDiagnosticRttModel(20);
    const pairTable = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const pairConstruction = certifyAnalyticTrianglePointConstruction(model, COMPACT_OMEGA_T, pairTable);
    expect(pairConstruction?.unitCount).toBe(2);
    expect(pairConstruction?.poses).toHaveLength(2);
    expect(pairConstruction?.proof).toContain('proper 3D rotation');
    const rim = extractUnitRim(model)!;
    const lifted = liftUnitRim(model, rim, foldUnitKinematic(model, COMPACT_OMEGA_T))!;
    expect(Math.hypot(...connectionResiduals(pairTable, lifted, pairConstruction!.poses))).toBeLessThan(1e-8);

    for (const unitCount of [6, 8, 12, 20] as const) {
      const table = buildRuleBasedConnectionTable(model, unitCount, 0);
      const construction = certifyAnalyticTrianglePointConstruction(model, COMPACT_OMEGA_T, table);
      expect(construction?.unitCount).toBe(unitCount);
      expect(construction?.poses).toHaveLength(unitCount);
      expect(construction?.proof).toContain('complete point-contact realization exists');
      expect(construction?.proof).toContain(`${(unitCount * 3) / 2} contacts`);
      expect(Math.hypot(...connectionResiduals(table, lifted, construction!.poses))).toBeLessThan(1e-8);
      if (unitCount === 12) {
        expect(construction?.proof).toContain('unique root q of 4q^4 + 20q^3 - 3q^2 - 6q + 1 = 0');
        const template = inferPointAssemblyTemplate(12, 3)!;
        const q = template.vertices[0]![1] ** 2;
        expect(q).toBeGreaterThan(4 / 25);
        expect(q).toBeLessThan(9 / 50);
        expect(Math.abs(4 * q ** 4 + 20 * q ** 3 - 3 * q ** 2 - 6 * q + 1)).toBeLessThan(1e-14);
      }
    }
  });

  it('rejects a 12U template whose algebraic geometry or contact mapping was altered', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = buildRuleBasedConnectionTable(model, 12, 0);
    const canonicalTemplate = inferPointAssemblyTemplate(12, 3)!;
    const alteredTable = {
      ...table,
      pointTemplate: {
        ...canonicalTemplate,
        vertices: canonicalTemplate.vertices.map((vertex, index) =>
          index === 0 ? [vertex[0] + 1e-3, vertex[1], vertex[2]] as [number, number, number] : vertex),
      },
    };
    expect(certifyAnalyticTrianglePointConstruction(model, COMPACT_OMEGA_T, alteredTable)).toBeNull();
  });

  it('rejects a 2U contact table that breaks the authored odd correspondence', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const alteredTable = {
      ...table,
      connections: table.connections.map((connection, index) =>
        index === 0 ? { ...connection, slotB: 'q2' as const } : connection),
    };
    expect(certifyAnalyticTrianglePointConstruction(model, COMPACT_OMEGA_T, alteredTable)).toBeNull();
  });

  it('certifies and samples a continuous point-contact branch over the full drive interval', () => {
    const { model } = makeDiagnosticRttModel(20);
    const rim = extractUnitRim(model)!;
    const angles = Array.from({ length: 17 }, (_, index) => (Math.PI * index) / 16);
    for (const unitCount of [2, 6, 8, 12, 20] as const) {
      const table = unitCount === 2
        ? snapshotGreedyConnectionTable(model, 2, 0, 0)
        : buildRuleBasedConnectionTable(model, unitCount, 0);
      const path = certifyAnalyticTrianglePointPath(model, table);
      expect(path?.driveInterval).toEqual({ lower: 0, upper: Math.PI });
      expect(path?.proof).toContain('continuous exact point-contact branch');
      let previousRotations: number[][] | null = null;
      for (const omegaT of angles) {
        const poses = path!.poseAt(omegaT);
        expect(poses).toHaveLength(unitCount);
        expect(poses!.every((pose) => Math.abs(det3(pose.rotation) - 1) < 1e-8)).toBe(true);
        expect(poses!.every((pose) => pose.translation.every(Number.isFinite))).toBe(true);
        const lifted = liftUnitRim(model, rim, foldUnitKinematic(model, omegaT))!;
        expect(Math.hypot(...connectionResiduals(table, lifted, poses!))).toBeLessThan(1e-8);
        if (previousRotations) {
          const maximumStep = Math.max(...poses!.flatMap((pose, unitIndex) =>
            pose.rotation.map((value, index) =>
              Math.abs(value - previousRotations![unitIndex]![index]!))));
          expect(maximumStep).toBeLessThan(0.5);
        }
        previousRotations = poses!.map((pose) => [...pose.rotation]);
      }
      expect(path!.poseAt(-1)).toBeNull();
      expect(path!.poseAt(Math.PI + 1e-6)).toBeNull();
    }
  }, 90_000);

  it('reports point-contact closure separately from Ω coverage for the rule-based octahedral table', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = buildRuleBasedConnectionTable(model, 8, 0);
    const solved = solveRigidAssembly({ model, unitCount: 8, omegaT: COMPACT_OMEGA_T, table });
    expect(table.verification).toBe('verified');
    expect(Number.isFinite(solved.diagnostics.solver.residualNorm)).toBe(true);
    expect(solved.diagnostics.solver.iterations).toBeGreaterThan(0);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(solved.diagnostics.solver.ok);
  }, 15_000);

  it('uses Ω-fit drives and exact polyhedral point seeds for 6U/8U/12U', () => {
    const { model } = makeDiagnosticRttModel(20);
    for (const unitCount of [6, 8, 12] as const) {
      const table = buildRuleBasedConnectionTable(model, unitCount, 0);
      const drive = inverseDriveForSolidAngle(model, platonicSolidAngle(unitCount), COMPACT_OMEGA_T, unitCount);
      const solved = solveRigidAssembly({ model, unitCount, omegaT: drive.omegaT, table });
      expect(drive.error).toBeLessThan(1e-4);
      expect(table.verification).toBe('verified');
      expect(table.connections.every((connection) => connection.kind === 'vertex-q')).toBe(true);
      expect(table.connections).toHaveLength((unitCount * 3) / 2);
      expect(solved.diagnostics.solver.status).toBe('converged');
      expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
      expect(solved.diagnostics.collisionFree).toBe(true);
      expect(solved.diagnostics.isKinematicallyClosed).toBe(true);
      expect(solved.diagnostics.isWatertight).toBe(false);
    }
  }, 30_000);

  it('keeps 20U q-point adsorption at the ends and compact pose of the shared drive', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = buildRuleBasedConnectionTable(model, 20, 0);

    for (const omegaT of [0, COMPACT_OMEGA_T, Math.PI]) {
      const solved = solveRigidAssembly({ model, unitCount: 20, omegaT, table });
      expect(solved.diagnostics.solver.status).toBe('converged');
      expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
      expect(solved.diagnostics.isKinematicallyClosed).toBe(true);
      expect(solved.diagnostics.isWatertight).toBe(false);
    }
  }, 15_000);

  it('keeps 20U triangular, uses point adsorptions, and shares one locked drive angle', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = buildRuleBasedConnectionTable(model, 20, 0);
    const solved = solveRigidAssembly({ model, unitCount: 20, omegaT: COMPACT_OMEGA_T, table });
    expect(table.verification).toBe('verified');
    expect(model.reschUnit().kind).toBe('triangular');
    expect(model.isHomogeneousTriangularResch()).toBe(true);
    expect(solved.diagnostics.topologyAllocation?.pentagonalCount).toBe(0);
    expect(solved.diagnostics.topologyAllocation?.triangleTriangleAdjacencies).toBe(30);
    expect(solved.diagnostics.heterogeneousApplied).toBe(false);
    expect(solved.diagnostics.topologicalInterference.blocked).toBe(false);
    expect(table.connections).toHaveLength(30);
    expect(table.connections.every((connection) => connection.kind === 'vertex-q')).toBe(true);
    expect(table.connections.every((connection) => connection.sharedQEdge !== undefined)).toBe(true);
    expect(solved.diagnostics.solver.iterations).toBeGreaterThan(0);
    expect(solved.diagnostics.connections).toHaveLength(table.connections.length);
    expect(solved.diagnostics.connections.every((c) => Number.isFinite(c.endpointError))).toBe(true);
    expect(solved.diagnostics.maxEndpointError).toBeCloseTo(
      Math.max(...solved.diagnostics.connections.map((c) => c.endpointError)),
      10,
    );
    expect(solved.diagnostics.solver.residualCount).toBeGreaterThan(0);
    const declaredResidualCount = table.connections.reduce((count, connection) =>
      count + (connection.kind === 'vertex-q'
        ? 3 + (connection.sharedQEdge ? 3 : 0)
        : connection.kind === 'virtual' ? 0 : 6), 0);
    expect(solved.diagnostics.solver.residualCount).toBe(declaredResidualCount);
    expect(solved.diagnostics.solver.dof).toBe(1 + 6 * (table.unitCount - 1));
    expect(solved.diagnostics.singularity?.rows).toBe(declaredResidualCount);
    expect(solved.diagnostics.singularity?.cols).toBe(solved.diagnostics.solver.dof);
    expect(solved.diagnostics.singularity?.rank).toBeLessThan(solved.diagnostics.singularity?.cols ?? 0);
    expect(solved.diagnostics.singularity?.conditionNumber).toBeGreaterThan(1e6);
    expect(solved.diagnostics.singularity?.singular).toBe(true);
    expect(solved.diagnostics.unit.maxEdgeAbsError).toBeLessThan(1e-12);
    expect(solved.diagnostics.unit.maxSharedSplit).toBeLessThan(1e-12);
    expect(solved.diagnostics.solver.status).toBe('converged');
    expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
    expect(isUsableAssemblyPreview(solved, 20)).toBe(true);
    expect(solved.diagnostics.isWatertight).toBe(false);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(true);
    expect(Number.isFinite(solved.diagnostics.maxEndpointError)).toBe(true);
  }, 90_000);

  it('certifies a complete 20U point-contact realization by analytic template construction', () => {
    const { model } = makeDiagnosticRttModel(20);
    const constrainedModel = model.clone();
    realizeConstraints(constrainedModel);
    expect(constrainedModel.validatedAnalyticRttUnitSource()).toBeNull();
    const table = buildRuleBasedConnectionTable(model, 20, 0);
    const candidate = solveRigidAssembly({
      model,
      unitCount: 20,
      omegaT: COMPACT_OMEGA_T,
      table,
    });
    const rim = extractUnitRim(model);
    const lifted = rim
      ? liftUnitRim(model, rim, foldUnitKinematic(model, COMPACT_OMEGA_T))
      : null;
    expect(lifted).not.toBeNull();
    const liftedQ = lifted!.q;
    const certification = certifyTwentyUnitPointAssembly(
      model,
      COMPACT_OMEGA_T,
      table,
      1e-6,
      candidate.poses,
    );
    expect(
      certification.status,
      `${certification.reason}; candidate residual ${candidate.diagnostics.solver.residualNorm}`,
    ).toBe('certified-exists');
    expect(certification.selectedSubsystemStatus, certification.reason).toBe('certified-unique');
    expect(certification.scope).toBe('analytic-template-construction');
    expect(certification.exactConstructionProof).toContain('complete point-contact realization exists');
    expect(certification.constructionPoses).toHaveLength(20);
    expect(certification.contactCount).toBe(30);
    expect(certification.independentContactCount).toBe(29);
    expect(certification.exactRedundantContactCount).toBe(1);
    expect(certification.exactContactIdentities[0]?.terms.length).toBeGreaterThan(0);
    expect(certification.relativePoseCoordinateCount).toBe(114);
    expect(certification.independentEquationCount).toBe(87);
    expect(certification.selectedEquationCount).toBe(84);
    expect(certification.unverifiedScalarConstraintCount).toBe(0);
    expect(certification.unverifiedConstraintLabels).toHaveLength(0);
    expect(certification.unverifiedConstraintEnclosures).toHaveLength(0);
    expect(certification.gaugeCoordinateIndices).toHaveLength(30);
    expect(certification.freeCoordinateIndices).toHaveLength(84);
    expect(certification.relativeMobilityDof).toBeNull();
    expect(certification.globalFrameGaugeDof).toBe(6);
    expect(certification.geometryScope).toBe('analytic-interval-q-points');
    expect(certification.qPointEnclosures).not.toBeNull();
    certification.qPointEnclosures?.forEach((point, pointIndex) => {
      point.forEach((coordinate, axis) => {
        expect(coordinate.lower).toBeLessThanOrEqual(liftedQ[pointIndex]![axis]!);
        expect(coordinate.upper).toBeGreaterThanOrEqual(liftedQ[pointIndex]![axis]!);
      });
    });

    const editedModel = model.clone();
    const source = editedModel.validatedAnalyticRttUnitSource();
    const editedVertexId = source
      ? editedModel.layers.get(source.layerId)?.vertexIds[0]
      : undefined;
    const editedVertex = editedVertexId ? editedModel.getVertex(editedVertexId) : undefined;
    expect(editedVertex).toBeDefined();
    editedModel.setVertexPosition(editedVertexId!, editedVertex!.x + 1e-3, editedVertex!.y);
    const editedCertification = certifyTwentyUnitPointAssembly(
      editedModel,
      COMPACT_OMEGA_T,
      table,
      1e-6,
      candidate.poses,
    );
    expect(editedCertification.status).not.toBe('certified-exists');
    expect(editedCertification.exactConstructionProof).toBeNull();

    const changedFaceModel = model.clone();
    const changedFace = [...changedFaceModel.faces.values()][0]!;
    changedFace.vertexIds = [...changedFace.vertexIds].reverse();
    expect(changedFaceModel.validatedAnalyticRttUnitSource()).toBeNull();
    expect(certifyAnalyticTrianglePointConstruction(
      changedFaceModel,
      COMPACT_OMEGA_T,
      table,
    )).toBeNull();

    const changedFamilyModel = model.clone();
    changedFamilyModel.reschUnitKind = 'pentagonal';
    expect(certifyAnalyticTrianglePointConstruction(
      changedFamilyModel,
      COMPACT_OMEGA_T,
      table,
    )).toBeNull();
    expect(certification.seedMaxContactResidual).toBeLessThan(1e-8);
  }, 60_000);
});

describe('incompatible topology fails honestly', () => {
  it('does not report closed when a/b lengths are mixed', () => {
    const { model } = makeDiagnosticRttModel(20);
    const base = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const bad = makeIncompatibleTable(base);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: COMPACT_OMEGA_T, table: bad });
    expect(solved.diagnostics.topologyVerified).toBe(false);
    expect(solved.diagnostics.closureEvidence).not.toBe('closed');
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
    expect(solved.diagnostics.maxEndpointError).toBeGreaterThan(DIAG_TOL.point);
  });
});
