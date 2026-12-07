import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import {
  synchronizedCreaseTypeGroups,
  traceRigidFoldPath,
} from './rigidFoldPathSolver';

describe('generic rigid-fold path tracing', () => {
  it('synchronizes interior mountain and valley creases while excluding boundary edges', () => {
    const model = new OrigamiModel();
    const vertices = [
      model.addVertex(0, 0),
      model.addVertex(1, 0),
      model.addVertex(0, 1),
      model.addVertex(1, 1),
    ];
    const mountainA = model.addCrease(vertices[0]!.id, vertices[1]!.id, 'mountain', 0);
    const mountainB = model.addCrease(vertices[2]!.id, vertices[3]!.id, 'mountain', 0);
    const valley = model.addCrease(vertices[0]!.id, vertices[2]!.id, 'valley', 0);
    const patternBoundary = model.addCrease(vertices[1]!.id, vertices[3]!.id, 'mountain', 0);
    patternBoundary.patternBoundary = true;
    const assemblyBoundary = model.addCrease(vertices[1]!.id, vertices[2]!.id, 'valley', 0);
    model.assemblyBoundaryCreaseIds = [assemblyBoundary.id];
    expect(model.isAssemblyBoundaryCrease(assemblyBoundary.id)).toBe(true);
    model.addGroup('custom subset', [mountainA.id]);

    expect(synchronizedCreaseTypeGroups(model)).toEqual([
      {
        id: 'type:mountain',
        label: 'All mountain creases',
        creaseIds: [mountainA.id, mountainB.id],
      },
      {
        id: 'type:valley',
        label: 'All valley creases',
        creaseIds: [valley.id],
      },
    ]);
  });

  it('tracks a synchronized hand-drawn hinge group without mutating crease defaults', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    model.addFace([a.id, b.id, c.id], 'root');
    model.addFace([b.id, a.id, d.id], 'moving');
    const hinge = model.addCrease(a.id, b.id, 'mountain', 0);
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, a.id, 'border');
    model.addCrease(a.id, d.id, 'border');
    model.addCrease(d.id, b.id, 'border');

    const path = traceRigidFoldPath(model, {
      groups: [{ id: 'drive', creaseIds: [hinge.id] }],
      driverGroupId: 'drive',
      driveAngles: [Math.PI / 6, Math.PI / 3],
      maxStepRad: Math.PI / 6,
    });

    expect(path.status, path.message).toBe('completed');
    expect(path.continuationSteps).toBe(2);
    expect(path.samples).toHaveLength(3);
    expect(path.samples.at(-1)?.driveAngle).toBeCloseTo(Math.PI / 3, 10);
    expect(path.samples.at(-1)?.closure.status).toBe('measured-constraints-satisfied');
    expect(Math.abs(path.samples.at(-1)?.closure.hinges[0]?.actualAngle ?? 0))
      .toBeCloseTo(Math.PI / 3, 8);
    expect(path.branchCertification?.status).toBe('unresolved');
    expect(path.branchCertification?.reason).toContain('No dependent angle');
    expect(path.sweepDiagnostics?.status).toBe('swept-clear');
    expect(path.sweepDiagnostics?.midpointChecks).toBe(2);
    expect(model.getCrease(hinge.id)?.foldAngle).toBe(0);
  });

  it('adjusts a dependent crease group to close a hand-drawn face loop', () => {
    const model = new OrigamiModel();
    const center = model.addVertex(0, 0);
    const a = model.addVertex(1, 0);
    const b = model.addVertex(0, 1);
    const c = model.addVertex(-1, 0);
    const d = model.addVertex(0, -1);
    model.addFace([center.id, a.id, b.id], 'f1');
    model.addFace([center.id, b.id, c.id], 'f2');
    model.addFace([center.id, c.id, d.id], 'f3');
    model.addFace([center.id, d.id, a.id], 'f4');
    const driver = model.addCrease(center.id, a.id, 'mountain', 0, 'driver');
    const dependentOne = model.addCrease(center.id, b.id, 'mountain', 0, 'dependent-one');
    const dependentTwo = model.addCrease(center.id, c.id, 'mountain', 0, 'dependent-two');
    const dependentLoop = model.addCrease(center.id, d.id, 'mountain', 0, 'dependent-loop');
    model.addCrease(a.id, b.id, 'border');
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, d.id, 'border');
    model.addCrease(d.id, a.id, 'border');
    const path = traceRigidFoldPath(model, {
      groups: [
        { id: 'drive', creaseIds: [driver.id] },
        { id: 'dependent', creaseIds: [dependentOne.id, dependentTwo.id, dependentLoop.id] },
      ],
      driverGroupId: 'drive',
      driveAngles: [0],
      initialDriveAngle: 0,
      initialGroupAngles: new Map([['drive', 0], ['dependent', 0.3]]),
    });

    expect(path.status, path.message).toBe('completed');
    expect(path.samples).toHaveLength(1);
    expect(path.samples[0]?.groupAngles.dependent).toBeCloseTo(0, 5);
    expect(path.samples[0]?.closure.status).toBe('measured-constraints-satisfied');
    expect(path.branchCertification?.status).toBe('unresolved');
    expect(path.branchCertification?.systemDiagnostics?.unknownCount).toBe(1);
    expect(path.branchCertification?.systemDiagnostics?.constraintCount).toBeGreaterThan(1);
    expect(path.branchCertification?.systemDiagnostics?.selectedConstraintIndices.length)
      .toBe(path.branchCertification?.systemDiagnostics?.numericalRank);
    expect(path.branchCertification?.systemDiagnostics?.fundamentalCycleCount).toBeGreaterThan(0);
    expect(path.branchCertification?.systemDiagnostics?.cycleConstraintCount).toBe(
      path.branchCertification!.systemDiagnostics!.fundamentalCycleCount * 6,
    );
    expect(path.branchCertification?.systemDiagnostics?.cycleNumericalRank).toBeLessThanOrEqual(1);
    expect(path.branchCertification?.systemDiagnostics?.cycleOmittedConstraintCount).toBeGreaterThan(0);
    expect(path.branchCertification?.systemDiagnostics?.canonicalConstraintCount).toBeGreaterThan(1);
    expect(path.branchCertification?.systemDiagnostics?.canonicalNumericalRank).toBeLessThanOrEqual(1);
    expect(path.branchCertification?.systemDiagnostics?.canonicalSelectedConstraintIndices.length)
      .toBe(path.branchCertification?.systemDiagnostics?.canonicalNumericalRank);
    expect(path.branchCertification?.systemDiagnostics?.canonicalOmittedConstraintCount).toBeGreaterThan(0);
    expect(path.branchCertification?.systemDiagnostics?.omittedConstraintCount).toBeGreaterThan(0);
    expect(path.branchCertification?.systemDiagnostics?.remainingConstraintStatus).toBe('unverified');
    expect(path.branchCertification?.reason).toContain('canonical equations remain unverified');

    const blockedPath = traceRigidFoldPath(model, {
      groups: [
        { id: 'drive', creaseIds: [driver.id] },
        { id: 'dependent', creaseIds: [dependentOne.id, dependentTwo.id, dependentLoop.id] },
      ],
      driverGroupId: 'drive',
      driveAngles: [0.01],
      initialDriveAngle: 0,
      initialGroupAngles: new Map([['drive', 0], ['dependent', 0]]),
      maxStepRad: 0.01,
    });
    expect(blockedPath.status).toBe('blocked');
    expect(blockedPath.samples.length).toBeGreaterThan(0);
    expect(blockedPath.samples.at(-1)?.closure.status).toBe('measured-constraints-satisfied');
  });

  it('ignores thickness-based interference in the ideal zero-thickness path', () => {
    const model = new OrigamiModel(0.1);
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 1);
    const d = model.addVertex(1, -1);
    model.addFace([a.id, b.id, c.id], 'root');
    model.addFace([b.id, a.id, d.id], 'moving');
    const hinge = model.addCrease(a.id, b.id, 'mountain', 0);
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, a.id, 'border');
    model.addCrease(a.id, d.id, 'border');
    model.addCrease(d.id, b.id, 'border');
    const options = {
      groups: [{ id: 'drive', creaseIds: [hinge.id] }],
      driverGroupId: 'drive',
      driveAngles: [Math.PI],
      initialDriveAngle: 0,
    };

    const path = traceRigidFoldPath(model, { ...options, stopAtCollision: true });
    expect(path.status).toBe('completed');
    expect(path.samples.at(-1)?.collisions.creaseWarnings).toEqual([]);
    expect(path.samples.at(-1)?.collisions.hasCollision).toBe(false);
    expect(model.getCrease(hinge.id)?.foldAngle).toBe(0);
  });

  it('classifies unconstrained tree-hinge motion as underdetermined', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 1);
    const d = model.addVertex(1, -1);
    const e = model.addVertex(3, -2);
    model.addFace([a.id, b.id, c.id], 'root');
    model.addFace([b.id, a.id, d.id], 'middle');
    model.addFace([b.id, d.id, e.id], 'leaf');
    const driver = model.addCrease(a.id, b.id, 'mountain', 0);
    const dependent = model.addCrease(b.id, d.id, 'mountain', 0);
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, a.id, 'border');
    model.addCrease(a.id, d.id, 'border');
    model.addCrease(d.id, e.id, 'border');
    model.addCrease(e.id, b.id, 'border');

    const path = traceRigidFoldPath(model, {
      groups: [
        { id: 'drive', creaseIds: [driver.id] },
        { id: 'free', creaseIds: [dependent.id] },
      ],
      driverGroupId: 'drive',
      driveAngles: [0],
    });

    expect(path.status).toBe('underdetermined');
    expect(path.samples[0]?.jacobian?.rank).toBe(0);
    expect(path.samples[0]?.jacobian?.cols).toBe(1);
  });
});
