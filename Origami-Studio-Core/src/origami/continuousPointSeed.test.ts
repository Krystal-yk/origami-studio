import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { buildRuleBasedConnectionTable } from './connectionTable';
import { assessPointSeedPathContinuity } from './continuousPointSeed';
import { traceRigidFoldPath } from './rigidFoldPathSolver';
import { solveRigidAssembly } from './rigidAssemblySolver';

describe('point-seed path continuity evidence', () => {
  it('checks a fixed non-degenerate q triangle and regular-polyhedron Ω at samples', () => {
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
      maxStepRad: Math.PI / 12,
    });
    expect(path.status, path.message).toBe('completed');

    const table = buildRuleBasedConnectionTable(model, 20, 0);
    let poses: ReturnType<typeof solveRigidAssembly>['poses'] | undefined;
    let qOrders: number[][] | undefined;
    const samples = path.samples.map((sample) => {
      const solved = solveRigidAssembly({
        model,
        unitCount: 20,
        omegaT: 0,
        table,
        initPoses: poses,
        referenceQPointOrders: qOrders,
        foldPoseOverride: sample.fold,
      });
      poses = solved.poses;
      qOrders = solved.diagnostics.pointAssembly?.faceQPointOrders;
      return {
        driveAngle: sample.driveAngle,
        fold: sample.fold,
        pointAssembly: solved.diagnostics.pointAssembly ?? null,
        unitPoses: solved.poses,
        jacobian: sample.jacobian,
      };
    });

    const evidence = assessPointSeedPathContinuity(
      model,
      [{ creaseIds: [hinge.id] }],
      [q1.id, q2.id, q3.id],
      samples,
      20,
      true,
      path.sweepDiagnostics?.maxVertexDisplacementBound,
      table.connections,
    );
    expect(evidence.status, evidence.message).toBe('certified');
    expect(evidence.proofScope).toBe('single-rigid-q-face-point-assembly');
    expect(evidence.maxTemplateFitResidual).toBeLessThan(1e-12);
    expect(evidence.maxSolidAngleResidual).toBeLessThan(1e-10);
    expect(evidence.maxDriveAngleStepRad).toBeGreaterThan(0);
    expect(samples[0]?.pointAssembly?.unitCenters).toHaveLength(20);
    expect(evidence.assemblySweep?.status).toBe('collision-detected');
    expect(evidence.assemblySweep?.sampledCollidingUnitPairs.length).toBeGreaterThan(0);
    expect(evidence.assemblySweep?.staticSampleCount).toBe(samples.length);
    expect(evidence.assemblySweep?.commonRigidMotionResidual).toBeLessThan(1e-10);
    expect(evidence.assemblySweep?.sweptUnitPairIntervalCount)
      .toBe((samples.length - 1) * 190);
    expect(
      evidence.assemblySweep!.sweptSeparatedUnitPairIntervalCount
      + evidence.assemblySweep!.sweptPossibleUnitPairIntervals.length,
    ).toBe(evidence.assemblySweep?.sweptUnitPairIntervalCount);
    expect(evidence.assemblySweep?.maxUnitCenterDrift).toBeLessThan(1e-10);
    expect(evidence.convexity?.checkedSampleCount).toBe(samples.length);
    expect(evidence.convexity?.tolerance).toBeGreaterThan(0);
    expect(evidence.polyhedronTarget?.targetFaceSolidAngle).toBeCloseTo(4 * Math.PI / 20, 12);
    expect(evidence.polyhedronTarget?.closestSampleDriveAngle).not.toBeNull();
    expect(
      (evidence.assemblySweep?.possibleUnitPairs.length ?? 0)
      + (evidence.assemblySweep?.separatedUnitPairCount ?? 0),
    ).toBe(190);

    const alteredOmegaSamples = samples.map((sample, index) => index === 0
      ? {
        ...sample,
        pointAssembly: {
          ...sample.pointAssembly!,
          faceSolidAngles: sample.pointAssembly!.faceSolidAngles!.map((angle, faceIndex) =>
            faceIndex === 0 ? angle + 1e-4 : angle),
        },
      }
      : sample);
    const invalidOmegaEvidence = assessPointSeedPathContinuity(
      model,
      [{ creaseIds: [hinge.id] }],
      [q1.id, q2.id, q3.id],
      alteredOmegaSamples,
      20,
      true,
    );
    expect(invalidOmegaEvidence.status).toBe('not-certified');
    expect(invalidOmegaEvidence.message).toContain('Ω');
  });

  it('does not report evidence when a multi-group path has no samples', () => {
    const model = new OrigamiModel();
    const q1 = model.addVertex(0, 0);
    const q2 = model.addVertex(1, 0);
    const q3 = model.addVertex(0.5, Math.sqrt(3) / 2);
    const d = model.addVertex(0.5, -Math.sqrt(3) / 2);
    model.addFace([q2.id, q1.id, d.id], 'root');
    model.addFace([q1.id, q2.id, q3.id], 'moving');
    const hinge = model.addCrease(q1.id, q2.id, 'mountain', 0);
    const evidence = assessPointSeedPathContinuity(
      model,
      [{ creaseIds: [hinge.id] }, { creaseIds: ['second-drive'] }],
      [q1.id, q2.id, q3.id],
      [],
      20,
      true,
    );
    expect(evidence.status).toBe('not-certified');
  });

  it('reports sampled regularity for a continued path with two crease groups', () => {
    const model = new OrigamiModel();
    model.assemblyPointCount = 3;
    const center = model.addVertex(0, 0);
    const a = model.addVertex(1, 0);
    const b = model.addVertex(0.5, Math.sqrt(3) / 2);
    const c = model.addVertex(-1, 0);
    const d = model.addVertex(-0.5, -Math.sqrt(3) / 2);
    center.rimRole = 'q1';
    a.rimRole = 'q2';
    b.rimRole = 'q3';
    model.addFace([center.id, a.id, b.id], 'f1');
    model.addFace([center.id, b.id, c.id], 'f2');
    model.addFace([center.id, c.id, d.id], 'f3');
    model.addFace([center.id, d.id, a.id], 'f4');
    const creases = [
      model.addCrease(center.id, a.id, 'mountain', 0),
      model.addCrease(center.id, b.id, 'mountain', 0),
      model.addCrease(center.id, c.id, 'mountain', 0),
      model.addCrease(center.id, d.id, 'mountain', 0),
    ];
    model.addCrease(a.id, b.id, 'border');
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, d.id, 'border');
    model.addCrease(d.id, a.id, 'border');
    const groups = [
      { id: 'drive', creaseIds: [creases[0]!.id, creases[2]!.id], ratios: [1, 1] },
      { id: 'dependent', creaseIds: [creases[1]!.id, creases[3]!.id], ratios: [1, -1] },
    ];
    const path = traceRigidFoldPath(model, {
      groups,
      driverGroupId: 'drive',
      driveAngles: [0.2],
      maxStepRad: 0.05,
    });
    expect(path.status, path.message).toBe('completed');
    expect(path.samples.length).toBeGreaterThan(2);
    expect(path.sweepDiagnostics?.status).toBe('collision-detected');
    expect(path.sweepDiagnostics?.dependentAngleBounds).toBe('unverified-between-samples');
    expect(path.sweepDiagnostics?.maxVertexDisplacementBound).toBe(Infinity);
    expect(path.sweepDiagnostics?.unverifiedDependentIntervals).toBe(
      path.sweepDiagnostics?.intervalCount,
    );
    expect(path.branchCertification?.status).toBe('unresolved');
    expect(path.branchCertification?.intervals).toHaveLength(path.samples.length - 1);
    expect(path.branchCertification?.intervals.every((interval) =>
      interval.status === 'unresolved')).toBe(true);

    const table = buildRuleBasedConnectionTable(model, 20, 0);
    let poses: ReturnType<typeof solveRigidAssembly>['poses'] | undefined;
    let qOrders: number[][] | undefined;
    const samples = path.samples.map((sample) => {
      const solved = solveRigidAssembly({
        model,
        unitCount: 20,
        omegaT: 0,
        table,
        initPoses: poses,
        referenceQPointOrders: qOrders,
        foldPoseOverride: sample.fold,
      });
      poses = solved.poses;
      qOrders = solved.diagnostics.pointAssembly?.faceQPointOrders;
      return {
        driveAngle: sample.driveAngle,
        fold: sample.fold,
        pointAssembly: solved.diagnostics.pointAssembly ?? null,
        unitPoses: solved.poses,
        jacobian: sample.jacobian,
      };
    });
    const evidence = assessPointSeedPathContinuity(
      model,
      groups,
      [center.id, a.id, b.id],
      samples,
      20,
      true,
      path.sweepDiagnostics?.maxVertexDisplacementBound,
      table.connections,
    );

    expect(evidence.status, evidence.message).toBe('sampled-regular');
    expect(evidence.pointContactContinuity).toBe('rigid-q-face-invariant');
    expect(evidence.assemblySweep?.sweptUnitPairIntervalCount).toBe(0);
    expect(evidence.worstJacobianConditionNumber).toBeCloseTo(1, 8);
    expect(evidence.maxTemplateFitResidual).toBeLessThan(1e-12);
    expect(evidence.maxDriveAngleStepRad).toBeCloseTo(0.05, 8);
    const singularSamples = samples.map((sample, index) => index === 2
      ? { ...sample, jacobian: { ...sample.jacobian!, rank: 0, singular: true } }
      : sample);
    const singularEvidence = assessPointSeedPathContinuity(
      model,
      groups,
      [center.id, a.id, b.id],
      singularSamples,
      20,
      true,
    );
    expect(singularEvidence.status).toBe('not-certified');
    expect(singularEvidence.message).toContain('雅可比');
  });
});
