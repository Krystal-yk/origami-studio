import { describe, expect, it } from 'vitest';
import { makeDiagnosticRttModel } from './geometryDiagnostics';
import {
  buildRuleBasedConnectionTable,
} from './connectionTable';
import { solveRigidAssembly } from './rigidAssemblySolver';
import { HINGE_ANGLE_TOL, WELD_CLOSURE_TOL } from './kinematicClosure';
import {
  findSphericalDriveChoice,
  measureMeshRadialDeviation,
} from './sphericalDriveOptimizer';
import { foldUnitKinematic } from './unitKinematics';
import { foldTo3DCore } from './foldTo3D';

function sourceUnitSignature(model: ReturnType<typeof makeDiagnosticRttModel>['model']): string {
  return JSON.stringify({
    vertices: [...model.vertices.values()].map(({ id, x, y, rimRole }) => ({ id, x, y, rimRole })),
    creases: [...model.creases.values()].map(({ id, v1, v2, type, foldAngle, rimRole }) => ({
      id, v1, v2, type, foldAngle, rimRole,
    })),
    faces: [...model.faces.values()].map(({ id, vertexIds }) => ({ id, vertexIds })),
  });
}

describe('spherical drive optimizer', () => {
  it('refuses to apply the analytic drive to a unit without a valid RTT source fingerprint', () => {
    const { model } = makeDiagnosticRttModel(20);
    const vertex = [...model.vertices.values()][0]!;
    model.setVertexPosition(vertex.id, vertex.x + 0.01, vertex.y);

    expect(model.isHomogeneousTriangularResch()).toBe(true);
    expect(model.validatedAnalyticRttUnitSource()).toBeNull();
    const genericFold = foldTo3DCore(model, 0.5);
    const routedFold = foldUnitKinematic(model, Math.PI / 2);
    expect(Array.from(routedFold.positions)).toEqual(Array.from(genericFold.positions));
    expect(() => findSphericalDriveChoice(model, 6))
      .toThrow(/unchanged, registered analytic triangular RTT unit/);
  });

  it('refuses candidates when declared constraints are unsatisfied or not modeled by the drive', () => {
    const unsatisfied = makeDiagnosticRttModel(20).model;
    const [first, second] = [...unsatisfied.vertices.keys()];
    unsatisfied.addConstraint('distance2d', [first!, second!], 1e6);
    expect(() => findSphericalDriveChoice(unsatisfied, 6))
      .toThrow(/requires satisfied 2D constraints/);

    const actuated = makeDiagnosticRttModel(20).model;
    const drivenCrease = [...actuated.creases.values()].find((crease) => crease.rimRole?.startsWith('m'));
    expect(drivenCrease).toBeDefined();
    expect(actuated.addMotor(drivenCrease!.id)).not.toBeNull();
    expect(() => findSphericalDriveChoice(actuated, 6))
      .toThrow(/does not support live actuators/);
  });

  it('chooses a collision-screened spherical drive for each built-in polyhedral layout', () => {
    const { model } = makeDiagnosticRttModel(20);
    const sourceUnit = sourceUnitSignature(model);
    const limits = new Map([
      [6, 0.22],
      [8, 0.24],
      [12, 0.38],
      [20, 0.12],
    ]);

    for (const unitCount of [6, 8, 12, 20] as const) {
      const choice = findSphericalDriveChoice(model, unitCount);
      expect(choice, `${unitCount}U sampled drive`).not.toBeNull();
      expect(choice!.evaluatedSampleCount).toBeGreaterThanOrEqual(64);
      expect(choice!.radialDeviation, `${unitCount}U radial deviation`)
        .toBeLessThan(limits.get(unitCount)!);
      expect(choice!.maxQContactGap, `${unitCount}U q-contact gap`).toBeLessThan(1e-8);
      expect(choice!.maxFaceFitResidual).toBeLessThan(1e-8);
      expect(choice!.templateScaleFactor).toBeGreaterThan(0);
      expect(choice!.templateFaceCenterRadii).toHaveLength(unitCount);
      expect(Number.isFinite(choice!.localSolidAngleResidual)).toBe(true);
      expect(choice!.maxTemplateFaceSolidAngleDeviation)
        .toBeGreaterThanOrEqual(choice!.localSolidAngleResidual - 1e-12);
      expect(choice!.maxUnitWeldGap).toBeLessThanOrEqual(WELD_CLOSURE_TOL);
      expect(choice!.maxUnitHingeResidual).toBeLessThanOrEqual(HINGE_ANGLE_TOL);
      expect(choice!.maxUnitSharedVertexGap).toBeLessThanOrEqual(WELD_CLOSURE_TOL);
      expect(choice!.driveSweep.method).toBe('analytic-lipschitz-swept-aabb-triangle-sat');
      expect(choice!.driveSweep.sweptIntervalCount).toBeGreaterThan(0);
      expect(choice!.driveSweep.staticSampleCount).toBeGreaterThan(2);
      expect(choice!.driveSweep.status, `${unitCount}U drive-path sweep`)
        .toBe('inconclusive');
      expect(choice!.driveSweep.possibleUnitPairIntervalCount).toBeGreaterThan(0);
      expect(choice!.driveSweep.possiblePanelPairs.length).toBeGreaterThan(0);
      expect(choice!.driveSweep.possiblePanelPairs.every((pair) =>
        pair.unitA < pair.unitB
        && pair.faceA.length > 0
        && pair.faceB.length > 0
        && pair.unresolvedIntervalCount > 0)).toBe(true);
      expect(
        choice!.driveSweep.separatedUnitPairIntervalCount
          + choice!.driveSweep.possibleUnitPairIntervalCount,
      ).toBeGreaterThan(0);
      if (choice!.driveSweep.status === 'inconclusive') {
        expect(choice!.driveSweep.unresolvedIntervals.length).toBeGreaterThan(0);
      } else if (choice!.driveSweep.status === 'collision-detected') {
        expect(choice!.driveSweep.collisions.length).toBeGreaterThan(0);
      } else if (choice!.driveSweep.status === 'certified-clear') {
        expect(choice!.driveSweep.unresolvedIntervals).toHaveLength(0);
      } else {
        expect(choice!.driveSweep.reason).toBeTruthy();
      }

      const table = buildRuleBasedConnectionTable(
        model,
        unitCount,
        0,
      );
      const solved = solveRigidAssembly({
        model,
        unitCount,
        omegaT: choice!.omegaT,
        table,
      });
      expect(solved.table.verification).toBe('verified');
      expect(solved.table.pointContactLoop).toBeUndefined();
      expect(solved.table.pointTemplate).toBeDefined();
      expect(solved.table.connections).toHaveLength((unitCount * 3) / 2);
      expect(solved.table.connections.every((connection) =>
        connection.kind === 'vertex-q' && connection.sharedQEdge !== undefined)).toBe(true);
      expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
      expect(solved.table.templateQPointOrders).toHaveLength(unitCount);
      expect(solved.table.templateScaleFactor).toBeGreaterThan(0);
      expect(solved.table.templateFaceCenterRadii).toHaveLength(unitCount);
      expect(measureMeshRadialDeviation(solved.mesh.positions))
        .toBeCloseTo(choice!.radialDeviation, 6);
    }

    expect(sourceUnitSignature(model)).toBe(sourceUnit);
  });
});
