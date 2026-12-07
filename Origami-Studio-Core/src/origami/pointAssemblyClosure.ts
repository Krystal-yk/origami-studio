import type { UnitConnection } from './connectionTable';
import {
  applyPose,
  jacobianSingularityReport,
  type JacobianSingularityReport,
  type RigidPose,
  type Vec3,
} from './se3';

export interface PointAssemblyClosureInspection {
  unitFoldPoseVerified: boolean;
  contactCount: number;
  maxContactResidual: number;
  rmsContactResidual: number;
  pointTolerance: number;
  pointContactsClosed: boolean;
  poseWarmStartAccepted?: boolean;
  rigidBodyDof: number;
  mobilityDof: number;
  jacobian: JacobianSingularityReport;
  faceSolidAngles?: number[];
  totalSolidAngle?: number;
  solidAngleResidual?: number;
  /** Geometric centers of the fitted regular-polyhedron faces, in world coordinates. */
  unitCenters?: Vec3[];
  qPointCount?: number;
  matchedQPointCounts?: number[];
  usesPartialQPoints?: boolean;
  faceQPointOrders?: number[][];
  maxTemplateFitResidual?: number;
  targetFaceSolidAngle?: number;
  maxFaceSolidAngleResidual?: number;
  unitCenterRadii?: number[];
  maxCenterRadiusResidual?: number;
}

function pointIndex(slot: string): number {
  const match = /^q([1-9]\d*)$/.exec(slot);
  return match ? Number(match[1]) - 1 : -1;
}

export function inspectPointAssemblyClosure(
  qPoints: readonly Vec3[],
  poses: readonly RigidPose[],
  connections: readonly UnitConnection[],
  pointTolerance: number,
  unitFoldPoseVerified: boolean,
): PointAssemblyClosureInspection {
  if (poses.length < 2 || connections.length === 0) {
    throw new Error('Point assembly closure requires at least two poses and one contact.');
  }
  if (!Number.isFinite(pointTolerance) || pointTolerance <= 0) {
    throw new Error('Point assembly closure tolerance must be finite and positive.');
  }
  if (qPoints.length < 3 || qPoints.some((point) => point.some((value) => !Number.isFinite(value)))) {
    throw new Error('Point assembly closure requires at least three finite local q points.');
  }

  const rigidBodyDof = (poses.length - 1) * 6;
  const jacobianRows: number[][] = [];
  let squaredResidualSum = 0;
  let maxContactResidual = 0;

  for (const connection of connections) {
    const qIndexA = pointIndex(connection.slotA);
    const qIndexB = pointIndex(connection.slotB);
    const poseA = poses[connection.unitA];
    const poseB = poses[connection.unitB];
    const qPointA = qPoints[qIndexA];
    const qPointB = qPoints[qIndexB];
    if (
      connection.kind !== 'vertex-q'
      || qIndexA < 0
      || qIndexA >= qPoints.length
      || qIndexB < 0
      || qIndexB >= qPoints.length
      || !poseA
      || !poseB
    ) {
      throw new Error(`Point assembly contact "${connection.id}" has invalid unit or q-point indices.`);
    }

    const worldA = applyPose(qPointA!, poseA);
    const worldB = applyPose(qPointB!, poseB);
    const error: Vec3 = [
      worldA[0] - worldB[0],
      worldA[1] - worldB[1],
      worldA[2] - worldB[2],
    ];
    const residual = Math.hypot(...error);
    maxContactResidual = Math.max(maxContactResidual, residual);
    squaredResidualSum += residual * residual;

    const relativeA: Vec3 = [
      worldA[0] - poseA.translation[0],
      worldA[1] - poseA.translation[1],
      worldA[2] - poseA.translation[2],
    ];
    const relativeB: Vec3 = [
      worldB[0] - poseB.translation[0],
      worldB[1] - poseB.translation[1],
      worldB[2] - poseB.translation[2],
    ];
    const rotationalA: Vec3[] = [
      [0, -relativeA[2], relativeA[1]],
      [relativeA[2], 0, -relativeA[0]],
      [-relativeA[1], relativeA[0], 0],
    ];
    const rotationalB: Vec3[] = [
      [0, -relativeB[2], relativeB[1]],
      [relativeB[2], 0, -relativeB[0]],
      [-relativeB[1], relativeB[0], 0],
    ];

    for (let coordinate = 0; coordinate < 3; coordinate++) {
      const row = new Array<number>(rigidBodyDof).fill(0);
      for (const [unitIndex, relative, sign] of [
        [connection.unitA, rotationalA, 1],
        [connection.unitB, rotationalB, -1],
      ] as const) {
        if (unitIndex === 0) continue;
        const column = (unitIndex - 1) * 6;
        row[column + coordinate] += sign;
        for (let axis = 0; axis < 3; axis++) {
          row[column + 3 + axis] += sign * relative[axis]![coordinate]!;
        }
      }
      jacobianRows.push(row);
    }
  }

  const jacobian = jacobianSingularityReport(jacobianRows);
  return {
    unitFoldPoseVerified,
    contactCount: connections.length,
    maxContactResidual,
    rmsContactResidual: Math.sqrt(squaredResidualSum / connections.length),
    pointTolerance,
    pointContactsClosed: maxContactResidual <= pointTolerance,
    rigidBodyDof,
    mobilityDof: Math.max(0, rigidBodyDof - jacobian.rank),
    jacobian,
  };
}
