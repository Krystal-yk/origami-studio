import { signedSolidAngleOfTriangle } from '../kinematics/SolidAngleSolver';
import type { UnitConnection } from './connectionTable';
import {
  add,
  applyMat3,
  applyPose,
  axisAngleToMat,
  cross,
  dist,
  mulMat3,
  normalise,
  rotationFromTo,
  scale,
  sub,
  type RigidPose,
  type Vec3,
} from './se3';

export interface GenericFoldObjective {
  origin: Vec3;
  targetSolidAngle: number;
  unitSolidAngles: number[];
  unitCenterRadii: number[];
  maxSolidAngleResidual: number;
  maxRelativeCenterRadiusResidual: number;
  cost: number;
}

export interface GenericUnitPoseFit {
  poses: RigidPose[];
  objective: GenericFoldObjective;
  maxContactGap: number;
  iterations: number;
}

const CONTACT_WEIGHT = 1e3;
const MAX_POSE_FIT_ITERATIONS = 120;

function subtract(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function polygonSolidAngle(points: readonly Vec3[], origin: Vec3): number {
  if (points.length < 3) return Number.NaN;
  const rays = points.map((point) => subtract(point, origin));
  let signedAngle = 0;
  for (let index = 1; index < rays.length - 1; index++) {
    signedAngle += signedSolidAngleOfTriangle(rays[0]!, rays[index]!, rays[index + 1]!);
  }
  return Math.abs(signedAngle);
}

function findRadiusForSolidAngle(
  qPoints: readonly Vec3[],
  localCenter: Vec3,
  normal: Vec3,
  targetSolidAngle: number,
  meanEdge: number,
): number | null {
  const orientToNormal = rotationFromTo(normal, [0, 0, 1]);
  const centeredPoints = qPoints.map((point) =>
    applyMat3(orientToNormal, sub(point, localCenter)));
  const solidAngleAt = (radius: number): number =>
    polygonSolidAngle(centeredPoints, [0, 0, -radius]);
  let low = Math.max(meanEdge * 1e-8, 1e-10);
  let high = Math.max(meanEdge, 1);
  let highAngle = solidAngleAt(high);
  for (let iteration = 0; iteration < 64 && highAngle > targetSolidAngle; iteration++) {
    high *= 2;
    highAngle = solidAngleAt(high);
  }
  if (
    !Number.isFinite(highAngle)
    || highAngle > targetSolidAngle
    || solidAngleAt(low) < targetSolidAngle
  ) {
    return null;
  }
  for (let iteration = 0; iteration < 64; iteration++) {
    const middle = (low + high) / 2;
    if (solidAngleAt(middle) > targetSolidAngle) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

export function evaluateGenericFoldObjective(
  unitQPointLoops: readonly (readonly Vec3[])[],
  unitCenters: readonly Vec3[],
): GenericFoldObjective | null {
  if (
    unitQPointLoops.length < 2
    || unitCenters.length !== unitQPointLoops.length
    || unitQPointLoops.some((loop) =>
      loop.length < 3 || loop.some((point) => point.some((value) => !Number.isFinite(value))))
    || unitCenters.some((point) => point.some((value) => !Number.isFinite(value)))
  ) {
    return null;
  }

  const count = unitCenters.length;
  const origin: Vec3 = [0, 0, 0];
  for (const center of unitCenters) {
    origin[0] += center[0] / count;
    origin[1] += center[1] / count;
    origin[2] += center[2] / count;
  }
  const unitSolidAngles = unitQPointLoops.map((loop) => polygonSolidAngle(loop, origin));
  const unitCenterRadii = unitCenters.map((center) => distance(center, origin));
  if (
    unitSolidAngles.some((angle) => !Number.isFinite(angle))
    || unitCenterRadii.some((radius) => !Number.isFinite(radius))
  ) {
    return null;
  }

  const targetSolidAngle = (4 * Math.PI) / count;
  const meanRadius = unitCenterRadii.reduce((sum, radius) => sum + radius, 0) / count;
  if (meanRadius <= 1e-12) return null;

  const maxSolidAngleResidual = Math.max(
    ...unitSolidAngles.map((angle) => Math.abs(angle - targetSolidAngle)),
  );
  const maxRelativeCenterRadiusResidual = Math.max(
    ...unitCenterRadii.map((radius) => Math.abs(radius - meanRadius) / meanRadius),
  );
  const angularCost = unitSolidAngles.reduce(
    (sum, angle) => sum + ((angle - targetSolidAngle) / targetSolidAngle) ** 2,
    0,
  ) / count;
  const radialCost = unitCenterRadii.reduce(
    (sum, radius) => sum + ((radius - meanRadius) / meanRadius) ** 2,
    0,
  ) / count;

  return {
    origin,
    targetSolidAngle,
    unitSolidAngles,
    unitCenterRadii,
    maxSolidAngleResidual,
    maxRelativeCenterRadiusResidual,
    cost: angularCost + radialCost,
  };
}

function qPointIndex(slot: string): number {
  const match = /^q([1-9]\d*)$/.exec(slot);
  return match ? Number(match[1]) - 1 : -1;
}

function updatePose(pose: RigidPose, delta: readonly number[], scale: number): RigidPose {
  const rotationDelta = axisAngleToMat(delta[3]!, delta[4]!, delta[5]!);
  return {
    rotation: mulMat3(rotationDelta, pose.rotation),
    translation: add(pose.translation, [
      delta[0]! * scale,
      delta[1]! * scale,
      delta[2]! * scale,
    ]),
    center: [...pose.center],
  };
}

function solveDampedNormalEquations(jacobian: number[][], residuals: number[], damping: number): number[] | null {
  const variableCount = jacobian[0]?.length ?? 0;
  if (variableCount === 0 || jacobian.length !== residuals.length) return null;
  const matrix = Array.from({ length: variableCount }, () => new Array<number>(variableCount + 1).fill(0));
  for (let row = 0; row < jacobian.length; row++) {
    const values = jacobian[row]!;
    for (let a = 0; a < variableCount; a++) {
      matrix[a]![variableCount] -= values[a]! * residuals[row]!;
      for (let b = 0; b < variableCount; b++) {
        matrix[a]![b] += values[a]! * values[b]!;
      }
    }
  }
  for (let index = 0; index < variableCount; index++) matrix[index]![index] += damping;

  for (let column = 0; column < variableCount; column++) {
    let pivot = column;
    for (let row = column + 1; row < variableCount; row++) {
      if (Math.abs(matrix[row]![column]!) > Math.abs(matrix[pivot]![column]!)) pivot = row;
    }
    if (Math.abs(matrix[pivot]![column]!) < 1e-20) return null;
    [matrix[column], matrix[pivot]] = [matrix[pivot]!, matrix[column]!];
    const divisor = matrix[column]![column]!;
    for (let index = column; index <= variableCount; index++) {
      matrix[column]![index] /= divisor;
    }
    for (let row = 0; row < variableCount; row++) {
      if (row === column) continue;
      const factor = matrix[row]![column]!;
      for (let index = column; index <= variableCount; index++) {
        matrix[row]![index] -= factor * matrix[column]![index]!;
      }
    }
  }
  return matrix.map((row) => row[variableCount]!);
}

function residualCost(residuals: readonly number[]): number {
  return residuals.reduce((sum, value) => sum + value * value, 0);
}

export function fitGenericUnitPoses(
  unitQPointLoops: readonly (readonly Vec3[])[],
  unitCenters: readonly Vec3[],
  seedPoses: readonly RigidPose[],
  connections: readonly UnitConnection[],
  maxIterations = MAX_POSE_FIT_ITERATIONS,
): GenericUnitPoseFit | null {
  if (
    seedPoses.length !== unitQPointLoops.length
    || connections.length === 0
    || connections.some((connection) =>
      connection.kind !== 'vertex-q'
      || !seedPoses[connection.unitA]
      || !seedPoses[connection.unitB]
      || qPointIndex(connection.slotA) >= unitQPointLoops[connection.unitA]!.length
      || qPointIndex(connection.slotB) >= unitQPointLoops[connection.unitB]!.length
      || qPointIndex(connection.slotA) < 0
      || qPointIndex(connection.slotB) < 0)
  ) {
    return null;
  }
  const meanEdge = unitQPointLoops.reduce((sum, loop) => sum + qSideLength(loop), 0)
    / unitQPointLoops.length;
  if (!Number.isFinite(meanEdge) || meanEdge <= 1e-12) return null;

  const basePoses = seedPoses.map((pose) => ({
    rotation: [...pose.rotation],
    translation: [...pose.translation] as Vec3,
    center: [...pose.center] as Vec3,
  }));
  const variableCount = (basePoses.length - 1) * 6;
  let poses = basePoses;
  const buildContactResiduals = (current: readonly RigidPose[]): number[] => {
    const residuals: number[] = [];
    for (const connection of connections) {
      const pointA = unitQPointLoops[connection.unitA]![qPointIndex(connection.slotA)]!;
      const pointB = unitQPointLoops[connection.unitB]![qPointIndex(connection.slotB)]!;
      const error = sub(applyPose(pointA, current[connection.unitA]!), applyPose(pointB, current[connection.unitB]!));
      residuals.push(error[0] / meanEdge, error[1] / meanEdge, error[2] / meanEdge);
    }
    return residuals;
  };
  const buildResiduals = (current: readonly RigidPose[]): number[] | null => {
    const residuals = buildContactResiduals(current).map((value) => value * CONTACT_WEIGHT);
    const worldQLoops = unitQPointLoops.map((loop, unitIndex) =>
      loop.map((point) => applyPose(point, current[unitIndex]!)));
    const worldCenters = unitCenters.map((point, unitIndex) =>
      applyPose(point, current[unitIndex]!));
    const objective = evaluateGenericFoldObjective(worldQLoops, worldCenters);
    if (!objective) return null;
    for (const angle of objective.unitSolidAngles) {
      residuals.push((angle - objective.targetSolidAngle) / objective.targetSolidAngle);
    }
    const meanRadius = objective.unitCenterRadii.reduce((sum, radius) => sum + radius, 0)
      / objective.unitCenterRadii.length;
    for (const radius of objective.unitCenterRadii) {
      residuals.push((radius - meanRadius) / meanRadius);
    }
    return residuals;
  };
  const applyDelta = (current: readonly RigidPose[], delta: readonly number[]): RigidPose[] => {
    const result = current.map((pose) => ({
      rotation: [...pose.rotation],
      translation: [...pose.translation] as Vec3,
      center: [...pose.center] as Vec3,
    }));
    for (let unit = 1; unit < result.length; unit++) {
      const offset = (unit - 1) * 6;
      result[unit] = updatePose(result[unit]!, delta.slice(offset, offset + 6), meanEdge);
    }
    return result;
  };

  let residuals = buildResiduals(poses);
  if (!residuals) return null;
  let cost = residualCost(residuals);
  let damping = 1e-6;
  let iterations = 0;
  for (; iterations < maxIterations && variableCount > 0; iterations++) {
    const jacobian = Array.from({ length: residuals.length }, () =>
      new Array<number>(variableCount).fill(0));
    const stepSize = 1e-6;
    for (let variable = 0; variable < variableCount; variable++) {
      const perturbation = new Array<number>(variableCount).fill(0);
      perturbation[variable] = stepSize;
      const shiftedResiduals = buildResiduals(applyDelta(poses, perturbation));
      if (!shiftedResiduals || shiftedResiduals.length !== residuals.length) return null;
      for (let row = 0; row < residuals.length; row++) {
        jacobian[row]![variable] = (shiftedResiduals[row]! - residuals[row]!) / stepSize;
      }
    }
    const step = solveDampedNormalEquations(jacobian, residuals, damping);
    if (!step || step.some((value) => !Number.isFinite(value))) return null;
    let accepted = false;
    for (let lineSearch = 0; lineSearch < 10; lineSearch++) {
      const factor = 2 ** -lineSearch;
      const trial = applyDelta(poses, step.map((value) => value * factor));
      const trialResiduals = buildResiduals(trial);
      if (!trialResiduals) continue;
      const trialCost = residualCost(trialResiduals);
      if (trialCost < cost) {
        poses = trial;
        residuals = trialResiduals;
        cost = trialCost;
        damping = Math.max(1e-12, damping * 0.3);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      damping *= 10;
      if (damping > 1e6) break;
    }
    if (cost < 1e-12) break;
  }

  for (let iteration = 0; iteration < 16 && variableCount > 0; iteration++) {
    const contactResiduals = buildContactResiduals(poses);
    const maxScaledGap = Math.max(...connections.map((connection) => {
      const pointA = unitQPointLoops[connection.unitA]![qPointIndex(connection.slotA)]!;
      const pointB = unitQPointLoops[connection.unitB]![qPointIndex(connection.slotB)]!;
      return dist(applyPose(pointA, poses[connection.unitA]!), applyPose(pointB, poses[connection.unitB]!)) / meanEdge;
    }));
    if (maxScaledGap <= 1e-10) break;
    const jacobian = Array.from({ length: contactResiduals.length }, () =>
      new Array<number>(variableCount).fill(0));
    const stepSize = 1e-6;
    for (let variable = 0; variable < variableCount; variable++) {
      const perturbation = new Array<number>(variableCount).fill(0);
      perturbation[variable] = stepSize;
      const shifted = buildContactResiduals(applyDelta(poses, perturbation));
      for (let row = 0; row < contactResiduals.length; row++) {
        jacobian[row]![variable] = (shifted[row]! - contactResiduals[row]!) / stepSize;
      }
    }
    const step = solveDampedNormalEquations(jacobian, contactResiduals, 1e-8);
    if (!step || step.some((value) => !Number.isFinite(value))) break;
    const contactCost = residualCost(contactResiduals);
    let accepted = false;
    for (let lineSearch = 0; lineSearch < 10; lineSearch++) {
      const trial = applyDelta(poses, step.map((value) => value * (2 ** -lineSearch)));
      const trialCost = residualCost(buildContactResiduals(trial));
      if (trialCost < contactCost) {
        poses = trial;
        accepted = true;
        break;
      }
    }
    if (!accepted) break;
  }

  const maxContactGap = Math.max(...connections.map((connection) => {
    const pointA = unitQPointLoops[connection.unitA]![qPointIndex(connection.slotA)]!;
    const pointB = unitQPointLoops[connection.unitB]![qPointIndex(connection.slotB)]!;
    return dist(applyPose(pointA, poses[connection.unitA]!), applyPose(pointB, poses[connection.unitB]!));
  }));
  const worldQLoops = unitQPointLoops.map((loop, unitIndex) =>
    loop.map((point) => applyPose(point, poses[unitIndex]!)));
  const worldCenters = unitCenters.map((point, unitIndex) =>
    applyPose(point, poses[unitIndex]!));
  const objective = evaluateGenericFoldObjective(worldQLoops, worldCenters);
  return objective
    ? { poses, objective, maxContactGap, iterations }
    : null;
}

function qSideLength(points: readonly Vec3[]): number {
  return points.reduce((sum, point, index) =>
    sum + dist(point, points[(index + 1) % points.length]!), 0) / points.length;
}

export function createGenericSphericalPoseSeed(
  qPoints: readonly Vec3[],
  localCenter: Vec3,
  unitCount: number,
  phase = 0,
): RigidPose[] | null {
  if (
    qPoints.length < 3
    || unitCount < 2
    || qPoints.some((point) => point.some((value) => !Number.isFinite(value)))
    || localCenter.some((value) => !Number.isFinite(value))
  ) {
    return null;
  }
  const normal = normalise(cross(sub(qPoints[1]!, qPoints[0]!), sub(qPoints[2]!, qPoints[0]!)));
  const meanEdge = qSideLength(qPoints);
  const targetSolidAngle = (4 * Math.PI) / unitCount;
  const seedRadius = findRadiusForSolidAngle(
    qPoints,
    localCenter,
    normal,
    targetSolidAngle,
    meanEdge,
  );
  if (!seedRadius || !Number.isFinite(seedRadius) || seedRadius <= 1e-12) return null;

  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const directions: Vec3[] = [];
  if (unitCount % 2 === 0) {
    const hemisphere: Vec3[] = [];
    for (let index = 0; index < unitCount / 2; index++) {
      const z = (index + 0.5) / (unitCount / 2);
      const radial = Math.sqrt(Math.max(0, 1 - z * z));
      const angle = goldenAngle * index + phase;
      hemisphere.push([radial * Math.cos(angle), radial * Math.sin(angle), z]);
    }
    directions.push(...hemisphere, ...hemisphere.map((direction) => scale(direction, -1)));
  } else {
    for (let index = 0; index < unitCount; index++) {
      const z = 1 - (2 * (index + 0.5)) / unitCount;
      const radial = Math.sqrt(Math.max(0, 1 - z * z));
      const angle = goldenAngle * index + phase;
      directions.push([radial * Math.cos(angle), radial * Math.sin(angle), z]);
    }
  }
  return directions.map((direction) => {
    const rotation = rotationFromTo(normal, direction);
    const center = scale(direction, seedRadius);
    return {
      rotation,
      translation: sub(center, applyMat3(rotation, localCenter)),
      center: [0, 0, 0],
    };
  });
}
