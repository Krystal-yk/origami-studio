import { OrigamiModel } from './OrigamiModel';
import { clampFoldFractionSingularity } from './constraintSolver';
import { analyzeFoldCollisions } from './interference';

export interface DriveSafety {
  safe: boolean;
  reason?: string;
}

export interface DriveClampResult {
  value: number;
  limited: boolean;
  reason?: string;
  sampleCount: number;
}

export const MAX_ASSEMBLY_DRIVE_SAMPLE_STEP = Math.PI / 1024;

/**
 * Walk a drive path in bounded increments and bisect the first unsafe sample.
 * This is a conservative runtime guard over the tested samples, not a CCD proof.
 */
export function clampDriveAtFirstUnsafe(
  previous: number,
  proposed: number,
  inspect: (value: number) => DriveSafety,
  maxStep = MAX_ASSEMBLY_DRIVE_SAMPLE_STEP,
  bisectionSteps = 28,
): DriveClampResult {
  if (
    !Number.isFinite(previous)
    || !Number.isFinite(proposed)
    || !Number.isFinite(maxStep)
    || maxStep <= 0
    || !Number.isInteger(bisectionSteps)
    || bisectionSteps < 1
  ) {
    throw new Error('Drive clamp requires finite endpoints, a positive step, and valid bisection steps.');
  }

  const start = inspect(previous);
  if (!start.safe) {
    return {
      value: previous,
      limited: true,
      reason: start.reason ?? 'The current assembly pose is not safe.',
      sampleCount: 1,
    };
  }
  if (previous === proposed) {
    return { value: proposed, limited: false, sampleCount: 1 };
  }

  const intervalCount = Math.max(1, Math.ceil(Math.abs(proposed - previous) / maxStep));
  let safeFraction = 0;
  let sampleCount = 1;
  for (let index = 1; index <= intervalCount; index++) {
    const fraction = index / intervalCount;
    const value = previous + (proposed - previous) * fraction;
    const inspection = inspect(value);
    sampleCount += 1;
    if (inspection.safe) {
      safeFraction = fraction;
      continue;
    }

    let unsafeFraction = fraction;
    let reason = inspection.reason;
    for (let iteration = 0; iteration < bisectionSteps; iteration++) {
      const midpoint = (safeFraction + unsafeFraction) / 2;
      const midpointInspection = inspect(previous + (proposed - previous) * midpoint);
      sampleCount += 1;
      if (midpointInspection.safe) {
        safeFraction = midpoint;
      } else {
        unsafeFraction = midpoint;
        reason = midpointInspection.reason ?? reason;
      }
    }
    return {
      value: previous + (proposed - previous) * safeFraction,
      limited: true,
      reason: reason ?? 'The next assembly pose is unsafe.',
      sampleCount,
    };
  }

  return { value: proposed, limited: false, sampleCount };
}

export function hasPhysicalCollision(model: OrigamiModel, foldFraction: number): boolean {
  return analyzeFoldCollisions(model, foldFraction).hasCollision;
}

/** Clamp global fold toward `proposed` without crossing into a colliding pose. */
export function clampFoldFraction(
  model: OrigamiModel,
  prevFold: number,
  proposedFold: number,
): number {
  const next = clampFoldFractionSingularity(proposedFold);
  if (!hasPhysicalCollision(model, next)) return next;
  if (Math.abs(next - prevFold) < 1e-8) return prevFold;
  if (!hasPhysicalCollision(model, prevFold)) {
    let lo = Math.min(prevFold, next);
    let hi = Math.max(prevFold, next);
    if (hasPhysicalCollision(model, lo)) return prevFold;
    for (let k = 0; k < 28; k++) {
      const mid = (lo + hi) / 2;
      if (hasPhysicalCollision(model, mid)) hi = mid;
      else lo = mid;
    }
    return lo;
  }
  return prevFold;
}

/** Clamp motor drive angle (radians) on an existing clone-safe model. */
export function clampMotorDriveAngle(
  model: OrigamiModel,
  foldFraction: number,
  motorId: string,
  prevDrive: number,
  proposedDrive: number,
): number {
  const target = Math.max(-Math.PI, Math.min(Math.PI, proposedDrive));
  const m = model.clone();
  const mot = m.actuators.get(motorId);
  if (!mot || mot.kind !== 'motor') return target;
  mot.angle = target;
  if (!hasPhysicalCollision(m, foldFraction)) return target;
  if (Math.abs(target - prevDrive) < 1e-8) return prevDrive;
  const m0 = model.clone();
  const m0mot = m0.actuators.get(motorId);
  if (!m0mot || m0mot.kind !== 'motor') return prevDrive;
  m0mot.angle = prevDrive;
  if (hasPhysicalCollision(m0, foldFraction)) return prevDrive;
  let lo = Math.min(prevDrive, target);
  let hi = Math.max(prevDrive, target);
  for (let k = 0; k < 28; k++) {
    const mid = (lo + hi) / 2;
    const test = model.clone();
    const tm = test.actuators.get(motorId);
    if (!tm || tm.kind !== 'motor') break;
    tm.angle = mid;
    if (hasPhysicalCollision(test, foldFraction)) hi = mid;
    else lo = mid;
  }
  return lo;
}
