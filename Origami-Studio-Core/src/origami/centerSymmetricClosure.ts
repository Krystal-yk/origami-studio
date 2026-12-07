import { OrigamiModel } from './OrigamiModel';
import { analyticCapClosureAngle } from '../parametric/TopologyPreset';
import { clampFoldFractionSingularity } from './constraintSolver';
import type { ReschUnitCount } from '../parametric/TopologyPreset';

const DESIGN_FALLBACK = Math.PI / 2;

/** Largest authored |mountain/valley| amplitude; used as the 1-DOF scale. */
export function designFoldAmplitude(model: OrigamiModel): number {
  let amp = 0;
  for (const crease of model.creases.values()) {
    if (crease.type === 'mountain' || crease.type === 'valley') {
      amp = Math.max(amp, Math.abs(crease.foldAngle));
    }
  }
  return amp > 1e-6 ? amp : DESIGN_FALLBACK;
}

/** Center-symmetric closure angle θ = 2 arccos(1 − 2/N). */
export function symmetricClosureTheta(unitCount: ReschUnitCount): number {
  return analyticCapClosureAngle(unitCount);
}

/**
 * Every mountain shares +A, every valley −A. Border/cut stay 0 in the net
 * and become inter-unit connecting hinges when copies are identified.
 * A is the design amplitude (π/2) so the slider can pass through the
 * analytic closure pose θ/A.
 */
export function applyCenterSymmetricClosureAngles(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
): number {
  const theta = symmetricClosureTheta(unitCount);
  const design = DESIGN_FALLBACK;
  for (const crease of model.creases.values()) {
    if (crease.type === 'mountain') crease.foldAngle = design;
    else if (crease.type === 'valley') crease.foldAngle = -design;
  }
  return theta;
}

/**
 * Global fold fraction at which the symmetric drive reaches the analytic
 * closure angle for this N-unit topology.
 */
export function closureDriveFraction(
  unitCount: ReschUnitCount,
  amplitude: number,
): number {
  const theta = symmetricClosureTheta(unitCount);
  const denom = amplitude > 1e-6 ? amplitude : DESIGN_FALLBACK;
  return clampFoldFractionSingularity(theta / denom);
}
