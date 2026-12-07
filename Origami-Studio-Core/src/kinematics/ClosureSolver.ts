import { analyticCapClosureAngle, getTopologyPreset } from '../parametric/TopologyPreset';
import {
  makeReschUnitConfig,
  reschUnitHasCollision,
  reschUnitSolidAngleTheta,
} from '../parametric/ReschGenerator';
import { evaluateAssembly } from '../parametric/MultiUnitAssembler';
import type { ReschUnitCount } from '../parametric/TopologyPreset';

export interface ClosureSolution {
  /** Chosen topology: number of minimum units tiling the shell. */
  readonly unitCount: ReschUnitCount;
  /** Edge length of the central equilateral triangle in model units (mm). */
  readonly sideLength: number;
  /** Closure drive angle (radians) for the master DOF. */
  readonly theta: number;
  /** Solid angle of one minimum unit at this θ. */
  readonly omegaUnit: number;
  /** Target solid angle per unit, Ω_target = 4π / N. */
  readonly omegaTarget: number;
  /** Total solid angle of the N-unit assembly at this θ. */
  readonly omegaTotal: number;
  /** Global closure residual |Ω_total − 4π|. */
  readonly omegaGlobalResidual: number;
  /** Mean radius of the unit's outer rim (proxy for shell radius). */
  readonly radius: number;
  /** Max relative deviation of the outer rim radii from the mean. */
  readonly radialEpsilon: number;
  /** Residual |Ω_unit − Ω_target| in steradians. */
  readonly residual: number;
  /** True if the search converged within the requested tolerance. */
  readonly converged: boolean;
  /** Number of iterations taken by the numeric solver. */
  readonly iterations: number;
  /**
   * Heuristic self-intersection flag: true when the surrogate solid angle
   * overshoots the target significantly or θ exceeds a safety threshold.
   */
  readonly isColliding: boolean;
}

export interface ClosureSolveOptions {
  /** Tolerance on |Ω_unit − Ω_target|; defaults to 1e-6 sr. */
  readonly tolerance?: number;
  /** Maximum bisection iterations; defaults to 64. */
  readonly maxIterations?: number;
  /**
   * Search bracket for θ (radians). The surrogate model is monotone on
   * [0, π], so this is a safe default.
   */
  readonly thetaMin?: number;
  readonly thetaMax?: number;
}

const DEFAULT_OPTS: Required<ClosureSolveOptions> = {
  tolerance: 1e-6,
  maxIterations: 64,
  thetaMin: 0,
  thetaMax: Math.PI,
};

export function solveClosureAngle(
  unitCount: ReschUnitCount,
  sideLength: number,
  opts: ClosureSolveOptions = {},
): ClosureSolution {
  const { tolerance, maxIterations, thetaMin, thetaMax } = {
    ...DEFAULT_OPTS,
    ...opts,
  };

  const preset = getTopologyPreset(unitCount);
  const config = makeReschUnitConfig(unitCount, sideLength);
  const target = preset.omegaTarget;

  let lo = thetaMin;
  let hi = thetaMax;
  let mid = 0;
  let omegaMid = 0;
  let residual = Infinity;

  // Simple monotone bisection in θ, relying on the surrogate model's Ω(θ)
  // being strictly increasing on [0, π].
  let iterations = 0;
  for (; iterations < maxIterations; iterations++) {
    mid = 0.5 * (lo + hi);
    omegaMid = reschUnitSolidAngleTheta(mid, config);
    residual = Math.abs(omegaMid - target);

    if (residual < tolerance || hi - lo < 1e-7) break;

    if (omegaMid > target) hi = mid;
    else lo = mid;
  }

  const converged =
    target === 0 ? residual < tolerance : residual / target < 0.05;
  // Geometric collision test based on panel proximity / interference for the
  // true Resch unit. This replaces the earlier spherical-cap heuristic.
  const isColliding = reschUnitHasCollision(mid, config);

  // Global assembly metrics for reporting / UI (Ω_total and radial variance).
  const assembly = evaluateAssembly(mid, config);

  return {
    unitCount,
    sideLength,
    theta: mid,
    omegaUnit: assembly.omegaUnit,
    omegaTotal: assembly.omegaTotal,
    omegaGlobalResidual: assembly.omegaGlobalResidual,
    omegaTarget: target,
    residual,
    converged,
    iterations,
    isColliding,
    radius: assembly.radius,
    radialEpsilon: assembly.radialEpsilon,
  };
}

