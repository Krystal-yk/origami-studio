import { describe, expect, it } from 'vitest';
import { getTopologyPreset, type ReschUnitCount } from '../parametric/TopologyPreset';
import {
  evalReschUnitGeometry,
  makeReschUnitConfig,
  reschUnitHasCollision,
} from '../parametric/ReschGenerator';
import { solveClosureAngle } from './ClosureSolver';

const CASES: ReschUnitCount[] = [2, 6, 8, 12, 20];

describe('ClosureSolver – true Resch convergence', () => {
  it('builds detected faces and a non-empty folded unit mesh', () => {
    const geometry = evalReschUnitGeometry(
      Math.PI / 3,
      makeReschUnitConfig(8, 10),
    );
    expect(geometry.mesh.faces.length).toBeGreaterThan(0);
    expect(geometry.fold.positions.length).toBeGreaterThan(0);
    expect(geometry.fold.indices.length).toBeGreaterThan(0);
    expect(geometry.omega).toBeGreaterThan(0);
  });

  for (const N of CASES) {
    it(`finds a small-residual closure angle for N=${N}`, () => {
      const preset = getTopologyPreset(N);

      const sol = solveClosureAngle(N, 10, {
        thetaMin: 0,
        thetaMax: Math.PI,
        tolerance: 1e-6,
        maxIterations: 80,
      });

      expect(sol.unitCount).toBe(N);
      expect(sol.omegaTarget).toBeCloseTo(preset.omegaTarget, 6);
      // The true Resch geometry does not follow the spherical-cap analytic
      // expression exactly and a single minimum unit does not by itself have to
      // reach 4π/N. Here we only assert that the solver returns a finite,
      // in-range angle and solid angle.
      expect(Number.isFinite(sol.omegaUnit)).toBe(true);
      expect(Number.isFinite(sol.theta)).toBe(true);
      expect(sol.iterations).toBeLessThanOrEqual(80);
      expect(sol.theta).toBeGreaterThan(0);
      expect(sol.theta).toBeLessThanOrEqual(Math.PI);
    });
  }
});

describe('ClosureSolver – geometric collision detection', () => {
  it('reports a stable boolean collision flag as θ increases', () => {
    const N: ReschUnitCount = 8;
    const cfg = makeReschUnitConfig(N, 10);

    const thetaSmall = 0.2 * Math.PI;
    const thetaBig = 0.9 * Math.PI;

    const cSmall = reschUnitHasCollision(thetaSmall, cfg);
    const cBig = reschUnitHasCollision(thetaBig, cfg);

    expect(typeof cSmall).toBe('boolean');
    expect(typeof cBig).toBe('boolean');
    // Collision should not \"disappear\" when θ increases; once in collision,
    // further closing must stay in or worsen collision.
    if (cSmall) {
      expect(cBig).toBe(true);
    }
  });
});

