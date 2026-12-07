import { describe, expect, it } from 'vitest';
import { COMPACT_OMEGA_T } from './alphaDrive';
import {
  GeometryMismatchError,
  compareCongruence,
  metricMatchingKappa,
  triangleSides,
  verifyCongruence,
} from './geometryCongruence';
import { analyticTriangleQs, icosahedralMetricMatch } from './icosahedralMetric';

describe('heterogeneous metric matching', () => {
  it('accepts a uniformly scaled congruent triangle and reports κ', () => {
    const gap: Array<[number, number, number]> = [
      [0, 0, 0],
      [2, 0, 0],
      [1, Math.sqrt(3), 0],
    ];
    const unit = gap.map((p) => [p[0] * 0.4, p[1] * 0.4, p[2] * 0.4] as [number, number, number]);
    const report = verifyCongruence(gap, unit);
    expect(report.ok).toBe(true);
    expect(report.similar).toBe(true);
    expect(report.kappa).toBeCloseTo(2.5, 12);
    expect(report.maxSideDelta).toBeLessThan(1e-12);
  });

  it('throws GeometryMismatchError when the triangles are not similar', () => {
    const gap: Array<[number, number, number]> = [
      [0, 0, 0],
      [2, 0, 0],
      [1, Math.sqrt(3), 0],
    ];
    const unit: Array<[number, number, number]> = [
      [0, 0, 0],
      [2, 0, 0],
      [0.2, 0.4, 0],
    ];
    expect(() => verifyCongruence(gap, unit)).toThrow(GeometryMismatchError);
    const report = compareCongruence(gap, unit);
    expect(report.ok).toBe(false);
    expect(report.similar).toBe(false);
    expect(metricMatchingKappa(report.gapSides, report.unitSides)).toBeGreaterThan(0);
  });

  it('does not sample 12 pentagon poses: C3 + γ* makes Q = L_gap at κ = 1', () => {
    const match = icosahedralMetricMatch({ mountain: 20, omegaT: COMPACT_OMEGA_T });
    expect(match.congruence.similar).toBe(true);
    expect(match.congruence.ok).toBe(true);
    expect(match.c3Spread).toBeLessThan(1e-12);
    expect(match.Q).toBeCloseTo(match.L_gap, 12);
    expect(match.kappa).toBeCloseTo(1, 10);
    expect(triangleSides(
      analyticTriangleQs(20, match.theta, match.gamma)[0],
      analyticTriangleQs(20, match.theta, match.gamma)[1],
      analyticTriangleQs(20, match.theta, match.gamma)[2],
    )[0]).toBeCloseTo(match.L_gap, 10);
  });
});
