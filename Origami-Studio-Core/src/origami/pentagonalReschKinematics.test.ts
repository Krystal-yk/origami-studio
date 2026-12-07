import { describe, expect, it } from 'vitest';
import { dist, numericRank } from './se3';
import {
  PENTA_A_OVER_SIDE,
  PENTA_B_OVER_SIDE,
  PENTA_THETA_DIM,
  clampPentaTheta,
  clampStarDepth,
  flapPoseJacobianWrtStarDepth,
  foldPentagonFromTheta,
  pentaThetaJacobian,
  regularPentagonVertices,
} from './pentagonalReschKinematics';

describe('PentagonalReschUnit 5-DOF forward kinematics', () => {
  it('exposes five independent flap angles and five outer q slots', () => {
    const side = 10;
    const theta = clampPentaTheta([0.2, 0.3, 0.4, 0.5, 0.6]);
    const frame = foldPentagonFromTheta(side, theta);
    expect(PENTA_THETA_DIM).toBe(5);
    expect(frame.theta).toEqual(theta);
    expect(frame.q).toHaveLength(5);
    expect(frame.p).toHaveLength(5);
    expect(frame.slots.filter((s) => s.slot.startsWith('q'))).toHaveLength(5);
    expect(frame.edges.filter((e) => e.kind === 'a')).toHaveLength(5);
    expect(frame.edges.filter((e) => e.kind === 'b')).toHaveLength(5);
    const aLen = side * PENTA_A_OVER_SIDE;
    const bLen = side * PENTA_B_OVER_SIDE;
    for (const edge of frame.edges) {
      expect(edge.len).toBeCloseTo(edge.kind === 'a' ? aLen : bLen, 9);
    }
    const pent = regularPentagonVertices(side);
    for (let i = 0; i < 5; i++) {
      expect(dist(frame.p[i], pent[i])).toBeLessThan(1e-12);
    }
  });

  it('keeps flap i independent: Δθ_i moves only q_i', () => {
    const side = 10;
    const base = clampPentaTheta([0.25, 0.25, 0.25, 0.25, 0.25]);
    const flat = foldPentagonFromTheta(side, base);
    for (let k = 0; k < 5; k++) {
      const trial = [...base] as typeof base;
      trial[k] = 0.55;
      const hit = foldPentagonFromTheta(side, trial);
      expect(dist(hit.q[k], flat.q[k])).toBeGreaterThan(1e-4);
      for (let j = 0; j < 5; j++) {
        if (j === k) continue;
        expect(dist(hit.q[j], flat.q[j])).toBeLessThan(1e-12);
        expect(dist(hit.p[j], flat.p[j])).toBeLessThan(1e-12);
      }
    }
  });

  it('has full rank-5 Jacobian so the five dihedrals are independent coordinates', () => {
    const J = pentaThetaJacobian(10, [0.3, 0.35, 0.4, 0.45, 0.5]);
    expect(J).toHaveLength(15);
    expect(J[0]).toHaveLength(5);
    expect(numericRank(J)).toBe(5);
  });

  it('cups the star with δ_star without stretching a/b/mountain', () => {
    const side = 10;
    const theta = clampPentaTheta([0.2, 0.25, 0.3, 0.35, 0.4]);
    const flat = foldPentagonFromTheta(side, theta, 0);
    const cupped = foldPentagonFromTheta(side, theta, 0.35 * side);
    expect(cupped.deltaStar).toBeCloseTo(clampStarDepth(0.35 * side, side), 12);
    const aLen = side * PENTA_A_OVER_SIDE;
    const bLen = side * PENTA_B_OVER_SIDE;
    for (let i = 0; i < 5; i++) {
      expect(dist(cupped.p[i], flat.p[i])).toBeLessThan(1e-12);
      expect(dist(cupped.p[i], cupped.p[(i + 1) % 5])).toBeCloseTo(side, 12);
      expect(dist(cupped.q[i], cupped.p[i])).toBeCloseTo(aLen, 9);
      expect(dist(cupped.q[i], cupped.p[(i + 1) % 5])).toBeCloseTo(bLen, 9);
      expect(dist(cupped.q[i], flat.q[i])).toBeGreaterThan(1e-4);
    }
    const Jδ = flapPoseJacobianWrtStarDepth(side, theta, 0.2 * side);
    expect(Jδ).toHaveLength(45);
    expect(Jδ[0]).toHaveLength(1);
    expect(numericRank(Jδ)).toBe(1);
    for (let i = 0; i < 5; i++) {
      for (let k = 0; k < 6; k++) {
        expect(Math.abs(Jδ[i * 9 + k][0])).toBeLessThan(1e-9);
      }
    }
  });
});
