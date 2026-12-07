import { describe, expect, it } from 'vitest';
import { alphaC, COMPACT_OMEGA_T, pairHingeTheta } from './alphaDrive';
import { OrigamiModel } from './OrigamiModel';
import { stampRttMinimumUnit } from './shapes';
import { rebuildFaces } from './facetDetection';
import { extractUnitRim } from './unitRim';
import { foldUnitKinematic } from './unitKinematics';

describe('α_C analytic drive', () => {
  it('is flat at ωt = 0 and 60° at the compact pose', () => {
    expect(alphaC(0)).toBe(0);
    expect(alphaC(COMPACT_OMEGA_T)).toBeCloseTo(Math.PI / 3, 10);
    expect(alphaC(Math.PI)).toBeCloseTo(Math.PI / 2, 10);
  });

  it('opens the 2-unit book from 0 to 90°', () => {
    expect(pairHingeTheta(0)).toBe(0);
    expect(pairHingeTheta(Math.PI)).toBeCloseTo(Math.PI / 2, 10);
  });
});

describe('unit forward kinematics', () => {
  it('lifts flap apices q off the plane as α_C grows', () => {
    const model = new OrigamiModel(0.05);
    stampRttMinimumUnit(model, { x: 0, y: 0 }, 20);
    rebuildFaces(model);
    const rim = extractUnitRim(model)!;
    const flat = foldUnitKinematic(model, 0);
    const packed = foldUnitKinematic(model, COMPACT_OMEGA_T);
    const qz = (fold: typeof flat) =>
      Math.abs(fold.vertexPositions.get(rim.rays[0].qId)?.[2] ?? 0);
    expect(qz(flat)).toBeLessThan(0.15);
    expect(qz(packed)).toBeGreaterThan(qz(flat) + 1);
    const m = model.getCrease(rim.rays[0].mId);
    expect(m?.rimRole).toBe('m1');
  });

  it('keeps the central triangle as the kinematic root (4 faces)', () => {
    const model = new OrigamiModel(0.05);
    stampRttMinimumUnit(model, { x: 0, y: 0 }, 20);
    rebuildFaces(model);
    const fold = foldUnitKinematic(model, COMPACT_OMEGA_T);
    expect(fold.facePanels.length).toBe(4);
    expect(fold.positions.length).toBeGreaterThan(0);
  });
});
