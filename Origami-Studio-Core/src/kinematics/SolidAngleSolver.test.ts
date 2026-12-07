import { describe, expect, it } from 'vitest';
import {
  DEGENERACY_EPSILON,
  Vec3Like,
  signedSolidAngleOfTriangle,
  solidAngleOfTriangle,
} from './SolidAngleSolver';

const TAU = Math.PI * 2;

describe('solidAngleOfTriangle – basic cases', () => {
  it('returns π/2 sr for the orthant triangle (1,0,0),(0,1,0),(0,0,1)', () => {
    const a: Vec3Like = [1, 0, 0];
    const b: Vec3Like = [0, 1, 0];
    const c: Vec3Like = [0, 0, 1];

    const omega = solidAngleOfTriangle(a, b, c);
    expect(omega).toBeCloseTo(Math.PI / 2, 10);
  });

  it('is permutation-invariant in the vertices', () => {
    const pts: Vec3Like[] = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const [a, b, c] = pts;

    const ab = solidAngleOfTriangle(a, b, c);
    const ba = solidAngleOfTriangle(b, a, c);
    const ac = solidAngleOfTriangle(a, c, b);

    expect(ab).toBeCloseTo(ba, 12);
    expect(ab).toBeCloseTo(ac, 12);
  });

  it('ignores vector lengths (only directions matter)', () => {
    const base: Vec3Like[] = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const scaled: Vec3Like[] = [
      [10, 0, 0],
      [0, -5, 0],
      [0, 0, 0.25],
    ];

    const omegaBase = solidAngleOfTriangle(base[0], base[1], base[2]);
    const omegaScaled = solidAngleOfTriangle(
      scaled[0],
      scaled[1],
      scaled[2],
    );

    expect(omegaScaled).toBeCloseTo(omegaBase, 10);
  });
});

describe('solidAngleOfTriangle – degeneracy handling', () => {
  it('returns 0 when any vertex is the origin (zero vector)', () => {
    const omega = solidAngleOfTriangle([0, 0, 0], [1, 0, 0], [0, 1, 0]);
    expect(omega).toBe(0);
  });

  it('returns 0 for collinear directions', () => {
    const omega = solidAngleOfTriangle([1, 0, 0], [2, 0, 0], [-1, 0, 0]);
    expect(omega).toBe(0);
  });

  it('returns 0 for three coplanar directions with vanishing scalar triple product', () => {
    const omega = solidAngleOfTriangle([1, 0, 0], [2, 0, 0], [3, 0, 0]);
    expect(omega).toBe(0);
  });

  it('returns 0 for non-finite coordinates (NaN / Infinity)', () => {
    const omega1 = solidAngleOfTriangle([NaN, 0, 0], [1, 0, 0], [0, 1, 0]);
    const omega2 = solidAngleOfTriangle(
      [Infinity, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
    );
    expect(omega1).toBe(0);
    expect(omega2).toBe(0);
  });

  it('never produces NaN; Ω is always finite and in [0, 2π]', () => {
    const randomVec = (): Vec3Like => [
      Math.random() - 0.5,
      Math.random() - 0.5,
      Math.random() - 0.5,
    ];

    for (let i = 0; i < 100; i++) {
      const a = randomVec();
      const b = randomVec();
      const c = randomVec();
      const omega = solidAngleOfTriangle(a, b, c);
      expect(Number.isNaN(omega)).toBe(false);
      expect(omega).toBeGreaterThanOrEqual(0);
      expect(omega).toBeLessThanOrEqual(TAU);
    }
  });
});

describe('signedSolidAngleOfTriangle – orientation', () => {
  it('changes sign under odd permutation of vertices', () => {
    const a: Vec3Like = [1, 0, 0];
    const b: Vec3Like = [0, 1, 0];
    const c: Vec3Like = [0, 0, 1];

    const omegaABC = signedSolidAngleOfTriangle(a, b, c);
    const omegaACB = signedSolidAngleOfTriangle(a, c, b);

    expect(omegaABC).toBeCloseTo(-omegaACB, 12);
    expect(omegaABC).toBeGreaterThan(0);
  });

  it('returns 0 when the scalar triple product is below the degeneracy threshold', () => {
    // Construct three nearly coplanar points: they should fall below
    // DEGENERACY_EPSILON and be reported as 0 even though numerically non-zero.
    const eps = Math.cbrt(DEGENERACY_EPSILON) * 0.1;
    const a: Vec3Like = [1, 0, 0];
    const b: Vec3Like = [0, 1, 0];
    const c: Vec3Like = [eps, eps, 0];

    const signed = signedSolidAngleOfTriangle(a, b, c);
    expect(Math.abs(signed)).toBeLessThanOrEqual(DEGENERACY_EPSILON);
  });
});

