/**
 * Heterogeneous Resch metric matching.
 *
 * Under the icosahedral motion constraints (C3 at each face, C5 at each
 * vertex) both the void and the unit q-triangle are equilateral, so they are
 * similar and κ = L_gap / Q is a single scalar. A scalene void means those
 * constraints were dropped, not that the paper metrics are incompatible.
 */

import { dist, type Vec3 } from './se3';

export const CONGRUENCE_TOL = 1e-10;

export class GeometryMismatchError extends Error {
  readonly gapSides: [number, number, number];
  readonly unitSides: [number, number, number];
  readonly kappa: number;
  readonly maxSideDelta: number;
  readonly similar: boolean;

  constructor(message: string, extra: {
    gapSides: [number, number, number];
    unitSides: [number, number, number];
    kappa: number;
    maxSideDelta: number;
    similar: boolean;
  }) {
    super(message);
    this.name = 'GeometryMismatchError';
    this.gapSides = extra.gapSides;
    this.unitSides = extra.unitSides;
    this.kappa = extra.kappa;
    this.maxSideDelta = extra.maxSideDelta;
    this.similar = extra.similar;
  }
}

export type TriangleSides = [number, number, number];

export function triangleSides(a: Vec3, b: Vec3, c: Vec3): TriangleSides {
  return [dist(a, b), dist(b, c), dist(c, a)];
}

export function meanSide(sides: TriangleSides): number {
  return (sides[0] + sides[1] + sides[2]) / 3;
}

/** κ from corresponding sides. Uses the mean ratio; 1 if the unit is degenerate. */
export function metricMatchingKappa(gapSides: TriangleSides, unitSides: TriangleSides): number {
  const q = meanSide(unitSides);
  if (!(q > 1e-15)) return 1;
  return meanSide(gapSides) / q;
}

export function scaleSides(sides: TriangleSides, kappa: number): TriangleSides {
  return [sides[0] * kappa, sides[1] * kappa, sides[2] * kappa];
}

/** Max |ĝ_i − û_i| after both triples are divided by their means. */
export function similarityResidual(gapSides: TriangleSides, unitSides: TriangleSides): number {
  const mg = meanSide(gapSides);
  const mu = meanSide(unitSides);
  if (!(mg > 1e-15) || !(mu > 1e-15)) return Infinity;
  const g = gapSides.map((s) => s / mg);
  const u = unitSides.map((s) => s / mu);
  let best = Infinity;
  for (const shift of [0, 1, 2]) {
    let max = 0;
    for (let i = 0; i < 3; i++) {
      max = Math.max(max, Math.abs(g[i] - u[(i + shift) % 3]));
    }
    if (max < best) best = max;
  }
  return best;
}

export interface CongruenceReport {
  ok: boolean;
  kappa: number;
  gapSides: TriangleSides;
  unitSides: TriangleSides;
  scaledUnitSides: TriangleSides;
  maxSideDelta: number;
  similar: boolean;
  similarityResidual: number;
}

export function compareCongruence(
  gapQs: Vec3[],
  unitQs: Vec3[],
  tol = CONGRUENCE_TOL,
): CongruenceReport {
  if (gapQs.length < 3 || unitQs.length < 3) {
    throw new GeometryMismatchError('Need three gap tips and three unit q slots.', {
      gapSides: [0, 0, 0],
      unitSides: [0, 0, 0],
      kappa: 1,
      maxSideDelta: Infinity,
      similar: false,
    });
  }
  const gapSides = triangleSides(gapQs[0], gapQs[1], gapQs[2]);
  const unitSides = triangleSides(unitQs[0], unitQs[1], unitQs[2]);
  const kappa = metricMatchingKappa(gapSides, unitSides);
  const scaledUnitSides = scaleSides(unitSides, kappa);
  const sim = similarityResidual(gapSides, unitSides);
  const similar = sim <= 1e-8;
  let maxSideDelta = 0;
  for (let shift = 0; shift < 3; shift++) {
    let max = 0;
    for (let i = 0; i < 3; i++) {
      max = Math.max(max, Math.abs(gapSides[i] - scaledUnitSides[(i + shift) % 3]));
    }
    if (shift === 0 || max < maxSideDelta) maxSideDelta = max;
  }
  return {
    ok: similar && maxSideDelta <= tol,
    kappa,
    gapSides,
    unitSides,
    scaledUnitSides,
    maxSideDelta,
    similar,
    similarityResidual: sim,
  };
}

/**
 * Static pre-assembly check. Throws if the scaled unit q-triangle is not
 * congruent to the pentagon-void triangle within `tol`.
 */
export function verifyCongruence(
  gapQs: Vec3[],
  unitQs: Vec3[],
  tol = CONGRUENCE_TOL,
): CongruenceReport {
  const report = compareCongruence(gapQs, unitQs, tol);
  if (!report.ok) {
    throw new GeometryMismatchError(
      `q-triangle mismatch after κ=${report.kappa.toExponential(4)}: `
      + `maxSideΔ=${report.maxSideDelta.toExponential(4)}, `
      + `similar=${report.similar} (shape residual ${report.similarityResidual.toExponential(4)}). `
      + `L_gap=[${report.gapSides.map((s) => s.toFixed(6)).join(',')}] `
      + `Q=[${report.unitSides.map((s) => s.toFixed(6)).join(',')}]. `
      + 'A single scale cannot make dissimilar triangles congruent. LM is blocked.',
      report,
    );
  }
  return report;
}
