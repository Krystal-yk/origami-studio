/**
 * In-unit 2D morphological parameter γ.
 *
 * Mountain length m (shared with the pentagon) stays fixed, so the 30-60-90
 * flap metric a/b is unchanged. γ scales the inradius of the three mountain
 * midpoints: γ = 1 recovers the classical net where the mountains form an
 * equilateral triangle of side m. γ ≠ 1 opens a hexagonal core (three gap
 * borders) and changes the q-span Q without a global κ scale.
 *
 *   Q(m, γ, α) = (m/2) √(γ² + 4γ cos α + 4 cos² α + 3)
 */

import { reschFlapMetric } from './reschFlapMetric';
import { add, dist, scale, sub, type Vec3 } from './se3';
import type { LiftedUnitRim, NamedRimEdge } from './unitRim';

export const DEFAULT_CORE_GAMMA = 1;

export interface TriangleCoreFrame {
  mountain: number;
  gamma: number;
  p90: [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }];
  p30: [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }];
  qFlat: [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }];
  nOut: [[number, number], [number, number], [number, number]];
}

/** Outward normals of the three mountains, C3, matching stampRttMinimumUnit. */
const N_OUT: [[number, number], [number, number], [number, number]] = [
  [-Math.sqrt(3) / 2, 0.5],
  [0, -1],
  [Math.sqrt(3) / 2, 0.5],
];

export function triangleQSide(mountain: number, theta: number, gamma = DEFAULT_CORE_GAMMA): number {
  const m = Math.max(mountain, 1e-9);
  const c = Math.cos(theta);
  const inner = gamma * gamma + 4 * gamma * c + 4 * c * c + 3;
  return (m / 2) * Math.sqrt(Math.max(0, inner));
}

export function triangleCoreFrame(mountain: number, gamma = DEFAULT_CORE_GAMMA): TriangleCoreFrame {
  const m = Math.max(mountain, 1e-9);
  const g = Number.isFinite(gamma) ? gamma : DEFAULT_CORE_GAMMA;
  const rIn = g * m / (2 * Math.sqrt(3));
  const short = reschFlapMetric(m).a;
  const p90: TriangleCoreFrame['p90'] = [
    { x: 0, y: 0 },
    { x: 0, y: 0 },
    { x: 0, y: 0 },
  ];
  const p30: TriangleCoreFrame['p30'] = [
    { x: 0, y: 0 },
    { x: 0, y: 0 },
    { x: 0, y: 0 },
  ];
  const qFlat: TriangleCoreFrame['qFlat'] = [
    { x: 0, y: 0 },
    { x: 0, y: 0 },
    { x: 0, y: 0 },
  ];
  for (let i = 0; i < 3; i++) {
    const nx = N_OUT[i][0];
    const ny = N_OUT[i][1];
    const tx = -ny;
    const ty = nx;
    p90[i] = { x: rIn * nx - (m / 2) * tx, y: rIn * ny - (m / 2) * ty };
    p30[i] = { x: rIn * nx + (m / 2) * tx, y: rIn * ny + (m / 2) * ty };
    qFlat[i] = { x: p90[i].x + short * nx, y: p90[i].y + short * ny };
  }
  return { mountain: m, gamma: g, p90, p30, qFlat, nOut: N_OUT };
}

export function analyticTriangleQs(
  mountain: number,
  theta: number,
  gamma = DEFAULT_CORE_GAMMA,
): [Vec3, Vec3, Vec3] {
  return analyticFlapQs(mountain, [theta, theta, theta], gamma);
}

/** Independent flap dihedrals. Mountains stay in z = 0. */
export function analyticFlapQs(
  mountain: number,
  theta: [number, number, number],
  gamma = DEFAULT_CORE_GAMMA,
): [Vec3, Vec3, Vec3] {
  const frame = triangleCoreFrame(mountain, gamma);
  const short = reschFlapMetric(mountain).a;
  return [0, 1, 2].map((i) => {
    const n = frame.nOut[i];
    const p = frame.p90[i];
    const t = theta[i] ?? theta[0];
    return [
      p.x + short * Math.cos(t) * n[0],
      p.y + short * Math.cos(t) * n[1],
      short * Math.sin(t),
    ] as Vec3;
  }) as [Vec3, Vec3, Vec3];
}

export function analyticLiftedRim(
  mountain: number,
  theta: [number, number, number],
  gamma = DEFAULT_CORE_GAMMA,
): LiftedUnitRim {
  const frame = triangleCoreFrame(mountain, gamma);
  const qs = analyticFlapQs(mountain, theta, gamma);
  const p = [0, 1, 2].map((i) => [frame.p90[i].x, frame.p90[i].y, 0] as Vec3) as [Vec3, Vec3, Vec3];
  const edges: NamedRimEdge[] = [0, 1, 2].flatMap((i) => {
    const p90: Vec3 = [frame.p90[i].x, frame.p90[i].y, 0];
    const p30: Vec3 = [frame.p30[i].x, frame.p30[i].y, 0];
    const q = qs[i];
    const mk = (slot: NamedRimEdge['slot'], kind: 'a' | 'b', a: Vec3, b: Vec3): NamedRimEdge => {
      const mid = scale(add(a, b), 0.5);
      const dir = sub(b, a);
      return { slot, kind, index: (i + 1) as 1 | 2 | 3, a, b, mid, dir, len: dist(a, b) };
    };
    return [
      mk(`a${i + 1}` as NamedRimEdge['slot'], 'a', p90, q),
      mk(`b${i + 1}` as NamedRimEdge['slot'], 'b', q, p30),
    ];
  });
  return {
    q: qs,
    p,
    edges,
    angles: {
      atQ: [Math.PI / 3, Math.PI / 3, Math.PI / 3],
      atP90: [Math.PI / 2, Math.PI / 2, Math.PI / 2],
      atP30: [Math.PI / 6, Math.PI / 6, Math.PI / 6],
    },
  };
}

export function analyticTriangleMesh(
  mountain: number,
  theta: [number, number, number],
  gamma = DEFAULT_CORE_GAMMA,
): { positions: Float32Array; normals: Float32Array; indices: Uint32Array } {
  const frame = triangleCoreFrame(mountain, gamma);
  const qs = analyticFlapQs(mountain, theta, gamma);
  const verts: Vec3[] = [];
  for (let i = 0; i < 3; i++) {
    verts.push([frame.p90[i].x, frame.p90[i].y, 0]);
    verts.push([frame.p30[i].x, frame.p30[i].y, 0]);
    verts.push(qs[i]);
  }
  const positions = new Float32Array(verts.length * 3);
  const normals = new Float32Array(verts.length * 3);
  verts.forEach((v, i) => {
    positions[i * 3] = v[0];
    positions[i * 3 + 1] = v[1];
    positions[i * 3 + 2] = v[2];
    normals[i * 3 + 2] = 1;
  });
  const indices = new Uint32Array([
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    0, 1, 3, 1, 4, 3, 3, 4, 6, 4, 7, 6, 6, 7, 0, 7, 1, 0,
  ]);
  return { positions, normals, indices };
}

/**
 * Closed-form root of Q(m, γ, α) = L_gap, then a short Newton polish.
 * The physical branch is the positive root nearest γ = 1:
 *
 *   γ = −2 cos α + √(4 (L/m)² − 3)
 */
export function solveCoreGamma(
  mountain: number,
  theta: number,
  targetQ: number,
): number {
  const m = Math.max(mountain, 1e-9);
  const L = Math.max(targetQ, 0);
  const c = Math.cos(theta);
  const disc = 4 * (L / m) * (L / m) - 3;
  if (disc < 0) {
    throw new Error(
      `No real γ for Q=${L} m=${m} α=${theta}: 4(L/m)²−3=${disc.toExponential(3)}.`,
    );
  }
  const span = Math.sqrt(disc);
  const plus = -2 * c + span;
  if (!(plus > 1e-9) || !Number.isFinite(plus)) {
    const qMin = triangleQSide(m, theta, 0);
    throw new Error(
      `No physical γ>0 for Q_target=${L.toFixed(8)} at α=${theta.toFixed(6)} `
      + `(reachable Q ≥ ${qMin.toFixed(8)}).`,
    );
  }
  let gamma = plus;
  for (let i = 0; i < 8; i++) {
    const Q = triangleQSide(m, theta, gamma);
    const inner = gamma * gamma + 4 * gamma * c + 4 * c * c + 3;
    const dQ = inner > 1e-18 ? (m / 2) * (gamma + 2 * c) / Math.sqrt(inner) : 0;
    if (Math.abs(dQ) < 1e-18) break;
    gamma -= (Q - L) / dQ;
  }
  if (!(gamma > 0) || !Number.isFinite(gamma)) {
    throw new Error(`γ* not physical: ${gamma}`);
  }
  return gamma;
}

export function flapMetricDelta(mountain: number): { a: number; b: number; aDelta: number; bDelta: number } {
  const tri = reschFlapMetric(mountain);
  const penta = reschFlapMetric(mountain);
  return {
    a: tri.a,
    b: tri.b,
    aDelta: Math.abs(tri.a - penta.a),
    bDelta: Math.abs(tri.b - penta.b),
  };
}

export function qSpan(qs: Vec3[]): number {
  if (qs.length < 2) return 0;
  return dist(qs[0], qs[1]);
}

export function scaleAboutCentroid(points: Vec3[], kappa: number): Vec3[] {
  const c = scale(points.reduce((s, p) => add(s, p), [0, 0, 0] as Vec3), 1 / Math.max(points.length, 1));
  return points.map((p) => add(c, scale(sub(p, c), kappa)));
}
