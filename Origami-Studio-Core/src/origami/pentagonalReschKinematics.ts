/**
 * Independent 5-DOF kinematics for PentagonalReschUnit.
 *
 * The regular pentagon core is rigid. Each of the five sides carries a
 * 30-60-90 flap (same proportions as the triangular unit: long leg = side).
 * θ_penta = [θ1,…,θ5]ᵀ rotates flap i about its own base only, so the
 * five outer q slots and a/b edges are independently addressable.
 */

import { add, cross, dist, dot, normalise, scale, sub, type Vec3 } from './se3';
import { reschFlapMetric } from './reschFlapMetric';

export type PentaTheta = [number, number, number, number, number];

export const PENTA_THETA_DIM = 5;
export const PENTA_SIDE_OVER_SHORT = 1 / Math.tan(Math.PI / 6);
export const PENTA_A_OVER_SIDE = Math.tan(Math.PI / 6);
export const PENTA_B_OVER_SIDE = 1 / Math.cos(Math.PI / 6);

export interface PentagonalNamedEdge {
  slot: 'a1' | 'a2' | 'a3' | 'a4' | 'a5' | 'b1' | 'b2' | 'b3' | 'b4' | 'b5';
  kind: 'a' | 'b';
  index: 1 | 2 | 3 | 4 | 5;
  a: Vec3;
  b: Vec3;
  len: number;
}

export interface PentagonalSlotFrame {
  theta: PentaTheta;
  side: number;
  /** Signed center-star sag. 0 = planar core (legacy). */
  deltaStar: number;
  p: [Vec3, Vec3, Vec3, Vec3, Vec3];
  q: [Vec3, Vec3, Vec3, Vec3, Vec3];
  slots: Array<{ slot: string; a: Vec3; b: Vec3 }>;
  edges: PentagonalNamedEdge[];
}

export const DEFAULT_STAR_DEPTH = 0;

/** |δ| cap: two circumradii. Rim side length is never scaled. */
export function clampStarDepth(delta: number, side: number): number {
  const L = Math.max(side, 1e-9);
  const R = L / (2 * Math.sin(Math.PI / 5));
  const limit = 2 * R;
  if (!Number.isFinite(delta)) return 0;
  return Math.max(-limit, Math.min(limit, delta));
}

export function clampPentaTheta(theta: PentaTheta): PentaTheta {
  const clamp = (x: number) => {
    if (!Number.isFinite(x)) return 0;
    return Math.max(0, Math.min(Math.PI, x));
  };
  return [clamp(theta[0]), clamp(theta[1]), clamp(theta[2]), clamp(theta[3]), clamp(theta[4])];
}

export function drivePentaDihedrals(alpha: number): PentaTheta {
  const a = Number.isFinite(alpha) ? alpha : 0;
  return [a, a, a, a, a];
}

export function asymmetricPentaSeed(count: number, base: PentaTheta, amplitude = 0.05): PentaTheta[] {
  const n = Math.max(1, count);
  return Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n;
    return clampPentaTheta([
      base[0] + amplitude * Math.sin(a),
      base[1] + amplitude * Math.sin(a + (2 * Math.PI) / 5),
      base[2] + amplitude * Math.sin(a + (4 * Math.PI) / 5),
      base[3] + amplitude * Math.sin(a + (6 * Math.PI) / 5),
      base[4] + amplitude * Math.sin(a + (8 * Math.PI) / 5),
    ]);
  });
}

export function regularPentagonVertices(side: number): [Vec3, Vec3, Vec3, Vec3, Vec3] {
  const L = Math.max(side, 1e-9);
  const R = L / (2 * Math.sin(Math.PI / 5));
  return [0, 1, 2, 3, 4].map((k) => {
    const a = -Math.PI / 2 + (2 * Math.PI * k) / 5;
    return [R * Math.cos(a), R * Math.sin(a), 0] as Vec3;
  }) as [Vec3, Vec3, Vec3, Vec3, Vec3];
}

function rotateAroundAxis(point: Vec3, origin: Vec3, axis: Vec3, angle: number): Vec3 {
  const v = sub(point, origin);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const parallel = scale(axis, dot(v, axis));
  return add(origin, add(add(scale(sub(v, parallel), c), scale(cross(axis, v), s)), parallel));
}

/** Outward in-plane unit for a CCW regular pentagon edge A→B. */
function outwardEdgeNormal(a: Vec3, b: Vec3): Vec3 {
  return normalise([b[1] - a[1], a[0] - b[0], 0]);
}

/**
 * Outward unit in the core sector plane (C, A, B), opposite the star apex.
 * δ = 0 ⇒ C is in-plane and this matches `outwardEdgeNormal`.
 */
function sectorOutward(a: Vec3, b: Vec3, apex: Vec3): Vec3 {
  const axis = normalise(sub(b, a));
  const mid = scale(add(a, b), 0.5);
  const toApex = sub(apex, mid);
  const inward = normalise(sub(toApex, scale(axis, dot(toApex, axis))));
  if (!Number.isFinite(inward[0])) return outwardEdgeNormal(a, b);
  return scale(inward, -1);
}

/**
 * Forward kinematics: five independent flap dihedrals → five q slots and a/b edges.
 * The pentagon vertices p[] stay fixed (rigid rim, side length unchanged).
 * δ_star cups the center star: flap θ=0 lies in the sector plane (C, p_i, p_{i+1}).
 * a/b/mountain lengths are the same 30-60-90 metric for every δ.
 */
export function foldPentagonFromTheta(
  side: number,
  theta: PentaTheta,
  deltaStar = DEFAULT_STAR_DEPTH,
): PentagonalSlotFrame {
  const used = clampPentaTheta(theta);
  const L = Math.max(side, 1e-9);
  const metric = reschFlapMetric(L);
  const short = metric.a;
  const p = regularPentagonVertices(L);
  const delta = clampStarDepth(deltaStar, L);
  const apex: Vec3 = [0, 0, delta];
  const q: Vec3[] = [];
  const edges: PentagonalNamedEdge[] = [];
  for (let i = 0; i < 5; i++) {
    const a = p[i];
    const b = p[(i + 1) % 5];
    const axis = normalise(sub(b, a));
    const outward = Math.abs(delta) < 1e-15 ? outwardEdgeNormal(a, b) : sectorOutward(a, b, apex);
    const q0 = add(a, scale(outward, short));
    const qi = rotateAroundAxis(q0, a, axis, used[i]);
    q.push(qi);
    const index = (i + 1) as 1 | 2 | 3 | 4 | 5;
    edges.push({
      slot: `a${index}` as PentagonalNamedEdge['slot'],
      kind: 'a',
      index,
      a,
      b: qi,
      len: dist(a, qi),
    });
    edges.push({
      slot: `b${index}` as PentagonalNamedEdge['slot'],
      kind: 'b',
      index,
      a: b,
      b: qi,
      len: dist(b, qi),
    });
  }
  const qTuple = q as [Vec3, Vec3, Vec3, Vec3, Vec3];
  const slots = [
    ...qTuple.map((pt, i) => ({ slot: `q${i + 1}`, a: pt, b: pt })),
    ...edges.map((e) => ({ slot: e.slot, a: e.a, b: e.b })),
  ];
  return { theta: used, side: L, deltaStar: delta, p, q: qTuple, slots, edges };
}

export function pentaSlotEnds(frame: PentagonalSlotFrame, slot: string): { a: Vec3; b: Vec3 } | null {
  if (slot.startsWith('q')) {
    const i = Number(slot.slice(1)) - 1;
    const q = frame.q[i];
    return q ? { a: q, b: q } : null;
  }
  const edge = frame.edges.find((e) => e.slot === slot);
  return edge ? { a: edge.a, b: edge.b } : null;
}

export function pentaSlotPoint(frame: PentagonalSlotFrame, slot: string): Vec3 | null {
  if (slot.startsWith('q')) {
    const i = Number(slot.slice(1)) - 1;
    return frame.q[i] ?? null;
  }
  if (slot.startsWith('p')) {
    const i = Number(slot.slice(1)) - 1;
    return frame.p[i] ?? null;
  }
  const edge = frame.edges.find((e) => e.slot === slot);
  return edge ? scale(add(edge.a, edge.b), 0.5) : null;
}

/** Numeric Jacobian of the five q points wrt θ. Rank 5 ⇔ independent flaps. */
export function pentaThetaJacobian(
  side: number,
  theta: PentaTheta,
  eps = 1e-6,
  deltaStar = DEFAULT_STAR_DEPTH,
): number[][] {
  const base = foldPentagonFromTheta(side, theta, deltaStar);
  const J: number[][] = Array.from({ length: 15 }, () => [0, 0, 0, 0, 0]);
  for (let k = 0; k < 5; k++) {
    const trial = clampPentaTheta([...theta] as PentaTheta);
    trial[k] = Math.min(Math.PI, trial[k] + eps);
    const hit = foldPentagonFromTheta(side, trial, deltaStar);
    for (let i = 0; i < 5; i++) {
      for (let c = 0; c < 3; c++) {
        J[i * 3 + c][k] = (hit.q[i][c] - base.q[i][c]) / eps;
      }
    }
  }
  return J;
}

/**
 * ∂FlapPose / ∂δ_star. Each flap is the rigid triangle (p_i, p_{i+1}, q_i).
 * 45 rows (5 × 3 points × 3) × 1 column. Rim vertices p have zero rows
 * because δ never stretches the mountain.
 */
export function flapPoseJacobianWrtStarDepth(
  side: number,
  theta: PentaTheta,
  deltaStar = DEFAULT_STAR_DEPTH,
  eps = 1e-6,
): number[][] {
  const base = foldPentagonFromTheta(side, theta, deltaStar);
  const hit = foldPentagonFromTheta(side, theta, deltaStar + eps);
  const J: number[][] = Array.from({ length: 45 }, () => [0]);
  for (let i = 0; i < 5; i++) {
    const j = (i + 1) % 5;
    const pts0 = [base.p[i], base.p[j], base.q[i]];
    const pts1 = [hit.p[i], hit.p[j], hit.q[i]];
    for (let k = 0; k < 3; k++) {
      for (let c = 0; c < 3; c++) {
        J[i * 9 + k * 3 + c][0] = (pts1[k][c] - pts0[k][c]) / eps;
      }
    }
  }
  return J;
}

/** Coarse-then-golden 1-D search over δ_star. */
export function searchStarDepth(
  side: number,
  theta: PentaTheta,
  score: (frame: PentagonalSlotFrame, delta: number) => number,
  seed = DEFAULT_STAR_DEPTH,
): { deltaStar: number; frame: PentagonalSlotFrame; error: number } {
  const L = Math.max(side, 1e-9);
  const R = L / (2 * Math.sin(Math.PI / 5));
  const loBound = clampStarDepth(-1.4 * R, L);
  const hiBound = clampStarDepth(1.4 * R, L);
  let bestD = clampStarDepth(seed, L);
  let bestFrame = foldPentagonFromTheta(L, theta, bestD);
  let best = score(bestFrame, bestD);
  const samples = 28;
  for (let i = 0; i <= samples; i++) {
    const d = loBound + ((hiBound - loBound) * i) / samples;
    const frame = foldPentagonFromTheta(L, theta, d);
    const e = score(frame, d);
    if (e < best) {
      best = e;
      bestD = d;
      bestFrame = frame;
    }
  }
  let lo = Math.max(loBound, bestD - (hiBound - loBound) / samples);
  let hi = Math.min(hiBound, bestD + (hiBound - loBound) / samples);
  for (let k = 0; k < 18; k++) {
    const t1 = lo + (hi - lo) / 3;
    const t2 = hi - (hi - lo) / 3;
    const f1 = foldPentagonFromTheta(L, theta, t1);
    const f2 = foldPentagonFromTheta(L, theta, t2);
    const e1 = score(f1, t1);
    const e2 = score(f2, t2);
    if (e1 < e2) {
      hi = t2;
      if (e1 < best) {
        best = e1;
        bestD = t1;
        bestFrame = f1;
      }
    } else {
      lo = t1;
      if (e2 < best) {
        best = e2;
        bestD = t2;
        bestFrame = f2;
      }
    }
  }
  return { deltaStar: bestD, frame: bestFrame, error: best };
}
