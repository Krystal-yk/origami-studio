import type { ReschUnitConfig } from './ReschGenerator';
import { evalReschUnitGeometry } from './ReschGenerator';
import type { ReschUnitCount } from './TopologyPreset';
import type { FoldResult } from '../origami/foldTo3D';
import { signedSolidAngleOfTriangle } from '../kinematics/SolidAngleSolver';
import type { LiftedUnitRim } from '../origami/unitRim';
import { pairHingeTheta } from '../origami/alphaDrive';
import { kabschAlign } from '../origami/reschUnitKinematics';
import type { RigidPose } from '../origami/se3';
import {
  compareCongruence,
  type CongruenceReport,
} from '../origami/geometryCongruence';
import type { PentagonalSlotFrame } from '../origami/pentagonalReschKinematics';
import type {
  ReschUnitKind,
  TopologicalInterference,
  TopologyAllocation,
  VertexFaceBond,
} from '../origami/types';

/** Dual crease-axis / reverse-vertex constraints for the 2U flip-then-mirror copy. */
export function twoUnitDualKinematicConstraints(): Array<{
  id: string;
  slotA: 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' | 'q1' | 'q2' | 'q3';
  slotB: 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' | 'q1' | 'q2' | 'q3';
  kind: 'crease-axis' | 'vertex-dual';
}> {
  const dual: Array<{
    id: string;
    slotA: 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' | 'q1' | 'q2' | 'q3';
    slotB: 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' | 'q1' | 'q2' | 'q3';
    kind: 'crease-axis' | 'vertex-dual';
  }> = [];
  for (const kind of ['a', 'b'] as const) {
    for (const i of [1, 2, 3] as const) {
      const j = ((i % 3) + 1) as 1 | 2 | 3;
      dual.push({
        id: `dual:${kind}${i}-${kind}${j}`,
        slotA: `${kind}${i}`,
        slotB: `${kind}${j}`,
        kind: 'crease-axis',
      });
    }
  }
  for (const i of [1, 2, 3] as const) {
    const j = ((i % 3) + 1) as 1 | 2 | 3;
    dual.push({
      id: `dual:q${j}-q${i}`,
      slotA: `q${j}`,
      slotB: `q${i}`,
      kind: 'vertex-dual',
    });
  }
  return dual;
}

/**
 * Global metrics for an N-unit spherical assembly built from identical Resch
 * minimum units. The actual spatial arrangement of units on the sphere does
 * not affect the **total solid angle** or the **radial statistics** as long as
 * each unit occupies a disjoint patch, so for these scalars we can reuse the
 * single-unit geometry and scale by N rather than explicitly instantiating all
 * faces of the underlying polyhedron.
 */

export interface AssemblyMetrics {
  unitCount: ReschUnitCount;
  theta: number;
  /** Solid angle of one unit (from ReschGenerator). */
  omegaUnit: number;
  /** Total solid angle of the N-unit shell, Ω_total = N · Ω_unit. */
  omegaTotal: number;
  /** Global closure residual |Ω_total − 4π| in steradians. */
  omegaGlobalResidual: number;
  /** Mean radius of the unit's outer rim (proxy for shell radius). */
  radius: number;
  /** Max relative deviation of the outer rim radii from the mean. */
  radialEpsilon: number;
}

const FOUR_PI = 4 * Math.PI;

export function evaluateAssembly(
  thetaMain: number,
  config: ReschUnitConfig,
): AssemblyMetrics {
  const { unitCount } = config;
  const geom = evalReschUnitGeometry(thetaMain, config);

  const omegaUnit = geom.omega;
  const omegaTotal = unitCount * omegaUnit;
  const omegaGlobalResidual = Math.abs(omegaTotal - FOUR_PI);

  return {
    unitCount,
    theta: thetaMain,
    omegaUnit,
    omegaTotal,
    omegaGlobalResidual,
    radius: geom.radiusMean,
    radialEpsilon: geom.radialEpsilon,
  };
}

/**
 * Full 3D mesh of an N-unit Resch assembly in world space. This is used by
 * the 3D viewport to render the closed / folding polyhedron. Geometry is
 * expressed as raw arrays so it can be fed directly into a Three.js
 * BufferGeometry.
 */
export interface AssemblyMesh {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
}

export interface ArrayedFoldMetrics {
  unitCount: ReschUnitCount;
  omegaTarget: number;
  omegaTotal: number;
  omegaGlobalResidual: number;
  templateId?: string;
  templateFaceSolidAngles?: number[];
  templateSolidAngleTotal?: number;
  radius: number;
  radialEpsilon: number;
  boundaryEdgeCount: number;
  nonManifoldEdgeCount: number;
  isWatertight: boolean;
  /** Identified inter-unit border pairs (connecting hinges, not decoration). */
  connectingEdgeCount: number;
  /** Border instances that still have no partner under this symmetry. */
  unmatchedBorderCount: number;
  /** Computed equal-length edge fits: which border mates which. */
  edgeFits: EdgeFitMatch[];
  /** Neighbor-unit axis angle, used as the connecting-hinge fold. */
  connectingHingeAngle: number;
  /**
   * Deprecated. Never set from solid angle. True only when a rigid solver
   * reports closureEvidence === 'closed'.
   */
  isKinematicallyClosed: boolean;
  /** |Ω_total − 4π| / 4π. Heuristic only; not rigid closure. */
  solidAngleRelErr?: number;
  topologyVerified?: boolean;
  rigidConstraintsSatisfied?: boolean;
  loopConstraintsSatisfied?: boolean;
  collisionFree?: boolean;
  closureEvidence?: 'none' | 'solid-angle-only' | 'residuals-pass' | 'closed';
  solverMessage?: string;
  topologyClosed?: boolean;
  geometryClosed?: boolean;
  kinematicLoopClosed?: boolean;
  closureLayerStatus?: 'unverified' | 'residuals-pass' | 'topology-invalid' | 'solve-failed' | 'theoretically-verified';
  closureLayerNote?: string;
  se3LoopResidual?: number;
  omegaRigidClosed?: boolean;
  omegaRigidResidual?: number;
  topologicalInterference?: TopologicalInterference;
  topologyAllocation?: TopologyAllocation;
  heterogeneousApplied?: boolean;
  singularityMessage?: string;
  starDepth?: number;
  icosahedralSeedApplied?: boolean;
  sandwichMaxResidual?: number;
  metricKappa?: number;
  gapSide?: number;
  coreGamma?: number;
  cadReadiness?: 'none' | 'theoretically-verified' | 'ready-for-cad';
}

export interface EdgeFitMatch {
  unitA: number;
  unitB: number;
  edgeA: number;
  edgeB: number;
  /** Named exterior slot: a1..a3 short legs, b1..b3 hypotenuses, q1..q3 apices. */
  slotA?: string;
  slotB?: string;
  kind?: 'a' | 'b' | 'q';
  length: number;
  gap: number;
}

export type Vec3 = [number, number, number];

function normalise(v: Vec3): Vec3 {
  const [x, y, z] = v;
  const len = Math.hypot(x, y, z);
  if (len < 1e-12) return [0, 0, 1];
  return [x / len, y / len, z / len];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** Estimate the authored unit's outward axis from its folded facet normals. */
export function estimateFoldAxis(fold: Pick<FoldResult, 'facePanels'>): Vec3 {
  if (fold.facePanels.length === 0) return [0, 0, 1];
  const reference = normalise(fold.facePanels[0].normal);
  let x = 0, y = 0, z = 0;
  for (const panel of fold.facePanels) {
    let n = normalise(panel.normal);
    if (dot(n, reference) < 0) n = [-n[0], -n[1], -n[2]];
    const weight = Math.max(panel.inPlaneRadius * panel.inPlaneRadius, 1e-6);
    x += n[0] * weight;
    y += n[1] * weight;
    z += n[2] * weight;
  }
  return normalise([x, y, z]);
}

/**
 * Minimal rotation that takes unit vector `from` to unit vector `to`, as a
 * 3×3 matrix. Degenerate cases (anti-parallel) fall back to identity, which is
 * acceptable for visualisation.
 */
function rotationFromTo(from: Vec3, to: Vec3): number[] {
  const f = normalise(from);
  const t = normalise(to);
  const c = Math.max(-1, Math.min(1, dot(f, t)));
  if (c > 1 - 1e-6) {
    // Almost identical: identity.
    return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  }

  if (c < -1 + 1e-6) {
    // Anti-parallel: rotate 180 degrees around an orthogonal axis
    let ortho: Vec3 = [1, 0, 0];
    if (Math.abs(f[0]) > 0.9) ortho = [0, 1, 0];
    const axis = normalise(cross(f, ortho));
    const [ax, ay, az] = axis;
    const xx = ax * ax, yy = ay * ay, zz = az * az;
    const xy = ax * ay, xz = ax * az, yz = ay * az;
    const C = 2; // 1 - cos(pi)
    return [
      xx * C - 1, xy * C, xz * C,
      xy * C, yy * C - 1, yz * C,
      xz * C, yz * C, zz * C - 1,
    ];
  }

  const axis = cross(f, t);
  const [ax, ay, az] = normalise(axis);
  const angle = Math.acos(c);
  const s = Math.sin(angle);
  const C = 1 - Math.cos(angle);

  const xx = ax * ax;
  const yy = ay * ay;
  const zz = az * az;
  const xy = ax * ay;
  const xz = ax * az;
  const yz = ay * az;

  const cosA = Math.cos(angle);

  // Row-major 3×3
  return [
    xx * C + cosA, xy * C - az * s, xz * C + ay * s,
    xy * C + az * s, yy * C + cosA, yz * C - ax * s,
    xz * C - ay * s, yz * C + ax * s, zz * C + cosA,
  ];
}

function applyMat3(m: number[], v: Vec3): Vec3 {
  const [x, y, z] = v;
  return [
    m[0] * x + m[1] * y + m[2] * z,
    m[3] * x + m[4] * y + m[5] * z,
    m[6] * x + m[7] * y + m[8] * z,
  ];
}

function mulMat3(a: number[], b: number[]): number[] {
  const r = new Array<number>(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      r[i * 3 + j] =
        a[i * 3] * b[j] +
        a[i * 3 + 1] * b[3 + j] +
        a[i * 3 + 2] * b[6 + j];
    }
  }
  return r;
}

function rotationAround(axis: Vec3, angle: number): number[] {
  const [ax, ay, az] = normalise(axis);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const C = 1 - c;
  const xx = ax * ax, yy = ay * ay, zz = az * az;
  const xy = ax * ay, xz = ax * az, yz = ay * az;
  return [
    xx * C + c, xy * C - az * s, xz * C + ay * s,
    xy * C + az * s, yy * C + c, yz * C - ax * s,
    xz * C - ay * s, yz * C + ax * s, zz * C + c,
  ];
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function lerpVec(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

/** Signed angle from `from` to `to` around `axis`, after projecting into the axis plane. */
function signedAngleAround(axis: Vec3, from: Vec3, to: Vec3): number {
  const a = normalise(axis);
  const fromP = sub(from, scale(a, dot(from, a)));
  const toP = sub(to, scale(a, dot(to, a)));
  const lf = Math.hypot(...fromP);
  const lt = Math.hypot(...toP);
  if (lf < 1e-9 || lt < 1e-9) return 0;
  const f = scale(fromP, 1 / lf);
  const t = scale(toP, 1 / lt);
  return Math.atan2(dot(a, cross(f, t)), dot(f, t));
}

function smallestAlignTwist(axis: Vec3, from: Vec3, to: Vec3): number {
  const plus = signedAngleAround(axis, from, to);
  const minus = signedAngleAround(axis, from, scale(to, -1));
  return Math.abs(minus) < Math.abs(plus) ? minus : plus;
}

function det3(m: number[]): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

/** Householder reflection through the plane with unit normal `n`. det = −1. */
function mirrorThrough(n: Vec3): number[] {
  const [x, y, z] = normalise(n);
  return [
    1 - 2 * x * x, -2 * x * y, -2 * x * z,
    -2 * y * x, 1 - 2 * y * y, -2 * y * z,
    -2 * z * x, -2 * z * y, 1 - 2 * z * z,
  ];
}

function vertexPositions(positions: Float32Array): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i + 2 < positions.length; i += 3) {
    pts.push([positions[i], positions[i + 1], positions[i + 2]]);
  }
  return pts;
}

function cyclicOrder(pts: Vec3[], center: Vec3, axis: Vec3): number[] {
  const a = normalise(axis);
  let ref: Vec3 = [1, 0, 0];
  if (Math.abs(dot(ref, a)) > 0.9) ref = [0, 1, 0];
  const u = normalise(sub(ref, scale(a, dot(ref, a))));
  const v = cross(a, u);
  return pts
    .map((p, index) => {
      const d = sub(p, center);
      const x = dot(d, u);
      const y = dot(d, v);
      return { index, angle: Math.atan2(y, x) };
    })
    .sort((p, q) => p.angle - q.angle)
    .map((p) => p.index);
}

function meanPointDistance(
  pts: Vec3[],
  ta: ArrayTransform,
  tb: ArrayTransform,
  order: number[],
  shift: number,
): number {
  if (order.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < order.length; i++) {
    const ia = order[i];
    const ib = order[(i + shift) % order.length];
    sum += dist(transformPoint(pts[ia], ta), transformPoint(pts[ib], tb));
  }
  return sum / order.length;
}

/**
 * Approximate face normals for regular N-unit shells:
 * - 6: cube faces (±X, ±Y, ±Z)
 * - 8: octahedron faces (directions of cube vertices, ±1,±1,±1)
 * - 20: an icosahedron-like set of directions (hard-coded approximate).
 */
export function assemblyDirections(unitCount: ReschUnitCount): Vec3[] {
  if (unitCount === 2) {
    return [
      [0, 0, 1],
      [0, 0, -1],
    ].map(normalise);
  }

  if (unitCount === 6) {
    return [
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
      [0, 0, 1],
      [0, 0, -1],
    ].map(normalise);
  }

  if (unitCount === 8) {
    const dirs: Vec3[] = [];
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        for (const sz of [-1, 1]) {
          dirs.push(normalise([sx, sy, sz]));
        }
      }
    }
    return dirs;
  }

  if (unitCount === 12) {
    // 12 directions corresponding to dodecahedron faces (vertices of an icosahedron)
    const phi = (1 + Math.sqrt(5)) / 2;
    const dirs: Vec3[] = [];
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        dirs.push(normalise([0, sx, sy * phi]));
        dirs.push(normalise([sx, sy * phi, 0]));
        dirs.push(normalise([sx * phi, 0, sy]));
      }
    }
    return dirs;
  }

  // 20 dodecahedron vertices: exact normals of the 20 icosahedron faces.
  const phi = (1 + Math.sqrt(5)) / 2;
  const invPhi = 1 / phi;
  const raw: Vec3[] = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) raw.push([sx, sy, sz]);
    }
  }
  for (const sa of [-1, 1]) {
    for (const sb of [-1, 1]) {
      raw.push([0, sa * invPhi, sb * phi]);
      raw.push([sa * invPhi, sb * phi, 0]);
      raw.push([sa * phi, 0, sb * invPhi]);
    }
  }
  return raw.map(normalise);
}

interface ArrayTransform {
  rotation: number[];
  translation: Vec3;
  center: Vec3;
}

function meshCenter(positions: Float32Array): Vec3 {
  if (positions.length < 3) return [0, 0, 0];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    minX = Math.min(minX, positions[i]);
    minY = Math.min(minY, positions[i + 1]);
    minZ = Math.min(minZ, positions[i + 2]);
    maxX = Math.max(maxX, positions[i]);
    maxY = Math.max(maxY, positions[i + 1]);
    maxZ = Math.max(maxZ, positions[i + 2]);
  }
  return [
    (minX + maxX) / 2,
    (minY + maxY) / 2,
    (minZ + maxZ) / 2,
  ];
}

/** Extent of the unit in the plane perpendicular to its outward axis. */
function inPlaneRadius(positions: Float32Array, center: Vec3, axis: Vec3): number {
  const a = normalise(axis);
  let radius = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const d: Vec3 = [
      positions[i] - center[0],
      positions[i + 1] - center[1],
      positions[i + 2] - center[2],
    ];
    const along = dot(d, a);
    radius = Math.max(
      radius,
      Math.hypot(
        d[0] - along * a[0],
        d[1] - along * a[1],
        d[2] - along * a[2],
      ),
    );
  }
  return Math.max(radius, 1e-6);
}

function weldToleranceFor(positions: Float32Array, axis: Vec3): number {
  const center = meshCenter(positions);
  return Math.max(1e-4, inPlaneRadius(positions, center, axis) * 0.03);
}

function cloneTransforms(transforms: ArrayTransform[]): ArrayTransform[] {
  return transforms.map((transform) => ({
    rotation: [...transform.rotation],
    translation: [...transform.translation] as Vec3,
    center: [...transform.center] as Vec3,
  }));
}

function neighborPairsForSnap(unitCount: ReschUnitCount): Array<[number, number]> {
  if (unitCount === 2) return [[0, 1]];
  return neighborUnitPairs(unitCount);
}

function boundarySegsFromIndexedMesh(
  positions: Float32Array,
  indices: ArrayLike<number>,
): BorderSeg[] {
  const incidence = new Map<string, { a: number; b: number; count: number }>();
  const addEdge = (ia: number, ib: number) => {
    const lo = Math.min(ia, ib);
    const hi = Math.max(ia, ib);
    const key = `${lo},${hi}`;
    const prev = incidence.get(key);
    if (prev) prev.count += 1;
    else incidence.set(key, { a: ia, b: ib, count: 1 });
  };
  for (let i = 0; i + 2 < indices.length; i += 3) {
    addEdge(indices[i], indices[i + 1]);
    addEdge(indices[i + 1], indices[i + 2]);
    addEdge(indices[i + 2], indices[i]);
  }
  const segs: BorderSeg[] = [];
  for (const edge of incidence.values()) {
    if (edge.count !== 1) continue;
    const ao = edge.a * 3;
    const bo = edge.b * 3;
    const a: Vec3 = [positions[ao], positions[ao + 1], positions[ao + 2]];
    const b: Vec3 = [positions[bo], positions[bo + 1], positions[bo + 2]];
    const raw = sub(b, a);
    const len = Math.hypot(...raw);
    if (len < 1e-9) continue;
    segs.push({
      a,
      b,
      mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2],
      dir: scale(raw, 1 / len),
      len,
    });
  }
  return segs;
}

function outlineSegs(
  positions: Float32Array,
  outline?: Float32Array,
  indices?: ArrayLike<number>,
): BorderSeg[] {
  if (outline && outline.length >= 6) return borderSegsFromLines(outline);
  if (indices && indices.length >= 3) return boundarySegsFromIndexedMesh(positions, indices);
  return [];
}

function endpointError(a: BorderSeg, b: BorderSeg, flip: boolean): number {
  if (flip) return dist(a.a, b.b) + dist(a.b, b.a);
  return dist(a.a, b.a) + dist(a.b, b.b);
}

function bestBorderPair(
  segsA: BorderSeg[],
  segsB: BorderSeg[],
  usedA: boolean[],
  usedB: boolean[],
  kinds?: Array<'a' | 'b'>,
): { sa: number; sb: number; flip: boolean } | null {
  let best: { sa: number; sb: number; flip: boolean } | null = null;
  let bestScore = Infinity;
  for (let sa = 0; sa < segsA.length; sa++) {
    if (usedA[sa]) continue;
    for (let sb = 0; sb < segsB.length; sb++) {
      if (usedB[sb]) continue;
      if (kinds && kinds[sa] !== kinds[sb]) continue;
      const da = segsA[sa];
      const db = segsB[sb];
      const meanLen = 0.5 * (da.len + db.len);
      if (meanLen < 1e-9) continue;
      const lengthRatio = Math.abs(da.len - db.len) / meanLen;
      if (lengthRatio > 0.45) continue;
      const same = endpointError(da, db, false);
      const flip = endpointError(da, db, true);
      const ends = Math.min(same, flip);
      const score = ends + lengthRatio * meanLen;
      if (score < bestScore) {
        bestScore = score;
        best = { sa, sb, flip: flip < same };
      }
    }
  }
  return best;
}

/**
 * N>2: twist/slide so neighbouring **equal-length** paper borders occupy the
 * same segment. 2-unit assemblies use mirror point-pairing instead.
 */
function adsorbEdgeToEdge(
  transforms: ArrayTransform[],
  segs: BorderSeg[],
  unitCount: ReschUnitCount,
  adsorb: number,
  kinds?: Array<'a' | 'b'>,
): ArrayTransform[] {
  const t = Math.max(0, Math.min(1, adsorb));
  if (t <= 0 || segs.length === 0) return transforms;
  const dirs = assemblyDirections(unitCount);
  const pairs = neighborPairsForSnap(unitCount);
  const next = cloneTransforms(transforms);

  for (let iter = 0; iter < 14; iter++) {
    const twists = dirs.map(() => 0);
    const shifts = dirs.map((): Vec3 => [0, 0, 0]);
    const weights = dirs.map(() => 0);
    const instances = next.map((transform) => segs.map((seg) => transformSeg(seg, transform)));
    const used = instances.map((row) => row.map(() => false));

    for (const [ia, ib] of pairs) {
      const segsA = instances[ia];
      const segsB = instances[ib];
      if (!segsA || !segsB) continue;
      const match = bestBorderPair(segsA, segsB, used[ia], used[ib], kinds);
      if (!match) continue;
      used[ia][match.sa] = true;
      used[ib][match.sb] = true;
      const A = segsA[match.sa];
      const B = segsB[match.sb];
      const b0 = match.flip ? B.b : B.a;
      const b1 = match.flip ? B.a : B.b;
      const target0 = lerpVec(A.a, b0, 0.5);
      const target1 = lerpVec(A.b, b1, 0.5);
      const targetMid = lerpVec(target0, target1, 0.5);
      const targetDir = normalise(sub(target1, target0));
      const axisA = dirs[ia];
      const axisB = dirs[ib];
      twists[ia] += smallestAlignTwist(axisA, A.dir, targetDir);
      twists[ib] += smallestAlignTwist(axisB, match.flip ? scale(B.dir, -1) : B.dir, targetDir);
      shifts[ia] = add(shifts[ia], sub(targetMid, A.mid));
      shifts[ib] = add(shifts[ib], sub(targetMid, B.mid));
      weights[ia] += 1;
      weights[ib] += 1;
    }

    const damp = 0.72 * t;
    for (let i = 0; i < next.length; i++) {
      if (weights[i] === 0) continue;
      const twist = (twists[i] / weights[i]) * damp;
      const shift = scale(shifts[i], damp / weights[i]);
      if (Math.abs(twist) > 1e-8) {
        next[i].rotation = mulMat3(rotationAround(dirs[i], twist), next[i].rotation);
      }
      next[i].translation = add(next[i].translation, shift);
    }
  }
  return next;
}

/**
 * 2-unit special case: flip 180° about the fold axis, then mirror through
 * the equatorial plane (Mz ∘ Rz(π)). Not a plain Householder copy.
 * Vertices are identified in cyclic order (轮换对应点).
 */
function hingeAxis(sourceAxis: Vec3): Vec3 {
  const axis = normalise(sourceAxis);
  const helper: Vec3 = Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  return normalise(cross(axis, helper));
}

function twoUnitMirrorTransforms(
  positions: Float32Array,
  sourceAxis: Vec3,
  adsorb: number,
  qPoints?: Vec3[],
  pairTheta = 0,
): ArrayTransform[] {
  const center = meshCenter(positions);
  const axis = normalise(sourceAxis);
  const radius = inPlaneRadius(positions, center, axis);
  const t = Math.max(0, Math.min(1, adsorb));
  const open = Math.max(0, pairTheta);
  const gap = radius * 0.25 * (1 - 0.92 * t) * Math.max(0.06, Math.cos(open));
  const pts = qPoints && qPoints.length >= 3 ? qPoints : vertexPositions(positions);
  const hinge = hingeAxis(axis);
  const openA = rotationAround(hinge, open / 2);
  const openB = rotationAround(hinge, -open / 2);
  const order = cyclicOrder(pts, center, axis);
  const identity: ArrayTransform = {
    rotation: openA,
    translation: scale(axis, gap),
    center,
  };
  const flip = rotationAround(axis, Math.PI);
  const mirror = mirrorThrough(axis);
  const flipThenMirror = mulMat3(mirror, flip);
  let bestR = mulMat3(openB, flipThenMirror);
  let bestErr = Infinity;
  const n = Math.max(order.length, 1);
  for (let shift = 0; shift < n; shift++) {
    const angled = mulMat3(openB, mulMat3(rotationAround(axis, (shift * 2 * Math.PI) / n), flipThenMirror));
    const tb: ArrayTransform = {
      rotation: angled,
      translation: scale(axis, -gap),
      center,
    };
    const err = meanPointDistance(pts, identity, tb, order, shift);
    if (err < bestErr) {
      bestErr = err;
      bestR = angled;
    }
  }
  const pair: ArrayTransform[] = [
    identity,
    { rotation: bestR, translation: scale(axis, -gap), center },
  ];
  return snapTwoUnitQPoints(pair, pts, t);
}

/** Pull cyclically corresponding q-points of the 2-unit pair together. */
function snapTwoUnitQPoints(
  transforms: ArrayTransform[],
  qs: Vec3[],
  adsorb: number,
): ArrayTransform[] {
  if (qs.length < 3 || adsorb <= 0) return transforms;
  const t0 = transforms[0];
  const t1 = transforms[1];
  const a = qs.map((q) => transformPoint(q, t0));
  const b = qs.map((q) => transformPoint(q, t1));
  let bestShift = 0;
  let bestErr = Infinity;
  for (let s = 0; s < qs.length; s++) {
    let err = 0;
    for (let i = 0; i < qs.length; i++) {
      const p = a[i];
      const q = b[(i + s) % qs.length];
      err += Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    }
    if (err < bestErr) {
      bestErr = err;
      bestShift = s;
    }
  }
  let shiftA: Vec3 = [0, 0, 0];
  let shiftB: Vec3 = [0, 0, 0];
  for (let i = 0; i < qs.length; i++) {
    const p = a[i];
    const q = b[(i + bestShift) % qs.length];
    const mid: Vec3 = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    shiftA = add(shiftA, sub(mid, p));
    shiftB = add(shiftB, sub(mid, q));
  }
  const w = adsorb / qs.length;
  return [
    { ...t0, translation: add(t0.translation, scale(shiftA, w)) },
    { ...t1, translation: add(t1.translation, scale(shiftB, w)) },
  ];
}

/**
 * N>2 copies sit on a centrosymmetric polyhedron. The unit is assumed
 * centrosymmetric, so a proper rotation to each face lets equal-length
 * borders of neighbours mate without flipping the paper.
 */
function centrosymmetricTransforms(
  positions: Float32Array,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3,
): ArrayTransform[] {
  const center = meshCenter(positions);
  const radius = inPlaneRadius(positions, center, sourceAxis);
  const dirs = assemblyDirections(unitCount);
  let minAngle = Math.PI;
  for (let i = 0; i < dirs.length; i++) {
    for (let j = i + 1; j < dirs.length; j++) {
      minAngle = Math.min(
        minAngle,
        Math.acos(Math.max(-1, Math.min(1, dot(dirs[i], dirs[j])))),
      );
    }
  }
  const shellRadius = radius / Math.max(Math.tan(minAngle / 2), 0.15);
  return dirs.map((dir) => ({
    rotation: rotationFromTo(sourceAxis, dir),
    translation: scale(dir, shellRadius),
    center,
  }));
}

function namedEdgesToSegs(rim: LiftedUnitRim): { segs: BorderSeg[]; kinds: Array<'a' | 'b'> } {
  const segs: BorderSeg[] = rim.edges.map((e) => ({
    a: e.a,
    b: e.b,
    mid: e.mid,
    dir: e.dir,
    len: e.len,
  }));
  const kinds = rim.edges.map((e) => e.kind);
  return { segs, kinds };
}

function arrayTransforms(
  positions: Float32Array,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3 = [0, 0, 1],
  adsorb = 0,
  outline?: Float32Array,
  indices?: ArrayLike<number>,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): ArrayTransform[] {
  if (unitCount === 2) {
    return twoUnitMirrorTransforms(
      positions,
      sourceAxis,
      adsorb,
      namedRim?.q,
      pairHingeTheta(omegaT),
    );
  }
  const base = centrosymmetricTransforms(positions, unitCount, sourceAxis);
  const stiffness = Math.max(adsorb, foldFractionFromDrive(omegaT));
  if (namedRim && namedRim.edges.length >= 3) {
    const { segs, kinds } = namedEdgesToSegs(namedRim);
    return adsorbEdgeToEdge(base, segs, unitCount, stiffness, kinds);
  }
  const segs = outlineSegs(positions, outline, indices);
  return adsorbEdgeToEdge(base, segs, unitCount, stiffness);
}

function foldFractionFromDrive(omegaT: number): number {
  if (!Number.isFinite(omegaT) || omegaT <= 0) return 0;
  return Math.max(0, Math.min(1, omegaT / Math.PI));
}

/** Undirected pairs of units that share a face of the symmetry polyhedron. */
export function neighborUnitPairs(unitCount: ReschUnitCount): Array<[number, number]> {
  const dirs = assemblyDirections(unitCount);
  const pairs: Array<[number, number]> = [];
  for (let i = 0; i < dirs.length; i++) {
    let maxDot = -2;
    for (let j = 0; j < dirs.length; j++) {
      if (i === j) continue;
      maxDot = Math.max(maxDot, dot(dirs[i], dirs[j]));
    }
    for (let j = i + 1; j < dirs.length; j++) {
      const d = dot(dirs[i], dirs[j]);
      if (d >= maxDot - 1e-3 && d > -0.35) pairs.push([i, j]);
    }
  }
  return pairs;
}

/** Angle between adjacent unit axes — the connecting-edge dihedral supplement. */
export function connectingHingeAngle(unitCount: ReschUnitCount): number {
  const dirs = assemblyDirections(unitCount);
  let maxDot = -1;
  for (let i = 0; i < dirs.length; i++) {
    for (let j = i + 1; j < dirs.length; j++) {
      const d = dot(dirs[i], dirs[j]);
      if (d > maxDot && d < 0.999) maxDot = d;
    }
  }
  return Math.acos(Math.max(-1, Math.min(1, maxDot)));
}

interface BorderSeg {
  a: Vec3;
  b: Vec3;
  mid: Vec3;
  dir: Vec3;
  len: number;
}

function borderSegsFromLines(lines: Float32Array): BorderSeg[] {
  const segs: BorderSeg[] = [];
  for (let i = 0; i + 5 < lines.length; i += 6) {
    const a: Vec3 = [lines[i], lines[i + 1], lines[i + 2]];
    const b: Vec3 = [lines[i + 3], lines[i + 4], lines[i + 5]];
    const mid: Vec3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    const raw: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const len = Math.hypot(raw[0], raw[1], raw[2]);
    if (len < 1e-9) continue;
    segs.push({ a, b, mid, dir: [raw[0] / len, raw[1] / len, raw[2] / len], len });
  }
  return segs;
}

function transformSeg(seg: BorderSeg, transform: ArrayTransform): BorderSeg {
  const a = transformPoint(seg.a, transform);
  const b = transformPoint(seg.b, transform);
  const mid: Vec3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  const raw: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const len = Math.hypot(raw[0], raw[1], raw[2]) || 1;
  return { a, b, mid, dir: [raw[0] / len, raw[1] / len, raw[2] / len], len };
}

function identifyNamedRimFits(
  rim: LiftedUnitRim,
  referencePositions: Float32Array,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3,
  adsorb: number,
  omegaT = 0,
): { connectingEdgeCount: number; unmatchedBorderCount: number; edgeFits: EdgeFitMatch[] } {
  const transforms = arrayTransforms(
    referencePositions,
    unitCount,
    sourceAxis,
    adsorb,
    undefined,
    undefined,
    rim,
    omegaT,
  );
  const edgeFits: EdgeFitMatch[] = [];

  if (unitCount === 2) {
    const q0 = rim.q.map((q) => transformPoint(q, transforms[0]));
    const q1 = rim.q.map((q) => transformPoint(q, transforms[1]));
    let bestShift = 0;
    let bestErr = Infinity;
    for (let s = 0; s < 3; s++) {
      let err = 0;
      for (let i = 0; i < 3; i++) {
        const a = q0[i];
        const b = q1[(i + s) % 3];
        err += Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      }
      if (err < bestErr) {
        bestErr = err;
        bestShift = s;
      }
    }
    for (let i = 0; i < 3; i++) {
      const a = q0[i];
      const j = (i + bestShift) % 3;
      const b = q1[j];
      edgeFits.push({
        unitA: 0,
        unitB: 1,
        edgeA: i,
        edgeB: j,
        slotA: `q${i + 1}`,
        slotB: `q${j + 1}`,
        kind: 'q',
        length: 0,
        gap: Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
      });
    }
    return { connectingEdgeCount: 3, unmatchedBorderCount: 0, edgeFits };
  }

  const { segs, kinds } = namedEdgesToSegs(rim);
  const instances = transforms.map((tr) => segs.map((seg) => transformSeg(seg, tr)));
  const used = instances.map((row) => row.map(() => false));
  for (const [ia, ib] of neighborUnitPairs(unitCount)) {
    const match = bestBorderPair(instances[ia], instances[ib], used[ia], used[ib], kinds);
    if (!match) continue;
    used[ia][match.sa] = true;
    used[ib][match.sb] = true;
    const A = instances[ia][match.sa];
    const B = instances[ib][match.sb];
    const eA = rim.edges[match.sa];
    const eB = rim.edges[match.sb];
    edgeFits.push({
      unitA: ia,
      unitB: ib,
      edgeA: match.sa,
      edgeB: match.sb,
      slotA: eA.slot,
      slotB: eB.slot,
      kind: eA.kind,
      length: 0.5 * (A.len + B.len),
      gap: Math.hypot(A.mid[0] - B.mid[0], A.mid[1] - B.mid[1], A.mid[2] - B.mid[2]),
    });
  }
  let unmatchedBorderCount = 0;
  for (const row of used) {
    for (const taken of row) if (!taken) unmatchedBorderCount++;
  }
  return {
    connectingEdgeCount: edgeFits.length,
    unmatchedBorderCount,
    edgeFits,
  };
}

/**
 * Match named exterior arrays (a1–a3, b1–b3) of neighbouring copies.
 * Same-class only: short legs to short legs, hypotenuses to hypotenuses.
 */
export function identifyConnectingBorders(
  borderLines: Float32Array,
  referencePositions: Float32Array,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3 = [0, 0, 1],
  _tolerance?: number,
  adsorb = 0,
  indices?: ArrayLike<number>,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): { connectingEdgeCount: number; unmatchedBorderCount: number; edgeFits: EdgeFitMatch[] } {
  const empty = { connectingEdgeCount: 0, unmatchedBorderCount: 0, edgeFits: [] as EdgeFitMatch[] };
  if (namedRim) {
    return identifyNamedRimFits(namedRim, referencePositions, unitCount, sourceAxis, adsorb, omegaT);
  }
  let source = borderSegsFromLines(borderLines);
  if (source.length === 0 && indices && indices.length >= 3) {
    source = boundarySegsFromIndexedMesh(referencePositions, indices);
  }
  if (source.length === 0) return empty;
  const transforms = arrayTransforms(
    referencePositions,
    unitCount,
    sourceAxis,
    adsorb,
    borderLines,
  );
  const instances = transforms.map((transform) =>
    source.map((seg) => transformSeg(seg, transform)),
  );
  const used = instances.map((segs) => segs.map(() => false));
  const edgeFits: EdgeFitMatch[] = [];

  for (const [ia, ib] of neighborUnitPairs(unitCount)) {
    const segsA = instances[ia];
    const segsB = instances[ib];
    if (!segsA || !segsB) continue;
    let bestA = -1;
    let bestB = -1;
    let bestScore = Infinity;
    for (let sa = 0; sa < segsA.length; sa++) {
      if (used[ia][sa]) continue;
      for (let sb = 0; sb < segsB.length; sb++) {
        if (used[ib][sb]) continue;
        const da = segsA[sa];
        const db = segsB[sb];
        const meanLen = 0.5 * (da.len + db.len);
        if (meanLen < 1e-9) continue;
        const lengthRatio = Math.abs(da.len - db.len) / meanLen;
        if (lengthRatio > 0.12) continue;
        const midDist = Math.hypot(
          da.mid[0] - db.mid[0],
          da.mid[1] - db.mid[1],
          da.mid[2] - db.mid[2],
        );
        const score = midDist + lengthRatio * meanLen;
        if (score < bestScore) {
          bestScore = score;
          bestA = sa;
          bestB = sb;
        }
      }
    }
    if (bestA >= 0) {
      const midDist = Math.hypot(
        segsA[bestA].mid[0] - segsB[bestB].mid[0],
        segsA[bestA].mid[1] - segsB[bestB].mid[1],
        segsA[bestA].mid[2] - segsB[bestB].mid[2],
      );
      used[ia][bestA] = true;
      used[ib][bestB] = true;
      edgeFits.push({
        unitA: ia,
        unitB: ib,
        edgeA: bestA,
        edgeB: bestB,
        length: 0.5 * (segsA[bestA].len + segsB[bestB].len),
        gap: midDist,
      });
    }
  }

  let unmatchedBorderCount = 0;
  for (const row of used) {
    for (const taken of row) if (!taken) unmatchedBorderCount++;
  }
  return {
    connectingEdgeCount: edgeFits.length,
    unmatchedBorderCount,
    edgeFits,
  };
}

function transformPoint(p: Vec3, transform: ArrayTransform): Vec3 {
  const local: Vec3 = [
    p[0] - transform.center[0],
    p[1] - transform.center[1],
    p[2] - transform.center[2],
  ];
  const rotated = applyMat3(transform.rotation, local);
  return [
    rotated[0] + transform.translation[0],
    rotated[1] + transform.translation[1],
    rotated[2] + transform.translation[2],
  ];
}

/**
 * Array the exact mesh produced from the active 2D OrigamiModel. This is the
 * renderer-facing path; unlike buildAssemblyMesh it never creates a separate
 * hidden Resch model.
 */
export function buildArrayedFoldMesh(
  fold: Pick<FoldResult, 'positions' | 'normals' | 'indices'>,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3 = [0, 0, 1],
  adsorb = 0,
  outline?: Float32Array,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): AssemblyMesh {
  const transforms = arrayTransforms(
    fold.positions,
    unitCount,
    sourceAxis,
    adsorb,
    outline,
    fold.indices,
    namedRim,
    omegaT,
  );
  const vertexCount = fold.positions.length / 3;
  const positions = new Float32Array(fold.positions.length * transforms.length);
  const normals = new Float32Array(fold.normals.length * transforms.length);
  const indices = new Uint32Array(fold.indices.length * transforms.length);

  transforms.forEach((transform, instanceIndex) => {
    for (let v = 0; v < vertexCount; v++) {
      const source = v * 3;
      const target = (instanceIndex * vertexCount + v) * 3;
      const p = transformPoint(
        [fold.positions[source], fold.positions[source + 1], fold.positions[source + 2]],
        transform,
      );
      const n = normalise(applyMat3(transform.rotation, [
        fold.normals[source],
        fold.normals[source + 1],
        fold.normals[source + 2],
      ]));
      positions[target] = p[0];
      positions[target + 1] = p[1];
      positions[target + 2] = p[2];
      normals[target] = n[0];
      normals[target + 1] = n[1];
      normals[target + 2] = n[2];
    }
    const vertexOffset = instanceIndex * vertexCount;
    const indexOffset = instanceIndex * fold.indices.length;
    const reverseWinding = det3(transform.rotation) < 0;
    for (let i = 0; i + 2 < fold.indices.length; i += 3) {
      const a = fold.indices[i] + vertexOffset;
      const b = fold.indices[i + 1] + vertexOffset;
      const c = fold.indices[i + 2] + vertexOffset;
      if (reverseWinding) {
        indices[indexOffset + i] = a;
        indices[indexOffset + i + 1] = c;
        indices[indexOffset + i + 2] = b;
      } else {
        indices[indexOffset + i] = a;
        indices[indexOffset + i + 1] = b;
        indices[indexOffset + i + 2] = c;
      }
    }
  });
  return { positions, normals, indices };
}

/** Array crease/wire segments with the exact same transforms as the panels. */
export function buildArrayedLineSegments(
  linePositions: Float32Array,
  referencePositions: Float32Array,
  unitCount: ReschUnitCount,
  sourceAxis: Vec3 = [0, 0, 1],
  adsorb = 0,
  outline?: Float32Array,
  indices?: ArrayLike<number>,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): Float32Array {
  if (linePositions.length === 0) return new Float32Array(0);
  const reference = referencePositions.length > 0 ? referencePositions : linePositions;
  const transforms = arrayTransforms(
    reference,
    unitCount,
    sourceAxis,
    adsorb,
    outline,
    indices,
    namedRim,
    omegaT,
  );
  const result = new Float32Array(linePositions.length * transforms.length);
  transforms.forEach((transform, instanceIndex) => {
    const offset = instanceIndex * linePositions.length;
    for (let i = 0; i < linePositions.length; i += 3) {
      const p = transformPoint(
        [linePositions[i], linePositions[i + 1], linePositions[i + 2]],
        transform,
      );
      result[offset + i] = p[0];
      result[offset + i + 1] = p[1];
      result[offset + i + 2] = p[2];
    }
  });
  return result;
}

/** Merge coincident vertices and remove triangles collapsed by the merge. */
export function weldAssemblyMesh(
  mesh: AssemblyMesh,
  tolerance = 1e-5,
): AssemblyMesh {
  const safeTolerance = Math.max(tolerance, 1e-12);
  const keyFor = (x: number, y: number, z: number) =>
    `${Math.round(x / safeTolerance)},${Math.round(y / safeTolerance)},${Math.round(z / safeTolerance)}`;
  const vertexMap = new Map<string, number>();
  const remap = new Uint32Array(mesh.positions.length / 3);
  const positions: number[] = [];
  const normalSums: number[] = [];

  for (let vertex = 0; vertex < remap.length; vertex++) {
    const offset = vertex * 3;
    const key = keyFor(
      mesh.positions[offset],
      mesh.positions[offset + 1],
      mesh.positions[offset + 2],
    );
    let target = vertexMap.get(key);
    if (target === undefined) {
      target = positions.length / 3;
      vertexMap.set(key, target);
      positions.push(
        mesh.positions[offset],
        mesh.positions[offset + 1],
        mesh.positions[offset + 2],
      );
      normalSums.push(0, 0, 0);
    }
    remap[vertex] = target;
    normalSums[target * 3] += mesh.normals[offset] ?? 0;
    normalSums[target * 3 + 1] += mesh.normals[offset + 1] ?? 0;
    normalSums[target * 3 + 2] += mesh.normals[offset + 2] ?? 0;
  }

  const indices: number[] = [];
  for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
    const a = remap[mesh.indices[i]];
    const b = remap[mesh.indices[i + 1]];
    const c = remap[mesh.indices[i + 2]];
    if (a !== b && b !== c && c !== a) indices.push(a, b, c);
  }

  const normals = new Float32Array(normalSums.length);
  for (let i = 0; i < normalSums.length; i += 3) {
    const n = normalise([normalSums[i], normalSums[i + 1], normalSums[i + 2]]);
    normals[i] = n[0];
    normals[i + 1] = n[1];
    normals[i + 2] = n[2];
  }
  return {
    positions: new Float32Array(positions),
    normals,
    indices: new Uint32Array(indices),
  };
}

/** Mid-plane shell used for CAD welding and true boundary-edge validation. */
export function getWeldedAssemblyMesh(
  fold: Pick<FoldResult, 'positions' | 'facePanels'> & { indices?: ArrayLike<number> },
  unitCount: ReschUnitCount,
  sourceAxis: Vec3 = [0, 0, 1],
  tolerance?: number,
  adsorb = 0,
  outline?: Float32Array,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): AssemblyMesh {
  if (fold.positions.length === 0 || fold.facePanels.length === 0) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
    };
  }
  const transforms = arrayTransforms(
    fold.positions,
    unitCount,
    sourceAxis,
    adsorb,
    outline,
    fold.indices,
    namedRim,
    omegaT,
  );
  const baseTol = typeof tolerance === 'number' && tolerance > 0
    ? tolerance
    : weldToleranceFor(fold.positions, sourceAxis);
  const weldTol = baseTol * (1 + 3 * Math.max(0, Math.min(1, adsorb)));
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];

  for (const transform of transforms) {
    const reverseWinding = det3(transform.rotation) < 0;
    for (const panel of fold.facePanels) {
      if (panel.midPlaneVerts.length < 3) continue;
      const base = positions.length / 3;
      let normal = normalise(applyMat3(transform.rotation, panel.normal));
      if (reverseWinding) normal = scale(normal, -1);
      for (const vertex of panel.midPlaneVerts) {
        const p = transformPoint(vertex, transform);
        positions.push(...p);
        normals.push(...normal);
      }
      for (let i = 1; i < panel.midPlaneVerts.length - 1; i++) {
        if (reverseWinding) indices.push(base, base + i + 1, base + i);
        else indices.push(base, base + i, base + i + 1);
      }
    }
  }
  return weldAssemblyMesh({
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint32Array(indices),
  }, weldTol);
}

export function inspectAssemblyTopology(mesh: AssemblyMesh): {
  boundaryEdgeCount: number;
  nonManifoldEdgeCount: number;
  isWatertight: boolean;
} {
  const incidence = new Map<string, number>();
  const addEdge = (a: number, b: number) => {
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    incidence.set(key, (incidence.get(key) ?? 0) + 1);
  };
  for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
    const a = mesh.indices[i];
    const b = mesh.indices[i + 1];
    const c = mesh.indices[i + 2];
    addEdge(a, b);
    addEdge(b, c);
    addEdge(c, a);
  }
  let boundaryEdgeCount = 0;
  let nonManifoldEdgeCount = 0;
  for (const count of incidence.values()) {
    if (count === 1) boundaryEdgeCount++;
    else if (count > 2) nonManifoldEdgeCount++;
  }
  return {
    boundaryEdgeCount,
    nonManifoldEdgeCount,
    isWatertight:
      mesh.indices.length > 0 &&
      boundaryEdgeCount === 0 &&
      nonManifoldEdgeCount === 0,
  };
}

/** Metrics measured from the same active geometry that is sent to Three.js. */
export function evaluateArrayedFold(
  fold: FoldResult,
  unitCount: ReschUnitCount,
  prebuiltMesh?: AssemblyMesh,
  sourceAxis: Vec3 = [0, 0, 1],
  borderLines?: Float32Array,
  adsorb = 0,
  namedRim?: LiftedUnitRim | null,
  omegaT = 0,
): ArrayedFoldMetrics {
  const emptyConnecting = {
    connectingEdgeCount: 0,
    unmatchedBorderCount: 0,
    edgeFits: [] as EdgeFitMatch[],
  };
  if (fold.positions.length === 0) {
    return {
      unitCount,
      omegaTarget: FOUR_PI / unitCount,
      omegaTotal: 0,
      omegaGlobalResidual: FOUR_PI,
      radius: 0,
      radialEpsilon: 0,
      boundaryEdgeCount: 0,
      nonManifoldEdgeCount: 0,
      isWatertight: false,
      connectingHingeAngle: connectingHingeAngle(unitCount),
      isKinematicallyClosed: false,
      solidAngleRelErr: 1,
      topologyVerified: false,
      rigidConstraintsSatisfied: false,
      loopConstraintsSatisfied: false,
      collisionFree: false,
      closureEvidence: 'none',
      ...emptyConnecting,
    };
  }
  const welded = getWeldedAssemblyMesh(
    fold,
    unitCount,
    sourceAxis,
    undefined,
    adsorb,
    borderLines,
    namedRim,
    omegaT,
  );
  let omegaSigned = 0;
  for (let i = 0; i + 2 < welded.indices.length; i += 3) {
    const ia = welded.indices[i] * 3;
    const ib = welded.indices[i + 1] * 3;
    const ic = welded.indices[i + 2] * 3;
    omegaSigned += signedSolidAngleOfTriangle(
      [welded.positions[ia], welded.positions[ia + 1], welded.positions[ia + 2]],
      [welded.positions[ib], welded.positions[ib + 1], welded.positions[ib + 2]],
      [welded.positions[ic], welded.positions[ic + 1], welded.positions[ic + 2]],
    );
  }
  const omegaTotal = Math.abs(omegaSigned);

  const mesh = prebuiltMesh ?? welded;
  const radii: number[] = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    radii.push(Math.hypot(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]));
  }
  const radius = radii.length === 0
    ? 0
    : radii.reduce((sum, value) => sum + value, 0) / radii.length;
  const maxDeviation = radii.reduce(
    (max, value) => Math.max(max, Math.abs(value - radius)),
    0,
  );
  const topology = inspectAssemblyTopology(welded);
  const connecting = identifyConnectingBorders(
    borderLines ?? new Float32Array(0),
    fold.positions,
    unitCount,
    sourceAxis,
    undefined,
    adsorb,
    fold.indices,
    namedRim,
    omegaT,
  );
  const omegaGlobalResidual = Math.abs(omegaTotal - FOUR_PI);
  return {
    unitCount,
    omegaTarget: FOUR_PI / unitCount,
    omegaTotal,
    omegaGlobalResidual,
    radius,
    radialEpsilon: radius > 1e-12 ? maxDeviation / radius : 0,
    ...topology,
    ...connecting,
    connectingHingeAngle: connectingHingeAngle(unitCount),
    isKinematicallyClosed: false,
    solidAngleRelErr: omegaGlobalResidual / FOUR_PI,
    topologyVerified: false,
    rigidConstraintsSatisfied: false,
    loopConstraintsSatisfied: false,
    collisionFree: false,
    closureEvidence: 'none',
  };
}

export interface SphericalValencyPreview {
  polyhedron: string;
  chi: number;
  faces: number;
  vertices: number;
  edges: number;
  faceSides: 3 | 4 | 5;
  vertexValence: number;
  fiveValentVertexCount: number;
  injectPentagonalAtVertices: boolean;
  faceUnitKind: ReschUnitKind;
  note: string;
}

/**
 * Topology precheck: Euler χ and vertex valency of the target spherical shell.
 * 5-valent vertices require PentagonalReschUnit injection at those nodes.
 */
export function previewSphericalValency(unitCount: ReschUnitCount): SphericalValencyPreview {
  if (unitCount === 2) {
    return {
      polyhedron: 'mirror pair',
      chi: 0,
      faces: 2,
      vertices: 0,
      edges: 0,
      faceSides: 3,
      vertexValence: 0,
      fiveValentVertexCount: 0,
      injectPentagonalAtVertices: false,
      faceUnitKind: 'triangular',
      note: '2U is a flip-then-mirror pair. No spherical Euler injection.',
    };
  }
  if (unitCount === 6) {
    return {
      polyhedron: 'cube',
      chi: 2,
      faces: 6,
      vertices: 8,
      edges: 12,
      faceSides: 4,
      vertexValence: 3,
      fiveValentVertexCount: 0,
      injectPentagonalAtVertices: false,
      faceUnitKind: 'triangular',
      note: 'Cube vertices are 3-valent. No pentagonal genus unit.',
    };
  }
  if (unitCount === 8) {
    return {
      polyhedron: 'octahedron',
      chi: 2,
      faces: 8,
      vertices: 6,
      edges: 12,
      faceSides: 3,
      vertexValence: 4,
      fiveValentVertexCount: 0,
      injectPentagonalAtVertices: false,
      faceUnitKind: 'triangular',
      note: 'Octahedron vertices are 4-valent. Homogeneous triangular 8U stays on the Ω+J path.',
    };
  }
  if (unitCount === 12) {
    return {
      polyhedron: 'dodecahedron',
      chi: 2,
      faces: 12,
      vertices: 20,
      edges: 30,
      faceSides: 5,
      vertexValence: 3,
      fiveValentVertexCount: 0,
      injectPentagonalAtVertices: false,
      faceUnitKind: 'pentagonal',
      note: 'Dodecahedron faces are pentagons; vertices are 3-valent. Face units should be PentagonalReschUnit.',
    };
  }
  return {
    polyhedron: 'icosahedron',
    chi: 2,
    faces: 20,
    vertices: 12,
    edges: 30,
    faceSides: 3,
    vertexValence: 5,
    fiveValentVertexCount: 12,
    injectPentagonalAtVertices: true,
    faceUnitKind: 'triangular',
    note: 'Icosahedron has 12 vertices of valence 5. Inject PentagonalReschUnit at each 5-valent node.',
  };
}

export interface IcosahedronFrameField {
  edge: number;
  vertices: Vec3[];
  faceCenters: Vec3[];
  vertexNormals: Vec3[];
  faceDirections: Vec3[];
  faceVertices: number[][];
  vertexFaces: number[][];
}

function azimuthAround(axis: Vec3, point: Vec3): number {
  const n = normalise(axis);
  const ref = Math.abs(n[2]) < 0.9 ? normalise(cross(n, [0, 0, 1])) : normalise(cross(n, [1, 0, 0]));
  const y = cross(n, ref);
  return Math.atan2(dot(point, y), dot(point, ref));
}

/**
 * Faces of a regular icosahedron from its 1-skeleton (20 oriented triples).
 * Do not pick the nearest 3 vertices to an independent 20-direction set:
 * those directions are a dual dodecahedron in a rotated frame and yield 4/6-valent
 * vertices instead of the icosahedron incidence graph.
 */
export function regularIcosahedronFaces(vertices: Vec3[]): number[][] {
  const n = vertices.length;
  let edge = Infinity;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = dist(vertices[i], vertices[j]);
      if (d > 1e-9 && d < edge) edge = d;
    }
  }
  const tol = Math.max(1e-6 * edge, 1e-9);
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(dist(vertices[i], vertices[j]) - edge) < tol) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  const faces: number[][] = [];
  const seen = new Set<string>();
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      for (const k of adj[i]) {
        if (k <= j) continue;
        if (!adj[j].includes(k)) continue;
        const key = [i, j, k].sort((a, b) => a - b).join(',');
        if (seen.has(key)) continue;
        seen.add(key);
        const nrm = cross(sub(vertices[j], vertices[i]), sub(vertices[k], vertices[i]));
        const c = scale(add(add(vertices[i], vertices[j]), vertices[k]), 1 / 3);
        const ids = dot(nrm, c) > 0 ? [i, j, k] : [i, k, j];
        const cn = normalise(c);
        ids.sort((a, b) => azimuthAround(cn, vertices[a]) - azimuthAround(cn, vertices[b]));
        faces.push(ids);
      }
    }
  }
  return faces;
}

/**
 * Regular icosahedron sites: 12 vertices V_k, 20 face centers F_m,
 * scaled so adjacent vertices are `edge` apart.
 */
export function icosahedronFrameField(edge: number): IcosahedronFrameField {
  const L = Math.max(edge, 1e-9);
  const vertsN = assemblyDirections(12);
  let minEdge = Infinity;
  for (let i = 0; i < vertsN.length; i++) {
    for (let j = i + 1; j < vertsN.length; j++) {
      const d = dist(vertsN[i], vertsN[j]);
      if (d > 0.2 && d < minEdge) minEdge = d;
    }
  }
  const s = L / Math.max(minEdge, 1e-9);
  const vertices = vertsN.map((v) => scale(v, s));
  const faceVertices = regularIcosahedronFaces(vertices);
  const faceCenters = faceVertices.map((ids) => {
    const c = ids.reduce((acc, i) => add(acc, vertices[i]), [0, 0, 0] as Vec3);
    return scale(c, 1 / Math.max(ids.length, 1));
  });
  const faceDirections = faceCenters.map((c) => normalise(c));
  const vertexFaces = vertices.map((v, j) => {
    const incident: number[] = [];
    faceVertices.forEach((vs, i) => {
      if (vs.includes(j)) incident.push(i);
    });
    return incident.sort((a, b) => azimuthAround(v, faceCenters[a] ?? v) - azimuthAround(v, faceCenters[b] ?? v));
  });
  return {
    edge: L,
    vertices,
    faceCenters,
    vertexNormals: vertices.map((v) => normalise(v)),
    faceDirections,
    faceVertices,
    vertexFaces,
  };
}

/**
 * Place a pentagon so its center is at V_k, star axis along ±V_k,
 * and the five flap tips are phase-aligned to the five incident face centers.
 */
export function alignPentagonRadialPose(
  localFlapTips: Vec3[],
  vertex: Vec3,
  incidentFaceCenters: Vec3[],
): { pose: RigidPose; radial: Vec3; phase: number; inverted: boolean; alignment: number } {
  const origin: Vec3 = [0, 0, 0];
  const nOut = normalise(vertex);
  const score = (n: Vec3) => {
    const R0 = rotationFromTo([0, 0, 1], n);
    const nPair = Math.min(localFlapTips.length, incidentFaceCenters.length);
    let phase = 0;
    for (let i = 0; i < nPair; i++) {
      phase += signedAngleAround(n, applyMat3(R0, localFlapTips[i]), sub(incidentFaceCenters[i], vertex));
    }
    phase /= Math.max(nPair, 1);
    const R = mulMat3(rotationAround(n, phase), R0);
    let alignment = 0;
    for (let i = 0; i < nPair; i++) {
      const wq = applyMat3(R, localFlapTips[i]);
      const tgt = sub(incidentFaceCenters[i], vertex);
      const ln = Math.hypot(...wq);
      const tn = Math.hypot(...tgt);
      if (ln > 1e-12 && tn > 1e-12) {
        alignment += (wq[0] * tgt[0] + wq[1] * tgt[1] + wq[2] * tgt[2]) / (ln * tn);
      }
    }
    return { R, phase, alignment };
  };
  const plus = score(nOut);
  const minus = score(scale(nOut, -1));
  const useMinus = minus.alignment > plus.alignment;
  const best = useMinus ? minus : plus;
  return {
    pose: { rotation: best.R, translation: [...vertex] as Vec3, center: origin },
    radial: useMinus ? scale(nOut, -1) : nOut,
    phase: best.phase,
    inverted: useMinus,
    alignment: best.alignment,
  };
}

export { verifyCongruence, GeometryMismatchError } from '../origami/geometryCongruence';

export function applyPoseLocal(p: Vec3, pose: RigidPose): Vec3 {
  const lx = p[0] - pose.center[0];
  const ly = p[1] - pose.center[1];
  const lz = p[2] - pose.center[2];
  const R = pose.rotation;
  return [
    R[0] * lx + R[1] * ly + R[2] * lz + pose.translation[0],
    R[3] * lx + R[4] * ly + R[5] * lz + pose.translation[1],
    R[6] * lx + R[7] * ly + R[8] * lz + pose.translation[2],
  ];
}

/**
 * Void triangle at icosahedron face `face`: the three pentagon q tips already
 * placed at the face's vertices, in face-corner order.
 */
export function gapTriangleAtFace(
  field: IcosahedronFrameField,
  pentaFrame: PentagonalSlotFrame,
  vertexPoses: RigidPose[],
  face: number,
): Vec3[] {
  const verts = field.faceVertices[face] ?? [];
  return verts.map((v, corner) => {
    const rays = field.vertexFaces[v] ?? [];
    const ray = Math.max(0, rays.indexOf(face));
    const q = pentaFrame.q[ray] ?? pentaFrame.q[0];
    const pose = vertexPoses[v];
    return pose ? applyPoseLocal(q, pose) : q;
  });
}

export function placeAllPentagonFrames(
  field: IcosahedronFrameField,
  pentaFrame: PentagonalSlotFrame,
): RigidPose[] {
  return field.vertices.map((vertex, v) => {
    const centers = (field.vertexFaces[v] ?? []).map((f) => field.faceCenters[f] ?? [0, 0, 0] as Vec3);
    return alignPentagonRadialPose([...pentaFrame.q], vertex, centers).pose;
  });
}

/** Assemble-time congruence of one face gap against the triangular unit q-triangle. */
export function verifyFaceCongruence(
  gapQs: Vec3[],
  unitQs: Vec3[],
): CongruenceReport {
  return compareCongruence(gapQs, unitQs);
}

/** Kabsch the triangle's three q slots onto three already-placed pentagon flap tips. */
export function sandwichTrianglePose(
  localQs: Vec3[],
  targetQs: Vec3[],
): { pose: RigidPose; residual: number } {
  const fit = kabschAlign(localQs, targetQs);
  return {
    pose: { rotation: fit.rotation, translation: fit.translation, center: [0, 0, 0] },
    residual: fit.residual,
  };
}

export interface UmbrellaSubassembly {
  vertex: number;
  faces: number[];
  bonds: VertexFaceBond[];
  globalBonds: VertexFaceBond[];
  /** Unique faces in the raw bond table for this vertex (may exceed 5 if topK over-assigns). */
  rawIncidentFaces: number;
}

export type UmbrellaVerdict = 'kinematically-compatible' | 'intrinsic-incompatibility' | 'inconclusive';

/** Feasibility branch after the local 5-bond LM (no 20U loop). */
export function classifyUmbrellaFeasibility(
  maxEndpointError: number,
  residualNorm: number,
): { verdict: UmbrellaVerdict; nextStep: string } {
  if (maxEndpointError <= 1e-10 && residualNorm <= 1e-10) {
    return {
      verdict: 'kinematically-compatible',
      nextStep: 'Local 1+5 closed. Broadcast δ_star to the 12 pentagons and restart 20U LM.',
    };
  }
  if (maxEndpointError > 1e-3) {
    return {
      verdict: 'intrinsic-incompatibility',
      nextStep: 'PentagonalReschUnit still cannot reach the required 3D dihedral. Refine δ_star or the star metric without stretching a/b.',
    };
  }
  return {
    verdict: 'inconclusive',
    nextStep: 'Residual is between 1e-10 and 1e-3; rerun with a refined flap seed.',
  };
}

function officialUmbrellaFaces(allocation: TopologyAllocation, vertex: number): number[] {
  const vertexUnit = allocation.units.find((u) => u.role === 'vertex' && u.index === vertex);
  if (vertexUnit && vertexUnit.incident.length >= 5) {
    return vertexUnit.incident.slice(0, 5);
  }
  const raw = allocation.vertexFaceBonds.filter((b) => b.vertex === vertex);
  const byRay = new Map<number, number>();
  for (const b of raw) {
    if (!byRay.has(b.vertexRay)) byRay.set(b.vertexRay, b.face);
  }
  const faces = [...byRay.entries()].sort((a, b) => a[0] - b[0]).map(([, f]) => f);
  return faces.slice(0, 5);
}

/**
 * Isolate one 5-valent vertex: 1 PentagonalReschUnit + its 5 triangular
 * neighbours. Uses the orchestrator's official 5-star, not the raw bond
 * table (nearest-3 can attach a sixth face to a vertex).
 */
export function extractUmbrellaSubassembly(
  allocation: TopologyAllocation,
  vertex = 0,
): UmbrellaSubassembly {
  const v = Math.max(0, Math.min(vertex, Math.max(0, allocation.fiveValentVertexCount - 1)));
  const rawAll = allocation.vertexFaceBonds.filter((b) => b.vertex === v);
  const rawIncidentFaces = new Set(rawAll.map((b) => b.face)).size;
  const faces = officialUmbrellaFaces(allocation, v);
  const star = new Set(faces);
  const globalBonds = rawAll
    .filter((b) => star.has(b.face))
    .sort((a, b) => a.vertexRay - b.vertexRay)
    .filter((b, i, arr) => arr.findIndex((x) => x.face === b.face) === i);
  const local = new Map(faces.map((f, i) => [f, i]));
  const bonds = globalBonds.map((b) => ({
    ...b,
    face: local.get(b.face) ?? 0,
    vertex: 0,
  }));
  return { vertex: v, faces, bonds, globalBonds, rawIncidentFaces };
}
