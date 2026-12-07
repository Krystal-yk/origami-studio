/**
 * Single Resch / RTT unit internal dihedral kinematics.
 *
 * A unit is 3-DOF in the flap dihedrals θ = [θ1, θ2, θ3]ᵀ (one mountain
 * crease per ray). The analytic 1-DOF drive of Liang 2023 is the symmetric
 * subspace θ_i = α_C(ωt). Forward kinematics maps θ onto the three outer
 * slots and boundary vertices; that rim is what the assembly solver mates.
 */

import type { OrigamiModel } from './OrigamiModel';
import { alphaC, clampOmegaT, COMPACT_OMEGA_T, OMEGA_T_MAX } from './alphaDrive';
import { extractUnitRim, liftUnitRim, type LiftedUnitRim, type UnitRim } from './unitRim';
import { foldTo3DCore, type FoldResult } from './foldTo3D';
import { centralFaceId } from './unitKinematics';
import { solidAngleOfTriangle } from '../kinematics/SolidAngleSolver';
import {
  add,
  applyMat3,
  cross,
  det3,
  dist,
  dot,
  mulMat3,
  normalise,
  scale,
  sub,
  transposeMat3,
  type RigidPose,
  type Vec3,
} from './se3';
import { CHIRALITY_REFLECT_Q1 } from './chiralityMap';
import type { ReschUnitCount } from '../parametric/TopologyPreset';

/** Interior mountain dihedrals, one per C3 ray, radians. */
export type UnitTheta = [number, number, number];

export const OCTAHEDRON_DIHEDRAL = Math.acos(-1 / 3);
export const ICOSAHEDRON_DIHEDRAL = Math.acos(-Math.sqrt(5) / 3);

export function platonicDihedral(unitCount: ReschUnitCount): number | null {
  if (unitCount === 8) return OCTAHEDRON_DIHEDRAL;
  if (unitCount === 20) return ICOSAHEDRON_DIHEDRAL;
  return null;
}

export function platonicSolidAngle(unitCount: ReschUnitCount): number {
  return (4 * Math.PI) / unitCount;
}

/** Symmetric 1-DOF subspace: every flap takes α_C(ωt). */
export function driveToDihedrals(omegaT: number): UnitTheta {
  const a = alphaC(omegaT);
  return [a, a, a];
}

export function meanDihedral(theta: UnitTheta): number {
  return (theta[0] + theta[1] + theta[2]) / 3;
}

export function clampUnitTheta(theta: UnitTheta): UnitTheta {
  const clamp = (x: number) => {
    if (!Number.isFinite(x)) return 0;
    return Math.max(0, Math.min(Math.PI, x));
  };
  return [clamp(theta[0]), clamp(theta[1]), clamp(theta[2])];
}

export function thetasEqual(a: UnitTheta, b: UnitTheta, tol = 1e-12): boolean {
  return Math.abs(a[0] - b[0]) <= tol && Math.abs(a[1] - b[1]) <= tol && Math.abs(a[2] - b[2]) <= tol;
}

/**
 * Deterministic C3-phased perturbation that leaves the symmetric 1-DOF
 * subspace. Used as a 20U seed so LM does not start on a zero-gradient
 * symmetric manifold.
 */
export function asymmetricThetaSeed(
  unitCount: number,
  base: UnitTheta,
  amplitude = 0.12,
): UnitTheta[] {
  const n = Math.max(1, unitCount);
  return Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n;
    return clampUnitTheta([
      base[0] + amplitude * Math.sin(a),
      base[1] + amplitude * Math.sin(a + (2 * Math.PI) / 3),
      base[2] + amplitude * Math.sin(a + (4 * Math.PI) / 3),
    ]);
  });
}

export function forwardUnitKinematicsFromTheta(
  model: OrigamiModel,
  theta: UnitTheta,
): UnitSlotFrame | null {
  return forwardUnitKinematics(model, meanDihedral(theta), clampUnitTheta(theta));
}

/** Write independent flap dihedrals onto m1, m2, m3. a/b borders stay rigid. */
export function applyUnitDihedrals(model: OrigamiModel, rim: UnitRim, theta: UnitTheta): void {
  const byM = new Map(rim.rays.map((ray, i) => [ray.mId, theta[i] ?? theta[0]]));
  for (const crease of model.creases.values()) {
    const commanded = byM.get(crease.id);
    if (commanded != null) {
      crease.type = 'mountain';
      crease.foldAngle = commanded;
    } else if (crease.rimRole?.startsWith('a') || crease.rimRole?.startsWith('b')) {
      crease.foldAngle = 0;
    }
  }
}

export function foldUnitFromTheta(model: OrigamiModel, theta: UnitTheta): FoldResult {
  const rim = extractUnitRim(model);
  if (!rim) {
    const frac = Math.max(0.01, Math.min(0.99, meanDihedral(theta) / (Math.PI / 2)));
    return foldTo3DCore(model, frac);
  }
  const clone = model.clone();
  applyUnitDihedrals(clone, rim, theta);
  const root = centralFaceId(clone, rim);
  return foldTo3DCore(clone, 1, {
    applyWeldClosure: true,
    useExactFoldAngles: true,
    rootFaceId: root,
  });
}

export interface UnitSlotFrame {
  theta: UnitTheta;
  omegaT: number;
  q: [Vec3, Vec3, Vec3];
  p: [Vec3, Vec3, Vec3];
  slots: Array<{ slot: string; a: Vec3; b: Vec3 }>;
  /** Dihedral between the central-face plane and the q-triangle. */
  effectiveVertexAngle: number;
  /** Solid angle of the q-triangle as seen from the hub centroid. */
  unitSolidAngle: number;
  fold: FoldResult;
  lifted: LiftedUnitRim;
}

function hubCentroid(lifted: LiftedUnitRim): Vec3 {
  return scale(add(add(lifted.p[0], lifted.p[1]), lifted.p[2]), 1 / 3);
}

function triangleNormal(a: Vec3, b: Vec3, c: Vec3): Vec3 {
  return normalise(cross(sub(b, a), sub(c, a)));
}

export function measureEffectiveVertexAngle(lifted: LiftedUnitRim): number {
  const nCentral = triangleNormal(lifted.p[0], lifted.p[1], lifted.p[2]);
  const nQ = triangleNormal(lifted.q[0], lifted.q[1], lifted.q[2]);
  return Math.acos(Math.max(-1, Math.min(1, Math.abs(dot(nCentral, nQ)))));
}

export function unitTileApexDepth(lifted: LiftedUnitRim, unitCount?: ReschUnitCount): number {
  if (unitCount !== 20) return 0;
  return dist(lifted.p[0], lifted.p[1]);
}

export function measureUnitSolidAngle(lifted: LiftedUnitRim, depth = 0): number {
  const n = triangleNormal(lifted.p[0], lifted.p[1], lifted.p[2]);
  const apex = depth > 0 ? sub(hubCentroid(lifted), scale(n, depth)) : hubCentroid(lifted);
  return solidAngleOfTriangle(
    sub(lifted.q[0], apex),
    sub(lifted.q[1], apex),
    sub(lifted.q[2], apex),
  );
}

export function forwardUnitKinematics(model: OrigamiModel, omegaT: number, theta?: UnitTheta): UnitSlotFrame | null {
  const rim = extractUnitRim(model);
  if (!rim) return null;
  const used = theta ?? driveToDihedrals(omegaT);
  const fold = foldUnitFromTheta(model, used);
  const lifted = liftUnitRim(model, rim, fold);
  if (!lifted) return null;
  const slots = [
    ...lifted.q.map((q, i) => ({ slot: `q${i + 1}`, a: q, b: q })),
    ...lifted.edges.map((e) => ({ slot: e.slot, a: e.a, b: e.b })),
  ];
  return {
    theta: used,
    omegaT,
    q: lifted.q,
    p: lifted.p,
    slots,
    effectiveVertexAngle: measureEffectiveVertexAngle(lifted),
    unitSolidAngle: measureUnitSolidAngle(lifted, 0),
    fold,
    lifted,
  };
}

function evaluateDrive(model: OrigamiModel, omegaT: number): UnitSlotFrame | null {
  return forwardUnitKinematics(model, clampOmegaT(omegaT));
}

function searchOmegaT(
  model: OrigamiModel,
  score: (frame: UnitSlotFrame) => number,
  seed = 0,
): { omegaT: number; frame: UnitSlotFrame | null; error: number } {
  const samples = 40;
  let bestT = clampOmegaT(seed);
  let bestFrame = evaluateDrive(model, bestT);
  let best = bestFrame ? score(bestFrame) : Infinity;
  for (let i = 0; i <= samples; i++) {
    const t = (i / samples) * OMEGA_T_MAX;
    const frame = evaluateDrive(model, t);
    if (!frame) continue;
    const e = score(frame);
    if (e < best) {
      best = e;
      bestT = t;
      bestFrame = frame;
    }
  }
  let lo = Math.max(0, bestT - OMEGA_T_MAX / samples);
  let hi = Math.min(OMEGA_T_MAX, bestT + OMEGA_T_MAX / samples);
  for (let k = 0; k < 16; k++) {
    const t1 = lo + (hi - lo) / 3;
    const t2 = hi - (hi - lo) / 3;
    const f1 = evaluateDrive(model, t1);
    const f2 = evaluateDrive(model, t2);
    const e1 = f1 ? score(f1) : Infinity;
    const e2 = f2 ? score(f2) : Infinity;
    if (e1 < e2) {
      hi = t2;
      if (e1 < best) {
        best = e1;
        bestT = t1;
        bestFrame = f1;
      }
    } else {
      lo = t1;
      if (e2 < best) {
        best = e2;
        bestT = t2;
        bestFrame = f2;
      }
    }
  }
  return { omegaT: bestT, frame: bestFrame, error: best };
}

/** Invert the 1-DOF drive so a measured unit angle matches `targetRad`. */
export function inverseDriveForTargetAngle(
  model: OrigamiModel,
  targetRad: number,
  seed = 0,
): { omegaT: number; theta: UnitTheta; error: number; frame: UnitSlotFrame | null } {
  const found = searchOmegaT(
    model,
    (frame) => Math.abs(frame.effectiveVertexAngle - targetRad),
    seed,
  );
  return {
    omegaT: found.omegaT,
    theta: found.frame?.theta ?? driveToDihedrals(found.omegaT),
    error: found.error,
    frame: found.frame,
  };
}

/** Invert so the unit solid angle matches a spherical-tile target (e.g. 4π/N). */
export function inverseDriveForSolidAngle(
  model: OrigamiModel,
  targetOmega: number,
  seed = COMPACT_OMEGA_T,
  _unitCount?: ReschUnitCount,
): { omegaT: number; theta: UnitTheta; error: number; frame: UnitSlotFrame | null } {
  const omegaOf = (frame: UnitSlotFrame) => measureUnitSolidAngle(frame.lifted);
  const found = searchOmegaT(
    model,
    (frame) => {
      const omega = omegaOf(frame);
      if (omega > Math.PI) return Infinity;
      return Math.abs(omega - targetOmega);
    },
    seed,
  );
  let t = found.omegaT;
  let frame = found.frame;
  for (let k = 0; k < 12; k++) {
    if (!frame) break;
    const f = omegaOf(frame) - targetOmega;
    if (Math.abs(f) < 1e-8) break;
    const hi = evaluateDrive(model, clampOmegaT(t + 1e-4));
    const lo = evaluateDrive(model, clampOmegaT(t - 1e-4));
    if (!hi || !lo) break;
    const fp = (omegaOf(hi) - omegaOf(lo)) / 2e-4;
    if (Math.abs(fp) < 1e-8) break;
    t = clampOmegaT(t - f / fp);
    frame = evaluateDrive(model, t);
  }
  return {
    omegaT: t,
    theta: frame?.theta ?? driveToDihedrals(t),
    error: frame ? Math.abs(omegaOf(frame) - targetOmega) : found.error,
    frame,
  };
}

/**
 * Drive that matches the platonic tile: solid angle 4π/N, and the effective
 * vertex angle toward the octahedron / icosahedron dihedral when defined.
 */
export function inverseDriveForPolyhedron(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  seed = 0,
): { omegaT: number; theta: UnitTheta; error: number; targetDihedral: number | null; frame: UnitSlotFrame | null } {
  const targetOmega = platonicSolidAngle(unitCount);
  const solid = inverseDriveForSolidAngle(model, targetOmega, seed || COMPACT_OMEGA_T, unitCount);
  return {
    omegaT: solid.omegaT,
    theta: solid.theta,
    error: solid.error,
    targetDihedral: platonicDihedral(unitCount),
    frame: solid.frame,
  };
}

function orthonormalFrame(a: Vec3, b: Vec3): number[] {
  const x = normalise(a);
  const z = normalise(cross(a, b));
  const y = cross(z, x);
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
}

/** Proper rigid alignment of `src` onto `dst` (3-point frame, det(R)=+1). */
export function kabschAlign(
  src: Vec3[],
  dst: Vec3[],
): { rotation: number[]; translation: Vec3; residual: number } {
  const n = Math.min(src.length, dst.length);
  if (n < 2) {
    return { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [0, 0, 0], residual: Infinity };
  }
  const cs: Vec3 = [0, 0, 0];
  const cd: Vec3 = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    cs[0] += src[i][0];
    cs[1] += src[i][1];
    cs[2] += src[i][2];
    cd[0] += dst[i][0];
    cd[1] += dst[i][1];
    cd[2] += dst[i][2];
  }
  const inv = 1 / n;
  cs[0] *= inv;
  cs[1] *= inv;
  cs[2] *= inv;
  cd[0] *= inv;
  cd[1] *= inv;
  cd[2] *= inv;
  const s0 = sub(src[0], cs);
  const s1 = sub(src[1], cs);
  const d0 = sub(dst[0], cd);
  const d1 = sub(dst[1], cd);
  const Fs = orthonormalFrame(s0, n > 2 ? sub(src[2], cs) : s1);
  const Fd = orthonormalFrame(d0, n > 2 ? sub(dst[2], cd) : d1);
  let rotation = mulMat3(Fd, transposeMat3(Fs));
  if (det3(rotation) < 0) {
    const flip = [1, 0, 0, 0, 1, 0, 0, 0, -1];
    rotation = mulMat3(Fd, mulMat3(flip, transposeMat3(Fs)));
  }
  const translation = sub(cd, applyMat3(rotation, cs));
  let residual = 0;
  for (let i = 0; i < n; i++) {
    residual += dist(add(applyMat3(rotation, src[i]), translation), dst[i]);
  }
  return { rotation, translation, residual: residual / n };
}

/** 2U seed: a proper rotation maps the odd q pairing and reverses face orientation. */
export function twoUnitChiralitySeed(lifted: LiftedUnitRim): RigidPose[] {
  const sigma = CHIRALITY_REFLECT_Q1;
  const src: Vec3[] = [];
  const dst: Vec3[] = [];
  for (let i = 0; i < 3; i++) {
    src.push(lifted.q[sigma[i]]);
    dst.push(lifted.q[i]);
  }
  const fit = kabschAlign(src, dst);
  const origin: Vec3 = [0, 0, 0];
  return [
    { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [0, 0, 0], center: origin },
    {
      rotation: fit.rotation,
      translation: fit.translation,
      center: origin,
    },
  ];
}

export function chiralityExpectedFreeRotation(lifted: LiftedUnitRim): number[] {
  const sigma = CHIRALITY_REFLECT_Q1;
  const src: Vec3[] = [];
  const dst: Vec3[] = [];
  for (let i = 0; i < 3; i++) {
    src.push(lifted.q[sigma[i]]);
    dst.push(lifted.q[i]);
  }
  return kabschAlign(src, dst).rotation;
}

export function chiralityRegistrationResidual(lifted: LiftedUnitRim): number {
  const sigma = CHIRALITY_REFLECT_Q1;
  const src: Vec3[] = [];
  const dst: Vec3[] = [];
  for (let i = 0; i < 3; i++) {
    src.push(lifted.q[sigma[i]]);
    dst.push(lifted.q[i]);
  }
  return kabschAlign(src, dst).residual;
}

export {
  clampStarDepth,
  DEFAULT_STAR_DEPTH,
  flapPoseJacobianWrtStarDepth,
  foldPentagonFromTheta,
  searchStarDepth,
} from './pentagonalReschKinematics';
