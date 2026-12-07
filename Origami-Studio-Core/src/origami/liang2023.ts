/**
 * Liang et al., Mechanism and Machine Theory 179 (2023) 105101.
 *
 * Analytic 1-DOF seeds and Jacobian helpers for the rigid-assembly solver.
 * Paper equations stay here and in alphaDrive.ts — they are not mixed into
 * snap or 2D topology identity.
 *
 *   α_C(ωt) = 60° − arctan((2 cos ωt + 1) / √3)
 *   θ(ωt)   = ωt / 2          (2-unit book angle, 0 → 90°)
 */

import { alphaC, pairHingeTheta } from './alphaDrive';
import {
  add,
  applyMat3,
  axisAngleToMat,
  mulMat3,
  sub,
  type RigidPose,
  type Vec3,
} from './se3';
import type { ConnectionTable, RimSlot } from './connectionTable';
import { slotEndpoints } from './connectionTable';
import type { LiftedUnitRim } from './unitRim';

const FLIP_THEN_MIRROR = [-1, 0, 0, 0, -1, 0, 0, 0, -1];

export function liangAlphaC(omegaT: number): number {
  return alphaC(omegaT);
}

export function liangBookAngle(omegaT: number): number {
  return pairHingeTheta(omegaT);
}

/** Analytic book rotation R_z-free about +X, the 2U hinge in the paper. */
export function liangBookRotation(omegaT: number): number[] {
  const theta = liangBookAngle(omegaT);
  return axisAngleToMat(theta, 0, 0);
}

/**
 * 2U seed: R_1 = R_Liang(θ) · (−I), t_1 = (0,0,2 q̄_z).
 * After stripping −I, R_free = R_Liang so R_free^T R_0 R_Liang = I at R_0 = I.
 */
export function liang2023TwoUnitSeed(
  lifted: LiftedUnitRim,
  omegaT: number,
): RigidPose[] {
  const qz = lifted.q.reduce((s, q) => s + q[2], 0) / 3;
  const origin: Vec3 = [0, 0, 0];
  const Rbook = liangBookRotation(omegaT);
  return [
    { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [0, 0, 0], center: origin },
    {
      rotation: mulMat3(Rbook, FLIP_THEN_MIRROR),
      translation: [0, 0, 2 * qz],
      center: origin,
    },
  ];
}

/**
 * Tangent of the Liang 1-DOF in the packed 6-parameter chart of unit 1
 * (t_x,t_y,t_z, ω_x,ω_y,ω_z). Book angle is about +X ⇒ basis ê_ωx.
 */
export function liang2023NullspaceBasis(paramCount: number): number[][] {
  if (paramCount < 6) return [];
  const v = new Array<number>(paramCount).fill(0);
  v[3] = 1;
  return [v];
}

function hat(v: Vec3): Vec3[] {
  return [
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0],
  ];
}

function mulHat(v: Vec3, p: Vec3): Vec3 {
  const H = hat(v);
  return [
    H[0][0] * p[0] + H[0][1] * p[1] + H[0][2] * p[2],
    H[1][0] * p[0] + H[1][1] * p[1] + H[1][2] * p[2],
    H[2][0] * p[0] + H[2][1] * p[1] + H[2][2] * p[2],
  ];
}

/**
 * Analytic Jacobian of point-coincidence residuals w.r.t. packed unit-1..N
 * parameters. Avoids finite-difference rank drop near singular folds.
 * Virtual slots contribute no rows.
 */
export function liangAnalyticJacobian(
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
  paramCount: number,
): number[][] {
  const rows: number[][] = [];
  const nUnits = table.unitCount;
  for (const c of table.connections) {
    if (c.kind === 'virtual') continue;
    const endsA = slotEndpoints(lifted, c.slotA as RimSlot, false);
    const endsB = slotEndpoints(lifted, c.slotB as RimSlot, false);
    if (!endsA || !endsB) continue;
    const points: Array<{ pa: Vec3; pb: Vec3; ua: number; ub: number }> = [
      { pa: endsA.a, pb: c.flip ? endsB.b : endsB.a, ua: c.unitA, ub: c.unitB },
    ];
    if (c.kind !== 'vertex-q') {
      points.push({
        pa: endsA.b,
        pb: c.flip ? endsB.a : endsB.b,
        ua: c.unitA,
        ub: c.unitB,
      });
    }
    for (const pt of points) {
      const rowX = new Array<number>(paramCount).fill(0);
      const rowY = new Array<number>(paramCount).fill(0);
      const rowZ = new Array<number>(paramCount).fill(0);
      const fill = (unit: number, local: Vec3, sign: number) => {
        if (unit <= 0 || unit >= nUnits) return;
        const pose = poses[unit];
        const col = (unit - 1) * 6;
        const body = sub(local, pose.center);
        rowX[col] += sign;
        rowY[col + 1] += sign;
        rowZ[col + 2] += sign;
        const world = applyMat3(pose.rotation, body);
        const dWx = mulHat([1, 0, 0], world);
        const dWy = mulHat([0, 1, 0], world);
        const dWz = mulHat([0, 0, 1], world);
        rowX[col + 3] += sign * dWx[0];
        rowY[col + 3] += sign * dWx[1];
        rowZ[col + 3] += sign * dWx[2];
        rowX[col + 4] += sign * dWy[0];
        rowY[col + 4] += sign * dWy[1];
        rowZ[col + 4] += sign * dWy[2];
        rowX[col + 5] += sign * dWz[0];
        rowY[col + 5] += sign * dWz[1];
        rowZ[col + 5] += sign * dWz[2];
      };
      fill(pt.ua, pt.pa, 1);
      fill(pt.ub, pt.pb, -1);
      rows.push(rowX, rowY, rowZ);
    }
  }
  return rows;
}

export function applyLiangSeedTranslation(
  poses: RigidPose[],
  extra: Vec3,
): RigidPose[] {
  return poses.map((p, i) =>
    i === 0 ? p : { ...p, translation: add(p.translation, extra) },
  );
}

export function liangExpectedFreeRotation(omegaT: number): number[] {
  return liangBookRotation(omegaT);
}

export function scaleNullspace(basis: number[][], s: number): number[][] {
  return basis.map((v) => v.map((x) => x * s));
}
