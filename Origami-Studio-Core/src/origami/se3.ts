export type Vec3 = [number, number, number];

export interface RigidPose {
  rotation: number[];
  translation: Vec3;
  center: Vec3;
}

export const IDENTITY_MAT3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function vec3(x = 0, y = 0, z = 0): Vec3 {
  return [x, y, z];
}

export function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function hypot3(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function dist(a: Vec3, b: Vec3): number {
  return hypot3(sub(a, b));
}

export function normalise(v: Vec3): Vec3 {
  const n = hypot3(v);
  if (n < 1e-12) return [0, 0, 1];
  return scale(v, 1 / n);
}

export function applyMat3(m: number[], v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

export function mulMat3(a: number[], b: number[]): number[] {
  const r = new Array<number>(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      r[i * 3 + j] =
        a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    }
  }
  return r;
}

export function transposeMat3(m: number[]): number[] {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

export function det3(m: number[]): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

export function identityPose(center: Vec3 = [0, 0, 0]): RigidPose {
  return { rotation: [...IDENTITY_MAT3], translation: [0, 0, 0], center: [...center] };
}

export function isFiniteVec3(v: unknown): v is Vec3 {
  return Array.isArray(v)
    && v.length >= 3
    && Number.isFinite(v[0])
    && Number.isFinite(v[1])
    && Number.isFinite(v[2]);
}

/** True when rotation/translation/center are numeric. Reflection (det = −1) is allowed. */
export function isFinitePose(pose: RigidPose | null | undefined): pose is RigidPose {
  if (!pose) return false;
  if (!Array.isArray(pose.rotation) || pose.rotation.length < 9) return false;
  if (!isFiniteVec3(pose.translation) || !isFiniteVec3(pose.center)) return false;
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(pose.rotation[i])) return false;
  }
  return true;
}

/**
 * Keep a finite pose as-is. Missing / NaN poses become identity at
 * `fallbackTranslation` (not the origin unless that is the only option).
 * Degenerate det is not collapsed to the origin — that stacked every 20U tile.
 */
export function sanitizePose(
  pose: RigidPose | null | undefined,
  fallbackTranslation: Vec3 = [0, 0, 0],
): RigidPose {
  if (isFinitePose(pose)) return pose;
  const raw = pose as Partial<RigidPose> | null | undefined;
  const translation = isFiniteVec3(raw?.translation) ? raw.translation : fallbackTranslation;
  const center = isFiniteVec3(raw?.center) ? raw.center : [0, 0, 0] as Vec3;
  return { rotation: [...IDENTITY_MAT3], translation: [...translation] as Vec3, center };
}

export function sanitizePoseList(
  poses: Array<RigidPose | null | undefined> | null | undefined,
  count: number,
  fallbackTranslation: Vec3 = [0, 0, 0],
): RigidPose[] {
  const src = poses ?? [];
  const n = Math.max(count, src.length);
  const out: RigidPose[] = [];
  for (let i = 0; i < n; i++) out.push(sanitizePose(src[i], fallbackTranslation));
  return out;
}

/** Minimal rotation taking unit vector `from` onto `to`. */
export function rotationFromTo(from: Vec3, to: Vec3): number[] {
  const f = normalise(from);
  const t = normalise(to);
  const c = Math.max(-1, Math.min(1, dot(f, t)));
  if (c > 1 - 1e-6) return [...IDENTITY_MAT3];
  if (c < -1 + 1e-6) {
    const ortho: Vec3 = Math.abs(f[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const axis = normalise(cross(f, ortho));
    return axisAngleToMat(axis[0] * Math.PI, axis[1] * Math.PI, axis[2] * Math.PI);
  }
  const axis = cross(f, t);
  const angle = Math.acos(c);
  const n = hypot3(axis);
  if (n < 1e-12) return [...IDENTITY_MAT3];
  return axisAngleToMat((axis[0] / n) * angle, (axis[1] / n) * angle, (axis[2] / n) * angle);
}

/** SE(3) that sits a local +z tile at `anchor` with radial +z. */
export function radialPose(anchor: Vec3): RigidPose {
  const t: Vec3 = isFiniteVec3(anchor) ? [...anchor] as Vec3 : [0, 0, 0];
  if (hypot3(t) < 1e-12) return identityPose();
  return {
    rotation: rotationFromTo([0, 0, 1], t),
    translation: t,
    center: [0, 0, 0],
  };
}

/** Replace origin-stacked poses with radial seeds on the given anchors. */
export function ensureSpreadPoses(
  poses: Array<RigidPose | null | undefined>,
  anchors: Vec3[],
): RigidPose[] {
  const n = Math.max(poses.length, anchors.length);
  const out: RigidPose[] = [];
  for (let i = 0; i < n; i++) {
    const pose = poses[i];
    const anchor = anchors[i] ?? [0, 0, 0] as Vec3;
    const minR = 0.15 * Math.max(hypot3(anchor), 1);
    if (isFinitePose(pose) && hypot3(pose.translation) > minR) {
      out.push(pose);
    } else {
      out.push(radialPose(anchor));
    }
  }
  return out;
}

export function applyPose(p: Vec3, pose: RigidPose): Vec3 {
  if (!pose?.rotation || !pose.translation || !pose.center) {
    return isFiniteVec3(p) ? [p[0], p[1], p[2]] : [0, 0, 0];
  }
  const src: Vec3 = isFiniteVec3(p) ? p : [0, 0, 0];
  const center: Vec3 = isFiniteVec3(pose.center) ? pose.center : [0, 0, 0];
  const translation: Vec3 = isFiniteVec3(pose.translation) ? pose.translation : [0, 0, 0];
  return add(applyMat3(pose.rotation, sub(src, center)), translation);
}

export function axisAngleToMat(rx: number, ry: number, rz: number): number[] {
  const angle = Math.hypot(rx, ry, rz);
  if (angle < 1e-12) return [...IDENTITY_MAT3];
  const ax = rx / angle;
  const ay = ry / angle;
  const az = rz / angle;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const C = 1 - c;
  const xx = ax * ax;
  const yy = ay * ay;
  const zz = az * az;
  const xy = ax * ay;
  const xz = ax * az;
  const yz = ay * az;
  return [
    xx * C + c, xy * C - az * s, xz * C + ay * s,
    xy * C + az * s, yy * C + c, yz * C - ax * s,
    xz * C - ay * s, yz * C + ax * s, zz * C + c,
  ];
}

export function matToAxisAngle(m: number[]): Vec3 {
  const cosA = Math.max(-1, Math.min(1, (m[0] + m[4] + m[8] - 1) / 2));
  const angle = Math.acos(cosA);
  if (angle < 1e-12) return [0, 0, 0];
  if (Math.PI - angle < 1e-6) {
    const xx = (m[0] + 1) / 2;
    const yy = (m[4] + 1) / 2;
    const zz = (m[8] + 1) / 2;
    const axis = normalise([Math.sqrt(Math.max(xx, 0)), Math.sqrt(Math.max(yy, 0)), Math.sqrt(Math.max(zz, 0))]);
    return scale(axis, angle);
  }
  const s = 2 * Math.sin(angle);
  return [(m[7] - m[5]) / s * angle, (m[2] - m[6]) / s * angle, (m[3] - m[1]) / s * angle];
}

export function mirrorZ(p: Vec3): Vec3 {
  return [p[0], p[1], -p[2]];
}

export function poseFromParams(center: Vec3, t: Vec3, r: Vec3): RigidPose {
  return {
    rotation: axisAngleToMat(r[0], r[1], r[2]),
    translation: [...t],
    center: [...center],
  };
}

export function paramsFromPose(pose: RigidPose): { t: Vec3; r: Vec3 } {
  return { t: [...pose.translation], r: matToAxisAngle(pose.rotation) };
}

export function relativePose(from: RigidPose, to: RigidPose): { rotation: number[]; translation: Vec3 } {
  const rInv = transposeMat3(from.rotation);
  return {
    rotation: mulMat3(rInv, to.rotation),
    translation: applyMat3(rInv, sub(to.translation, from.translation)),
  };
}

export function composeRelative(
  a: { rotation: number[]; translation: Vec3 },
  b: { rotation: number[]; translation: Vec3 },
): { rotation: number[]; translation: Vec3 } {
  return {
    rotation: mulMat3(a.rotation, b.rotation),
    translation: add(a.translation, applyMat3(a.rotation, b.translation)),
  };
}

/** ||R − I||_F + ||t|| for a relative motion. Identity ⇒ 0. */
export function se3IdentityResidual(R: number[], t: Vec3): number {
  const dR = [
    R[0] - 1, R[1], R[2],
    R[3], R[4] - 1, R[5],
    R[6], R[7], R[8] - 1,
  ];
  let s = 0;
  for (const v of dR) s += v * v;
  return Math.sqrt(s) + hypot3(t);
}

/**
 * Product of relative poses around a cycle of unit indices.
 * Closed loop ⇔ M_loop = I.
 */
export function poseLoopResidual(poses: RigidPose[], cycle: number[]): number {
  if (cycle.length < 2) return 0;
  let acc = { rotation: [...IDENTITY_MAT3], translation: [0, 0, 0] as Vec3 };
  for (let i = 0; i < cycle.length; i++) {
    const a = poses[cycle[i]];
    const b = poses[cycle[(i + 1) % cycle.length]];
    if (!a || !b) return Infinity;
    acc = composeRelative(acc, relativePose(a, b));
  }
  return se3IdentityResidual(acc.rotation, acc.translation);
}

/** Rank estimate by column-pivoted, re-orthogonalized modified Gram-Schmidt. */
export function numericRank(J: number[][], tol = 1e-6): number {
  const m = J.length;
  const n = J[0]?.length ?? 0;
  if (m === 0 || n === 0) return 0;
  const columns = Array.from({ length: n }, (_, j) => J.map((row) => row[j] ?? 0));
  const norms = columns.map((column) => vecNorm(column));
  let rank = 0;
  for (let col = 0; col < Math.min(m, n); col++) {
    let pivot = col;
    for (let j = col + 1; j < n; j++) {
      if (norms[j] > norms[pivot]) pivot = j;
    }
    if (pivot !== col) {
      [columns[col], columns[pivot]] = [columns[pivot], columns[col]];
      [norms[col], norms[pivot]] = [norms[pivot], norms[col]];
    }
    const column = columns[col];
    const norm = vecNorm(column);
    if (!Number.isFinite(norm) || norm <= tol) break;
    for (let i = 0; i < m; i++) column[i] /= norm;
    for (let j = col + 1; j < n; j++) {
      const candidate = columns[j];
      for (let pass = 0; pass < 2; pass++) {
        let projection = 0;
        for (let i = 0; i < m; i++) projection += column[i] * candidate[i];
        for (let i = 0; i < m; i++) candidate[i] -= projection * column[i];
      }
      norms[j] = vecNorm(candidate);
    }
    rank += 1;
  }
  return rank;
}

/** Dense SPD solve via Cholesky. Returns null if not SPD. */
export function choleskySolve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        if (sum <= 1e-18) return null;
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  const y = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }
  const x = new Array<number>(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < n; k++) sum -= L[k][i] * x[k];
    x[i] = sum / L[i][i];
  }
  return x;
}

export interface JacobianSingularityReport {
  rows: number;
  cols: number;
  rank: number;
  sigmaMax: number;
  sigmaMin: number;
  conditionNumber: number;
  singular: boolean;
  message: string;
}

function jacobiSymmetricEigenvalues(A0: number[][]): number[] {
  const n = A0.length;
  const A = A0.map((row) => row.slice());
  const maxSweeps = Math.min(64, 8 + 2 * n);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        off += apq * apq;
        if (Math.abs(apq) < 1e-14 * (1 + Math.abs(A[p][p]) + Math.abs(A[q][q]))) continue;
        const tau = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(tau) / (Math.abs(tau) + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        const s = t * c;
        const app = A[p][p];
        const aqq = A[q][q];
        A[p][p] = app * c * c - 2 * apq * s * c + aqq * s * s;
        A[q][q] = aqq * c * c + 2 * apq * s * c + app * s * s;
        A[p][q] = 0;
        A[q][p] = 0;
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = akp * c - akq * s;
          A[p][k] = A[k][p];
          A[k][q] = akq * c + akp * s;
          A[q][k] = A[k][q];
        }
      }
    }
    if (off < 1e-24) break;
  }
  return A.map((row, i) => row[i]);
}

function vecNorm(x: number[]): number {
  return Math.sqrt(x.reduce((s, v) => s + v * v, 0));
}

function oneSidedJacobiSingularValues(J: number[][]): number[] {
  const m = J.length;
  const n = J[0]?.length ?? 0;
  const columns = Array.from({ length: n }, (_, j) => J.map((row) => row[j] ?? 0));
  const maxSweeps = Math.max(24, Math.min(80, 2 * n));
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let changed = false;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const a = columns[p];
        const b = columns[q];
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let i = 0; i < m; i++) {
          alpha += a[i] * a[i];
          beta += b[i] * b[i];
          gamma += a[i] * b[i];
        }
        if (
          alpha === 0 || beta === 0
          || Math.abs(gamma) <= 1e-12 * Math.sqrt(alpha * beta)
        ) continue;
        const tau = (beta - alpha) / (2 * gamma);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        const s = c * t;
        for (let i = 0; i < m; i++) {
          const ap = a[i];
          const aq = b[i];
          a[i] = c * ap - s * aq;
          b[i] = s * ap + c * aq;
        }
        changed = true;
      }
    }
    if (!changed) break;
  }
  return columns.map(vecNorm).sort((a, b) => b - a);
}

/** Singular values in descending order; large matrices use one-sided Jacobi SVD. */
export function jacobianSingularValues(J: number[][]): number[] {
  const m = J.length;
  const n = J[0]?.length ?? 0;
  if (m === 0 || n === 0) return [];
  if (n > 80) return oneSidedJacobiSingularValues(J);
  const G: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < m; i++) {
    const row = J[i];
    for (let j = 0; j < n; j++) {
      const v = row[j];
      if (v === 0) continue;
      for (let k = j; k < n; k++) G[j][k] += v * row[k];
    }
  }
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < j; k++) G[j][k] = G[k][j];
  }
  return jacobiSymmetricEigenvalues(G)
    .map((e) => Math.sqrt(Math.max(0, e)))
    .sort((a, b) => b - a);
}

export function jacobianSingularityReport(
  J: number[][],
  condThresh = 1e8,
): JacobianSingularityReport {
  const rows = J.length;
  const cols = J[0]?.length ?? 0;
  const sigmas = jacobianSingularValues(J);
  const sigmaMax = sigmas[0] ?? 0;
  const sigmaMin = sigmas[sigmas.length - 1] ?? 0;
  const conditionNumber = sigmaMin > 0 ? sigmaMax / sigmaMin : Infinity;
  const rankTolerance = Math.max(1e-8, 1e-8 * sigmaMax);
  const rank = cols > 80
    ? sigmas.filter((sigma) => sigma > rankTolerance).length
    : numericRank(J, rankTolerance);
  const singular = rank < cols
    || !Number.isFinite(conditionNumber)
    || conditionNumber > condThresh
    || sigmaMin <= 1e-10 * Math.max(sigmaMax, 1);
  const message = singular ? 'Kinematic Singularity Reached' : 'Jacobian is well-conditioned.';
  return { rows, cols, rank, sigmaMax, sigmaMin, conditionNumber, singular, message };
}
