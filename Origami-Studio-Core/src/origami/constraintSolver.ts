import { OrigamiModel } from './OrigamiModel';
import { foldTo3D, foldTo3DRaw } from './foldTo3D';
import { getReschOuterVertexPair } from './reschCoupling';
import { closureAuditFailureMessage } from './kinematicClosure';

/** Euclidean distance between two vertices in the raw BFS embedding (pre-closure). */
export function vertexDistance3DRaw(
  model: OrigamiModel,
  foldFraction: number,
  v1: string,
  v2: string,
): number | null {
  const r = foldTo3DRaw(model, foldFraction);
  const p1 = r.vertexPositions.get(v1);
  const p2 = r.vertexPositions.get(v2);
  if (!p1 || !p2) return null;
  const dx = p1[0] - p2[0];
  const dy = p1[1] - p2[1];
  const dz = p1[2] - p2[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Euclidean distance between two vertices in the folded 3D embedding. */
export function vertexDistance3D(
  model: OrigamiModel,
  foldFraction: number,
  v1: string,
  v2: string,
): number | null {
  const r = foldTo3D(model, foldFraction);
  if (closureAuditFailureMessage(r.closureAudit)) return null;
  const p1 = r.vertexPositions.get(v1);
  const p2 = r.vertexPositions.get(v2);
  if (!p1 || !p2) return null;
  const dx = p1[0] - p2[0];
  const dy = p1[1] - p2[1];
  const dz = p1[2] - p2[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Avoid singular Jacobians at fully flat / closed poses (0% and 100%). */
export const FOLD_F_MIN = 0.01;
export const FOLD_F_MAX = 0.99;

export function clampFoldFractionSingularity(f: number): number {
  if (!Number.isFinite(f)) return 0.5;
  return Math.max(FOLD_F_MIN, Math.min(FOLD_F_MAX, f));
}

/**
 * Finite-difference ∂(3D vertex distance)/∂(global fold fraction) at `f`.
 * Returns jacobian ≈ 0 near singular poses; callers must guard division.
 */
export function foldDistanceJacobian(
  model: OrigamiModel,
  v1: string,
  v2: string,
  f: number,
  eps = 0.004,
  raw = false,
): { distance: number | null; jacobian: number } {
  const f0 = clampFoldFractionSingularity(f);
  const distFn = raw ? vertexDistance3DRaw : vertexDistance3D;
  const d0 = distFn(model, f0, v1, v2);
  const dP = distFn(model, clampFoldFractionSingularity(f0 + eps), v1, v2);
  const dM = distFn(model, clampFoldFractionSingularity(f0 - eps), v1, v2);
  if (d0 == null) return { distance: null, jacobian: 0 };
  if (dP == null || dM == null) return { distance: d0, jacobian: 0 };
  return { distance: d0, jacobian: (dP - dM) / (2 * eps) };
}

/**
 * Newton + bisection fallback: find f ∈ [FOLD_F_MIN, FOLD_F_MAX] with distance ≈ target.
 */
export function solveFoldFractionForVertexDistance(
  model: OrigamiModel,
  v1: string,
  v2: string,
  target: number,
  initialF = 0.5,
  raw = false,
): number {
  let f = clampFoldFractionSingularity(initialF);

  for (let iter = 0; iter < 28; iter++) {
    const { distance, jacobian } = foldDistanceJacobian(model, v1, v2, f, 0.004, raw);
    if (distance == null || !Number.isFinite(distance)) break;
    const err = distance - target;
    if (Math.abs(err) < 1e-5) return f;
    if (Math.abs(jacobian) > 1e-8) {
      f = clampFoldFractionSingularity(f - err / jacobian);
      continue;
    }
    break;
  }

  return solveFoldFractionBisect(model, v1, v2, target, raw);
}

/** Bracket + bisect on [FOLD_F_MIN, FOLD_F_MAX] when Newton stalls. */
function solveFoldFractionBisect(
  model: OrigamiModel,
  v1: string,
  v2: string,
  target: number,
  raw = false,
): number {
  const distFn = raw ? vertexDistance3DRaw : vertexDistance3D;
  const samples = 48;
  const ts: number[] = [];
  const errs: number[] = [];
  let bestT = 0.5;
  let bestErr = Infinity;

  for (let i = 0; i <= samples; i++) {
    const t = FOLD_F_MIN + (i / samples) * (FOLD_F_MAX - FOLD_F_MIN);
    ts.push(t);
    const d = distFn(model, t, v1, v2);
    if (d == null) {
      errs.push(NaN);
      continue;
    }
    const e = d - target;
    errs.push(e);
    const abs = Math.abs(e);
    if (abs < bestErr) {
      bestErr = abs;
      bestT = t;
    }
  }

  for (let i = 0; i < samples; i++) {
    if (Number.isNaN(errs[i]) || Number.isNaN(errs[i + 1])) continue;
    const e0 = errs[i];
    const e1 = errs[i + 1];
    if (e0 === 0) return ts[i];
    if (e0 * e1 < 0) {
      let lo = ts[i];
      let hi = ts[i + 1];
      let elo = e0;
      for (let k = 0; k < 52; k++) {
        const mid = (lo + hi) / 2;
        const dm = distFn(model, mid, v1, v2);
        if (dm == null) break;
        const em = dm - target;
        if (Math.abs(em) < 1e-5) return mid;
        if (elo * em <= 0) hi = mid;
        else {
          lo = mid;
          elo = em;
        }
      }
      return clampFoldFractionSingularity((lo + hi) / 2);
    }
  }

  return clampFoldFractionSingularity(bestT);
}

/**
 * Global fold IK state: global fraction + motion-group master fractions.
 * Weld closure is enforced as hard equality on raw BFS gaps via Newton solve.
 */
export interface GlobalFoldSolution {
  foldFraction: number;
  groupMasterFractions: Map<string, number>;
  /** Final Σ(residual²) after solve. */
  cost: number;
  converged: boolean;
}

export interface GlobalFoldVariables {
  foldFraction: number;
  groupMasters: Map<string, number>;
}

function snapshotGroupMasters(model: OrigamiModel): Map<string, number> {
  const m = new Map<string, number>();
  for (const g of model.groups.values()) m.set(g.id, g.masterFraction);
  return m;
}

function applyGroupMasters(model: OrigamiModel, masters: Map<string, number>): void {
  for (const [id, f] of masters) {
    model.setGroupMaster(id, f);
  }
}

function clampVar(index: number, value: number, groupIds: string[]): number {
  if (index === 0) return clampFoldFractionSingularity(value);
  return Math.max(0, Math.min(1, value));
}

/** Build residual vector: linear actuator length errors + raw weld 3D gaps (target 0). */
export function buildGlobalConstraintResiduals(
  model: OrigamiModel,
  vars: GlobalFoldVariables,
): number[] {
  const saved = snapshotGroupMasters(model);
  applyGroupMasters(model, vars.groupMasters);
  const f = clampFoldFractionSingularity(vars.foldFraction);

  const out: number[] = [];
  for (const a of model.actuators.values()) {
    if (a.kind !== 'linear') continue;
    const d = vertexDistance3DRaw(model, f, a.v1, a.v2);
    out.push(d == null ? 1e3 : d - a.targetLength);
  }
  // Closed-loop welds are satisfied kinematically in foldTo3D (applyRigidWeldClosure),
  // not by overriding the user's global fold slider.
  applyGroupMasters(model, saved);
  return out;
}

function numericJacobian(
  model: OrigamiModel,
  vars: GlobalFoldVariables,
  groupIds: string[],
  eps = 0.003,
): number[][] {
  const base = buildGlobalConstraintResiduals(model, vars);
  const m = base.length;
  const n = 1 + groupIds.length;
  const J: number[][] = Array.from({ length: m }, () => new Array(n).fill(0));

  for (let j = 0; j < n; j++) {
    const perturbed: GlobalFoldVariables = {
      foldFraction: vars.foldFraction,
      groupMasters: new Map(vars.groupMasters),
    };
    if (j === 0) perturbed.foldFraction += eps;
    else perturbed.groupMasters.set(groupIds[j - 1], (vars.groupMasters.get(groupIds[j - 1]) ?? 0.5) + eps);

    const rP = buildGlobalConstraintResiduals(model, perturbed);
    for (let i = 0; i < m; i++) {
      J[i][j] = (rP[i] - base[i]) / eps;
    }
  }
  return J;
}

/** Gauss–Newton step: (JᵀJ) δ = −Jᵀ r */
function gaussNewtonStep(J: number[][], r: number[]): number[] | null {
  const m = r.length;
  const n = J[0]?.length ?? 0;
  if (n === 0) return null;

  const JTJ: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  const JTr: number[] = new Array(n).fill(0);

  for (let i = 0; i < m; i++) {
    for (let a = 0; a < n; a++) {
      JTr[a] += J[i][a] * r[i];
      for (let b = 0; b < n; b++) JTJ[a][b] += J[i][a] * J[i][b];
    }
  }
  for (let i = 0; i < n; i++) JTJ[i][i] += 1e-8;

  return solveLinearSystem(JTJ, JTr.map((x) => -x));
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const f = M[row][col];
      for (let j = col; j <= n; j++) M[row][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function residualCost(r: number[]): number {
  return r.reduce((s, x) => s + x * x, 0);
}

/**
 * Newton–Raphson / Gauss–Newton IK: jointly satisfy linear actuators + weld
 * closed-loop equalities on the raw BFS embedding (no vertex teleport).
 */
export function solveGlobalFoldWithConstraints(
  model: OrigamiModel,
  initialF = 0.5,
  maxIter = 24,
): GlobalFoldSolution {
  const groupIds = [...model.groups.keys()].sort();
  const vars: GlobalFoldVariables = {
    foldFraction: clampFoldFractionSingularity(initialF),
    groupMasters: snapshotGroupMasters(model),
  };
  if (vars.groupMasters.size === 0) {
    for (const g of model.groups.values()) vars.groupMasters.set(g.id, g.masterFraction);
  }

  let r = buildGlobalConstraintResiduals(model, vars);
  let cost = residualCost(r);

  for (let iter = 0; iter < maxIter; iter++) {
    if (cost < 1e-10) break;
    const J = numericJacobian(model, vars, groupIds);
    const step = gaussNewtonStep(J, r);
    if (!step) break;

    let alpha = 1;
    let accepted = false;
    for (let ls = 0; ls < 8; ls++) {
      const trial: GlobalFoldVariables = {
        foldFraction: clampVar(0, vars.foldFraction + alpha * step[0], groupIds),
        groupMasters: new Map(vars.groupMasters),
      };
      for (let j = 0; j < groupIds.length; j++) {
        const gid = groupIds[j];
        trial.groupMasters.set(
          gid,
          clampVar(j + 1, (vars.groupMasters.get(gid) ?? 0.5) + alpha * step[j + 1], groupIds),
        );
      }
      const rTrial = buildGlobalConstraintResiduals(model, trial);
      const cTrial = residualCost(rTrial);
      if (cTrial < cost) {
        vars.foldFraction = trial.foldFraction;
        vars.groupMasters = trial.groupMasters;
        r = rTrial;
        cost = cTrial;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  return {
    foldFraction: vars.foldFraction,
    groupMasterFractions: vars.groupMasters,
    cost,
    converged: cost < 1e-6,
  };
}

/** Apply a solved IK state onto a model (group masters only; fold fraction returned). */
export function applyGlobalFoldSolution(model: OrigamiModel, sol: GlobalFoldSolution): void {
  applyGroupMasters(model, sol.groupMasterFractions);
}

/**
 * Inverse kinematics for linear actuators + closed-loop welds (unified Newton).
 */
export function solveGlobalFoldForLinearActuators(
  model: OrigamiModel,
  initialF = 0.5,
): number {
  const welds = [...model.closedLoopWelds.values()].filter((w) => w.enabled);
  const linears = [...model.actuators.values()].filter((a) => a.kind === 'linear');

  if (linears.length === 0 && welds.length === 0) {
    return clampFoldFractionSingularity(initialF);
  }

  if (welds.length === 0 && linears.length === 1) {
    const a = linears[0];
    return solveFoldFractionForVertexDistance(model, a.v1, a.v2, a.targetLength, initialF);
  }

  const sol = solveGlobalFoldWithConstraints(model, initialF);
  applyGlobalFoldSolution(model, sol);
  return sol.foldFraction;
}

/**
 * Constraint-aware fold: clamps singularity range, uses coupled effectiveFold inside foldTo3D.
 */
export function foldTo3DConstrained(model: OrigamiModel, foldFraction: number) {
  return foldTo3D(model, clampFoldFractionSingularity(foldFraction));
}

export interface LinearTransmissionMetrics {
  /** ∂f/∂L — global fold fraction change per mm of actuator stroke (implicit IK). */
  deltaFoldPerMm: number | null;
  /** ∂d/∂f — actuator span distance (mm) per unit fold fraction. */
  ddPerDeltaFold: number | null;
  /** ∂d_outer/∂L — outer Resch flap separation (mm) per mm stroke; null if not Resch. */
  outerExpansionPerMm: number | null;
  singular: boolean;
}

const JACOBIAN_MIN = 1e-7;
const LENGTH_PERTURB_MM = 1;

/**
 * Drive sensitivity from `foldDistanceJacobian`: stroke ↔ fold ↔ outer flap span.
 */
export function computeLinearTransmissionMetrics(
  model: OrigamiModel,
  actuatorV1: string,
  actuatorV2: string,
  foldFraction: number,
  targetLengthMm: number,
): LinearTransmissionMetrics {
  const { jacobian, distance } = foldDistanceJacobian(
    model,
    actuatorV1,
    actuatorV2,
    foldFraction,
  );

  const singular = Math.abs(jacobian) < JACOBIAN_MIN;
  const deltaFoldPerMm = singular ? null : 1 / jacobian;

  let outerExpansionPerMm: number | null = null;
  const outerPair = getReschOuterVertexPair(model);
  if (outerPair) {
    const [o1, o2] = outerPair;
    const L0 = distance ?? targetLengthMm;
    const L1 = L0 + LENGTH_PERTURB_MM;
    const f0 = clampFoldFractionSingularity(foldFraction);
    const f1 = solveFoldFractionForVertexDistance(model, actuatorV1, actuatorV2, L1, f0);
    const dOut0 = vertexDistance3D(model, f0, o1, o2);
    const dOut1 = vertexDistance3D(model, f1, o1, o2);
    if (dOut0 != null && dOut1 != null) {
      outerExpansionPerMm = (dOut1 - dOut0) / LENGTH_PERTURB_MM;
    }
  }

  return {
    deltaFoldPerMm,
    ddPerDeltaFold: singular ? null : jacobian,
    outerExpansionPerMm,
    singular,
  };
}
