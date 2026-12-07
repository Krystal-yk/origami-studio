/**
 * Residuals and status for the existing 2D UserConstraint set.
 *
 * Reuses `realizeConstraints` — does not introduce a second solver, and does
 * not touch rigid-assembly / Liang 2023 loop constraints. Failures never
 * delete constraints.
 */

import type { OrigamiModel } from './OrigamiModel';
import type { UserConstraint } from './types';
import { realizeConstraints } from './constraintEntities';

export type GeometricConstraintStatus =
  | 'ok'
  | 'failed'
  | 'conflict'
  | 'underconstrained';

export interface ConstraintResidual {
  id: string;
  kind: UserConstraint['kind'];
  residual: number;
  message: string;
}

export interface GeometricConstraintReport {
  residuals: ConstraintResidual[];
  maxResidual: number;
  status: GeometricConstraintStatus;
  message: string;
  /** Constraints still present after evaluation. */
  constraintCount: number;
}

const PASS_TOL = 1e-4;

function creaseLen(model: OrigamiModel, id: string): number | null {
  const c = model.getCrease(id);
  if (!c) return null;
  const a = model.getVertex(c.v1);
  const b = model.getVertex(c.v2);
  if (!a || !b) return null;
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function constraintResidual(
  model: OrigamiModel,
  c: UserConstraint,
): ConstraintResidual {
  const fail = (message: string, residual = Infinity): ConstraintResidual => ({
    id: c.id,
    kind: c.kind,
    residual,
    message,
  });

  if (c.kind === 'coincident2d') {
    const a = model.getVertex(c.refs[0]);
    const b = model.getVertex(c.refs[1]);
    if (!a || !b) return fail('Missing coincident vertices.');
    const r = Math.hypot(a.x - b.x, a.y - b.y);
    return { id: c.id, kind: c.kind, residual: r, message: `point gap ${r}` };
  }

  if (c.kind === 'distance2d') {
    const a = model.getVertex(c.refs[0]);
    const b = model.getVertex(c.refs[1]);
    if (!a || !b || c.value == null) return fail('Distance constraint is incomplete.');
    const r = Math.abs(Math.hypot(a.x - b.x, a.y - b.y) - c.value);
    return { id: c.id, kind: c.kind, residual: r, message: `|len − target| = ${r}` };
  }

  if (c.kind === 'equalLength2d') {
    const la = creaseLen(model, c.refs[0]);
    const lb = creaseLen(model, c.refs[1]);
    if (la == null || lb == null) return fail('Equal-length creases are missing.');
    const r = Math.abs(la - lb);
    return { id: c.id, kind: c.kind, residual: r, message: `|L_a − L_b| = ${r}` };
  }

  if (c.kind === 'parallel2d') {
    const ca = model.getCrease(c.refs[0]);
    const cb = model.getCrease(c.refs[1]);
    if (!ca || !cb) return fail('Parallel creases are missing.');
    const a1 = model.getVertex(ca.v1);
    const a2 = model.getVertex(ca.v2);
    const b1 = model.getVertex(cb.v1);
    const b2 = model.getVertex(cb.v2);
    if (!a1 || !a2 || !b1 || !b2) return fail('Parallel vertices are missing.');
    const ax = a2.x - a1.x;
    const ay = a2.y - a1.y;
    const bx = b2.x - b1.x;
    const by = b2.y - b1.y;
    const al = Math.hypot(ax, ay);
    const bl = Math.hypot(bx, by);
    if (al < 1e-12 || bl < 1e-12) return fail('Zero-length edge in parallel constraint.');
    const cross = Math.abs(ax * by - ay * bx) / (al * bl);
    return { id: c.id, kind: c.kind, residual: cross, message: `sin ψ = ${cross}` };
  }

  if (c.kind === 'angle2d') {
    const pivot = model.getVertex(c.refs[0]);
    const va = model.getVertex(c.refs[1]);
    const vb = model.getVertex(c.refs[2]);
    if (!pivot || !va || !vb || c.value == null) return fail('Angle constraint is incomplete.');
    const ax = va.x - pivot.x;
    const ay = va.y - pivot.y;
    const bx = vb.x - pivot.x;
    const by = vb.y - pivot.y;
    const current = Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
    const target = (c.value * Math.PI) / 180;
    let d = current - target;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    const r = Math.abs(d);
    return { id: c.id, kind: c.kind, residual: r, message: `|Δθ| = ${r} rad` };
  }

  return {
    id: c.id,
    kind: c.kind,
    residual: 0,
    message: `${c.kind} is not a 2D geometric constraint; skipped.`,
  };
}

function conflictingDistancePairs(model: OrigamiModel): boolean {
  const byPair = new Map<string, number[]>();
  for (const c of model.constraints.values()) {
    if (c.kind !== 'distance2d' || c.value == null || c.refs.length < 2) continue;
    const key = c.refs[0] < c.refs[1]
      ? `${c.refs[0]}|${c.refs[1]}`
      : `${c.refs[1]}|${c.refs[0]}`;
    const list = byPair.get(key) ?? [];
    list.push(c.value);
    byPair.set(key, list);
  }
  for (const values of byPair.values()) {
    const min = Math.min(...values);
    const max = Math.max(...values);
    if (max - min > PASS_TOL) return true;
  }
  return false;
}

export function evaluateGeometricConstraints(
  model: OrigamiModel,
): GeometricConstraintReport {
  const geometric = Array.from(model.constraints.values()).filter((c) =>
    c.kind.endsWith('2d'),
  );
  const residuals = geometric.map((c) => constraintResidual(model, c));
  const maxResidual = residuals.reduce((m, r) => Math.max(m, r.residual), 0);
  const constraintCount = model.constraints.size;

  if (geometric.length === 0) {
    return {
      residuals,
      maxResidual: 0,
      status: 'underconstrained',
      message: 'No 2D geometric constraints; pattern is underconstrained.',
      constraintCount,
    };
  }

  if (conflictingDistancePairs(model)) {
    return {
      residuals,
      maxResidual,
      status: 'conflict',
      message: 'Conflicting distance targets on the same vertex pair. Constraints were not deleted.',
      constraintCount,
    };
  }

  if (!Number.isFinite(maxResidual) || maxResidual > PASS_TOL) {
    return {
      residuals,
      maxResidual,
      status: 'failed',
      message: `Geometric constraints not satisfied (max residual ${maxResidual}). Constraints were not deleted.`,
      constraintCount,
    };
  }

  return {
    residuals,
    maxResidual,
    status: 'ok',
    message: '2D geometric residuals within tolerance.',
    constraintCount,
  };
}

/**
 * Run the existing projection solver, then report residuals.
 * Never removes constraints, even on failure.
 */
/** Gauss–Bonnet spherical defect residual |Ω_measured − 4π χ / 2| = |Ω − 2π χ|. */
export function omegaDefectResidual(
  omegaMeasured: number,
  chi: number,
): number {
  if (!Number.isFinite(omegaMeasured)) return Infinity;
  return Math.abs(omegaMeasured - 2 * Math.PI * chi);
}

export function solveGeometricConstraints(
  model: OrigamiModel,
  iterations = 24,
): GeometricConstraintReport {
  const beforeCount = model.constraints.size;
  realizeConstraints(model, iterations);
  const report = evaluateGeometricConstraints(model);
  if (model.constraints.size !== beforeCount) {
    return {
      ...report,
      status: 'failed',
      message: 'Constraint set changed during solve; this is not allowed.',
    };
  }
  return report;
}
