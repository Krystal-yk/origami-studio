import { OrigamiModel } from './OrigamiModel';
import { creaseLength2D } from './shapes';

export interface CreasePairAngleInfo {
  creaseAId: string;
  creaseBId: string;
  /** Shared or intersection pivot in pattern coordinates. */
  pivotVertexId: string | null;
  pivot: { x: number; y: number };
  lengthA: number;
  lengthB: number;
  /** Interior angle at pivot in degrees (0–180). */
  angleDeg: number;
}

function segIntersect(
  a1: { x: number; y: number },
  a2: { x: number; y: number },
  b1: { x: number; y: number },
  b2: { x: number; y: number },
): { x: number; y: number } | null {
  const dax = a2.x - a1.x;
  const day = a2.y - a1.y;
  const dbx = b2.x - b1.x;
  const dby = b2.y - b1.y;
  const denom = dax * dby - day * dbx;
  if (Math.abs(denom) < 1e-12) return null;
  const t = ((b1.x - a1.x) * dby - (b1.y - a1.y) * dbx) / denom;
  const u = ((b1.x - a1.x) * day - (b1.y - a1.y) * dax) / denom;
  if (t < -1e-6 || t > 1 + 1e-6 || u < -1e-6 || u > 1 + 1e-6) return null;
  return { x: a1.x + t * dax, y: a1.y + t * day };
}

function sharedVertexId(c1: { v1: string; v2: string }, c2: { v1: string; v2: string }): string | null {
  if (c1.v1 === c2.v1 || c1.v1 === c2.v2) return c1.v1;
  if (c1.v2 === c2.v1 || c1.v2 === c2.v2) return c1.v2;
  return null;
}

function angleAtPivot(
  pivot: { x: number; y: number },
  dirA: { x: number; y: number },
  dirB: { x: number; y: number },
): number {
  const la = Math.hypot(dirA.x, dirA.y);
  const lb = Math.hypot(dirB.x, dirB.y);
  if (la < 1e-9 || lb < 1e-9) return 0;
  const dot = (dirA.x * dirB.x + dirA.y * dirB.y) / (la * lb);
  const clamped = Math.max(-1, Math.min(1, dot));
  return (Math.acos(clamped) * 180) / Math.PI;
}

/** Unit direction from pivot along crease toward the other endpoint. */
function outwardDir(
  model: OrigamiModel,
  creaseId: string,
  pivotId: string | null,
  pivotPt: { x: number; y: number },
): { x: number; y: number } | null {
  const c = model.getCrease(creaseId);
  if (!c) return null;
  const p1 = model.getVertex(c.v1);
  const p2 = model.getVertex(c.v2);
  if (!p1 || !p2) return null;
  if (pivotId === c.v1) return { x: p2.x - p1.x, y: p2.y - p1.y };
  if (pivotId === c.v2) return { x: p1.x - p2.x, y: p1.y - p2.y };
  const d1 = Math.hypot(p1.x - pivotPt.x, p1.y - pivotPt.y);
  const d2 = Math.hypot(p2.x - pivotPt.x, p2.y - pivotPt.y);
  const q = d1 >= d2 ? p1 : p2;
  return { x: q.x - pivotPt.x, y: q.y - pivotPt.y };
}

/**
 * Two creases that share a vertex or cross in the plane — angle at the joint.
 */
export function computeCreasePairAngle(
  model: OrigamiModel,
  creaseAId: string,
  creaseBId: string,
): CreasePairAngleInfo | null {
  const cA = model.getCrease(creaseAId);
  const cB = model.getCrease(creaseBId);
  if (!cA || !cB || creaseAId === creaseBId) return null;

  const a1 = model.getVertex(cA.v1);
  const a2 = model.getVertex(cA.v2);
  const b1 = model.getVertex(cB.v1);
  const b2 = model.getVertex(cB.v2);
  if (!a1 || !a2 || !b1 || !b2) return null;

  const lenA = creaseLength2D(model, creaseAId) ?? 0;
  const lenB = creaseLength2D(model, creaseBId) ?? 0;

  const shared = sharedVertexId(cA, cB);
  if (shared) {
    const pivot = model.getVertex(shared)!;
    const dirA = outwardDir(model, creaseAId, shared, pivot)!;
    const dirB = outwardDir(model, creaseBId, shared, pivot)!;
    if (!dirA || !dirB) return null;
    return {
      creaseAId,
      creaseBId,
      pivotVertexId: shared,
      pivot: { x: pivot.x, y: pivot.y },
      lengthA: lenA,
      lengthB: lenB,
      angleDeg: angleAtPivot(pivot, dirA, dirB),
    };
  }

  const hit = segIntersect(a1, a2, b1, b2);
  if (!hit) return null;

  const dirA = { x: a2.x - a1.x, y: a2.y - a1.y };
  const dirB = { x: b2.x - b1.x, y: b2.y - b1.y };
  return {
    creaseAId,
    creaseBId,
    pivotVertexId: null,
    pivot: hit,
    lengthA: lenA,
    lengthB: lenB,
    angleDeg: angleAtPivot(hit, dirA, dirB),
  };
}

export interface VertexAngleLabel {
  creaseAId: string;
  creaseBId: string;
  angleDeg: number;
  /** Bisector direction (math y-up) for label placement. */
  bisector: { x: number; y: number };
}

/** Interior angles at a vertex between each pair of incident creases (CCW order). */
export function computeVertexAngleLabels(
  model: OrigamiModel,
  vertexId: string,
): VertexAngleLabel[] {
  const v = model.getVertex(vertexId);
  if (!v) return [];

  const incident: { creaseId: string; dir: { x: number; y: number }; ang: number }[] = [];
  for (const c of model.creases.values()) {
    if (c.v1 !== vertexId && c.v2 !== vertexId) continue;
    const other = c.v1 === vertexId ? model.getVertex(c.v2) : model.getVertex(c.v1);
    if (!other) continue;
    const dir = { x: other.x - v.x, y: other.y - v.y };
    const ang = Math.atan2(dir.y, dir.x);
    incident.push({ creaseId: c.id, dir, ang });
  }
  if (incident.length < 2) return [];

  incident.sort((a, b) => a.ang - b.ang);
  const out: VertexAngleLabel[] = [];
  for (let i = 0; i < incident.length; i++) {
    const a = incident[i];
    const b = incident[(i + 1) % incident.length];
    const lengthA = Math.hypot(a.dir.x, a.dir.y);
    const lengthB = Math.hypot(b.dir.x, b.dir.y);
    if (lengthA < 1e-9 || lengthB < 1e-9) continue;
    const angleDeg = angleAtPivot(v, a.dir, b.dir);
    const bx = a.dir.x / lengthA + b.dir.x / lengthB;
    const by = a.dir.y / lengthA + b.dir.y / lengthB;
    const bl = Math.hypot(bx, by) || 1;
    out.push({
      creaseAId: a.creaseId,
      creaseBId: b.creaseId,
      angleDeg,
      bisector: { x: bx / bl, y: by / bl },
    });
  }
  return out;
}

function rotatePt(
  p: { x: number; y: number },
  pivot: { x: number; y: number },
  deltaRad: number,
): { x: number; y: number } {
  const dx = p.x - pivot.x;
  const dy = p.y - pivot.y;
  const c = Math.cos(deltaRad);
  const s = Math.sin(deltaRad);
  return { x: pivot.x + dx * c - dy * s, y: pivot.y + dy * c + dx * s };
}

/**
 * Keep crease A fixed; rotate crease B (and its vertices) to `newAngleDeg` at the pivot.
 */
export function applyCreasePairAngle(
  model: OrigamiModel,
  creaseAId: string,
  creaseBId: string,
  newAngleDeg: number,
): boolean {
  const info = computeCreasePairAngle(model, creaseAId, creaseBId);
  if (!info) return false;

  const clamped = Math.max(0.1, Math.min(179.9, newAngleDeg));
  const deltaRad = ((clamped - info.angleDeg) * Math.PI) / 180;
  if (Math.abs(deltaRad) < 1e-9) return true;

  const cB = model.getCrease(creaseBId)!;
  const pivot = info.pivot;

  if (info.pivotVertexId) {
    const moveId = cB.v1 === info.pivotVertexId ? cB.v2 : cB.v1;
    const v = model.getVertex(moveId);
    if (!v) return false;
    const np = rotatePt(v, pivot, deltaRad);
    model.setVertexPosition(moveId, np.x, np.y);
    return true;
  }

  const p1 = model.getVertex(cB.v1)!;
  const p2 = model.getVertex(cB.v2)!;
  const n1 = rotatePt(p1, pivot, deltaRad);
  const n2 = rotatePt(p2, pivot, deltaRad);
  model.setVertexPosition(cB.v1, n1.x, n1.y);
  model.setVertexPosition(cB.v2, n2.x, n2.y);
  return true;
}
