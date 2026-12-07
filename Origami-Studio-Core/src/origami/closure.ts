import { OrigamiModel } from './OrigamiModel';
import type { ClosedLoopWeld } from './types';
import {
  clampFoldFractionSingularity,
  foldDistanceJacobian,
  solveFoldFractionForVertexDistance,
  vertexDistance3D,
} from './constraintSolver';
import { foldTo3DCore } from './foldTo3D';
import { mergeVerticesSafely } from './topologyTxn';

const TOL = 1e-3;

function weldFoldFraction(
  model: OrigamiModel,
  w: { targetFoldFraction: number | null },
  globalF: number,
): number {
  return clampFoldFractionSingularity(w.targetFoldFraction ?? globalF);
}

/**
 * Fold-time identification at per-pair target fold (or global).
 */
export function applyFoldIdentifications(
  vertexPositions: Map<string, [number, number, number]>,
  model: OrigamiModel,
  globalFoldFraction: number,
  baseResult?: { vertexPositions: Map<string, [number, number, number]> },
): void {
  for (const w of model.closedLoopWelds.values()) {
    if (!w.enabled) continue;
    const f = weldFoldFraction(model, w, globalFoldFraction);
    let partial: Map<string, [number, number, number]>;
    if (baseResult && Math.abs(f - globalFoldFraction) < 1e-9) {
      partial = baseResult.vertexPositions;
    } else {
      partial = foldTo3DCore(model, f).vertexPositions;
    }
    const master = partial.get(w.v1);
    if (!master) continue;
    vertexPositions.set(w.v2, [master[0], master[1], master[2]]);
  }
}

export function applyFoldIdentificationsToCreases(
  creaseEndpoints: Map<string, { p1: [number, number, number]; p2: [number, number, number] }>,
  model: OrigamiModel,
  vertexPositions: Map<string, [number, number, number]>,
): void {
  for (const c of model.creases.values()) {
    const ep = creaseEndpoints.get(c.id);
    if (!ep) continue;
    const p1 = vertexPositions.get(c.v1);
    const p2 = vertexPositions.get(c.v2);
    if (p1) ep.p1 = p1;
    if (p2) ep.p2 = p2;
  }
}

export function addFoldCoincidence(
  model: OrigamiModel,
  v1Id: string,
  v2Id: string,
  targetFoldFraction: number | null = null,
): boolean {
  if (v1Id === v2Id) return false;
  if (!model.vertices.has(v1Id) || !model.vertices.has(v2Id)) return false;
  for (const w of model.closedLoopWelds.values()) {
    if (
      (w.v1 === v1Id && w.v2 === v2Id) ||
      (w.v1 === v2Id && w.v2 === v1Id)
    ) {
      return true;
    }
  }
  model.addClosedLoopWeld(v1Id, v2Id, targetFoldFraction);
  return true;
}

/** Welds whose closure fold has been reached (belt pairs stay open until then). */
export function weldsActiveAtFold(
  model: OrigamiModel,
  foldFraction: number,
): ClosedLoopWeld[] {
  const f = clampFoldFractionSingularity(foldFraction);
  const out: ClosedLoopWeld[] = [];
  for (const w of model.closedLoopWelds.values()) {
    if (!w.enabled) continue;
    const tf = w.targetFoldFraction;
    if (tf == null) {
      if (f >= 0.85) out.push(w);
      continue;
    }
    if (f >= tf - 0.03) out.push(w);
  }
  return out;
}

export function removeFoldCoincidence(model: OrigamiModel, weldId: string): void {
  model.removeClosedLoopWeld(weldId);
}

/** Newton solve: fold % where this pair has ~zero 3D gap. */
export function solveClosureTargetFold(
  model: OrigamiModel,
  weldId: string,
  initialF = 0.5,
): number | null {
  const w = model.closedLoopWelds.get(weldId);
  if (!w) return null;
  const f = solveFoldFractionForVertexDistance(model, w.v1, w.v2, 0, initialF, true);
  model.setClosedLoopTargetFold(weldId, f);
  return f;
}

export function solveAllClosureTargetFolds(
  model: OrigamiModel,
  initialF = 0.5,
): void {
  for (const w of model.closedLoopWelds.values()) {
    if (!w.enabled) continue;
    solveClosureTargetFold(model, w.id, initialF);
  }
}

export interface ClosureStatus {
  id: string;
  v1: string;
  v2: string;
  flatDistance: number;
  foldedDistance: number | null;
  targetFoldFraction: number | null;
  enabled: boolean;
}

export function listClosureStatuses(
  model: OrigamiModel,
  globalFoldFraction: number,
): ClosureStatus[] {
  const out: ClosureStatus[] = [];
  for (const w of model.closedLoopWelds.values()) {
    const p1 = model.getVertex(w.v1);
    const p2 = model.getVertex(w.v2);
    const flat =
      p1 && p2 ? Math.hypot(p2.x - p1.x, p2.y - p1.y) : 0;
    const f = weldFoldFraction(model, w, globalFoldFraction);
    const folded = vertexDistance3D(model, f, w.v1, w.v2);
    out.push({
      id: w.id,
      v1: w.v1,
      v2: w.v2,
      flatDistance: flat,
      foldedDistance: folded,
      targetFoldFraction: w.targetFoldFraction,
      enabled: w.enabled,
    });
  }
  return out;
}

export function closureSensitivity(
  model: OrigamiModel,
  weldId: string,
  globalF: number,
): { distance: number | null; jacobian: number } {
  const w = model.closedLoopWelds.get(weldId);
  if (!w) return { distance: null, jacobian: 0 };
  const f = weldFoldFraction(model, w, globalF);
  return foldDistanceJacobian(model, w.v1, w.v2, f, 0.004, true);
}

export function tryClosureSnapOnDrop(
  model: OrigamiModel,
  movedVertexId: string,
  snapRadius: number,
): 'fold' | 'merge' | false {
  const moved = model.getVertex(movedVertexId);
  if (!moved) return false;

  let best: { id: string; d: number } | null = null;
  for (const anchorId of model.weldAnchorVertexIds()) {
    if (anchorId === movedVertexId) continue;
    const a = model.getVertex(anchorId);
    if (!a) continue;
    const d = Math.hypot(a.x - moved.x, a.y - moved.y);
    if (d <= snapRadius && (!best || d < best.d)) best = { id: anchorId, d };
  }

  if (!best) {
    for (const w of model.closedLoopWelds.values()) {
      for (const tid of [w.v1, w.v2]) {
        if (tid === movedVertexId) continue;
        const t = model.getVertex(tid);
        if (!t) continue;
        const d = Math.hypot(t.x - moved.x, t.y - moved.y);
        if (d <= snapRadius && (!best || d < best.d)) best = { id: tid, d };
      }
    }
  }

  if (!best) return false;

  if (best.d < TOL * 2) {
    const txn = mergeVerticesSafely(model, best.id, movedVertexId);
    if (!txn.ok) return false;
    return 'merge';
  }

  addFoldCoincidence(model, best.id, movedVertexId);
  return 'fold';
}

export function closestWeldAnchorPair(
  model: OrigamiModel,
  weldIdsA: string[],
  weldIdsB: string[],
): [string, string] {
  let bestA = weldIdsA[0];
  let bestB = weldIdsB[0];
  let bestD = Infinity;
  for (const a of weldIdsA) {
    const pa = model.getVertex(a);
    if (!pa) continue;
    for (const b of weldIdsB) {
      const pb = model.getVertex(b);
      if (!pb) continue;
      const d = Math.hypot(pa.x - pb.x, pa.y - pb.y);
      if (d < bestD) {
        bestD = d;
        bestA = a;
        bestB = b;
      }
    }
  }
  return [bestA, bestB];
}
