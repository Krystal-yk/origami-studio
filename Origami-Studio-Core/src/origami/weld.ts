import { OrigamiModel } from './OrigamiModel';

export { buildTwoUnitDualConstraints as twoUnitDualKinematicConstraints } from './connectionTable';

const TOL = 1e-3;

/**
 * Merge two vertices into one (v1 survives). Rebinds all incident creases and
 * actuators; removes closed-loop welds involving v2.
 */
export function weldVertices(
  model: OrigamiModel,
  v1Id: string,
  v2Id: string,
  tol = TOL,
): string | null {
  if (v1Id === v2Id) return v1Id;
  const v1 = model.getVertex(v1Id);
  const v2 = model.getVertex(v2Id);
  if (!v1 || !v2) return null;

  const mx = (v1.x + v2.x) / 2;
  const my = (v1.y + v2.y) / 2;
  model.setVertexPosition(v1Id, mx, my);

  for (const c of Array.from(model.creases.values())) {
    if (c.v1 === v2Id) c.v1 = v1Id;
    if (c.v2 === v2Id) c.v2 = v1Id;
    if (c.v1 === c.v2) model.removeCrease(c.id);
  }

  for (const f of model.faces.values()) {
    f.vertexIds = f.vertexIds.map((id) => (id === v2Id ? v1Id : id));
  }
  for (const L of model.layers.values()) {
    L.vertexIds = L.vertexIds.map((id) => (id === v2Id ? v1Id : id));
  }
  for (const k of model.constraints.values()) {
    k.refs = k.refs.map((id) => (id === v2Id ? v1Id : id));
  }

  for (const a of Array.from(model.actuators.values())) {
    if (a.kind === 'linear') {
      if (a.v1 === v2Id) a.v1 = v1Id;
      if (a.v2 === v2Id) a.v2 = v1Id;
    }
  }

  for (const w of Array.from(model.closedLoopWelds.values())) {
    if (w.v1 === v2Id || w.v2 === v2Id) model.removeClosedLoopWeld(w.id);
  }

  model.removeVertex(v2Id);
  model.mergeWeldAnchors(v1Id, v2Id);

  const d = Math.hypot(v1.x - v2.x, v1.y - v2.y);
  if (d > tol) model.setVertexPosition(v1Id, mx, my);

  return v1Id;
}

/** Snap weld when dragging a vertex within `snapRadius` of another anchor. */
export function tryAutoWeldOnDrop(
  model: OrigamiModel,
  movedVertexId: string,
  snapRadius: number,
): boolean {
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

  if (!best) return false;
  weldVertices(model, best.id, movedVertexId, snapRadius);
  return true;
}
