import { OrigamiModel } from './OrigamiModel';
import { CreaseType } from './types';
import { tagAtomicFace } from './faceTopology';
import { rightTriangle306090OnLongLeg } from './triangleSmart';
import { DEFAULT_CORE_GAMMA, triangleCoreFrame } from './reschCoreGamma';
import { assignRimRoles, type UnitRay } from './unitRim';

const TOL = 1e-3;

/**
 * Shape primitives. Each function inserts geometry into the given model and
 * returns the IDs of the vertices it created/used. Edges between vertices are
 * created with `addOrMergeCrease` so that overlapping shapes share borders.
 *
 * Anchor coordinates use math y-up convention.
 */

/** Result of stamping a closed module — isolated vertices, own layer. */
export interface StampResult {
  layerId: string;
  vertexIds: string[];
  creaseIds: string[];
}

function addFreshVertex(model: OrigamiModel, x: number, y: number, layerId: string): string {
  return model.addVertex(x, y, undefined, layerId).id;
}

function addFreshCrease(
  model: OrigamiModel,
  v1: string,
  v2: string,
  type: CreaseType,
  foldAngle: number,
  layerId: string,
): string {
  return model.addCrease(v1, v2, type, foldAngle, undefined, layerId).id;
}

export function addSegment(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  type: CreaseType,
  foldAngle = 0,
  ids?: { v1?: string; v2?: string },
): string[] {
  const v1 = ids?.v1 && model.vertices.has(ids.v1)
    ? model.getVertex(ids.v1)!
    : model.addVertex(p1.x, p1.y);
  const v2 = ids?.v2 && model.vertices.has(ids.v2)
    ? model.getVertex(ids.v2)!
    : model.addVertex(p2.x, p2.y);
  if (v1.id === v2.id) return [v1.id];
  model.addOrMergeCrease(v1.id, v2.id, type, foldAngle);
  return [v1.id, v2.id];
}

/** Add a closed polygon from a list of points. Edges use `borderType`. */
function addClosedPolygon(
  model: OrigamiModel,
  points: { x: number; y: number }[],
  borderType: CreaseType,
  foldAngle = 0,
  layerId?: string,
  atomicKind?: 'triangle' | 'quad' | 'hex',
  shareIds?: Array<string | undefined>,
): string[] {
  const stampId = layerId ?? `stamp-${model.layers.size}`;
  const ids: string[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const explicit = shareIds?.[i];
    const named = explicit && model.vertices.has(explicit)
      ? model.getVertex(explicit)
      : null;
    const existing = named ?? model.findVertexAt(p.x, p.y, TOL);
    const v = existing ?? model.addVertex(p.x, p.y, undefined, layerId);
    const shared = !!existing;
    if (named && existing && named.id !== existing.id) {
      model.linkEquivalent(named.id, existing.id);
    }
    model.recordStampVertex(stampId, i, v.id, shared);
    if (layerId && existing) {
      const layer = model.layers.get(layerId);
      if (layer && !layer.vertexIds.includes(existing.id)) layer.vertexIds.push(existing.id);
      if (!existing.layerId) existing.layerId = layerId;
    }
    ids.push(v.id);
  }
  const creaseIds: string[] = [];
  for (let i = 0; i < ids.length; i++) {
    const a = ids[i];
    const b = ids[(i + 1) % ids.length];
    if (a !== b) {
      const c = model.addOrMergeCrease(a, b, borderType, foldAngle);
      if (layerId && !c.layerId) c.layerId = layerId;
      creaseIds.push(c.id);
    }
  }
  if (layerId && atomicKind && ids.length >= 3) {
    tagAtomicFace(model, ids, layerId, atomicKind);
  }
  return ids;
}

/**
 * Equilateral triangle from one edge. Apex is on the LEFT of the directed
 * edge p1→p2 (CCW orientation in math coords).
 */
export function addEquilateralTriangle(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  type: CreaseType,
): string[] {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  // Rotate the edge by +60° around p1 to get the apex
  const cos = Math.cos(Math.PI / 3);
  const sin = Math.sin(Math.PI / 3);
  const apex = {
    x: p1.x + dx * cos - dy * sin,
    y: p1.y + dx * sin + dy * cos,
  };
  return addClosedPolygon(model, [p1, p2, apex], type);
}

/**
 * Isoceles triangle: base edge p1→p2, apex height = base length × ratio,
 * placed on the left of the edge.
 */
export function addIsocelesTriangle(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  type: CreaseType,
  heightRatio = 1,
): string[] {
  const mx = (p1.x + p2.x) / 2;
  const my = (p1.y + p2.y) / 2;
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy);
  if (len < TOL) return [];
  // Perpendicular pointing left
  const nx = -dy / len;
  const ny = dx / len;
  const h = len * heightRatio;
  const apex = { x: mx + nx * h, y: my + ny * h };
  return addClosedPolygon(model, [p1, p2, apex], type);
}

/**
 * 30°-60°-90° whose **long right-angle leg** is p1→p2 (matches the RTT flap).
 * 90° at p1. Pass the net centroid as `awayFrom` so the flap sits outside.
 */
export function addRightTriangle(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  type: CreaseType,
  foldAngle = 0,
  awayFrom?: { x: number; y: number } | null,
): string[] {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  if (Math.hypot(dx, dy) < TOL) return [];
  const pts = rightTriangle306090OnLongLeg(p1, p2, awayFrom);
  return addClosedPolygon(model, pts, type, foldAngle);
}

/** Axis-aligned rectangle from opposite corners. */
export function addRectangle(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  type: CreaseType,
  foldAngle = 0,
): string[] {
  const xMin = Math.min(p1.x, p2.x);
  const xMax = Math.max(p1.x, p2.x);
  const yMin = Math.min(p1.y, p2.y);
  const yMax = Math.max(p1.y, p2.y);
  if (xMax - xMin < TOL || yMax - yMin < TOL) return [];
  return addClosedPolygon(
    model,
    [
      { x: xMin, y: yMin },
      { x: xMax, y: yMin },
      { x: xMax, y: yMax },
      { x: xMin, y: yMax },
    ],
    type,
    foldAngle,
  );
}

/** Axis-aligned square from center and half-side point. */
export function addSquare(
  model: OrigamiModel,
  center: { x: number; y: number },
  cornerHint: { x: number; y: number },
  type: CreaseType,
  foldAngle = 0,
): string[] {
  const r = Math.max(Math.abs(cornerHint.x - center.x), Math.abs(cornerHint.y - center.y));
  if (r < TOL) return [];
  return addRectangle(
    model,
    { x: center.x - r, y: center.y - r },
    { x: center.x + r, y: center.y + r },
    type,
    foldAngle,
  );
}

/**
 * Parallelogram from three corners (the 4th is computed). Order: p1→p2 is one
 * side, p2→p3 is the adjacent side; p4 = p1 + (p3 - p2).
 */
export function addParallelogram(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  p3: { x: number; y: number },
  type: CreaseType,
): string[] {
  const p4 = { x: p1.x + (p3.x - p2.x), y: p1.y + (p3.y - p2.y) };
  return addClosedPolygon(model, [p1, p2, p3, p4], type);
}

/** Rhombus from center and one tip; the other tips are 90° rotations. */
export function addRhombus(
  model: OrigamiModel,
  center: { x: number; y: number },
  tip: { x: number; y: number },
  type: CreaseType,
): string[] {
  const dx = tip.x - center.x;
  const dy = tip.y - center.y;
  const tip2 = { x: center.x - dy, y: center.y + dx };
  const tip3 = { x: center.x - dx, y: center.y - dy };
  const tip4 = { x: center.x + dy, y: center.y - dx };
  return addClosedPolygon(model, [tip, tip2, tip3, tip4], type);
}

/** Regular n-gon. First vertex is at `vertex`, others rotated around `center`. */
export function addRegularPolygon(
  model: OrigamiModel,
  center: { x: number; y: number },
  vertex: { x: number; y: number },
  sides: number,
  type: CreaseType,
): string[] {
  const n = Math.max(3, Math.floor(sides));
  const r = Math.hypot(vertex.x - center.x, vertex.y - center.y);
  if (r < TOL) return [];
  const baseAngle = Math.atan2(vertex.y - center.y, vertex.x - center.x);
  const points: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i++) {
    const a = baseAngle + (i * 2 * Math.PI) / n;
    points.push({ x: center.x + r * Math.cos(a), y: center.y + r * Math.sin(a) });
  }
  const atomicKind =
    n === 3 ? 'triangle' as const :
    n === 4 ? 'quad' as const :
    n === 6 ? 'hex' as const :
    undefined;
  if (atomicKind) {
    const layer = model.addLayer(`${atomicKind} ${model.layers.size + 1}`, [], []);
    const ids = addClosedPolygon(model, points, type, 0, layer.id, atomicKind);
    layer.atomicShell = { vertexIds: [...ids], kind: atomicKind };
    return ids;
  }
  return addClosedPolygon(model, points, type);
}

/** Circle approximated as a 32-gon. */
export function addCircle(
  model: OrigamiModel,
  center: { x: number; y: number },
  edgePoint: { x: number; y: number },
  type: CreaseType,
  segments = 32,
): string[] {
  return addRegularPolygon(model, center, edgePoint, segments, type);
}

/**
 * Sector from center, start point on the rim, end point on the rim. The arc
 * is approximated with `segments` segments. The two radii are also added.
 */
export function addSector(
  model: OrigamiModel,
  center: { x: number; y: number },
  start: { x: number; y: number },
  end: { x: number; y: number },
  type: CreaseType,
  segments = 16,
): string[] {
  const r = Math.hypot(start.x - center.x, start.y - center.y);
  if (r < TOL) return [];
  const a0 = Math.atan2(start.y - center.y, start.x - center.x);
  let a1 = Math.atan2(end.y - center.y, end.x - center.x);
  // Always go CCW from a0 to a1
  let delta = a1 - a0;
  while (delta <= 0) delta += 2 * Math.PI;
  const points: { x: number; y: number }[] = [center];
  for (let i = 0; i <= segments; i++) {
    const a = a0 + (delta * i) / segments;
    points.push({ x: center.x + r * Math.cos(a), y: center.y + r * Math.sin(a) });
  }
  return addClosedPolygon(model, points, type);
}

/** Annulus (ring) from center, inner-rim point, outer-rim point. */
export function addAnnulus(
  model: OrigamiModel,
  center: { x: number; y: number },
  inner: { x: number; y: number },
  outer: { x: number; y: number },
  type: CreaseType,
  segments = 32,
): string[] {
  const ri = Math.hypot(inner.x - center.x, inner.y - center.y);
  const ro = Math.hypot(outer.x - center.x, outer.y - center.y);
  if (ri < TOL || ro < TOL || Math.abs(ro - ri) < TOL) return [];
  const rInner = Math.min(ri, ro);
  const rOuter = Math.max(ri, ro);
  const ids: string[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i * 2 * Math.PI) / segments;
    const v = model.findOrAddVertex(
      center.x + rOuter * Math.cos(a),
      center.y + rOuter * Math.sin(a),
      TOL,
    );
    ids.push(v.id);
  }
  for (let i = 0; i < segments; i++) {
    model.addOrMergeCrease(ids[i], ids[(i + 1) % segments], type);
  }
  const innerIds: string[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i * 2 * Math.PI) / segments;
    const v = model.findOrAddVertex(
      center.x + rInner * Math.cos(a),
      center.y + rInner * Math.sin(a),
      TOL,
    );
    innerIds.push(v.id);
  }
  for (let i = 0; i < segments; i++) {
    model.addOrMergeCrease(innerIds[i], innerIds[(i + 1) % segments], type);
  }
  return [...ids, ...innerIds];
}

function outwardUnit(
  p: { x: number; y: number },
  q: { x: number; y: number },
  centroid: { x: number; y: number },
): { x: number; y: number } {
  const dx = q.x - p.x;
  const dy = q.y - p.y;
  const len = Math.hypot(dx, dy) || 1;
  let nx = dy / len;
  let ny = -dx / len;
  const mx = (p.x + q.x) / 2;
  const my = (p.y + q.y) / 2;
  if ((mx - centroid.x) * nx + (my - centroid.y) * ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  return { x: nx, y: ny };
}

/**
 * The authored unit: one equilateral core, each mountain joined to the
 * **long leg** of a 30°-60°-90° triangle (sides 1 : √3 : 2).
 * γ = 1 (default) keeps the classical 4-triangle net. γ ≠ 1 opens a
 * hexagonal core so Q can move while mountain length m stays locked.
 */
export function stampRttMinimumUnit(
  model: OrigamiModel,
  center: { x: number; y: number },
  side: number,
  layerName?: string,
  gamma = DEFAULT_CORE_GAMMA,
): StampResult {
  const L = side;
  const cx = center.x;
  const cy = center.y;
  if (Math.abs(gamma - DEFAULT_CORE_GAMMA) <= 1e-12) {
    const A = { x: cx, y: cy + L / Math.sqrt(3) };
    const B = { x: cx - L / 2, y: cy - L / (2 * Math.sqrt(3)) };
    const C = { x: cx + L / 2, y: cy - L / (2 * Math.sqrt(3)) };
    const centroid = { x: cx, y: cy };
    const short = L / Math.sqrt(3);
    const flap = (p: { x: number; y: number }, q: { x: number; y: number }) => {
      const n = outwardUnit(p, q, centroid);
      return { x: p.x + n.x * short, y: p.y + n.y * short };
    };
    const Rab = flap(A, B);
    const Rbc = flap(B, C);
    const Rca = flap(C, A);

    const layer = model.addLayer(layerName ?? `RTT-min ${model.layers.size}`, [], []);
    const lid = layer.id;
    const a = addFreshVertex(model, A.x, A.y, lid);
    const b = addFreshVertex(model, B.x, B.y, lid);
    const c = addFreshVertex(model, C.x, C.y, lid);
    const pab = addFreshVertex(model, Rab.x, Rab.y, lid);
    const pbc = addFreshVertex(model, Rbc.x, Rbc.y, lid);
    const pca = addFreshVertex(model, Rca.x, Rca.y, lid);
    const creaseIds: string[] = [];
    const m1 = addFreshCrease(model, a, b, 'mountain', Math.PI / 2, lid);
    const m2 = addFreshCrease(model, b, c, 'mountain', Math.PI / 2, lid);
    const m3 = addFreshCrease(model, c, a, 'mountain', Math.PI / 2, lid);
    const a1 = addFreshCrease(model, a, pab, 'border', 0, lid);
    const b1 = addFreshCrease(model, pab, b, 'border', 0, lid);
    const a2 = addFreshCrease(model, b, pbc, 'border', 0, lid);
    const b2 = addFreshCrease(model, pbc, c, 'border', 0, lid);
    const a3 = addFreshCrease(model, c, pca, 'border', 0, lid);
    const b3 = addFreshCrease(model, pca, a, 'border', 0, lid);
    creaseIds.push(m1, m2, m3, a1, b1, a2, b2, a3, b3);

    const rays: [UnitRay, UnitRay, UnitRay] = [
      { index: 1, qId: pab, p90Id: a, p30Id: b, aId: a1, bId: b1, mId: m1 },
      { index: 2, qId: pbc, p90Id: b, p30Id: c, aId: a2, bId: b2, mId: m2 },
      { index: 3, qId: pca, p90Id: c, p30Id: a, aId: a3, bId: b3, mId: m3 },
    ];
    assignRimRoles(model, { rays });

    tagAtomicFace(model, [a, b, c], lid, 'rtt-unit');
    tagAtomicFace(model, [a, b, pab], lid, 'triangle');
    tagAtomicFace(model, [b, c, pbc], lid, 'triangle');
    tagAtomicFace(model, [c, a, pca], lid, 'triangle');
    layer.atomicShell = { vertexIds: [a, b, c], kind: 'rtt-unit' };
    for (const vid of [a, b, c, pab, pbc, pca]) model.registerWeldAnchor(vid, lid);

    model.addConstraint('equalLength2d', [creaseIds[0], creaseIds[1]]);
    model.addConstraint('equalLength2d', [creaseIds[1], creaseIds[2]]);
    model.addConstraint('angle2d', [a, b, c], 60);
    model.addConstraint('angle2d', [b, c, a], 60);
    model.addConstraint('angle2d', [c, a, b], 60);
    model.registerAnalyticRttUnitSource({ layerId: lid, side: L, gamma, center: { x: cx, y: cy } });
    return { layerId: lid, vertexIds: [a, b, c, pab, pbc, pca], creaseIds };
  }

  const frame = triangleCoreFrame(L, gamma);
  const layer = model.addLayer(layerName ?? `RTT-min γ=${gamma} ${model.layers.size}`, [], []);
  const lid = layer.id;
  const shift = (p: { x: number; y: number }) => ({ x: p.x + cx, y: p.y + cy });
  const p90 = frame.p90.map((p) => addFreshVertex(model, shift(p).x, shift(p).y, lid));
  const p30 = frame.p30.map((p) => addFreshVertex(model, shift(p).x, shift(p).y, lid));
  const qs = frame.qFlat.map((p) => addFreshVertex(model, shift(p).x, shift(p).y, lid));
  const creaseIds: string[] = [];
  const mIds: string[] = [];
  const aIds: string[] = [];
  const bIds: string[] = [];
  for (let i = 0; i < 3; i++) {
    mIds.push(addFreshCrease(model, p90[i], p30[i], 'mountain', Math.PI / 2, lid));
    aIds.push(addFreshCrease(model, p90[i], qs[i], 'border', 0, lid));
    bIds.push(addFreshCrease(model, qs[i], p30[i], 'border', 0, lid));
    creaseIds.push(mIds[i], aIds[i], bIds[i]);
  }
  for (let i = 0; i < 3; i++) {
    creaseIds.push(addFreshCrease(model, p30[i], p90[(i + 1) % 3], 'border', 0, lid));
  }
  const rays: [UnitRay, UnitRay, UnitRay] = [0, 1, 2].map((i) => ({
    index: (i + 1) as 1 | 2 | 3,
    qId: qs[i],
    p90Id: p90[i],
    p30Id: p30[i],
    aId: aIds[i],
    bId: bIds[i],
    mId: mIds[i],
  })) as [UnitRay, UnitRay, UnitRay];
  assignRimRoles(model, { rays });
  const hex = [p90[0], p30[0], p90[1], p30[1], p90[2], p30[2]];
  tagAtomicFace(model, hex, lid, 'rtt-unit');
  for (let i = 0; i < 3; i++) tagAtomicFace(model, [p90[i], p30[i], qs[i]], lid, 'triangle');
  layer.atomicShell = { vertexIds: hex, kind: 'rtt-unit' };
  for (const vid of [...p90, ...p30, ...qs]) model.registerWeldAnchor(vid, lid);
  model.addConstraint('equalLength2d', [mIds[0], mIds[1]]);
  model.addConstraint('equalLength2d', [mIds[1], mIds[2]]);
  model.registerAnalyticRttUnitSource({ layerId: lid, side: L, gamma, center: { x: cx, y: cy } });
  return { layerId: lid, vertexIds: [...p90, ...p30, ...qs], creaseIds };
}

/** Regular pentagon attached outward on edge (p0 → p1). */
function pentagonBeyondEdge(
  p0: { x: number; y: number },
  p1: { x: number; y: number },
  awayFrom: { x: number; y: number },
): { x: number; y: number }[] {
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const len = Math.hypot(dx, dy) || 1;
  const mx = (p0.x + p1.x) / 2;
  const my = (p0.y + p1.y) / 2;
  const nx = -dy / len;
  const ny = dx / len;
  const toAway = (awayFrom.x - mx) * nx + (awayFrom.y - my) * ny;
  const sign = toAway > 0 ? -1 : 1;
  const step = (Math.PI * 2) / 5;
  const ang0 = Math.atan2(dy, dx);
  const pts = [p0, p1];
  let x = p1.x;
  let y = p1.y;
  let ang = ang0;
  for (let i = 0; i < 3; i++) {
    ang += sign * step;
    x += len * Math.cos(ang);
    y += len * Math.sin(ang);
    pts.push({ x, y });
  }
  return pts;
}

/**
 * Optional pentagon on one flap. Triangular 8/20 shells close without it;
 * cube 6 and dodeca 12 use the same net and adsorb instead of extra tiles.
 */
export function stampRttUnitWithPentagon(
  model: OrigamiModel,
  center: { x: number; y: number },
  side: number,
  layerName?: string,
): StampResult {
  const stamp = stampRttMinimumUnit(model, center, side, layerName ?? `RTT-pent ${model.layers.size}`);
  const a = stamp.vertexIds[0];
  const b = stamp.vertexIds[1];
  const e = stamp.vertexIds[4];
  const va = model.getVertex(a)!;
  const vb = model.getVertex(b)!;
  const ve = model.getVertex(e)!;
  const lid = stamp.layerId;
  const pent = pentagonBeyondEdge(vb, ve, va);
  const p2 = addFreshVertex(model, pent[2].x, pent[2].y, lid);
  const p3 = addFreshVertex(model, pent[3].x, pent[3].y, lid);
  const p4 = addFreshVertex(model, pent[4].x, pent[4].y, lid);
  const creaseIds = [...stamp.creaseIds];
  creaseIds.push(addFreshCrease(model, e, p2, 'border', 0, lid));
  creaseIds.push(addFreshCrease(model, p2, p3, 'border', 0, lid));
  creaseIds.push(addFreshCrease(model, p3, p4, 'border', 0, lid));
  creaseIds.push(addFreshCrease(model, p4, b, 'border', 0, lid));
  tagAtomicFace(model, [b, e, p2, p3, p4], lid, 'pentagon');
  return {
    layerId: lid,
    vertexIds: [...stamp.vertexIds, p2, p3, p4],
    creaseIds,
  };
}

/** A single Resch unit centred on `center` with side `l`. Uses fresh vertices + layer. */
export function stampReschUnit(
  model: OrigamiModel,
  center: { x: number; y: number },
  l: number,
  layerName?: string,
): StampResult {
  const cx = center.x;
  const cy = center.y;
  const R = l; // Circumradius of the hexagon
  const r = R * Math.sqrt(3) / 2; // Inradius of the hexagon

  const layer = model.addLayer(
    layerName ?? `Resch ${model.layers.size}`,
    [],
    [],
  );
  const lid = layer.id;

  // Outer hexagon
  const outer: { x: number; y: number }[] = [];
  for (let i = 0; i < 6; i++) {
    const a = Math.PI / 2 + (i * Math.PI) / 3;
    outer.push({ x: cx + R * Math.cos(a), y: cy + R * Math.sin(a) });
  }

  // Inner triangle (rotated by 30 degrees relative to hexagon)
  const innerR = R / Math.sqrt(3);
  const inner: { x: number; y: number }[] = [];
  for (let i = 0; i < 3; i++) {
    const a = Math.PI / 2 + (i * 2 * Math.PI) / 3;
    inner.push({ x: cx + innerR * Math.cos(a), y: cy + innerR * Math.sin(a) });
  }

  const o = outer.map((p) => addFreshVertex(model, p.x, p.y, lid));
  const ii = inner.map((p) => addFreshVertex(model, p.x, p.y, lid));
  const creaseIds: string[] = [];

  // Outer boundary (hexagon)
  for (let i = 0; i < 6; i++) {
    creaseIds.push(addFreshCrease(model, o[i], o[(i + 1) % 6], 'border', 0, lid));
  }

  // Inner triangle (mountain)
  for (let i = 0; i < 3; i++) {
    creaseIds.push(addFreshCrease(model, ii[i], ii[(i + 1) % 3], 'mountain', Math.PI / 2, lid));
  }

  // Valley pleats connecting inner triangle to hexagon vertices
  for (let i = 0; i < 3; i++) {
    creaseIds.push(addFreshCrease(model, o[i * 2], ii[i], 'valley', -Math.PI / 2, lid));
    creaseIds.push(addFreshCrease(model, o[i * 2 + 1], ii[i], 'valley', -Math.PI / 2, lid));
    creaseIds.push(addFreshCrease(model, o[i * 2 + 1], ii[(i + 1) % 3], 'valley', -Math.PI / 2, lid));
  }

  tagAtomicFace(model, o, lid, 'resch-unit');
  layer.atomicShell = { vertexIds: [...o], kind: 'resch-unit' };
  for (const vid of o) model.registerWeldAnchor(vid, lid);

  return { layerId: lid, vertexIds: [...o, ...ii], creaseIds };
}

/** Euclidean length of a crease in the 2D pattern (mm). */
export function creaseLength2D(model: OrigamiModel, creaseId: string): number | null {
  const c = model.getCrease(creaseId);
  if (!c) return null;
  const v1 = model.getVertex(c.v1);
  const v2 = model.getVertex(c.v2);
  if (!v1 || !v2) return null;
  return Math.hypot(v2.x - v1.x, v2.y - v1.y);
}

/** Scale crease endpoint v2 away from v1 to achieve `newLen` mm. */
export function setCreaseLength2D(
  model: OrigamiModel,
  creaseId: string,
  newLen: number,
): void {
  const c = model.getCrease(creaseId);
  if (!c) return;
  const v1 = model.getVertex(c.v1);
  const v2 = model.getVertex(c.v2);
  if (!v1 || !v2) return;
  const len = Math.hypot(v2.x - v1.x, v2.y - v1.y);
  if (len < 1e-9) return;
  const s = Math.max(0.1, newLen) / len;
  model.setVertexPosition(c.v2, v1.x + (v2.x - v1.x) * s, v1.y + (v2.y - v1.y) * s);
}

export function addTriangleFromPoints(
  model: OrigamiModel,
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  p3: { x: number; y: number },
  borderType: CreaseType,
  foldAngle = 0,
  shareIds?: Array<string | undefined>,
): string[] {
  const layer = model.addLayer(`Triangle ${model.layers.size + 1}`, [], []);
  const ids = addClosedPolygon(
    model,
    [p1, p2, p3],
    borderType,
    foldAngle,
    layer.id,
    'triangle',
    shareIds,
  );
  layer.atomicShell = { vertexIds: [...ids], kind: 'triangle' };
  return ids;
}
