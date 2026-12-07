import type { OrigamiModel } from './OrigamiModel';
import type { RimCreaseRole, RimVertexRole } from './types';
import type { FoldResult } from './foldTo3D';
import { computeLocalFaceNormals, type FaceNormalResult } from './faceTopology';

export type RimIndex = 1 | 2 | 3;

export interface UnitRay {
  index: RimIndex;
  /** 30-60-90 flap apex (exterior). */
  qId: string;
  /** Equilateral vertex at 90° — start of short leg a. */
  p90Id: string;
  /** Equilateral vertex at 30° — start of hypotenuse b. */
  p30Id: string;
  aId: string;
  bId: string;
  /** Interior mountain (long right-angle leg). Not used for inter-unit fit. */
  mId: string;
}

export interface UnitRim {
  rays: [UnitRay, UnitRay, UnitRay];
}

export type Vec3 = [number, number, number];

export interface NamedRimEdge {
  slot: 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3';
  kind: 'a' | 'b';
  index: RimIndex;
  a: Vec3;
  b: Vec3;
  mid: Vec3;
  dir: Vec3;
  len: number;
}

export interface LiftedUnitRim {
  q: [Vec3, Vec3, Vec3];
  p: [Vec3, Vec3, Vec3];
  edges: NamedRimEdge[];
  /** Per-face normals in the unit's local folded frame, keyed by stable face ID. */
  faceNormals?: ReadonlyMap<string, FaceNormalResult>;
  /** Radians. Design 2D: atQ=60°, atP90=90°, atP30=30°. */
  angles: {
    atQ: [number, number, number];
    atP90: [number, number, number];
    atP30: [number, number, number];
  };
}

const SLOT_Q: RimVertexRole[] = ['q1', 'q2', 'q3'];
const SLOT_P: RimVertexRole[] = ['p1', 'p2', 'p3'];
const SLOT_A: RimCreaseRole[] = ['a1', 'a2', 'a3'];
const SLOT_B: RimCreaseRole[] = ['b1', 'b2', 'b3'];
const SLOT_M: RimCreaseRole[] = ['m1', 'm2', 'm3'];

function findVertexRole(model: OrigamiModel, role: RimVertexRole): string | null {
  for (const v of model.vertices.values()) if (v.rimRole === role) return v.id;
  return null;
}

function findCreaseRole(model: OrigamiModel, role: RimCreaseRole): string | null {
  for (const c of model.creases.values()) if (c.rimRole === role) return c.id;
  return null;
}

function creaseBetween(model: OrigamiModel, a: string, b: string) {
  return model.findCrease(a, b);
}

function dist2(model: OrigamiModel, a: string, b: string): number {
  const pa = model.getVertex(a);
  const pb = model.getVertex(b);
  if (!pa || !pb) return Infinity;
  return Math.hypot(pb.x - pa.x, pb.y - pa.y);
}

function sortCCW(ids: string[], model: OrigamiModel): string[] {
  let cx = 0;
  let cy = 0;
  const pts = ids.map((id) => {
    const v = model.getVertex(id)!;
    cx += v.x;
    cy += v.y;
    return { id, x: v.x, y: v.y };
  });
  cx /= Math.max(pts.length, 1);
  cy /= Math.max(pts.length, 1);
  return pts
    .map((p) => ({ ...p, ang: Math.atan2(p.y - cy, p.x - cx) }))
    .sort((a, b) => a.ang - b.ang)
    .map((p) => p.id);
}

function fromStoredRoles(model: OrigamiModel): UnitRim | null {
  const q = SLOT_Q.map((r) => findVertexRole(model, r));
  const a = SLOT_A.map((r) => findCreaseRole(model, r));
  const b = SLOT_B.map((r) => findCreaseRole(model, r));
  const m = SLOT_M.map((r) => findCreaseRole(model, r));
  if (q.some((x) => !x) || a.some((x) => !x) || b.some((x) => !x)) return null;
  const p90 = a.map((cid, i) => {
    const crease = model.getCrease(cid!)!;
    return crease.v1 === q[i] ? crease.v2 : crease.v1;
  });
  const p30 = b.map((cid, i) => {
    const crease = model.getCrease(cid!)!;
    return crease.v1 === q[i] ? crease.v2 : crease.v1;
  });
  const mIds = m.map((id, i) => id ?? creaseBetween(model, p90[i], p30[i])?.id ?? '');
  if (mIds.some((id) => !id)) return null;
  return {
    rays: [0, 1, 2].map((i) => ({
      index: (i + 1) as RimIndex,
      qId: q[i]!,
      p90Id: p90[i],
      p30Id: p30[i],
      aId: a[i]!,
      bId: b[i]!,
      mId: mIds[i],
    })) as [UnitRay, UnitRay, UnitRay],
  };
}

function inferUnitRim(model: OrigamiModel): UnitRim | null {
  if (model.vertices.size < 6) return null;
  const deg = new Map<string, number>();
  for (const c of model.creases.values()) {
    deg.set(c.v1, (deg.get(c.v1) ?? 0) + 1);
    deg.set(c.v2, (deg.get(c.v2) ?? 0) + 1);
  }
  const hubs = [...model.vertices.keys()].filter((id) => (deg.get(id) ?? 0) >= 4);
  const tips = [...model.vertices.keys()].filter((id) => (deg.get(id) ?? 0) === 2);
  if (hubs.length !== 3 || tips.length !== 3) return null;
  const p = sortCCW(hubs, model);
  const rays: UnitRay[] = [];
  const usedTips = new Set<string>();
  for (let i = 0; i < 3; i++) {
    const pa = p[i];
    const pb = p[(i + 1) % 3];
    const q = tips.find((t) => {
      if (usedTips.has(t)) return false;
      return creaseBetween(model, t, pa) && creaseBetween(model, pb, t);
    });
    if (!q) return null;
    usedTips.add(q);
    const cPa = creaseBetween(model, pa, q);
    const cPb = creaseBetween(model, pb, q);
    const m = creaseBetween(model, pa, pb);
    if (!cPa || !cPb || !m) return null;
    const la = dist2(model, pa, q);
    const lb = dist2(model, pb, q);
    const shortIsPa = la <= lb;
    rays.push({
      index: (i + 1) as RimIndex,
      qId: q,
      p90Id: shortIsPa ? pa : pb,
      p30Id: shortIsPa ? pb : pa,
      aId: shortIsPa ? cPa.id : cPb.id,
      bId: shortIsPa ? cPb.id : cPa.id,
      mId: m.id,
    });
  }
  return { rays: rays as [UnitRay, UnitRay, UnitRay] };
}

export function extractUnitRim(model: OrigamiModel): UnitRim | null {
  return fromStoredRoles(model) ?? inferUnitRim(model);
}

export function assignRimRoles(model: OrigamiModel, rim: UnitRim): void {
  for (const v of model.vertices.values()) v.rimRole = undefined;
  for (const c of model.creases.values()) c.rimRole = undefined;
  for (const ray of rim.rays) {
    const i = ray.index;
    const qv = model.getVertex(ray.qId);
    const p90 = model.getVertex(ray.p90Id);
    const p30 = model.getVertex(ray.p30Id);
    if (qv) qv.rimRole = `q${i}` as RimVertexRole;
    const a = model.getCrease(ray.aId);
    const b = model.getCrease(ray.bId);
    const m = model.getCrease(ray.mId);
    if (a) a.rimRole = `a${i}` as RimCreaseRole;
    if (b) b.rimRole = `b${i}` as RimCreaseRole;
    if (m) m.rimRole = `m${i}` as RimCreaseRole;
  }
  // p_i should follow the CCW hubs, not only 90° vertices (each hub is 90° of one ray and 30° of the next).
  const hubs = sortCCW(
    [...new Set(rim.rays.flatMap((r) => [r.p90Id, r.p30Id]))],
    model,
  );
  hubs.forEach((id, i) => {
    const v = model.getVertex(id);
    if (v) v.rimRole = SLOT_P[i];
  });
}

/** Detect the 3-ray exterior arrays and write a1..b3 / q1..q3 onto the net. */
export function tagUnitRimOnModel(model: OrigamiModel): UnitRim | null {
  const rim = extractUnitRim(model);
  if (!rim) return null;
  assignRimRoles(model, rim);
  return extractUnitRim(model);
}

function angleAt(
  pivot: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number },
): number {
  const ax = a.x - pivot.x;
  const ay = a.y - pivot.y;
  const bx = b.x - pivot.x;
  const by = b.y - pivot.y;
  const den = Math.hypot(ax, ay) * Math.hypot(bx, by);
  if (den < 1e-12) return 0;
  return Math.acos(Math.max(-1, Math.min(1, (ax * bx + ay * by) / den)));
}

function angleAt3(pivot: Vec3, a: Vec3, b: Vec3): number {
  const ax = a[0] - pivot[0];
  const ay = a[1] - pivot[1];
  const az = a[2] - pivot[2];
  const bx = b[0] - pivot[0];
  const by = b[1] - pivot[1];
  const bz = b[2] - pivot[2];
  const den = Math.hypot(ax, ay, az) * Math.hypot(bx, by, bz);
  if (den < 1e-12) return 0;
  return Math.acos(Math.max(-1, Math.min(1, (ax * bx + ay * by + az * bz) / den)));
}

export function rimDesignAngles(model: OrigamiModel, rim: UnitRim): LiftedUnitRim['angles'] {
  const atQ: number[] = [];
  const atP90: number[] = [];
  const atP30: number[] = [];
  for (const ray of rim.rays) {
    const q = model.getVertex(ray.qId)!;
    const p90 = model.getVertex(ray.p90Id)!;
    const p30 = model.getVertex(ray.p30Id)!;
    atQ.push(angleAt(q, p90, p30));
    atP90.push(angleAt(p90, q, p30));
    atP30.push(angleAt(p30, q, p90));
  }
  return {
    atQ: atQ as [number, number, number],
    atP90: atP90 as [number, number, number],
    atP30: atP30 as [number, number, number],
  };
}

function vertex3(
  model: OrigamiModel,
  fold: FoldResult | null,
  id: string,
): Vec3 | null {
  const folded = fold?.vertexPositions.get(id);
  if (folded) return folded;
  const v = model.getVertex(id);
  if (!v) return null;
  return [v.x, v.y, 0];
}

function segFromEnds(p: Vec3, q: Vec3): Omit<NamedRimEdge, 'slot' | 'kind' | 'index'> {
  const mid: Vec3 = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
  const raw: Vec3 = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
  const len = Math.hypot(raw[0], raw[1], raw[2]) || 1;
  return { a: p, b: q, mid, dir: [raw[0] / len, raw[1] / len, raw[2] / len], len };
}

/** Lift the named exterior arrays into the current 3D fold (or 2D z=0). */
export function liftUnitRim(
  model: OrigamiModel,
  rim: UnitRim,
  fold: FoldResult | null,
): LiftedUnitRim | null {
  const q: Vec3[] = [];
  const p: Vec3[] = [];
  const edges: NamedRimEdge[] = [];
  const atQ: number[] = [];
  const atP90: number[] = [];
  const atP30: number[] = [];
  for (const ray of rim.rays) {
    const qv = vertex3(model, fold, ray.qId);
    const p90 = vertex3(model, fold, ray.p90Id);
    const p30 = vertex3(model, fold, ray.p30Id);
    if (!qv || !p90 || !p30) return null;
    q.push(qv);
    p.push(p90);
    const aSeg = segFromEnds(p90, qv);
    const bSeg = segFromEnds(p30, qv);
    edges.push({
      slot: `a${ray.index}` as NamedRimEdge['slot'],
      kind: 'a',
      index: ray.index,
      ...aSeg,
    });
    edges.push({
      slot: `b${ray.index}` as NamedRimEdge['slot'],
      kind: 'b',
      index: ray.index,
      ...bSeg,
    });
    atQ.push(angleAt3(qv, p90, p30));
    atP90.push(angleAt3(p90, qv, p30));
    atP30.push(angleAt3(p30, qv, p90));
  }
  const perFacePositions = fold
    ? new Map(Array.from(model.faces.values(), (face) => {
        const panel = fold.facePanels.find((candidate) => candidate.faceId === face.id);
        if (!panel || panel.midPlaneVerts.length !== face.vertexIds.length) {
          return [face.id, new Map<string, Vec3>()] as const;
        }
        return [face.id, new Map(face.vertexIds.map((vertexId, index) => [
          vertexId,
          panel.midPlaneVerts[index],
        ] as const))] as const;
      }))
    : undefined;
  return {
    q: q as [Vec3, Vec3, Vec3],
    p: p as [Vec3, Vec3, Vec3],
    edges,
    faceNormals: computeLocalFaceNormals(model, fold?.vertexPositions, perFacePositions),
    angles: {
      atQ: atQ as [number, number, number],
      atP90: atP90 as [number, number, number],
      atP30: atP30 as [number, number, number],
    },
  };
}

/** Return the stable local endpoint IDs used by a named hinge slot. */
export function rimEdgeVertexIds(rim: UnitRim, slot: NamedRimEdge['slot']): [string, string] | null {
  const index = Number(slot[1]);
  const ray = rim.rays.find((candidate) => candidate.index === index);
  if (!ray) return null;
  return slot[0] === 'a'
    ? [ray.p90Id, ray.qId]
    : [ray.p30Id, ray.qId];
}
