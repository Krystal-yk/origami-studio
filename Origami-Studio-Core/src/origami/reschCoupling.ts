import { OrigamiModel } from './OrigamiModel';
import { Crease } from './types';

export interface ReschTopology {
  /** Three inner (center) mountain creases forming the rigid core triangle. */
  innerCreases: string[];
  /** Valley pleats from outer flaps to the inner triangle. */
  pleatCreases: string[];
  /** pleat crease id → driving inner crease id */
  pleatDriver: Map<string, string>;
}

let cachedKey = '';
let cachedTopology: ReschTopology | null = null;

function modelSignature(model: OrigamiModel): string {
  const parts: string[] = [`v${model.vertices.size}`, `c${model.creases.size}`];
  for (const c of model.creases.values()) {
    parts.push(`${c.id}:${c.type}:${c.v1}:${c.v2}`);
  }
  return parts.join('|');
}

function triangleArea2D(model: OrigamiModel, vIds: string[]): number {
  if (vIds.length !== 3) return Infinity;
  const p = vIds.map((id) => model.getVertex(id)).filter(Boolean) as { x: number; y: number }[];
  if (p.length !== 3) return Infinity;
  return Math.abs(
    (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y),
  ) / 2;
}

/** Smallest mountain-triangle cycle ≈ Resch center unit. */
export function detectReschTopology(model: OrigamiModel): ReschTopology | null {
  const key = modelSignature(model);
  if (key === cachedKey) return cachedTopology;
  cachedKey = key;
  cachedTopology = computeReschTopology(model);
  return cachedTopology;
}

function computeReschTopology(model: OrigamiModel): ReschTopology | null {
  const mountains = [...model.creases.values()].filter((c) => c.type === 'mountain');
  if (mountains.length < 3) return null;

  const vertToMountain = new Map<string, Crease[]>();
  for (const c of mountains) {
    for (const vid of [c.v1, c.v2]) {
      const list = vertToMountain.get(vid) ?? [];
      list.push(c);
      vertToMountain.set(vid, list);
    }
  }

  type Tri = { creases: Crease[]; verts: string[]; area: number };
  const triangles: Tri[] = [];

  for (const c0 of mountains) {
    const shared = new Map<string, Crease[]>();
    for (const vid of [c0.v1, c0.v2]) {
      for (const c of vertToMountain.get(vid) ?? []) {
        if (c.id === c0.id) continue;
        const other = c.v1 === vid ? c.v2 : c.v1;
        const list = shared.get(other) ?? [];
        list.push(c);
        shared.set(other, list);
      }
    }
    for (const [, candidates] of shared) {
      for (const c2 of candidates) {
        const verts = uniqueVerts([c0.v1, c0.v2, c2.v1, c2.v2]);
        if (verts.length !== 3) continue;
        const ids = new Set([c0.id, c2.id]);
        for (const c1 of mountains) {
          if (ids.has(c1.id)) continue;
          if (verts.every((v) => c1.v1 === v || c1.v2 === v)) ids.add(c1.id);
        }
        if (ids.size !== 3) continue;
        const creases = [...ids].map((id) => model.getCrease(id)!).filter(Boolean);
        if (creases.length !== 3) continue;
        triangles.push({ creases, verts, area: triangleArea2D(model, verts) });
      }
    }
  }

  if (triangles.length === 0) return null;

  triangles.sort((a, b) => a.area - b.area);
  const inner = triangles[0];
  const innerCreases = inner.creases.map((c) => c.id);
  const innerVerts = new Set(inner.verts);

  const pleatCreases: string[] = [];
  const pleatDriver = new Map<string, string>();

  for (const c of model.creases.values()) {
    if (c.type !== 'valley') continue;
    const onInner = innerVerts.has(c.v1) || innerVerts.has(c.v2);
    if (!onInner) continue;
    if (innerCreases.includes(c.id)) continue;

    let driver: string | null = null;
    for (const ic of inner.creases) {
      if (
        ic.v1 === c.v1 ||
        ic.v2 === c.v1 ||
        ic.v1 === c.v2 ||
        ic.v2 === c.v2
      ) {
        driver = ic.id;
        break;
      }
    }
    if (!driver) continue;
    pleatCreases.push(c.id);
    pleatDriver.set(c.id, driver);
  }

  if (pleatCreases.length === 0) return null;

  return { innerCreases, pleatCreases, pleatDriver };
}

function uniqueVerts(ids: string[]): string[] {
  return [...new Set(ids)];
}

/**
 * Resch rigid coupling: pleat effective angle scales with its adjacent inner crease
 * (motor / group / global fold on the center triangle propagates to outer flaps).
 */
export function getReschEffectiveFoldOverride(
  model: OrigamiModel,
  creaseId: string,
  defaultFraction: number,
): number | null {
  const topo = detectReschTopology(model);
  if (!topo) return null;

  const driverId = topo.pleatDriver.get(creaseId);
  if (!driverId) return null;

  const pleat = model.getCrease(creaseId);
  const driver = model.getCrease(driverId);
  if (!pleat || !driver) return null;
  if (Math.abs(driver.foldAngle) < 1e-12) return 0;

  const driverEff = model.effectiveFold(driverId, defaultFraction);
  return driverEff * (pleat.foldAngle / driver.foldAngle);
}

/** Farthest pair of outer-triangle vertices (for expansion sensitivity). */
export function getReschOuterVertexPair(model: OrigamiModel): [string, string] | null {
  const topo = detectReschTopology(model);
  if (!topo) return null;

  const innerVerts = new Set<string>();
  for (const ic of topo.innerCreases) {
    const c = model.getCrease(ic);
    if (c) {
      innerVerts.add(c.v1);
      innerVerts.add(c.v2);
    }
  }

  const outerVerts = new Set<string>();
  for (const pid of topo.pleatCreases) {
    const c = model.getCrease(pid);
    if (!c) continue;
    for (const v of [c.v1, c.v2]) {
      if (!innerVerts.has(v)) outerVerts.add(v);
    }
  }

  const arr = [...outerVerts];
  if (arr.length < 2) return null;

  let best: [string, string] = [arr[0], arr[1]];
  let bestD = -1;
  for (let i = 0; i < arr.length; i++) {
    for (let j = i + 1; j < arr.length; j++) {
      const p1 = model.getVertex(arr[i]);
      const p2 = model.getVertex(arr[j]);
      if (!p1 || !p2) continue;
      const d = Math.hypot(p1.x - p2.x, p1.y - p2.y);
      if (d > bestD) {
        bestD = d;
        best = [arr[i], arr[j]];
      }
    }
  }
  return best;
}

/** After placing a motor on an inner Resch crease, bind pleats to the same motion group. */
export function bindReschPleatsToInnerMotor(model: OrigamiModel, innerCreaseId: string): void {
  const topo = detectReschTopology(model);
  if (!topo || !topo.innerCreases.includes(innerCreaseId)) return;

  const pleats = topo.pleatCreases.filter((pid) => topo.pleatDriver.get(pid) === innerCreaseId);
  if (pleats.length === 0) return;

  let g = model.groupOfCrease(innerCreaseId);
  if (!g) {
    g = model.addGroup(`Resch ${innerCreaseId}`, [innerCreaseId, ...pleats]);
    return;
  }
  model.addCreasesToGroup(g.id, pleats, 1);
  for (const pid of pleats) {
    const driver = topo.pleatDriver.get(pid);
    if (!driver) continue;
    const pc = model.getCrease(pid)!;
    const dc = model.getCrease(driver)!;
    if (Math.abs(dc.foldAngle) > 1e-12) {
      model.setMemberRatio(g.id, pid, pc.foldAngle / dc.foldAngle);
    }
  }
}
