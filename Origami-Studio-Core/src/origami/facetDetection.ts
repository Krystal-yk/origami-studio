import { OrigamiModel } from './OrigamiModel';
import type { AtomicFaceKind } from './types';
import { syncFacePanelsFromLayers, tagAtomicFace } from './faceTopology';
import { tagUnitRimOnModel } from './unitRim';

/**
 * Detect all interior planar faces of the model and assign them as
 * `model.faces`. Edges of type 'cut' break facets — they are not crossed
 * during cycle traversal. Mountain, valley, and border edges all participate.
 *
 * Algorithm (planar face traversal):
 *   1. Build adjacency lists per vertex, sorted CCW by angle.
 *   2. For each directed edge (u→v), the next edge in the face on the LEFT
 *      is found by: at vertex v, find the index of the reverse edge (v→u) in
 *      v's CCW-sorted neighbour list; the next edge is the one at index
 *      (idx − 1) (i.e. the immediately clockwise neighbour).
 *   3. Each minimal cycle is a face. The outer face is the one with the
 *      largest absolute signed area; we discard it.
 */
export function detectFacets(model: OrigamiModel): { vertexIds: string[] }[] {
  const validCreases = Array.from(model.creases.values()).filter((c) => c.type !== 'cut');
  if (validCreases.length === 0) return [];

  const adj = new Map<string, string[]>();
  for (const v of model.vertices.values()) adj.set(v.id, []);

  // Build neighbour lists; avoid duplicate neighbours from doubled edges
  const seen = new Set<string>();
  for (const c of validCreases) {
    const k1 = `${c.v1}|${c.v2}`;
    const k2 = `${c.v2}|${c.v1}`;
    if (seen.has(k1) || seen.has(k2)) continue;
    seen.add(k1);
    adj.get(c.v1)?.push(c.v2);
    adj.get(c.v2)?.push(c.v1);
  }

  // Sort each adjacency list by angle CCW (math convention, atan2)
  for (const [vid, nbrs] of adj) {
    const v = model.getVertex(vid);
    if (!v) continue;
    nbrs.sort((a, b) => {
      const va = model.getVertex(a)!;
      const vb = model.getVertex(b)!;
      const aa = Math.atan2(va.y - v.y, va.x - v.x);
      const ab = Math.atan2(vb.y - v.y, vb.x - v.x);
      return aa - ab;
    });
  }

  function nextEdge(u: string, v: string): string | null {
    const nbrs = adj.get(v);
    if (!nbrs || nbrs.length === 0) return null;
    const idx = nbrs.indexOf(u);
    if (idx === -1) return null;
    // Walk the face on the LEFT of (u→v): step CW from (v→u) at v.
    const next = nbrs[(idx - 1 + nbrs.length) % nbrs.length];
    return next;
  }

  const visited = new Set<string>();
  const candidateFaces: { vertexIds: string[]; signedArea: number }[] = [];
  const SAFETY = 4096;

  for (const startV of adj.keys()) {
    const nbrs = adj.get(startV)!;
    for (const startU of nbrs) {
      // Each directed edge gets its own walk
      const startKey = `${startV}->${startU}`;
      if (visited.has(startKey)) continue;

      const cycle: string[] = [startV];
      let u = startV;
      let v = startU;
      let steps = 0;
      let aborted = false;

      while (steps++ < SAFETY) {
        const ek = `${u}->${v}`;
        if (visited.has(ek)) {
          aborted = true;
          break;
        }
        visited.add(ek);
        cycle.push(v);
        const next = nextEdge(u, v);
        if (next === null) {
          aborted = true;
          break;
        }
        if (v === startV && next === startU) {
          // closed cycle
          break;
        }
        u = v;
        v = next;
      }

      if (aborted || cycle.length < 4) continue;
      // Last entry equals startV; drop it
      if (cycle[cycle.length - 1] === startV) cycle.pop();
      if (cycle.length < 3) continue;

      // Signed area (math y-up); positive = CCW
      let area = 0;
      for (let i = 0; i < cycle.length; i++) {
        const p1 = model.getVertex(cycle[i])!;
        const p2 = model.getVertex(cycle[(i + 1) % cycle.length])!;
        area += p1.x * p2.y - p2.x * p1.y;
      }
      area /= 2;

      candidateFaces.push({ vertexIds: cycle, signedArea: area });
    }
  }

  if (candidateFaces.length === 0) return [];

  // The outer face has area opposite-signed (or absolute area larger than the
  // sum of other components). We discard the largest |area| face per
  // connected component. Simplest robust heuristic: drop the face with the
  // single largest |area|.
  let maxAbs = 0;
  let outerIdx = -1;
  for (let i = 0; i < candidateFaces.length; i++) {
    const a = Math.abs(candidateFaces[i].signedArea);
    if (a > maxAbs) {
      maxAbs = a;
      outerIdx = i;
    }
  }

  return candidateFaces
    .filter((_, i) => i !== outerIdx && Math.abs(_.signedArea) > 1e-6)
    .map((f) => ({ vertexIds: f.vertexIds }));
}

/** Convenience: detect facets and assign them to model.faces, replacing prior. */
export function rebuildFaces(model: OrigamiModel): void {
  const analyticRttSource = model.validatedAnalyticRttUnitSource();
  const preservedAtomic: { vertexIds: string[]; panelId: string; kind: AtomicFaceKind }[] = [];
  for (const f of model.faces.values()) {
    if (f.panelId && f.atomicKind) {
      preservedAtomic.push({
        vertexIds: [...f.vertexIds],
        panelId: f.panelId,
        kind: f.atomicKind,
      });
    }
  }

  const detected = detectFacets(model);
  model.clearFaces();
  for (const f of detected) {
    model.addFace(f.vertexIds);
  }

  syncFacePanelsFromLayers(model);

  for (const L of model.layers.values()) {
    if (L.atomicShell) {
      tagAtomicFace(model, L.atomicShell.vertexIds, L.id, L.atomicShell.kind);
    }
  }
  for (const tag of preservedAtomic) {
    tagAtomicFace(model, tag.vertexIds, tag.panelId, tag.kind);
  }

  for (const L of model.layers.values()) {
    if (L.atomicShell?.kind !== 'resch-unit') continue;
    for (const f of model.faces.values()) {
      if (f.panelId === L.id && f.atomicKind !== 'resch-unit') {
        f.atomicKind = 'resch-internal';
      }
    }
  }

  markBoundaryCreases(model);
  tagUnitRimOnModel(model);
  if (analyticRttSource) model.registerAnalyticRttUnitSource(analyticRttSource);
}

/** Track paper-outline topology without overwriting a crease's fold assignment. */
function markBoundaryCreases(model: OrigamiModel): void {
  const incidence = new Map<string, number>();
  const keyOf = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  for (const face of model.faces.values()) {
    const ids = face.vertexIds;
    for (let i = 0; i < ids.length; i++) {
      const k = keyOf(ids[i], ids[(i + 1) % ids.length]);
      incidence.set(k, (incidence.get(k) ?? 0) + 1);
    }
  }
  for (const crease of model.creases.values()) {
    const n = incidence.get(keyOf(crease.v1, crease.v2)) ?? 0;
    crease.patternBoundary = crease.type !== 'cut' && n <= 1;
  }
}
