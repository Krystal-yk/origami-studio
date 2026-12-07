/**
 * Stable identity for the 2D crease-pattern graph.
 *
 * Vertices already carry string IDs (`v0`, …). Coordinates are attributes, not
 * identity. This module makes that contract explicit and adds a canonical
 * undirected edge key so (v1,v2) and (v2,v1) are the same edge.
 *
 * Three geometrically similar states are *not* interchangeable:
 *   topology-shared     — one vertex ID (or one undirected edge) referenced twice
 *   geometric-coincident — two IDs, coordinates indistinguishable within EPS
 *   coordinate-near      — two IDs, closer than the interactive near-tol
 */

import type { OrigamiModel } from './OrigamiModel';
import type { Face } from './types';

/** Coordinates closer than this are treated as geometrically coincident, not merely near. */
export const GEOMETRIC_COINCIDENT_TOL = 1e-9;
/** Interactive / legacy near-tol used by findVertexAt. Does not imply a merge. */
export const COORDINATE_NEAR_TOL = 1e-3;

export type CoincidenceKind =
  | 'distinct'
  | 'coordinate-near'
  | 'geometric-coincident'
  | 'topology-shared';

export function undirectedEdgeKey(v1: string, v2: string): string {
  return v1 < v2 ? `${v1}|${v2}` : `${v2}|${v1}`;
}

export function sameUndirectedEdge(
  a1: string,
  a2: string,
  b1: string,
  b2: string,
): boolean {
  return undirectedEdgeKey(a1, a2) === undirectedEdgeKey(b1, b2);
}

export function classifyVertexPair(
  model: OrigamiModel,
  aId: string,
  bId: string,
  nearTol = COORDINATE_NEAR_TOL,
  coincidentTol = GEOMETRIC_COINCIDENT_TOL,
): CoincidenceKind {
  if (aId === bId) return 'topology-shared';
  const a = model.getVertex(aId);
  const b = model.getVertex(bId);
  if (!a || !b) return 'distinct';
  const d = Math.hypot(a.x - b.x, a.y - b.y);
  if (d <= coincidentTol) return 'geometric-coincident';
  if (d <= nearTol) return 'coordinate-near';
  return 'distinct';
}

export function findCreaseByUndirectedKey(
  model: OrigamiModel,
  v1Id: string,
  v2Id: string,
) {
  return model.findCrease(v1Id, v2Id);
}

/** Unique vertex IDs in a face, preserving first-seen order. */
export function uniqueFaceVertexIds(face: Face): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const id of face.vertexIds) {
    if (seen.has(id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

export function duplicateVertexRefs(face: Face): string[] {
  const seen = new Set<string>();
  const dup: string[] = [];
  for (const id of face.vertexIds) {
    if (seen.has(id)) dup.push(id);
    else seen.add(id);
  }
  return dup;
}

/** Faces whose boundary contains the undirected edge (v1,v2). */
export function facesIncidentToEdge(
  model: OrigamiModel,
  v1Id: string,
  v2Id: string,
): string[] {
  const hits: string[] = [];
  for (const f of model.faces.values()) {
    const ids = f.vertexIds;
    const n = ids.length;
    for (let i = 0; i < n; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % n];
      if (sameUndirectedEdge(a, b, v1Id, v2Id)) {
        hits.push(f.id);
        break;
      }
    }
  }
  return hits;
}

export function creaseIncidenceCount(model: OrigamiModel): Map<string, number> {
  const counts = new Map<string, number>();
  for (const c of model.creases.values()) {
    counts.set(undirectedEdgeKey(c.v1, c.v2), 0);
  }
  for (const f of model.faces.values()) {
    const ids = f.vertexIds;
    const n = ids.length;
    for (let i = 0; i < n; i++) {
      const key = undirectedEdgeKey(ids[i], ids[(i + 1) % n]);
      if (!counts.has(key)) continue;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  return counts;
}
