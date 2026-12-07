/**
 * Transactional topology writes for the crease-pattern graph.
 *
 * Mutate a clone, validate, then copy back — or abort and leave the original
 * model untouched. Nearby coordinates never imply a merge; the caller must
 * name the vertex IDs to join.
 */

import { OrigamiModel } from './OrigamiModel';
import { weldVertices } from './weld';
import {
  creaseIncidenceCount,
  uniqueFaceVertexIds,
  undirectedEdgeKey,
} from './geometryIdentity';

export interface EquivalencyClass {
  root: string;
  members: string[];
  source: 'constraint' | 'stamp' | 'mixed';
}

/**
 * Implicit topology equivalency: coincident2d links and stamp ID maps.
 * Coordinate-near vertices that were never linked stay distinct.
 */
export function implicitEquivalencyMap(model: OrigamiModel): EquivalencyClass[] {
  const classes = model.equivalencyClasses().map((members) => {
    const root = model.findEquivalent(members[0]);
    const fromStamp = members.some((id) =>
      model.stampShares.some((s) => s.vertexId === id && s.shared),
    );
    const fromConstraint = Array.from(model.constraints.values()).some(
      (c) => c.kind === 'coincident2d' && c.refs.some((r) => members.includes(r)),
    );
    const source: EquivalencyClass['source'] =
      fromStamp && fromConstraint ? 'mixed' : fromConstraint ? 'constraint' : 'stamp';
    return { root, members, source };
  });
  return classes;
}

export type TopologyIssueCode =
  | 'invalid-ref'
  | 'zero-length-edge'
  | 'duplicate-edge'
  | 'degenerate-face'
  | 'nonmanifold-edge'
  | 'self-loop';

export interface TopologyIssue {
  code: TopologyIssueCode;
  message: string;
  refs: string[];
}

export interface ValidateOptions {
  /** Incidence-1 (open boundary) is legal. Default true. */
  allowOpenBoundary?: boolean;
  /** Edges with more than two incident faces are illegal. Default true. */
  forbidNonManifold?: boolean;
  zeroLengthTol?: number;
}

export interface TopologyTxnResult {
  ok: boolean;
  error?: TopologyIssue;
  issues?: TopologyIssue[];
  mergedId?: string;
}

const ZERO_LEN = 1e-12;

export function validatePattern(
  model: OrigamiModel,
  opts: ValidateOptions = {},
): TopologyIssue[] {
  const allowOpen = opts.allowOpenBoundary !== false;
  const forbidNonManifold = opts.forbidNonManifold !== false;
  const zeroTol = opts.zeroLengthTol ?? ZERO_LEN;
  const issues: TopologyIssue[] = [];

  for (const c of model.creases.values()) {
    if (!model.vertices.has(c.v1) || !model.vertices.has(c.v2)) {
      issues.push({
        code: 'invalid-ref',
        message: `Crease ${c.id} references a missing vertex.`,
        refs: [c.id, c.v1, c.v2],
      });
      continue;
    }
    if (c.v1 === c.v2) {
      issues.push({
        code: 'self-loop',
        message: `Crease ${c.id} is a self-loop.`,
        refs: [c.id, c.v1],
      });
      continue;
    }
    const a = model.getVertex(c.v1)!;
    const b = model.getVertex(c.v2)!;
    if (Math.hypot(a.x - b.x, a.y - b.y) <= zeroTol) {
      issues.push({
        code: 'zero-length-edge',
        message: `Crease ${c.id} has zero length.`,
        refs: [c.id, c.v1, c.v2],
      });
    }
  }

  const byKey = new Map<string, string[]>();
  for (const c of model.creases.values()) {
    if (c.v1 === c.v2) continue;
    const key = undirectedEdgeKey(c.v1, c.v2);
    const list = byKey.get(key) ?? [];
    list.push(c.id);
    byKey.set(key, list);
  }
  for (const [, ids] of byKey) {
    if (ids.length > 1) {
      issues.push({
        code: 'duplicate-edge',
        message: `Duplicate undirected edge ${ids.join(',')}.`,
        refs: ids,
      });
    }
  }

  for (const f of model.faces.values()) {
    for (const vid of f.vertexIds) {
      if (!model.vertices.has(vid)) {
        issues.push({
          code: 'invalid-ref',
          message: `Face ${f.id} references missing vertex ${vid}.`,
          refs: [f.id, vid],
        });
      }
    }
    const unique = uniqueFaceVertexIds(f);
    if (f.vertexIds.length >= 3 && unique.length < 3) {
      issues.push({
        code: 'degenerate-face',
        message: `Face ${f.id} has fewer than 3 distinct vertices.`,
        refs: [f.id, ...unique],
      });
      continue;
    }
    if (unique.length >= 3) {
      const area = signedArea(model, unique);
      if (Math.abs(area) <= zeroTol) {
        issues.push({
          code: 'degenerate-face',
          message: `Face ${f.id} has zero area.`,
          refs: [f.id, ...unique],
        });
      }
    }
  }

  if (forbidNonManifold) {
    const incidence = creaseIncidenceCount(model);
    for (const [key, count] of incidence) {
      if (count > 2) {
        issues.push({
          code: 'nonmanifold-edge',
          message: `Edge ${key} is incident to ${count} faces.`,
          refs: key.split('|'),
        });
      }
      if (!allowOpen && count === 1) {
        issues.push({
          code: 'nonmanifold-edge',
          message: `Edge ${key} is a boundary while open boundaries are disallowed.`,
          refs: key.split('|'),
        });
      }
    }
  }

  return issues;
}

function signedArea(model: OrigamiModel, vertexIds: string[]): number {
  let acc = 0;
  const n = vertexIds.length;
  for (let i = 0; i < n; i++) {
    const a = model.getVertex(vertexIds[i]);
    const b = model.getVertex(vertexIds[(i + 1) % n]);
    if (!a || !b) return 0;
    acc += a.x * b.y - b.x * a.y;
  }
  return acc / 2;
}

/** Copy live maps from `src` onto `dst` (same object identity for Studio). */
export function copyModelState(dst: OrigamiModel, src: OrigamiModel): void {
  dst.restoreFrom(src);
}

function collapseDuplicateCreases(model: OrigamiModel): void {
  const byKey = new Map<string, string>();
  for (const c of Array.from(model.creases.values())) {
    if (c.v1 === c.v2) {
      model.removeCrease(c.id);
      continue;
    }
    const key = undirectedEdgeKey(c.v1, c.v2);
    const keep = byKey.get(key);
    if (!keep) {
      byKey.set(key, c.id);
      continue;
    }
    const existing = model.getCrease(keep);
    if (existing) {
      const rank = (t: string) =>
        t === 'mountain' || t === 'valley' ? 3 : t === 'border' ? 2 : 1;
      if (rank(c.type) > rank(existing.type)) {
        existing.type = c.type;
        existing.foldAngle = c.foldAngle;
      }
    }
    model.removeCrease(c.id);
  }
}

/**
 * Merge `dropId` into `keepId`. Nearby-but-distinct vertices are *not*
 * auto-selected; both IDs must be supplied. On failure the original model
 * is unchanged.
 */
export function mergeVerticesSafely(
  model: OrigamiModel,
  keepId: string,
  dropId: string,
): TopologyTxnResult {
  if (keepId === dropId) {
    if (!model.vertices.has(keepId)) {
      return {
        ok: false,
        error: {
          code: 'invalid-ref',
          message: `Vertex ${keepId} is missing.`,
          refs: [keepId],
        },
      };
    }
    return { ok: true, mergedId: keepId };
  }
  if (!model.vertices.has(keepId) || !model.vertices.has(dropId)) {
    return {
      ok: false,
      error: {
        code: 'invalid-ref',
        message: 'Merge requires two existing vertex IDs.',
        refs: [keepId, dropId],
      },
    };
  }

  const snapshot = model.clone();
  const merged = weldVertices(model, keepId, dropId);
  if (!merged) {
    copyModelState(model, snapshot);
    return {
      ok: false,
      error: {
        code: 'invalid-ref',
        message: 'Weld could not bind the vertices.',
        refs: [keepId, dropId],
      },
    };
  }
  collapseDuplicateCreases(model);
  const issues = validatePattern(model);
  if (issues.length > 0) {
    copyModelState(model, snapshot);
    return { ok: false, error: issues[0], issues };
  }
  return { ok: true, mergedId: keepId };
}

/**
 * Ensure two faces share the undirected edge (v1,v2) by identity.
 * Does not invent a merge from coordinates.
 */
export function shareEdgeBetweenFaces(
  model: OrigamiModel,
  faceAId: string,
  faceBId: string,
  v1Id: string,
  v2Id: string,
): TopologyTxnResult {
  const snapshot = model.clone();
  const fa = model.faces.get(faceAId);
  const fb = model.faces.get(faceBId);
  if (!fa || !fb) {
    return {
      ok: false,
      error: {
        code: 'invalid-ref',
        message: 'Both faces must exist.',
        refs: [faceAId, faceBId],
      },
    };
  }
  if (!model.findCrease(v1Id, v2Id)) {
    return {
      ok: false,
      error: {
        code: 'invalid-ref',
        message: 'Shared edge must already exist as a crease.',
        refs: [v1Id, v2Id],
      },
    };
  }
  const issues = validatePattern(model);
  const aHits = fa.vertexIds.includes(v1Id) && fa.vertexIds.includes(v2Id);
  const bHits = fb.vertexIds.includes(v1Id) && fb.vertexIds.includes(v2Id);
  if (!aHits || !bHits) {
    copyModelState(model, snapshot);
    return {
      ok: false,
      error: {
        code: 'invalid-ref',
        message: 'Faces do not both reference the named edge vertices.',
        refs: [faceAId, faceBId, v1Id, v2Id],
      },
    };
  }
  if (issues.length > 0) {
    return { ok: false, error: issues[0], issues };
  }
  return { ok: true };
}
