import type { OrigamiModel } from './OrigamiModel';
import type { AtomicFaceKind, Face } from './types';
import type { Vec3 } from './se3';

export interface FaceTopology {
  /** vertexId → face ids containing this vertex */
  vertexFaces: Map<string, string[]>;
  /** stable unordered vertex-id edge key → adjacent face ids */
  edgeFaces: Map<string, string[]>;
  /** creaseId → face ids whose boundary includes this crease */
  creaseFaces: Map<string, string[]>;
  /** Faces tagged as single atomic panels (triangle, hex, resch unit shell, …) */
  atomicFaces: Map<string, { panelId: string; kind: AtomicFaceKind }>;
}

export type FaceNormalIssue =
  | 'too-few-vertices'
  | 'duplicate-vertices'
  | 'missing-vertex'
  | 'non-finite-vertex'
  | 'degenerate';

export interface FaceNormalResult {
  faceId: string;
  status: 'valid' | 'invalid';
  normal: Vec3 | null;
  area: number | null;
  issue?: FaceNormalIssue;
}

function edgeKey(a: string, b: string): string {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

/** Rebuild membership index from detected planar faces. */
export function buildFaceTopology(model: OrigamiModel): FaceTopology {
  const vertexFaces = new Map<string, string[]>();
  const edgeFaces = new Map<string, string[]>();
  const creaseFaces = new Map<string, string[]>();
  const atomicFaces = new Map<string, { panelId: string; kind: AtomicFaceKind }>();

  for (const face of model.faces.values()) {
    for (const vid of face.vertexIds) {
      const arr = vertexFaces.get(vid) ?? [];
      if (!arr.includes(face.id)) arr.push(face.id);
      vertexFaces.set(vid, arr);
    }
    for (let i = 0; i < face.vertexIds.length; i++) {
      const a = face.vertexIds[i];
      const b = face.vertexIds[(i + 1) % face.vertexIds.length];
      if (a !== b) {
        const key = edgeKey(a, b);
        const adjacent = edgeFaces.get(key) ?? [];
        if (!adjacent.includes(face.id)) adjacent.push(face.id);
        edgeFaces.set(key, adjacent);
      }
      for (const c of model.creases.values()) {
        if (edgeKey(c.v1, c.v2) === edgeKey(a, b)) {
          const arr = creaseFaces.get(c.id) ?? [];
          if (!arr.includes(face.id)) arr.push(face.id);
          creaseFaces.set(c.id, arr);
        }
      }
    }
    if (face.panelId && face.atomicKind) {
      atomicFaces.set(face.id, { panelId: face.panelId, kind: face.atomicKind });
    }
  }

  return { vertexFaces, edgeFaces, creaseFaces, atomicFaces };
}

/** Compute one oriented local normal from face winding and vertex positions. */
export function computeFaceNormal(
  face: Pick<Face, 'id' | 'vertexIds'>,
  vertices: ReadonlyMap<string, Vec3>,
): FaceNormalResult {
  const invalid = (issue: FaceNormalIssue): FaceNormalResult => ({
    faceId: face.id,
    status: 'invalid',
    normal: null,
    area: null,
    issue,
  });
  if (face.vertexIds.length < 3) return invalid('too-few-vertices');
  if (new Set(face.vertexIds).size !== face.vertexIds.length) return invalid('duplicate-vertices');
  const points: Vec3[] = [];
  for (const vertexId of face.vertexIds) {
    const point = vertices.get(vertexId);
    if (!point) return invalid('missing-vertex');
    if (!point.every(Number.isFinite)) return invalid('non-finite-vertex');
    points.push(point);
  }

  let nx = 0;
  let ny = 0;
  let nz = 0;
  let scale = 0;
  for (let i = 0; i < points.length; i++) {
    const current = points[i];
    const next = points[(i + 1) % points.length];
    nx += (current[1] - next[1]) * (current[2] + next[2]);
    ny += (current[2] - next[2]) * (current[0] + next[0]);
    nz += (current[0] - next[0]) * (current[1] + next[1]);
    scale = Math.max(scale, Math.hypot(
      current[0] - points[0][0],
      current[1] - points[0][1],
      current[2] - points[0][2],
    ));
  }
  const twiceArea = Math.hypot(nx, ny, nz);
  if (!Number.isFinite(twiceArea) || twiceArea <= Math.max(scale * scale * 1e-12, 1e-24)) {
    return invalid('degenerate');
  }
  return {
    faceId: face.id,
    status: 'valid',
    normal: [nx / twiceArea, ny / twiceArea, nz / twiceArea],
    area: twiceArea / 2,
  };
}

/** Recompute local normals; a supplied folded-position map must cover every face vertex. */
export function computeLocalFaceNormals(
  model: OrigamiModel,
  positions?: ReadonlyMap<string, Vec3>,
  perFacePositions?: ReadonlyMap<string, ReadonlyMap<string, Vec3>>,
): Map<string, FaceNormalResult> {
  const localPositions = positions ?? new Map(
    Array.from(model.vertices.values(), (vertex) => [vertex.id, [vertex.x, vertex.y, 0] as Vec3] as const),
  );
  return new Map(Array.from(model.faces.values(), (face) => [
    face.id,
    computeFaceNormal(face, perFacePositions
      ? perFacePositions.get(face.id) ?? new Map<string, Vec3>()
      : localPositions),
  ]));
}

/** Signed angle from normal A to B about the directed A-to-B hinge axis. */
export function signedDihedralRad(normalA: Vec3, normalB: Vec3, directedAxis: Vec3): number | null {
  const normA = Math.hypot(...normalA);
  const normB = Math.hypot(...normalB);
  const normAxis = Math.hypot(...directedAxis);
  if (
    !Number.isFinite(normA) || !Number.isFinite(normB) || !Number.isFinite(normAxis)
    || normA < 1e-12 || normB < 1e-12 || normAxis < 1e-12
  ) return null;
  const a: Vec3 = [normalA[0] / normA, normalA[1] / normA, normalA[2] / normA];
  const b: Vec3 = [normalB[0] / normB, normalB[1] / normB, normalB[2] / normB];
  const axis: Vec3 = [
    directedAxis[0] / normAxis,
    directedAxis[1] / normAxis,
    directedAxis[2] / normAxis,
  ];
  const crossX = a[1] * b[2] - a[2] * b[1];
  const crossY = a[2] * b[0] - a[0] * b[2];
  const crossZ = a[0] * b[1] - a[1] * b[0];
  const sine = axis[0] * crossX + axis[1] * crossY + axis[2] * crossZ;
  const cosine = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  return Math.atan2(sine, cosine);
}

/** Assign panelId on each face from vertex layer membership (majority vote). */
export function syncFacePanelsFromLayers(model: OrigamiModel): void {
  for (const face of model.faces.values()) {
    const counts = new Map<string, number>();
    for (const vid of face.vertexIds) {
      const lid = model.layerOfVertex(vid);
      if (!lid) continue;
      counts.set(lid, (counts.get(lid) ?? 0) + 1);
    }
    let best: string | undefined;
    let bestN = 0;
    for (const [lid, n] of counts) {
      if (n > bestN) {
        bestN = n;
        best = lid;
      }
    }
    if (best && bestN >= Math.ceil(face.vertexIds.length / 2)) {
      face.panelId = best;
    }
  }
}

/**
 * Tag exactly one detected face as the atomic panel for a primitive shape.
 * Triangle / hex / etc. must map to a single logical face id.
 */
export function tagAtomicFace(
  model: OrigamiModel,
  vertexIds: string[],
  panelId: string,
  kind: AtomicFaceKind,
): string | null {
  const want = new Set(vertexIds);
  let match: Face | null = null;
  for (const f of model.faces.values()) {
    if (f.vertexIds.length !== vertexIds.length) continue;
    if (f.vertexIds.every((id) => want.has(id))) {
      match = f;
      break;
    }
  }
  if (!match) return null;

  for (const f of model.faces.values()) {
    if (f.panelId === panelId && f.atomicKind && f.id !== match.id) {
      f.atomicKind = undefined;
    }
  }

  match.panelId = panelId;
  match.atomicKind = kind;
  return match.id;
}

export function facesForVertex(topology: FaceTopology, vertexId: string): string[] {
  return topology.vertexFaces.get(vertexId) ?? [];
}

export function facesForCrease(topology: FaceTopology, creaseId: string): string[] {
  return topology.creaseFaces.get(creaseId) ?? [];
}

export function facesForEdge(topology: FaceTopology, vertexAId: string, vertexBId: string): string[] {
  return topology.edgeFaces.get(edgeKey(vertexAId, vertexBId)) ?? [];
}
