import { OrigamiModel } from './OrigamiModel';
import { clampFoldFractionSingularity, FOLD_F_MAX, FOLD_F_MIN } from './constraintSolver';
import { weldsActiveAtFold } from './closure';
import {
  applyRigidWeldClosure,
  auditClosure,
  type ClosureAuditReport,
  type BfsFoldTree,
  type WeldClosureReport,
  measureWeldClosure,
  closureAuditFailureMessage,
} from './kinematicClosure';
import {
  solveRigidClosure,
  type RigidClosureSolveDiagnostics,
} from './rigidClosureSolver';
import * as THREE from 'three';

/** Mid-plane geometry for one facet (used in panel–panel clearance tests). */
export interface FacePanelInfo {
  faceId: string;
  /** Logical panel / layer id when known. */
  panelId?: string;
  atomicKind?: string;
  centroid: [number, number, number];
  /** Unit normal of the mid-plane (same as top cap). */
  normal: [number, number, number];
  /** Mid-plane polygon in world coordinates. */
  midPlaneVerts: [number, number, number][];
  /** max ||v − centroid|| on the mid-plane (excludes thickness). */
  inPlaneRadius: number;
}

/** One pose along the global fold sweep for workspace analysis. */
export interface WorkspaceSample {
  fraction: number;
  position: [number, number, number];
}

/** Trajectory of a single vertex from fold 0% → 100%. */
export interface WorkspaceTrajectory {
  vertexId: string;
  samples: WorkspaceSample[];
}

export interface FoldResult {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  faceIds: string[];
  /** Per-face index range so the renderer can highlight individual faces. */
  faceRanges: { faceId: string; start: number; count: number }[];
  /**
   * 3D position of each vertex after folding (first incident facet in BFS
   * order). Used for linear actuators and analytics.
   */
  vertexPositions: Map<string, [number, number, number]>;
  /**
   * For each crease, the 3D positions of its two endpoints AFTER fold
   * propagation. Used by the 3D viewer to place actuators (motors) and to
   * render hinge-axis indicators (next turn).
   */
  creaseEndpoints: Map<string, { p1: [number, number, number]; p2: [number, number, number] }>;
  /** Per-facet mid-plane data for clearance checks. */
  facePanels: FacePanelInfo[];
  /** Pairwise weld position check only; not a complete mechanism closure certificate. */
  weldClosure?: WeldClosureReport;
  /** Read-only audit of weld, hinge-angle, and shared-vertex residuals. */
  closureAudit?: ClosureAuditReport;
  closureSolve?: RigidClosureSolveDiagnostics;
  /** Topology and pose propagation data used to construct the folded facets. */
  kinematicTree?: BfsFoldTree;
}

/**
 * Build a 3D mesh from the model's detected facets, propagating fold rotations
 * across each crease via BFS. The root facet is held flat (z = 0); each
 * neighbour is rotated about the shared crease line by `crease.foldAngle ×
 * foldFraction`. Border creases use angle 0 (rigid joint).
 *
 * Out-of-plane displacement (the "spiral lift" the user asked for) emerges
 * naturally from this propagation when the fold pattern is non-flat: as
 * neighbouring facets rotate about successive creases, downstream vertices
 * accumulate Z displacement.
 *
 * Limitation: propagation follows a BFS spanning tree of the facet adjacency
 * graph. For patterns with dependent cycles in the dual, a full
 * rigid-foldability projection would need a dedicated solver; this engine still
 * recomputes the whole mesh on every change so motors / foldFraction updates
 * stay consistent with that tree model.
 *
 * Kinematic constraints (linear actuators, Resch pleat coupling, motors) enter via
 * `OrigamiModel.effectiveFold`; global `foldFraction` is clamped to [1%, 99%] to
 * avoid singular flat/closed configurations during inverse solve.
 */
export function foldTo3D(model: OrigamiModel, foldFraction: number): FoldResult {
  return foldTo3DCore(model, foldFraction, { solveWeldClosure: true });
}

/** Raw BFS fold — no rigid weld closure (for IK constraint residuals). */
export function foldTo3DRaw(model: OrigamiModel, foldFraction: number): FoldResult {
  return foldTo3DCore(model, foldFraction, {
    applyWeldClosure: false,
    solveWeldClosure: false,
  });
}

/** Core BFS fold; subtree weld adjustment is opt-in for the existing Resch kinematic path. */
export function foldTo3DCore(
  model: OrigamiModel,
  foldFraction: number,
  opts: {
    applyWeldClosure?: boolean;
    solveWeldClosure?: boolean;
    useExactFoldAngles?: boolean;
    /** Skip render and collision geometry for solver-only residual evaluations. */
    includeMesh?: boolean;
    rootFaceId?: string;
    /** Per-pose angle values for mountain/valley creases; does not mutate the model. */
    creaseAngleOverrides?: ReadonlyMap<string, number>;
  } = {},
): FoldResult {
  for (const [creaseId, angle] of opts.creaseAngleOverrides ?? []) {
    const crease = model.getCrease(creaseId);
    if (
      !crease
      || (crease.type !== 'mountain' && crease.type !== 'valley')
      || !Number.isFinite(angle)
    ) {
      throw new Error(`Fold-angle override for "${creaseId}" must target a finite mountain or valley crease.`);
    }
  }
  if (!opts.useExactFoldAngles) {
    foldFraction = clampFoldFractionSingularity(foldFraction);
  }
  const faces = Array.from(model.faces.values());
  const empty: FoldResult = {
    positions: new Float32Array(0),
    normals: new Float32Array(0),
    indices: new Uint32Array(0),
    faceIds: [],
    faceRanges: [],
    vertexPositions: new Map(),
    creaseEndpoints: new Map(),
    facePanels: [],
  };
  if (faces.length === 0) return empty;

  // Map directed edge → crease
  const edgeToCrease = new Map<string, ReturnType<OrigamiModel['getCrease']>>();
  for (const c of model.creases.values()) {
    edgeToCrease.set(`${c.v1}-${c.v2}`, c);
    edgeToCrease.set(`${c.v2}-${c.v1}`, c);
  }

  // Build face adjacency via shared edges
  type Adj = { faceId: string; creaseId: string; v1: string; v2: string; foldAngle: number };
  const adj = new Map<string, Adj[]>();
  const hinges: NonNullable<BfsFoldTree['hinges']> = [];
  faces.forEach((f) => adj.set(f.id, []));

  for (let i = 0; i < faces.length; i++) {
    const f1 = faces[i];
    for (let j = i + 1; j < faces.length; j++) {
      const f2 = faces[j];
      let shared: [string, string] | null = null;
      outer: for (let a = 0; a < f1.vertexIds.length; a++) {
        const a1 = f1.vertexIds[a];
        const a2 = f1.vertexIds[(a + 1) % f1.vertexIds.length];
        for (let b = 0; b < f2.vertexIds.length; b++) {
          const b1 = f2.vertexIds[b];
          const b2 = f2.vertexIds[(b + 1) % f2.vertexIds.length];
          if ((a1 === b1 && a2 === b2) || (a1 === b2 && a2 === b1)) {
            shared = [a1, a2];
            break outer;
          }
        }
      }
      if (!shared) continue;
      const c = edgeToCrease.get(`${shared[0]}-${shared[1]}`);
      if (!c || c.type === 'cut') continue;
      // For border edges, the joint is rigid (angle 0); for M/V edges we use
      // the per-crease *effective* fold so motion groups override the global
      // foldFraction transparently.
      const angle =
        c.type === 'border'
          ? 0
          : opts.creaseAngleOverrides?.get(c.id)
            ?? (
              opts.useExactFoldAngles
                ? c.foldAngle
                : model.effectiveFold(c.id, foldFraction)
            );
      adj
        .get(f1.id)!
        .push({ faceId: f2.id, creaseId: c.id, v1: shared[0], v2: shared[1], foldAngle: angle });
      // Reverse traversal must apply the inverse transform about the same oriented axis.
      adj
        .get(f2.id)!
        .push({ faceId: f1.id, creaseId: c.id, v1: shared[0], v2: shared[1], foldAngle: -angle });
      hinges.push({
        faceAId: f1.id,
        faceBId: f2.id,
        creaseId: c.id,
        v1: shared[0],
        v2: shared[1],
        foldAngle: angle,
      });
    }
  }

  // Pick the face with the most neighbours as root; ties by largest area.
  function faceArea(f: { vertexIds: string[] }): number {
    let s = 0;
    for (let i = 0; i < f.vertexIds.length; i++) {
      const p1 = model.getVertex(f.vertexIds[i])!;
      const p2 = model.getVertex(f.vertexIds[(i + 1) % f.vertexIds.length])!;
      s += p1.x * p2.y - p2.x * p1.y;
    }
    return Math.abs(s) / 2;
  }
  let rootIdx = 0;
  if (opts.rootFaceId) {
    const found = faces.findIndex((f) => f.id === opts.rootFaceId);
    if (found >= 0) rootIdx = found;
  } else {
    let bestScore = -Infinity;
    for (let i = 0; i < faces.length; i++) {
      const rttBonus = faces[i].atomicKind === 'rtt-unit' ? 1e6 : 0;
      const score = rttBonus + (adj.get(faces[i].id)?.length ?? 0) * 1000 + faceArea(faces[i]);
      if (score > bestScore) {
        bestScore = score;
        rootIdx = i;
      }
    }
  }

  const transforms = new Map<string, THREE.Matrix4>();
  const parent = new Map<string, {
    parentFaceId: string;
    v1: string;
    v2: string;
    creaseId: string;
    foldAngle: number;
  }>();
  const children = new Map<string, string[]>();
  const vertexFace = new Map<string, string>();
  const visited = new Set<string>();
  const queue: { faceId: string; transform: THREE.Matrix4 }[] = [];
  const rootFaceId = faces[rootIdx].id;
  queue.push({ faceId: rootFaceId, transform: new THREE.Matrix4() });
  visited.add(rootFaceId);

  while (queue.length > 0) {
    const { faceId, transform } = queue.shift()!;
    transforms.set(faceId, transform);

    const face = faces.find((f) => f.id === faceId);
    if (face) {
      for (const vid of face.vertexIds) {
        if (!vertexFace.has(vid)) vertexFace.set(vid, faceId);
      }
    }

    const neighbors = [...(adj.get(faceId) ?? [])];
    neighbors.sort((a, b) => a.faceId.localeCompare(b.faceId));
    for (const n of neighbors) {
      if (visited.has(n.faceId)) continue;
      visited.add(n.faceId);
      parent.set(n.faceId, {
        parentFaceId: faceId,
        v1: n.v1,
        v2: n.v2,
        creaseId: n.creaseId,
        foldAngle: n.foldAngle,
      });
      const ch = children.get(faceId) ?? [];
      ch.push(n.faceId);
      children.set(faceId, ch);

      const v1 = model.getVertex(n.v1)!;
      const v2 = model.getVertex(n.v2)!;
      const p1 = new THREE.Vector3(v1.x, v1.y, 0).applyMatrix4(transform);
      const p2 = new THREE.Vector3(v2.x, v2.y, 0).applyMatrix4(transform);
      const axis = new THREE.Vector3().subVectors(p2, p1).normalize();
      const rot = new THREE.Matrix4().makeRotationAxis(axis, n.foldAngle);
      const t1 = new THREE.Matrix4().makeTranslation(-p1.x, -p1.y, -p1.z);
      const t2 = new THREE.Matrix4().makeTranslation(p1.x, p1.y, p1.z);
      const child = new THREE.Matrix4().multiply(t2).multiply(rot).multiply(t1).multiply(transform);
      queue.push({ faceId: n.faceId, transform: child });
    }
  }

  const tree: BfsFoldTree = {
    rootFaceId,
    parent,
    children,
    transforms,
    vertexFace,
    hinges,
  };

  let weldClosure: WeldClosureReport | undefined;
  let closureSolve: RigidClosureSolveDiagnostics | undefined;
  const activeWelds = weldsActiveAtFold(model, foldFraction);
  if (opts.applyWeldClosure === true) {
    if (activeWelds.length > 0) {
      weldClosure = applyRigidWeldClosure(model, tree, activeWelds);
    }
  } else if (
    activeWelds.length > 0
    && (opts.solveWeldClosure ?? true)
  ) {
    const solved = solveRigidClosure(model, tree, activeWelds);
    tree.transforms = solved.tree.transforms;
    closureSolve = solved.diagnostics;
    weldClosure = {
      status: solved.audit.welds.every((weld) => weld.status === 'within-tolerance')
        ? 'all-within-tolerance'
        : 'failed',
      tolerance: solved.audit.weldTolerance,
      maxGap: solved.audit.maxWeldGap,
      welds: solved.audit.welds,
    };
  }
  const closureAudit = auditClosure(model, tree, activeWelds);
  if (activeWelds.length > 0 && !weldClosure) {
    weldClosure = measureWeldClosure(activeWelds, tree, model);
  }

  const vertexPositions = new Map<string, [number, number, number]>();
  for (const face of faces) {
    const xform = tree.transforms.get(face.id);
    if (!xform) continue;
    for (const vid of face.vertexIds) {
      if (vertexPositions.has(vid)) continue;
      const v = model.getVertex(vid);
      if (!v) continue;
      const p = new THREE.Vector3(v.x, v.y, 0).applyMatrix4(xform);
      vertexPositions.set(vid, [p.x, p.y, p.z]);
    }
  }

  if (opts.includeMesh === false) {
    return {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      faceIds: [],
      faceRanges: [],
      vertexPositions,
      creaseEndpoints: new Map(),
      facePanels: [],
      ...(weldClosure ? { weldClosure } : {}),
      closureAudit,
      ...(closureSolve ? { closureSolve } : {}),
      kinematicTree: tree,
    };
  }

  // Build geometry — top, bottom, and side quads for each facet
  const posArr: number[] = [];
  const normArr: number[] = [];
  const indArr: number[] = [];
  const faceIds: string[] = [];
  const faceRanges: { faceId: string; start: number; count: number }[] = [];
  const facePanels: FacePanelInfo[] = [];
  const thickness = Math.max(model.thickness, 0);
  let offset = 0;

  for (const face of faces) {
    const xform = tree.transforms.get(face.id);
    if (!xform) continue;
    const ids = face.vertexIds;
    if (ids.length < 3) continue;
    const pts: THREE.Vector3[] = ids.map((id) => {
      const v = model.getVertex(id)!;
      return new THREE.Vector3(v.x, v.y, 0).applyMatrix4(xform);
    });

    // Compute robust normal via cross product of first two non-degenerate edges.
    let normal = new THREE.Vector3();
    for (let i = 1; i < pts.length - 1; i++) {
      const a = new THREE.Vector3().subVectors(pts[i], pts[0]);
      const b = new THREE.Vector3().subVectors(pts[i + 1], pts[0]);
      const n = new THREE.Vector3().crossVectors(a, b);
      if (n.lengthSq() > 1e-12) {
        normal = n.normalize();
        break;
      }
    }
    if (normal.lengthSq() < 0.5) normal.set(0, 0, 1);

    let pcx = 0;
    let pcy = 0;
    let pcz = 0;
    for (const p of pts) {
      pcx += p.x;
      pcy += p.y;
      pcz += p.z;
    }
    pcx /= pts.length;
    pcy /= pts.length;
    pcz /= pts.length;
    let inPlaneR = 0;
    for (const p of pts) {
      const d = Math.hypot(p.x - pcx, p.y - pcy, p.z - pcz);
      if (d > inPlaneR) inPlaneR = d;
    }
    const nArr: [number, number, number] = [normal.x, normal.y, normal.z];
    const mv: [number, number, number][] = pts.map((p) => [p.x, p.y, p.z]);
    facePanels.push({
      faceId: face.id,
      panelId: face.panelId,
      atomicKind: face.atomicKind,
      centroid: [pcx, pcy, pcz],
      normal: nArr,
      midPlaneVerts: mv,
      inPlaneRadius: inPlaneR,
    });

    const halfThick = thickness / 2;
    const lift = normal.clone().multiplyScalar(halfThick);
    const drop = normal.clone().multiplyScalar(-halfThick);

    const rangeStart = indArr.length;
    const baseTop = offset;

    // Top face vertices
    for (const p of pts) {
      const v = new THREE.Vector3().addVectors(p, lift);
      posArr.push(v.x, v.y, v.z);
      normArr.push(normal.x, normal.y, normal.z);
    }
    for (let i = 1; i < pts.length - 1; i++) {
      indArr.push(baseTop, baseTop + i, baseTop + i + 1);
    }

    const baseBot = baseTop + pts.length;

    // Bottom face vertices
    for (const p of pts) {
      const v = new THREE.Vector3().addVectors(p, drop);
      posArr.push(v.x, v.y, v.z);
      normArr.push(-normal.x, -normal.y, -normal.z);
    }
    for (let i = 1; i < pts.length - 1; i++) {
      indArr.push(baseBot, baseBot + i + 1, baseBot + i);
    }

    let sideOffset = baseBot + pts.length;
    // Side quads
    if (thickness > 1e-6) {
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i];
        const b = pts[(i + 1) % pts.length];
        const aTop = new THREE.Vector3().addVectors(a, lift);
        const bTop = new THREE.Vector3().addVectors(b, lift);
        const bBot = new THREE.Vector3().addVectors(b, drop);
        const aBot = new THREE.Vector3().addVectors(a, drop);
        const edge = new THREE.Vector3().subVectors(b, a);
        const sNorm = new THREE.Vector3().crossVectors(edge, normal).normalize();
        if (sNorm.lengthSq() < 0.5) sNorm.set(1, 0, 0);
        for (const v of [aTop, bTop, bBot, aBot]) {
          posArr.push(v.x, v.y, v.z);
          normArr.push(sNorm.x, sNorm.y, sNorm.z);
        }
        indArr.push(sideOffset, sideOffset + 1, sideOffset + 2);
        indArr.push(sideOffset, sideOffset + 2, sideOffset + 3);
        sideOffset += 4;
      }
    }

    offset = sideOffset;
    faceIds.push(face.id);
    faceRanges.push({
      faceId: face.id,
      start: rangeStart,
      count: indArr.length - rangeStart,
    });
  }

  // Crease 3D endpoints — lookup by membership in any visited face.
  const creaseEndpoints = new Map<string, { p1: [number, number, number]; p2: [number, number, number] }>();
  for (const c of model.creases.values()) {
    for (const f of faces) {
      const xform = tree.transforms.get(f.id);
      if (!xform) continue;
      let found = false;
      for (let i = 0; i < f.vertexIds.length; i++) {
        const a = f.vertexIds[i];
        const b = f.vertexIds[(i + 1) % f.vertexIds.length];
        if ((a === c.v1 && b === c.v2) || (a === c.v2 && b === c.v1)) {
          const va = model.getVertex(c.v1)!;
          const vb = model.getVertex(c.v2)!;
          const p1 = new THREE.Vector3(va.x, va.y, 0).applyMatrix4(xform);
          const p2 = new THREE.Vector3(vb.x, vb.y, 0).applyMatrix4(xform);
          creaseEndpoints.set(c.id, { p1: [p1.x, p1.y, p1.z], p2: [p2.x, p2.y, p2.z] });
          found = true;
          break;
        }
      }
      if (found) break;
    }
  }

  return {
    positions: new Float32Array(posArr),
    indices: new Uint32Array(indArr),
    normals: new Float32Array(normArr),
    faceIds,
    faceRanges,
    vertexPositions,
    creaseEndpoints,
    facePanels,
    ...(weldClosure ? { weldClosure } : {}),
    closureAudit,
    ...(closureSolve ? { closureSolve } : {}),
    kinematicTree: tree,
  };
}

/**
 * Vertex tracked for the workspace map: first selected vertex, otherwise the
 * pattern vertex closest to the 2D centroid (Resch unit centre when stamped at origin).
 */
export function resolveWorkspaceVertexId(
  model: OrigamiModel,
  selectedVertexIds: string[],
): string | null {
  if (selectedVertexIds.length > 0) {
    const id = selectedVertexIds[0];
    return model.getVertex(id) ? id : null;
  }
  if (model.vertices.size === 0) return null;

  let cx = 0;
  let cy = 0;
  for (const v of model.vertices.values()) {
    cx += v.x;
    cy += v.y;
  }
  const n = model.vertices.size;
  cx /= n;
  cy /= n;

  let bestId: string | null = null;
  let bestD = Infinity;
  for (const v of model.vertices.values()) {
    const d = (v.x - cx) ** 2 + (v.y - cy) ** 2;
    if (d < bestD) {
      bestD = d;
      bestId = v.id;
    }
  }
  return bestId;
}

/**
 * Sample 3D positions of `vertexId` while global `foldFraction` sweeps 0%→100%.
 * @param stepPercent Step size in percent (default 1 → 101 poses).
 */
export function sampleWorkspaceTrajectory(
  model: OrigamiModel,
  vertexId: string,
  stepPercent = 1,
): WorkspaceTrajectory {
  const samples: WorkspaceSample[] = [];
  const step = Math.max(0.1, Math.min(100, stepPercent));
  const span = FOLD_F_MAX - FOLD_F_MIN;
  const nSteps = Math.max(1, Math.round(span * 100 / step));

  for (let i = 0; i <= nSteps; i++) {
    const fraction = Math.min(FOLD_F_MAX, FOLD_F_MIN + (i * step) / 100);
    const result = foldTo3D(model, fraction);
    const weldFailure = closureAuditFailureMessage(result.closureAudit);
    if (weldFailure) throw new Error(weldFailure);
    const position = result.vertexPositions.get(vertexId);
    if (position) {
      samples.push({ fraction, position });
    }
  }

  return { vertexId, samples };
}
