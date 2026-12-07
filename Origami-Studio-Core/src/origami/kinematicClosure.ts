import * as THREE from 'three';
import { OrigamiModel } from './OrigamiModel';
import type { ClosedLoopWeld } from './types';

export interface BfsFoldTree {
  rootFaceId: string;
  /** child face → parent face + shared hinge vertices */
  parent: Map<string, {
    parentFaceId: string;
    v1: string;
    v2: string;
    creaseId?: string;
    foldAngle?: number;
  }>;
  children: Map<string, string[]>;
  transforms: Map<string, THREE.Matrix4>;
  /** First BFS face that places each vertex — used for subtree selection. */
  vertexFace: Map<string, string>;
  /** All face-adjacency hinges, including edges omitted from the BFS tree. */
  hinges?: BfsFoldHinge[];
}

export interface BfsFoldHinge {
  faceAId: string;
  faceBId: string;
  creaseId: string;
  v1: string;
  v2: string;
  foldAngle: number;
}

export interface FundamentalCycleEdge {
  fromFaceId: string;
  toFaceId: string;
  creaseId: string;
  v1: string;
  v2: string;
  kind: 'tree' | 'non-tree';
  /** Direction relative to the matching BfsFoldHinge faceAId → faceBId. */
  orientation: 1 | -1;
}

export interface FundamentalFoldCycle {
  id: string;
  closingCreaseId: string;
  facePath: string[];
  edges: FundamentalCycleEdge[];
}

export interface StructuralKinematicInvariant {
  kind: 'rigid-face-transform' | 'tree-hinge-rotation';
  faceIds: string[];
  vertexIds: string[];
  creaseId?: string;
  proofRule: string;
}

export interface ClosureHingeResidual {
  creaseId: string;
  faceAId: string;
  faceBId: string;
  v1: string;
  v2: string;
  kind: 'tree' | 'non-tree';
  targetAngle: number;
  actualAngle: number;
  signedResidual: number;
  residual: number;
  status: 'within-tolerance' | 'failed';
}

export interface SharedVertexResidual {
  vertexId: string;
  gap: number;
  /** Face ids correspond to the anchor and each delta entry, in order. */
  faceIds: string[];
  /** Coordinate deltas from the first incident face to every other incident face. */
  deltas: Array<[number, number, number]>;
  status: 'within-tolerance' | 'failed';
}

export interface ClosureResidualComponent {
  index: number;
  kind: 'weld-endpoint' | 'shared-vertex' | 'non-tree-hinge-angle';
  sourceId: string;
  component: 'x' | 'y' | 'z' | 'angle';
  value: number;
  faceIds?: [string, string];
  vertexIds?: [string, string];
  structuralProof?: {
    kind: 'tree-hinge-path';
    vertexId: string;
    facePath: string[];
    creaseIds: string[];
  };
}

export interface ClosureAuditReport {
  status: 'measured-constraints-satisfied' | 'failed';
  weldTolerance: number;
  hingeAngleTolerance: number;
  welds: WeldClosureResidual[];
  hinges: ClosureHingeResidual[];
  sharedVertices: SharedVertexResidual[];
  /** Ordered as weld XYZ, shared-vertex XYZ, then non-tree hinge-angle residuals. */
  residualVector: number[];
  /** Stable provenance for every scalar in residualVector; no geometric rematching. */
  residualComponents: ClosureResidualComponent[];
  /** Identities guaranteed by rigid-face transforms and spanning-tree propagation. */
  structuralInvariants: StructuralKinematicInvariant[];
  /** Fundamental cycle basis of the face-adjacency graph relative to the fold tree. */
  fundamentalCycles: FundamentalFoldCycle[];
  maxWeldGap: number;
  maxHingeResidual: number;
  maxSharedVertexGap: number;
  notMeasured: string[];
}

export const WELD_CLOSURE_TOL = 1e-6;
export const HINGE_ANGLE_TOL = 1e-6;

export interface WeldClosureResidual {
  weldId: string;
  v1: string;
  v2: string;
  gap: number;
  delta: [number, number, number];
  status: 'within-tolerance' | 'failed';
  reason?: 'missing-position' | 'non-finite-position' | 'gap-exceeds-tolerance';
}

/** Pairwise endpoint check only; all-within-tolerance is not a mechanism closure certificate. */
export interface WeldClosureReport {
  /** Pairwise positional weld result only; this is not a mechanism closure certificate. */
  status: 'all-within-tolerance' | 'failed';
  tolerance: number;
  maxGap: number;
  welds: WeldClosureResidual[];
}

export function weldClosureFailureMessage(report?: WeldClosureReport): string | null {
  if (!report || report.status !== 'failed') return null;
  const failedCount = report.welds.filter((weld) => weld.status === 'failed').length;
  const maxGap = Number.isFinite(report.maxGap) ? report.maxGap.toExponential(3) : String(report.maxGap);
  return `Fold-time weld gap check failed (${failedCount}/${report.welds.length} pairs); max gap ${maxGap}, tolerance ${report.tolerance.toExponential(3)}.`;
}

/** Minimum rotation about `axis` (through `axisOrigin`) aligning `from` toward `to`. */
function rotationAboutAxis(
  from: THREE.Vector3,
  to: THREE.Vector3,
  axisOrigin: THREE.Vector3,
  axisDir: THREE.Vector3,
): THREE.Matrix4 {
  const a = axisDir.clone().normalize();
  const project = (p: THREE.Vector3) => {
    const d = p.clone().sub(axisOrigin);
    const t = d.dot(a);
    return axisOrigin.clone().add(a.clone().multiplyScalar(t));
  };
  const perp = (p: THREE.Vector3) => p.clone().sub(project(p));
  const f = perp(from);
  const t = perp(to);
  if (f.lengthSq() < 1e-14 || t.lengthSq() < 1e-14) {
    return new THREE.Matrix4();
  }
  f.normalize();
  t.normalize();
  const cross = new THREE.Vector3().crossVectors(f, t);
  const sin = cross.dot(a);
  const cos = f.dot(t);
  const angle = Math.atan2(sin, cos);
  const t1 = new THREE.Matrix4().makeTranslation(-axisOrigin.x, -axisOrigin.y, -axisOrigin.z);
  const t2 = new THREE.Matrix4().makeTranslation(axisOrigin.x, axisOrigin.y, axisOrigin.z);
  const rot = new THREE.Matrix4().makeRotationAxis(a, angle);
  return new THREE.Matrix4().multiply(t2).multiply(rot).multiply(t1);
}

function collectSubtree(faceId: string, children: Map<string, string[]>): Set<string> {
  const out = new Set<string>();
  const stack = [faceId];
  while (stack.length) {
    const f = stack.pop()!;
    if (out.has(f)) continue;
    out.add(f);
    for (const c of children.get(f) ?? []) stack.push(c);
  }
  return out;
}

function pos3(
  vid: string,
  tree: BfsFoldTree,
  model: OrigamiModel,
): THREE.Vector3 | null {
  const f = tree.vertexFace.get(vid);
  const T = f ? tree.transforms.get(f) : null;
  const v = model.getVertex(vid);
  if (!T || !v) return null;
  return new THREE.Vector3(v.x, v.y, 0).applyMatrix4(T);
}

function isFinitePoint(point: THREE.Vector3 | null): point is THREE.Vector3 {
  return point !== null
    && Number.isFinite(point.x)
    && Number.isFinite(point.y)
    && Number.isFinite(point.z);
}

export function measureWeldClosure(
  welds: ClosedLoopWeld[],
  tree: BfsFoldTree,
  model: OrigamiModel,
): WeldClosureReport {
  const residuals = welds.map((weld): WeldClosureResidual => {
    const master = pos3(weld.v1, tree, model);
    const slave = pos3(weld.v2, tree, model);
    if (!master || !slave) {
      return {
        weldId: weld.id,
        v1: weld.v1,
        v2: weld.v2,
        gap: Infinity,
        delta: [Infinity, Infinity, Infinity],
        status: 'failed',
        reason: 'missing-position',
      };
    }
    if (!isFinitePoint(master) || !isFinitePoint(slave)) {
      return {
        weldId: weld.id,
        v1: weld.v1,
        v2: weld.v2,
        gap: Infinity,
        delta: [Infinity, Infinity, Infinity],
        status: 'failed',
        reason: 'non-finite-position',
      };
    }
    const gap = master.distanceTo(slave);
    if (!Number.isFinite(gap)) {
      return {
        weldId: weld.id,
        v1: weld.v1,
        v2: weld.v2,
        gap: Infinity,
        delta: [Infinity, Infinity, Infinity],
        status: 'failed',
        reason: 'non-finite-position',
      };
    }
    const delta: [number, number, number] = [
      slave.x - master.x,
      slave.y - master.y,
      slave.z - master.z,
    ];
    return {
      weldId: weld.id,
      v1: weld.v1,
      v2: weld.v2,
      gap,
      delta,
      status: gap <= WELD_CLOSURE_TOL ? 'within-tolerance' : 'failed',
      reason: gap <= WELD_CLOSURE_TOL ? undefined : 'gap-exceeds-tolerance',
    };
  });
  const maxGap = residuals.reduce((max, residual) => Math.max(max, residual.gap), 0);
  return {
    status: residuals.every((residual) => residual.status === 'within-tolerance')
      ? 'all-within-tolerance'
      : 'failed',
    tolerance: WELD_CLOSURE_TOL,
    maxGap,
    welds: residuals,
  };
}

function faceNormal(
  model: OrigamiModel,
  tree: BfsFoldTree,
  faceId: string,
): THREE.Vector3 | null {
  const face = model.faces.get(faceId);
  const transform = tree.transforms.get(faceId);
  if (!face || !transform || face.vertexIds.length < 3) return null;
  const vertices = face.vertexIds.map((id) => model.getVertex(id));
  if (vertices.some((vertex) => !vertex)) return null;
  const points = vertices.map((vertex) => (
    new THREE.Vector3(vertex!.x, vertex!.y, 0).applyMatrix4(transform)
  ));
  if (points.some((point) => !isFinitePoint(point))) return null;
  for (let i = 1; i < points.length - 1; i++) {
    const normal = new THREE.Vector3().crossVectors(
      new THREE.Vector3().subVectors(points[i], points[0]),
      new THREE.Vector3().subVectors(points[i + 1], points[0]),
    );
    if (Number.isFinite(normal.lengthSq()) && normal.lengthSq() >= 1e-14) {
      return normal.normalize();
    }
  }
  return null;
}

function signedHingeAngle(
  model: OrigamiModel,
  tree: BfsFoldTree,
  hinge: BfsFoldHinge,
): number | null {
  const normalA = faceNormal(model, tree, hinge.faceAId);
  const normalB = faceNormal(model, tree, hinge.faceBId);
  const v1 = model.getVertex(hinge.v1);
  const v2 = model.getVertex(hinge.v2);
  const transformA = tree.transforms.get(hinge.faceAId);
  if (!normalA || !normalB || !v1 || !v2 || !transformA) return null;
  const a = new THREE.Vector3(v1.x, v1.y, 0).applyMatrix4(transformA);
  const b = new THREE.Vector3(v2.x, v2.y, 0).applyMatrix4(transformA);
  const axis = b.sub(a);
  if (!Number.isFinite(axis.lengthSq()) || axis.lengthSq() < 1e-14) return null;
  axis.normalize();
  return Math.atan2(
    axis.dot(new THREE.Vector3().crossVectors(normalA, normalB)),
    THREE.MathUtils.clamp(normalA.dot(normalB), -1, 1),
  );
}

function measureSharedVertices(
  model: OrigamiModel,
  tree: BfsFoldTree,
): SharedVertexResidual[] {
  const positions = new Map<string, Array<{ faceId: string; point: THREE.Vector3 }>>();
  for (const face of model.faces.values()) {
    const transform = tree.transforms.get(face.id);
    if (!transform) continue;
    for (const vertexId of face.vertexIds) {
      const vertex = model.getVertex(vertexId);
      if (!vertex) continue;
      const point = new THREE.Vector3(vertex.x, vertex.y, 0).applyMatrix4(transform);
      const incident = positions.get(vertexId) ?? [];
      incident.push({ faceId: face.id, point });
      positions.set(vertexId, incident);
    }
  }
  return Array.from(positions, ([vertexId, incidents]) => {
    const points = incidents.map(({ point }) => point);
    let gap = 0;
    for (let i = 0; i < points.length; i++) {
      for (let j = i + 1; j < points.length; j++) {
        const distance = points[i].distanceTo(points[j]);
        gap = Number.isFinite(distance) ? Math.max(gap, distance) : Infinity;
      }
    }
    const status: SharedVertexResidual['status'] =
      gap <= WELD_CLOSURE_TOL ? 'within-tolerance' : 'failed';
    const anchor = points[0]!;
    const deltas = points.slice(1).map((point): [number, number, number] => {
      const delta: [number, number, number] = [
        point.x - anchor.x,
        point.y - anchor.y,
        point.z - anchor.z,
      ];
      return delta.every(Number.isFinite) ? delta : [Infinity, Infinity, Infinity];
    });
    return {
      vertexId,
      gap,
      faceIds: incidents.map(({ faceId }) => faceId),
      deltas,
      status,
    };
  }).filter((residual) => residual.gap > 0 || (positions.get(residual.vertexId)?.length ?? 0) > 1);
}

function treeVertexPathProof(
  tree: BfsFoldTree,
  startFaceId: string,
  endFaceId: string,
  vertexId: string,
): ClosureResidualComponent['structuralProof'] {
  const queue: Array<{ faceId: string; facePath: string[]; creaseIds: string[] }> = [{
    faceId: startFaceId,
    facePath: [startFaceId],
    creaseIds: [],
  }];
  const visited = new Set([startFaceId]);
  while (queue.length > 0) {
    const current = queue.shift()!;
    if (current.faceId === endFaceId) {
      return {
        kind: 'tree-hinge-path',
        vertexId,
        facePath: current.facePath,
        creaseIds: current.creaseIds,
      };
    }
    const parent = tree.parent.get(current.faceId);
    const neighbors = [
      ...(parent
        ? [{
          faceId: parent.parentFaceId,
          v1: parent.v1,
          v2: parent.v2,
          creaseId: parent.creaseId,
        }]
        : []),
      ...(tree.children.get(current.faceId) ?? []).flatMap((childFaceId) => {
        const edge = tree.parent.get(childFaceId);
        return edge
          ? [{
            faceId: childFaceId,
            v1: edge.v1,
            v2: edge.v2,
            creaseId: edge.creaseId,
          }]
          : [];
      }),
    ];
    for (const neighbor of neighbors) {
      if (
        visited.has(neighbor.faceId)
        || (neighbor.v1 !== vertexId && neighbor.v2 !== vertexId)
      ) continue;
      visited.add(neighbor.faceId);
      queue.push({
        faceId: neighbor.faceId,
        facePath: [...current.facePath, neighbor.faceId],
        creaseIds: neighbor.creaseId
          ? [...current.creaseIds, neighbor.creaseId]
          : current.creaseIds,
      });
    }
  }
  return undefined;
}

interface FundamentalCycleResult {
  cycles: FundamentalFoldCycle[];
  unresolvedCreaseIds: string[];
}

function fundamentalCycles(tree: BfsFoldTree): FundamentalCycleResult {
  if (!tree.hinges) return { cycles: [], unresolvedCreaseIds: [] };
  const treeAdjacency = new Map<string, Array<{
    faceId: string;
    v1: string;
    v2: string;
    creaseId: string;
  }>>();
  for (const [childFaceId, edge] of tree.parent) {
    if (!edge.creaseId) continue;
    const parentEdges = treeAdjacency.get(edge.parentFaceId) ?? [];
    parentEdges.push({
      faceId: childFaceId,
      v1: edge.v1,
      v2: edge.v2,
      creaseId: edge.creaseId,
    });
    treeAdjacency.set(edge.parentFaceId, parentEdges);
    const childEdges = treeAdjacency.get(childFaceId) ?? [];
    childEdges.push({
      faceId: edge.parentFaceId,
      v1: edge.v1,
      v2: edge.v2,
      creaseId: edge.creaseId,
    });
    treeAdjacency.set(childFaceId, childEdges);
  }

  const nonTreeHinges = tree.hinges
    .filter((hinge) => (
      tree.parent.get(hinge.faceBId)?.parentFaceId !== hinge.faceAId
      && tree.parent.get(hinge.faceAId)?.parentFaceId !== hinge.faceBId
    ))
    .sort((a, b) =>
      a.creaseId.localeCompare(b.creaseId)
      || a.faceAId.localeCompare(b.faceAId)
      || a.faceBId.localeCompare(b.faceBId));

  const cycles: FundamentalFoldCycle[] = [];
  const unresolvedCreaseIds: string[] = [];
  for (const closingHinge of nonTreeHinges) {
    const queue = [closingHinge.faceAId];
    const visited = new Set(queue);
    const previous = new Map<string, {
      faceId: string;
      creaseId: string;
      v1: string;
      v2: string;
    }>();
    while (queue.length > 0 && !visited.has(closingHinge.faceBId)) {
      const currentFaceId = queue.shift()!;
      for (const edge of treeAdjacency.get(currentFaceId) ?? []) {
        if (visited.has(edge.faceId)) continue;
        visited.add(edge.faceId);
        previous.set(edge.faceId, {
          faceId: currentFaceId,
          creaseId: edge.creaseId,
          v1: edge.v1,
          v2: edge.v2,
        });
        queue.push(edge.faceId);
      }
    }
    if (!visited.has(closingHinge.faceBId)) {
      unresolvedCreaseIds.push(closingHinge.creaseId);
      continue;
    }

    const reversedPath: Array<{
      fromFaceId: string;
      toFaceId: string;
      creaseId: string;
      v1: string;
      v2: string;
    }> = [];
    let currentFaceId = closingHinge.faceBId;
    while (currentFaceId !== closingHinge.faceAId) {
      const edge = previous.get(currentFaceId);
      if (!edge) {
        unresolvedCreaseIds.push(closingHinge.creaseId);
        break;
      }
      reversedPath.push({
        fromFaceId: edge.faceId,
        toFaceId: currentFaceId,
        creaseId: edge.creaseId,
        v1: edge.v1,
        v2: edge.v2,
      });
      currentFaceId = edge.faceId;
    }
    if (currentFaceId !== closingHinge.faceAId) continue;

    const pathEdges: FundamentalCycleEdge[] = [];
    let pathIsComplete = true;
    for (const edge of reversedPath.reverse()) {
      const hinge = tree.hinges!.find((candidate) =>
        candidate.creaseId === edge.creaseId
        && (
          (candidate.faceAId === edge.fromFaceId && candidate.faceBId === edge.toFaceId)
          || (candidate.faceBId === edge.fromFaceId && candidate.faceAId === edge.toFaceId)
        ));
      if (!hinge) {
        pathIsComplete = false;
        break;
      }
      pathEdges.push({
        ...edge,
        kind: 'tree',
        orientation: hinge.faceAId === edge.fromFaceId ? 1 : -1,
      });
    }
    if (!pathIsComplete) {
      unresolvedCreaseIds.push(closingHinge.creaseId);
      continue;
    }
    const closingHingeEdge: FundamentalCycleEdge = {
      fromFaceId: closingHinge.faceBId,
      toFaceId: closingHinge.faceAId,
      creaseId: closingHinge.creaseId,
      v1: closingHinge.v1,
      v2: closingHinge.v2,
      kind: 'non-tree',
      orientation: -1,
    };
    cycles.push({
      id: `${closingHinge.creaseId}|${closingHinge.faceAId}|${closingHinge.faceBId}`,
      closingCreaseId: closingHinge.creaseId,
      facePath: [
        closingHinge.faceAId,
        ...pathEdges.map((edge) => edge.toFaceId),
        closingHinge.faceAId,
      ],
      edges: [...pathEdges, closingHingeEdge],
    });
  }
  return {
    cycles,
    unresolvedCreaseIds: [...new Set(unresolvedCreaseIds)].sort(),
  };
}

/** Independently checks the supplied face transforms without modifying them. */
export function auditClosure(
  model: OrigamiModel,
  tree: BfsFoldTree,
  welds: Iterable<ClosedLoopWeld> = model.closedLoopWelds.values(),
): ClosureAuditReport {
  const weldReport = measureWeldClosure(
    Array.from(welds).filter((weld) => weld.enabled),
    tree,
    model,
  );
  const hinges: ClosureHingeResidual[] = [];
  const availableHinges = tree.hinges ?? [];
  for (const hinge of availableHinges) {
    const angle = signedHingeAngle(model, tree, hinge);
    const parent = tree.parent.get(hinge.faceBId);
    const reverseParent = tree.parent.get(hinge.faceAId);
    const isForwardTreeEdge = parent?.parentFaceId === hinge.faceAId;
    const isReverseTreeEdge = reverseParent?.parentFaceId === hinge.faceBId;
    const kind = isForwardTreeEdge || isReverseTreeEdge
      ? 'tree'
      : 'non-tree';
    const targetAngle = hinge.foldAngle;
    const actualAngle = angle === null ? Infinity : angle;
    const angleDelta = angle === null ? Infinity : angle - targetAngle;
    const signedResidual = Number.isFinite(angleDelta)
      ? Math.atan2(Math.sin(angleDelta), Math.cos(angleDelta))
      : Infinity;
    const residual = Math.abs(signedResidual);
    hinges.push({
      creaseId: hinge.creaseId,
      faceAId: hinge.faceAId,
      faceBId: hinge.faceBId,
      v1: hinge.v1,
      v2: hinge.v2,
      kind,
      targetAngle,
      actualAngle,
      signedResidual,
      residual,
      status: residual <= HINGE_ANGLE_TOL ? 'within-tolerance' : 'failed',
    });
  }
  const sharedVertices = measureSharedVertices(model, tree);
  const maxHingeResidual = hinges.reduce((max, hinge) => Math.max(max, hinge.residual), 0);
  const maxSharedVertexGap = sharedVertices.reduce((max, vertex) => Math.max(max, vertex.gap), 0);
  const residualVector = [
    ...weldReport.welds.flatMap((weld) => weld.delta),
    ...sharedVertices.flatMap((vertex) => vertex.deltas.flat()),
    ...hinges
      .filter((hinge) => hinge.kind === 'non-tree')
      .map((hinge) => hinge.signedResidual),
  ];
  const residualComponents: ClosureResidualComponent[] = [];
  const coordinateNames = ['x', 'y', 'z'] as const;
  for (const weld of weldReport.welds) {
    for (let component = 0; component < 3; component++) {
      residualComponents.push({
        index: residualComponents.length,
        kind: 'weld-endpoint',
        sourceId: weld.weldId,
        component: coordinateNames[component]!,
        value: weld.delta[component]!,
        vertexIds: [weld.v1, weld.v2],
      });
    }
  }
  for (const shared of sharedVertices) {
    for (let deltaIndex = 0; deltaIndex < shared.deltas.length; deltaIndex++) {
      const delta = shared.deltas[deltaIndex]!;
      const faceIds: [string, string] = [
        shared.faceIds[0]!,
        shared.faceIds[deltaIndex + 1]!,
      ];
      const structuralProof = treeVertexPathProof(
        tree,
        faceIds[0],
        faceIds[1],
        shared.vertexId,
      );
      for (let component = 0; component < 3; component++) {
        residualComponents.push({
          index: residualComponents.length,
          kind: 'shared-vertex',
          sourceId: shared.vertexId,
          component: coordinateNames[component]!,
          value: delta[component]!,
          faceIds,
          vertexIds: [shared.vertexId, shared.vertexId],
          ...(structuralProof ? { structuralProof } : {}),
        });
      }
    }
  }
  for (const hinge of hinges) {
    if (hinge.kind !== 'non-tree') continue;
    residualComponents.push({
      index: residualComponents.length,
      kind: 'non-tree-hinge-angle',
      sourceId: hinge.creaseId,
      component: 'angle',
      value: hinge.signedResidual,
      faceIds: [hinge.faceAId, hinge.faceBId],
      vertexIds: [hinge.v1, hinge.v2],
    });
  }
  const cycleReport = fundamentalCycles(tree);
  if (
    residualComponents.length !== residualVector.length
    || residualComponents.some((entry, index) =>
      entry.index !== index || entry.value !== residualVector[index])
  ) {
    throw new Error('Closure residual provenance no longer matches the residual vector ordering.');
  }
  const failed = weldReport.status === 'failed'
    || hinges.some((hinge) => hinge.status === 'failed')
    || sharedVertices.some((vertex) => vertex.status === 'failed')
    || cycleReport.unresolvedCreaseIds.length > 0;
  const structuralInvariants: StructuralKinematicInvariant[] = [
    ...Array.from(model.faces.values())
      .filter((face) => tree.transforms.has(face.id))
      .map((face) => ({
        kind: 'rigid-face-transform' as const,
        faceIds: [face.id],
        vertexIds: [...face.vertexIds],
        proofRule: 'Every vertex of the face is transformed by the same rigid pose.',
      })),
    ...Array.from(tree.parent, ([childFaceId, edge]) => ({
      kind: 'tree-hinge-rotation' as const,
      faceIds: [edge.parentFaceId, childFaceId],
      vertexIds: [edge.v1, edge.v2],
      ...(edge.creaseId ? { creaseId: edge.creaseId } : {}),
      proofRule: 'The child pose is generated by rotating about the shared tree-hinge line.',
    })),
  ];
  return {
    status: failed ? 'failed' : 'measured-constraints-satisfied',
    weldTolerance: WELD_CLOSURE_TOL,
    hingeAngleTolerance: HINGE_ANGLE_TOL,
    welds: weldReport.welds,
    hinges,
    sharedVertices,
    residualVector,
    residualComponents,
    structuralInvariants,
    fundamentalCycles: cycleReport.cycles,
    maxWeldGap: weldReport.maxGap,
    maxHingeResidual,
    maxSharedVertexGap,
    notMeasured: [
      ...(tree.hinges ? [] : ['tree/non-tree hinge angles (hinge adjacency was not supplied)']),
      ...(cycleReport.unresolvedCreaseIds.length > 0
        ? [`fundamental cycle path unavailable for creases: ${cycleReport.unresolvedCreaseIds.join(', ')}`]
        : []),
      'panel metric distortion',
      'global mechanism closure beyond the supplied hinges and welds',
    ],
  };
}

export function closureAuditFailureMessage(report?: ClosureAuditReport): string | null {
  if (!report || report.status !== 'failed') return null;
  const failedWelds = report.welds.filter((weld) => weld.status === 'failed');
  if (failedWelds.length > 0) {
    return `Fold-time weld gap check failed (${failedWelds.length}/${report.welds.length} pairs); max gap ${report.maxWeldGap.toExponential(3)}, tolerance ${report.weldTolerance.toExponential(3)}.`;
  }
  return `Closure audit failed (max weld gap ${report.maxWeldGap.toExponential(3)}, max hinge-angle residual ${report.maxHingeResidual.toExponential(3)} rad, max shared-vertex gap ${report.maxSharedVertexGap.toExponential(3)}).`;
}

/**
 * Apply the existing revolute subtree rotations (no vertex teleport / panel stretch),
 * then report each weld's final positional gap. This does not certify all mechanism loops.
 */
export function applyRigidWeldClosure(
  model: OrigamiModel,
  tree: BfsFoldTree,
  welds: Iterable<ClosedLoopWeld>,
): WeldClosureReport {
  const activeWelds = Array.from(welds).filter((weld) => weld.enabled);
  for (const w of activeWelds) {
    const f1 = tree.vertexFace.get(w.v1);
    const f2 = tree.vertexFace.get(w.v2);
    if (!f1 || !f2 || f1 === f2) continue;

    const pMaster = pos3(w.v1, tree, model);
    const pSlave = pos3(w.v2, tree, model);
    if (!isFinitePoint(pMaster) || !isFinitePoint(pSlave)) continue;
    if (pMaster.distanceTo(pSlave) < 1e-7) continue;

    // Walk f2 up until we hit f1 or root; rotate the f2-side subtree at each hinge.
    let cur = f2;
    let guard = 0;
    while (cur !== f1 && guard++ < 64) {
      const par = tree.parent.get(cur);
      if (!par) break;
      const hinge1 = model.getVertex(par.v1);
      const hinge2 = model.getVertex(par.v2);
      if (!hinge1 || !hinge2) break;
      const Tp = tree.transforms.get(par.parentFaceId)!;
      const hp1 = new THREE.Vector3(hinge1.x, hinge1.y, 0).applyMatrix4(Tp);
      const hp2 = new THREE.Vector3(hinge2.x, hinge2.y, 0).applyMatrix4(Tp);
      const axis = new THREE.Vector3().subVectors(hp2, hp1);
      if (!isFinitePoint(hp1) || !isFinitePoint(hp2) || !Number.isFinite(axis.lengthSq()) || axis.lengthSq() < 1e-14) break;

      const slaveNow = pos3(w.v2, tree, model);
      if (!isFinitePoint(slaveNow)) break;
      const delta = rotationAboutAxis(slaveNow, pMaster, hp1, axis);
      if (!delta.elements.every(Number.isFinite)) break;

      const subtree = collectSubtree(cur, tree.children);
      for (const fid of subtree) {
        const t = tree.transforms.get(fid);
        if (!t) continue;
        tree.transforms.set(fid, delta.clone().multiply(t));
      }

      const after = pos3(w.v2, tree, model);
      if (!isFinitePoint(after) || after.distanceTo(pMaster) < WELD_CLOSURE_TOL) break;
      cur = par.parentFaceId;
    }
  }
  return measureWeldClosure(activeWelds, tree, model);
}

export function vertexPositionsFromTree(
  tree: BfsFoldTree,
  model: OrigamiModel,
  faceVertexIds: Map<string, string[]>,
): Map<string, [number, number, number]> {
  const out = new Map<string, [number, number, number]>();
  for (const [faceId, vids] of faceVertexIds) {
    const T = tree.transforms.get(faceId);
    if (!T) continue;
    for (const vid of vids) {
      if (out.has(vid)) continue;
      const v = model.getVertex(vid);
      if (!v) continue;
      const p = new THREE.Vector3(v.x, v.y, 0).applyMatrix4(T);
      out.set(vid, [p.x, p.y, p.z]);
    }
  }
  return out;
}
