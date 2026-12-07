import type { OrigamiModel } from './OrigamiModel';
import type { AssemblyContactPointPair, PointAssemblyTemplate } from './types';
import { foldUnitKinematic } from './unitKinematics';
import { foldTo3D } from './foldTo3D';
import { extractUnitRim, liftUnitRim, type LiftedUnitRim } from './unitRim';
import type { ReschUnitCount } from '../parametric/TopologyPreset';
import {
  assemblyDirections,
  estimateFoldAxis,
  icosahedronFrameField,
  identifyConnectingBorders,
  neighborUnitPairs,
  type EdgeFitMatch,
} from '../parametric/MultiUnitAssembler';
import {
  add,
  applyMat3,
  applyPose,
  cross,
  det3,
  dist,
  dot,
  isFinitePose,
  mulMat3,
  normalise,
  scale,
  sub,
  transposeMat3,
  type RigidPose,
  type Vec3,
} from './se3';
import { twoUnitChiralityMap, pairSlotIndex } from './chiralityMap';
import { kabschAlign } from './reschUnitKinematics';
import {
  findRegularPolyhedronFaceFit,
  listRegularPolyhedronFaceFits,
} from './regularPolyhedronCompatibility';

export type QSlot = `q${number}`;
export type RimSlot = 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' | QSlot;

/** Dummy slots that embed a 3-edge unit into 4- or 5-valent duals. */
export type VirtualSlot = 'v1' | 'v2';

/** edge-a/b are hinges, vertex-q is a point joint, shared-edge is explicit. */
export type ConnectionKind = 'edge-a' | 'edge-b' | 'vertex-q' | 'shared-edge' | 'virtual';

export type ConnectionSource = 'greedy-snapshot' | 'authored';

/** Verifies the authored seed graph and rigid face registration, not full-shell closure. */
export type TopologyVerification = 'unverified' | 'verified';

export interface UnitConnection {
  id: string;
  unitA: number;
  unitB: number;
  slotA: RimSlot | VirtualSlot;
  slotB: RimSlot | VirtualSlot;
  kind: ConnectionKind;
  source: ConnectionSource;
  /** True when B's endpoints are reversed relative to A. */
  flip: boolean;
  /** Second endpoint when a template adjacency is a shared q-to-q edge. */
  sharedQEdge?: {
    slotAEnd: QSlot;
    slotBEnd: QSlot;
  };
  /** Signed reference dihedral in radians; diagnostic only, never an implicit target. */
  restHingeRad?: number;
}

export interface DualKinematicConstraint {
  id: string;
  slotA: RimSlot;
  slotB: RimSlot;
  kind: 'crease-axis' | 'vertex-dual';
}

export interface PointContactLoopLayout {
  cycleVertices: Vec3[];
  edgeLength: number;
  apexRollsRad: number[];
}

export interface PointContactNetworkLayout {
  vertices: Vec3[];
  neighborsByUnit: number[][];
}

export interface ConnectionTable {
  unitCount: ReschUnitCount;
  /** Pose used to freeze greedy slots. Not a drive parameter. */
  snapshotOmegaT: number;
  snapshotAdsorb: number;
  /** Seed topology/geometry status; closure, mobility and collision are separate diagnostics. */
  verification: TopologyVerification;
  verificationNote: string;
  /** Whether the 2U seed reverses the second unit's panel-normal orientation. */
  unit1Mirrored: boolean;
  /** Whether the 2U seed flips the second unit over its central panel. */
  unit1Flipped: boolean;
  connections: UnitConnection[];
  /** Template-implied point coincidences used by collision screening, not solver constraints. */
  templateVertexContacts?: UnitConnection[];
  /** Optional exact face template used to generate this seed and its contacts. */
  pointTemplate?: PointAssemblyTemplate;
  /** Fixed local q-point correspondence for each template face. */
  templateQPointOrders?: number[][];
  /** Scale mapping reference template coordinates to the current q-rim size. */
  templateScaleFactor?: number;
  /** Distance from the template center to each fitted unit's q-face center. */
  templateFaceCenterRadii?: number[];
  /** True when each unit was fitted to a subset of its q rim; unused q points are not joints. */
  pointTemplateUsesPartialQPoints?: boolean;
  /** True when poses come from user-authored point contacts rather than a closed template. */
  pointContactSeed?: boolean;
  /** Open cyclic point-contact arrangement; units share only consecutive cycle vertices. */
  pointContactLoop?: PointContactLoopLayout;
  /** Open 3-regular point-contact arrangement; each unit uses all three q points. */
  pointContactNetwork?: PointContactNetworkLayout;
  /** Signed spherical area of each face in the point-assembly template. */
  templateFaceSolidAngles?: number[];
  templateSolidAngleTotal?: number;
  templateId?: string;
  /** Rigid or reflected placements generated for a point-only seed. */
  seedPoses?: Array<{ rotation: number[]; translation: Vec3; center: Vec3 }>;
  /** Center-panel orientation is reported as a diagnostic for 2U only. */
  twoUnitCenterPanelsParallel?: boolean;
  /** Signed dot product of the two central panel normals in the 2U seed. */
  twoUnitCenterPanelNormalDot?: number;
  /**
   * Extra bidirectional crease-axis / vertex constraints. Does not replace
   * the authored three-q-point 2U correspondences.
   */
  dualConstraints?: DualKinematicConstraint[];
  /** Odd q-vertex correspondence used by the opposed-face 2U assembly. */
  chirality?: {
    sense: 'cw' | 'ccw';
    sign: 1 | -1;
    permutation: number[];
    note: string;
  };
}

export interface IcosahedralPointAssembly {
  poses: Array<{ rotation: number[]; translation: Vec3; center: Vec3 }>;
  connections: UnitConnection[];
  templateVertexContacts: UnitConnection[];
  maxFaceFitResidual: number;
  templateId?: string;
  faceSolidAngles: number[];
  totalSolidAngle: number;
  matchedQPointCountByUnit: number[];
  usesPartialQPoints: boolean;
  /** q-point index for each face vertex in template face order; -1 means unmatched. */
  faceQPointOrders: number[][];
  templateScaleFactor: number;
  faceCenterRadii: number[];
}

const POINT_SEED_FIT_REL_TOL = 1e-8;

export function sixUnitFourQCubeContactPairs(): AssemblyContactPointPair[] {
  return [
    [2, 1, 4, 1], [2, 1, 6, 1], [4, 1, 6, 1],
    [1, 4, 4, 4], [1, 4, 6, 2], [4, 4, 6, 2],
    [2, 4, 4, 2], [2, 4, 5, 4], [4, 2, 5, 4],
    [1, 1, 4, 3], [1, 1, 5, 3], [4, 3, 5, 3],
    [2, 2, 3, 4], [2, 2, 6, 4], [3, 4, 6, 4],
    [1, 3, 3, 1], [1, 3, 6, 3], [3, 1, 6, 3],
    [2, 3, 3, 3], [2, 3, 5, 1], [3, 3, 5, 1],
    [1, 2, 3, 2], [1, 2, 5, 2], [3, 2, 5, 2],
  ].map(([unitA, pointA, unitB, pointB]) => ({
    unitA: unitA!,
    pointA: pointA!,
    unitB: unitB!,
    pointB: pointB!,
  }));
}

function meanQSide(qPoints: readonly Vec3[]): number {
  if (qPoints.length < 2) return 0;
  return qPoints.reduce((sum, point, index) =>
    sum + dist(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
}

function faceFitWithinTolerance(qPoints: readonly Vec3[], residual: number): boolean {
  const side = meanQSide(qPoints);
  return Number.isFinite(side)
    && side > 0
    && Number.isFinite(residual)
    && residual <= side * POINT_SEED_FIT_REL_TOL;
}

function unsupportedUnitNote(model: OrigamiModel): string | null {
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds) {
    return `${model.reschUnit().label} has no contiguous, ordered q1…qN assembly points.`;
  }
  const expectedCount = model.assemblyPointCount ?? model.reschUnit().rimRayCount;
  if (!Number.isInteger(expectedCount) || expectedCount < 3) {
    return `Assembly point count must be an integer of at least 3; received ${expectedCount}.`;
  }
  if (qIds.length !== expectedCount) {
    return `${model.reschUnit().label} declares ${expectedCount} rim points, `
      + `but the model provides ${qIds.length}.`;
  }
  if (model.assemblyBoundaryCreaseIds?.length) {
    const boundary = inspectAssemblyBoundary(model);
    if (!boundary.valid) return `Assembly boundary is invalid: ${boundary.message}`;
    if (qIds.some((qId) => !boundary.vertexIds.includes(qId))) {
      return 'Every registered q point must lie on the marked unit boundary loop.';
    }
  }
  return null;
}

export function extractAssemblyQPointIds(model: OrigamiModel): string[] | null {
  const indexed = [...model.vertices.values()]
    .flatMap((vertex) => {
      const match = vertex.rimRole?.match(/^q(\d+)$/);
      return match ? [{ index: Number(match[1]), id: vertex.id }] : [];
    })
    .sort((a, b) => a.index - b.index);
  if (indexed.length) {
    if (indexed.some((point, index) => point.index !== index + 1)) return null;
    return indexed.map((point) => point.id);
  }
  const rim = extractUnitRim(model);
  return rim ? rim.rays.map((ray) => ray.qId) : null;
}

export interface AssemblyBoundaryInspection {
  valid: boolean;
  message: string;
  vertexIds: string[];
  creaseIds: string[];
  edgeLengths: number[];
  turningAnglesRad: number[];
}

export function inspectAssemblyBoundary(
  model: OrigamiModel,
  creaseIds = model.assemblyBoundaryCreaseIds ?? [],
): AssemblyBoundaryInspection {
  const invalid = (message: string, vertexIds: string[] = []): AssemblyBoundaryInspection => ({
    valid: false,
    message,
    vertexIds,
    creaseIds: [],
    edgeLengths: [],
    turningAnglesRad: [],
  });
  if (creaseIds.length < 3) {
    return invalid('Select at least three boundary edges to define one closed unit perimeter.');
  }
  if (new Set(creaseIds).size !== creaseIds.length) {
    return invalid('Boundary edge selection contains duplicates.');
  }

  const adjacency = new Map<string, Array<{ vertexId: string; creaseId: string }>>();
  for (const creaseId of creaseIds) {
    const crease = model.getCrease(creaseId);
    if (!crease || crease.v1 === crease.v2) {
      return invalid(`Boundary edge "${creaseId}" is missing or degenerate.`);
    }
    adjacency.set(crease.v1, [
      ...(adjacency.get(crease.v1) ?? []),
      { vertexId: crease.v2, creaseId },
    ]);
    adjacency.set(crease.v2, [
      ...(adjacency.get(crease.v2) ?? []),
      { vertexId: crease.v1, creaseId },
    ]);
  }

  if ([...adjacency.values()].some((edges) => edges.length !== 2)) {
    return invalid(
      'A closed boundary loop requires exactly two selected boundary edges at every perimeter vertex.',
      [...adjacency.keys()],
    );
  }

  const start = [...adjacency.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))[0];
  if (!start) return invalid('Boundary loop has no vertices.');
  const orderedVertexIds = [start];
  const orderedCreaseIds: string[] = [];
  let current = start;
  let previous: string | null = null;
  for (let step = 0; step < creaseIds.length; step++) {
    const adjacent = adjacency.get(current) ?? [];
    const nextEdge = previous === null
      ? [...adjacent].sort((a, b) => a.vertexId.localeCompare(
        b.vertexId,
        undefined,
        { numeric: true },
      ))[0]
      : adjacent.find((edge) => edge.vertexId !== previous);
    if (!nextEdge) return invalid('Could not order the selected boundary edges.', orderedVertexIds);
    orderedCreaseIds.push(nextEdge.creaseId);
    if (nextEdge.vertexId === start) {
      if (step !== creaseIds.length - 1) {
        return invalid('Selected boundary edges form multiple disconnected loops.', orderedVertexIds);
      }
      break;
    }
    if (orderedVertexIds.includes(nextEdge.vertexId)) {
      return invalid('Selected boundary edges do not form one simple loop.', orderedVertexIds);
    }
    orderedVertexIds.push(nextEdge.vertexId);
    previous = current;
    current = nextEdge.vertexId;
  }
  if (orderedVertexIds.length !== adjacency.size || orderedCreaseIds.length !== creaseIds.length) {
    return invalid('Selected boundary edges form multiple disconnected loops.', orderedVertexIds);
  }

  const edgeLengths = orderedCreaseIds.map((id) => {
    const crease = model.getCrease(id)!;
    const a = model.getVertex(crease.v1)!;
    const b = model.getVertex(crease.v2)!;
    return Math.hypot(b.x - a.x, b.y - a.y);
  });
  if (edgeLengths.some((length) => !Number.isFinite(length) || length <= 0)) {
    return invalid('Boundary contains an edge with zero or non-finite length.', orderedVertexIds);
  }
  const turningAnglesRad = orderedVertexIds.map((vertexId, index) => {
    const previousVertex = model.getVertex(orderedVertexIds[
      (index - 1 + orderedVertexIds.length) % orderedVertexIds.length
    ]!)!;
    const vertex = model.getVertex(vertexId)!;
    const nextVertex = model.getVertex(orderedVertexIds[(index + 1) % orderedVertexIds.length]!)!;
    const incomingX = vertex.x - previousVertex.x;
    const incomingY = vertex.y - previousVertex.y;
    const outgoingX = nextVertex.x - vertex.x;
    const outgoingY = nextVertex.y - vertex.y;
    return Math.atan2(
      incomingX * outgoingY - incomingY * outgoingX,
      incomingX * outgoingX + incomingY * outgoingY,
    );
  });
  return {
    valid: true,
    message: `Closed boundary loop verified (${orderedCreaseIds.length} edges, ${orderedVertexIds.length} vertices).`,
    vertexIds: orderedVertexIds,
    creaseIds: orderedCreaseIds,
    edgeLengths,
    turningAnglesRad,
  };
}

function assemblyFold(model: OrigamiModel, omegaT: number) {
  if (
    model.assemblyPointCount == null
    && model.reschUnit().rimRayCount === 3
    && model.reschUnitKind === 'triangular'
    && model.isHomogeneousTriangularResch()
    && model.validatedAnalyticRttUnitSource() != null
  ) {
    return foldUnitKinematic(model, omegaT);
  }
  return foldTo3D(model, Math.max(0.01, Math.min(0.99, omegaT / Math.PI)));
}

export function liftAssemblyQPoints(
  model: OrigamiModel,
  qIds: readonly string[],
  fold: ReturnType<typeof foldUnitKinematic>,
): Vec3[] | null {
  const points = qIds.map((id) => {
    const belongsToFace = Array.from(model.faces.values())
      .some((face) => face.vertexIds.includes(id));
    const folded = belongsToFace ? fold.vertexPositions.get(id) : undefined;
    if (folded) return folded;
    const vertex = model.getVertex(id);
    return vertex ? [vertex.x, vertex.y, 0] as Vec3 : null;
  });
  return points.every((point): point is Vec3 => point !== null) ? points : null;
}

function polyhedralFaces(unitCount: 6 | 8 | 12): { vertices: Vec3[]; faces: number[][]; edgeLength: number } {
  if (unitCount === 6) {
    const base: Vec3[] = [
      [1, 0, 0],
      [-0.5, Math.sqrt(3) / 2, 0],
      [-0.5, -Math.sqrt(3) / 2, 0],
    ];
    const height = Math.sqrt(2);
    const vertices: Vec3[] = [...base, [0, 0, height], [0, 0, -height]];
    const faces: number[][] = [];
    for (let i = 0; i < 3; i++) {
      const next = (i + 1) % 3;
      faces.push([3, i, next], [4, next, i]);
    }
    return { vertices, faces: orientFacesOutward(vertices, faces), edgeLength: Math.sqrt(3) };
  }
  if (unitCount === 12) {
    // Exact construction uses q as the unique root of
    // 4q^4 + 20q^3 - 3q^2 - 6q + 1 = 0 in (4/25, 9/50).
    // This nearest binary64 value is only the coordinate representation.
    const q = 0.16902222942417583;
    const r = Math.sqrt(q);
    const s = Math.sqrt((1 - q) / (2 * q));
    const t = Math.sqrt(2 - 2 * q);
    const vertices: Vec3[] = [
      [t, r, 0], [-t, r, 0],
      [0, -r, t], [0, -r, -t],
      [1, -s, 0], [-1, -s, 0],
      [0, s, 1], [0, s, -1],
    ];
    const faces = [
      [0, 2, 4], [0, 2, 6], [0, 3, 4], [0, 3, 7], [0, 6, 7],
      [1, 2, 5], [1, 2, 6], [1, 3, 5], [1, 3, 7], [1, 6, 7],
      [2, 4, 5], [3, 4, 5],
    ];
    return { vertices, faces: orientFacesOutward(vertices, faces), edgeLength: 2 };
  }

  const vertices: Vec3[] = [
    [1, 0, 0], [-1, 0, 0],
    [0, 1, 0], [0, -1, 0],
    [0, 0, 1], [0, 0, -1],
  ];
  const faces: number[][] = [];
  for (const x of [0, 1]) {
    for (const y of [2, 3]) {
      for (const z of [4, 5]) faces.push([x, y, z]);
    }
  }
  return { vertices, faces: orientFacesOutward(vertices, faces), edgeLength: Math.sqrt(2) };
}

/** Dual of the icosahedron: twelve pentagonal face sites for five-point units. */
export function dodecahedronPointTemplate(): PointAssemblyTemplate {
  const icosahedron = icosahedronFrameField(1);
  return {
    id: 'dodecahedron-pentagonal-faces',
    unitCount: 12,
    vertices: icosahedron.faceCenters,
    faces: orientFacesOutward(icosahedron.faceCenters, icosahedron.vertexFaces),
  };
}

function orientFacesOutward(vertices: Vec3[], faces: number[][]): number[][] {
  return faces.map((face) => {
    if (face.length < 3) return face;
    const [a, b, c] = face.slice(0, 3).map((index) => vertices[index]!) as [Vec3, Vec3, Vec3];
    const normal = cross(sub(b, a), sub(c, a));
    const centroid = scale(
      face.reduce((sum, index) => add(sum, vertices[index]!), [0, 0, 0] as Vec3),
      1 / face.length,
    );
    return dot(normal, centroid) < 0 ? [face[0]!, ...face.slice(1).reverse()] : face;
  });
}

export function cubePointTemplate(): PointAssemblyTemplate {
  const vertices: Vec3[] = [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
  ];
  const faces = [
    [0, 3, 2, 1], [4, 5, 6, 7],
    [0, 1, 5, 4], [1, 2, 6, 5],
    [2, 3, 7, 6], [3, 0, 4, 7],
  ];
  return {
    id: 'cube-quadrilateral-faces',
    unitCount: 6,
    vertices,
    faces: orientFacesOutward(vertices, faces),
  };
}

export function inferPointAssemblyTemplate(
  unitCount: ReschUnitCount,
  qPointCount: number,
): PointAssemblyTemplate | undefined {
  if (unitCount === 6 && qPointCount === 4) return cubePointTemplate();
  if (unitCount === 12 && qPointCount === 5) return dodecahedronPointTemplate();
  if (qPointCount === 3) {
    if (unitCount === 20) return icosahedronPointTemplate();
    if (unitCount === 6 || unitCount === 8 || unitCount === 12) {
      const target = polyhedralFaces(unitCount);
      return {
        id: unitCount === 12 ? 'snub-disphenoid-triangular-faces' : `${unitCount}u-triangular-faces`,
        unitCount,
        vertices: target.vertices,
        faces: target.faces,
        requireEqualSolidAngle: unitCount !== 12,
      };
    }
  }
  if (qPointCount > 3 && [6, 8, 12, 20].includes(unitCount)) {
    const triangularTemplate = inferPointAssemblyTemplate(unitCount, 3);
    if (triangularTemplate) {
      return { ...triangularTemplate, allowPartialQPointFit: true };
    }
  }
  return undefined;
}

function meanPolygonEdge(vertices: Vec3[], face: number[]): number {
  if (face.length < 2) return 0;
  return face.reduce((sum, vertex, index) =>
    sum + dist(vertices[vertex]!, vertices[face[(index + 1) % face.length]!]!), 0) / face.length;
}

function facePointOrderings(face: number[]): number[][] {
  const orderings: number[][] = [];
  for (let offset = 0; offset < face.length; offset++) {
    const forward = Array.from({ length: face.length }, (_, index) => face[(offset + index) % face.length]!);
    const reverse = Array.from({ length: face.length }, (_, index) =>
      face[(offset - index + face.length) % face.length]!);
    orderings.push(forward, reverse);
  }
  return orderings;
}

function sphericalTriangleAngle(a: Vec3, b: Vec3, c: Vec3): number {
  const la = Math.hypot(...a);
  const lb = Math.hypot(...b);
  const lc = Math.hypot(...c);
  const numerator = dot(a, cross(b, c));
  const denominator = la * lb * lc
    + dot(a, b) * lc
    + dot(b, c) * la
    + dot(c, a) * lb;
  return 2 * Math.atan2(numerator, denominator);
}

function sphericalFaceAngle(vertices: Vec3[], face: number[], center: Vec3): number {
  const rays = face.map((index) => sub(vertices[index]!, center));
  return rays.slice(1, -1).reduce(
    (sum, ray, index) => sum + sphericalTriangleAngle(rays[0]!, ray, rays[index + 2]!),
    0,
  );
}

function cyclicQPointOrders(pointCount: number, matchCount: number): number[][] {
  if (matchCount === pointCount) return [Array.from({ length: pointCount }, (_, index) => index)];
  const subsets: number[][] = [];
  const selected: number[] = [];
  const choose = (start: number) => {
    if (selected.length === matchCount) {
      subsets.push([...selected]);
      return;
    }
    const remaining = matchCount - selected.length;
    for (let index = start; index <= pointCount - remaining; index++) {
      selected.push(index);
      choose(index + 1);
      selected.pop();
    }
  };
  choose(0);

  const orders = new Map<string, number[]>();
  for (const subset of subsets) {
    for (let offset = 0; offset < subset.length; offset++) {
      const forward = Array.from(
        { length: subset.length },
        (_, index) => subset[(offset + index) % subset.length]!,
      );
      const reverse = Array.from(
        { length: subset.length },
        (_, index) => subset[(offset - index + subset.length) % subset.length]!,
      );
      orders.set(forward.join(','), forward);
      orders.set(reverse.join(','), reverse);
    }
  }
  return [...orders.values()];
}

function pointAssemblyTemplateIssue(
  qPoints: readonly Vec3[],
  template: PointAssemblyTemplate,
): string | null {
  if (!Number.isInteger(template.unitCount) || template.unitCount < 1) {
    return `Template "${template.id}" has an invalid unit count.`;
  }
  if (template.faces.length !== template.unitCount) {
    return `Template "${template.id}" must define one face per unit.`;
  }
  if (
    template.facePointOrders
    && (
      template.facePointOrders.length !== template.faces.length
      || template.facePointOrders.some((order, faceIndex) =>
        order.length !== template.faces[faceIndex]?.length
        || new Set(order).size !== order.length
        || order.some((qIndex) => !Number.isInteger(qIndex) || qIndex < 0 || qIndex >= qPoints.length)
        || (order.length !== qPoints.length && !template.allowPartialQPointFit))
    )
  ) {
    return `Template "${template.id}" facePointOrders must map each face vertex to a unique valid q point.`;
  }
  if (qPoints.length < 3 || qPoints.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))) {
    return 'The ordered q-point rim must contain at least three finite points.';
  }
  if (
    template.allowPartialQPointFit
    && !template.facePointOrders
    && qPoints.length > 16
  ) {
    return 'Automatic partial q-point matching is limited to 16 rim points; provide facePointOrders for larger rims.';
  }
  if (template.vertices.some((vertex) => vertex.some((coordinate) => !Number.isFinite(coordinate)))) {
    return `Template "${template.id}" contains non-finite vertices.`;
  }
  if (template.center?.some((coordinate) => !Number.isFinite(coordinate))) {
    return `Template "${template.id}" has a non-finite spherical center.`;
  }
  const edgeUseCount = new Map<string, number>();
  for (const face of template.faces) {
    if (
      face.length < 3
      || face.length > qPoints.length
      || (face.length !== qPoints.length && !template.allowPartialQPointFit)
      || new Set(face).size !== face.length
    ) {
      return `Every face in "${template.id}" must map to 3…${qPoints.length} unique q points.`;
    }
    for (const vertex of face) {
      if (!Number.isInteger(vertex) || vertex < 0 || vertex >= template.vertices.length) {
        return `Template "${template.id}" contains an invalid face vertex index.`;
      }
    }
    face.forEach((vertex, index) => {
      const next = face[(index + 1) % face.length]!;
      const key = vertex < next ? `${vertex}:${next}` : `${next}:${vertex}`;
      edgeUseCount.set(key, (edgeUseCount.get(key) ?? 0) + 1);
    });
  }
  if ([...edgeUseCount.values()].some((uses) => uses !== 2)) {
    return `Template "${template.id}" must be a closed two-manifold face layout.`;
  }
  if (!(meanQSide(qPoints) > 0) || template.faces.some((face) => !(meanPolygonEdge(template.vertices, face) > 0))) {
    return `Template "${template.id}" has a degenerate q rim or face.`;
  }
  const center = template.center ?? scale(
    template.vertices.reduce((sum, vertex) => add(sum, vertex), [0, 0, 0] as Vec3),
    1 / template.vertices.length,
  );
  const targetOmega = (4 * Math.PI) / template.unitCount;
  const faceAngles = template.faces.map((face) =>
    sphericalFaceAngle(template.vertices, face, center));
  const totalOmega = faceAngles.reduce((sum, angle) => sum + angle, 0);
  if (Math.abs(totalOmega - 4 * Math.PI) > 4 * Math.PI * 1e-8) {
    return `Template "${template.id}" does not cover total solid angle 4π.`;
  }
  if (template.requireEqualSolidAngle !== false && faceAngles.some((angle) =>
    Math.abs(angle - targetOmega) > targetOmega * 1e-8,
  )) {
    return `Template "${template.id}" must assign solid angle 4π/${template.unitCount} to every unit face.`;
  }
  return null;
}

function rigidPointFit(src: readonly Vec3[], dst: readonly Vec3[]): ReturnType<typeof kabschAlign> {
  if (src.length === 1 && dst.length === 1) {
    return {
      rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      translation: sub(dst[0]!, src[0]!),
      residual: 0,
    };
  }
  if (src.length < 4 || src.length !== dst.length) {
    return kabschAlign([...src], [...dst]);
  }
  const centroid = (points: readonly Vec3[]): Vec3 =>
    scale(points.reduce((sum, point) => add(sum, point), [0, 0, 0] as Vec3), 1 / points.length);
  const srcCenter = centroid(src);
  const dstCenter = centroid(dst);
  const sourceAxis = sub(src[0]!, srcCenter);
  const targetAxis = sub(dst[0]!, dstCenter);
  const anchor = Array.from({ length: src.length - 2 }, (_, index) => index + 2)
    .find((index) =>
      Math.hypot(...cross(sourceAxis, sub(src[index]!, srcCenter))) > 1e-12
      && Math.hypot(...cross(targetAxis, sub(dst[index]!, dstCenter))) > 1e-12,
    );
  if (anchor === undefined) return kabschAlign([...src], [...dst]);
  const order = [0, 1, anchor, ...src.map((_, index) => index).filter(
    (index) => index !== 0 && index !== 1 && index !== anchor,
  )];
  return kabschAlign(order.map((index) => src[index]!), order.map((index) => dst[index]!));
}

function twoUnitCenterPanelCandidates(model: OrigamiModel): string[] {
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds) return [];
  const qIdSet = new Set(qIds);
  return [...model.faces.values()]
    .filter((face) => face.vertexIds.length === 4 && face.vertexIds.every((vertexId) => !qIdSet.has(vertexId)))
    .map((face) => face.id);
}

function inspectTwoUnitCenterPanelAlignment(
  model: OrigamiModel,
  omegaT: number,
  copyRotation: number[],
  centerFaceIds: readonly string[],
): { parallel: boolean; normalDot?: number } | null {
  if (centerFaceIds.length === 0) return null;
  if (centerFaceIds.length !== 1) return { parallel: false };
  const fold = foldTo3D(model, omegaT / Math.PI);
  const centerPanel = fold.facePanels.find((panel) => panel.faceId === centerFaceIds[0]);
  if (!centerPanel) return { parallel: false };
  const normal = normalise(centerPanel.normal);
  const copyNormal = normalise(applyMat3(copyRotation, normal));
  const normalDot = dot(normal, copyNormal);
  return {
    parallel: Number.isFinite(normalDot) && 1 - Math.abs(normalDot) <= 1e-8,
    normalDot,
  };
}

function poseFitContinuityCost(
  rotation: number[],
  translation: Vec3,
  reference: RigidPose,
  referenceLength: number,
): number {
  if (!isFinitePose(reference) || Math.sign(det3(rotation)) !== Math.sign(det3(reference.rotation))) {
    return Infinity;
  }
  const relative = mulMat3(rotation, transposeMat3(reference.rotation));
  const cosine = Math.max(-1, Math.min(1, (relative[0]! + relative[4]! + relative[8]! - 1) / 2));
  const sine = Math.hypot(
    relative[7]! - relative[5]!,
    relative[2]! - relative[6]!,
    relative[3]! - relative[1]!,
  ) / 2;
  const rotationStep = Math.atan2(sine, cosine);
  const origin = translation;
  const referenceOrigin = applyPose([0, 0, 0], reference);
  const translationStep = dist(origin, referenceOrigin) / referenceLength;
  return rotationStep * rotationStep + translationStep * translationStep;
}

/** Fits exactly; a previous pose only breaks numerically tied correspondence branches. */
export function fitPointAssemblyTemplate(
  qPoints: readonly Vec3[],
  template: PointAssemblyTemplate,
  referencePoses?: readonly RigidPose[],
  referenceQPointOrders?: readonly (readonly number[])[],
): IcosahedralPointAssembly {
  const templateIssue = pointAssemblyTemplateIssue(qPoints, template);
  if (templateIssue) throw new Error(templateIssue);
  const center = template.center ?? scale(
    template.vertices.reduce((sum, vertex) => add(sum, vertex), [0, 0, 0] as Vec3),
    1 / template.vertices.length,
  );
  const centeredVertices = template.vertices.map((vertex) => sub(vertex, center));
  const sourceMeanEdge = meanQSide(qPoints);
  if (!(sourceMeanEdge > 0)) {
    throw new Error(`Template "${template.id}" has a degenerate q rim or face geometry.`);
  }
  if (
    referenceQPointOrders
    && (
      referenceQPointOrders.length !== template.faces.length
      || referenceQPointOrders.some((order, faceIndex) =>
        order.length !== template.faces[faceIndex]?.length
        || order.some((qIndex) =>
          !Number.isInteger(qIndex) || qIndex < -1 || qIndex >= qPoints.length)
        || new Set(order.filter((qIndex) => qIndex >= 0)).size !== order.filter((qIndex) => qIndex >= 0).length)
    )
  ) {
    throw new Error(`Reference q-point correspondence does not match template "${template.id}".`);
  }
  const origin: Vec3 = [0, 0, 0];
  const poses: IcosahedralPointAssembly['poses'] = [];
  const qSlotByFaceVertex = new Map<string, QSlot>();
  let maxFaceFitResidual = 0;
  const matchedQPointCountByUnit: number[] = [];
  const faceQPointOrders: number[][] = [];
  const faceMatches = template.faces.map((face, faceIndex) => {
    const explicitQOrder = template.facePointOrders?.[faceIndex];
    const qOrders = explicitQOrder
      ? [explicitQOrder]
      : cyclicQPointOrders(qPoints.length, face.length);
    const targetOrders = explicitQOrder ? [face] : facePointOrderings(face);
    const candidates: Array<{
      qOrder: number[];
      vertexOrder: number[];
      scaleFactor: number;
      localResidual: number;
    }> = [];
    for (const qOrder of qOrders) {
      const source = qOrder.map((qIndex) => qPoints[qIndex]!);
      const sourceEdge = source.reduce((sum, point, index) =>
        sum + dist(point, source[(index + 1) % source.length]!), 0) / source.length;
      if (!(sourceEdge > 0)) continue;
      for (const vertexOrder of targetOrders) {
        const targetEdge = meanPolygonEdge(template.vertices, vertexOrder);
        if (!(targetEdge > 0)) continue;
        const scaleFactor = sourceEdge / targetEdge;
        const target = vertexOrder.map((vertex) => scale(centeredVertices[vertex]!, scaleFactor));
        const fit = rigidPointFit(source, target);
        candidates.push({
          qOrder,
          vertexOrder,
          scaleFactor,
          localResidual: fit.residual / sourceEdge,
        });
      }
    }
    if (candidates.length === 0) {
      throw new Error(`Could not find a q-point subset for unit ${faceIndex} in "${template.id}".`);
    }
    return candidates;
  });
  const locallyBestScales = faceMatches.map((candidates) => {
    const best = candidates.reduce((current, candidate) =>
      candidate.localResidual < current.localResidual - 1e-12 ? candidate : current,
    );
    return best.scaleFactor;
  }).sort((a, b) => a - b);
  const scaleFactor = locallyBestScales[Math.floor(locallyBestScales.length / 2)]!;
  const faceCenterRadii = template.faces.map((face) => {
    const faceCenter = scale(
      face.reduce((sum, vertex) => add(sum, centeredVertices[vertex]!), [0, 0, 0] as Vec3),
      1 / face.length,
    );
    return Math.hypot(...faceCenter) * scaleFactor;
  });

  for (let faceIndex = 0; faceIndex < template.faces.length; faceIndex++) {
    const allCandidates = faceMatches[faceIndex]!;
    const referenceOrder = referenceQPointOrders?.[faceIndex];
    const candidates = referenceOrder
      ? allCandidates.filter((candidate) => {
          const qByVertex = new Map<number, number>();
          candidate.vertexOrder.forEach((vertex, index) => {
            qByVertex.set(vertex, candidate.qOrder[index]!);
          });
          return template.faces[faceIndex]!.every(
            (vertex, index) => (qByVertex.get(vertex) ?? -1) === referenceOrder[index],
          );
        })
      : allCandidates;
    if (candidates.length === 0) {
      throw new Error(`No exact q-point fit preserves the previous correspondence for unit ${faceIndex}.`);
    }
    const fitTieTolerance = Math.max(sourceMeanEdge, scaleFactor) * 1e-12;
    const fits = candidates.map((candidate) => {
      const source = candidate.qOrder.map((qIndex) => qPoints[qIndex]!);
      const target = candidate.vertexOrder.map((vertex) =>
        scale(centeredVertices[vertex]!, scaleFactor));
      return { candidate, fit: rigidPointFit(source, target) };
    });
    const minimumResidual = Math.min(...fits.map(({ fit }) => fit.residual));
    const tiedFits = fits.filter(({ fit }) => fit.residual <= minimumResidual + fitTieTolerance);
    const referencePose = referencePoses?.[faceIndex];
    let selected = tiedFits[0]!;
    if (referencePose && isFinitePose(referencePose)) {
      let bestContinuityCost = poseFitContinuityCost(
        selected.fit.rotation,
        selected.fit.translation,
        referencePose,
        sourceMeanEdge,
      );
      for (const candidateFit of tiedFits.slice(1)) {
        const continuityCost = poseFitContinuityCost(
          candidateFit.fit.rotation,
          candidateFit.fit.translation,
          referencePose,
          sourceMeanEdge,
        );
        if (continuityCost < bestContinuityCost) {
          selected = candidateFit;
          bestContinuityCost = continuityCost;
        }
      }
    } else {
      for (const candidateFit of fits) {
        if (candidateFit.fit.residual < selected.fit.residual - fitTieTolerance) {
          selected = candidateFit;
        }
      }
    }
    const { fit: best, candidate: bestCandidate } = selected;
    poses.push({ rotation: best.rotation, translation: best.translation, center: origin });
    maxFaceFitResidual = Math.max(maxFaceFitResidual, best.residual);
    matchedQPointCountByUnit.push(bestCandidate.qOrder.length);
    const qByVertex = new Map<number, number>();
    bestCandidate.vertexOrder.forEach((vertex, qIndex) => {
      qByVertex.set(vertex, bestCandidate!.qOrder[qIndex]!);
      qSlotByFaceVertex.set(
        `${faceIndex}:${vertex}`,
        `q${bestCandidate!.qOrder[qIndex]! + 1}` as QSlot,
      );
    });
    faceQPointOrders.push(template.faces[faceIndex]!.map((vertex) => qByVertex.get(vertex) ?? -1));
  }

  const edgeFaces = new Map<string, number[]>();
  template.faces.forEach((face, faceIndex) => {
    face.forEach((vertex, index) => {
      const next = face[(index + 1) % face.length]!;
      const key = vertex < next ? `${vertex}:${next}` : `${next}:${vertex}`;
      const adjacent = edgeFaces.get(key) ?? [];
      adjacent.push(faceIndex);
      edgeFaces.set(key, adjacent);
    });
  });
  const connections: UnitConnection[] = [];
  for (const adjacent of edgeFaces.values()) {
    if (adjacent.length !== 2) continue;
    const [unitA, unitB] = adjacent as [number, number];
    const sharedVertices = template.faces[unitA]!
      .filter((vertex) => template.faces[unitB]!.includes(vertex));
    sharedVertices.sort((a, b) => a - b);
    const [sharedVertex, sharedVertexEnd] = sharedVertices;
    if (sharedVertex === undefined) continue;
    const slotA = qSlotByFaceVertex.get(`${unitA}:${sharedVertex}`);
    const slotB = qSlotByFaceVertex.get(`${unitB}:${sharedVertex}`);
    if (!slotA || !slotB) continue;
    const slotAEnd = sharedVertexEnd === undefined
      ? undefined
      : qSlotByFaceVertex.get(`${unitA}:${sharedVertexEnd}`);
    const slotBEnd = sharedVertexEnd === undefined
      ? undefined
      : qSlotByFaceVertex.get(`${unitB}:${sharedVertexEnd}`);
    connections.push({
      id: `q${connections.length}:${unitA}-${unitB}:${slotA}:${slotB}`,
      unitA,
      unitB,
      slotA,
      slotB,
      kind: 'vertex-q',
      source: 'authored',
      flip: false,
      ...(slotAEnd && slotBEnd ? { sharedQEdge: { slotAEnd, slotBEnd } } : {}),
    });
  }
  const templateVertexContacts: UnitConnection[] = [];
  for (let unitA = 0; unitA < template.faces.length; unitA++) {
    for (let unitB = unitA + 1; unitB < template.faces.length; unitB++) {
      const sharedVertices = template.faces[unitA]!.filter((vertex) =>
        template.faces[unitB]!.includes(vertex));
      if (sharedVertices.length !== 1) continue;
      const sharedVertex = sharedVertices[0]!;
      const slotA = qSlotByFaceVertex.get(`${unitA}:${sharedVertex}`);
      const slotB = qSlotByFaceVertex.get(`${unitB}:${sharedVertex}`);
      if (!slotA || !slotB) continue;
      templateVertexContacts.push({
        id: `qv${templateVertexContacts.length}:${unitA}-${unitB}:${slotA}:${slotB}`,
        unitA,
        unitB,
        slotA,
        slotB,
        kind: 'vertex-q',
        source: 'authored',
        flip: false,
      });
    }
  }
  const faceSolidAngles = template.faces.map((face) =>
    sphericalFaceAngle(centeredVertices, face, origin));
  return {
    poses,
    connections,
    templateVertexContacts,
    maxFaceFitResidual,
    templateId: template.id,
    faceSolidAngles,
    totalSolidAngle: faceSolidAngles.reduce((sum, angle) => sum + angle, 0),
    matchedQPointCountByUnit,
    usesPartialQPoints: matchedQPointCountByUnit.some((count) => count < qPoints.length),
    faceQPointOrders,
    templateScaleFactor: scaleFactor,
    faceCenterRadii,
  };
}

/**
 * Rigidly seats each triangular unit's q points on one icosahedron face.
 * The returned joints constrain one q point per adjacent unit pair; unit
 * edges remain internal to their rigid panels and are not solver joints.
 */
function icosahedronPointTemplate(): PointAssemblyTemplate {
  const field = icosahedronFrameField(1);
  const directions = assemblyDirections(20);
  const candidates = field.faceDirections.flatMap((direction, face) =>
    directions.map((unitDirection, unit) => ({
      face,
      unit,
      score: dot(direction, unitDirection),
    })),
  ).sort((a, b) => b.score - a.score);
  const faceToUnit = new Array<number>(field.faceVertices.length).fill(-1);
  const usedUnits = new Set<number>();
  for (const candidate of candidates) {
    if (faceToUnit[candidate.face] !== -1 || usedUnits.has(candidate.unit)) continue;
    faceToUnit[candidate.face] = candidate.unit;
    usedUnits.add(candidate.unit);
  }
  const faces = new Array<number[]>(field.faceVertices.length);
  field.faceVertices.forEach((face, faceIndex) => {
    const unit = faceToUnit[faceIndex];
    if (unit !== undefined && unit >= 0) faces[unit] = face;
  });
  return {
    id: 'icosahedron-triangular-faces',
    unitCount: 20,
    vertices: field.vertices,
    faces,
    sortContactVertexByIndex: true,
  };
}

export function icosahedralPointAssembly(qPoints: readonly Vec3[]): IcosahedralPointAssembly {
  return fitPointAssemblyTemplate(qPoints, icosahedronPointTemplate());
}

export function sphericalPointAssembly(
  qPoints: readonly Vec3[],
  unitCount: ReschUnitCount,
  template?: PointAssemblyTemplate,
  referencePoses?: readonly RigidPose[],
  referenceQPointOrders?: readonly (readonly number[])[],
): IcosahedralPointAssembly | null {
  if (template) {
    if (template.unitCount !== unitCount) {
      throw new Error(`Template "${template.id}" is for ${template.unitCount} units, not ${unitCount}.`);
    }
    return fitPointAssemblyTemplate(qPoints, template, referencePoses, referenceQPointOrders);
  }
  const inferredTemplate = inferPointAssemblyTemplate(unitCount, qPoints.length);
  return inferredTemplate
    ? fitPointAssemblyTemplate(qPoints, inferredTemplate, referencePoses, referenceQPointOrders)
    : null;
}

export interface ConnectionGraphInfo {
  nodeCount: number;
  edgeCount: number;
  degrees: number[];
  minDegree: number;
  maxDegree: number;
  connected: boolean;
  duplicateEdges: number;
  selfLoops: number;
  triangles: Array<[number, number, number]>;
  unusedSlotsPerUnit: number;
}

export function isRimSlot(s: string | undefined): s is RimSlot {
  return !!s && (
    ['a1', 'a2', 'a3', 'b1', 'b2', 'b3'].includes(s)
    || /^q\d+$/.test(s)
  );
}

function kindFromFit(fit: EdgeFitMatch): ConnectionKind | null {
  if (fit.kind === 'q') return 'vertex-q';
  if (fit.kind === 'a') return 'edge-a';
  if (fit.kind === 'b') return 'edge-b';
  return null;
}

function undirectedKey(a: number, b: number): string {
  return a < b ? `${a}-${b}` : `${b}-${a}`;
}

/**
 * Freeze the current greedy matcher at a single pose.
 * The resulting table is a reproducible initial topology, not a paper proof.
 */
export function snapshotGreedyConnectionTable(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  snapshotOmegaT = 0,
  snapshotAdsorb = 0,
): ConnectionTable {
  const unitNote = unsupportedUnitNote(model);
  if (unitNote) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: 'unverified',
      verificationNote: unitNote,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: 'unverified',
      verificationNote: 'No ordered q-point rim; cannot snapshot named connections.',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const fold = assemblyFold(model, snapshotOmegaT);
  const qPoints = liftAssemblyQPoints(model, qIds, fold);
  if (!qPoints) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: 'unverified',
      verificationNote: 'q-point rim could not be lifted; named connections are empty.',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const pairing = model.assemblyContactPairing;
  if (unitCount !== 2 && pairing?.pointPairs !== undefined) {
    return explicitPointContactAssemblyTable(unitCount, snapshotOmegaT, qPoints, pairing.pointPairs);
  }
  if (unitCount === 2) {
    const pairing = model.assemblyContactPairing ?? {
      offset: qPoints.length === 4 ? 3 : 0,
      direction: 'reverse' as const,
    };
    const usesOppositeFoldCopy = qPoints.length !== 3;
    const centerPanelCandidates = qPoints.length === 4 ? twoUnitCenterPanelCandidates(model) : [];
    const hasSingleCenterPanel = centerPanelCandidates.length === 1;
    const flipThenMirror = usesOppositeFoldCopy && !hasSingleCenterPanel
      ? [-1, 0, 0, 0, -1, 0, 0, 0, -1]
      : [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const permutation = qPoints.map((_, index) => (
      pairing.offset
      + (pairing.direction === 'reverse' ? -index : index)
      + qPoints.length * 2
    ) % qPoints.length);
    const explicitPairs = pairing.pointPairs;
    const pointPairs = explicitPairs ?? permutation.map((pointB, pointA) => ({
      unitA: 1,
      pointA: pointA + 1,
      unitB: 2,
      pointB: pointB + 1,
    }));
    if (pointPairs.length === 0) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb,
        verification: 'unverified',
        verificationNote: 'Select at least one explicit q-point contact before generating a 2U seed.',
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    if (pointPairs.some((pair) =>
      (pair.unitA ?? 1) !== 1 || (pair.unitB ?? 2) !== 2
      || pair.pointA < 1 || pair.pointA > qPoints.length
      || pair.pointB < 1 || pair.pointB > qPoints.length,
    )) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb,
        verification: 'unverified',
        verificationNote: '2U explicit contacts must connect unit 1 to unit 2 using valid q-point indices.',
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    const connections = twoUnitPointConnection(pointPairs);
    const qFit = rigidPointFit(
      pointPairs.map((pair) => applyMat3(flipThenMirror, qPoints[pair.pointB - 1]!)),
      pointPairs.map((pair) => qPoints[pair.pointA - 1]!),
    );
    const copyRotation = mulMat3(qFit.rotation, flipThenMirror);
    const centerPanelAlignment = hasSingleCenterPanel
      ? inspectTwoUnitCenterPanelAlignment(model, snapshotOmegaT, copyRotation, centerPanelCandidates)
      : null;
    const qFitOk = (explicitPairs !== undefined || pairing.direction === 'reverse')
      && faceFitWithinTolerance(qPoints, qFit.residual);
    const fitAndPanelConstraintOk = qFitOk;
    const chirality = explicitPairs
      ? null
      : qPoints.length === 3
        ? twoUnitChiralityMap('cw')
        : {
          sense: 'cw' as const,
          sign: -1 as const,
          permutation,
          note: hasSingleCenterPanel
            ? 'Reverse cyclic q ordering for an opposed proper-rotation seed; center-panel alignment is diagnostic only.'
            : 'Reverse cyclic q ordering for the opposed mirror-flip copy.',
        };
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: fitAndPanelConstraintOk ? 'verified' : 'unverified',
      verificationNote: fitAndPanelConstraintOk
        ? explicitPairs
          ? `2U opposed pair rigidly seeds ${pointPairs.length} selected q-point contact${pointPairs.length === 1 ? '' : 's'} with ${pairing.direction} cyclic correspondence.`
            + (centerPanelAlignment
              ? ` Center-panel alignment is diagnostic only (${centerPanelAlignment.parallel ? 'parallel' : 'not parallel'}).`
              : '')
          : `2U opposed pair uses ${pairing.direction} cyclic mapping (offset ${pairing.offset}) for all ${qPoints.length} q points.`
            + (centerPanelAlignment
              ? ` Center-panel alignment is diagnostic only (${centerPanelAlignment.parallel ? 'parallel' : 'not parallel'}).`
              : '')
        : explicitPairs === undefined && pairing.direction !== 'reverse'
          ? '2U opposed-face assembly requires a reverse cyclic correspondence; the forward map is not accepted.'
          : `2U selected ${hasSingleCenterPanel ? 'proper-rotation' : 'flip-then-mirror'} q correspondence is not rigidly congruent (fit residual ${qFit.residual}).`,
      unit1Mirrored: usesOppositeFoldCopy && !hasSingleCenterPanel,
      unit1Flipped: usesOppositeFoldCopy,
      twoUnitCenterPanelsParallel: centerPanelAlignment?.parallel,
      twoUnitCenterPanelNormalDot: centerPanelAlignment?.normalDot,
      connections,
      pointContactSeed: explicitPairs !== undefined,
      seedPoses: fitAndPanelConstraintOk
        ? [
            {
              rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
              translation: [0, 0, 0],
              center: [0, 0, 0],
            },
            {
              rotation: copyRotation,
              translation: qFit.translation,
              center: [0, 0, 0],
            },
          ]
        : undefined,
      chirality: chirality
        ? {
            sense: chirality.sense,
            sign: chirality.sign,
            permutation: chirality.permutation,
            note: chirality.note,
          }
        : undefined,
    };
  }

  const rim = extractUnitRim(model);
  if (!rim || model.assemblyPointCount != null) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: 'unverified',
      verificationNote: 'This point-only unit has no edge-rim metadata for greedy edge matching.',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const lifted = liftUnitRim(model, rim, fold);
  if (!lifted) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb,
      verification: 'unverified',
      verificationNote: 'RTT edge rim could not be lifted; named connections are empty.',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const axis = estimateFoldAxis(fold);
  const identified = identifyConnectingBorders(
    new Float32Array(0),
    fold.positions,
    unitCount,
    axis,
    undefined,
    snapshotAdsorb,
    fold.indices,
    lifted,
    snapshotOmegaT,
  );
  const connections: UnitConnection[] = [];
  const seen = new Set<string>();
  for (const fit of identified.edgeFits) {
    if (!isRimSlot(fit.slotA) || !isRimSlot(fit.slotB)) continue;
    const kind = kindFromFit(fit);
    if (!kind) continue;
    const key = `${undirectedKey(fit.unitA, fit.unitB)}:${fit.slotA}:${fit.slotB}`;
    if (seen.has(key)) continue;
    seen.add(key);
    connections.push({
      id: `c${connections.length}:${key}`,
      unitA: fit.unitA,
      unitB: fit.unitB,
      slotA: fit.slotA,
      slotB: fit.slotB,
      kind,
      source: 'greedy-snapshot',
      flip: inferFlip(lifted, fit),
    });
  }

  return {
    unitCount,
    snapshotOmegaT,
    snapshotAdsorb,
    verification: 'unverified',
    verificationNote: `${unitCount}U greedy snapshot of same-kind nearest-neighbor slots at ωt=${snapshotOmegaT}. Slot assignment is pose-dependent in the old matcher; this table freezes one pose. Not a verified RTT/paper topology.`,
    unit1Mirrored: false,
    unit1Flipped: false,
    connections,
  };
}

/** Dual vertex constraints for the opposed-face 2U q-vertex correspondence. */
export function buildTwoUnitDualConstraints(): DualKinematicConstraint[] {
  const chiral = twoUnitChiralityMap('cw');
  const dual: DualKinematicConstraint[] = [];
  for (const i of [1, 2, 3] as const) {
    const j = pairSlotIndex(chiral.permutation, i);
    dual.push({
      id: `chiral:q${i}-q${j}`,
      slotA: `q${i}` as RimSlot,
      slotB: `q${j}` as RimSlot,
      kind: 'vertex-dual',
    });
  }
  return dual;
}

function rotationFromToLocal(from: Vec3, to: Vec3): number[] {
  const f = normalise(from);
  const t = normalise(to);
  const c = Math.max(-1, Math.min(1, dot(f, t)));
  if (c > 1 - 1e-6) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (c < -1 + 1e-6) {
    const ortho: Vec3 = Math.abs(f[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const axis = normalise(cross(f, ortho));
    const [ax, ay, az] = axis;
    const C = 2;
    return [
      ax * ax * C - 1, ax * ay * C, ax * az * C,
      ax * ay * C, ay * ay * C - 1, ay * az * C,
      ax * az * C, ay * az * C, az * az * C - 1,
    ];
  }
  const axis = normalise(cross(f, t));
  const angle = Math.acos(c);
  const s = Math.sin(angle);
  const C = 1 - Math.cos(angle);
  const [ax, ay, az] = axis;
  const cosA = Math.cos(angle);
  return [
    ax * ax * C + cosA, ax * ay * C - az * s, ax * az * C + ay * s,
    ax * ay * C + az * s, ay * ay * C + cosA, ay * az * C - ax * s,
    ax * az * C - ay * s, ay * az * C + ax * s, az * az * C + cosA,
  ];
}

function slotWorldDir(
  lifted: LiftedUnitRim,
  slot: RimSlot,
  rotation: number[],
): Vec3 {
  const ends = slotEndpoints(lifted, slot, false);
  if (!ends) return [0, 0, 1];
  const mid: Vec3 = [
    0.5 * (ends.a[0] + ends.b[0]),
    0.5 * (ends.a[1] + ends.b[1]),
    0.5 * (ends.a[2] + ends.b[2]),
  ];
  return normalise(applyMat3(rotation, mid));
}

function pickBestSlot(
  lifted: LiftedUnitRim,
  slots: RimSlot[],
  used: Set<string>,
  rotation: number[],
  toward: Vec3,
): RimSlot | null {
  let best: RimSlot | null = null;
  let bestScore = -Infinity;
  for (const slot of slots) {
    if (used.has(slot)) continue;
    const score = dot(slotWorldDir(lifted, slot, rotation), toward);
    if (score > bestScore) {
      bestScore = score;
      best = slot;
    }
  }
  return best;
}

function pointGraphConnected(nodeCount: number, pairs: Array<[number, number]>): boolean {
  const adjacency = Array.from({ length: nodeCount }, () => [] as number[]);
  for (const [a, b] of pairs) {
    adjacency[a]?.push(b);
    adjacency[b]?.push(a);
  }
  const seen = new Set<number>([0]);
  const stack = [0];
  while (stack.length) {
    for (const next of adjacency[stack.pop()!] ?? []) {
      if (seen.has(next)) continue;
      seen.add(next);
      stack.push(next);
    }
  }
  return seen.size === nodeCount;
}

function selectPointAdjacency(
  unitCount: ReschUnitCount,
  pairs: Array<[number, number]>,
): Array<[number, number]> {
  if (unitCount === 8 || unitCount === 20) return pairs;

  if (unitCount === 6) {
    const matched = new Set<number>();
    const matching: Array<[number, number]> = [];
    const search = (): Array<[number, number]> | null => {
      const first = Array.from({ length: unitCount }, (_, i) => i).find((node) => !matched.has(node));
      if (first === undefined) {
        const removed = new Set(matching.map(([a, b]) => undirectedKey(a, b)));
        const selected = pairs.filter(([a, b]) => !removed.has(undirectedKey(a, b)));
        return pointGraphConnected(unitCount, selected) ? selected : null;
      }
      for (const [a, b] of pairs) {
        const partner = a === first ? b : b === first ? a : -1;
        if (partner < 0 || matched.has(partner)) continue;
        matched.add(first);
        matched.add(partner);
        matching.push([first, partner]);
        const result = search();
        if (result) return result;
        matching.pop();
        matched.delete(first);
        matched.delete(partner);
      }
      return null;
    };
    const result = search();
    if (result) return result;
  }

  if (unitCount === 12) {
    const adjacency = Array.from({ length: unitCount }, () => [] as number[]);
    for (const [a, b] of pairs) {
      adjacency[a]?.push(b);
      adjacency[b]?.push(a);
    }
    const path = [0];
    const visited = new Set(path);
    const search = (): Array<[number, number]> | null => {
      const current = path[path.length - 1]!;
      if (path.length === unitCount) {
        if (!adjacency[current]?.includes(0)) return null;
        const cycle = [...path, 0];
        const removed = new Set(cycle.slice(0, -1).map((node, i) =>
          undirectedKey(node, cycle[i + 1]!),
        ));
        const selected = pairs.filter(([a, b]) => !removed.has(undirectedKey(a, b)));
        return pointGraphConnected(unitCount, selected) ? selected : null;
      }
      for (const next of adjacency[current] ?? []) {
        if (visited.has(next)) continue;
        visited.add(next);
        path.push(next);
        const result = search();
        if (result) return result;
        path.pop();
        visited.delete(next);
      }
      return null;
    };
    const result = search();
    if (result) return result;
  }

  throw new Error(`Could not construct a connected 3-regular point graph for ${unitCount}U.`);
}

/**
 * Exact triangular polyhedron face-adjacency tables for 6U, 8U, and 12U;
 * 20U uses the icosahedral face-adjacency graph.
 */
export function buildRuleBasedConnectionTable(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  snapshotOmegaT = 0,
  pointTemplate?: PointAssemblyTemplate,
  layoutMode: 'face-template' | 'point-contact-loop' | 'point-contact-network' = 'face-template',
  pointQPoints?: readonly Vec3[],
  pointContactLoopLayout?: PointContactLoopLayout,
  pointContactNetworkLayout?: PointContactNetworkLayout,
): ConnectionTable {
  const unitNote = unsupportedUnitNote(model);
  if (unitNote) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: unitNote,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  const registeredQIds = extractAssemblyQPointIds(model);
  const hasRegisteredPointTemplate = pointTemplate != null || model.assemblyPointTemplate != null;
  if (
    model.assemblyPointCount != null
    && unitCount !== 2
    && registeredQIds
    && !hasRegisteredPointTemplate
    && !findRegularPolyhedronFaceFit(unitCount, registeredQIds.length)
  ) {
    const compatible = listRegularPolyhedronFaceFits(registeredQIds.length)
      .map((fit) => `${fit.unitCount}U {${fit.faceSideCount},${fit.vertexValence}}`)
      .join(', ');
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: `此条件下此单元无法拟合：q=${registeredQIds.length} 与 ${unitCount}U 不满足正多面体面数关系。`
        + (compatible
          ? ` 当前 q 数量可对应：${compatible}。`
          : ' 当前 q 数量没有可用的正多面体面数组合。'),
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  if (layoutMode === 'point-contact-loop') {
    return buildPointContactLoopConnectionTable(
      model,
      unitCount,
      snapshotOmegaT,
      pointQPoints,
      pointContactLoopLayout,
    );
  }
  if (layoutMode === 'point-contact-network') {
    return buildPointContactNetworkConnectionTable(
      model,
      unitCount,
      snapshotOmegaT,
      pointQPoints,
      pointContactNetworkLayout,
    );
  }

  function pointLoopPolyhedronVertices(unitCount: number): Vec3[] | null {
    const golden = (1 + Math.sqrt(5)) / 2;
    if (unitCount === 6) {
      return Array.from({ length: 6 }, (_, index) => {
        const angle = (2 * Math.PI * (index % 3)) / 3;
        return [
          Math.cos(angle) / Math.sqrt(3),
          Math.sin(angle) / Math.sqrt(3),
          index < 3 ? -0.5 : 0.5,
        ] as Vec3;
      });
    }
    if (unitCount === 8) {
      return Array.from({ length: 8 }, (_, index) => [
        index & 1 ? 1 : -1,
        index & 2 ? 1 : -1,
        index & 4 ? 1 : -1,
      ] as Vec3);
    }
    if (unitCount === 12) {
      const golden = (1 + Math.sqrt(5)) / 2;
      return [
        ...[-1, 1].flatMap((y) => [-1, 1].flatMap((z) => [
          [0, y, z * golden] as Vec3,
        ])),
        ...[-1, 1].flatMap((x) => [-1, 1].flatMap((z) => [
          [x, z * golden, 0] as Vec3,
        ])),
        ...[-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [
          [x * golden, 0, y] as Vec3,
        ])),
      ];
    }
    if (unitCount === 20) {
      return [
        ...[-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => [x, y, z] as Vec3))),
        ...[-1, 1].flatMap((y) => [-1, 1].flatMap((z) => [
          [0, y / golden, z * golden] as Vec3,
        ])),
        ...[-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [
          [x / golden, y * golden, 0] as Vec3,
        ])),
        ...[-1, 1].flatMap((x) => [-1, 1].flatMap((z) => [
          [x * golden, 0, z / golden] as Vec3,
        ])),
      ];
    }
    return null;
  }

  function equalEdgeHamiltonianCycle(vertices: readonly Vec3[]): { cycle: Vec3[]; edgeLength: number } | null {
    const edgeLength = Math.min(...vertices.flatMap((a, index) =>
      vertices.slice(index + 1).map((b) => dist(a, b))));
    if (!Number.isFinite(edgeLength) || edgeLength <= 0) return null;
    const adjacency = vertices.map((a, index) => vertices.flatMap((b, other) =>
      other !== index && Math.abs(dist(a, b) - edgeLength) <= edgeLength * 1e-8 ? [other] : []));
    const path = [0];
    const search = (): number[] | null => {
      if (path.length === vertices.length) {
        return adjacency[path[path.length - 1]!]!.includes(0) ? [...path] : null;
      }
      for (const next of adjacency[path[path.length - 1]!]!) {
        if (path.includes(next)) continue;
        path.push(next);
        const result = search();
        if (result) return result;
        path.pop();
      }
      return null;
    };
    const cycle = search();
    return cycle ? { cycle: cycle.map((index) => vertices[index]!), edgeLength } : null;
  }

  function makePointContactLoopLayout(unitCount: ReschUnitCount): PointContactLoopLayout | null {
    const rollDegrees: Partial<Record<ReschUnitCount, number[]>> = {
      6: [254, 268, 266, 254, 268, 266],
      8: [262, 285, 285, 282, 262, 262, 285, 282],
      12: [253, 253, 69, 253, 253, 253, 253, 253, 69, 253, 253, 253],
      20: [265, 278, 277, 265, 278, 265, 278, 265, 265, 265, 278, 277, 277, 277, 277, 277, 277, 277, 277, 277],
    };
    const apexRollsRad = rollDegrees[unitCount]?.map((degrees) => (degrees * Math.PI) / 180);
    const vertices = pointLoopPolyhedronVertices(unitCount);
    const cycle = unitCount === 12 && vertices
      ? {
          cycle: [0, 2, 8, 5, 7, 10, 6, 1, 11, 3, 9, 4].map((index) => vertices[index]!),
          edgeLength: dist(vertices[0]!, vertices[2]!),
        }
      : vertices
        ? equalEdgeHamiltonianCycle(vertices)
        : null;
    if (!cycle || !apexRollsRad || apexRollsRad.length !== unitCount) return null;
    const center = scale(
      cycle.cycle.reduce((sum, vertex) => add(sum, vertex), [0, 0, 0] as Vec3),
      1 / cycle.cycle.length,
    );
    return {
      cycleVertices: cycle.cycle.map((vertex) => sub(vertex, center)),
      edgeLength: cycle.edgeLength,
      apexRollsRad,
    };
  }

  function makePointContactNetworkLayout(unitCount: ReschUnitCount): PointContactNetworkLayout | null {
    const vertices = pointLoopPolyhedronVertices(unitCount);
    const neighborsByUnit: Partial<Record<ReschUnitCount, number[][]>> = {
      8: [
        [1, 4, 2], [0, 3, 5], [0, 6, 3], [1, 2, 7],
        [0, 5, 6], [1, 7, 4], [2, 4, 7], [3, 6, 5],
      ],
      20: [
        [8, 12, 16], [9, 17, 12], [10, 16, 13], [11, 13, 17],
        [8, 18, 14], [9, 14, 19], [10, 15, 18], [11, 19, 15],
        [0, 10, 4], [1, 5, 11], [2, 6, 8], [3, 9, 7],
        [0, 14, 1], [2, 3, 15], [4, 5, 12], [6, 13, 7],
        [0, 17, 2], [1, 3, 16], [4, 6, 19], [5, 18, 7],
      ],
    };
    const neighbors = neighborsByUnit[unitCount];
    if (!vertices || !neighbors || vertices.length !== unitCount || neighbors.length !== unitCount) {
      return null;
    }
    return {
      vertices,
      neighborsByUnit: neighbors,
    };
  }

  function pointContactNetworkTargets(
    layout: PointContactNetworkLayout,
    qSide: number,
  ): Vec3[][] | null {
    if (
      layout.vertices.length < 4
      || layout.neighborsByUnit.length !== layout.vertices.length
      || !Number.isFinite(qSide)
      || qSide <= 0
      || layout.neighborsByUnit.some((neighbors, unit) =>
        neighbors.length !== 3
        || new Set(neighbors).size !== 3
        || neighbors.some((neighbor) =>
          !Number.isInteger(neighbor)
          || neighbor < 0
          || neighbor >= layout.vertices.length
          || neighbor === unit))
    ) return null;

    const targetMidpoints = layout.neighborsByUnit.map((neighbors, unit) =>
      neighbors.map((neighbor) =>
        scale(add(layout.vertices[unit]!, layout.vertices[neighbor]!), 0.5)));
    const networkSide = dist(targetMidpoints[0]![0]!, targetMidpoints[0]![1]!);
    if (!Number.isFinite(networkSide) || networkSide <= 0) return null;
    for (let unit = 0; unit < targetMidpoints.length; unit++) {
      const triangle = targetMidpoints[unit]!;
      for (let side = 0; side < 3; side++) {
        if (Math.abs(dist(triangle[side]!, triangle[(side + 1) % 3]!) - networkSide) > networkSide * 1e-8) {
          return null;
        }
      }
    }
    const scaleFactor = qSide / networkSide;
    return targetMidpoints.map((triangle) =>
      triangle.map((point) => scale(point, scaleFactor)));
  }

  function fitPointContactNetworkPoses(
    qPoints: readonly Vec3[],
    layout: PointContactNetworkLayout,
  ): NonNullable<ConnectionTable['seedPoses']> | null {
    if (qPoints.length !== 3) return null;
    const qSide = dist(qPoints[0]!, qPoints[1]!);
    const targets = pointContactNetworkTargets(layout, qSide);
    if (!targets) return null;
    const poses = targets.map((target) => {
      const fit = rigidPointFit(qPoints, target);
      return { rotation: fit.rotation, translation: fit.translation, center: [0, 0, 0] as Vec3 };
    });
    return poses.every((pose) => isFinitePose(pose)) ? poses : null;
  }

  function buildPointContactNetworkConnectionTable(
    model: OrigamiModel,
    unitCount: ReschUnitCount,
    snapshotOmegaT = 0,
    pointQPoints?: readonly Vec3[],
    pointContactNetworkLayout?: PointContactNetworkLayout,
  ): ConnectionTable {
    const invalid = (verificationNote: string): ConnectionTable => ({
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
      pointContactSeed: true,
    });
    const unitNote = unsupportedUnitNote(model);
    if (unitNote) return invalid(unitNote);
    if (unitCount !== 8 && unitCount !== 20) {
      return invalid(`Point-contact network layout is not registered for ${unitCount}U.`);
    }
    const qIds = extractAssemblyQPointIds(model);
    const rim = extractUnitRim(model);
    const layout = pointContactNetworkLayout ?? makePointContactNetworkLayout(unitCount);
    if (!qIds || qIds.length !== 3 || !rim || !layout) {
      return invalid(`${unitCount}U point-contact network requires a triangular RTT unit and a valid 3-regular graph.`);
    }
    const fold = foldUnitKinematic(model, snapshotOmegaT);
    const qPoints = pointQPoints ?? liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints) return invalid('Ordered RTT q points could not be lifted for the point-contact network.');
    if (qPoints.length !== 3 || qPoints.some((point) => point.some((value) => !Number.isFinite(value)))) {
      return invalid('Point-contact network requires three finite folded q points.');
    }
    const poses = fitPointContactNetworkPoses(qPoints, layout);
    if (!poses || poses.length !== unitCount) {
      return invalid('Point-contact network could not produce finite rigid poses with equilateral vertex targets.');
    }
    const connections: UnitConnection[] = [];
    for (let unitA = 0; unitA < unitCount; unitA++) {
      const neighborsA = layout.neighborsByUnit[unitA]!;
      for (let slotA = 0; slotA < neighborsA.length; slotA++) {
        const unitB = neighborsA[slotA]!;
        if (unitA >= unitB) continue;
        const slotB = layout.neighborsByUnit[unitB]!.indexOf(unitA);
        if (slotB < 0) return invalid(`Point-contact network edge ${unitA}-${unitB} is not reciprocal.`);
        connections.push({
          id: `point-network-${unitA}-${unitB}`,
          unitA,
          unitB,
          slotA: `q${slotA + 1}`,
          slotB: `q${slotB + 1}`,
          kind: 'vertex-q',
          source: 'authored',
          flip: false,
        });
      }
    }
    if (connections.length !== (unitCount * 3) / 2) {
      return invalid('Point-contact network must contain exactly three reciprocal contacts per unit.');
    }
    let maxGap = 0;
    for (const connection of connections) {
      const slotA = Number(connection.slotA.slice(1)) - 1;
      const slotB = Number(connection.slotB.slice(1)) - 1;
      maxGap = Math.max(
        maxGap,
        dist(
          applyPose(qPoints[slotA]!, poses[connection.unitA]!),
          applyPose(qPoints[slotB]!, poses[connection.unitB]!),
        ),
      );
    }
    const tolerance = Math.max(meanQSide(qPoints), Number.EPSILON) * POINT_SEED_FIT_REL_TOL;
    if (!Number.isFinite(maxGap) || maxGap > tolerance) {
      return invalid(`Point-contact network residual ${maxGap.toExponential(2)} exceeds ${tolerance.toExponential(2)}.`);
    }
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'verified',
      verificationNote: `${unitCount}U point-contact network declares ${connections.length} q-point joints; max gap ${maxGap.toExponential(2)}. The open network is not a watertight shell.`,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections,
      pointContactSeed: true,
      pointContactNetwork: layout,
      seedPoses: poses,
    };
  }

  function pointContactLoopTargets(
    layout: PointContactLoopLayout,
    qSide: number,
  ): Vec3[][] | null {
    if (
      layout.cycleVertices.length < 3
      || layout.apexRollsRad.length !== layout.cycleVertices.length
      || !Number.isFinite(layout.edgeLength)
      || layout.edgeLength <= 0
      || !Number.isFinite(qSide)
      || qSide <= 0
    ) return null;
    const scaleFactor = qSide / layout.edgeLength;
    const vertices = layout.cycleVertices.map((vertex) => scale(vertex, scaleFactor));
    return vertices.map((p0, index) => {
      const p1 = vertices[(index + 1) % vertices.length]!;
      const edge = sub(p1, p0);
      const edgeDirection = normalise(edge);
      const midpoint = scale(add(p0, p1), 0.5);
      let outward = sub(midpoint, [0, 0, 0]);
      outward = sub(outward, scale(edgeDirection, dot(outward, edgeDirection)));
      if (Math.hypot(...outward) < 1e-10) {
        outward = cross(edgeDirection, Math.abs(edgeDirection[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0]);
      }
      outward = normalise(outward);
      const sideward = normalise(cross(edgeDirection, outward));
      const roll = layout.apexRollsRad[index]!;
      const apexDirection = add(scale(outward, Math.cos(roll)), scale(sideward, Math.sin(roll)));
      const apex = add(midpoint, scale(apexDirection, (Math.sqrt(3) * qSide) / 2));
      return [p0, p1, apex];
    });
  }

  function fitPointContactLoopPoses(
    qPoints: readonly Vec3[],
    layout: PointContactLoopLayout,
  ): NonNullable<ConnectionTable['seedPoses']> | null {
    const qSide = dist(qPoints[0] ?? [0, 0, 0], qPoints[1] ?? [0, 0, 0]);
    const targets = pointContactLoopTargets(layout, qSide);
    if (qPoints.length !== 3 || !targets) return null;
    const poses = targets.map((target) => {
      const fit = rigidPointFit(qPoints, target);
      return { rotation: fit.rotation, translation: fit.translation, center: [0, 0, 0] as Vec3 };
    });
    return poses.every((pose) => isFinitePose(pose)) ? poses : null;
  }

  /** Builds an open cyclic seed with exactly one declared q-point contact per neighboring pair. */
  function buildPointContactLoopConnectionTable(
    model: OrigamiModel,
    unitCount: ReschUnitCount,
    snapshotOmegaT = 0,
    pointQPoints?: readonly Vec3[],
    pointContactLoopLayout?: PointContactLoopLayout,
  ): ConnectionTable {
    const invalid = (verificationNote: string): ConnectionTable => ({
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
      pointContactSeed: true,
    });
    const unitNote = unsupportedUnitNote(model);
    if (unitNote) return invalid(unitNote);
    if (![6, 8, 12, 20].includes(unitCount)) {
      return invalid(`Point-contact loop layout is not registered for ${unitCount}U.`);
    }
    const qIds = extractAssemblyQPointIds(model);
    const rim = extractUnitRim(model);
    const layout = pointContactLoopLayout ?? makePointContactLoopLayout(unitCount);
    if (!qIds || qIds.length !== 3 || !rim || !layout) {
      return invalid(`${unitCount}U point-contact loop requires a triangular RTT unit and a valid equal-edge cycle.`);
    }
    const fold = foldUnitKinematic(model, snapshotOmegaT);
    const lifted = liftUnitRim(model, rim, fold);
    if (!lifted || lifted.q.length !== 3) return invalid('RTT q points could not be lifted for the point-contact loop.');
    const qPoints = pointQPoints ?? liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints) return invalid('Ordered RTT q points could not be lifted for the point-contact loop.');
    if (qPoints.length !== 3 || qPoints.some((point) => point.some((value) => !Number.isFinite(value)))) {
      return invalid('Point-contact loop requires three finite folded q points.');
    }
    const poses = fitPointContactLoopPoses(qPoints, layout);
    if (!poses || poses.length !== unitCount) return invalid('Point-contact loop could not produce finite rigid poses.');
    const connections: UnitConnection[] = Array.from({ length: unitCount }, (_, unitA) => ({
      id: `point-loop-${unitA}`,
      unitA,
      unitB: (unitA + 1) % unitCount,
      slotA: 'q2' as const,
      slotB: 'q1' as const,
      kind: 'vertex-q' as const,
      source: 'authored' as const,
      flip: false,
    }));
    let maxGap = 0;
    for (const connection of connections) {
      const poseA = poses[connection.unitA]!;
      const poseB = poses[connection.unitB]!;
      const pointA = applyPose(qPoints[1]!, poseA);
      const pointB = applyPose(qPoints[0]!, poseB);
      maxGap = Math.max(maxGap, dist(pointA, pointB));
    }
    const tolerance = Math.max(meanQSide(qPoints), Number.EPSILON) * POINT_SEED_FIT_REL_TOL;
    if (!Number.isFinite(maxGap) || maxGap > tolerance) {
      return invalid(`Point-contact loop residual ${maxGap.toExponential(2)} exceeds ${tolerance.toExponential(2)}.`);
    }
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'verified',
      verificationNote: `${unitCount}U point-contact cycle declares ${connections.length} vertex joints; max gap ${maxGap.toExponential(2)}. This is an open point-contact arrangement, not a watertight shell.`,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections,
      pointContactSeed: true,
      pointContactLoop: layout,
      seedPoses: poses,
    };
  }
  if (unitCount === 2) {
    return snapshotGreedyConnectionTable(model, 2, snapshotOmegaT, 0);
  }
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: `${model.reschUnit().label} requires explicitly ordered q1…qN rim points.`,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  if (model.assemblyContactPairing?.pointPairs !== undefined && pointTemplate === undefined) {
    const fold = assemblyFold(model, snapshotOmegaT);
    const qPoints = liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: 'Ordered q-point rim could not be lifted for explicit point contacts.',
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
        pointContactSeed: true,
      };
    }
    return explicitPointContactAssemblyTable(
      unitCount,
      snapshotOmegaT,
      qPoints,
      model.assemblyContactPairing.pointPairs,
    );
  }
  const canInferTemplate = model.assemblyPointCount == null && ((
    model.reschUnitKind === 'triangular'
    && model.isHomogeneousTriangularResch()
  ) || !extractUnitRim(model));
  const selectedTemplate = pointTemplate
    ?? model.assemblyPointTemplate
    ?? (canInferTemplate
      ? inferPointAssemblyTemplate(unitCount, qIds.length)
      : undefined);
  if (selectedTemplate || qIds.length !== 3) {
    if (!selectedTemplate) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: model.assemblyPointCount != null
          ? `Hand-drawn units require explicit q-point contact pairs; no face template is inferred for ${unitCount}U.`
          : `No built-in spherical face template is registered for ${unitCount}U with ${qIds.length} q points.`,
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    if (
      selectedTemplate.unitCount !== unitCount
      || selectedTemplate.faces.length !== unitCount
    ) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: `Point template "${selectedTemplate.id}" is incompatible with `
          + `${unitCount} units and ${qIds.length} ordered q points.`,
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
        pointTemplate: selectedTemplate,
      };
    }
    const fold = assemblyFold(model, snapshotOmegaT);
    const qPoints = liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: 'Ordered q-point rim could not be lifted from the folded unit.',
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    const templateIssue = pointAssemblyTemplateIssue(qPoints, selectedTemplate);
    if (templateIssue) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: templateIssue,
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
        pointTemplate: selectedTemplate,
      };
    }
    const pointAssembly = fitPointAssemblyTemplate(qPoints, selectedTemplate);
    const table: ConnectionTable = {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: '',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: pointAssembly.connections,
      templateVertexContacts: pointAssembly.templateVertexContacts,
      pointTemplate: selectedTemplate,
      pointTemplateUsesPartialQPoints: pointAssembly.usesPartialQPoints,
      templateQPointOrders: pointAssembly.faceQPointOrders.map((order) => [...order]),
      templateScaleFactor: pointAssembly.templateScaleFactor,
      templateFaceCenterRadii: [...pointAssembly.faceCenterRadii],
      templateFaceSolidAngles: pointAssembly.faceSolidAngles,
      templateSolidAngleTotal: pointAssembly.totalSolidAngle,
      templateId: pointAssembly.templateId,
    };
    const graph = inspectConnectionGraph(table);
    const fitOk = faceFitWithinTolerance(qPoints, pointAssembly.maxFaceFitResidual);
    const expectedEdges = selectedTemplate.faces.reduce((sum, face) => sum + face.length, 0) / 2;
    const degreesMatchTemplate = graph.degrees.every((degree, unit) =>
      degree === selectedTemplate.faces[unit]?.length);
    const verified = graph.connected
      && graph.edgeCount === expectedEdges
      && degreesMatchTemplate
      && graph.duplicateEdges === 0
      && graph.selfLoops === 0
      && pointAssembly.connections.length === expectedEdges
      && pointAssembly.connections.every((connection) => connection.sharedQEdge !== undefined)
      && fitOk;
    return {
      ...table,
      verification: verified ? 'verified' : 'unverified',
      verificationNote: verified
        ? `${unitCount}U "${selectedTemplate.id}" ${pointAssembly.usesPartialQPoints
          ? `partial q-point template seed (${Math.min(...pointAssembly.matchedQPointCountByUnit)}`
            + `–${Math.max(...pointAssembly.matchedQPointCountByUnit)} of ${qIds.length} q points per unit); `
            + 'unmatched boundary points are not contacts; max face-fit residual '
          : 'exact point-template seed; max face-fit residual '}`
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}; each edge adjacency shares both q-edge endpoints; `
          + `${pointAssembly.templateVertexContacts.length} vertex-only coincidences are tracked for collision screening.`
        : `${unitCount}U point-template validation failed: ${graph.edgeCount} joints, `
          + `degree ${graph.minDegree}–${graph.maxDegree}, connected=${graph.connected}, `
          + `degreesMatchTemplate=${degreesMatchTemplate}, `
          + `connections=${pointAssembly.connections.length}/${expectedEdges}, `
          + `duplicates=${graph.duplicateEdges}, self-loops=${graph.selfLoops}, fitOk=${fitOk}; max face-fit residual `
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}.`,
    };
  }
  const rim = extractUnitRim(model);
  if (!rim) {
    const fold = assemblyFold(model, snapshotOmegaT);
    const qPoints = liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: 'Ordered q-point rim could not be lifted from the hand-drawn unit.',
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    const pointAssembly = sphericalPointAssembly(qPoints, unitCount);
    if (!pointAssembly) {
      return {
        unitCount,
        snapshotOmegaT,
        snapshotAdsorb: 0,
        verification: 'unverified',
        verificationNote: `No built-in exact ${qIds.length}-point template is registered for ${unitCount}U.`,
        unit1Mirrored: false,
        unit1Flipped: false,
        connections: [],
      };
    }
    const table: ConnectionTable = {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: '',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: pointAssembly.connections,
      templateVertexContacts: pointAssembly.templateVertexContacts,
      pointTemplate: model.assemblyPointTemplate ?? undefined,
      templateFaceSolidAngles: pointAssembly.faceSolidAngles,
      templateSolidAngleTotal: pointAssembly.totalSolidAngle,
      templateId: pointAssembly.templateId,
    };
    const graph = inspectConnectionGraph(table);
    const expectedEdges = (unitCount * qIds.length) / 2;
    const fitOk = faceFitWithinTolerance(qPoints, pointAssembly.maxFaceFitResidual);
    const verified = graph.connected
      && graph.edgeCount === expectedEdges
      && graph.minDegree === qIds.length
      && graph.maxDegree === qIds.length
      && graph.duplicateEdges === 0
      && graph.selfLoops === 0
      && pointAssembly.connections.length === expectedEdges
      && pointAssembly.connections.every((connection) => connection.sharedQEdge !== undefined)
      && fitOk;
    return {
      ...table,
      verification: verified ? 'verified' : 'unverified',
      verificationNote: verified
        ? `${unitCount}U "${pointAssembly.templateId}" exact point-template seed; max face-fit residual `
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}.`
        : `${unitCount}U point-template validation failed: ${graph.edgeCount} joints, `
          + `degree ${graph.minDegree}–${graph.maxDegree}, connected=${graph.connected}, `
          + `fitOk=${fitOk}; max face-fit residual ${pointAssembly.maxFaceFitResidual.toExponential(2)}.`,
    };
  }
  const fold = foldUnitKinematic(model, snapshotOmegaT);
  const lifted = liftUnitRim(model, rim, fold);
  if (!lifted) {
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: 'RTT rim could not be lifted; rule-based table is empty.',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: [],
    };
  }
  if (unitCount === 20) {
    const pointAssembly = sphericalPointAssembly(lifted.q, unitCount)!;
    const table: ConnectionTable = {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: '',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: pointAssembly.connections,
      templateVertexContacts: pointAssembly.templateVertexContacts,
      templateFaceSolidAngles: pointAssembly.faceSolidAngles,
      templateSolidAngleTotal: pointAssembly.totalSolidAngle,
      templateId: pointAssembly.templateId,
    };
    const graph = inspectConnectionGraph(table);
    const fitOk = faceFitWithinTolerance(lifted.q, pointAssembly.maxFaceFitResidual);
    const verified = graph.connected
      && graph.edgeCount === 30
      && graph.minDegree === 3
      && graph.maxDegree === 3
      && graph.duplicateEdges === 0
      && graph.selfLoops === 0
      && pointAssembly.connections.length === 30
      && pointAssembly.connections.every((connection) => connection.sharedQEdge !== undefined)
      && fitOk;
    return {
      ...table,
      verification: verified ? 'verified' : 'unverified',
      verificationNote: verified
        ? `20U icosahedral point adsorption: 30 q-to-q joints; max face-fit residual `
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}.`
        : `20U point-adsorption topology invalid: ${pointAssembly.connections.length} joints, `
          + `${graph.edgeCount} graph edges, degree ${graph.minDegree}–${graph.maxDegree}; `
          + `max face-fit residual ${pointAssembly.maxFaceFitResidual.toExponential(2)}.`,
    };
  }
  if (unitCount === 6 || unitCount === 8 || unitCount === 12) {
    const pointAssembly = sphericalPointAssembly(lifted.q, unitCount)!;
    const graph = inspectConnectionGraph({
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: 'unverified',
      verificationNote: '',
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: pointAssembly.connections,
    });
    const fitOk = faceFitWithinTolerance(lifted.q, pointAssembly.maxFaceFitResidual);
    const verified = graph.connected
      && graph.edgeCount === (unitCount * 3) / 2
      && graph.minDegree === 3
      && graph.maxDegree === 3
      && graph.duplicateEdges === 0
      && graph.selfLoops === 0
      && pointAssembly.connections.every((connection) => connection.sharedQEdge !== undefined)
      && fitOk;
    return {
      unitCount,
      snapshotOmegaT,
      snapshotAdsorb: 0,
      verification: verified ? 'verified' : 'unverified',
      verificationNote: verified
        ? `${unitCount}U ${unitCount === 12 ? 'snub-disphenoid' : 'equilateral'} face assembly: `
          + `${graph.edgeCount} q-point joints; max face-fit residual `
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}.`
          + (unitCount === 12 ? ' Target faces have nonuniform individual Ω; total template Ω is 4π.' : '')
        : `${unitCount}U point-assembly validation failed: ${graph.edgeCount} joints, `
          + `degree ${graph.minDegree}–${graph.maxDegree}; max face-fit residual `
          + `${pointAssembly.maxFaceFitResidual.toExponential(2)}.`,
      unit1Mirrored: false,
      unit1Flipped: false,
      connections: pointAssembly.connections,
      templateVertexContacts: pointAssembly.templateVertexContacts,
      templateFaceSolidAngles: pointAssembly.faceSolidAngles,
      templateSolidAngleTotal: pointAssembly.totalSolidAngle,
      templateId: pointAssembly.templateId,
    };
  }
  const dirs = assemblyDirections(unitCount);
  const pairs = selectPointAdjacency(unitCount, neighborUnitPairs(unitCount));
  const axis = estimateFoldAxis(fold);
  const used = dirs.map(() => new Set<string>());
  const connections: UnitConnection[] = [];
  const pointSlots: RimSlot[] = ['q1', 'q2', 'q3'];

  for (const [ia, ib] of pairs) {
    const Ri = rotationFromToLocal(axis, dirs[ia]);
    const Rj = rotationFromToLocal(axis, dirs[ib]);
    const slotA = pickBestSlot(lifted, pointSlots, used[ia], Ri, dirs[ib]);
    const slotB = pickBestSlot(lifted, pointSlots, used[ib], Rj, dirs[ia]);
    if (!slotA || !slotB) {
      throw new Error(`Could not assign q-point slots for ${unitCount}U adjacency ${ia}-${ib}.`);
    }
    used[ia].add(slotA);
    used[ib].add(slotB);
    const key = `${ia < ib ? `${ia}-${ib}` : `${ib}-${ia}`}:${slotA}:${slotB}`;
    connections.push({
      id: `r${connections.length}:${key}`,
      unitA: ia,
      unitB: ib,
      slotA,
      slotB,
      kind: 'vertex-q',
      source: 'authored',
      flip: false,
    });
  }

  const graph = inspectConnectionGraph({
    unitCount,
    snapshotOmegaT,
    snapshotAdsorb: 0,
    verification: 'unverified',
    verificationNote: '',
    unit1Mirrored: false,
    unit1Flipped: false,
    connections,
  });
  const topologyOk =
    graph.connected
    && graph.selfLoops === 0
    && graph.edgeCount === (unitCount * 3) / 2
    && graph.minDegree === 3
    && graph.maxDegree === 3
    && connections.every((connection) => connection.kind === 'vertex-q');
  const verified = topologyOk;
  return {
    unitCount,
    snapshotOmegaT,
    snapshotAdsorb: 0,
    verification: verified ? 'verified' : 'unverified',
    verificationNote: verified
      ? `${unitCount}U authored 3-regular spherical q-point graph: ${graph.edgeCount} point joints. No inter-unit edge alignment is imposed.`
      : `${unitCount}U point graph invalid: ${graph.edgeCount} joints, degree ${graph.minDegree}–${graph.maxDegree}.`,
    unit1Mirrored: false,
    unit1Flipped: false,
    connections,
  };
}

/** User-authored q-point contacts register a 2U point seed. */
function twoUnitPointConnection(
  pointPairs: readonly { pointA: number; pointB: number; unitA?: number; unitB?: number }[],
): UnitConnection[] {
  return pointPairs.map((pair, index) => ({
    id: `q${index}:u${pair.unitA ?? 1}-u${pair.unitB ?? 2}:q${pair.pointA}:q${pair.pointB}`,
    unitA: (pair.unitA ?? 1) - 1,
    unitB: (pair.unitB ?? 2) - 1,
    slotA: `q${pair.pointA}` as RimSlot,
    slotB: `q${pair.pointB}` as RimSlot,
    kind: 'vertex-q',
    source: 'authored',
    flip: false,
  }));
}

function explicitPointContactAssemblyTable(
  unitCount: ReschUnitCount,
  snapshotOmegaT: number,
  qPoints: readonly Vec3[],
  pointPairs: readonly { unitA?: number; pointA: number; unitB?: number; pointB: number }[],
): ConnectionTable {
  const invalid = (verificationNote: string): ConnectionTable => ({
    unitCount,
    snapshotOmegaT,
    snapshotAdsorb: 0,
    verification: 'unverified',
    verificationNote,
    unit1Mirrored: false,
    unit1Flipped: false,
    connections: [],
    pointContactSeed: true,
  });
  if (pointPairs.length === 0) {
    return invalid('Select at least one explicit q-point contact before generating a point seed.');
  }
  if (pointPairs.some((pair) => {
    const unitA = pair.unitA ?? 1;
    const unitB = pair.unitB ?? 2;
    return !Number.isInteger(unitA)
      || !Number.isInteger(unitB)
      || unitA < 1
      || unitA > unitCount
      || unitB < 1
      || unitB > unitCount
      || unitA === unitB
      || !Number.isInteger(pair.pointA)
      || pair.pointA < 1
      || pair.pointA > qPoints.length
      || !Number.isInteger(pair.pointB)
      || pair.pointB < 1
      || pair.pointB > qPoints.length;
  })) {
    return invalid(`Explicit contacts need distinct unit indices 1…${unitCount} and q indices 1…${qPoints.length}.`);
  }
  const connections = twoUnitPointConnection(pointPairs);
  const poses = seedPointContactGraph(qPoints, unitCount, connections);
  if (!poses) {
    return {
      ...invalid('Explicit point-contact graph is disconnected; connect every unit before seeding.'),
      connections,
    };
  }
  let maxResidual = 0;
  for (const connection of connections) {
    const pointA = qPoints[Number(connection.slotA.slice(1)) - 1]!;
    const pointB = qPoints[Number(connection.slotB.slice(1)) - 1]!;
    const poseA = poses[connection.unitA]!;
    const poseB = poses[connection.unitB]!;
    const worldA = add(applyMat3(poseA.rotation, pointA), poseA.translation);
    const worldB = add(applyMat3(poseB.rotation, pointB), poseB.translation);
    maxResidual = Math.max(maxResidual, dist(worldA, worldB));
  }
  const tolerance = Math.max(meanQSide(qPoints), Number.EPSILON) * POINT_SEED_FIT_REL_TOL;
  const verified = Number.isFinite(maxResidual) && maxResidual <= tolerance;
  return {
    unitCount,
    snapshotOmegaT,
    snapshotAdsorb: 0,
    verification: verified ? 'verified' : 'unverified',
    verificationNote: verified
      ? `${unitCount}U explicit point graph fits ${connections.length} selected q-point contacts; `
        + `max gap ${maxResidual.toExponential(2)}. Rigid-fold motion is not verified.`
      : `Explicit point graph has a maximum fit gap ${maxResidual.toExponential(2)}, exceeding ${tolerance.toExponential(2)}.`,
    unit1Mirrored: false,
    unit1Flipped: false,
    connections,
    pointContactSeed: true,
    seedPoses: verified ? poses : undefined,
  };
}

function seedPointContactGraph(
  qPoints: readonly Vec3[],
  unitCount: number,
  connections: readonly UnitConnection[],
): NonNullable<ConnectionTable['seedPoses']> | null {
  type SeedPose = NonNullable<ConnectionTable['seedPoses']>[number];
  const identity: SeedPose = {
    rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    translation: [0, 0, 0],
    center: [0, 0, 0],
  };
  const poses: Array<SeedPose | undefined> = new Array(unitCount);
  poses[0] = identity;
  const queue = [0];
  const qIndex = (slot: string) => {
    const match = /^q([1-9]\d*)$/.exec(slot);
    return match ? Number(match[1]) - 1 : -1;
  };

  while (queue.length) {
    const parent = queue.shift()!;
    const parentPose = poses[parent]!;
    const neighbors = new Set<number>();
    for (const connection of connections) {
      if (connection.unitA === parent) neighbors.add(connection.unitB);
      if (connection.unitB === parent) neighbors.add(connection.unitA);
    }
    for (const child of neighbors) {
      if (poses[child]) continue;
      const links = connections.filter((connection) =>
        (connection.unitA === parent && connection.unitB === child)
        || (connection.unitB === parent && connection.unitA === child));
      const sourcePoints: Vec3[] = [];
      const targetPoints: Vec3[] = [];
      for (const link of links) {
        const parentIsA = link.unitA === parent;
        const parentQ = qPoints[qIndex(parentIsA ? link.slotA : link.slotB)];
        const childQ = qPoints[qIndex(parentIsA ? link.slotB : link.slotA)];
        if (!parentQ || !childQ) return null;
        sourcePoints.push(childQ);
        targetPoints.push(add(applyMat3(parentPose.rotation, parentQ), parentPose.translation));
      }
      if (sourcePoints.length === 0) continue;
      const fit = sourcePoints.length === 1
        ? {
            rotation: [...parentPose.rotation],
            translation: sub(targetPoints[0]!, applyMat3(parentPose.rotation, sourcePoints[0]!)),
          }
        : rigidPointFit(sourcePoints, targetPoints);
      poses[child] = {
        rotation: fit.rotation,
        translation: fit.translation,
        center: [0, 0, 0],
      };
      queue.push(child);
    }
  }
  if (poses.filter((pose) => pose !== undefined).length !== unitCount) return null;
  return poses as SeedPose[];
}

function inferFlip(lifted: LiftedUnitRim | null, fit: EdgeFitMatch): boolean {
  if (!lifted || fit.kind === 'q') return false;
  const a = lifted.edges.find((e) => e.slot === fit.slotA);
  const b = lifted.edges.find((e) => e.slot === fit.slotB);
  if (!a || !b) return false;
  const same = Math.hypot(a.a[0] - b.a[0], a.a[1] - b.a[1], a.a[2] - b.a[2])
    + Math.hypot(a.b[0] - b.b[0], a.b[1] - b.b[1], a.b[2] - b.b[2]);
  const flip = Math.hypot(a.a[0] - b.b[0], a.a[1] - b.b[1], a.a[2] - b.b[2])
    + Math.hypot(a.b[0] - b.a[0], a.b[1] - b.a[1], a.b[2] - b.a[2]);
  return flip < same;
}

export function buildPointContactLoopConnectionTable(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  snapshotOmegaT = 0,
  pointQPoints?: readonly Vec3[],
  pointContactLoopLayout?: PointContactLoopLayout,
): ConnectionTable {
  return buildRuleBasedConnectionTable(
    model,
    unitCount,
    snapshotOmegaT,
    undefined,
    'point-contact-loop',
    pointQPoints,
    pointContactLoopLayout,
  );
}

export function buildPointContactNetworkConnectionTable(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  snapshotOmegaT = 0,
  pointQPoints?: readonly Vec3[],
  pointContactNetworkLayout?: PointContactNetworkLayout,
): ConnectionTable {
  return buildRuleBasedConnectionTable(
    model,
    unitCount,
    snapshotOmegaT,
    undefined,
    'point-contact-network',
    pointQPoints,
    undefined,
    pointContactNetworkLayout,
  );
}

export function inspectConnectionGraph(table: ConnectionTable): ConnectionGraphInfo {
  const n = table.unitCount;
  const adj: number[][] = Array.from({ length: n }, () => []);
  const edgeSet = new Set<string>();
  let duplicateEdges = 0;
  let selfLoops = 0;
  for (const c of table.connections) {
    if (c.unitA === c.unitB) {
      selfLoops += 1;
      continue;
    }
    const key = undirectedKey(c.unitA, c.unitB);
    if (edgeSet.has(key)) {
      duplicateEdges += 1;
      continue;
    }
    edgeSet.add(key);
    adj[c.unitA].push(c.unitB);
    adj[c.unitB].push(c.unitA);
  }
  const degrees = adj.map((row) => row.length);
  const visited = new Set<number>();
  const stack = [0];
  while (stack.length) {
    const u = stack.pop()!;
    if (visited.has(u)) continue;
    visited.add(u);
    for (const v of adj[u]) stack.push(v);
  }
  const triangles: Array<[number, number, number]> = [];
  const pair = new Set(edgeSet);
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      if (j <= i) continue;
      for (const k of adj[j]) {
        if (k <= j) continue;
        if (pair.has(undirectedKey(i, k))) triangles.push([i, j, k]);
      }
    }
  }
  const rimSlotsPerUnit = 6;
  const used = table.connections.length * 2;
  const unusedSlotsPerUnit = (n * rimSlotsPerUnit - used) / n;
  return {
    nodeCount: n,
    edgeCount: edgeSet.size,
    degrees,
    minDegree: degrees.length ? Math.min(...degrees) : 0,
    maxDegree: degrees.length ? Math.max(...degrees) : 0,
    connected: n <= 1 || visited.size === n,
    duplicateEdges,
    selfLoops,
    triangles,
    unusedSlotsPerUnit,
  };
}

export function slotPoint(lifted: LiftedUnitRim, slot: RimSlot, mirrored: boolean): Vec3 | null {
  const apply = (p: Vec3): Vec3 => (mirrored ? [p[0], p[1], -p[2]] : p);
  if (slot.startsWith('q')) {
    const point = lifted.q[Number(slot.slice(1)) - 1];
    return point ? apply(point) : null;
  }
  const edge = lifted.edges.find((e) => e.slot === slot);
  if (!edge) return null;
  return apply(edge.mid);
}

export function slotEndpoints(
  lifted: LiftedUnitRim,
  slot: RimSlot | VirtualSlot,
  mirrored: boolean,
): { a: Vec3; b: Vec3 } | null {
  if (slot.startsWith('v')) return null;
  const apply = (p: Vec3): Vec3 => (mirrored ? [p[0], p[1], -p[2]] : p);
  if (slot.startsWith('q')) {
    const point = lifted.q[Number(slot.slice(1)) - 1];
    if (!point) return null;
    const p = apply(point);
    return { a: p, b: p };
  }
  const edge = lifted.edges.find((e) => e.slot === slot);
  if (!edge) return null;
  return { a: apply(edge.a), b: apply(edge.b) };
}

export function connectionLabel(c: UnitConnection): string {
  return `U${c.unitA}.${c.slotA}↔U${c.unitB}.${c.slotB}`;
}
