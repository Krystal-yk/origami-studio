import { isBoundaryCrease, OrigamiModel } from './OrigamiModel';
import { Face } from './types';
import { foldTo3D, FoldResult, FacePanelInfo } from './foldTo3D';
import type { UnitConnection } from './connectionTable';
import {
  add,
  applyMat3,
  applyPose,
  dist,
  isFinitePose,
  sub,
  transposeMat3,
  type RigidPose,
  type Vec3,
} from './se3';

export interface InterferenceWarning {
  creaseId: string;
  currentDihedral: number;
  minDihedral: number;
  message: string;
}

export interface FoldCollisionReport {
  creaseWarnings: InterferenceWarning[];
  /** Facets in a mid-plane intersection (zero thickness) or proximity alert (finite thickness). */
  panelCollisionFaceIds: Set<string>;
  hasCollision: boolean;
}

export interface SweptPanelAabbScreen {
  separatedPairCount: number;
  possiblePairs: Array<[string, string]>;
}

export interface InterUnitZeroThicknessReport {
  checkedUnitPairCount: number;
  collidingUnitPairs: Array<[number, number]>;
  collidingPanelPairs: Array<{
    unitA: number;
    unitB: number;
    faceA: string;
    faceB: string;
  }>;
  maxQContactGap: number;
}

export interface InterUnitSweptAabbScreen {
  separatedUnitPairCount: number;
  possibleUnitPairs: Array<[number, number]>;
}

export interface InterUnitSweptTriangleScreen extends InterUnitSweptAabbScreen {
  separatedPanelPairCount: number;
  possiblePanelPairs: Array<{
    unitA: number;
    unitB: number;
    faceA: string;
    faceB: string;
  }>;
  separatedTrianglePairCount: number;
  possibleTrianglePairCount: number;
}

function facesShareEdgeOnPattern(model: OrigamiModel, faceIdA: string, faceIdB: string): boolean {
  const fa = model.faces.get(faceIdA);
  const fb = model.faces.get(faceIdB);
  if (!fa || !fb) return false;
  const ea = new Set<string>();
  for (let i = 0; i < fa.vertexIds.length; i++) {
    const u = fa.vertexIds[i];
    const v = fa.vertexIds[(i + 1) % fa.vertexIds.length];
    ea.add(u < v ? `${u}-${v}` : `${v}-${u}`);
  }
  for (let i = 0; i < fb.vertexIds.length; i++) {
    const u = fb.vertexIds[i];
    const v = fb.vertexIds[(i + 1) % fb.vertexIds.length];
    const k = u < v ? `${u}-${v}` : `${v}-${u}`;
    if (ea.has(k)) return true;
  }
  return false;
}

/**
 * Zero-thickness panels use triangle SAT intersection tests. Finite-thickness
 * panels retain the centroid-distance and 1D projection proximity heuristic.
 */
export function detectPanelFaceProximityCollisions(
  model: OrigamiModel,
  foldResult: FoldResult,
  zeroThickness = false,
): Set<string> {
  const hit = new Set<string>();
  const panels = foldResult.facePanels;
  if (panels.length < 2) return hit;
  if (zeroThickness || model.thickness <= 0) {
    for (let i = 0; i < panels.length; i++) {
      for (let j = i + 1; j < panels.length; j++) {
        const a = panels[i]!;
        const b = panels[j]!;
        if (facesShareEdgeOnPattern(model, a.faceId, b.faceId)) continue;
        if (panelPolygonsIntersect(a.midPlaneVerts, b.midPlaneVerts)) {
          hit.add(a.faceId);
          hit.add(b.faceId);
        }
      }
    }
    return hit;
  }
  const halfThick = Math.max(model.thickness, 0) / 2;
  const slab = 1.55 * halfThick + 1e-4;
  const k = 0.39;

  for (let i = 0; i < panels.length; i++) {
    for (let j = i + 1; j < panels.length; j++) {
      const a = panels[i];
      const b = panels[j];
      if (facesShareEdgeOnPattern(model, a.faceId, b.faceId)) continue;
      if (panelPairTooClose(a, b, halfThick, slab, k)) {
        hit.add(a.faceId);
        hit.add(b.faceId);
      }
    }
  }
  return hit;
}

type Point3 = readonly [number, number, number];

function subtract3(a: Point3, b: Point3): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross3(a: Point3, b: Point3): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a: Point3, b: Point3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function triangleSeparatingAxes(a: readonly Point3[], b: readonly Point3[]): Point3[] {
  const aEdges = [subtract3(a[1]!, a[0]!), subtract3(a[2]!, a[1]!), subtract3(a[0]!, a[2]!)];
  const bEdges = [subtract3(b[1]!, b[0]!), subtract3(b[2]!, b[1]!), subtract3(b[0]!, b[2]!)];
  const aNormal = cross3(aEdges[0]!, aEdges[1]!);
  const bNormal = cross3(bEdges[0]!, bEdges[1]!);
  const axes: Array<[number, number, number]> = [aNormal, bNormal];
  for (const edgeA of aEdges) {
    axes.push(cross3(aNormal, edgeA));
    for (const edgeB of bEdges) axes.push(cross3(edgeA, edgeB));
  }
  for (const edgeB of bEdges) axes.push(cross3(bNormal, edgeB));
  return axes;
}

function triangleIntersectsTriangle(a: readonly Point3[], b: readonly Point3[]): boolean {
  const axes = triangleSeparatingAxes(a, b);

  const coordinateScale = Math.max(
    1,
    ...a.flatMap((point) => point.map(Math.abs)),
    ...b.flatMap((point) => point.map(Math.abs)),
  );
  const tolerance = coordinateScale * 1e-10;
  for (const axis of axes) {
    const length = Math.hypot(...axis);
    if (length <= tolerance) continue;
    const unitAxis: Point3 = [axis[0] / length, axis[1] / length, axis[2] / length];
    const projectionsA = a.map((point) => dot3(point, unitAxis));
    const projectionsB = b.map((point) => dot3(point, unitAxis));
    if (
      Math.max(...projectionsA) < Math.min(...projectionsB) - tolerance
      || Math.max(...projectionsB) < Math.min(...projectionsA) - tolerance
    ) {
      return false;
    }
  }
  return true;
}

function triangleSeparatedOverSweep(
  a: Triangle3,
  b: Triangle3,
  maximumVertexDisplacement: number,
  contact?: { indexA: number; indexB: number },
  contactTolerance = 0,
  contactRelativeDisplacement = maximumVertexDisplacement,
): boolean {
  const axes = triangleSeparatingAxes(a, b);
  if (contact) {
    const normalA = cross3(subtract3(a[1], a[0]), subtract3(a[2], a[0]));
    const normalB = cross3(subtract3(b[1], b[0]), subtract3(b[2], b[0]));
    axes.push(
      [
        normalA[0] + normalB[0],
        normalA[1] + normalB[1],
        normalA[2] + normalB[2],
      ],
      [
        normalA[0] - normalB[0],
        normalA[1] - normalB[1],
        normalA[2] - normalB[2],
      ],
      cross3(normalA, normalB),
    );
  }
  const coordinateScale = Math.max(
    1,
    ...a.flatMap((point) => point.map(Math.abs)),
    ...b.flatMap((point) => point.map(Math.abs)),
  );
  const tolerance = 64 * Number.EPSILON * coordinateScale;
  for (const axis of axes) {
    const axisLength = Math.hypot(...axis);
    if (!(axisLength > tolerance)) continue;
    const unitAxis: Point3 = [
      axis[0] / axisLength,
      axis[1] / axisLength,
      axis[2] / axisLength,
    ];
    if (contact) {
      if (
        contact.indexA < 0 || contact.indexA > 2
        || contact.indexB < 0 || contact.indexB > 2
      ) return false;
      const origin = a[contact.indexA]!;
      const projectionsA = a
        .filter((_, index) => index !== contact.indexA)
        .map((point) => dot3(subtract3(point, origin), unitAxis));
      const projectionsB = b
        .filter((_, index) => index !== contact.indexB)
        .map((point) => dot3(subtract3(point, origin), unitAxis));
      const margin = 2 * contactRelativeDisplacement + contactTolerance + tolerance;
      if (
        Math.max(...projectionsA) + margin <= tolerance
        && Math.min(...projectionsB) - margin > tolerance
      ) return true;
      if (
        Math.max(...projectionsB) + margin <= tolerance
        && Math.min(...projectionsA) - margin > tolerance
      ) return true;
      if (
        Math.min(...projectionsA) - margin >= -tolerance
        && Math.max(...projectionsB) + margin < -tolerance
      ) return true;
      if (
        Math.min(...projectionsB) - margin >= -tolerance
        && Math.max(...projectionsA) + margin < -tolerance
      ) return true;
    } else {
      const projectionsA = a.map((point) => dot3(point, unitAxis));
      const projectionsB = b.map((point) => dot3(point, unitAxis));
      const margin = maximumVertexDisplacement + tolerance;
      if (
        Math.max(...projectionsA) + margin < Math.min(...projectionsB) - margin
        || Math.max(...projectionsB) + margin < Math.min(...projectionsA) - margin
      ) return true;
    }
  }
  return false;
}

function panelPolygonsIntersect(a: readonly Point3[], b: readonly Point3[]): boolean {
  if (a.length < 3 || b.length < 3) return false;
  const trianglesA = triangulatePolygon(a);
  const trianglesB = triangulatePolygon(b);
  return trianglesA.some((triangleA) =>
    trianglesB.some((triangleB) => triangleIntersectsTriangle(triangleA, triangleB)));
}

type Triangle3 = readonly [Point3, Point3, Point3];

function triangulatePolygon(points: readonly Point3[]): Triangle3[] {
  const fallback = (): Triangle3[] => Array.from({ length: points.length - 2 }, (_, index) =>
    [points[0]!, points[index + 1]!, points[index + 2]!] as const);
  if (points.length < 3) return [];

  const normal: [number, number, number] = [0, 0, 0];
  for (let index = 0; index < points.length; index++) {
    const current = points[index]!;
    const next = points[(index + 1) % points.length]!;
    normal[0] += (current[1] - next[1]) * (current[2] + next[2]);
    normal[1] += (current[2] - next[2]) * (current[0] + next[0]);
    normal[2] += (current[0] - next[0]) * (current[1] + next[1]);
  }
  const dominantAxis = normal.reduce(
    (best, component, index) => Math.abs(component) > Math.abs(normal[best]!) ? index : best,
    0,
  );
  if (Math.hypot(...normal) <= 1e-12) return fallback();

  const projected = points.map((point) => dominantAxis === 0
    ? [point[1], point[2]] as const
    : dominantAxis === 1
      ? [point[0], point[2]] as const
      : [point[0], point[1]] as const);
  const coordinateScale = Math.max(1, ...projected.flatMap((point) => point.map(Math.abs)));
  const epsilon = coordinateScale * coordinateScale * 1e-12;
  const cross2 = (a: readonly number[], b: readonly number[], c: readonly number[]) =>
    (b[0]! - a[0]!) * (c[1]! - a[1]!) - (b[1]! - a[1]!) * (c[0]! - a[0]!);
  const signedArea = projected.reduce((sum, point, index) => {
    const next = projected[(index + 1) % projected.length]!;
    return sum + point[0] * next[1] - next[0] * point[1];
  }, 0);
  if (Math.abs(signedArea) <= epsilon) return fallback();

  const winding = Math.sign(signedArea);
  const remaining = projected.map((_, index) => index);
  const triangles: Triangle3[] = [];
  while (remaining.length > 3) {
    let earFound = false;
    for (let cursor = 0; cursor < remaining.length; cursor++) {
      const previous = remaining[(cursor + remaining.length - 1) % remaining.length]!;
      const current = remaining[cursor]!;
      const next = remaining[(cursor + 1) % remaining.length]!;
      if (cross2(projected[previous]!, projected[current]!, projected[next]!) * winding <= epsilon) {
        continue;
      }
      const containsOtherVertex = remaining.some((candidate) => {
        if (candidate === previous || candidate === current || candidate === next) return false;
        const point = projected[candidate]!;
        return (
          cross2(projected[previous]!, projected[current]!, point) * winding >= -epsilon
          && cross2(projected[current]!, projected[next]!, point) * winding >= -epsilon
          && cross2(projected[next]!, projected[previous]!, point) * winding >= -epsilon
        );
      });
      if (containsOtherVertex) continue;

      triangles.push([points[previous]!, points[current]!, points[next]!]);
      remaining.splice(cursor, 1);
      earFound = true;
      break;
    }
    if (!earFound) return fallback();
  }
  triangles.push([
    points[remaining[0]!]!,
    points[remaining[1]!]!,
    points[remaining[2]!]!,
  ]);
  return triangles;
}

function triangleIntersectsBeyondContacts(
  a: readonly Point3[],
  b: readonly Point3[],
  allowedContacts: readonly Point3[],
  allowedSegments: readonly (readonly [Point3, Point3])[],
  tolerance: number,
): boolean {
  if (!triangleIntersectsTriangle(a, b)) return false;
  const edgesA = [subtract3(a[1]!, a[0]!), subtract3(a[2]!, a[1]!), subtract3(a[0]!, a[2]!)];
  const edgesB = [subtract3(b[1]!, b[0]!), subtract3(b[2]!, b[1]!), subtract3(b[0]!, b[2]!)];
  const normalA = cross3(edgesA[0]!, edgesA[1]!);
  const normalB = cross3(edgesB[0]!, edgesB[1]!);
  const lengthA = Math.hypot(...normalA);
  const lengthB = Math.hypot(...normalB);
  if (lengthA <= tolerance || lengthB <= tolerance) return true;
  const unitNormalA: Point3 = [normalA[0] / lengthA, normalA[1] / lengthA, normalA[2] / lengthA];
  const unitNormalB: Point3 = [normalB[0] / lengthB, normalB[1] / lengthB, normalB[2] / lengthB];
  const lineDirectionRaw = cross3(unitNormalA, unitNormalB);
  const lineLength = Math.hypot(...lineDirectionRaw);
  const planeOffset = Math.abs(dot3(subtract3(b[0]!, a[0]!), unitNormalA));
  if (lineLength <= tolerance) {
    if (planeOffset > tolerance) return false;
    const axis = Math.abs(unitNormalA[0]) > Math.abs(unitNormalA[1])
      ? (Math.abs(unitNormalA[0]) > Math.abs(unitNormalA[2]) ? 0 : 2)
      : (Math.abs(unitNormalA[1]) > Math.abs(unitNormalA[2]) ? 1 : 2);
    return coplanarTrianglesIntersectBeyondContacts(
      a,
      b,
      allowedContacts,
      allowedSegments,
      tolerance,
      axis,
    );
  }

  const lineDirection: Point3 = [
    lineDirectionRaw[0] / lineLength,
    lineDirectionRaw[1] / lineLength,
    lineDirectionRaw[2] / lineLength,
  ];
  const cutA = trianglePlaneIntersection(a, b[0]!, unitNormalB, tolerance);
  const cutB = trianglePlaneIntersection(b, a[0]!, unitNormalA, tolerance);
  if (cutA.length === 0 || cutB.length === 0) return false;
  const rangeA = projectedRange(cutA, lineDirection);
  const rangeB = projectedRange(cutB, lineDirection);
  const overlapMin = Math.max(rangeA[0], rangeB[0]);
  const overlapMax = Math.min(rangeA[1], rangeB[1]);
  if (overlapMin > overlapMax + tolerance) return false;
  if (overlapMax - overlapMin > tolerance) {
    const coversOverlap = allowedSegments.some(([start, end]) => {
      const lineAnchor = cutA[0]!;
      const anchorAlong = dot3(lineAnchor, lineDirection);
      const anchorAcross = subtract3(lineAnchor, [
        lineDirection[0] * anchorAlong,
        lineDirection[1] * anchorAlong,
        lineDirection[2] * anchorAlong,
      ]);
      const startAlong = dot3(start, lineDirection);
      const endAlong = dot3(end, lineDirection);
      const startAcross = subtract3(start, [
        lineDirection[0] * startAlong,
        lineDirection[1] * startAlong,
        lineDirection[2] * startAlong,
      ]);
      const endAcross = subtract3(end, [
        lineDirection[0] * endAlong,
        lineDirection[1] * endAlong,
        lineDirection[2] * endAlong,
      ]);
      return Math.hypot(...subtract3(startAcross, anchorAcross)) <= tolerance
        && Math.hypot(...subtract3(endAcross, anchorAcross)) <= tolerance
        && Math.min(startAlong, endAlong) <= overlapMin + tolerance
        && Math.max(startAlong, endAlong) >= overlapMax - tolerance;
    });
    return !coversOverlap;
  }
  const contactCoordinate = (overlapMin + overlapMax) / 2;
  return !allowedContacts.some((contact) =>
    Math.abs(dot3(contact, lineDirection) - contactCoordinate) <= tolerance);
}

function trianglePlaneIntersection(
  triangle: readonly Point3[],
  planePoint: Point3,
  planeNormal: Point3,
  tolerance: number,
): Point3[] {
  const distances = triangle.map((point) => dot3(subtract3(point, planePoint), planeNormal));
  const points: Point3[] = [];
  const addUnique = (point: Point3) => {
    if (!points.some((existing) => dist(existing as Vec3, point as Vec3) <= tolerance)) {
      points.push(point);
    }
  };
  for (let index = 0; index < 3; index++) {
    const next = (index + 1) % 3;
    const a = triangle[index]!;
    const b = triangle[next]!;
    const da = distances[index]!;
    const db = distances[next]!;
    if (Math.abs(da) <= tolerance) addUnique(a);
    if ((da < -tolerance && db > tolerance) || (da > tolerance && db < -tolerance)) {
      const t = da / (da - db);
      addUnique([
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
      ]);
    }
  }
  return points;
}

function projectedRange(points: readonly Point3[], axis: Point3): [number, number] {
  const values = points.map((point) => dot3(point, axis));
  return [Math.min(...values), Math.max(...values)];
}

function coplanarTrianglesIntersectBeyondContacts(
  a: readonly Point3[],
  b: readonly Point3[],
  allowedContacts: readonly Point3[],
  allowedSegments: readonly (readonly [Point3, Point3])[],
  tolerance: number,
  droppedAxis: number,
): boolean {
  type Point2 = [number, number];
  const project = (point: Point3): Point2 => droppedAxis === 0
    ? [point[1], point[2]]
    : droppedAxis === 1 ? [point[0], point[2]] : [point[0], point[1]];
  const cross2 = (u: Point2, v: Point2) => u[0] * v[1] - u[1] * v[0];
  const subtract2 = (u: Point2, v: Point2): Point2 => [u[0] - v[0], u[1] - v[1]];
  const polygonArea = (points: readonly Point2[]) => points.reduce((sum, point, index) => {
    const next = points[(index + 1) % points.length]!;
    return sum + point[0] * next[1] - point[1] * next[0];
  }, 0) / 2;
  const clipSign = Math.sign(polygonArea(b.map(project)));
  let clipped = a.map(project);
  const clipTriangle = b.map(project);
  for (let edgeIndex = 0; edgeIndex < 3 && clipped.length > 0; edgeIndex++) {
    const edgeStart = clipTriangle[edgeIndex]!;
    const edgeEnd = clipTriangle[(edgeIndex + 1) % 3]!;
    const edge = subtract2(edgeEnd, edgeStart);
    const input = clipped;
    clipped = [];
    for (let index = 0; index < input.length; index++) {
      const current = input[index]!;
      const previous = input[(index + input.length - 1) % input.length]!;
      const currentSide = clipSign * cross2(edge, subtract2(current, edgeStart));
      const previousSide = clipSign * cross2(edge, subtract2(previous, edgeStart));
      const currentInside = currentSide >= -tolerance;
      const previousInside = previousSide >= -tolerance;
      if (currentInside !== previousInside) {
        const denominator = previousSide - currentSide;
        if (Math.abs(denominator) > tolerance) {
          const t = previousSide / denominator;
          clipped.push([
            previous[0] + t * (current[0] - previous[0]),
            previous[1] + t * (current[1] - previous[1]),
          ]);
        }
      }
      if (currentInside) clipped.push(current);
    }
  }
  if (clipped.length === 0) return false;
  if (Math.abs(polygonArea(clipped)) > tolerance * tolerance) return true;
  if (allowedSegments.some(([start, end]) => {
    const project = (point: Point3): Point2 => droppedAxis === 0
      ? [point[1], point[2]]
      : droppedAxis === 1 ? [point[0], point[2]] : [point[0], point[1]];
    const start2 = project(start);
    const end2 = project(end);
    const segment = subtract2(end2, start2);
    const lengthSq = segment[0] * segment[0] + segment[1] * segment[1];
    if (lengthSq <= tolerance * tolerance) return false;
    return clipped.every((point) => {
      const offset = subtract2(point, start2);
      const t = (offset[0] * segment[0] + offset[1] * segment[1]) / lengthSq;
      const nearest: Point2 = [start2[0] + t * segment[0], start2[1] + t * segment[1]];
      return t >= -tolerance
        && t <= 1 + tolerance
        && Math.hypot(point[0] - nearest[0], point[1] - nearest[1]) <= tolerance;
    });
  })) return false;
  for (let i = 0; i < clipped.length; i++) {
    for (let j = i + 1; j < clipped.length; j++) {
      if (Math.hypot(
        clipped[i]![0] - clipped[j]![0],
        clipped[i]![1] - clipped[j]![1],
      ) > tolerance) return true;
    }
  }
  return clipped.some((point) => !allowedContacts.some((contact) => {
    const projectedContact = project(contact);
    return Math.hypot(point[0] - projectedContact[0], point[1] - projectedContact[1]) <= tolerance;
  }));
}

function panelPolygonsIntersectBeyondContacts(
  a: readonly Point3[],
  b: readonly Point3[],
  contacts: readonly Point3[],
  segments: readonly (readonly [Point3, Point3])[],
  tolerance: number,
): boolean {
  if (a.length < 3 || b.length < 3) return false;
  const trianglesA = triangulatePolygon(a);
  const trianglesB = triangulatePolygon(b);
  return trianglesA.some((triangleA) =>
    trianglesB.some((triangleB) =>
      triangleIntersectsBeyondContacts(triangleA, triangleB, contacts, segments, tolerance)));
}

function qSlotIndex(slot: string): number {
  const match = /^q([1-9]\d*)$/.exec(slot);
  return match ? Number(match[1]) - 1 : -1;
}

/** Exact-at-sample inter-unit triangle test; only declared q points and shared q edges are exempt. */
export function detectInterUnitZeroThicknessCollisions(
  model: OrigamiModel,
  foldResult: FoldResult,
  poses: readonly RigidPose[],
  qPointIds: readonly string[],
  connections: readonly UnitConnection[],
  pointTolerance: number,
  templateVertexContacts: readonly UnitConnection[] = [],
): InterUnitZeroThicknessReport {
  if (poses.length < 2 || poses.some((pose) => !isFinitePose(pose))) {
    throw new Error('Inter-unit collision test requires at least two finite rigid poses.');
  }
  if (!Number.isFinite(pointTolerance) || pointTolerance <= 0) {
    throw new Error('Inter-unit collision point tolerance must be finite and positive.');
  }
  const posedPanels = poses.map((pose) => foldResult.facePanels.map((panel) => {
    const face = model.faces.get(panel.faceId);
    if (!face) throw new Error(`Missing panel face "${panel.faceId}" during inter-unit collision test.`);
    if (
      panel.midPlaneVerts.length < 3
      || panel.midPlaneVerts.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
    ) {
      throw new Error(`Panel "${panel.faceId}" has invalid mid-plane vertices.`);
    }
    const vertices = panel.midPlaneVerts.map((point) => applyPose(point, pose));
    return {
      face,
      vertices,
      bounds: [0, 1, 2].map((axis) => ({
        min: Math.min(...vertices.map((point) => point[axis]!)),
        max: Math.max(...vertices.map((point) => point[axis]!)),
      })),
    };
  }));
  const contactsByPair = new Map<string, Array<{ qIdA: string; qIdB: string; point: Vec3; gap: number }>>();
  const sharedEdgesByPair = new Map<string, Array<{
    qIdAStart: string;
    qIdAEnd: string;
    qIdBStart: string;
    qIdBEnd: string;
    start: Vec3;
    end: Vec3;
    maxGap: number;
  }>>();
  let maxQContactGap = 0;
  for (const connection of [...connections, ...templateVertexContacts]) {
    if (connection.kind !== 'vertex-q') continue;
    if (
      !Number.isInteger(connection.unitA)
      || !Number.isInteger(connection.unitB)
      || connection.unitA < 0
      || connection.unitB < 0
      || connection.unitA >= poses.length
      || connection.unitB >= poses.length
      || connection.unitA === connection.unitB
    ) {
      throw new Error(`Point contact "${connection.id}" has invalid unit indices.`);
    }
    const indexA = qSlotIndex(connection.slotA);
    const indexB = qSlotIndex(connection.slotB);
    const qIdA = qPointIds[indexA];
    const qIdB = qPointIds[indexB];
    const poseA = poses[connection.unitA];
    const poseB = poses[connection.unitB];
    const pointA = qIdA ? foldResult.vertexPositions.get(qIdA) : undefined;
    const pointB = qIdB ? foldResult.vertexPositions.get(qIdB) : undefined;
    if (indexA < 0 || indexB < 0 || !qIdA || !qIdB || !poseA || !poseB || !pointA || !pointB) {
      throw new Error(`Point contact "${connection.id}" is missing its q point or unit pose.`);
    }
    const worldA = applyPose(pointA, poseA);
    const worldB = applyPose(pointB, poseB);
    const gap = dist(worldA, worldB);
    maxQContactGap = Math.max(maxQContactGap, gap);
    const key = connection.unitA < connection.unitB
      ? `${connection.unitA}:${connection.unitB}`
      : `${connection.unitB}:${connection.unitA}`;
    const forward = connection.unitA < connection.unitB;
    const pairContacts = contactsByPair.get(key) ?? [];
    pairContacts.push({
      qIdA: forward ? qIdA : qIdB,
      qIdB: forward ? qIdB : qIdA,
      point: [
        (worldA[0] + worldB[0]) / 2,
        (worldA[1] + worldB[1]) / 2,
        (worldA[2] + worldB[2]) / 2,
      ],
      gap,
    });
    contactsByPair.set(key, pairContacts);
    if (connection.sharedQEdge) {
      const indexAEnd = qSlotIndex(connection.sharedQEdge.slotAEnd);
      const indexBEnd = qSlotIndex(connection.sharedQEdge.slotBEnd);
      const qIdAEnd = qPointIds[indexAEnd];
      const qIdBEnd = qPointIds[indexBEnd];
      const pointAEnd = qIdAEnd ? foldResult.vertexPositions.get(qIdAEnd) : undefined;
      const pointBEnd = qIdBEnd ? foldResult.vertexPositions.get(qIdBEnd) : undefined;
      if (indexAEnd < 0 || indexBEnd < 0 || !qIdAEnd || !qIdBEnd || !pointAEnd || !pointBEnd) {
        throw new Error(`Point contact "${connection.id}" has an invalid shared q-edge endpoint.`);
      }
      const worldAEnd = applyPose(pointAEnd, poseA);
      const worldBEnd = applyPose(pointBEnd, poseB);
      const endGap = dist(worldAEnd, worldBEnd);
      maxQContactGap = Math.max(maxQContactGap, endGap);
      pairContacts.push({
        qIdA: forward ? qIdAEnd : qIdBEnd,
        qIdB: forward ? qIdBEnd : qIdAEnd,
        point: [
          (worldAEnd[0] + worldBEnd[0]) / 2,
          (worldAEnd[1] + worldBEnd[1]) / 2,
          (worldAEnd[2] + worldBEnd[2]) / 2,
        ],
        gap: endGap,
      });
      const sharedEdges = sharedEdgesByPair.get(key) ?? [];
      sharedEdges.push({
        qIdAStart: forward ? qIdA : qIdB,
        qIdAEnd: forward ? qIdAEnd : qIdBEnd,
        qIdBStart: forward ? qIdB : qIdA,
        qIdBEnd: forward ? qIdBEnd : qIdAEnd,
        start: [
          (worldA[0] + worldB[0]) / 2,
          (worldA[1] + worldB[1]) / 2,
          (worldA[2] + worldB[2]) / 2,
        ],
        end: [
          (worldAEnd[0] + worldBEnd[0]) / 2,
          (worldAEnd[1] + worldBEnd[1]) / 2,
          (worldAEnd[2] + worldBEnd[2]) / 2,
        ],
        maxGap: Math.max(gap, endGap),
      });
      sharedEdgesByPair.set(key, sharedEdges);
    }
  }

  const collidingUnitPairs: Array<[number, number]> = [];
  const collidingPanelPairs: InterUnitZeroThicknessReport['collidingPanelPairs'] = [];
  let checkedUnitPairCount = 0;
  for (let unitA = 0; unitA < poses.length; unitA++) {
    for (let unitB = unitA + 1; unitB < poses.length; unitB++) {
      checkedUnitPairCount++;
      const contactKey = `${unitA}:${unitB}`;
      const pairContacts = contactsByPair.get(contactKey) ?? [];
      const pairEdges = sharedEdgesByPair.get(contactKey) ?? [];
      let pairCollides = false;
      let collidingPanelPair: InterUnitZeroThicknessReport['collidingPanelPairs'][number] | null = null;
      for (const panelA of posedPanels[unitA]!) {
        for (const panelB of posedPanels[unitB]!) {
          const scale = Math.max(
            1,
            ...panelA.vertices.flatMap((point) => point.map(Math.abs)),
            ...panelB.vertices.flatMap((point) => point.map(Math.abs)),
          );
          const tolerance = Math.max(pointTolerance, 64 * Number.EPSILON * scale);
          const boxesOverlap = panelA.bounds.every((intervalA, axis) => {
            const intervalB = panelB.bounds[axis]!;
            return intervalA.max + tolerance >= intervalB.min
              && intervalB.max + tolerance >= intervalA.min;
          });
          if (!boxesOverlap) continue;
          const allowedContacts = pairContacts
            .filter((contact) =>
              contact.gap <= pointTolerance
              && panelA.face.vertexIds.includes(contact.qIdA)
              && panelB.face.vertexIds.includes(contact.qIdB))
            .map((contact) => contact.point);
          const allowedSegments = pairEdges
            .filter((edge) =>
              edge.maxGap <= pointTolerance
              && panelA.face.vertexIds.includes(edge.qIdAStart)
              && panelA.face.vertexIds.includes(edge.qIdAEnd)
              && panelB.face.vertexIds.includes(edge.qIdBStart)
              && panelB.face.vertexIds.includes(edge.qIdBEnd))
            .map((edge) => [edge.start, edge.end] as const);
          if (panelPolygonsIntersectBeyondContacts(
            panelA.vertices,
            panelB.vertices,
            allowedContacts,
            allowedSegments,
            tolerance,
          )) {
            pairCollides = true;
            collidingPanelPair = {
              unitA,
              unitB,
              faceA: panelA.face.id,
              faceB: panelB.face.id,
            };
            break;
          }
        }
        if (pairCollides) break;
      }
      if (pairCollides) {
        collidingUnitPairs.push([unitA, unitB]);
        if (collidingPanelPair) collidingPanelPairs.push(collidingPanelPair);
      }
    }
  }
  return { checkedUnitPairCount, collidingUnitPairs, collidingPanelPairs, maxQContactGap };
}

/**
 * Conservative unit-pair sweep screen in a shared rigid frame. Intended q-point
 * contacts are not exempted here, so any overlapping expanded boxes stay unresolved.
 */
export function screenInterUnitSweptPanels(
  foldResult: FoldResult,
  poses: readonly RigidPose[],
  maximumVertexDisplacement: number,
  candidateUnitPairs?: readonly [number, number][],
): InterUnitSweptAabbScreen {
  if (poses.length < 2 || poses.some((pose) => !isFinitePose(pose))) {
    throw new Error('Inter-unit sweep screening requires at least two finite rigid poses.');
  }
  if (!Number.isFinite(maximumVertexDisplacement) || maximumVertexDisplacement < 0) {
    throw new Error('Inter-unit sweep displacement bound must be finite and non-negative.');
  }

  const anchor = poses[0]!;
  const inverseAnchorRotation = transposeMat3(anchor.rotation);
  const toAnchorFrame = (point: Vec3): Vec3 => add(
    applyMat3(inverseAnchorRotation, sub(point, anchor.translation)),
    anchor.center,
  );
  const posedPanels = poses.map((pose) => foldResult.facePanels.map((panel) => {
    if (
      panel.midPlaneVerts.length < 3
      || panel.midPlaneVerts.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
    ) {
      throw new Error(`Panel "${panel.faceId}" has invalid mid-plane vertices.`);
    }
    const vertices = panel.midPlaneVerts.map((point) =>
      toAnchorFrame(applyPose(point, pose)));
    return {
      vertices,
      bounds: [0, 1, 2].map((axis) => ({
        min: Math.min(...vertices.map((point) => point[axis]!)),
        max: Math.max(...vertices.map((point) => point[axis]!)),
      })),
    };
  }));

  let separatedUnitPairCount = 0;
  const possibleUnitPairs: Array<[number, number]> = [];
  const candidatePairKeys = candidateUnitPairs
    ? new Set(candidateUnitPairs.map(([unitA, unitB]) => `${unitA}:${unitB}`))
    : null;
  for (let unitA = 0; unitA < poses.length; unitA++) {
    for (let unitB = unitA + 1; unitB < poses.length; unitB++) {
      if (candidatePairKeys && !candidatePairKeys.has(`${unitA}:${unitB}`)) continue;
      const pairExpansion = maximumVertexDisplacement;
      let pairMayOverlap = false;
      for (const panelA of posedPanels[unitA]!) {
        for (const panelB of posedPanels[unitB]!) {
          const coordinateScale = Math.max(
            1,
            ...panelA.vertices.flatMap((point) => point.map(Math.abs)),
            ...panelB.vertices.flatMap((point) => point.map(Math.abs)),
          );
          const tolerance = 64 * Number.EPSILON * coordinateScale;
          const boxesOverlap = panelA.bounds.every((intervalA, axis) => {
            const intervalB = panelB.bounds[axis]!;
            return intervalA.max + pairExpansion + tolerance >= intervalB.min - pairExpansion
              && intervalB.max + pairExpansion + tolerance >= intervalA.min - pairExpansion;
          });
          if (boxesOverlap) {
            pairMayOverlap = true;
            break;
          }
        }
        if (pairMayOverlap) break;
      }
      if (pairMayOverlap) possibleUnitPairs.push([unitA, unitB]);
      else separatedUnitPairCount++;
    }
  }
  return { separatedUnitPairCount, possibleUnitPairs };
}

/**
 * Refines swept unit-pair AABB overlaps with fixed-axis interval SAT.
 * A declared q contact is accepted only when a plane through that shared
 * vertex separates every other vertex of the two triangles for the interval.
 */
export function screenInterUnitSweptTriangles(
  model: OrigamiModel,
  foldResult: FoldResult,
  poses: readonly RigidPose[],
  qPointIds: readonly string[],
  connections: readonly UnitConnection[],
  pointTolerance: number,
  maximumVertexDisplacement: number,
  templateVertexContacts: readonly UnitConnection[] = [],
  candidateUnitPairs?: readonly [number, number][],
  contactRelativeDisplacement = maximumVertexDisplacement,
): InterUnitSweptTriangleScreen {
  if (poses.length < 2 || poses.some((pose) => !isFinitePose(pose))) {
    throw new Error('Inter-unit triangle sweep requires at least two finite rigid poses.');
  }
  if (!Number.isFinite(pointTolerance) || pointTolerance <= 0) {
    throw new Error('Inter-unit triangle sweep tolerance must be finite and positive.');
  }
  if (!Number.isFinite(maximumVertexDisplacement) || maximumVertexDisplacement < 0) {
    throw new Error('Inter-unit triangle sweep displacement bound must be finite and non-negative.');
  }
  if (!Number.isFinite(contactRelativeDisplacement) || contactRelativeDisplacement < 0) {
    throw new Error('Inter-unit contact-relative displacement bound must be finite and non-negative.');
  }

  const panelsByUnit = poses.map((pose) => foldResult.facePanels.map((panel) => {
    const face = model.faces.get(panel.faceId);
    if (!face) throw new Error(`Missing face "${panel.faceId}" during triangle sweep.`);
    if (
      panel.midPlaneVerts.length < 3
      || panel.midPlaneVerts.length !== face.vertexIds.length
      || panel.midPlaneVerts.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
    ) {
      throw new Error(`Panel "${panel.faceId}" has invalid vertices during triangle sweep.`);
    }
    return {
      face,
      vertices: panel.midPlaneVerts.map((point) => applyPose(point, pose)),
    };
  }));
  const contactsByPair = new Map<string, Array<{
    qIdA: string;
    qIdB: string;
    hasSharedEdge: boolean;
  }>>();
  for (const connection of [...connections, ...templateVertexContacts]) {
    if (connection.kind !== 'vertex-q') continue;
    if (
      !Number.isInteger(connection.unitA)
      || !Number.isInteger(connection.unitB)
      || connection.unitA < 0
      || connection.unitB < 0
      || connection.unitA >= poses.length
      || connection.unitB >= poses.length
      || connection.unitA === connection.unitB
    ) throw new Error(`Point contact "${connection.id}" has invalid unit indices.`);
    const indexA = qSlotIndex(connection.slotA);
    const indexB = qSlotIndex(connection.slotB);
    const qIdA = qPointIds[indexA];
    const qIdB = qPointIds[indexB];
    if (indexA < 0 || indexB < 0 || !qIdA || !qIdB) {
      throw new Error(`Point contact "${connection.id}" is missing a q-point identity.`);
    }
    const forward = connection.unitA < connection.unitB;
    const unitA = Math.min(connection.unitA, connection.unitB);
    const unitB = Math.max(connection.unitA, connection.unitB);
    const key = `${unitA}:${unitB}`;
    const pairContacts = contactsByPair.get(key) ?? [];
    pairContacts.push({
      qIdA: forward ? qIdA : qIdB,
      qIdB: forward ? qIdB : qIdA,
      hasSharedEdge: connection.sharedQEdge !== undefined,
    });
    contactsByPair.set(key, pairContacts);
  }

  let separatedUnitPairCount = 0;
  let separatedPanelPairCount = 0;
  let separatedTrianglePairCount = 0;
  let possibleTrianglePairCount = 0;
  const possibleUnitPairs: Array<[number, number]> = [];
  const possiblePanelPairs: InterUnitSweptTriangleScreen['possiblePanelPairs'] = [];
  const candidatePairKeys = candidateUnitPairs
    ? new Set(candidateUnitPairs.map(([unitA, unitB]) => `${unitA}:${unitB}`))
    : null;
  for (let unitA = 0; unitA < poses.length; unitA++) {
    for (let unitB = unitA + 1; unitB < poses.length; unitB++) {
      if (candidatePairKeys && !candidatePairKeys.has(`${unitA}:${unitB}`)) {
        separatedUnitPairCount++;
        continue;
      }
      let pairMayOverlap = false;
      const pairContacts = contactsByPair.get(`${unitA}:${unitB}`) ?? [];
      for (const panelA of panelsByUnit[unitA]!) {
        for (const panelB of panelsByUnit[unitB]!) {
          if (!sweptAabbsMayOverlap(
            panelA.vertices,
            panelB.vertices,
            maximumVertexDisplacement,
          )) {
            separatedPanelPairCount++;
            continue;
          }
          const panelContacts = pairContacts.filter((contact) =>
            panelA.face.vertexIds.includes(contact.qIdA)
            && panelB.face.vertexIds.includes(contact.qIdB));
          let panelMayOverlap = false;
          if (panelA.vertices.length !== 3 || panelB.vertices.length !== 3) {
            possibleTrianglePairCount++;
            panelMayOverlap = true;
          } else {
            const trianglesA = triangulatePolygon(panelA.vertices);
            const trianglesB = triangulatePolygon(panelB.vertices);
            for (const triangleA of trianglesA) {
              const indicesA = triangleA.map((point) => panelA.vertices.indexOf(point as Vec3));
              for (const triangleB of trianglesB) {
                const indicesB = triangleB.map((point) => panelB.vertices.indexOf(point as Vec3));
                if (!sweptAabbsMayOverlap(
                  triangleA,
                  triangleB,
                  maximumVertexDisplacement,
                )) {
                  separatedTrianglePairCount++;
                  continue;
                }
                const triangleContacts = panelContacts.flatMap((contact) => {
                  if (contact.hasSharedEdge) return [];
                  const vertexIndexA = panelA.face.vertexIds.indexOf(contact.qIdA);
                  const vertexIndexB = panelB.face.vertexIds.indexOf(contact.qIdB);
                  const indexA = indicesA.indexOf(vertexIndexA);
                  const indexB = indicesB.indexOf(vertexIndexB);
                  const pointA = panelA.vertices[vertexIndexA];
                  const pointB = panelB.vertices[vertexIndexB];
                  const gap = pointA && pointB ? dist(pointA, pointB) : Number.POSITIVE_INFINITY;
                  const contactScale = Math.max(
                    1,
                    ...panelA.vertices.flatMap((point) => point.map(Math.abs)),
                    ...panelB.vertices.flatMap((point) => point.map(Math.abs)),
                  );
                  const numericalContactTolerance = 64 * Number.EPSILON * contactScale;
                  return indexA >= 0
                    && indexB >= 0
                    && gap <= pointTolerance
                    && gap <= numericalContactTolerance
                    ? [{ indexA, indexB, gap }]
                    : [];
                });
                const contact = triangleContacts.length === 1 ? triangleContacts[0] : undefined;
                if (triangleSeparatedOverSweep(
                  triangleA,
                  triangleB,
                  maximumVertexDisplacement,
                  contact,
                  contact ? contact.gap : 0,
                  contactRelativeDisplacement,
                )) {
                  separatedTrianglePairCount++;
                  continue;
                }
                possibleTrianglePairCount++;
                panelMayOverlap = true;
              }
            }
          }
          if (panelMayOverlap) {
            pairMayOverlap = true;
            possiblePanelPairs.push({
              unitA,
              unitB,
              faceA: panelA.face.id,
              faceB: panelB.face.id,
            });
          } else {
            separatedPanelPairCount++;
          }
        }
      }
      if (pairMayOverlap) possibleUnitPairs.push([unitA, unitB]);
      else separatedUnitPairCount++;
    }
  }
  return {
    separatedUnitPairCount,
    possibleUnitPairs,
    separatedPanelPairCount,
    possiblePanelPairs,
    separatedTrianglePairCount,
    possibleTrianglePairCount,
  };
}

/**
 * Conservative zero-thickness sweep broad phase. Every midpoint panel AABB is
 * inflated by a caller-provided bound on the maximum vertex displacement over
 * the interval. A separated pair is clear for that interval; an overlapping
 * pair is only possible, not a confirmed collision.
 */
export function screenZeroThicknessSweptPanels(
  model: OrigamiModel,
  foldResult: FoldResult,
  maximumVertexDisplacement: number,
): SweptPanelAabbScreen {
  if (!Number.isFinite(maximumVertexDisplacement) || maximumVertexDisplacement < 0) {
    throw new Error('Swept screening displacement bound must be finite and non-negative.');
  }
  const panels = foldResult.facePanels;
  const possiblePairs: Array<[string, string]> = [];
  let separatedPairCount = 0;
  for (let i = 0; i < panels.length; i++) {
    for (let j = i + 1; j < panels.length; j++) {
      const a = panels[i]!;
      const b = panels[j]!;
      if (facesShareEdgeOnPattern(model, a.faceId, b.faceId)) continue;
      if (sweptAabbsMayOverlap(
        a.midPlaneVerts,
        b.midPlaneVerts,
        maximumVertexDisplacement,
      )) {
        possiblePairs.push([a.faceId, b.faceId]);
      } else {
        separatedPairCount++;
      }
    }
  }
  return { separatedPairCount, possiblePairs };
}

function sweptAabbsMayOverlap(
  a: readonly Point3[],
  b: readonly Point3[],
  expansion: number,
): boolean {
  if (a.length === 0 || b.length === 0) return false;
  const bounds = (points: readonly Point3[]) => [0, 1, 2].map((axis) => ({
    min: Math.min(...points.map((point) => point[axis]!)),
    max: Math.max(...points.map((point) => point[axis]!)),
  }));
  const boundsA = bounds(a);
  const boundsB = bounds(b);
  const scale = Math.max(
    1,
    ...a.flatMap((point) => point.map(Math.abs)),
    ...b.flatMap((point) => point.map(Math.abs)),
  );
  const pad = 64 * Number.EPSILON * scale;
  return boundsA.every((intervalA, axis) => {
    const intervalB = boundsB[axis]!;
    return intervalA.max + expansion + pad >= intervalB.min - expansion
      && intervalB.max + expansion + pad >= intervalA.min - expansion;
  });
}

function panelPairTooClose(
  a: FacePanelInfo,
  b: FacePanelInfo,
  halfThick: number,
  slab: number,
  k: number,
): boolean {
  const ax = a.centroid[0];
  const ay = a.centroid[1];
  const az = a.centroid[2];
  const cx = b.centroid[0] - ax;
  const cy = b.centroid[1] - ay;
  const cz = b.centroid[2] - az;
  const d = Math.sqrt(cx * cx + cy * cy + cz * cz);
  if (d < 1e-7) return true;
  const ux = cx / d;
  const uy = cy / d;
  const uz = cz / d;

  let aMin = Infinity;
  let aMax = -Infinity;
  for (const v of a.midPlaneVerts) {
    const t =
      (v[0] - ax) * ux + (v[1] - ay) * uy + (v[2] - az) * uz;
    aMin = Math.min(aMin, t);
    aMax = Math.max(aMax, t);
  }
  let bMin = Infinity;
  let bMax = -Infinity;
  for (const v of b.midPlaneVerts) {
    const t = (v[0] - ax) * ux + (v[1] - ay) * uy + (v[2] - az) * uz;
    bMin = Math.min(bMin, t);
    bMax = Math.max(bMax, t);
  }
  const overlap1d = Math.min(aMax, bMax) - Math.max(aMin, bMin);
  if (overlap1d < -slab) return false;

  const minR = Math.min(a.inPlaneRadius, b.inPlaneRadius);
  const dThresh = 2 * halfThick + k * minR;
  return d < dThresh;
}

/** Facet ids that use the given crease as an edge (pattern graph). */
export function facesAdjacentToCrease(model: OrigamiModel, creaseId: string): string[] {
  const c = model.creases.get(creaseId);
  if (!c) return [];
  const out: string[] = [];
  for (const f of model.faces.values()) {
    const ids = f.vertexIds;
    for (let i = 0; i < ids.length; i++) {
      const u = ids[i];
      const v = ids[(i + 1) % ids.length];
      if ((u === c.v1 && v === c.v2) || (u === c.v2 && v === c.v1)) {
        out.push(f.id);
        break;
      }
    }
  }
  return out;
}

export function analyzeFoldCollisions(
  model: OrigamiModel,
  foldFraction: number,
  foldResult?: FoldResult,
  creaseAngleOverrides?: ReadonlyMap<string, number>,
  zeroThickness = false,
): FoldCollisionReport {
  const r = foldResult ?? foldTo3D(model, foldFraction);
  const creaseWarnings = zeroThickness
    ? []
    : detectInterference(model, foldFraction, creaseAngleOverrides);
  const panelCollisionFaceIds = detectPanelFaceProximityCollisions(model, r, zeroThickness);
  const hasCollision = creaseWarnings.length > 0 || panelCollisionFaceIds.size > 0;
  return { creaseWarnings, panelCollisionFaceIds, hasCollision };
}

function distToLine(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): number {
  const num = Math.abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1);
  const den = Math.hypot(y2 - y1, x2 - x1);
  return den === 0 ? 0 : num / den;
}

export function detectInterference(
  model: OrigamiModel,
  foldFraction: number,
  creaseAngleOverrides?: ReadonlyMap<string, number>,
): InterferenceWarning[] {
  const warnings: InterferenceWarning[] = [];
  const thickness = model.thickness;
  if (thickness <= 0) return warnings;

  const edgeToFaces = new Map<string, Face[]>();
  for (const face of model.faces.values()) {
    const ids = face.vertexIds;
    for (let i = 0; i < ids.length; i++) {
      const v1 = ids[i];
      const v2 = ids[(i + 1) % ids.length];
      const k1 = `${v1}-${v2}`;
      const k2 = `${v2}-${v1}`;
      let bucket = edgeToFaces.get(k1) ?? edgeToFaces.get(k2);
      if (!bucket) {
        bucket = [];
        edgeToFaces.set(k1, bucket);
      }
      bucket.push(face);
    }
  }

  for (const crease of model.creases.values()) {
    if (crease.type === 'cut' || crease.type === 'border' || isBoundaryCrease(model, crease.id)) continue;
    const angleOverride = creaseAngleOverrides?.get(crease.id);
    if (angleOverride !== undefined && !Number.isFinite(angleOverride)) {
      throw new Error(`Collision analysis received a non-finite angle for crease "${crease.id}".`);
    }
    const foldAngle = angleOverride ?? model.effectiveFold(crease.id, foldFraction);
    if (foldAngle === 0) continue;

    const faces =
      edgeToFaces.get(`${crease.v1}-${crease.v2}`) ??
      edgeToFaces.get(`${crease.v2}-${crease.v1}`) ??
      [];
    if (faces.length < 2) continue;

    const cV1 = model.getVertex(crease.v1)!;
    const cV2 = model.getVertex(crease.v2)!;

    let hMin = Infinity;
    for (const f of faces) {
      let hMax = 0;
      for (const vId of f.vertexIds) {
        if (vId === crease.v1 || vId === crease.v2) continue;
        const v = model.getVertex(vId)!;
        const d = distToLine(v.x, v.y, cV1.x, cV1.y, cV2.x, cV2.y);
        if (d > hMax) hMax = d;
      }
      if (hMax > 0 && hMax < hMin) hMin = hMax;
    }
    if (hMin === Infinity || hMin === 0) continue;

    const currentAbs = Math.abs(foldAngle);
    const foldedDihedral = Math.PI - currentAbs;
    const minDihedral = 2 * Math.asin(Math.min(1, thickness / (2 * hMin)));

    if (foldedDihedral < minDihedral) {
      const msg = `[Origami] Crease ${crease.id} dihedral ${foldedDihedral.toFixed(
        3,
      )} rad < limit ${minDihedral.toFixed(
        3,
      )} rad — board collision predicted (thickness=${thickness.toFixed(4)}, h=${hMin.toFixed(4)}).`;
      console.warn(msg);
      warnings.push({
        creaseId: crease.id,
        currentDihedral: foldedDihedral,
        minDihedral,
        message: msg,
      });
    }
  }

  return warnings;
}
