import {
  detectInterUnitZeroThicknessCollisions,
  screenInterUnitSweptPanels,
  screenInterUnitSweptTriangles,
} from './interference';
import {
  buildPointContactLoopConnectionTable,
  extractAssemblyQPointIds,
  inferPointAssemblyTemplate,
  sphericalPointAssembly,
  type ConnectionTable,
  type PointContactLoopLayout,
  type UnitConnection,
} from './connectionTable';
import type { PointAssemblyTemplate } from './types';
import { centralFaceId, foldUnitKinematic } from './unitKinematics';
import { extractUnitRim } from './unitRim';
import type { OrigamiModel } from './OrigamiModel';
import type { PolyhedralReschUnitCount } from './sphericalDriveOptimizer';
import { add, scale } from './se3';
import type { RigidPose, Vec3 } from './se3';

const COLLISION_TOLERANCE = 1e-8;
const MAX_SWEEP_DEPTH = 7;

export interface DriveSweepInterval {
  startOmegaT: number;
  endOmegaT: number;
  possibleUnitPairs: Array<[number, number]>;
}

export interface DriveSweepCollision {
  omegaT: number;
  unitPairs: Array<[number, number]>;
}

export interface DriveSweepPossiblePanelPair {
  unitA: number;
  unitB: number;
  faceA: string;
  faceB: string;
  unresolvedIntervalCount: number;
}

export interface DriveSweepEvidence {
  status: 'certified-clear' | 'collision-detected' | 'inconclusive' | 'not-certified';
  method: 'analytic-lipschitz-swept-aabb-triangle-sat';
  staticSampleCount: number;
  sweptIntervalCount: number;
  certifiedClearIntervalCount: number;
  separatedUnitPairIntervalCount: number;
  possibleUnitPairIntervalCount: number;
  maxVertexDisplacementBound: number;
  collisions: DriveSweepCollision[];
  unresolvedIntervals: DriveSweepInterval[];
  possiblePanelPairs: DriveSweepPossiblePanelPair[];
  reason?: string;
}

interface SweepSample {
  fold: ReturnType<typeof foldUnitKinematic>;
  poses: RigidPose[];
  qIds: string[];
  connections: UnitConnection[];
  templateVertexContacts?: UnitConnection[];
  collisionPairs: Array<[number, number]>;
  qContactGap: number;
}

interface VertexSpeedBounds {
  world: number;
  contactRelative: number;
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function distanceToLine2d(
  point: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number },
): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy);
  return Math.abs(dx * (a.y - point.y) - (a.x - point.x) * dy) / length;
}

function conservativeVertexSpeedBound(
  model: OrigamiModel,
  layout: PointContactLoopLayout | PointAssemblyTemplate,
  omegaEnd: number,
): VertexSpeedBounds | null {
  const source = model.validatedAnalyticRttUnitSource();
  const rim = extractUnitRim(model);
  if (
    !Number.isFinite(omegaEnd)
    || omegaEnd < 0
    || omegaEnd > Math.PI
    || !source
    || !rim
    || rim.rays.length !== 3
    || source.side <= 0
    || source.gamma < 0
    || [...model.closedLoopWelds.values()].some((weld) => weld.enabled)
  ) return null;
  const isLoop = 'cycleVertices' in layout;
  let templateScaleRadius: number;
  if (isLoop) {
    if (
      layout.cycleVertices.length < 3
      || layout.apexRollsRad.length !== layout.cycleVertices.length
      || !Number.isFinite(layout.edgeLength)
      || layout.edgeLength <= 0
      || layout.cycleVertices.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
      || layout.apexRollsRad.some((roll) => !Number.isFinite(roll))
    ) return null;
    const maxCycleRadius = Math.max(...layout.cycleVertices.map((vertex) => Math.hypot(...vertex)));
    templateScaleRadius = (maxCycleRadius + (Math.sqrt(3) * layout.edgeLength) / 2)
      / layout.edgeLength;
  } else {
    if (
      layout.vertices.length < 4
      || layout.faces.length < 4
      || layout.faces.some((face) => face.length < 3)
      || layout.vertices.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
    ) return null;
    const templateCenter = layout.center ?? scale(
      layout.vertices.reduce((sum, vertex) => add(sum, vertex), [0, 0, 0] as Vec3),
      1 / layout.vertices.length,
    );
    const maxTemplateRadius = Math.max(...layout.vertices.map((vertex) =>
      distance(vertex, templateCenter)));
    const minTemplateEdge = Math.min(...layout.faces.flatMap((face) =>
      face.map((vertex, index) => {
        const next = face[(index + 1) % face.length];
        const a = layout.vertices[vertex];
        const b = next === undefined ? undefined : layout.vertices[next];
        return a && b ? distance(a, b) : Number.NaN;
      })));
    if (
      !Number.isFinite(maxTemplateRadius)
      || !Number.isFinite(minTemplateEdge)
      || minTemplateEdge <= 0
    ) return null;
    templateScaleRadius = maxTemplateRadius / minTemplateEdge;
  }

  const edgeGraph = new Map<string, Map<string, number>>();
  for (const face of model.faces.values()) {
    for (let index = 0; index < face.vertexIds.length; index++) {
      const aId = face.vertexIds[index]!;
      const bId = face.vertexIds[(index + 1) % face.vertexIds.length]!;
      const a = model.getVertex(aId);
      const b = model.getVertex(bId);
      if (!a || !b) return null;
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      if (!(length > 0) || !Number.isFinite(length)) return null;
      if (!edgeGraph.has(aId)) edgeGraph.set(aId, new Map());
      if (!edgeGraph.has(bId)) edgeGraph.set(bId, new Map());
      edgeGraph.get(aId)!.set(bId, length);
      edgeGraph.get(bId)!.set(aId, length);
    }
  }
  if (edgeGraph.size < 3) return null;
  let surfacePathDiameter = 0;
  for (const sourceId of edgeGraph.keys()) {
    const distances = new Map([...edgeGraph.keys()].map((id) => [id, Number.POSITIVE_INFINITY]));
    const remaining = new Set(edgeGraph.keys());
    distances.set(sourceId, 0);
    while (remaining.size > 0) {
      let nearestId: string | null = null;
      let nearestDistance = Number.POSITIVE_INFINITY;
      for (const id of remaining) {
        const distance = distances.get(id)!;
        if (distance < nearestDistance) {
          nearestDistance = distance;
          nearestId = id;
        }
      }
      if (nearestId === null || !Number.isFinite(nearestDistance)) return null;
      remaining.delete(nearestId);
      for (const [neighborId, edgeLength] of edgeGraph.get(nearestId)!) {
        const candidateDistance = nearestDistance + edgeLength;
        if (candidateDistance < distances.get(neighborId)!) {
          distances.set(neighborId, candidateDistance);
        }
      }
    }
    surfacePathDiameter = Math.max(surfacePathDiameter, ...distances.values());
  }
  if (!(surfacePathDiameter > 0) || !Number.isFinite(surfacePathDiameter)) return null;

  const rootFaceId = centralFaceId(model, rim);
  if (!rootFaceId) return null;
  // Only certify the canonical RTT propagation: one stationary central face
  // and one driven mountain hinge per remaining face.
  const drivenHinges = rim.rays.map((ray) => {
    const crease = model.creases.get(ray.mId);
    if (!crease) return null;
    const a = model.getVertex(crease.v1);
    const b = model.getVertex(crease.v2);
    return a && b && Math.hypot(b.x - a.x, b.y - a.y) > 0
      ? { crease, a, b }
      : null;
  });
  if (drivenHinges.some((hinge) => hinge === null)) return null;
  let maxLocalHingeLever = 0;
  const usedHingeIds = new Set<string>();
  const drivenFaceIds = new Set<string>();
  const hingeFaceById = new Map<string, { a: { x: number; y: number }; b: { x: number; y: number } }>();
  for (const face of model.faces.values()) {
    if (face.id === rootFaceId) continue;
    const hinges = drivenHinges.filter((hinge) =>
      face.vertexIds.includes(hinge!.crease.v1)
      && face.vertexIds.includes(hinge!.crease.v2));
    if (hinges.length !== 1) return null;
    const hinge = hinges[0]!;
    if (usedHingeIds.has(hinge.crease.id)) return null;
    usedHingeIds.add(hinge.crease.id);
    drivenFaceIds.add(face.id);
    hingeFaceById.set(face.id, { a: hinge.a, b: hinge.b });
    for (const vertexId of face.vertexIds) {
      const vertex = model.getVertex(vertexId);
      if (!vertex) return null;
      maxLocalHingeLever = Math.max(
        maxLocalHingeLever,
        distanceToLine2d(vertex, hinge.a, hinge.b),
      );
    }
  }
  const rootFace = model.faces.get(rootFaceId);
  if (!rootFace) return null;
  if (
    drivenFaceIds.size !== model.faces.size - 1
    || usedHingeIds.size !== rim.rays.length
    || drivenHinges.some((hinge) =>
      !rootFace.vertexIds.includes(hinge!.crease.v1)
      || !rootFace.vertexIds.includes(hinge!.crease.v2))
  ) return null;
  let maxQHingeLever = 0;
  for (const ray of rim.rays) {
    const q = model.getVertex(ray.qId);
    if (!q) return null;
    const faces = [...model.faces.values()].filter((candidate) =>
      candidate.id !== rootFaceId
      && candidate.vertexIds.includes(ray.qId)
      && hingeFaceById.has(candidate.id));
    if (faces.length === 0) return null;
    for (const face of faces) {
      const hinge = hingeFaceById.get(face.id)!;
      maxQHingeLever = Math.max(maxQHingeLever, distanceToLine2d(q, hinge.a, hinge.b));
    }
  }

  const endAlpha = Math.PI / 3 - Math.atan(
    (2 * Math.cos(omegaEnd) + 1) / Math.sqrt(3),
  );
  const minCosine = Math.cos(endAlpha);
  const stationaryCosine = Math.min(1, Math.max(minCosine, -source.gamma / 2));
  const qSideRadicand = source.gamma * source.gamma
    + 4 * source.gamma * stationaryCosine
    + 4 * stationaryCosine * stationaryCosine
    + 3;
  if (!(qSideRadicand > 0) || !Number.isFinite(qSideRadicand)) return null;
  const minQSide = (source.side / 2) * Math.sqrt(qSideRadicand);
  if (!(minQSide > 0) || !Number.isFinite(minQSide)) return null;

  const alphaSpeedBound = 2 / Math.sqrt(3);
  const localVertexSpeedBound = maxLocalHingeLever * alphaSpeedBound;
  const qPointSpeedBound = maxQHingeLever * alphaSpeedBound;
  const qFrameAngularSpeedBound = 12 * qPointSpeedBound / minQSide;
  const contactRelativeSpeedBound = qFrameAngularSpeedBound * surfacePathDiameter
    + localVertexSpeedBound + qPointSpeedBound;
  const worldVertexSpeedBound = 2 * templateScaleRadius * qPointSpeedBound
    + contactRelativeSpeedBound;
  return Number.isFinite(worldVertexSpeedBound)
    && worldVertexSpeedBound >= 0
    && Number.isFinite(contactRelativeSpeedBound)
    && contactRelativeSpeedBound >= 0
    ? { world: worldVertexSpeedBound, contactRelative: contactRelativeSpeedBound }
    : null;
}

function evaluateSweepSample(
  model: OrigamiModel,
  unitCount: PolyhedralReschUnitCount,
  omegaT: number,
  table: ConnectionTable,
  verifyStaticCollision: boolean,
): SweepSample | null {
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds || qIds.length !== 3) return null;
  const fold = foldUnitKinematic(model, omegaT);
  if (fold.closureAudit?.status !== 'measured-constraints-satisfied') return null;
  const qPoints: Vec3[] = [];
  for (const id of qIds) {
    const point = fold.vertexPositions.get(id);
    if (!point) return null;
    qPoints.push(point);
  }
  let poses: RigidPose[];
  let connections: UnitConnection[];
  let templateVertexContacts: UnitConnection[] | undefined;
  if (table.pointContactLoop) {
    const pointLoopTable = buildPointContactLoopConnectionTable(
      model,
      unitCount,
      omegaT,
      qPoints,
      table.pointContactLoop,
    );
    if (pointLoopTable.verification !== 'verified' || !pointLoopTable.seedPoses) return null;
    poses = pointLoopTable.seedPoses;
    connections = pointLoopTable.connections;
  } else {
    const template = table.pointTemplate ?? inferPointAssemblyTemplate(unitCount, qPoints.length);
    if (!template) return null;
    const assembly = sphericalPointAssembly(
      qPoints,
      unitCount,
      template,
      undefined,
      table.templateQPointOrders,
    );
    const qSide = qPoints.reduce((sum, point, index) =>
      sum + distance(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
    if (
      !assembly
      || assembly.maxFaceFitResidual > qSide * 1e-8
    ) return null;
    poses = assembly.poses;
    connections = assembly.connections;
    templateVertexContacts = assembly.templateVertexContacts;
  }
  const collision = verifyStaticCollision
    ? detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      poses,
      qIds,
      connections,
      COLLISION_TOLERANCE,
      templateVertexContacts,
    )
    : null;
  return {
    fold,
    poses,
    qIds,
    connections,
    templateVertexContacts,
    collisionPairs: collision?.collidingUnitPairs ?? [],
    qContactGap: collision?.maxQContactGap ?? 0,
  };
}

function allUnitPairsFor(unitCount: number): Array<[number, number]> {
  const pairs: Array<[number, number]> = [];
  for (let unitA = 0; unitA < unitCount; unitA++) {
    for (let unitB = unitA + 1; unitB < unitCount; unitB++) {
      pairs.push([unitA, unitB]);
    }
  }
  return pairs;
}

export function screenAnalyticDrivePath(
  model: OrigamiModel,
  unitCount: PolyhedralReschUnitCount,
  omegaEnd: number,
  table: ConnectionTable,
  omegaStart = 0,
): DriveSweepEvidence {
  if (
    !Number.isFinite(omegaStart)
    || omegaStart < 0
    || omegaStart > Math.PI
    || !Number.isFinite(omegaEnd)
    || omegaEnd < 0
    || omegaEnd > Math.PI
  ) {
    return {
      status: 'not-certified',
      method: 'analytic-lipschitz-swept-aabb-triangle-sat',
      staticSampleCount: 0,
      sweptIntervalCount: 0,
      certifiedClearIntervalCount: 0,
      separatedUnitPairIntervalCount: 0,
      possibleUnitPairIntervalCount: 0,
      maxVertexDisplacementBound: Number.POSITIVE_INFINITY,
      collisions: [],
      unresolvedIntervals: [],
      possiblePanelPairs: [],
      reason: 'Drive interval endpoints must be finite angles in [0, pi].',
    };
  }
  const sweepLayout = table.pointContactLoop
    ?? table.pointTemplate
    ?? inferPointAssemblyTemplate(unitCount, 3);
  const speedBounds = sweepLayout
    ? conservativeVertexSpeedBound(model, sweepLayout, Math.max(omegaStart, omegaEnd))
    : null;
  if (speedBounds === null) {
    return {
      status: 'not-certified',
      method: 'analytic-lipschitz-swept-aabb-triangle-sat',
      staticSampleCount: 0,
      sweptIntervalCount: 0,
      certifiedClearIntervalCount: 0,
      separatedUnitPairIntervalCount: 0,
      possibleUnitPairIntervalCount: 0,
      maxVertexDisplacementBound: Number.POSITIVE_INFINITY,
      collisions: [],
      unresolvedIntervals: [],
      possiblePanelPairs: [],
      reason: 'No valid analytic point-path displacement bound is available for this model.',
    };
  }

  let staticSampleCount = 0;
  let sweptIntervalCount = 0;
  let certifiedClearIntervalCount = 0;
  let separatedUnitPairIntervalCount = 0;
  let possibleUnitPairIntervalCount = 0;
  let maxVertexDisplacementBound = 0;
  const collisions: DriveSweepCollision[] = [];
  const unresolvedIntervals: DriveSweepInterval[] = [];
  const possiblePanelPairCounts = new Map<string, DriveSweepPossiblePanelPair>();

  const checkSample = (omegaT: number): SweepSample | null => {
    staticSampleCount++;
    const sample = evaluateSweepSample(
      model,
      unitCount,
      omegaT,
      table,
      true,
    );
    if (!sample) return null;
    if (!Number.isFinite(sample.qContactGap) || sample.qContactGap >= COLLISION_TOLERANCE) {
      return null;
    }
    if (sample.collisionPairs.length > 0) {
      collisions.push({ omegaT, unitPairs: sample.collisionPairs });
      return null;
    }
    return sample;
  };

  const start = checkSample(omegaStart);
  if (!start) {
    return {
      status: collisions.length > 0 ? 'collision-detected' : 'inconclusive',
      method: 'analytic-lipschitz-swept-aabb-triangle-sat',
      staticSampleCount,
      sweptIntervalCount,
      certifiedClearIntervalCount,
      separatedUnitPairIntervalCount,
      possibleUnitPairIntervalCount,
      maxVertexDisplacementBound,
      collisions,
      unresolvedIntervals: collisions.length > 0
        ? []
        : [{
            startOmegaT: omegaStart,
            endOmegaT: omegaEnd,
            possibleUnitPairs: allUnitPairsFor(unitCount),
          }],
      possiblePanelPairs: [],
      reason: 'The initial drive endpoint did not pass closure, point-contact, and static-collision checks.',
    };
  }
  const end = omegaStart === omegaEnd ? start : checkSample(omegaEnd);
  if (!end) {
    return {
      status: collisions.length > 0 ? 'collision-detected' : 'inconclusive',
      method: 'analytic-lipschitz-swept-aabb-triangle-sat',
      staticSampleCount,
      sweptIntervalCount,
      certifiedClearIntervalCount,
      separatedUnitPairIntervalCount,
      possibleUnitPairIntervalCount,
      maxVertexDisplacementBound,
      collisions,
      unresolvedIntervals: collisions.length === 0 && omegaStart !== omegaEnd
        ? [{
            startOmegaT: omegaStart,
            endOmegaT: omegaEnd,
            possibleUnitPairs: allUnitPairsFor(unitCount),
          }]
        : [],
      possiblePanelPairs: [],
      reason: 'The selected drive endpoint did not pass closure, point-contact, and static-collision checks.',
    };
  }

  const allUnitPairs = allUnitPairsFor(unitCount);

  const visit = (
    startOmegaT: number,
    endOmegaT: number,
    depth: number,
    candidateUnitPairs: readonly [number, number][],
  ): void => {
    if (collisions.length > 0) return;
    sweptIntervalCount++;
    const midpoint = (startOmegaT + endOmegaT) / 2;
    const verifyStaticCollision = depth >= MAX_SWEEP_DEPTH;
    if (verifyStaticCollision) staticSampleCount++;
    const sample = evaluateSweepSample(
      model,
      unitCount,
      midpoint,
      table,
      verifyStaticCollision,
    );
    if (!sample) {
      if (collisions.length === 0) {
        unresolvedIntervals.push({
          startOmegaT,
          endOmegaT,
          possibleUnitPairs: candidateUnitPairs.map(([unitA, unitB]) => [unitA, unitB]),
        });
      }
      return;
    }
    if (
      verifyStaticCollision
      && (!Number.isFinite(sample.qContactGap) || sample.qContactGap >= COLLISION_TOLERANCE)
    ) {
      unresolvedIntervals.push({
        startOmegaT,
        endOmegaT,
        possibleUnitPairs: candidateUnitPairs.map(([unitA, unitB]) => [unitA, unitB]),
      });
      return;
    }
    if (sample.collisionPairs.length > 0) {
      collisions.push({ omegaT: midpoint, unitPairs: sample.collisionPairs });
      return;
    }
    const intervalHalfWidth = (endOmegaT - startOmegaT) / 2;
    const displacementBound = speedBounds.world * intervalHalfWidth;
    const contactRelativeDisplacementBound = speedBounds.contactRelative * intervalHalfWidth;
    maxVertexDisplacementBound = Math.max(maxVertexDisplacementBound, displacementBound);
    const swept = screenInterUnitSweptPanels(
      sample.fold,
      sample.poses,
      displacementBound,
      candidateUnitPairs,
    );
    if (swept.possibleUnitPairs.length === 0) {
      certifiedClearIntervalCount++;
      separatedUnitPairIntervalCount += candidateUnitPairs.length;
      return;
    }
    const narrowPhase = screenInterUnitSweptTriangles(
      model,
      sample.fold,
      sample.poses,
      sample.qIds,
      sample.connections,
      COLLISION_TOLERANCE,
      displacementBound,
      sample.templateVertexContacts,
      swept.possibleUnitPairs,
      contactRelativeDisplacementBound,
    );
    separatedUnitPairIntervalCount +=
      candidateUnitPairs.length - narrowPhase.possibleUnitPairs.length;
    if (narrowPhase.possibleUnitPairs.length === 0) {
      certifiedClearIntervalCount++;
      return;
    }
    if (depth < MAX_SWEEP_DEPTH) {
      visit(startOmegaT, midpoint, depth + 1, narrowPhase.possibleUnitPairs);
      visit(midpoint, endOmegaT, depth + 1, narrowPhase.possibleUnitPairs);
      return;
    }
    possibleUnitPairIntervalCount += narrowPhase.possibleUnitPairs.length;
    for (const panelPair of narrowPhase.possiblePanelPairs) {
      const key = `${panelPair.unitA}:${panelPair.unitB}:${panelPair.faceA}:${panelPair.faceB}`;
      const previous = possiblePanelPairCounts.get(key);
      possiblePanelPairCounts.set(key, {
        ...panelPair,
        unresolvedIntervalCount: (previous?.unresolvedIntervalCount ?? 0) + 1,
      });
    }
    if (narrowPhase.possibleUnitPairs.length > 0) {
      unresolvedIntervals.push({
        startOmegaT,
        endOmegaT,
        possibleUnitPairs: narrowPhase.possibleUnitPairs.map(([unitA, unitB]) => [unitA, unitB]),
      });
    }
  };

  if (omegaStart !== omegaEnd) visit(
    Math.min(omegaStart, omegaEnd),
    Math.max(omegaStart, omegaEnd),
    0,
    allUnitPairs,
  );
  return {
    status: collisions.length > 0
      ? 'collision-detected'
      : unresolvedIntervals.length > 0 ? 'inconclusive' : 'certified-clear',
    method: 'analytic-lipschitz-swept-aabb-triangle-sat',
    staticSampleCount,
    sweptIntervalCount,
    certifiedClearIntervalCount,
    separatedUnitPairIntervalCount,
    possibleUnitPairIntervalCount,
    maxVertexDisplacementBound,
    collisions,
    unresolvedIntervals,
    possiblePanelPairs: [...possiblePanelPairCounts.values()]
      .sort((a, b) => b.unresolvedIntervalCount - a.unresolvedIntervalCount),
  };
}
