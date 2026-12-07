import type { OrigamiModel } from './OrigamiModel';
import type { ConnectionTable, UnitConnection } from './connectionTable';
import {
  buildPointContactLoopConnectionTable,
  buildPointContactNetworkConnectionTable,
  inferPointAssemblyTemplate,
  sphericalPointAssembly,
} from './connectionTable';
import {
  certifyIsolatedRoot,
  interval,
  intervalAdd,
  intervalCos,
  intervalDivide,
  intervalMultiply,
  intervalNegate,
  intervalSin,
  intervalSqrt,
  intervalSubtract,
  intervalMidpoint,
  type CertificationStatus,
  type Interval,
} from './intervalCertification';
import { alphaC } from './alphaDrive';
import { triangleQSide } from './reschCoreGamma';
import { foldUnitKinematic, foldUnitRimPointsInterval } from './unitKinematics';
import { extractUnitRim, liftUnitRim } from './unitRim';
import { twoUnitChiralitySeed } from './reschUnitKinematics';
import {
  add,
  applyMat3,
  cross,
  det3,
  dist,
  mulMat3,
  normalise,
  scale,
  sub,
  transposeMat3,
  type RigidPose,
  type Vec3,
} from './se3';

interface IntervalJet {
  value: Interval;
  derivative: Interval[];
}

type Quaternion = [IntervalJet, IntervalJet, IntervalJet, IntervalJet];
type NumericQuaternion = [number, number, number, number];
type JetVector3 = [IntervalJet, IntervalJet, IntervalJet];
type JetMatrix3 = [JetVector3, JetVector3, JetVector3];
type IntervalVec3 = [Interval, Interval, Interval];

const CONTACTS = 30;
const UNIT_COUNT = 20;
const RELATIVE_POSE_COORDINATES = 6 * (UNIT_COUNT - 1);
const COMPONENTS = ['rotation-x', 'rotation-y', 'rotation-z', 'translation-x', 'translation-y', 'translation-z'] as const;

export interface AnalyticTrianglePointConstruction {
  unitCount: 2 | 6 | 8 | 12 | 20;
  proof: string;
  poses: RigidPose[];
}

export interface AnalyticPointAssemblyPath {
  unitCount: AnalyticTrianglePointConstruction['unitCount'];
  driveInterval: Interval;
  proof: string;
  poseAt(omegaT: number): RigidPose[] | null;
}

export interface PointAssemblyRootCertification {
  status: CertificationStatus;
  selectedSubsystemStatus: CertificationStatus;
  reason: string;
  scope: 'local-template-gauge-slice' | 'analytic-template-construction';
  omegaT: number;
  contactCount: number;
  independentContactCount: number;
  independentEquationCount: number;
  unverifiedScalarConstraintCount: number;
  unverifiedConstraintEnclosures: Interval[];
  exactRedundantContactCount: number;
  exactContactIdentities: Array<{
    dependentConnectionId: string;
    terms: Array<{ connectionId: string; sign: 1 | -1 }>;
  }>;
  unverifiedConstraintLabels: string[];
  relativePoseCoordinateCount: number;
  selectedEquationCount: number;
  gaugeCoordinateIndices: number[];
  freeCoordinateIndices: number[];
  gaugeRadius: number;
  geometryScope: 'analytic-interval-q-points' | 'not-evaluated';
  qPointEnclosures: [IntervalVec3, IntervalVec3, IntervalVec3] | null;
  exactConstructionProof: string | null;
  constructionPoses: RigidPose[] | null;
  seedMaxContactResidual: number | null;
  relativeMobilityDof: number | null;
  globalFrameGaugeDof: 6;
  box: Interval[];
  krawczykImage?: Interval[];
}

function constant(value: number | Interval, dimension: number): IntervalJet {
  return {
    value: typeof value === 'number' ? interval(value) : value,
    derivative: Array.from({ length: dimension }, () => interval(0)),
  };
}

function variable(value: Interval, index: number, dimension: number): IntervalJet {
  return {
    value,
    derivative: Array.from({ length: dimension }, (_, derivativeIndex) =>
      interval(derivativeIndex === index ? 1 : 0)),
  };
}

function addJet(a: IntervalJet, b: IntervalJet): IntervalJet {
  return {
    value: intervalAdd(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalAdd(entry, b.derivative[index]!)),
  };
}

function negateJet(value: IntervalJet): IntervalJet {
  return {
    value: intervalNegate(value.value),
    derivative: value.derivative.map(intervalNegate),
  };
}

function subtractJet(a: IntervalJet, b: IntervalJet): IntervalJet {
  return addJet(a, negateJet(b));
}

function multiplyJet(a: IntervalJet, b: IntervalJet): IntervalJet {
  return {
    value: intervalMultiply(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalAdd(
        intervalMultiply(entry, b.value),
        intervalMultiply(a.value, b.derivative[index]!),
      )),
  };
}

function divideJet(a: IntervalJet, b: IntervalJet): IntervalJet {
  const denominator = intervalMultiply(b.value, b.value);
  return {
    value: intervalDivide(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalDivide(
        intervalSubtract(
          intervalMultiply(entry, b.value),
          intervalMultiply(a.value, b.derivative[index]!),
        ),
        denominator,
      )),
  };
}

function squareRootJet(value: IntervalJet): IntervalJet {
  const root = intervalSqrt(value.value);
  const denominator = intervalMultiply(interval(2), root);
  return {
    value: root,
    derivative: value.derivative.map((entry) =>
      intervalDivide(entry, denominator)),
  };
}

function sineJet(value: IntervalJet): IntervalJet {
  const cosine = intervalCos(value.value);
  return {
    value: intervalSin(value.value),
    derivative: value.derivative.map((entry) =>
      intervalMultiply(cosine, entry)),
  };
}

function cosineJet(value: IntervalJet): IntervalJet {
  const negativeSine = intervalNegate(intervalSin(value.value));
  return {
    value: intervalCos(value.value),
    derivative: value.derivative.map((entry) =>
      intervalMultiply(negativeSine, entry)),
  };
}

function normalizeQuaternion(quaternion: Quaternion): Quaternion {
  const normSquared = quaternion.reduce(
    (sum, component) => addJet(sum, multiplyJet(component, component)),
    constant(0, quaternion[0].derivative.length),
  );
  const norm = squareRootJet(normSquared);
  return quaternion.map((component) => divideJet(component, norm)) as Quaternion;
}

function multiplyQuaternions(a: Quaternion, b: Quaternion): Quaternion {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    subtractJet(
      subtractJet(
        subtractJet(multiplyJet(aw, bw), multiplyJet(ax, bx)),
        multiplyJet(ay, by),
      ),
      multiplyJet(az, bz),
    ),
    addJet(
      addJet(multiplyJet(aw, bx), multiplyJet(ax, bw)),
      subtractJet(multiplyJet(ay, bz), multiplyJet(az, by)),
    ),
    addJet(
      addJet(multiplyJet(aw, by), multiplyJet(ay, bw)),
      subtractJet(multiplyJet(az, bx), multiplyJet(ax, bz)),
    ),
    addJet(
      addJet(multiplyJet(aw, bz), multiplyJet(az, bw)),
      subtractJet(multiplyJet(ax, by), multiplyJet(ay, bx)),
    ),
  ];
}

function rotationMatrix(quaternion: Quaternion): JetMatrix3 {
  const [w, x, y, z] = quaternion;
  const two = constant(2, w.derivative.length);
  const one = constant(1, w.derivative.length);
  const xx = multiplyJet(x, x);
  const yy = multiplyJet(y, y);
  const zz = multiplyJet(z, z);
  const xy = multiplyJet(x, y);
  const xz = multiplyJet(x, z);
  const yz = multiplyJet(y, z);
  const wx = multiplyJet(w, x);
  const wy = multiplyJet(w, y);
  const wz = multiplyJet(w, z);
  return [
    [
      subtractJet(one, multiplyJet(two, addJet(yy, zz))),
      multiplyJet(two, subtractJet(xy, wz)),
      multiplyJet(two, addJet(xz, wy)),
    ],
    [
      multiplyJet(two, addJet(xy, wz)),
      subtractJet(one, multiplyJet(two, addJet(xx, zz))),
      multiplyJet(two, subtractJet(yz, wx)),
    ],
    [
      multiplyJet(two, subtractJet(xz, wy)),
      multiplyJet(two, addJet(yz, wx)),
      subtractJet(one, multiplyJet(two, addJet(xx, yy))),
    ],
  ];
}

function quaternionFromRotation(rotation: readonly number[]): [number, number, number, number] | null {
  if (rotation.length !== 9 || rotation.some((value) => !Number.isFinite(value))) return null;
  const m00 = rotation[0]!;
  const m01 = rotation[1]!;
  const m02 = rotation[2]!;
  const m10 = rotation[3]!;
  const m11 = rotation[4]!;
  const m12 = rotation[5]!;
  const m20 = rotation[6]!;
  const m21 = rotation[7]!;
  const m22 = rotation[8]!;
  const trace = m00 + m11 + m22;
  let w: number;
  let x: number;
  let y: number;
  let z: number;
  if (trace > 0) {
    const scale = Math.sqrt(trace + 1) * 2;
    w = 0.25 * scale;
    x = (m21 - m12) / scale;
    y = (m02 - m20) / scale;
    z = (m10 - m01) / scale;
  } else if (m00 > m11 && m00 > m22) {
    const scale = Math.sqrt(Math.max(0, 1 + m00 - m11 - m22)) * 2;
    if (scale === 0) return null;
    w = (m21 - m12) / scale;
    x = 0.25 * scale;
    y = (m01 + m10) / scale;
    z = (m02 + m20) / scale;
  } else if (m11 > m22) {
    const scale = Math.sqrt(Math.max(0, 1 + m11 - m00 - m22)) * 2;
    if (scale === 0) return null;
    w = (m02 - m20) / scale;
    x = (m01 + m10) / scale;
    y = 0.25 * scale;
    z = (m12 + m21) / scale;
  } else {
    const scale = Math.sqrt(Math.max(0, 1 + m22 - m00 - m11)) * 2;
    if (scale === 0) return null;
    w = (m10 - m01) / scale;
    x = (m02 + m20) / scale;
    y = (m12 + m21) / scale;
    z = 0.25 * scale;
  }
  return [w, x, y, z].every(Number.isFinite) ? [w, x, y, z] : null;
}

function coordinateJet(
  unitIndex: number,
  component: number,
  activeCoordinates: readonly number[],
  bounds: readonly Interval[],
  dimension: number,
): IntervalJet {
  if (unitIndex === 0) return constant(0, dimension);
  const coordinateIndex = (unitIndex - 1) * 6 + component;
  const derivativeIndex = activeCoordinates.indexOf(coordinateIndex);
  return derivativeIndex < 0
    ? constant(0, dimension)
    : variable(bounds[derivativeIndex]!, derivativeIndex, dimension);
}

interface PreparedPose {
  quaternion: NumericQuaternion;
  translation: Vec3;
}

function posePoint(
  localPoint: IntervalVec3,
  unitIndex: number,
  seed: PreparedPose,
  activeCoordinates: readonly number[],
  bounds: readonly Interval[],
  dimension: number,
): JetVector3 {
  const deltaQuaternion = normalizeQuaternion([
    constant(1, dimension),
    coordinateJet(unitIndex, 0, activeCoordinates, bounds, dimension),
    coordinateJet(unitIndex, 1, activeCoordinates, bounds, dimension),
    coordinateJet(unitIndex, 2, activeCoordinates, bounds, dimension),
  ]);
  const seedQuaternion = normalizeQuaternion(
    seed.quaternion.map((value) => constant(value, dimension)) as Quaternion,
  );
  const worldQuaternion = normalizeQuaternion(
    multiplyQuaternions(seedQuaternion, deltaQuaternion),
  );
  const rotation = rotationMatrix(worldQuaternion);
  return [0, 1, 2].map((row) => {
    let point = constant(seed.translation[row]!, dimension);
    for (let column = 0; column < 3; column++) {
      point = addJet(
        point,
        multiplyJet(rotation[row]![column]!, constant(localPoint[column]!, dimension)),
      );
    }
    return addJet(
      point,
      coordinateJet(unitIndex, row + 3, activeCoordinates, bounds, dimension),
    );
  }) as JetVector3;
}

function qPointIndex(slot: string): number | null {
  const match = /^q([1-9]\d*)$/.exec(slot);
  if (!match) return null;
  const index = Number(match[1]) - 1;
  return Number.isSafeInteger(index) ? index : null;
}

interface ContactBasis {
  independent: UnitConnection[];
  identities: PointAssemblyRootCertification['exactContactIdentities'];
}

function contactEndpoint(connection: UnitConnection, side: 'A' | 'B'): string | null {
  const unit = side === 'A' ? connection.unitA : connection.unitB;
  const point = qPointIndex(side === 'A' ? connection.slotA : connection.slotB);
  return point === null || !Number.isInteger(unit) || unit < 0 || unit >= UNIT_COUNT
    ? null
    : `${unit}:q${point}`;
}

function spanningContactBasis(
  connections: readonly UnitConnection[],
): ContactBasis | null {
  const parents = new Map<string, string>();
  const find = (node: string): string => {
    const parent = parents.get(node);
    if (parent === undefined) {
      parents.set(node, node);
      return node;
    }
    if (parent === node) return node;
    const root = find(parent);
    parents.set(node, root);
    return root;
  };
  const adjacency = new Map<string, Array<{
    node: string;
    connectionIndex: number;
    sign: 1 | -1;
  }>>();
  const independent: UnitConnection[] = [];
  const identities: ContactBasis['identities'] = [];

  connections.forEach((connection, connectionIndex) => {
    const endpointA = contactEndpoint(connection, 'A');
    const endpointB = contactEndpoint(connection, 'B');
    if (!endpointA || !endpointB || endpointA === endpointB) return;
    const rootA = find(endpointA);
    const rootB = find(endpointB);
    if (rootA !== rootB) {
      parents.set(rootA, rootB);
      independent.push(connection);
      const fromA = adjacency.get(endpointA) ?? [];
      fromA.push({ node: endpointB, connectionIndex, sign: 1 });
      adjacency.set(endpointA, fromA);
      const fromB = adjacency.get(endpointB) ?? [];
      fromB.push({ node: endpointA, connectionIndex, sign: -1 });
      adjacency.set(endpointB, fromB);
      return;
    }

    const previous = new Map<string, {
      node: string;
      connectionIndex: number;
      sign: 1 | -1;
    } | null>([[endpointA, null]]);
    const queue = [endpointA];
    for (let cursor = 0; cursor < queue.length && !previous.has(endpointB); cursor++) {
      const current = queue[cursor]!;
      for (const edge of adjacency.get(current) ?? []) {
        if (previous.has(edge.node)) continue;
        previous.set(edge.node, {
          node: current,
          connectionIndex: edge.connectionIndex,
          sign: edge.sign,
        });
        queue.push(edge.node);
      }
    }
    if (!previous.has(endpointB)) return;
    const terms: Array<{ connectionId: string; sign: 1 | -1 }> = [];
    let current = endpointB;
    while (current !== endpointA) {
      const step = previous.get(current);
      if (!step) return;
      terms.push({
        connectionId: connections[step.connectionIndex]!.id,
        sign: step.sign,
      });
      current = step.node;
    }
    identities.push({
      dependentConnectionId: connection.id,
      terms: terms.reverse(),
    });
  });
  return independent.length + identities.length === connections.length
    ? { independent, identities }
    : null;
}

function evaluateContacts(
  qPoints: readonly IntervalVec3[],
  connections: readonly UnitConnection[],
  seeds: readonly PreparedPose[],
  activeCoordinates: readonly number[],
  bounds: readonly Interval[],
): IntervalJet[] | null {
  const dimension = activeCoordinates.length;
  const residuals: IntervalJet[] = [];
  for (const connection of connections) {
    const qIndexA = qPointIndex(connection.slotA);
    const qIndexB = qPointIndex(connection.slotB);
    if (
      qIndexA === null || qIndexB === null
      || connection.unitA < 0 || connection.unitA >= seeds.length
      || connection.unitB < 0 || connection.unitB >= seeds.length
      || !qPoints[qIndexA] || !qPoints[qIndexB]
    ) return null;
    const pointA = posePoint(
      qPoints[qIndexA]!, connection.unitA, seeds[connection.unitA]!,
      activeCoordinates, bounds, dimension,
    );
    const pointB = posePoint(
      qPoints[qIndexB]!, connection.unitB, seeds[connection.unitB]!,
      activeCoordinates, bounds, dimension,
    );
    for (let axis = 0; axis < 3; axis++) {
      residuals.push(subtractJet(pointA[axis]!, pointB[axis]!));
    }
  }
  return residuals;
}

function selectIndependentColumns(
  matrix: readonly (readonly number[])[],
  requested: number,
): number[] {
  const rowCount = matrix.length;
  const columnCount = matrix[0]?.length ?? 0;
  if (rowCount === 0 || requested <= 0) return [];
  const target = Math.min(requested, rowCount, columnCount);
  const residualColumns = Array.from({ length: columnCount }, (_, column) =>
    matrix.map((row) => row[column]!));
  const initialMaximum = Math.max(
    ...residualColumns.map((column) => Math.sqrt(column.reduce((sum, value) => sum + value * value, 0))),
  );
  if (!Number.isFinite(initialMaximum) || initialMaximum === 0) return [];
  const basis: number[][] = [];
  const selected: number[] = [];
  const remaining = new Set(Array.from({ length: columnCount }, (_, index) => index));
  while (selected.length < target) {
    let bestIndex = -1;
    let bestNorm = 0;
    let bestResidual: number[] = [];
    for (const index of remaining) {
      const residual = [...residualColumns[index]!];
      for (let pass = 0; pass < 2; pass++) {
        for (const direction of basis) {
          const projection = residual.reduce(
            (sum, value, row) => sum + value * direction[row]!,
            0,
          );
          for (let row = 0; row < rowCount; row++) {
            residual[row] -= projection * direction[row]!;
          }
        }
      }
      const norm = Math.sqrt(residual.reduce((sum, value) => sum + value * value, 0));
      if (norm > bestNorm) {
        bestIndex = index;
        bestNorm = norm;
        bestResidual = residual;
      }
    }
    if (bestIndex < 0 || bestNorm <= initialMaximum * 1e-11) break;
    selected.push(bestIndex);
    remaining.delete(bestIndex);
    basis.push(bestResidual.map((value) => value / bestNorm));
  }
  return selected;
}

function selectIndependentRows(
  matrix: readonly (readonly number[])[],
  requested: number,
): number[] {
  if (matrix.length === 0) return [];
  const transposed = Array.from(
    { length: matrix[0]!.length },
    (_, column) => matrix.map((row) => row[column]!),
  );
  return selectIndependentColumns(transposed, requested);
}

function invertMatrix(matrix: readonly (readonly number[])[]): number[][] | null {
  const size = matrix.length;
  if (size === 0 || matrix.some((row) => row.length !== size)) return null;
  const augmented = matrix.map((row, rowIndex) => [
    ...row,
    ...Array.from({ length: size }, (_, columnIndex) =>
      rowIndex === columnIndex ? 1 : 0),
  ]);
  const scale = Math.max(...matrix.flat().map(Math.abs));
  if (!Number.isFinite(scale) || scale === 0) return null;
  for (let pivotColumn = 0; pivotColumn < size; pivotColumn++) {
    let pivotRow = pivotColumn;
    for (let row = pivotColumn + 1; row < size; row++) {
      if (
        Math.abs(augmented[row]![pivotColumn]!)
        > Math.abs(augmented[pivotRow]![pivotColumn]!)
      ) pivotRow = row;
    }
    const pivot = augmented[pivotRow]![pivotColumn]!;
    if (!Number.isFinite(pivot) || Math.abs(pivot) <= scale * 1e-18) return null;
    [augmented[pivotColumn], augmented[pivotRow]] =
      [augmented[pivotRow]!, augmented[pivotColumn]!];
    for (let column = 0; column < 2 * size; column++) {
      augmented[pivotColumn]![column] /= pivot;
    }
    for (let row = 0; row < size; row++) {
      if (row === pivotColumn) continue;
      const factor = augmented[row]![pivotColumn]!;
      for (let column = 0; column < 2 * size; column++) {
        augmented[row]![column] -= factor * augmented[pivotColumn]![column]!;
      }
    }
  }
  const inverse = augmented.map((row) => row.slice(size));
  return inverse.flat().every(Number.isFinite) ? inverse : null;
}

function failure(
  omegaT: number,
  reason: string,
  radius: number,
  box: Interval[] = [],
  contactCount = 0,
): PointAssemblyRootCertification {
  return {
    status: 'unresolved',
    selectedSubsystemStatus: 'unresolved',
    reason,
    scope: 'local-template-gauge-slice',
    omegaT,
    contactCount,
    independentContactCount: 0,
    independentEquationCount: 0,
    unverifiedScalarConstraintCount: 0,
    unverifiedConstraintEnclosures: [],
    exactRedundantContactCount: 0,
    exactContactIdentities: [],
    unverifiedConstraintLabels: [],
    relativePoseCoordinateCount: RELATIVE_POSE_COORDINATES,
    selectedEquationCount: 0,
    gaugeCoordinateIndices: [],
    freeCoordinateIndices: [],
    gaugeRadius: radius,
    geometryScope: 'not-evaluated',
    qPointEnclosures: null,
    exactConstructionProof: null,
    constructionPoses: null,
    seedMaxContactResidual: null,
    relativeMobilityDof: null,
    globalFrameGaugeDof: 6,
    box,
  };
}

function exactTemplateContactConstruction(
  model: OrigamiModel,
  rim: NonNullable<ReturnType<typeof extractUnitRim>>,
  omegaT: number,
  table: ConnectionTable,
  template: NonNullable<ReturnType<typeof inferPointAssemblyTemplate>>,
  templateAssembly: NonNullable<ReturnType<typeof sphericalPointAssembly>>,
): AnalyticTrianglePointConstruction | null {
  const source = model.validatedAnalyticRttUnitSource();
  const unitCount = table.unitCount;
  if (unitCount !== 6 && unitCount !== 8 && unitCount !== 12 && unitCount !== 20) return null;
  const canonicalTemplate = inferPointAssemblyTemplate(unitCount, 3);
  const expectedTemplateId = unitCount === 20
    ? 'icosahedron-triangular-faces'
    : unitCount === 12
      ? 'snub-disphenoid-triangular-faces'
    : `${unitCount}u-triangular-faces`;
  const expectedContactCount = (unitCount * 3) / 2;
  if (
    !source
    || model.reschUnitKind !== 'triangular'
    || !model.isHomogeneousTriangularResch()
    || model.layers.size !== 1
    || [...rim.rays].some((ray) =>
      model.getVertex(ray.qId)?.layerId !== source.layerId
      || model.getVertex(ray.p90Id)?.layerId !== source.layerId
      || model.getVertex(ray.p30Id)?.layerId !== source.layerId
      || model.getCrease(ray.mId)?.layerId !== source.layerId)
    || !canonicalTemplate
    || template.id !== expectedTemplateId
    || canonicalTemplate.id !== expectedTemplateId
    || JSON.stringify(template.vertices) !== JSON.stringify(canonicalTemplate.vertices)
    || JSON.stringify(template.faces) !== JSON.stringify(canonicalTemplate.faces)
    || template.faces.length !== unitCount
    || template.faces.some((face) => face.length !== 3)
    || templateAssembly.poses.length !== unitCount
    || templateAssembly.faceQPointOrders.length !== unitCount
    || table.verification !== 'verified'
    || table.pointTemplateUsesPartialQPoints
    || table.connections.length !== expectedContactCount
    || table.connections.some((connection) =>
      connection.kind !== 'vertex-q' || !connection.sharedQEdge)
  ) {
    return null;
  }

  const edgeFaces = new Map<string, number[]>();
  template.faces.forEach((face, faceIndex) => {
    face.forEach((vertex, index) => {
      const next = face[(index + 1) % face.length]!;
      const key = vertex < next ? `${vertex}:${next}` : `${next}:${vertex}`;
      edgeFaces.set(key, [...(edgeFaces.get(key) ?? []), faceIndex]);
    });
  });
  const adjacentFaces = new Map<string, number[]>();
  for (const faces of edgeFaces.values()) {
    if (faces.length !== 2) return null;
    const [unitA, unitB] = faces as [number, number];
    const key = unitA < unitB ? `${unitA}:${unitB}` : `${unitB}:${unitA}`;
    adjacentFaces.set(
      key,
      template.faces[unitA]!.filter((vertex) => template.faces[unitB]!.includes(vertex)),
    );
  }
  if (adjacentFaces.size !== expectedContactCount) return null;

  const qByFaceVertex = template.faces.map((face, unitIndex) => {
    const order = templateAssembly.faceQPointOrders[unitIndex]!;
    if (
      order.length !== 3
      || order.some((qIndex) => !Number.isInteger(qIndex) || qIndex < 0 || qIndex > 2)
      || new Set(order).size !== 3
    ) return null;
    return new Map(face.map((vertex, index) => [vertex, order[index]!] as const));
  });
  if (qByFaceVertex.some((mapping) => mapping === null)) return null;

  const matchedEdges = new Set<string>();
  const matchedEndpoints = new Set<string>();
  for (const connection of table.connections) {
    const key = connection.unitA < connection.unitB
      ? `${connection.unitA}:${connection.unitB}`
      : `${connection.unitB}:${connection.unitA}`;
    const sharedVertices = adjacentFaces.get(key);
    const qSlotA = /^q([1-3])$/.exec(connection.slotA);
    const qSlotB = /^q([1-3])$/.exec(connection.slotB);
    const qEdgeEndA = connection.sharedQEdge
      ? /^q([1-3])$/.exec(connection.sharedQEdge.slotAEnd)
      : null;
    const qEdgeEndB = connection.sharedQEdge
      ? /^q([1-3])$/.exec(connection.sharedQEdge.slotBEnd)
      : null;
    const matchedVertices = sharedVertices?.filter((vertex) =>
      qByFaceVertex[connection.unitA]!.get(vertex) === Number(qSlotA?.[1]) - 1
      && qByFaceVertex[connection.unitB]!.get(vertex) === Number(qSlotB?.[1]) - 1);
    const matchedEndVertices = sharedVertices?.filter((vertex) =>
      qByFaceVertex[connection.unitA]!.get(vertex) === Number(qEdgeEndA?.[1]) - 1
      && qByFaceVertex[connection.unitB]!.get(vertex) === Number(qEdgeEndB?.[1]) - 1);
    if (
      !sharedVertices
      || !qSlotA
      || !qSlotB
      || !qEdgeEndA
      || !qEdgeEndB
      || connection.unitA < 0
      || connection.unitA >= UNIT_COUNT
      || connection.unitB < 0
      || connection.unitB >= UNIT_COUNT
      || matchedEdges.has(key)
      || matchedVertices?.length !== 1
      || matchedEndVertices?.length !== 1
      || matchedVertices[0] === matchedEndVertices[0]
    ) {
      return null;
    }
    matchedEdges.add(key);
    matchedEndpoints.add(`${key}:${matchedVertices[0]}`);
    matchedEndpoints.add(`${key}:${matchedEndVertices[0]}`);
  }
  if (
    matchedEdges.size !== expectedContactCount
    || matchedEndpoints.size !== expectedContactCount * 2
  ) return null;

  const analyticQSide = triangleQSide(source.side, alphaC(omegaT), source.gamma);
  if (!Number.isFinite(analyticQSide) || analyticQSide <= 0) return null;
  const templateGeometryProof = unitCount === 12
    ? ' Its snub-disphenoid coordinates are defined by the unique root q of 4q^4 + 20q^3 - 3q^2 - 6q + 1 = 0 in (4/25, 9/50), which makes each of its 12 triangular faces exactly equilateral.'
    : '';
  return {
    unitCount,
    poses: templateAssembly.poses,
    proof: `A constructive exact-existence proof applies to the unchanged analytic RTT source (side ${source.side}, gamma ${source.gamma}): the three q points are 120-degree rotations of one another under the common analytic fold angle, so their exact side is Q = triangleQSide(side, alphaC(omegaT), gamma). The canonical ${unitCount}-face triangular template (${expectedTemplateId}) has congruent equilateral faces${templateGeometryProof} and is scaled to Q; every unit triangle is therefore rigidly congruent to each face. The verified point table maps all ${expectedContactCount} contacts through both endpoints of each shared template edge. This proves a complete point-contact realization exists with full q-edge alignment; it does not claim uniqueness or an isolated root. The exported OBJ is a floating-point representation of this analytic construction.`,
  };
}

function certifyTwoUnitChiralityConstruction(
  model: OrigamiModel,
  omegaT: number,
  table: ConnectionTable,
): AnalyticTrianglePointConstruction | null {
  const source = model.validatedAnalyticRttUnitSource();
  const rim = extractUnitRim(model);
  if (
    !source
    || !rim
    || rim.rays.length !== 3
    || model.reschUnitKind !== 'triangular'
    || !model.isHomogeneousTriangularResch()
    || model.layers.size !== 1
    || table.unitCount !== 2
    || table.verification !== 'verified'
    || table.connections.length !== 3
    || table.connections.some((connection) =>
      connection.kind !== 'vertex-q'
      || ![0, 1].includes(connection.unitA)
      || ![0, 1].includes(connection.unitB)
      || connection.unitA === connection.unitB)
    || table.chirality?.sign !== -1
    || table.chirality.permutation.join(',') !== '0,2,1'
    || rim.rays.some((ray) =>
      model.getVertex(ray.qId)?.layerId !== source.layerId
      || model.getVertex(ray.p90Id)?.layerId !== source.layerId
      || model.getVertex(ray.p30Id)?.layerId !== source.layerId
      || model.getCrease(ray.mId)?.layerId !== source.layerId)
  ) {
    return null;
  }

  const slotIndex = (slot: string): number | null => {
    const match = /^q([1-3])$/.exec(slot);
    return match ? Number(match[1]) - 1 : null;
  };
  const pairedA = new Set<number>();
  const pairedB = new Set<number>();
  for (const connection of table.connections) {
    const indexA = slotIndex(connection.slotA);
    const indexB = slotIndex(connection.slotB);
    if (indexA === null || indexB === null) return null;
    const unit0Index = connection.unitA === 0 ? indexA : indexB;
    const unit1Index = connection.unitA === 0 ? indexB : indexA;
    if (
      unit1Index !== table.chirality.permutation[unit0Index]
      || pairedA.has(unit0Index)
      || pairedB.has(unit1Index)
    ) return null;
    pairedA.add(unit0Index);
    pairedB.add(unit1Index);
  }
  if (pairedA.size !== 3 || pairedB.size !== 3) return null;

  const lifted = liftUnitRim(model, rim, foldUnitKinematic(model, omegaT));
  if (!lifted || !Number.isFinite(triangleQSide(source.side, alphaC(omegaT), source.gamma))) {
    return null;
  }
  return {
    unitCount: 2,
    poses: twoUnitChiralitySeed(lifted),
    proof: `A constructive exact-existence proof applies to the unchanged analytic RTT source: synchronous folding preserves the q-triangle edge lengths, and the authored odd permutation [0, 2, 1] pairs all three vertices of the congruent second triangle. An odd in-plane vertex permutation is realized by a proper 3D rotation that reverses the face normal, so all three point contacts are simultaneously satisfiable. This proves point-contact existence, not uniqueness or watertightness; the exported OBJ is a floating-point representation.`,
  };
}

export function certifyAnalyticTrianglePointConstruction(
  model: OrigamiModel,
  omegaT: number,
  table: ConnectionTable,
): AnalyticTrianglePointConstruction | null {
  if (!Number.isFinite(omegaT)) return null;
  if (table.unitCount === 2) {
    return certifyTwoUnitChiralityConstruction(model, omegaT, table);
  }
  if (![6, 8, 12, 20].includes(table.unitCount)) return null;
  const rim = extractUnitRim(model);
  if (!rim) return null;
  const lifted = liftUnitRim(model, rim, foldUnitKinematic(model, omegaT));
  if (!lifted || lifted.q.length !== 3) return null;
  if (table.pointContactLoop || table.pointContactNetwork) {
    const pointLayoutTable = table.pointContactNetwork
      ? buildPointContactNetworkConnectionTable(
        model,
        table.unitCount,
        omegaT,
        undefined,
        table.pointContactNetwork,
      )
      : buildPointContactLoopConnectionTable(
        model,
        table.unitCount,
        omegaT,
        undefined,
        table.pointContactLoop,
      );
    const poses = pointLayoutTable.verification === 'verified' ? pointLayoutTable.seedPoses : null;
    if (!poses || poses.length !== table.unitCount) return null;
    const proof = table.pointContactNetwork
      ? `${table.unitCount}U uses a fixed 3-regular point-contact network. Each unit's q1, q2, and q3 map to the three incident edge midpoints; scaling the network by the analytically positive q-edge length preserves every declared point contact for the full drive interval. This proves point-contact existence, not collision freedom or shell watertightness.`
      : `${table.unitCount}U uses a fixed equal-edge point-contact cycle. Each unit's q1 and q2 map to consecutive cycle vertices; q3 is placed on its rigid equilateral-triangle locus using a fixed roll angle. Scaling the cycle by the analytically positive q-edge length preserves every declared point contact for the full drive interval. This proves point-contact existence, not collision freedom or shell watertightness.`;
    return {
      unitCount: table.unitCount as 6 | 8 | 12 | 20,
      poses: poses.map(({ rotation, translation, center }) => ({ rotation, translation, center })),
      proof,
    };
  }
  const template = table.pointTemplate
    ?? model.assemblyPointTemplate
    ?? inferPointAssemblyTemplate(table.unitCount, 3);
  if (!template) return null;
  const templateAssembly = sphericalPointAssembly(
    lifted.q,
    table.unitCount,
    template,
    undefined,
    table.templateQPointOrders,
  );
  if (!templateAssembly) return null;
  return exactTemplateContactConstruction(
    model,
    rim,
    omegaT,
    table,
    template,
    templateAssembly,
  );
}

function poseSeeds(poses: readonly RigidPose[]): PreparedPose[] | null {
  const prepared: PreparedPose[] = [];
  for (const pose of poses) {
    const quaternion = quaternionFromRotation(pose.rotation);
    if (
      !quaternion
      || pose.translation.length !== 3
      || pose.translation.some((value) => !Number.isFinite(value))
    ) return null;
    prepared.push({ quaternion, translation: pose.translation });
  }
  return prepared;
}

function poseMappingTriangle(
  source: readonly Vec3[],
  target: readonly Vec3[],
): RigidPose | null {
  if (source.length !== 3 || target.length !== 3) return null;
  const makeFrame = (triangle: readonly Vec3[]): number[] | null => {
    const edge = sub(triangle[1]!, triangle[0]!);
    const second = sub(triangle[2]!, triangle[0]!);
    const edgeLength = Math.hypot(...edge);
    const normalVector = cross(edge, second);
    const normalLength = Math.hypot(...normalVector);
    if (
      !Number.isFinite(edgeLength)
      || !Number.isFinite(normalLength)
      || edgeLength <= Number.MIN_VALUE
      || normalLength <= Number.MIN_VALUE
    ) return null;
    const ex = normalise(edge);
    const ez = normalise(normalVector);
    const ey = cross(ez, ex);
    return [
      ex[0], ey[0], ez[0],
      ex[1], ey[1], ez[1],
      ex[2], ey[2], ez[2],
    ];
  };
  const sourceFrame = makeFrame(source);
  const targetFrame = makeFrame(target);
  if (!sourceFrame || !targetFrame) return null;
  const rotation = mulMat3(targetFrame, transposeMat3(sourceFrame));
  const translation = sub(target[0]!, applyMat3(rotation, source[0]!));
  if (
    !Number.isFinite(det3(rotation))
    || Math.abs(det3(rotation) - 1) > 1e-8
    || translation.some((coordinate) => !Number.isFinite(coordinate))
  ) return null;
  return { rotation, translation, center: [0, 0, 0] };
}

function copyPointTemplate(
  template: NonNullable<ReturnType<typeof inferPointAssemblyTemplate>>,
): NonNullable<ReturnType<typeof inferPointAssemblyTemplate>> {
  return {
    ...template,
    vertices: template.vertices.map((vertex) => [...vertex] as Vec3),
    faces: template.faces.map((face) => [...face]),
    facePointOrders: template.facePointOrders?.map((order) => [...order]),
    center: template.center ? [...template.center] as Vec3 : undefined,
  };
}

export function certifyAnalyticTrianglePointPath(
  model: OrigamiModel,
  table: ConnectionTable,
): AnalyticPointAssemblyPath | null {
  const source = model.validatedAnalyticRttUnitSource();
  if (
    !source
    || source.side <= 0
    || source.gamma < 0
    || model.reschUnitKind !== 'triangular'
    || !model.isHomogeneousTriangularResch()
  ) return null;

  const pathModel = model.clone();
  const pathTable: ConnectionTable = {
    ...table,
    connections: table.connections.map((connection) => ({ ...connection })),
    chirality: table.chirality
      ? {
          ...table.chirality,
          permutation: [...table.chirality.permutation],
        }
      : undefined,
    pointTemplate: table.pointTemplate ? copyPointTemplate(table.pointTemplate) : undefined,
    templateQPointOrders: table.templateQPointOrders?.map((order) => [...order]),
  };
  const proofAtReference = certifyAnalyticTrianglePointConstruction(
    pathModel,
    0,
    pathTable,
  );
  if (!proofAtReference) return null;

  const rim = extractUnitRim(pathModel);
  if (!rim || rim.rays.length !== 3) return null;
  if (pathTable.pointContactLoop || pathTable.pointContactNetwork) {
    const proof = pathTable.pointContactNetwork
      ? `A continuous point-contact branch exists for every omegaT in [0, pi]. `
        + `The analytic RTT drive keeps the q triangle nondegenerate; the fixed network edge midpoints `
        + `scale by its positive q-edge length, so all declared q-point contacts remain exact. `
        + `This certifies point-contact existence, not collision freedom over the interval or shell watertightness.`
      : `A continuous point-contact branch exists for every omegaT in [0, pi]. `
        + `The analytic RTT drive keeps the q triangle nondegenerate; each fixed cycle edge is scaled `
        + `by its positive q-edge length, so consecutive q2/q1 contacts remain exact. `
        + `The unused q3 point follows a fixed rigid-triangle roll. This certifies point-contact existence, `
        + `not collision freedom over the interval or shell watertightness.`;
    return {
      unitCount: pathTable.unitCount as 6 | 8 | 12 | 20,
      driveInterval: interval(0, Math.PI),
      proof,
      poseAt(omegaT) {
        if (!Number.isFinite(omegaT) || omegaT < 0 || omegaT > Math.PI) return null;
        const lifted = liftUnitRim(pathModel, rim, foldUnitKinematic(pathModel, omegaT));
        if (!lifted) return null;
        const pointLayoutTable = pathTable.pointContactNetwork
          ? buildPointContactNetworkConnectionTable(
            pathModel,
            pathTable.unitCount,
            omegaT,
            undefined,
            pathTable.pointContactNetwork,
          )
          : buildPointContactLoopConnectionTable(
            pathModel,
            pathTable.unitCount,
            omegaT,
            undefined,
            pathTable.pointContactLoop,
          );
        const poses = pointLayoutTable.verification === 'verified' ? pointLayoutTable.seedPoses : null;
        return poses?.length === pathTable.unitCount ? poses : null;
      },
    };
  }
  if (pathTable.unitCount === 2) {
    const permutation = pathTable.chirality?.permutation;
    if (!permutation || permutation.length !== 3) return null;
    const proof =
      `A continuous exact point-contact branch exists for every omegaT in [0, pi]. `
      + `The analytic drive alphaC(omegaT) stays in [0, pi/2], and with side > 0 and gamma >= 0, `
      + `Q^2 = side^2/4 * (gamma^2 + 4*gamma*cos(alphaC) + 4*cos(alphaC)^2 + 3) `
      + `is strictly positive. Thus the source q triangle never degenerates. The fixed odd q permutation `
      + `[${permutation.join(', ')}]` + ` is realized continuously by the proper triangle-frame rotation. `
      + `This certifies point-contact existence along the drive, not collision freedom or shell watertightness.`;
    return {
      unitCount: 2,
      driveInterval: interval(0, Math.PI),
      proof,
      poseAt(omegaT) {
        if (!Number.isFinite(omegaT) || omegaT < 0 || omegaT > Math.PI) return null;
        const lifted = liftUnitRim(pathModel, rim, foldUnitKinematic(pathModel, omegaT));
        if (!lifted) return null;
        const target: Vec3[] = [0, 1, 2].map((index) => lifted.q[index]!);
        const sourceTriangle = permutation.map((index) => lifted.q[index]!);
        const relative = poseMappingTriangle(sourceTriangle, target);
        if (!relative) return null;
        return [
          { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [0, 0, 0], center: [0, 0, 0] },
          relative,
        ];
      },
    };
  }

  const template = pathTable.pointTemplate
    ?? pathModel.assemblyPointTemplate
    ?? inferPointAssemblyTemplate(pathTable.unitCount, 3);
  if (!template || ![6, 8, 12, 20].includes(pathTable.unitCount)) return null;
  const referenceLifted = liftUnitRim(pathModel, rim, foldUnitKinematic(pathModel, 0));
  if (!referenceLifted) return null;
  const referenceAssembly = sphericalPointAssembly(
    referenceLifted.q,
    pathTable.unitCount,
    template,
    undefined,
    pathTable.templateQPointOrders,
  );
  if (!referenceAssembly) return null;
  const referenceProof = exactTemplateContactConstruction(
    pathModel,
    rim,
    0,
    pathTable,
    template,
    referenceAssembly,
  );
  if (!referenceProof) return null;

  const center = template.center ?? scale(
    template.vertices.reduce((sum, vertex) => add(sum, vertex), [0, 0, 0] as Vec3),
    1 / template.vertices.length,
  );
  const templateEdgeLengths = template.faces.flatMap((face) =>
    face.map((vertex, index) =>
      dist(template.vertices[vertex]!, template.vertices[face[(index + 1) % face.length]!]!)));
  const meanTemplateEdge = templateEdgeLengths.reduce((sum, edge) => sum + edge, 0)
    / templateEdgeLengths.length;
  if (!Number.isFinite(meanTemplateEdge) || meanTemplateEdge <= 0) return null;
  const faceQPointOrders = referenceAssembly.faceQPointOrders.map((order) => [...order]);
  const proof =
    `A continuous exact point-contact branch exists for every omegaT in [0, pi]. `
    + `The analytic drive alphaC(omegaT) stays in [0, pi/2], and with side > 0 and gamma >= 0, `
    + `Q^2 = side^2/4 * (gamma^2 + 4*gamma*cos(alphaC) + 4*cos(alphaC)^2 + 3) `
    + `is strictly positive. Each RTT q triangle therefore remains nondegenerate and equilateral. `
    + `The validated ${pathTable.unitCount}-face template and fixed face-to-q correspondences define `
    + `continuous proper rigid transforms by matching oriented triangle frames; adjacent faces share `
    + `the same template vertices at every drive value. This proves point-contact existence along the path, `
    + `not uniqueness, collision freedom, or shell watertightness.`;
  return {
    unitCount: pathTable.unitCount as 6 | 8 | 12 | 20,
    driveInterval: interval(0, Math.PI),
    proof,
    poseAt(omegaT) {
      if (!Number.isFinite(omegaT) || omegaT < 0 || omegaT > Math.PI) return null;
      const lifted = liftUnitRim(pathModel, rim, foldUnitKinematic(pathModel, omegaT));
      if (!lifted) return null;
      const qSide = triangleQSide(source.side, alphaC(omegaT), source.gamma);
      if (!Number.isFinite(qSide) || qSide <= 0) return null;
      const targetScale = qSide / meanTemplateEdge;
      const origin: Vec3 = [0, 0, 0];
      const poses = template.faces.map((face, unitIndex) => {
        const order = faceQPointOrders[unitIndex]!;
        if (face.length !== 3 || order.length !== 3 || order.some((index) => index < 0 || index > 2)) {
          return null;
        }
        const localTriangle = order.map((qIndex) => lifted.q[qIndex]!);
        const targetTriangle = face.map((vertexIndex) =>
          scale(sub(template.vertices[vertexIndex]!, center), targetScale));
        return poseMappingTriangle(localTriangle, targetTriangle);
      });
      if (poses.length !== pathTable.unitCount || poses.some((pose) => pose === null)) return null;
      return poses as RigidPose[];
    },
  };
}

/**
 * Certifies an analytic template realization when RTT provenance proves it;
 * otherwise it reports only the local template-gauge subsystem result.
 */
export function certifyTwentyUnitPointAssembly(
  model: OrigamiModel,
  omegaT: number,
  table: ConnectionTable,
  gaugeRadius = 1e-6,
  candidatePoses?: readonly RigidPose[],
): PointAssemblyRootCertification {
  if (!Number.isFinite(omegaT) || !Number.isFinite(gaugeRadius) || gaugeRadius <= 0) {
    return failure(omegaT, 'Certification requires finite drive and positive finite gauge radius.', gaugeRadius);
  }
  if (
    table.unitCount !== UNIT_COUNT
    || table.verification !== 'verified'
    || table.pointTemplateUsesPartialQPoints
  ) {
    return failure(
      omegaT,
      'Certification requires a verified, full-q-point 20U template table.',
      gaugeRadius,
      [],
      table.connections.length,
    );
  }
  if (
    table.connections.length !== CONTACTS
    || table.connections.some((connection) => connection.kind !== 'vertex-q')
  ) {
    return failure(
      omegaT,
      'The certified model requires exactly 30 point-contact joints.',
      gaugeRadius,
      [],
      table.connections.length,
    );
  }
  const contactBasis = spanningContactBasis(table.connections);
  if (!contactBasis || contactBasis.independent.length === 0) {
    return failure(
      omegaT,
      'The point-contact endpoint graph could not be reduced with exact incidence identities.',
      gaugeRadius,
      [],
      CONTACTS,
    );
  }
  const rim = extractUnitRim(model);
  const lifted = rim ? liftUnitRim(model, rim, foldUnitKinematic(model, omegaT)) : null;
  if (!rim || !lifted || lifted.q.length !== 3) {
    return failure(omegaT, 'The folded unit did not provide exactly three ordered q points.', gaugeRadius, [], CONTACTS);
  }
  const intervalFold = foldUnitRimPointsInterval(model, omegaT);
  if (!intervalFold.q) {
    return failure(
      omegaT,
      `Analytic interval q-point propagation is unavailable: ${intervalFold.reason}`,
      gaugeRadius,
      [],
      CONTACTS,
    );
  }
  const qPoints = intervalFold.q;
  const template = table.pointTemplate
    ?? model.assemblyPointTemplate
    ?? inferPointAssemblyTemplate(UNIT_COUNT, lifted.q.length);
  if (!template) {
    return failure(omegaT, 'No full-q-point 20U icosahedral template is available.', gaugeRadius, [], CONTACTS);
  }
  const templateAssembly = sphericalPointAssembly(
    lifted.q,
    UNIT_COUNT,
    template,
    undefined,
    table.templateQPointOrders,
  );
  if (!templateAssembly || templateAssembly.poses.length !== UNIT_COUNT) {
    return failure(omegaT, 'The 20U template did not yield a complete rigid-pose seed.', gaugeRadius, [], CONTACTS);
  }
  const construction = exactTemplateContactConstruction(
    model,
    rim,
    omegaT,
    table,
    template,
    templateAssembly,
  );
  const constructionProof = construction?.proof ?? null;
  const initialPoses = candidatePoses ?? templateAssembly.poses;
  if (initialPoses.length !== UNIT_COUNT) {
    return failure(omegaT, 'The candidate assembly must contain exactly 20 rigid poses.', gaugeRadius, [], CONTACTS);
  }
  const allCoordinates = Array.from(
    { length: RELATIVE_POSE_COORDINATES },
    (_, index) => index,
  );
  const independentEquationCount = contactBasis.independent.length * 3;
  const seeds = poseSeeds(initialPoses);
  if (!seeds) {
    return failure(omegaT, 'The template seed contains a non-finite or invalid rigid pose.', gaugeRadius, [], CONTACTS);
  }
  const fullJets = evaluateContacts(
    qPoints,
    contactBasis.independent,
    seeds,
    allCoordinates,
    allCoordinates.map(() => interval(0)),
  );
  if (!fullJets || fullJets.length !== independentEquationCount) {
    return failure(omegaT, 'Point-contact topology could not be mapped to the folded q-point geometry.', gaugeRadius, [], CONTACTS);
  }
  const fullJacobian = fullJets.map((residual) =>
    residual.derivative.map((bound) => intervalMidpoint(bound)));
  const selectedEquations = selectIndependentRows(
    fullJacobian,
    Math.min(fullJacobian.length, RELATIVE_POSE_COORDINATES),
  );
  const selectedJacobian = selectedEquations.map((row) => fullJacobian[row]!);
  const freeCoordinates = selectIndependentColumns(selectedJacobian, selectedEquations.length);
  if (
    selectedEquations.length === 0
    || freeCoordinates.length !== selectedEquations.length
  ) {
    return failure(
      omegaT,
      `The incidence-independent point-contact Jacobian has only ${selectedEquations.length} independent equation rows; a square candidate subsystem cannot be formed.`,
      gaugeRadius,
      [],
      CONTACTS,
    );
  }
  const freeSet = new Set(freeCoordinates);
  const gaugeCoordinates = allCoordinates.filter((index) => !freeSet.has(index));
  const centerJets = evaluateContacts(
    qPoints,
    contactBasis.independent,
    seeds,
    freeCoordinates,
    freeCoordinates.map(() => interval(0)),
  );
  if (!centerJets) {
    return failure(omegaT, 'Interval point-contact evaluation failed at the template gauge-slice center.', gaugeRadius, [], CONTACTS);
  }
  const squareJacobian = selectedJacobian.map((row) =>
    freeCoordinates.map((column) => row[column]!));
  const preconditioner = invertMatrix(squareJacobian);
  if (!preconditioner) {
    return failure(
      omegaT,
      'The selected gauge-slice Jacobian could not be numerically inverted for Krawczyk preconditioning.',
      gaugeRadius,
      [],
      CONTACTS,
    );
  }
  const box = freeCoordinates.map(() => interval(-gaugeRadius, gaugeRadius));
  const boxJets = evaluateContacts(
    qPoints, contactBasis.independent, seeds, freeCoordinates, box,
  );
  if (!boxJets) {
    return failure(omegaT, 'Interval point-contact evaluation failed for the selected gauge slice.', gaugeRadius, box, CONTACTS);
  }
  const functionAtCenter = selectedEquations.map((index) => centerJets[index]!.value);
  const functionOverBox = selectedEquations.map((index) => boxJets[index]!.value);
  const jacobianOverBox = selectedEquations.map((index) => boxJets[index]!.derivative);
  const subsystemRoot = certifyIsolatedRoot(
    box,
    freeCoordinates.map(() => 0),
    functionAtCenter,
    functionOverBox,
    jacobianOverBox,
    preconditioner,
  );
  const selectedRootEnclosure = subsystemRoot.status === 'certified-unique'
    && subsystemRoot.krawczykImage?.length === box.length
    ? subsystemRoot.krawczykImage
    : box;
  const validationJets = selectedRootEnclosure === box
    ? boxJets
    : evaluateContacts(
      qPoints,
        contactBasis.independent,
        seeds,
        freeCoordinates,
        selectedRootEnclosure,
      );
  if (!validationJets) {
    return failure(omegaT, 'Interval evaluation failed on the certified root enclosure.', gaugeRadius, selectedRootEnclosure, CONTACTS);
  }
  const selectedEquationSet = new Set(selectedEquations);
  const unverifiedEquations = centerJets
    .map((_, index) => index)
    .filter((index) => !selectedEquationSet.has(index));
  const unverifiedConstraintEnclosures = unverifiedEquations.map((index) =>
    validationJets[index]!.value);
  const componentLabels = ['x', 'y', 'z'] as const;
  const unverifiedConstraintLabels = unverifiedEquations.map((index) => {
    const connection = contactBasis.independent[Math.floor(index / 3)]!;
    return `${connection.id}.${componentLabels[index % 3]!}`;
  });
  const unverifiedExcludesZero = unverifiedConstraintEnclosures.some((bound) =>
    bound.lower > 0 || bound.upper < 0);
  const fullSystemStatus: CertificationStatus = constructionProof
    ? 'certified-exists'
    : subsystemRoot.status !== 'certified-unique'
    ? subsystemRoot.status
    : unverifiedExcludesZero
      ? 'certified-empty'
      : unverifiedConstraintEnclosures.length > 0
        ? 'unresolved'
        : 'certified-unique';
  const fullSystemReason = constructionProof
    ?? (subsystemRoot.status !== 'certified-unique'
    ? subsystemRoot.reason
    : unverifiedExcludesZero
      ? 'The gauge-slice subsystem has a certified root, but an unselected physical residual excludes zero throughout the certified box.'
      : unverifiedConstraintEnclosures.length > 0
        ? `The ${selectedEquations.length}-equation gauge-slice subsystem is certified, but `
          + `${unverifiedConstraintEnclosures.length} additional non-identity scalar contact residuals `
          + `(${unverifiedConstraintLabels.join(', ')}) `
          + 'remain unverified; interval containment of zero is not an equality proof.'
        : subsystemRoot.reason);
  const basisMaxContactResidual = Math.max(
    ...centerJets.map((residual) =>
      Math.max(Math.abs(residual.value.lower), Math.abs(residual.value.upper))),
  );
  const allCenterJets = evaluateContacts(
    qPoints,
    table.connections,
    seeds,
    freeCoordinates,
    freeCoordinates.map(() => interval(0)),
  );
  const seedMaxContactResidual = allCenterJets
    ? Math.max(...allCenterJets.map((residual) =>
        Math.max(Math.abs(residual.value.lower), Math.abs(residual.value.upper))))
    : basisMaxContactResidual;
  const relativeMobilityDof = fullSystemStatus === 'certified-unique'
    ? RELATIVE_POSE_COORDINATES - independentEquationCount
    : null;
  const fixedLabels = gaugeCoordinates.map((index) => {
    const unitIndex = Math.floor(index / 6) + 1;
    const component = COMPONENTS[index % 6]!;
    return `unit ${unitIndex} ${component}`;
  });
  const proofScopeNote = constructionProof
    ? 'The existence proof is independent of the fixed-coordinate interval slice; interval q-point propagation and the gauge slice are retained as numerical diagnostics.'
    : `Certification scope is the template-gauge slice only; fixed coordinates: ${fixedLabels.join(', ')}. Folded q points are treated as validated interval enclosures propagated through the fold tree.`;
  return {
    status: fullSystemStatus,
    selectedSubsystemStatus: subsystemRoot.status,
    reason: `${fullSystemReason} Of ${table.connections.length} physical contacts, `
      + `${contactBasis.independent.length} are incidence-independent and `
      + `${contactBasis.identities.length} are exact endpoint-cycle identities `
      + `(each dependent residual equals the signed sum of its spanning-path residuals); `
      + `${independentEquationCount} scalar equations remain after these exact identities. `
      + proofScopeNote,
    scope: constructionProof ? 'analytic-template-construction' : 'local-template-gauge-slice',
    omegaT,
    contactCount: table.connections.length,
    independentContactCount: contactBasis.independent.length,
    independentEquationCount,
    unverifiedScalarConstraintCount: constructionProof ? 0 : unverifiedEquations.length,
    unverifiedConstraintEnclosures: constructionProof ? [] : unverifiedConstraintEnclosures,
    exactRedundantContactCount: contactBasis.identities.length,
    exactContactIdentities: contactBasis.identities,
    unverifiedConstraintLabels: constructionProof ? [] : unverifiedConstraintLabels,
    relativePoseCoordinateCount: RELATIVE_POSE_COORDINATES,
    selectedEquationCount: selectedEquations.length,
    gaugeCoordinateIndices: gaugeCoordinates,
    freeCoordinateIndices: freeCoordinates,
    gaugeRadius,
    geometryScope: 'analytic-interval-q-points',
    qPointEnclosures: qPoints,
    exactConstructionProof: constructionProof,
    constructionPoses: construction?.poses ?? null,
    seedMaxContactResidual,
    relativeMobilityDof,
    globalFrameGaugeDof: 6,
    box: subsystemRoot.box,
    ...(subsystemRoot.krawczykImage ? { krawczykImage: subsystemRoot.krawczykImage } : {}),
  };
}
