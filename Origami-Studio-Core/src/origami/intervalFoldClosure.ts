import type { OrigamiModel } from './OrigamiModel';
import type { FoldResult } from './foldTo3D';
import {
  interval,
  intervalAdd,
  intervalCos,
  intervalDivide,
  intervalContainsZero,
  intervalMidpoint,
  intervalMultiply,
  intervalNegate,
  intervalSin,
  intervalSqrt,
  intervalSubtract,
  certifyParametricRootBranch,
  type RootCertificationResult,
  type Interval,
} from './intervalCertification';
import type { ClosureResidualComponent } from './kinematicClosure';

export interface IntervalFoldAngleGroup {
  id: string;
  creaseIds: readonly string[];
  ratios?: readonly number[];
}

export interface IntervalFoldClosureInput {
  model: OrigamiModel;
  fold: FoldResult;
  groups: readonly IntervalFoldAngleGroup[];
  driverGroupId: string;
  driverAngle: Interval;
  dependentAngleBoxes: ReadonlyMap<string, Interval>;
}

export interface IntervalFoldClosureEvaluation {
  dependentGroupIds: string[];
  vertexPositions: ReadonlyMap<string, [Interval, Interval, Interval]>;
  residuals: Interval[];
  jacobian: Interval[][];
  angleBranchCosines: Interval[];
  cycleClosures: IntervalCycleClosureResidual[];
  cycleResiduals: Interval[];
  cycleJacobian: Interval[][];
  cycleBranchMargins: Interval[];
}

export interface IntervalCycleClosureResidual {
  cycleId: string;
  closingCreaseId: string;
  facePath: string[];
  translationResidual: [Interval, Interval, Interval];
  translationJacobian: Interval[][];
  rotationResidual: [Interval, Interval, Interval];
  rotationJacobian: Interval[][];
  rotationBranchMargin: Interval;
}

export interface IntervalFoldSystemDiagnostics {
  dependentGroupIds: string[];
  unknownCount: number;
  constraintCount: number;
  effectiveConstraintCount: number;
  numericalRank: number;
  rankThreshold: number;
  structuralIdentityIndices: number[];
  selectedConstraintIndices: number[];
  omittedConstraintIndices: number[];
  potentiallyDependentConstraintIndices: number[];
  rowResidualNorms: number[];
  residualComponents: ClosureResidualComponent[];
  intervalResiduals: Interval[];
  centerResiduals: Interval[];
  scaledCenterJacobian: number[][];
  intervalJacobian: Interval[][];
  fundamentalCycleCount: number;
  cycleConstraintCount: number;
  cycleNumericalRank: number;
  cycleSelectedConstraintIndices: number[];
  cycleOmittedConstraintIndices: number[];
  cycleResiduals: Interval[];
  cycleCenterResiduals: Interval[];
  cycleJacobian: Interval[][];
  cycleBranchMargins: Interval[];
  canonicalConstraintCount: number;
  canonicalNumericalRank: number;
  canonicalSelectedConstraintIndices: number[];
  canonicalOmittedConstraintIndices: number[];
  canonicalEquations: CanonicalClosureEquation[];
  canonicalResiduals: Interval[];
  canonicalCenterResiduals: Interval[];
  canonicalJacobian: Interval[][];
  constraintAssessments: ConstraintProofAssessment[];
}

export interface CanonicalClosureEquation {
  index: number;
  kind:
    | 'fundamental-cycle-translation'
    | 'fundamental-cycle-rotation'
    | 'weld-endpoint'
    | 'unconnected-shared-vertex'
    | 'fallback-hinge-angle';
  sourceId: string;
  component: 'x' | 'y' | 'z' | 'rx' | 'ry' | 'rz' | 'angle';
  cycleId?: string;
  legacyResidualIndex?: number;
  cycleResidualIndex?: number;
}

export interface ConstraintProofAssessment {
  index: number;
  kind: ClosureResidualComponent['kind'];
  sourceId: string;
  component: ClosureResidualComponent['component'];
  disposition: 'structurally-proved' | 'cycle-derived' | 'candidate-selected' | 'unverified';
  proof?:
    | {
      kind: 'tree-hinge-path';
      vertexId: string;
      facePath: string[];
      creaseIds: string[];
    }
    | {
      kind: 'fundamental-cycle-compatibility';
      vertexId?: string;
      facePath: string[];
      creaseIds: string[];
      cycleIds: string[];
    };
  reason: string;
}

export interface IntervalFoldSystemCertification extends RootCertificationResult {
  diagnostics: IntervalFoldSystemDiagnostics;
  selectedSubsystemStatus: RootCertificationResult['status'];
  selectedSubsystemReason: string;
  remainingConstraintStatus: 'none' | 'unverified';
}

interface Jet {
  value: Interval;
  derivative: Interval[];
}

type JetMatrix = Jet[][];

function constant(value: number, dimension: number): Jet {
  return {
    value: interval(value),
    derivative: Array.from({ length: dimension }, () => interval(0)),
  };
}

function intervalConstant(value: Interval, dimension: number): Jet {
  return {
    value,
    derivative: Array.from({ length: dimension }, () => interval(0)),
  };
}

function add(a: Jet, b: Jet): Jet {
  return {
    value: intervalAdd(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalAdd(entry, b.derivative[index]!)),
  };
}

function subtract(a: Jet, b: Jet): Jet {
  return {
    value: intervalSubtract(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalSubtract(entry, b.derivative[index]!)),
  };
}

function negate(value: Jet): Jet {
  return {
    value: intervalNegate(value.value),
    derivative: value.derivative.map(intervalNegate),
  };
}

function multiply(a: Jet, b: Jet): Jet {
  return {
    value: intervalMultiply(a.value, b.value),
    derivative: a.derivative.map((entry, index) =>
      intervalAdd(
        intervalMultiply(entry, b.value),
        intervalMultiply(a.value, b.derivative[index]!),
      )),
  };
}

function divide(a: Jet, b: Jet): Jet {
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

function sine(value: Jet): Jet {
  const cosine = intervalCos(value.value);
  return {
    value: intervalSin(value.value),
    derivative: value.derivative.map((entry) => intervalMultiply(cosine, entry)),
  };
}

function cosine(value: Jet): Jet {
  const negativeSine = intervalNegate(intervalSin(value.value));
  return {
    value: intervalCos(value.value),
    derivative: value.derivative.map((entry) => intervalMultiply(negativeSine, entry)),
  };
}

function squareRoot(value: Jet): Jet {
  const root = intervalSqrt(value.value);
  const denominator = intervalMultiply(interval(2), root);
  return {
    value: root,
    derivative: value.derivative.map((entry) => intervalDivide(entry, denominator)),
  };
}

function matrixIdentity(dimension: number): JetMatrix {
  return Array.from({ length: 4 }, (_, row) =>
    Array.from({ length: 4 }, (_, column) =>
      constant(row === column ? 1 : 0, dimension)));
}

function matrixMultiply(a: JetMatrix, b: JetMatrix): JetMatrix {
  return a.map((row, rowIndex) =>
    Array.from({ length: 4 }, (_, column) => {
      let value = constant(0, row[0]!.derivative.length);
      for (let inner = 0; inner < 4; inner++) {
        value = add(value, multiply(row[inner]!, b[inner]![column]!));
      }
      return value;
    }));
}

function rigidInverse(matrix: JetMatrix): JetMatrix {
  const inverse = matrixIdentity(matrix[0]![0]!.derivative.length);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      inverse[row]![column] = matrix[column]![row]!;
    }
    let translated = constant(0, matrix[0]![0]!.derivative.length);
    for (let column = 0; column < 3; column++) {
      translated = add(
        translated,
        multiply(matrix[column]![row]!, matrix[column]![3]!),
      );
    }
    inverse[row]![3] = negate(translated);
  }
  return inverse;
}

function translation(x: number, y: number, z: number, dimension: number): JetMatrix {
  const matrix = matrixIdentity(dimension);
  matrix[0]![3] = constant(x, dimension);
  matrix[1]![3] = constant(y, dimension);
  matrix[2]![3] = constant(z, dimension);
  return matrix;
}

function axisRotation(
  axis: [Interval, Interval, Interval],
  angle: Jet,
): JetMatrix {
  const [x, y, z] = axis;
  const c = cosine(angle);
  const s = sine(angle);
  const oneMinusC = subtract(constant(1, angle.derivative.length), c);
  const xx = multiply(multiply(intervalConstant(x, angle.derivative.length), intervalConstant(x, angle.derivative.length)), oneMinusC);
  const yy = multiply(multiply(intervalConstant(y, angle.derivative.length), intervalConstant(y, angle.derivative.length)), oneMinusC);
  const zz = multiply(multiply(intervalConstant(z, angle.derivative.length), intervalConstant(z, angle.derivative.length)), oneMinusC);
  const xy = multiply(multiply(intervalConstant(x, angle.derivative.length), intervalConstant(y, angle.derivative.length)), oneMinusC);
  const xz = multiply(multiply(intervalConstant(x, angle.derivative.length), intervalConstant(z, angle.derivative.length)), oneMinusC);
  const yz = multiply(multiply(intervalConstant(y, angle.derivative.length), intervalConstant(z, angle.derivative.length)), oneMinusC);
  const xs = multiply(intervalConstant(x, angle.derivative.length), s);
  const ys = multiply(intervalConstant(y, angle.derivative.length), s);
  const zs = multiply(intervalConstant(z, angle.derivative.length), s);
  const matrix = matrixIdentity(angle.derivative.length);
  matrix[0]![0] = add(c, xx);
  matrix[0]![1] = subtract(xy, zs);
  matrix[0]![2] = add(xz, ys);
  matrix[1]![0] = add(xy, zs);
  matrix[1]![1] = add(c, yy);
  matrix[1]![2] = subtract(yz, xs);
  matrix[2]![0] = subtract(xz, ys);
  matrix[2]![1] = add(yz, xs);
  matrix[2]![2] = add(c, zz);
  return matrix;
}

function applyPoint(matrix: JetMatrix, point: [number, number, number]): [Jet, Jet, Jet] {
  return [0, 1, 2].map((row) => {
    let result = matrix[row]![3]!;
    for (let column = 0; column < 3; column++) {
      result = add(
        result,
        multiply(matrix[row]![column]!, constant(point[column]!, result.derivative.length)),
      );
    }
    return result;
  }) as [Jet, Jet, Jet];
}

function vectorSubtract(a: [Jet, Jet, Jet], b: [Jet, Jet, Jet]): [Jet, Jet, Jet] {
  return [subtract(a[0], b[0]), subtract(a[1], b[1]), subtract(a[2], b[2])];
}

function dot(a: [Jet, Jet, Jet], b: [Jet, Jet, Jet]): Jet {
  return add(
    add(multiply(a[0], b[0]), multiply(a[1], b[1])),
    multiply(a[2], b[2]),
  );
}

function cross(a: [Jet, Jet, Jet], b: [Jet, Jet, Jet]): [Jet, Jet, Jet] {
  return [
    subtract(multiply(a[1], b[2]), multiply(a[2], b[1])),
    subtract(multiply(a[2], b[0]), multiply(a[0], b[2])),
    subtract(multiply(a[0], b[1]), multiply(a[1], b[0])),
  ];
}

function normalize(vector: [Jet, Jet, Jet]): [Jet, Jet, Jet] {
  const normSquared = dot(vector, vector);
  if (normSquared.value.lower <= 0) {
    throw new Error('Interval fold closure encountered a vector that may be singular.');
  }
  const norm = squareRoot(normSquared);
  return vector.map((component) => divide(component, norm)) as [Jet, Jet, Jet];
}

function faceNormal(
  model: OrigamiModel,
  transforms: ReadonlyMap<string, JetMatrix>,
  faceId: string,
): [Jet, Jet, Jet] {
  const face = model.faces.get(faceId);
  const transform = transforms.get(faceId);
  if (!face || !transform || face.vertexIds.length < 3) {
    throw new Error(`Interval fold closure cannot find face "${faceId}".`);
  }
  const originVertex = model.getVertex(face.vertexIds[0]!);
  if (!originVertex) throw new Error(`Interval fold closure cannot find a vertex of face "${faceId}".`);
  const origin = applyPoint(transform, [originVertex.x, originVertex.y, 0]);
  for (let index = 1; index < face.vertexIds.length - 1; index++) {
    const firstVertex = model.getVertex(face.vertexIds[index]!);
    const secondVertex = model.getVertex(face.vertexIds[index + 1]!);
    if (!firstVertex || !secondVertex) {
      throw new Error(`Interval fold closure cannot find a vertex of face "${faceId}".`);
    }
    const first = applyPoint(transform, [firstVertex.x, firstVertex.y, 0]);
    const second = applyPoint(transform, [secondVertex.x, secondVertex.y, 0]);
    const normal = cross(vectorSubtract(first, origin), vectorSubtract(second, origin));
    const squared = dot(normal, normal);
    if (squared.value.lower > 0) return normalize(normal);
  }
  throw new Error(`Interval fold closure cannot bound a non-degenerate normal for face "${faceId}".`);
}

function vertexPosition(
  model: OrigamiModel,
  tree: NonNullable<FoldResult['kinematicTree']>,
  transforms: ReadonlyMap<string, JetMatrix>,
  vertexId: string,
): [Jet, Jet, Jet] {
  const vertex = model.getVertex(vertexId);
  const faceId = tree.vertexFace.get(vertexId);
  const transform = faceId ? transforms.get(faceId) : undefined;
  if (!vertex || !transform) {
    throw new Error(`Interval fold closure cannot place vertex "${vertexId}".`);
  }
  return applyPoint(transform, [vertex.x, vertex.y, 0]);
}

type FoldTree = NonNullable<FoldResult['kinematicTree']>;
type FoldCycles = NonNullable<NonNullable<FoldResult['closureAudit']>['fundamentalCycles']>;

interface VertexHingePath {
  facePath: string[];
  creaseIds: string[];
  cycleIds: string[];
}

function sameUndirectedEdge(
  first: readonly [string, string],
  second: readonly [string, string],
): boolean {
  return (first[0] === second[0] && first[1] === second[1])
    || (first[0] === second[1] && first[1] === second[0]);
}

function treeContainsHinge(
  tree: FoldTree,
  hinge: NonNullable<FoldTree['hinges']>[number],
): boolean {
  const edgeFromA = tree.parent.get(hinge.faceAId);
  const edgeFromB = tree.parent.get(hinge.faceBId);
  return (edgeFromA?.parentFaceId === hinge.faceBId
      && edgeFromA.creaseId === hinge.creaseId
      && sameUndirectedEdge([edgeFromA.v1, edgeFromA.v2], [hinge.v1, hinge.v2]))
    || (edgeFromB?.parentFaceId === hinge.faceAId
      && edgeFromB.creaseId === hinge.creaseId
      && sameUndirectedEdge([edgeFromB.v1, edgeFromB.v2], [hinge.v1, hinge.v2]));
}

function cycleForHinge(
  cycles: FoldCycles,
  hinge: NonNullable<FoldTree['hinges']>[number],
) {
  return cycles.find((cycle) =>
    cycle.closingCreaseId === hinge.creaseId
    && cycle.facePath[0] === hinge.faceAId
    && cycle.facePath.at(-2) === hinge.faceBId)
    ?? cycles.find((cycle) =>
      cycle.closingCreaseId === hinge.creaseId
      && cycle.facePath[0] === hinge.faceBId
      && cycle.facePath.at(-2) === hinge.faceAId);
}

function vertexHingePath(
  tree: FoldTree,
  cycles: FoldCycles,
  startFaceId: string,
  endFaceId: string,
  vertexId: string,
): VertexHingePath | null {
  const queue: VertexHingePath[] = [{
    facePath: [startFaceId],
    creaseIds: [],
    cycleIds: [],
  }];
  const visited = new Set([startFaceId]);
  while (queue.length > 0) {
    const current = queue.shift()!;
    const currentFaceId = current.facePath.at(-1)!;
    if (currentFaceId === endFaceId) return current;
    for (const hinge of tree.hinges ?? []) {
      if (hinge.v1 !== vertexId && hinge.v2 !== vertexId) continue;
      const nextFaceId = hinge.faceAId === currentFaceId
        ? hinge.faceBId
        : hinge.faceBId === currentFaceId
          ? hinge.faceAId
          : undefined;
      if (!nextFaceId || visited.has(nextFaceId)) continue;
      const isTreeEdge = treeContainsHinge(tree, hinge);
      const cycle = isTreeEdge ? undefined : cycleForHinge(cycles, hinge);
      if (!isTreeEdge && !cycle) continue;
      visited.add(nextFaceId);
      queue.push({
        facePath: [...current.facePath, nextFaceId],
        creaseIds: [...current.creaseIds, hinge.creaseId],
        cycleIds: cycle ? [...current.cycleIds, cycle.id] : current.cycleIds,
      });
    }
  }
  return null;
}

function buildCanonicalEquations(
  components: readonly ClosureResidualComponent[],
  tree: FoldTree,
  cycles: FoldCycles,
): {
  equations: CanonicalClosureEquation[];
  proofs: Map<number, NonNullable<ConstraintProofAssessment['proof']>>;
} {
  const equations: CanonicalClosureEquation[] = [];
  const proofs = new Map<number, NonNullable<ConstraintProofAssessment['proof']>>();
  const addLegacy = (
    component: ClosureResidualComponent,
    kind: CanonicalClosureEquation['kind'],
  ) => {
    equations.push({
      index: equations.length,
      kind,
      sourceId: component.sourceId,
      component: component.component,
      legacyResidualIndex: component.index,
    });
  };
  for (const [cycleIndex, cycle] of cycles.entries()) {
    const componentNames = ['x', 'y', 'z', 'rx', 'ry', 'rz'] as const;
    componentNames.forEach((component, offset) => {
      equations.push({
        index: equations.length,
        kind: offset < 3 ? 'fundamental-cycle-translation' : 'fundamental-cycle-rotation',
        sourceId: cycle.closingCreaseId,
        component,
        cycleId: cycle.id,
        cycleResidualIndex: cycleIndex * 6 + offset,
      });
    });
  }

  for (const component of components) {
    if (component.structuralProof) {
      proofs.set(component.index, component.structuralProof);
      continue;
    }
    if (component.kind === 'weld-endpoint') {
      addLegacy(component, 'weld-endpoint');
      continue;
    }
    if (component.kind === 'shared-vertex') {
      const [faceAId, faceBId] = component.faceIds ?? [];
      const vertexId = component.vertexIds?.[0];
      const path = faceAId && faceBId && vertexId
        ? vertexHingePath(tree, cycles, faceAId, faceBId, vertexId)
        : null;
      if (path && vertexId) {
        proofs.set(component.index, path.cycleIds.length > 0
          ? {
            kind: 'fundamental-cycle-compatibility',
            vertexId,
            facePath: path.facePath,
            creaseIds: path.creaseIds,
            cycleIds: path.cycleIds,
          }
          : {
            kind: 'tree-hinge-path',
            vertexId,
            facePath: path.facePath,
            creaseIds: path.creaseIds,
          });
        continue;
      }
      addLegacy(component, 'unconnected-shared-vertex');
      continue;
    }

    const [faceAId, faceBId] = component.faceIds ?? [];
    const hinge = tree.hinges?.find((entry) =>
      entry.creaseId === component.sourceId
      && entry.faceAId === faceAId
      && entry.faceBId === faceBId);
    const cycle = hinge ? cycleForHinge(cycles, hinge) : undefined;
    if (cycle) {
      proofs.set(component.index, {
        kind: 'fundamental-cycle-compatibility',
        facePath: cycle.facePath,
        creaseIds: [cycle.closingCreaseId],
        cycleIds: [cycle.id],
      });
      continue;
    }
    addLegacy(component, 'fallback-hinge-angle');
  }
  return { equations, proofs };
}

export function evaluateIntervalFoldClosure(
  input: IntervalFoldClosureInput,
): IntervalFoldClosureEvaluation {
  const { model, fold, groups, driverGroupId, driverAngle, dependentAngleBoxes } = input;
  const tree = fold.kinematicTree;
  const components = fold.closureAudit?.residualComponents;
  if (!tree || !components) {
    throw new Error('Interval fold closure requires the fold tree and stable closure provenance.');
  }
  const dependentGroupIds = groups
    .filter((group) => group.id !== driverGroupId)
    .map((group) => group.id);
  if (
    !driverGroupId
    || !groups.some((group) => group.id === driverGroupId)
    || new Set(groups.map((group) => group.id)).size !== groups.length
    || groups.some((group) => !group.id)
    || dependentGroupBoxesMissing(dependentGroupIds, dependentAngleBoxes)
    || dependentAngleBoxes.size !== dependentGroupIds.length
    || !isFiniteInterval(driverAngle)
    || dependentGroupIds.some((id) => !isFiniteInterval(dependentAngleBoxes.get(id)!))
  ) {
    throw new Error('Interval fold closure requires one angle box for each dependent group and a valid driver.');
  }
  const dimension = dependentGroupIds.length;
  const angleByGroup = new Map<string, Jet>();
  for (const group of groups) {
    if (group.id === driverGroupId) {
      angleByGroup.set(group.id, {
        value: driverAngle,
        derivative: Array.from({ length: dimension }, () => interval(0)),
      });
    } else {
      const index = dependentGroupIds.indexOf(group.id);
      const box = dependentAngleBoxes.get(group.id)!;
      angleByGroup.set(group.id, {
        value: box,
        derivative: Array.from({ length: dimension }, (_, derivativeIndex) =>
          interval(derivativeIndex === index ? 1 : 0)),
      });
    }
  }
  const groupByCrease = new Map<string, { angle: Jet; ratio: number }>();
  for (const group of groups) {
    if (
      group.ratios && group.ratios.length !== group.creaseIds.length
    ) {
      throw new Error(`Interval fold closure group "${group.id}" has mismatched crease ratios.`);
    }
    group.creaseIds.forEach((creaseId, index) => {
      const ratio = group.ratios?.[index] ?? 1;
      const crease = model.getCrease(creaseId);
      if (
        !crease
        || (crease.type !== 'mountain' && crease.type !== 'valley')
        || !Number.isFinite(ratio)
        || ratio === 0
        || groupByCrease.has(creaseId)
      ) {
        throw new Error(`Interval fold closure has an invalid crease assignment for "${creaseId}".`);
      }
      groupByCrease.set(creaseId, { angle: angleByGroup.get(group.id)!, ratio });
    });
  }
  const foldableCreaseCount = Array.from(model.creases.values())
    .filter((crease) => crease.type === 'mountain' || crease.type === 'valley').length;
  if (groupByCrease.size !== foldableCreaseCount) {
    throw new Error('Interval fold closure requires every foldable crease to belong to one angle group.');
  }

  const transforms = new Map<string, JetMatrix>();
  transforms.set(tree.rootFaceId, matrixIdentity(dimension));
  for (const [faceId, edge] of tree.parent) {
    const parent = transforms.get(edge.parentFaceId);
    if (!parent) throw new Error(`Fold tree parent order is invalid at face "${faceId}".`);
    const vertex1 = model.getVertex(edge.v1);
    const vertex2 = model.getVertex(edge.v2);
    if (!vertex1 || !vertex2) {
      throw new Error(`Interval fold closure cannot find hinge endpoints for face "${faceId}".`);
    }
    const dx = intervalSubtract(interval(vertex2.x), interval(vertex1.x));
    const dy = intervalSubtract(interval(vertex2.y), interval(vertex1.y));
    const lengthSquared = intervalAdd(
      intervalMultiply(dx, dx),
      intervalMultiply(dy, dy),
    );
    if (!Number.isFinite(lengthSquared.upper) || lengthSquared.lower <= 0) {
      throw new Error(`Interval fold closure found a degenerate hinge at face "${faceId}".`);
    }
    const length = intervalSqrt(lengthSquared);
    if (!edge.creaseId) {
      throw new Error(`Interval fold closure has no crease identity for face "${faceId}".`);
    }
    const crease = model.getCrease(edge.creaseId);
    const assignment = groupByCrease.get(edge.creaseId);
    if (
      (crease?.type === 'mountain' || crease?.type === 'valley')
      && !assignment
    ) {
      throw new Error(`Interval fold closure has no angle group for crease "${edge.creaseId}".`);
    }
    if (!assignment && (edge.foldAngle === undefined || !Number.isFinite(edge.foldAngle))) {
      throw new Error(`Interval fold closure has no finite fold angle for crease "${edge.creaseId}".`);
    }
    const angle = assignment
      ? multiply(assignment.angle, constant(assignment.ratio, dimension))
      : constant(edge.foldAngle ?? 0, dimension);
    const localRotation = axisRotation([
      intervalDivide(dx, length),
      intervalDivide(dy, length),
      interval(0),
    ], angle);
    const hingeTransform = matrixMultiply(
      matrixMultiply(
        translation(vertex1.x, vertex1.y, 0, dimension),
        localRotation,
      ),
      translation(-vertex1.x, -vertex1.y, 0, dimension),
    );
    transforms.set(faceId, matrixMultiply(parent, hingeTransform));
  }
  if (transforms.size !== model.faces.size) {
    throw new Error('Interval fold closure tree does not cover every model face.');
  }

  const vertexPositions = new Map<string, [Interval, Interval, Interval]>();
  for (const face of model.faces.values()) {
    const transform = transforms.get(face.id);
    if (!transform) continue;
    for (const vertexId of face.vertexIds) {
      if (vertexPositions.has(vertexId)) continue;
      const vertex = model.getVertex(vertexId);
      if (!vertex) continue;
      const point = applyPoint(transform, [vertex.x, vertex.y, 0]);
      vertexPositions.set(vertexId, [
        point[0].value,
        point[1].value,
        point[2].value,
      ]);
    }
  }

  const angleBranchCosines: Interval[] = [];
  const residuals = components.map((component) => {
    if (component.kind === 'weld-endpoint') {
      const ids = component.vertexIds;
      if (!ids) throw new Error('Weld residual provenance is missing its endpoint ids.');
      const master = vertexPosition(model, tree, transforms, ids[0]);
      const slave = vertexPosition(model, tree, transforms, ids[1]);
      return componentCoordinate(vectorSubtract(slave, master), component.component);
    }
    if (component.kind === 'shared-vertex') {
      const ids = component.vertexIds;
      const faces = component.faceIds;
      if (!ids || !faces) throw new Error('Shared-vertex residual provenance is incomplete.');
      const firstVertex = model.getVertex(ids[0]);
      const secondVertex = model.getVertex(ids[1]);
      const firstTransform = transforms.get(faces[0]);
      const secondTransform = transforms.get(faces[1]);
      if (!firstVertex || !secondVertex || !firstTransform || !secondTransform) {
        throw new Error(`Interval fold closure cannot resolve shared vertex "${component.sourceId}".`);
      }
      const first = applyPoint(firstTransform, [firstVertex.x, firstVertex.y, 0]);
      const second = applyPoint(secondTransform, [secondVertex.x, secondVertex.y, 0]);
      return componentCoordinate(vectorSubtract(second, first), component.component);
    }
    const faces = component.faceIds;
    const vertices = component.vertexIds;
    if (!faces || !vertices) throw new Error('Hinge-angle residual provenance is incomplete.');
    const normalA = faceNormal(model, transforms, faces[0]);
    const normalB = faceNormal(model, transforms, faces[1]);
    const vertex1 = model.getVertex(vertices[0]);
    const vertex2 = model.getVertex(vertices[1]);
    const transformA = transforms.get(faces[0]);
    if (!vertex1 || !vertex2 || !transformA) {
      throw new Error(`Interval fold closure cannot evaluate hinge "${component.sourceId}".`);
    }
    const point1 = applyPoint(transformA, [vertex1.x, vertex1.y, 0]);
    const point2 = applyPoint(transformA, [vertex2.x, vertex2.y, 0]);
    const axis = normalize(vectorSubtract(point2, point1));
    const sinProjection = dot(axis, cross(normalA, normalB));
    const cosProjection = dot(normalA, normalB);
    const angleMagnitude = squareRoot(add(
      multiply(sinProjection, sinProjection),
      multiply(cosProjection, cosProjection),
    ));
    const sinActual = divide(sinProjection, angleMagnitude);
    const cosActual = divide(cosProjection, angleMagnitude);
    const parentA = tree.parent.get(faces[0]);
    const reverse = parentA?.parentFaceId === faces[1];
    const hinge = tree.hinges?.find((entry) =>
      entry.creaseId === component.sourceId
      && entry.faceAId === faces[0]
      && entry.faceBId === faces[1]);
    if (!hinge) throw new Error(`Interval fold closure cannot find hinge "${component.sourceId}".`);
    const assignment = groupByCrease.get(component.sourceId);
    const target = assignment
      ? multiply(assignment.angle, constant(assignment.ratio, dimension))
      : constant(hinge.foldAngle, dimension);
    const signedTarget = reverse
      ? { value: intervalNegate(target.value), derivative: target.derivative.map(intervalNegate) }
      : target;
    const sinDifference = subtract(
      multiply(sinActual, cosine(signedTarget)),
      multiply(cosActual, sine(signedTarget)),
    );
    angleBranchCosines.push(add(
      multiply(cosActual, cosine(signedTarget)),
      multiply(sinActual, sine(signedTarget)),
    ).value);
    return sinDifference;
  });
  const cycleClosures = (fold.closureAudit?.fundamentalCycles ?? []).map((cycle) => {
    const faceAId = cycle.facePath[0];
    const faceBId = cycle.facePath.at(-2);
    const hinge = tree.hinges?.find((entry) =>
      entry.creaseId === cycle.closingCreaseId
      && entry.faceAId === faceAId
      && entry.faceBId === faceBId);
    const transformA = faceAId ? transforms.get(faceAId) : undefined;
    const transformB = faceBId ? transforms.get(faceBId) : undefined;
    if (!hinge || !transformA || !transformB) {
      throw new Error(`Interval fold closure cannot resolve fundamental cycle "${cycle.id}".`);
    }
    const vertex1 = model.getVertex(hinge.v1);
    const vertex2 = model.getVertex(hinge.v2);
    if (!vertex1 || !vertex2) {
      throw new Error(`Interval fold closure cannot resolve cycle hinge "${hinge.creaseId}".`);
    }
    const dx = vertex2.x - vertex1.x;
    const dy = vertex2.y - vertex1.y;
    const lengthSquared = intervalAdd(
      intervalMultiply(interval(dx), interval(dx)),
      intervalMultiply(interval(dy), interval(dy)),
    );
    if (!Number.isFinite(lengthSquared.upper) || lengthSquared.lower <= 0) {
      throw new Error(`Fundamental cycle "${cycle.id}" contains a degenerate hinge.`);
    }
    const length = intervalSqrt(lengthSquared);
    const axis: [Interval, Interval, Interval] = [
      intervalDivide(interval(dx), length),
      intervalDivide(interval(dy), length),
      interval(0),
    ];
    const assignment = groupByCrease.get(hinge.creaseId);
    const targetAngle = assignment
      ? multiply(assignment.angle, constant(assignment.ratio, dimension))
      : constant(hinge.foldAngle, dimension);
    const reverse = tree.parent.get(hinge.faceAId)?.parentFaceId === hinge.faceBId;
    const directedTarget = reverse ? negate(targetAngle) : targetAngle;
    const edgeTransform = matrixMultiply(
      matrixMultiply(
        translation(vertex1.x, vertex1.y, 0, dimension),
        axisRotation(axis, directedTarget),
      ),
      translation(-vertex1.x, -vertex1.y, 0, dimension),
    );
    const expectedB = matrixMultiply(transformA, edgeTransform);
    const transformError = matrixMultiply(rigidInverse(expectedB), transformB);
    const half = constant(0.5, dimension);
    // On SO(3), the skew residual is zero at identity and at pi rotations; the
    // positive trace margin excludes the latter branch.
    const rotationResidual: [Jet, Jet, Jet] = [
      multiply(subtract(transformError[2]![1]!, transformError[1]![2]!), half),
      multiply(subtract(transformError[0]![2]!, transformError[2]![0]!), half),
      multiply(subtract(transformError[1]![0]!, transformError[0]![1]!), half),
    ];
    const rotationBranchMargin = add(
      add(
        add(transformError[0]![0]!, transformError[1]![1]!),
        transformError[2]![2]!,
      ),
      constant(1, dimension),
    );
    return {
      cycleId: cycle.id,
      closingCreaseId: cycle.closingCreaseId,
      facePath: cycle.facePath,
      translationResidual: [
        transformError[0]![3]!.value,
        transformError[1]![3]!.value,
        transformError[2]![3]!.value,
      ] as [Interval, Interval, Interval],
      translationJacobian: [
        transformError[0]![3]!.derivative,
        transformError[1]![3]!.derivative,
        transformError[2]![3]!.derivative,
      ],
      rotationResidual: rotationResidual.map((entry) => entry.value) as [Interval, Interval, Interval],
      rotationJacobian: rotationResidual.map((entry) => entry.derivative),
      rotationBranchMargin: rotationBranchMargin.value,
    };
  });

  const cycleResiduals = cycleClosures.flatMap((cycle) => [
    ...cycle.translationResidual,
    ...cycle.rotationResidual,
  ]);
  const cycleJacobian = cycleClosures.flatMap((cycle) => [
    ...cycle.translationJacobian,
    ...cycle.rotationJacobian,
  ]);
  return {
    dependentGroupIds,
    vertexPositions,
    residuals: residuals.map((residual) => residual.value),
    jacobian: residuals.map((residual) => residual.derivative),
    angleBranchCosines,
    cycleClosures,
    cycleResiduals,
    cycleJacobian,
    cycleBranchMargins: cycleClosures.map((cycle) => cycle.rotationBranchMargin),
  };
}

export function diagnoseIntervalFoldSystem(
  input: IntervalFoldClosureInput,
  relativeRankTolerance = 1e-10,
): IntervalFoldSystemDiagnostics {
  return prepareIntervalFoldSystem(input, relativeRankTolerance).diagnostics;
}

function prepareIntervalFoldSystem(
  input: IntervalFoldClosureInput,
  relativeRankTolerance: number,
): {
  diagnostics: IntervalFoldSystemDiagnostics;
  full: IntervalFoldClosureEvaluation;
  point: IntervalFoldClosureEvaluation;
  canonical: {
    equations: CanonicalClosureEquation[];
    residuals: Interval[];
    jacobian: Interval[][];
    centerJacobian: Interval[][];
    rowScales: number[];
  };
} {
  if (!Number.isFinite(relativeRankTolerance) || relativeRankTolerance <= 0) {
    throw new Error('Numerical rank tolerance must be finite and positive.');
  }
  const full = evaluateIntervalFoldClosure(input);
  const components = input.fold.closureAudit?.residualComponents;
  if (!components || components.length !== full.residuals.length) {
    throw new Error('Complete closure provenance does not match the interval residual vector.');
  }
  const centerAngles = full.dependentGroupIds.map((id) =>
    intervalMidpoint(input.dependentAngleBoxes.get(id)!));
  const centerBoxes = new Map(
    full.dependentGroupIds.map((id, index) => [id, interval(centerAngles[index]!)]),
  );
  const pointEvaluation = evaluateIntervalFoldClosure({
    ...input,
    driverAngle: interval(intervalMidpoint(input.driverAngle)),
    dependentAngleBoxes: centerBoxes,
  });
  const rowScales = components.map((component) =>
    component.kind === 'non-tree-hinge-angle' ? characteristicLength(input.model) : 1);
  const scaledCenterJacobian = pointEvaluation.jacobian.map((row, rowIndex) =>
    row.map((entry) => intervalMidpoint(entry) * rowScales[rowIndex]!));
  const cycleRowScale = characteristicLength(input.model);
  const cycleRowScales = full.cycleResiduals.map((_, index) =>
    index % 6 < 3 ? 1 : cycleRowScale);
  const scaledCycleCenterJacobian = pointEvaluation.cycleJacobian.map((row, rowIndex) =>
    row.map((entry) => intervalMidpoint(entry) * cycleRowScales[rowIndex]!));
  if (
    rowScales.some((scale) => !Number.isFinite(scale) || scale <= 0)
    || !Number.isFinite(cycleRowScale)
    || cycleRowScale <= 0
    || scaledCenterJacobian.some((row) => row.some((value) => !Number.isFinite(value)))
    || scaledCycleCenterJacobian.some((row) => row.some((value) => !Number.isFinite(value)))
  ) {
    throw new Error('Numerical rank diagnostics received a non-finite center Jacobian.');
  }
  const structuralIdentityIndices = components
    .filter((component) => component.structuralProof)
    .map((component) => component.index);
  const activeConstraintIndices = components
    .filter((component) => !component.structuralProof)
    .map((component) => component.index);
  const selection = selectIndependentRows(
    activeConstraintIndices.map((index) => scaledCenterJacobian[index]!),
    relativeRankTolerance,
  );
  const cycleSelection = selectIndependentRows(
    scaledCycleCenterJacobian,
    relativeRankTolerance,
  );
  const cycleDefinitions = input.fold.closureAudit!.fundamentalCycles;
  const { equations: canonicalEquations, proofs } = buildCanonicalEquations(
    components,
    input.fold.kinematicTree!,
    cycleDefinitions,
  );
  const canonicalResiduals = canonicalEquations.map((equation) =>
    equation.cycleResidualIndex === undefined
      ? full.residuals[equation.legacyResidualIndex!]!
      : full.cycleResiduals[equation.cycleResidualIndex]!);
  const canonicalJacobian = canonicalEquations.map((equation) =>
    equation.cycleResidualIndex === undefined
      ? full.jacobian[equation.legacyResidualIndex!]!
      : full.cycleJacobian[equation.cycleResidualIndex]!);
  const canonicalCenterResiduals = canonicalEquations.map((equation) =>
    equation.cycleResidualIndex === undefined
      ? pointEvaluation.residuals[equation.legacyResidualIndex!]!
      : pointEvaluation.cycleResiduals[equation.cycleResidualIndex]!);
  const canonicalCenterJacobian = canonicalEquations.map((equation) =>
    equation.cycleResidualIndex === undefined
      ? pointEvaluation.jacobian[equation.legacyResidualIndex!]!
      : pointEvaluation.cycleJacobian[equation.cycleResidualIndex]!);
  const canonicalRowScales = canonicalEquations.map((equation) =>
    equation.kind === 'fundamental-cycle-rotation'
    || equation.kind === 'fallback-hinge-angle'
      ? cycleRowScale
      : 1);
  const scaledCanonicalCenterJacobian = canonicalCenterJacobian.map((row, rowIndex) =>
    row.map((entry) => intervalMidpoint(entry) * canonicalRowScales[rowIndex]!));
  if (scaledCanonicalCenterJacobian.some((row) => row.some((value) => !Number.isFinite(value)))) {
    throw new Error('Canonical closure diagnostics received a non-finite center Jacobian.');
  }
  const canonicalSelection = selectIndependentRows(
    scaledCanonicalCenterJacobian,
    relativeRankTolerance,
  );
  const canonicalSelectedConstraintIndexSet = new Set(canonicalSelection.indices);
  const selectedConstraintIndices = selection.indices.map((index) =>
    activeConstraintIndices[index]!);
  const constraintAssessments = components.map((component): ConstraintProofAssessment => {
    const proof = proofs.get(component.index);
    if (proof?.kind === 'tree-hinge-path') {
      return {
        index: component.index,
        kind: component.kind,
        sourceId: component.sourceId,
        component: component.component,
        disposition: 'structurally-proved',
        proof,
        reason: 'The shared vertex is invariant along a recorded tree-hinge path.',
      };
    }
    if (proof) {
      return {
        index: component.index,
        kind: component.kind,
        sourceId: component.sourceId,
        component: component.component,
        disposition: 'cycle-derived',
        proof,
        reason: 'This residual follows if every referenced fundamental-cycle transform closes.',
      };
    }
    const canonicalIndex = canonicalEquations.findIndex((equation) =>
      equation.legacyResidualIndex === component.index);
    if (canonicalIndex >= 0 && canonicalSelectedConstraintIndexSet.has(canonicalIndex)) {
      return {
        index: component.index,
        kind: component.kind,
        sourceId: component.sourceId,
        component: component.component,
        disposition: 'candidate-selected',
        reason: 'Selected for the square candidate subsystem; this is not yet a proof that omitted rows follow.',
      };
    }
    const reason = component.kind === 'weld-endpoint'
      ? 'External weld endpoint; no structural dependency proof is recorded.'
      : component.kind === 'shared-vertex'
        ? 'No tree-hinge path proof is recorded for this shared-vertex component.'
        : 'The hinge-angle row has no dependency proof from the selected equations.';
    return {
      index: component.index,
      kind: component.kind,
      sourceId: component.sourceId,
      component: component.component,
      disposition: 'unverified',
      reason,
    };
  });
  const rowResidualNorms = Array.from({ length: components.length }, () => 0);
  selection.rowResidualNorms.forEach((norm, index) => {
    rowResidualNorms[activeConstraintIndices[index]!] = norm;
  });
  return {
    full,
    point: pointEvaluation,
    canonical: {
      equations: canonicalEquations,
      residuals: canonicalResiduals,
      jacobian: canonicalJacobian,
      centerJacobian: canonicalCenterJacobian,
      rowScales: canonicalRowScales,
    },
    diagnostics: {
      dependentGroupIds: full.dependentGroupIds,
      unknownCount: full.dependentGroupIds.length,
      constraintCount: full.residuals.length,
      effectiveConstraintCount: activeConstraintIndices.length,
      numericalRank: selection.indices.length,
      rankThreshold: selection.threshold,
      structuralIdentityIndices,
      selectedConstraintIndices,
      omittedConstraintIndices: activeConstraintIndices
        .filter((index) => !selectedConstraintIndices.includes(index)),
      potentiallyDependentConstraintIndices: components
        .filter((component) =>
          !component.structuralProof)
        .map((component) => component.index)
        .filter((index) =>
          !selectedConstraintIndices.includes(index)
          && rowResidualNorms[index]! <= selection.threshold),
      rowResidualNorms,
      residualComponents: components,
      intervalResiduals: full.residuals,
      centerResiduals: pointEvaluation.residuals,
      scaledCenterJacobian,
      intervalJacobian: full.jacobian,
      fundamentalCycleCount: full.cycleClosures.length,
      cycleConstraintCount: full.cycleResiduals.length,
      cycleNumericalRank: cycleSelection.indices.length,
      cycleSelectedConstraintIndices: cycleSelection.indices,
      cycleOmittedConstraintIndices: full.cycleResiduals
        .map((_, index) => index)
        .filter((index) => !cycleSelection.indices.includes(index)),
      cycleResiduals: full.cycleResiduals,
      cycleCenterResiduals: pointEvaluation.cycleResiduals,
      cycleJacobian: full.cycleJacobian,
      cycleBranchMargins: full.cycleBranchMargins,
      canonicalConstraintCount: canonicalEquations.length,
      canonicalNumericalRank: canonicalSelection.indices.length,
      canonicalSelectedConstraintIndices: canonicalSelection.indices,
      canonicalOmittedConstraintIndices: canonicalEquations
        .map((_, index) => index)
        .filter((index) => !canonicalSelectedConstraintIndexSet.has(index)),
      canonicalEquations,
      canonicalResiduals,
      canonicalCenterResiduals,
      canonicalJacobian,
      constraintAssessments,
    },
  };
}

export function certifyIntervalFoldBranch(
  input: IntervalFoldClosureInput,
): IntervalFoldSystemCertification {
  const { diagnostics, full, canonical } = prepareIntervalFoldSystem(input, 1e-10);
  const box = full.dependentGroupIds.map((id) => input.dependentAngleBoxes.get(id)!);
  const base = {
    diagnostics,
    remainingConstraintStatus: diagnostics.canonicalOmittedConstraintIndices.length > 0
      ? 'unverified' as const
      : 'none' as const,
  };
  if (full.residuals.some((residual, index) =>
    !diagnostics.structuralIdentityIndices.includes(index)
    && !intervalContainsZero(residual))) {
    return {
      status: 'certified-empty',
      reason: 'A non-structural closure residual excludes zero over the full angle box.',
      box,
      selectedSubsystemStatus: 'certified-empty',
      selectedSubsystemReason: 'The complete system is excluded by a full-system residual.',
      ...base,
    };
  }
  if (full.cycleResiduals.some((residual) => !intervalContainsZero(residual))) {
    return {
      status: 'certified-empty',
      reason: 'A fundamental-cycle holonomy residual excludes zero over the full angle box.',
      box,
      selectedSubsystemStatus: 'certified-empty',
      selectedSubsystemReason: 'A necessary cycle-closure equation excludes the complete system.',
      ...base,
    };
  }
  if (full.angleBranchCosines.some((margin) => margin.upper < 0)) {
    return {
      status: 'certified-empty',
      reason: 'A non-tree hinge stays on the wrong angle branch throughout this box.',
      box,
      selectedSubsystemStatus: 'certified-empty',
      selectedSubsystemReason: 'A hinge-angle branch condition excludes the full system.',
      ...base,
    };
  }
  if (full.cycleBranchMargins.some((margin) => margin.lower <= 0)) {
    return {
      status: 'unresolved',
      reason: 'A fundamental-cycle rotation chart may include the pi-rotation alias.',
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'The cycle rotation identity chart is not separated from its alias.',
      ...base,
    };
  }
  if (box.length === 0) {
    return {
      status: 'unresolved',
      reason: 'No dependent angle is available for a unique-root test; residual enclosures still include zero.',
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'No unknown angle is available for a square subsystem.',
      ...base,
    };
  }
  if (canonical.equations.length < box.length) {
    return {
      status: 'unresolved',
      reason: `There are ${canonical.equations.length} canonical constraints for ${box.length} unknown angles; the system is underdetermined.`,
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'Too few constraints are available to form a square subsystem.',
      ...base,
    };
  }
  if (diagnostics.canonicalNumericalRank < box.length) {
    return {
      status: 'unresolved',
      reason: `The canonical center Jacobian has numerical rank ${diagnostics.canonicalNumericalRank} for ${box.length} unknown angles; no full-rank square subsystem was identified.`,
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'Numerical row selection did not find full column rank; rank remains diagnostic only.',
      ...base,
    };
  }
  if (full.angleBranchCosines.some((margin) => margin.lower <= 0)) {
    return {
      status: 'unresolved',
      reason: 'A hinge-angle branch may cross the sine-equation alias at pi; angle branch identity is not certified.',
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'The hinge-angle branch condition is not separated from zero.',
      ...base,
    };
  }

  const centerAngles = box.map(intervalMidpoint);
  const centerBoxes = new Map(
    full.dependentGroupIds.map((id, index) => [id, interval(centerAngles[index]!)]),
  );
  const centerOverParameter = evaluateIntervalFoldClosure({
    ...input,
    dependentAngleBoxes: centerBoxes,
  });
  const centerCanonicalResiduals = canonical.equations.map((equation) =>
    equation.cycleResidualIndex === undefined
      ? centerOverParameter.residuals[equation.legacyResidualIndex!]!
      : centerOverParameter.cycleResiduals[equation.cycleResidualIndex]!);
  const selected = diagnostics.canonicalSelectedConstraintIndices;
  const rowScales = selected.map((index) => canonical.rowScales[index]!);
  const selectedCenterJacobian = selected.map((index, row) =>
    canonical.centerJacobian[index]!.map((entry) =>
      intervalMidpoint(entry) * rowScales[row]!));
  const preconditioner = invertMidpointMatrix(selectedCenterJacobian);
  if (!preconditioner) {
    return {
      status: 'unresolved',
      reason: 'The midpoint interval Jacobian is singular or too ill-conditioned to precondition.',
      box,
      selectedSubsystemStatus: 'unresolved',
      selectedSubsystemReason: 'The selected center Jacobian could not be inverted numerically.',
      ...base,
    };
  }
  const selectedSubsystem = certifyParametricRootBranch(
    box,
    centerAngles,
    selected.map((index, row) =>
      scaleInterval(centerCanonicalResiduals[index]!, rowScales[row]!)),
    selected.map((index, row) =>
      scaleInterval(canonical.residuals[index]!, rowScales[row]!)),
    selected.map((index, row) =>
      canonical.jacobian[index]!.map((entry) => scaleInterval(entry, rowScales[row]!))),
    preconditioner,
  );
  if (selectedSubsystem.status !== 'certified-unique') {
    return {
      ...selectedSubsystem,
      diagnostics,
      selectedSubsystemStatus: selectedSubsystem.status,
      selectedSubsystemReason: selectedSubsystem.reason,
      remainingConstraintStatus: diagnostics.canonicalOmittedConstraintIndices.length > 0
        ? 'unverified'
        : 'none',
    };
  }
  if (diagnostics.canonicalOmittedConstraintIndices.length > 0) {
    return {
      status: 'unresolved',
      reason: `The selected canonical square subsystem has a unique certified root, but ${diagnostics.canonicalOmittedConstraintIndices.length} canonical equations remain unverified.`,
      box,
      krawczykImage: selectedSubsystem.krawczykImage,
      diagnostics,
      selectedSubsystemStatus: 'certified-unique',
      selectedSubsystemReason: selectedSubsystem.reason,
      remainingConstraintStatus: 'unverified',
    };
  }
  return {
    ...selectedSubsystem,
    diagnostics,
    selectedSubsystemStatus: selectedSubsystem.status,
    selectedSubsystemReason: selectedSubsystem.reason,
    remainingConstraintStatus: 'none',
  };
}

function scaleInterval(value: Interval, scale: number): Interval {
  return intervalMultiply(value, interval(scale));
}

function characteristicLength(model: OrigamiModel): number {
  const vertices = Array.from(model.vertices.values());
  if (vertices.length === 0) return 1;
  const xs = vertices.map((vertex) => vertex.x);
  const ys = vertices.map((vertex) => vertex.y);
  return Math.max(
    1e-3,
    Math.hypot(
      Math.max(...xs) - Math.min(...xs),
      Math.max(...ys) - Math.min(...ys),
    ),
  );
}

function selectIndependentRows(
  matrix: readonly (readonly number[])[],
  relativeTolerance: number,
): { indices: number[]; threshold: number; rowResidualNorms: number[] } {
  const columnCount = matrix[0]?.length ?? 0;
  if (matrix.some((row) => row.length !== columnCount)) {
    throw new Error('Numerical rank diagnostics received a ragged Jacobian.');
  }
  const residualRows = matrix.map((row) => [...row]);
  const initialMaximum = Math.max(0, ...residualRows.map((row) => Math.hypot(...row)));
  const threshold = initialMaximum * Math.max(
    relativeTolerance,
    Number.EPSILON * Math.max(matrix.length, columnCount) * 10,
  );
  const selected: number[] = [];
  const available = new Set(matrix.map((_, index) => index));
  while (selected.length < columnCount && available.size > 0) {
    let pivotIndex = -1;
    let pivotNorm = -1;
    for (const index of available) {
      const norm = Math.hypot(...residualRows[index]!);
      if (norm > pivotNorm) {
        pivotIndex = index;
        pivotNorm = norm;
      }
    }
    if (pivotIndex < 0 || pivotNorm <= threshold) break;
    selected.push(pivotIndex);
    available.delete(pivotIndex);
    const basis = residualRows[pivotIndex]!.map((value) => value / pivotNorm);
    for (const index of available) {
      const row = residualRows[index]!;
      for (let pass = 0; pass < 2; pass++) {
        const projection = row.reduce((sum, value, column) =>
          sum + value * basis[column]!, 0);
        for (let column = 0; column < columnCount; column++) {
          row[column] -= projection * basis[column]!;
        }
      }
    }
  }
  const basis = selected.map((index) => {
    const residual = residualRows[index]!;
    const norm = Math.hypot(...residual);
    return residual.map((value) => value / norm);
  });
  const rowResidualNorms = matrix.map((source) => {
    const residual = [...source];
    for (const vector of basis) {
      for (let pass = 0; pass < 2; pass++) {
        const projection = residual.reduce((sum, value, column) =>
          sum + value * vector[column]!, 0);
        for (let column = 0; column < columnCount; column++) {
          residual[column] -= projection * vector[column]!;
        }
      }
    }
    return Math.hypot(...residual);
  });
  return { indices: selected, threshold, rowResidualNorms };
}
function invertMidpointMatrix(matrix: readonly (readonly number[])[]): number[][] | null {
  const size = matrix.length;
  if (size === 0 || matrix.some((row) => row.length !== size)) return null;
  const augmented = matrix.map((row, index) => [
    ...row,
    ...Array.from({ length: size }, (_, column) => Number(index === column)),
  ]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row]![column]!) > Math.abs(augmented[pivot]![column]!)) {
        pivot = row;
      }
    }
    const pivotValue = augmented[pivot]![column]!;
    if (!Number.isFinite(pivotValue) || Math.abs(pivotValue) < 1e-12) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot]!, augmented[column]!];
    for (let entry = 0; entry < 2 * size; entry++) {
      augmented[column]![entry] /= pivotValue;
    }
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const factor = augmented[row]![column]!;
      for (let entry = 0; entry < 2 * size; entry++) {
        augmented[row]![entry] -= factor * augmented[column]![entry]!;
      }
    }
  }
  return augmented.map((row) => row.slice(size));
}

function componentCoordinate(
  vector: [Jet, Jet, Jet],
  component: 'x' | 'y' | 'z' | 'angle',
): Jet {
  if (component === 'angle') throw new Error('Expected a positional closure component.');
  return vector[component === 'x' ? 0 : component === 'y' ? 1 : 2];
}

function dependentGroupBoxesMissing(
  dependentGroupIds: readonly string[],
  boxes: ReadonlyMap<string, Interval>,
): boolean {
  return dependentGroupIds.some((id) => !boxes.has(id));
}

function isFiniteInterval(value: Interval): boolean {
  return Number.isFinite(value.lower)
    && Number.isFinite(value.upper)
    && value.lower <= value.upper;
}
