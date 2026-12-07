import * as THREE from 'three';
import type { OrigamiModel } from './OrigamiModel';
import {
  auditClosure,
  type BfsFoldTree,
  type ClosureAuditReport,
} from './kinematicClosure';
import type { ClosedLoopWeld } from './types';

const MAX_ITERATIONS = 80;
const FINITE_DIFFERENCE_STEP = 1e-6;

export interface RigidClosureSolveDiagnostics {
  status: 'converged' | 'not-converged' | 'singular' | 'no-constraints';
  iterations: number;
  initialResidualNorm: number;
  finalResidualNorm: number;
}

export interface RigidClosureSolveResult {
  tree: BfsFoldTree;
  diagnostics: RigidClosureSolveDiagnostics;
  audit: ClosureAuditReport;
}

interface FaceVariable {
  faceId: string;
  component: number;
}

function characteristicLength(model: OrigamiModel): number {
  if (model.vertices.size === 0) return 1;
  const xs = Array.from(model.vertices.values(), (vertex) => vertex.x);
  const ys = Array.from(model.vertices.values(), (vertex) => vertex.y);
  return Math.max(1e-3, Math.hypot(
    Math.max(...xs) - Math.min(...xs),
    Math.max(...ys) - Math.min(...ys),
  ));
}

function transformedVertex(
  model: OrigamiModel,
  transforms: Map<string, THREE.Matrix4>,
  faceId: string,
  vertexId: string,
): THREE.Vector3 | null {
  const vertex = model.getVertex(vertexId);
  const transform = transforms.get(faceId);
  if (!vertex || !transform) return null;
  return new THREE.Vector3(vertex.x, vertex.y, 0).applyMatrix4(transform);
}

function sharedVertexResiduals(
  model: OrigamiModel,
  transforms: Map<string, THREE.Matrix4>,
): number[] {
  const locations = new Map<string, THREE.Vector3[]>();
  for (const face of model.faces.values()) {
    const transform = transforms.get(face.id);
    if (!transform) continue;
    for (const vertexId of face.vertexIds) {
      const vertex = model.getVertex(vertexId);
      if (!vertex) continue;
      const points = locations.get(vertexId) ?? [];
      points.push(new THREE.Vector3(vertex.x, vertex.y, 0).applyMatrix4(transform));
      locations.set(vertexId, points);
    }
  }
  const residuals: number[] = [];
  for (const points of locations.values()) {
    const anchor = points[0];
    for (let i = 1; i < points.length; i++) {
      residuals.push(points[i].x - anchor.x, points[i].y - anchor.y, points[i].z - anchor.z);
    }
  }
  return residuals;
}

function residualVector(
  model: OrigamiModel,
  tree: BfsFoldTree,
  transforms: Map<string, THREE.Matrix4>,
  welds: ClosedLoopWeld[],
  lengthScale: number,
): number[] {
  const candidateTree = { ...tree, transforms };
  const audit = auditClosure(model, candidateTree, welds);
  const residuals: number[] = [];

  for (const hinge of tree.hinges ?? []) {
    for (const vertexId of [hinge.v1, hinge.v2]) {
      const a = transformedVertex(model, transforms, hinge.faceAId, vertexId);
      const b = transformedVertex(model, transforms, hinge.faceBId, vertexId);
      if (!a || !b) {
        residuals.push(1e3, 1e3, 1e3);
      } else {
        residuals.push(b.x - a.x, b.y - a.y, b.z - a.z);
      }
    }
  }
  for (const hinge of audit.hinges) {
    const angleError = Number.isFinite(hinge.actualAngle)
      ? Math.atan2(
        Math.sin(hinge.actualAngle - hinge.targetAngle),
        Math.cos(hinge.actualAngle - hinge.targetAngle),
      )
      : 1e3;
    residuals.push(angleError * lengthScale);
  }

  for (const weld of welds) {
    const first = tree.vertexFace.get(weld.v1);
    const second = tree.vertexFace.get(weld.v2);
    const a = first ? transformedVertex(model, transforms, first, weld.v1) : null;
    const b = second ? transformedVertex(model, transforms, second, weld.v2) : null;
    if (!a || !b) {
      residuals.push(1e3, 1e3, 1e3);
    } else {
      residuals.push(b.x - a.x, b.y - a.y, b.z - a.z);
    }
  }

  residuals.push(...sharedVertexResiduals(model, transforms));
  return residuals;
}

function applyPoseIncrement(
  transform: THREE.Matrix4,
  delta: number[],
): THREE.Matrix4 {
  const translation = new THREE.Vector3(delta[0], delta[1], delta[2]);
  const rotationVector = new THREE.Vector3(delta[3], delta[4], delta[5]);
  const angle = rotationVector.length();
  const rotation = angle > 1e-14
    ? new THREE.Matrix4().makeRotationAxis(rotationVector.multiplyScalar(1 / angle), angle)
    : new THREE.Matrix4();
  const step = new THREE.Matrix4()
    .makeTranslation(translation.x, translation.y, translation.z)
    .multiply(rotation);
  return step.multiply(transform);
}

function perturb(
  transforms: Map<string, THREE.Matrix4>,
  variables: FaceVariable[],
  index: number,
  step: number,
): Map<string, THREE.Matrix4> {
  const faceId = variables[index].faceId;
  const component = variables[index].component;
  const delta = [0, 0, 0, 0, 0, 0];
  delta[component] = step;
  const result = new Map(transforms);
  const base = transforms.get(faceId);
  if (base) result.set(faceId, applyPoseIncrement(base, delta));
  return result;
}

function jacobian(
  model: OrigamiModel,
  tree: BfsFoldTree,
  transforms: Map<string, THREE.Matrix4>,
  welds: ClosedLoopWeld[],
  variables: FaceVariable[],
  lengthScale: number,
  baseResiduals: number[],
): number[][] {
  const matrix = Array.from(
    { length: baseResiduals.length },
    () => new Array<number>(variables.length).fill(0),
  );
  for (let column = 0; column < variables.length; column++) {
    const component = variables[column].component;
    const step = FINITE_DIFFERENCE_STEP * (component < 3 ? lengthScale : 1);
    const candidate = perturb(transforms, variables, column, step);
    const next = residualVector(model, tree, candidate, welds, lengthScale);
    for (let row = 0; row < baseResiduals.length; row++) {
      matrix[row][column] = (next[row] - baseResiduals[row]) / step;
    }
  }
  return matrix;
}

function dampedLeastSquaresStep(J: number[][], residuals: number[], damping: number): number[] | null {
  const n = J[0]?.length ?? 0;
  const normal = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const gradient = new Array<number>(n).fill(0);
  for (let row = 0; row < J.length; row++) {
    for (let i = 0; i < n; i++) {
      gradient[i] += J[row][i] * residuals[row];
      for (let j = 0; j < n; j++) normal[i][j] += J[row][i] * J[row][j];
    }
  }
  for (let i = 0; i < n; i++) normal[i][i] += damping;
  const augmented = normal.map((row, i) => [...row, -gradient[i]]);
  for (let column = 0; column < n; column++) {
    let pivot = column;
    for (let row = column + 1; row < n; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (Math.abs(augmented[pivot][column]) < 1e-14) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const divisor = augmented[column][column];
    for (let j = column; j <= n; j++) augmented[column][j] /= divisor;
    for (let row = 0; row < n; row++) {
      if (row === column) continue;
      const factor = augmented[row][column];
      for (let j = column; j <= n; j++) augmented[row][j] -= factor * augmented[column][j];
    }
  }
  return augmented.map((row) => row[n]);
}

function applyStep(
  transforms: Map<string, THREE.Matrix4>,
  variables: FaceVariable[],
  step: number[],
): Map<string, THREE.Matrix4> {
  const increments = new Map<string, number[]>();
  variables.forEach((variable, index) => {
    const delta = increments.get(variable.faceId) ?? [0, 0, 0, 0, 0, 0];
    delta[variable.component] = step[index];
    increments.set(variable.faceId, delta);
  });
  const result = new Map(transforms);
  for (const [faceId, delta] of increments) {
    const transform = transforms.get(faceId);
    if (transform) result.set(faceId, applyPoseIncrement(transform, delta));
  }
  return result;
}

function squaredNorm(values: number[]): number {
  return values.reduce((sum, value) => sum + value * value, 0);
}

function makeResult(
  model: OrigamiModel,
  tree: BfsFoldTree,
  transforms: Map<string, THREE.Matrix4>,
  welds: ClosedLoopWeld[],
  diagnostics: RigidClosureSolveDiagnostics,
): RigidClosureSolveResult {
  const solvedTree = { ...tree, transforms };
  return {
    tree: solvedTree,
    diagnostics,
    audit: auditClosure(model, solvedTree, welds),
  };
}

/** Jointly adjusts rigid face poses; the root is fixed and all acceptance is re-audited. */
export function solveRigidClosure(
  model: OrigamiModel,
  tree: BfsFoldTree,
  welds: Iterable<ClosedLoopWeld>,
  maxIterations = MAX_ITERATIONS,
): RigidClosureSolveResult {
  const activeWelds = Array.from(welds).filter((weld) => weld.enabled);
  const transforms = new Map(
    Array.from(tree.transforms, ([faceId, transform]) => [faceId, transform.clone()]),
  );
  const variables = Array.from(transforms.keys())
    .filter((faceId) => faceId !== tree.rootFaceId)
    .sort()
    .flatMap((faceId) => Array.from({ length: 6 }, (_, component) => ({ faceId, component })));
  const lengthScale = characteristicLength(model);
  const initialResiduals = residualVector(model, tree, transforms, activeWelds, lengthScale);
  const initialResidualNorm = Math.sqrt(squaredNorm(initialResiduals));
  if (variables.length === 0 || (tree.hinges?.length ?? 0) === 0 || activeWelds.length === 0) {
    return makeResult(model, tree, transforms, activeWelds, {
      status: 'no-constraints',
      iterations: 0,
      initialResidualNorm,
      finalResidualNorm: initialResidualNorm,
    });
  }

  let residuals = initialResiduals;
  let cost = squaredNorm(residuals);
  let damping = 1e-3;
  let iterations = 0;
  let status: RigidClosureSolveDiagnostics['status'] = 'not-converged';
  for (; iterations < maxIterations; iterations++) {
    const audit = auditClosure(model, { ...tree, transforms }, activeWelds);
    if (audit.status !== 'failed') {
      status = 'converged';
      break;
    }
    const J = jacobian(model, tree, transforms, activeWelds, variables, lengthScale, residuals);
    const step = dampedLeastSquaresStep(J, residuals, damping);
    if (!step || !step.every(Number.isFinite)) {
      status = 'singular';
      break;
    }
    let accepted = false;
    for (let scale = 1; scale >= 1 / 64; scale /= 2) {
      const scaledStep = step.map((value) => value * scale);
      const candidate = applyStep(transforms, variables, scaledStep);
      const candidateResiduals = residualVector(model, tree, candidate, activeWelds, lengthScale);
      const candidateCost = squaredNorm(candidateResiduals);
      if (Number.isFinite(candidateCost) && candidateCost < cost) {
        transforms.clear();
        for (const [faceId, transform] of candidate) transforms.set(faceId, transform);
        residuals = candidateResiduals;
        cost = candidateCost;
        damping = Math.max(1e-9, damping / 3);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      damping *= 10;
      if (damping > 1e10) {
        status = 'not-converged';
        break;
      }
    }
  }

  const audit = auditClosure(model, { ...tree, transforms }, activeWelds);
  if (audit.status !== 'failed') status = 'converged';
  return makeResult(model, tree, transforms, activeWelds, {
    status,
    iterations,
    initialResidualNorm,
    finalResidualNorm: Math.sqrt(squaredNorm(residuals)),
  });
}
