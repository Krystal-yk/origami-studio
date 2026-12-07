import { isBoundaryCrease, type OrigamiModel } from './OrigamiModel';
import { foldTo3DCore, type FoldResult } from './foldTo3D';
import {
  analyzeFoldCollisions,
  screenZeroThicknessSweptPanels,
  type FoldCollisionReport,
} from './interference';
import type { ClosureAuditReport } from './kinematicClosure';
import type { CertificationStatus } from './intervalCertification';
import { interval } from './intervalCertification';
import { certifyIntervalFoldBranch } from './intervalFoldClosure';
import {
  jacobianSingularityReport,
  type JacobianSingularityReport,
} from './se3';

export interface FoldAngleGroup {
  id: string;
  label?: string;
  creaseIds: readonly string[];
  /** Per-crease multiplier relative to the group's scalar angle. Defaults to 1. */
  ratios?: readonly number[];
}

export function synchronizedCreaseTypeGroups(model: OrigamiModel): FoldAngleGroup[] {
  return (['mountain', 'valley'] as const).flatMap((type) => {
    const creaseIds = [...model.creases.values()]
      .filter((crease) => crease.type === type && !isBoundaryCrease(model, crease.id))
      .map((crease) => crease.id);
    return creaseIds.length > 0
      ? [{
          id: `type:${type}`,
          label: type === 'mountain' ? 'All mountain creases' : 'All valley creases',
          creaseIds,
        }]
      : [];
  });
}

export interface RigidFoldPathOptions {
  groups: readonly FoldAngleGroup[];
  driverGroupId: string;
  driveAngles: readonly number[];
  initialDriveAngle?: number;
  initialGroupAngles?: ReadonlyMap<string, number>;
  maxStepRad?: number;
  minStepRad?: number;
  maxIterations?: number;
  /** Stop at a sampled zero-thickness panel intersection; defaults to reporting only. */
  stopAtCollision?: boolean;
}

export interface RigidFoldPathSample {
  driveAngle: number;
  groupAngles: Record<string, number>;
  fold: FoldResult;
  closure: ClosureAuditReport;
  collisions: FoldCollisionReport;
  residualNorm: number;
  iterations: number;
  jacobian: JacobianSingularityReport | null;
}

export interface RigidFoldPathResult {
  status: 'completed' | 'blocked' | 'collision-blocked' | 'underdetermined';
  message: string;
  samples: RigidFoldPathSample[];
  continuationSteps: number;
  sweepDiagnostics?: FoldPathSweepDiagnostics;
  branchCertification?: {
    status: CertificationStatus;
    reason: string;
    systemDiagnostics?: FoldConstraintDiagnosticsSummary;
    intervals: Array<{
      startAngle: number;
      endAngle: number;
      status: CertificationStatus;
      reason: string;
      systemDiagnostics?: FoldConstraintDiagnosticsSummary;
    }>;
  };
}

export interface FoldConstraintDiagnosticsSummary {
  unknownCount: number;
  constraintCount: number;
  effectiveConstraintCount: number;
  structuralIdentityCount: number;
  structurallyProvedConstraintCount: number;
  cycleDerivedConstraintCount: number;
  unverifiedConstraintCount: number;
  numericalRank: number;
  rankThreshold: number;
  selectedConstraintIndices: number[];
  omittedConstraintCount: number;
  potentiallyDependentConstraintIndices: number[];
  fundamentalCycleCount: number;
  cycleConstraintCount: number;
  cycleNumericalRank: number;
  cycleOmittedConstraintCount: number;
  canonicalConstraintCount: number;
  canonicalNumericalRank: number;
  canonicalSelectedConstraintIndices: number[];
  canonicalOmittedConstraintCount: number;
  selectedSubsystemStatus: CertificationStatus;
  remainingConstraintStatus: 'none' | 'unverified';
}

export interface FoldPathSweepDiagnostics {
  method: 'prescribed-angle-displacement-bounded-aabb' | 'dependent-angle-midpoint-only';
  status: 'swept-clear' | 'inconclusive' | 'collision-detected';
  scope: 'prescribed-group-angle-path' | 'dependent-angle-interpolation';
  dependentAngleBounds: 'prescribed-path' | 'unverified-between-samples';
  intervalCount: number;
  midpointChecks: number;
  unresolvedIntervals: Array<{ startAngle: number; endAngle: number }>;
  collisionIntervals: Array<{ startAngle: number; endAngle: number }>;
  possibleCollisionIntervals: Array<{ startAngle: number; endAngle: number }>;
  separatedPanelPairCount: number;
  maxVertexDisplacementBound: number;
  unverifiedDependentIntervals: number;
}

interface NormalizedGroup {
  id: string;
  creaseIds: string[];
  ratios: number[];
}

interface Evaluation {
  fold: FoldResult;
  closure: ClosureAuditReport;
  collisions: FoldCollisionReport | null;
  residuals: number[];
}

function normalizeGroups(
  model: OrigamiModel,
  groups: readonly FoldAngleGroup[],
): NormalizedGroup[] {
  const groupIds = new Set<string>();
  const creaseOwners = new Set<string>();
  const normalized = groups.map((group) => {
    if (!group.id || groupIds.has(group.id)) {
      throw new Error('Fold-angle group ids must be non-empty and unique.');
    }
    groupIds.add(group.id);
    if (
      group.creaseIds.length === 0
      || (group.ratios !== undefined && group.ratios.length !== group.creaseIds.length)
    ) {
      throw new Error(`Fold-angle group "${group.id}" needs one ratio per crease.`);
    }
    const ratios = group.creaseIds.map((creaseId, index) => {
      const crease = model.getCrease(creaseId);
      const ratio = group.ratios?.[index] ?? 1;
      if (
        !crease
        || (crease.type !== 'mountain' && crease.type !== 'valley')
        || !Number.isFinite(ratio)
        || Math.abs(ratio) < 1e-12
        || creaseOwners.has(creaseId)
      ) {
        throw new Error(`Fold-angle group "${group.id}" has an invalid or duplicate crease "${creaseId}".`);
      }
      creaseOwners.add(creaseId);
      return ratio;
    });
    return { id: group.id, creaseIds: [...group.creaseIds], ratios };
  });
  const foldableCreases = Array.from(model.creases.values())
    .filter((crease) => crease.type === 'mountain' || crease.type === 'valley');
  if (creaseOwners.size !== foldableCreases.length) {
    throw new Error('Every mountain and valley crease must belong to exactly one fold-angle group.');
  }
  return normalized;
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

function evaluate(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  groupAngles: ReadonlyMap<string, number>,
  lengthScale: number,
  checkCollisions = false,
): Evaluation {
  const overrides = groupCreaseAngleOverrides(groups, groupAngles);
  const fold = foldTo3DCore(model, 1, {
    useExactFoldAngles: true,
    solveWeldClosure: false,
    includeMesh: checkCollisions,
    creaseAngleOverrides: overrides,
  });
  if (!fold.closureAudit) {
    throw new Error('Fold path evaluation requires detected facets and a closure audit.');
  }
  const closure = fold.closureAudit;
  const collisions = checkCollisions
    ? analyzeFoldCollisions(model, 1, fold, overrides, true)
    : null;
  const residuals = [...closure.residualVector];
  const angleResidualCount = closure.hinges.filter((hinge) => hinge.kind === 'non-tree').length;
  for (let index = residuals.length - angleResidualCount; index < residuals.length; index++) {
    residuals[index] = residuals[index]! * lengthScale;
  }
  return { fold, closure, collisions, residuals };
}

function groupCreaseAngleOverrides(
  groups: readonly NormalizedGroup[],
  groupAngles: ReadonlyMap<string, number>,
): Map<string, number> {
  const overrides = new Map<string, number>();
  for (const group of groups) {
    const angle = groupAngles.get(group.id);
    if (angle === undefined || !Number.isFinite(angle)) {
      throw new Error(`Fold-angle group "${group.id}" has no finite angle.`);
    }
    group.creaseIds.forEach((creaseId, index) => {
      overrides.set(creaseId, angle * group.ratios[index]!);
    });
  }
  return overrides;
}

function squaredNorm(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value * value, 0);
}

function jacobianAt(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  angles: ReadonlyMap<string, number>,
  variableIds: readonly string[],
  lengthScale: number,
  baseResiduals: readonly number[],
): number[][] {
  const matrix = Array.from(
    { length: baseResiduals.length },
    () => new Array<number>(variableIds.length).fill(0),
  );
  for (let column = 0; column < variableIds.length; column++) {
    const groupId = variableIds[column]!;
    const step = 1e-6;
    const perturbedAngles = new Map(angles);
    perturbedAngles.set(groupId, (angles.get(groupId) ?? 0) + step);
    const perturbed = evaluate(model, groups, perturbedAngles, lengthScale).residuals;
    if (perturbed.length !== baseResiduals.length) {
      throw new Error('Fold closure residual dimensions changed during Jacobian evaluation.');
    }
    for (let row = 0; row < baseResiduals.length; row++) {
      matrix[row]![column] = (perturbed[row]! - baseResiduals[row]!) / step;
    }
  }
  return matrix;
}

function predictDependentAngles(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  driverGroupId: string,
  driveAngle: number,
  angles: ReadonlyMap<string, number>,
  driveDelta: number,
  lengthScale: number,
): Map<string, number> {
  const predicted = new Map(angles);
  if (Math.abs(driveDelta) <= Number.EPSILON) return predicted;
  const dependentIds = groups
    .map((group) => group.id)
    .filter((groupId) => groupId !== driverGroupId);
  if (dependentIds.length === 0) return predicted;

  const baseAngles = new Map(angles);
  baseAngles.set(driverGroupId, driveAngle);
  const baseResiduals = evaluate(model, groups, baseAngles, lengthScale).residuals;
  const dependentJacobian = jacobianAt(
    model,
    groups,
    baseAngles,
    dependentIds,
    lengthScale,
    baseResiduals,
  );
  const driveDerivative = jacobianAt(
    model,
    groups,
    baseAngles,
    [driverGroupId],
    lengthScale,
    baseResiduals,
  ).map((row) => row[0]!);
  const tangent = dampedLeastSquaresStep(
    dependentJacobian,
    driveDerivative,
    1e-10,
  );
  if (!tangent || !tangent.every(Number.isFinite)) return predicted;
  dependentIds.forEach((groupId, index) => {
    predicted.set(
      groupId,
      Math.max(
        -Math.PI,
        Math.min(Math.PI, (angles.get(groupId) ?? 0) + tangent[index]! * driveDelta),
      ),
    );
  });
  return predicted;
}

function dampedLeastSquaresStep(
  jacobian: number[][],
  residuals: readonly number[],
  damping: number,
): number[] | null {
  const variableCount = jacobian[0]?.length ?? 0;
  const normal = Array.from({ length: variableCount }, () =>
    new Array<number>(variableCount).fill(0));
  const gradient = new Array<number>(variableCount).fill(0);
  for (let row = 0; row < jacobian.length; row++) {
    for (let i = 0; i < variableCount; i++) {
      gradient[i]! += jacobian[row]![i]! * residuals[row]!;
      for (let j = 0; j < variableCount; j++) {
        normal[i]![j]! += jacobian[row]![i]! * jacobian[row]![j]!;
      }
    }
  }
  for (let index = 0; index < variableCount; index++) normal[index]![index]! += damping;
  const augmented = normal.map((row, index) => [...row, -gradient[index]!]);
  for (let column = 0; column < variableCount; column++) {
    let pivot = column;
    for (let row = column + 1; row < variableCount; row++) {
      if (Math.abs(augmented[row]![column]!) > Math.abs(augmented[pivot]![column]!)) {
        pivot = row;
      }
    }
    if (Math.abs(augmented[pivot]![column]!) < 1e-14) return null;
    [augmented[column], augmented[pivot]] = [augmented[pivot]!, augmented[column]!];
    const divisor = augmented[column]![column]!;
    for (let index = column; index <= variableCount; index++) {
      augmented[column]![index]! /= divisor;
    }
    for (let row = 0; row < variableCount; row++) {
      if (row === column) continue;
      const factor = augmented[row]![column]!;
      for (let index = column; index <= variableCount; index++) {
        augmented[row]![index]! -= factor * augmented[column]![index]!;
      }
    }
  }
  return augmented.map((row) => row[variableCount]!);
}

function groupAngleSnapshot(
  groups: readonly NormalizedGroup[],
  angles: ReadonlyMap<string, number>,
): Record<string, number> {
  return Object.fromEntries(groups.map((group) => [group.id, angles.get(group.id)!]));
}

function unresolvedBranchCertification(
  samples: readonly RigidFoldPathSample[],
  reason: string,
  pendingEndAngle?: number,
): NonNullable<RigidFoldPathResult['branchCertification']> {
  const intervals = samples.slice(1).map((sample, index) => ({
    startAngle: samples[index]!.driveAngle,
    endAngle: sample.driveAngle,
    status: 'unresolved' as const,
    reason,
  }));
  const lastSample = samples.at(-1);
  if (
    pendingEndAngle !== undefined
    && lastSample
    && pendingEndAngle !== lastSample.driveAngle
  ) {
    intervals.push({
      startAngle: lastSample.driveAngle,
      endAngle: pendingEndAngle,
      status: 'unresolved',
      reason,
    });
  }
  return { status: 'unresolved', reason, intervals };
}

function certifySampledBranch(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  driverGroupId: string,
  samples: readonly RigidFoldPathSample[],
): NonNullable<RigidFoldPathResult['branchCertification']> {
  const dependentGroups = groups.filter((group) => group.id !== driverGroupId);
  const segmentBoxes: Map<string, ReturnType<typeof interval>>[] = [];
  const intervals: NonNullable<RigidFoldPathResult['branchCertification']>['intervals'] = [];
  let allUnique = true;
  let unresolvedReason = '';

  const certifySegment = (
    start: RigidFoldPathSample,
    end: RigidFoldPathSample,
  ) => {
    const dependentAngleBoxes = new Map<string, ReturnType<typeof interval>>();
    for (const group of dependentGroups) {
      const startAngle = start.groupAngles[group.id];
      const endAngle = end.groupAngles[group.id];
      const width = Math.abs(endAngle - startAngle);
      const padding = Math.max(1e-6, width * 0.25);
      dependentAngleBoxes.set(group.id, interval(
        Math.min(startAngle, endAngle) - padding,
        Math.max(startAngle, endAngle) + padding,
      ));
    }
    const result = certifyIntervalFoldBranch({
      model,
      fold: end.fold,
      groups,
      driverGroupId,
      driverAngle: interval(
        Math.min(start.driveAngle, end.driveAngle),
        Math.max(start.driveAngle, end.driveAngle),
      ),
      dependentAngleBoxes,
    });
    return { result, dependentAngleBoxes };
  };

  if (samples.length === 1) {
    const sample = samples[0]!;
    const dependentAngleBoxes = new Map<string, ReturnType<typeof interval>>();
    for (const group of dependentGroups) {
      const angle = sample.groupAngles[group.id];
      dependentAngleBoxes.set(group.id, interval(angle - 1e-5, angle + 1e-5));
    }
    try {
      const result = certifyIntervalFoldBranch({
        model,
        fold: sample.fold,
        groups,
        driverGroupId,
        driverAngle: interval(sample.driveAngle),
        dependentAngleBoxes,
      });
      return {
        status: result.status,
        reason: result.reason,
        systemDiagnostics: summarizeConstraintDiagnostics(result),
        intervals: [],
      };
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      return {
        status: 'unresolved',
        reason: `Interval fold evaluator could not bound the candidate pose: ${reason}`,
        intervals: [],
      };
    }
  }

  for (let index = 1; index < samples.length; index++) {
    const start = samples[index - 1]!;
    const end = samples[index]!;
    try {
      const { result, dependentAngleBoxes } = certifySegment(start, end);
      segmentBoxes.push(dependentAngleBoxes);
      intervals.push({
        startAngle: start.driveAngle,
        endAngle: end.driveAngle,
        status: result.status,
        reason: result.reason,
        systemDiagnostics: summarizeConstraintDiagnostics(result),
      });
      if (result.status !== 'certified-unique') {
        allUnique = false;
        unresolvedReason ||= result.reason;
      }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      segmentBoxes.push(new Map());
      intervals.push({
        startAngle: start.driveAngle,
        endAngle: end.driveAngle,
        status: 'unresolved',
        reason: `Interval fold evaluator could not bound this segment: ${reason}`,
      });
      allUnique = false;
      unresolvedReason ||= reason;
    }
  }

  if (allUnique) {
    for (let index = 1; index < segmentBoxes.length; index++) {
      const previous = segmentBoxes[index - 1]!;
      const next = segmentBoxes[index]!;
      const overlap = new Map<string, ReturnType<typeof interval>>();
      let boxesOverlap = true;
      for (const group of dependentGroups) {
        const a = previous.get(group.id);
        const b = next.get(group.id);
        if (!a || !b) {
          boxesOverlap = false;
          break;
        }
        const lower = Math.max(a.lower, b.lower);
        const upper = Math.min(a.upper, b.upper);
        if (lower > upper) {
          boxesOverlap = false;
          break;
        }
        overlap.set(group.id, interval(lower, upper));
      }
      if (!boxesOverlap) {
        allUnique = false;
        unresolvedReason = 'Adjacent certified angle boxes do not overlap, so their branch identity is not established.';
        break;
      }
      const boundary = samples[index]!;
      try {
        const link = certifyIntervalFoldBranch({
          model,
          fold: boundary.fold,
          groups,
          driverGroupId,
          driverAngle: interval(boundary.driveAngle),
          dependentAngleBoxes: overlap,
        });
        if (link.status !== 'certified-unique') {
          allUnique = false;
          unresolvedReason = `Adjacent interval branches could not be linked: ${link.reason}`;
          break;
        }
      } catch (error) {
        allUnique = false;
        const reason = error instanceof Error ? error.message : String(error);
        unresolvedReason = `Adjacent interval branches could not be linked: ${reason}`;
        break;
      }
    }
  }

  return {
    status: allUnique ? 'certified-unique' : 'unresolved',
    reason: allUnique
      ? 'Every drive interval has a unique certified closure root, and adjacent boxes share a certified boundary root.'
      : unresolvedReason || 'At least one drive interval remains unresolved.',
    intervals,
  };
}

function summarizeConstraintDiagnostics(
  result: ReturnType<typeof certifyIntervalFoldBranch>,
): FoldConstraintDiagnosticsSummary {
  return {
    unknownCount: result.diagnostics.unknownCount,
    constraintCount: result.diagnostics.constraintCount,
    effectiveConstraintCount: result.diagnostics.canonicalConstraintCount,
    structuralIdentityCount: result.diagnostics.structuralIdentityIndices.length,
    structurallyProvedConstraintCount: result.diagnostics.constraintAssessments
      .filter((assessment) => assessment.disposition === 'structurally-proved').length,
    cycleDerivedConstraintCount: result.diagnostics.constraintAssessments
      .filter((assessment) => assessment.disposition === 'cycle-derived').length,
    unverifiedConstraintCount: result.diagnostics.constraintAssessments
      .filter((assessment) => assessment.disposition === 'unverified').length,
    numericalRank: result.diagnostics.numericalRank,
    rankThreshold: result.diagnostics.rankThreshold,
    selectedConstraintIndices: result.diagnostics.selectedConstraintIndices,
    omittedConstraintCount: result.diagnostics.canonicalOmittedConstraintIndices.length,
    potentiallyDependentConstraintIndices:
      result.diagnostics.potentiallyDependentConstraintIndices,
    fundamentalCycleCount: result.diagnostics.fundamentalCycleCount,
    cycleConstraintCount: result.diagnostics.cycleConstraintCount,
    cycleNumericalRank: result.diagnostics.cycleNumericalRank,
    cycleOmittedConstraintCount: result.diagnostics.cycleOmittedConstraintIndices.length,
    canonicalConstraintCount: result.diagnostics.canonicalConstraintCount,
    canonicalNumericalRank: result.diagnostics.canonicalNumericalRank,
    canonicalSelectedConstraintIndices: result.diagnostics.canonicalSelectedConstraintIndices,
    canonicalOmittedConstraintCount: result.diagnostics.canonicalOmittedConstraintIndices.length,
    selectedSubsystemStatus: result.selectedSubsystemStatus,
    remainingConstraintStatus: result.remainingConstraintStatus,
  };
}

function articulatedRadiusBound(model: OrigamiModel): number {
  let sumFaceDiameters = 0;
  for (const face of model.faces.values()) {
    const vertices = face.vertexIds
      .map((vertexId) => model.getVertex(vertexId))
      .filter((vertex) => vertex !== undefined);
    let diameter = 0;
    for (let i = 0; i < vertices.length; i++) {
      for (let j = i + 1; j < vertices.length; j++) {
        diameter = Math.max(
          diameter,
          Math.hypot(vertices[i]!.x - vertices[j]!.x, vertices[i]!.y - vertices[j]!.y),
        );
      }
    }
    sumFaceDiameters += diameter;
  }
  return sumFaceDiameters;
}

function intervalAngularVariation(
  groups: readonly NormalizedGroup[],
  start: RigidFoldPathSample,
  midpoint: RigidFoldPathSample,
  end: RigidFoldPathSample,
): number {
  return groups.reduce((sum, group) => {
    const groupDelta = Math.max(
      Math.abs(midpoint.groupAngles[group.id]! - start.groupAngles[group.id]!),
      Math.abs(end.groupAngles[group.id]! - midpoint.groupAngles[group.id]!),
    );
    return sum + group.ratios.reduce(
      (creaseSum, ratio) => creaseSum + Math.abs(ratio) * groupDelta,
      0,
    );
  }, 0);
}

function solveAtDriveAngle(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  driverGroupId: string,
  driveAngle: number,
  initialAngles: ReadonlyMap<string, number>,
  maxIterations: number,
  lengthScale: number,
  stopAtCollision: boolean,
):
  | { sample: RigidFoldPathSample; reason: 'solved' | 'underdetermined' }
  | { sample: RigidFoldPathSample; reason: 'collision-blocked' }
  | { sample?: never; reason: 'blocked' | 'collision-blocked' | 'underdetermined' } {
  const angles = new Map(initialAngles);
  angles.set(driverGroupId, driveAngle);
  const variableIds = groups
    .map((group) => group.id)
    .filter((groupId) => groupId !== driverGroupId);
  let current = evaluate(model, groups, angles, lengthScale, stopAtCollision);
  if (current.residuals.length === 0) return { reason: 'underdetermined' };

  let cost = squaredNorm(current.residuals);
  let damping = 1e-3;
  let iterations = 0;
  let collisionPreventedStep = false;
  let jacobian: number[][] = [];
  for (; iterations <= maxIterations; iterations++) {
    if (current.closure.status === 'measured-constraints-satisfied') {
      jacobian = variableIds.length > 0
        ? jacobianAt(model, groups, angles, variableIds, lengthScale, current.residuals)
        : [];
      const singularity = variableIds.length > 0
        ? jacobianSingularityReport(jacobian)
        : null;
      const sampleEvaluation = current.collisions
        ? current
        : evaluate(model, groups, angles, lengthScale, true);
      if (!sampleEvaluation.collisions) {
        throw new Error('Fold path sample evaluation requires collision diagnostics.');
      }
      const sample: RigidFoldPathSample = {
        driveAngle,
        groupAngles: groupAngleSnapshot(groups, angles),
        fold: sampleEvaluation.fold,
        closure: sampleEvaluation.closure,
        collisions: sampleEvaluation.collisions,
        residualNorm: Math.sqrt(cost),
        iterations,
        jacobian: singularity,
      };
      if (stopAtCollision && current.collisions?.hasCollision === true) {
        return { reason: 'collision-blocked', sample };
      }
      return singularity && singularity.rank < singularity.cols
        ? { reason: 'underdetermined', sample }
        : { reason: 'solved', sample };
    }
    if (iterations === maxIterations || variableIds.length === 0) break;
    jacobian = jacobianAt(model, groups, angles, variableIds, lengthScale, current.residuals);
    const step = dampedLeastSquaresStep(jacobian, current.residuals, damping);
    if (!step || !step.every(Number.isFinite)) break;
    let accepted = false;
    for (let scale = 1; scale >= 1 / 64; scale /= 2) {
      const candidateAngles = new Map(angles);
      variableIds.forEach((groupId, index) => {
        candidateAngles.set(
          groupId,
          Math.max(-Math.PI, Math.min(Math.PI, (angles.get(groupId) ?? 0) + step[index]! * scale)),
        );
      });
      const candidate = evaluate(model, groups, candidateAngles, lengthScale, stopAtCollision);
      if (stopAtCollision && candidate.collisions?.hasCollision) {
        collisionPreventedStep = true;
        continue;
      }
      const candidateCost = squaredNorm(candidate.residuals);
      if (Number.isFinite(candidateCost) && candidateCost < cost) {
        angles.clear();
        for (const [groupId, angle] of candidateAngles) angles.set(groupId, angle);
        current = candidate;
        cost = candidateCost;
        damping = Math.max(1e-9, damping / 3);
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      damping *= 10;
      if (damping > 1e10) break;
    }
  }
  return {
    reason: current.residuals.length === 0
      ? 'underdetermined'
      : collisionPreventedStep ? 'collision-blocked' : 'blocked',
  };
}

function screenPathIntervals(
  model: OrigamiModel,
  groups: readonly NormalizedGroup[],
  driverGroupId: string,
  samples: readonly RigidFoldPathSample[],
  maxIterations: number,
  lengthScale: number,
): FoldPathSweepDiagnostics {
  const unresolvedIntervals: FoldPathSweepDiagnostics['unresolvedIntervals'] = [];
  const collisionIntervals: FoldPathSweepDiagnostics['collisionIntervals'] = [];
  const possibleCollisionIntervals: FoldPathSweepDiagnostics['possibleCollisionIntervals'] = [];
  const radiusBound = articulatedRadiusBound(model);
  let midpointChecks = 0;
  let separatedPanelPairCount = 0;
  let maxVertexDisplacementBound = groups.length > 1 ? Infinity : 0;
  for (let index = 1; index < samples.length; index++) {
    const start = samples[index - 1]!;
    const end = samples[index]!;
    const midpointAngle = (start.driveAngle + end.driveAngle) / 2;
    const midpointSeed = new Map<string, number>();
    for (const group of groups) {
      midpointSeed.set(
        group.id,
        (start.groupAngles[group.id]! + end.groupAngles[group.id]!) / 2,
      );
    }
    const result = solveAtDriveAngle(
      model,
      groups,
      driverGroupId,
      midpointAngle,
      midpointSeed,
      maxIterations,
      lengthScale,
      false,
    );
    midpointChecks++;
    if (!result.sample || result.reason !== 'solved') {
      unresolvedIntervals.push({ startAngle: start.driveAngle, endAngle: end.driveAngle });
      continue;
    }
    if (result.sample.collisions.hasCollision) {
      collisionIntervals.push({ startAngle: start.driveAngle, endAngle: end.driveAngle });
      continue;
    }
    if (groups.length > 1) {
      possibleCollisionIntervals.push({ startAngle: start.driveAngle, endAngle: end.driveAngle });
      continue;
    }
    const displacementBound = radiusBound * intervalAngularVariation(
      groups,
      start,
      result.sample,
      end,
    );
    maxVertexDisplacementBound = Math.max(maxVertexDisplacementBound, displacementBound);
    const sweep = screenZeroThicknessSweptPanels(
      model,
      result.sample.fold,
      displacementBound,
    );
    separatedPanelPairCount += sweep.separatedPairCount;
    if (sweep.possiblePairs.length > 0) {
      possibleCollisionIntervals.push({ startAngle: start.driveAngle, endAngle: end.driveAngle });
    }
  }
  return {
    method: groups.length === 1
      ? 'prescribed-angle-displacement-bounded-aabb'
      : 'dependent-angle-midpoint-only',
    status: collisionIntervals.length > 0
      ? 'collision-detected'
      : unresolvedIntervals.length > 0
        || possibleCollisionIntervals.length > 0
        || groups.length > 1
        ? 'inconclusive'
        : 'swept-clear',
    scope: groups.length === 1
      ? 'prescribed-group-angle-path'
      : 'dependent-angle-interpolation',
    dependentAngleBounds: groups.length === 1
      ? 'prescribed-path'
      : 'unverified-between-samples',
    intervalCount: Math.max(0, samples.length - 1),
    midpointChecks,
    unresolvedIntervals,
    collisionIntervals,
    possibleCollisionIntervals,
    separatedPanelPairCount,
    maxVertexDisplacementBound,
    unverifiedDependentIntervals: groups.length > 1 ? Math.max(0, samples.length - 1) : 0,
  };
}

/** Follows a locally constrained crease-angle branch while fixing one drive group. */
export function traceRigidFoldPath(
  model: OrigamiModel,
  options: RigidFoldPathOptions,
): RigidFoldPathResult {
  const groups = normalizeGroups(model, options.groups);
  if (!groups.some((group) => group.id === options.driverGroupId)) {
    throw new Error(`Unknown fold-angle driver group "${options.driverGroupId}".`);
  }
  if (options.driveAngles.length === 0 || options.driveAngles.some((angle) => !Number.isFinite(angle))) {
    throw new Error('Rigid fold path requires at least one finite drive angle.');
  }
  const maxStepRad = options.maxStepRad ?? 0.15;
  const minStepRad = options.minStepRad ?? maxStepRad / 128;
  const maxIterations = options.maxIterations ?? 40;
  const stopAtCollision = options.stopAtCollision ?? false;
  if (
    !Number.isFinite(maxStepRad)
    || maxStepRad <= 0
    || !Number.isFinite(minStepRad)
    || minStepRad <= 0
    || minStepRad > maxStepRad
    || !Number.isInteger(maxIterations)
    || maxIterations < 1
  ) {
    throw new Error('Rigid fold path step sizes and iteration limit must be finite and positive.');
  }
  const lengthScale = characteristicLength(model);
  const angles = new Map<string, number>();
  for (const group of groups) {
    const supplied = options.initialGroupAngles?.get(group.id);
    const implied = group.creaseIds.map((creaseId, index) => {
      const ratio = group.ratios[index]!;
      return model.getCrease(creaseId)!.foldAngle / ratio;
    });
    const initial = supplied ?? implied.reduce((sum, value) => sum + value, 0) / implied.length;
    if (!Number.isFinite(initial)) throw new Error(`Fold-angle group "${group.id}" needs a finite initial angle.`);
    angles.set(group.id, initial);
  }
  const initialDriveAngle = options.initialDriveAngle
    ?? angles.get(options.driverGroupId)!;
  if (!Number.isFinite(initialDriveAngle)) throw new Error('Initial drive angle must be finite.');
  angles.set(options.driverGroupId, initialDriveAngle);

  const initial = solveAtDriveAngle(
    model,
    groups,
    options.driverGroupId,
    initialDriveAngle,
    angles,
    maxIterations,
    lengthScale,
    stopAtCollision,
  );
  if (initial.reason === 'collision-blocked') {
    const samples = initial.sample ? [initial.sample] : [];
    return {
      status: 'collision-blocked',
      message: '初始闭合姿态触发碰撞警告；该检测为近似方法，不代表连续路径碰撞证明。',
      samples,
      continuationSteps: 0,
      branchCertification: initial.sample
        ? certifySampledBranch(model, groups, options.driverGroupId, samples)
        : unresolvedBranchCertification([], 'No numerical closure candidate is available for interval evaluation.'),
    };
  }
  if (initial.reason === 'underdetermined' && initial.sample) {
    return {
      status: 'underdetermined',
      message: '初始闭合姿态无法唯一确定从属折痕组运动（Jacobian 秩不足）。',
      samples: [initial.sample],
      continuationSteps: 0,
      branchCertification: certifySampledBranch(
        model,
        groups,
        options.driverGroupId,
        [initial.sample],
      ),
    };
  }
  if (!initial.sample) {
    return {
      status: initial.reason,
      message: initial.reason === 'underdetermined'
        ? '没有可用于确定折叠路径的闭环残差。'
        : '初始姿态未满足已测量的闭环约束。',
      samples: [],
      continuationSteps: 0,
      branchCertification: unresolvedBranchCertification(
        [],
        'The numerical solver did not find a candidate; this is not an interval proof of emptiness.',
      ),
    };
  }

  const samples = [initial.sample];
  let currentDriveAngle = initialDriveAngle;
  let currentAngles = new Map(Object.entries(initial.sample.groupAngles));
  for (const targetAngle of options.driveAngles) {
    let step = Math.sign(targetAngle - currentDriveAngle)
      * Math.min(maxStepRad, Math.abs(targetAngle - currentDriveAngle));
    while (Math.abs(targetAngle - currentDriveAngle) > minStepRad * 0.5) {
      const attemptedAngle = Math.abs(targetAngle - currentDriveAngle) <= Math.abs(step)
        ? targetAngle
        : currentDriveAngle + step;
      const predictorAngles = predictDependentAngles(
        model,
        groups,
        options.driverGroupId,
        currentDriveAngle,
        currentAngles,
        attemptedAngle - currentDriveAngle,
        lengthScale,
      );
      const attempt = solveAtDriveAngle(
        model,
        groups,
        options.driverGroupId,
        attemptedAngle,
        predictorAngles,
        maxIterations,
        lengthScale,
        stopAtCollision,
      );
      if (attempt.sample) {
        if (attempt.reason === 'collision-blocked') {
          const pathSamples = [...samples, attempt.sample];
          return {
            status: 'collision-blocked',
            message: `驱动角约 ${attemptedAngle.toFixed(6)} rad 时触发碰撞警告；该检测为近似方法，不代表连续路径碰撞证明。`,
            samples: pathSamples,
            continuationSteps: samples.length - 1,
            branchCertification: certifySampledBranch(
              model,
              groups,
              options.driverGroupId,
              pathSamples,
            ),
          };
        }
        if (attempt.reason === 'underdetermined') {
          const pathSamples = [...samples, attempt.sample];
          return {
            status: 'underdetermined',
            message: `驱动角约 ${attemptedAngle.toFixed(6)} rad 时从属折痕组运动无法唯一确定（Jacobian 秩不足）。`,
            samples: pathSamples,
            continuationSteps: samples.length - 1,
            branchCertification: certifySampledBranch(
              model,
              groups,
              options.driverGroupId,
              pathSamples,
            ),
          };
        }
        samples.push(attempt.sample);
        currentDriveAngle = attemptedAngle;
        currentAngles = new Map(Object.entries(attempt.sample.groupAngles));
        const remaining = Math.abs(targetAngle - currentDriveAngle);
        step = Math.sign(targetAngle - currentDriveAngle)
          * Math.min(maxStepRad, Math.max(Math.abs(step), minStepRad) * 1.5, remaining);
      } else {
        step /= 2;
        if (Math.abs(step) < minStepRad) {
          const branchCertification = certifySampledBranch(
            model,
            groups,
            options.driverGroupId,
            samples,
          );
          branchCertification.status = 'unresolved';
          branchCertification.reason = attempt.reason === 'underdetermined'
            ? 'Numerical rank loss stopped the corrector; the attempted endpoint remains interval-unresolved.'
            : 'The numerical corrector failed; interval certification could not establish the attempted endpoint.';
          branchCertification.intervals.push({
            startAngle: samples.at(-1)?.driveAngle ?? currentDriveAngle,
            endAngle: attemptedAngle,
            status: 'unresolved',
            reason: branchCertification.reason,
          });
          return {
            status: attempt.reason,
            message: attempt.reason === 'underdetermined'
              ? `驱动角约 ${attemptedAngle.toFixed(6)} rad 时闭环约束变为欠定。`
              : attempt.reason === 'collision-blocked'
                ? `驱动角约 ${attemptedAngle.toFixed(6)} rad 时碰撞警告阻止了路径继续。`
                : `驱动角约 ${attemptedAngle.toFixed(6)} rad 时未找到闭合姿态。`,
            samples,
            continuationSteps: samples.length - 1,
            branchCertification,
          };
        }
      }
    }
  }
  const sweepDiagnostics = screenPathIntervals(
    model,
    groups,
    options.driverGroupId,
    samples,
    maxIterations,
    lengthScale,
  );
  const midpointCollisionBlocks = stopAtCollision
    && sweepDiagnostics.status === 'collision-detected';
  const branchCertification = certifySampledBranch(
    model,
    groups,
    options.driverGroupId,
    samples,
  );
  return {
    status: midpointCollisionBlocks ? 'collision-blocked' : 'completed',
    message: midpointCollisionBlocks
      ? `区间中点发现实际面片相交；该路径被标记为碰撞阻断。`
      : `已跟踪 ${samples.length} 个闭合采样姿态，共 ${samples.length - 1} 个延拓步；`
        + `另对 ${sweepDiagnostics.midpointChecks} 个中点求解，并对单组预设角路径执行位移上界扫掠筛查；`
        + (branchCertification.status === 'certified-unique'
          ? '从属折角闭环分支已通过区间认证。'
          : `从属折角闭环分支仍未获完整区间认证：${branchCertification.reason}`),
    samples,
    continuationSteps: samples.length - 1,
    sweepDiagnostics,
    branchCertification,
  };
}
