import type { FoldResult } from './foldTo3D';
import type { OrigamiModel } from './OrigamiModel';
import type { PointAssemblyClosureInspection } from './pointAssemblyClosure';
import {
  inspectConvexPanelShell,
  type ConvexPanelShellInspection,
} from './convexShell';
import {
  detectInterUnitZeroThicknessCollisions,
  screenInterUnitSweptPanels,
  type InterUnitZeroThicknessReport,
} from './interference';
import type { UnitConnection } from './connectionTable';
import {
  applyPose,
  dist,
  isFinitePose,
  add,
  applyMat3,
  sub,
  mulMat3,
  transposeMat3,
  type JacobianSingularityReport,
  type RigidPose,
  type Vec3,
} from './se3';
import { kabschAlign } from './reschUnitKinematics';
import type { ReschUnitCount } from '../parametric/TopologyPreset';

export interface ContinuousPointSeedSample {
  driveAngle: number;
  fold: FoldResult;
  pointAssembly: PointAssemblyClosureInspection | null;
  unitPoses?: readonly RigidPose[] | null;
  jacobian: JacobianSingularityReport | null;
}

export interface AssemblyCenterSweepEvidence {
  status: 'certified-clear' | 'possible-overlap' | 'collision-detected' | 'not-certified';
  method: 'common-rigid-frame-swept-unit-aabb';
  unitCenterCount: number;
  separatedUnitPairCount: number;
  possibleUnitPairs: Array<{ unitA: number; unitB: number; lowerBound: number }>;
  maxUnitCenterDrift: number;
  sampledCollidingUnitPairs: Array<[number, number]>;
  maxQContactGap: number;
  staticSampleCount: number;
  commonRigidMotionResidual: number;
  sweptUnitPairIntervalCount: number;
  sweptSeparatedUnitPairIntervalCount: number;
  sweptPossibleUnitPairIntervals: Array<{
    unitA: number;
    unitB: number;
    startDriveAngle: number;
    endDriveAngle: number;
  }>;
}

export interface ContinuousPointSeedEvidence {
  status: 'certified' | 'sampled-regular' | 'not-certified';
  message: string;
  proofScope?: 'single-rigid-q-face-point-assembly';
  pointContactContinuity?: 'rigid-q-face-invariant' | 'sampled-only';
  maxTemplateFitResidual?: number;
  maxSolidAngleResidual?: number;
  roundoffTolerance?: number;
  worstJacobianConditionNumber?: number;
  pathSampleCount?: number;
  maxDriveAngleStepRad?: number;
  assemblySweep?: AssemblyCenterSweepEvidence;
  convexity?: {
    status: 'convex-at-samples' | 'non-convex-sample' | 'not-certified';
    checkedSampleCount: number;
    lastSampledConvexDriveAngle: number | null;
    firstSampledNonConvexDriveAngle: number | null;
    maxOutwardViolation: number;
    tolerance: number;
  };
  polyhedronTarget?: {
    status: 'not-applicable' | 'reached-at-sample' | 'not-reached' | 'not-certified';
    targetFaceSolidAngle: number | null;
    closestSampleDriveAngle: number | null;
    closestMaxFaceResidual: number;
    firstTargetSampleDriveAngle: number | null;
    bracketBeforeTargetDriveAngle: number | null;
    bracketAfterTargetDriveAngle: number | null;
  };
}

function vectorDistance(a: readonly number[], b: readonly number[]): number {
  return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

function qSideLength(points: readonly (readonly number[])[]): number {
  return points.reduce((sum, point, index) =>
    sum + vectorDistance(point, points[(index + 1) % points.length]!), 0) / points.length;
}

function hasNonCollinearTriple(points: readonly (readonly number[])[], threshold: number): boolean {
  for (let a = 0; a < points.length - 2; a++) {
    for (let b = a + 1; b < points.length - 1; b++) {
      for (let c = b + 1; c < points.length; c++) {
        const ab = [
          points[b]![0]! - points[a]![0]!,
          points[b]![1]! - points[a]![1]!,
          points[b]![2]! - points[a]![2]!,
        ];
        const ac = [
          points[c]![0]! - points[a]![0]!,
          points[c]![1]! - points[a]![1]!,
          points[c]![2]! - points[a]![2]!,
        ];
        const area2 = Math.hypot(
          ab[1]! * ac[2]! - ab[2]! * ac[1]!,
          ab[2]! * ac[0]! - ab[0]! * ac[2]!,
          ab[0]! * ac[1]! - ab[1]! * ac[0]!,
        );
        if (area2 > threshold) return true;
      }
    }
  }
  return false;
}

function sameQPointOrders(a: readonly number[][], b: readonly number[][]): boolean {
  return a.length === b.length
    && a.every((order, faceIndex) =>
      order.length === b[faceIndex]?.length
      && order.every((qIndex, vertexIndex) => qIndex === b[faceIndex]?.[vertexIndex]));
}

function notCertified(message: string): ContinuousPointSeedEvidence {
  return { status: 'not-certified', message };
}

function assessConvexitySamples(
  samples: readonly ContinuousPointSeedSample[],
  unitCount: ReschUnitCount,
): NonNullable<ContinuousPointSeedEvidence['convexity']> {
  let checkedSampleCount = 0;
  let lastSampledConvexDriveAngle: number | null = null;
  let firstSampledNonConvexDriveAngle: number | null = null;
  let maxOutwardViolation = 0;
  let tolerance = 0;
  for (const sample of samples) {
    const poses = sample.unitPoses;
    if (!poses || poses.length !== unitCount) {
      return {
        status: 'not-certified',
        checkedSampleCount,
        lastSampledConvexDriveAngle,
        firstSampledNonConvexDriveAngle,
        maxOutwardViolation: Infinity,
        tolerance,
      };
    }
    const inspection: ConvexPanelShellInspection = inspectConvexPanelShell(sample.fold, poses);
    if (inspection.status === 'not-certified') {
      return {
        status: 'not-certified',
        checkedSampleCount,
        lastSampledConvexDriveAngle,
        firstSampledNonConvexDriveAngle,
        maxOutwardViolation: Math.max(maxOutwardViolation, inspection.maxOutwardViolation),
        tolerance: Math.max(tolerance, inspection.tolerance),
      };
    }
    checkedSampleCount++;
    maxOutwardViolation = Math.max(maxOutwardViolation, inspection.maxOutwardViolation);
    tolerance = Math.max(tolerance, inspection.tolerance);
    if (inspection.status === 'non-convex') {
      firstSampledNonConvexDriveAngle ??= sample.driveAngle;
    } else if (firstSampledNonConvexDriveAngle === null) {
      lastSampledConvexDriveAngle = sample.driveAngle;
    }
  }
  return {
    status: firstSampledNonConvexDriveAngle === null
      ? 'convex-at-samples'
      : 'non-convex-sample',
    checkedSampleCount,
    lastSampledConvexDriveAngle,
    firstSampledNonConvexDriveAngle,
    maxOutwardViolation,
    tolerance,
  };
}

function sphericalTriangleSolidAngle(a: Vec3, b: Vec3, c: Vec3): number {
  const norm = (point: Vec3) => Math.hypot(...point);
  const na = norm(a);
  const nb = norm(b);
  const nc = norm(c);
  if (Math.min(na, nb, nc) <= Number.EPSILON) return NaN;
  const ua: Vec3 = [a[0] / na, a[1] / na, a[2] / na];
  const ub: Vec3 = [b[0] / nb, b[1] / nb, b[2] / nb];
  const uc: Vec3 = [c[0] / nc, c[1] / nc, c[2] / nc];
  const determinant =
    ua[0] * (ub[1] * uc[2] - ub[2] * uc[1])
    - ua[1] * (ub[0] * uc[2] - ub[2] * uc[0])
    + ua[2] * (ub[0] * uc[1] - ub[1] * uc[0]);
  const denominator = 1
    + ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]
    + ub[0] * uc[0] + ub[1] * uc[1] + ub[2] * uc[2]
    + uc[0] * ua[0] + uc[1] * ua[1] + uc[2] * ua[2];
  return 2 * Math.atan2(determinant, denominator);
}

function measureSampleFaceSolidAngles(
  sample: ContinuousPointSeedSample,
  qPointIds: readonly string[],
): number[] | null {
  const orders = sample.pointAssembly?.faceQPointOrders;
  if (!orders || orders.length === 0) return null;
  const points: Vec3[] = [];
  for (const qId of qPointIds) {
    const point = sample.fold.vertexPositions.get(qId);
    if (!point || point.some((value) => !Number.isFinite(value))) return null;
    points.push(point);
  }
  const center: Vec3 = [0, 0, 0];
  for (const point of points) {
    center[0] += point[0] / points.length;
    center[1] += point[1] / points.length;
    center[2] += point[2] / points.length;
  }
  return orders.map((order) => {
    if (order.length < 3 || order.some((index) => !Number.isInteger(index) || index < 0 || index >= points.length)) {
      return NaN;
    }
    const vectors = order.map((index) => {
      const point = points[index]!;
      return [point[0] - center[0], point[1] - center[1], point[2] - center[2]] as Vec3;
    });
    let angle = 0;
    for (let index = 1; index < vectors.length - 1; index++) {
      angle += sphericalTriangleSolidAngle(vectors[0]!, vectors[index]!, vectors[index + 1]!);
    }
    return Math.abs(angle);
  });
}

function assessPolyhedronTarget(
  samples: readonly ContinuousPointSeedSample[],
  qPointIds: readonly string[],
  unitCount: ReschUnitCount,
): NonNullable<ContinuousPointSeedEvidence['polyhedronTarget']> {
  if (unitCount === 2) {
    return {
      status: 'not-applicable',
      targetFaceSolidAngle: null,
      closestSampleDriveAngle: null,
      closestMaxFaceResidual: Infinity,
      firstTargetSampleDriveAngle: null,
      bracketBeforeTargetDriveAngle: null,
      bracketAfterTargetDriveAngle: null,
    };
  }
  const targetFaceSolidAngle = 4 * Math.PI / unitCount;
  const tolerance = 1e-6;
  let closestSampleDriveAngle: number | null = null;
  let closestMaxFaceResidual = Infinity;
  let firstTargetSampleDriveAngle: number | null = null;
  let bracketBeforeTargetDriveAngle: number | null = null;
  let bracketAfterTargetDriveAngle: number | null = null;
  let previousDriveAngle: number | null = null;
  for (const sample of samples) {
    const angles = measureSampleFaceSolidAngles(sample, qPointIds);
    if (!angles || angles.length !== unitCount || angles.some((angle) => !Number.isFinite(angle))) {
      return {
        status: 'not-certified',
        targetFaceSolidAngle,
        closestSampleDriveAngle,
        closestMaxFaceResidual,
        firstTargetSampleDriveAngle,
        bracketBeforeTargetDriveAngle,
        bracketAfterTargetDriveAngle,
      };
    }
    const residual = Math.max(...angles.map((angle) => Math.abs(angle - targetFaceSolidAngle)));
    if (residual < closestMaxFaceResidual) {
      closestMaxFaceResidual = residual;
      closestSampleDriveAngle = sample.driveAngle;
    }
    if (residual <= tolerance && firstTargetSampleDriveAngle === null) {
      firstTargetSampleDriveAngle = sample.driveAngle;
      bracketBeforeTargetDriveAngle = previousDriveAngle;
      bracketAfterTargetDriveAngle = sample.driveAngle;
    }
    previousDriveAngle = sample.driveAngle;
  }
  return {
    status: firstTargetSampleDriveAngle === null ? 'not-reached' : 'reached-at-sample',
    targetFaceSolidAngle,
    closestSampleDriveAngle,
    closestMaxFaceResidual,
    firstTargetSampleDriveAngle,
    bracketBeforeTargetDriveAngle,
    bracketAfterTargetDriveAngle,
  };
}

interface TemplateRelativePosePath {
  alignments: Array<{ rotation: number[]; translation: Vec3 }>;
  templatePoses: RigidPose[][];
  maxResidual: number;
}

function templateRelativePosePath(
  samples: readonly ContinuousPointSeedSample[],
  qPointIds: readonly string[],
): TemplateRelativePosePath | null {
  const basis: Vec3[] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const referencePoints: Vec3[] = [];
  for (const qId of qPointIds) {
    const point = samples[0]?.fold.vertexPositions.get(qId);
    if (!point) return null;
    referencePoints.push(point);
  }
  if (referencePoints.length < 3) return null;
  const alignments: TemplateRelativePosePath['alignments'] = [];
  const templatePoses: RigidPose[][] = [];
  let maxResidual = 0;
  for (const sample of samples) {
    const poses = sample.unitPoses;
    if (!poses || poses.length < 2 || poses.some((pose) => !isFinitePose(pose))) {
      return null;
    }
    const currentPoints: Vec3[] = [];
    for (const qId of qPointIds) {
      const point = sample.fold.vertexPositions.get(qId);
      if (!point) return null;
      currentPoints.push(point);
    }
    const alignment = kabschAlign(currentPoints, referencePoints);
    if (!Number.isFinite(alignment.residual)) return null;
    const inverseAlignmentRotation = transposeMat3(alignment.rotation);
    const inverseAlignmentTranslation = applyMat3(
      inverseAlignmentRotation,
      [-alignment.translation[0], -alignment.translation[1], -alignment.translation[2]],
    );
    alignments.push(alignment);
    const adjustedPoses = poses.map((pose) => {
      const poseTranslation = sub(
        pose.translation,
        applyMat3(pose.rotation, pose.center),
      );
      return {
        rotation: mulMat3(pose.rotation, inverseAlignmentRotation),
        translation: add(
          applyMat3(pose.rotation, inverseAlignmentTranslation),
          poseTranslation,
        ),
        center: [0, 0, 0] as Vec3,
      };
    });
    templatePoses.push(adjustedPoses);
    maxResidual = Math.max(maxResidual, alignment.residual);
  }
  const referenceTransforms = templatePoses[0]!;
  for (let sampleIndex = 1; sampleIndex < templatePoses.length; sampleIndex++) {
    for (let unit = 0; unit < referenceTransforms.length; unit++) {
      for (const point of basis) {
        maxResidual = Math.max(
          maxResidual,
          dist(
            applyPose(point, templatePoses[sampleIndex]![unit]!),
            applyPose(point, referenceTransforms[unit]!),
          ),
        );
      }
    }
  }
  return { alignments, templatePoses, maxResidual };
}

function assessAssemblyCenterSweep(
  model: OrigamiModel,
  qPointIds: readonly string[],
  connections: readonly UnitConnection[],
  samples: readonly ContinuousPointSeedSample[],
  unitCount: ReschUnitCount,
  analyticSingleHinge: boolean,
  vertexDisplacementBound: number | undefined,
  fitErrorBound: number,
  templateVertexContacts: readonly UnitConnection[],
): AssemblyCenterSweepEvidence {
  const firstAssembly = samples[0]?.pointAssembly;
  const referenceCenters = firstAssembly?.unitCenters;
  const emptyEvidence = (unitCenterCount: number, maxUnitCenterDrift = Infinity) => ({
    status: 'not-certified' as const,
    method: 'common-rigid-frame-swept-unit-aabb' as const,
    unitCenterCount,
    separatedUnitPairCount: 0,
    possibleUnitPairs: [],
    maxUnitCenterDrift,
    sampledCollidingUnitPairs: [] as Array<[number, number]>,
    maxQContactGap: Infinity,
    staticSampleCount: 0,
    commonRigidMotionResidual: Infinity,
    sweptUnitPairIntervalCount: 0,
    sweptSeparatedUnitPairIntervalCount: 0,
    sweptPossibleUnitPairIntervals: [],
  });
  if (!referenceCenters || referenceCenters.length !== unitCount) {
    return emptyEvidence(referenceCenters?.length ?? 0);
  }

  const maxRadii = new Array<number>(unitCount).fill(0);
  let maxUnitCenterDrift = 0;
  let maxQContactGap = 0;
  let staticSampleCount = 0;
  const collisionPairs = new Set<string>();
  for (const sample of samples) {
    const pointAssembly = sample.pointAssembly;
    const centers = pointAssembly?.unitCenters;
    const poses = sample.unitPoses;
    if (
      !pointAssembly
      || !centers
      || centers.length !== unitCount
      || !poses
      || poses.length !== unitCount
      || sample.fold.facePanels.length === 0
      || poses.some((pose) => !pose || !isFinitePose(pose))
    ) {
      return emptyEvidence(centers?.length ?? 0, Infinity);
    }

    const staticReport: InterUnitZeroThicknessReport = detectInterUnitZeroThicknessCollisions(
      model,
      sample.fold,
      poses,
      qPointIds,
      connections,
      pointAssembly.pointTolerance,
      templateVertexContacts,
    );
    staticSampleCount++;
    maxQContactGap = Math.max(maxQContactGap, staticReport.maxQContactGap);
    for (const [unitA, unitB] of staticReport.collidingUnitPairs) {
      collisionPairs.add(unitA < unitB ? `${unitA}:${unitB}` : `${unitB}:${unitA}`);
    }

    for (let unit = 0; unit < unitCount; unit++) {
      const center = centers[unit]!;
      const reference = referenceCenters[unit]!;
      if (center.some((coordinate) => !Number.isFinite(coordinate))) {
        return emptyEvidence(centers.length, Infinity);
      }
      maxUnitCenterDrift = Math.max(maxUnitCenterDrift, dist(center, reference));
      for (const panel of sample.fold.facePanels) {
        for (const vertex of panel.midPlaneVerts) {
          maxRadii[unit] = Math.max(
            maxRadii[unit]!,
            dist(applyPose(vertex, poses[unit]!), center),
          );
        }
      }
    }
  }

  const hasMotionBound = Number.isFinite(vertexDisplacementBound) && vertexDisplacementBound! >= 0;
  const centerTolerance = fitErrorBound + maxUnitCenterDrift;
  const sweepInflation = analyticSingleHinge && hasMotionBound
    ? 2 * vertexDisplacementBound! + centerTolerance
    : centerTolerance;
  const possibleUnitPairs: AssemblyCenterSweepEvidence['possibleUnitPairs'] = [];
  let separatedUnitPairCount = 0;
  for (let unitA = 0; unitA < unitCount; unitA++) {
    for (let unitB = unitA + 1; unitB < unitCount; unitB++) {
      const lowerBound = dist(referenceCenters[unitA]!, referenceCenters[unitB]!)
        - maxRadii[unitA]!
        - maxRadii[unitB]!
        - 2 * sweepInflation;
      if (lowerBound > 0) {
        separatedUnitPairCount++;
      } else {
        possibleUnitPairs.push({ unitA, unitB, lowerBound });
      }
    }
  }

  const sampledCollidingUnitPairs = [...collisionPairs].map((key) => {
    const [unitA, unitB] = key.split(':').map(Number);
    return [unitA!, unitB!] as [number, number];
  });
  const templatePath = analyticSingleHinge
    ? templateRelativePosePath(samples, qPointIds)
    : null;
  const commonMotionResidual = templatePath?.maxResidual ?? Infinity;
  const commonMotionTolerance = Math.max(1e-10, fitErrorBound * 100);
  const commonMotionVerified = commonMotionResidual <= commonMotionTolerance;
  let sweptUnitPairIntervalCount = 0;
  let sweptSeparatedUnitPairIntervalCount = 0;
  const sweptPossibleUnitPairIntervals: AssemblyCenterSweepEvidence['sweptPossibleUnitPairIntervals'] = [];
  if (analyticSingleHinge && hasMotionBound && commonMotionVerified) {
    for (let index = 1; index < samples.length; index++) {
      const start = samples[index - 1]!;
      const alignment = templatePath!.alignments[index - 1]!;
      const alignedFold: FoldResult = {
        ...start.fold,
        facePanels: start.fold.facePanels.map((panel) => ({
          ...panel,
          midPlaneVerts: panel.midPlaneVerts.map((point) =>
            add(applyMat3(alignment.rotation, point), alignment.translation)),
        })),
      };
      // The path solver bounds midpoint-to-end vertex motion; doubling covers
      // the full interval from its start sample in the q-face reference frame.
      const sweep = screenInterUnitSweptPanels(
        alignedFold,
        templatePath!.templatePoses[0]!,
        2 * vertexDisplacementBound! + commonMotionTolerance,
      );
      sweptUnitPairIntervalCount += unitCount * (unitCount - 1) / 2;
      sweptSeparatedUnitPairIntervalCount += sweep.separatedUnitPairCount;
      for (const [unitA, unitB] of sweep.possibleUnitPairs) {
        sweptPossibleUnitPairIntervals.push({
          unitA,
          unitB,
          startDriveAngle: start.driveAngle,
          endDriveAngle: samples[index]!.driveAngle,
        });
      }
    }
  }
  const status: AssemblyCenterSweepEvidence['status'] = sampledCollidingUnitPairs.length > 0
    ? 'collision-detected'
    : !analyticSingleHinge || !hasMotionBound || !commonMotionVerified
      ? 'not-certified'
      : sweptPossibleUnitPairIntervals.length > 0 ? 'possible-overlap' : 'certified-clear';
  return {
    status,
    method: 'common-rigid-frame-swept-unit-aabb',
    unitCenterCount: referenceCenters.length,
    separatedUnitPairCount,
    possibleUnitPairs,
    maxUnitCenterDrift,
    sampledCollidingUnitPairs,
    maxQContactGap,
    staticSampleCount,
    commonRigidMotionResidual: commonMotionResidual,
    sweptUnitPairIntervalCount,
    sweptSeparatedUnitPairIntervalCount,
    sweptPossibleUnitPairIntervals,
  };
}

export function assessPointSeedPathContinuity(
  model: OrigamiModel,
  foldGroups: readonly { creaseIds: readonly string[] }[],
  qPointIds: readonly string[],
  samples: readonly ContinuousPointSeedSample[],
  unitCount: ReschUnitCount,
  pathCompleted: boolean,
  vertexDisplacementBound?: number,
  connections: readonly UnitConnection[] = [],
  templateVertexContacts: readonly UnitConnection[] = [],
): ContinuousPointSeedEvidence {
  if (!pathCompleted || samples.length < 2) {
    return notCertified('路径未完整跟踪至少两个姿态样本。');
  }
  let maxDriveAngleStepRad = 0;
  for (let index = 1; index < samples.length; index++) {
    const step = Math.abs(samples[index]!.driveAngle - samples[index - 1]!.driveAngle);
    if (!Number.isFinite(step) || step <= 0) {
      return notCertified('路径样本的驱动角必须有限且相邻不同。');
    }
    maxDriveAngleStepRad = Math.max(maxDriveAngleStepRad, step);
  }
  if (foldGroups.length === 0 || foldGroups.some((group) => group.creaseIds.length === 0)) {
    return notCertified('路径必须包含至少一个非空折痕组。');
  }
  const activeHinges = [...model.creases.values()].filter(
    (crease) => crease.type === 'mountain' || crease.type === 'valley',
  );
  const groupedCreaseIds = foldGroups.flatMap((group) => group.creaseIds);
  if (
    new Set(groupedCreaseIds).size !== groupedCreaseIds.length
    || activeHinges.length !== groupedCreaseIds.length
    || activeHinges.some((crease) => !groupedCreaseIds.includes(crease.id))
  ) {
    return notCertified('折痕组必须恰好覆盖模型中的全部有效山/谷折痕，且不能重复。');
  }

  const singleHinge = foldGroups.length === 1 && groupedCreaseIds.length === 1
    ? model.creases.get(groupedCreaseIds[0]!)
    : undefined;
  const isAnalyticSingleHinge = activeHinges.length === 1
    && singleHinge !== undefined
    && (singleHinge.type === 'mountain' || singleHinge.type === 'valley');
  const qPointsShareRigidFace = [...model.faces.values()].some((face) =>
    qPointIds.every((qId) => face.vertexIds.includes(qId)));
  if (foldGroups.length === 1 && !isAnalyticSingleHinge) {
    return notCertified('单组多折痕路径暂不提供解析连续运动证据。');
  }
  if (isAnalyticSingleHinge) {
    const hingeFaces = [...model.faces.values()].filter(
      (face) => face.vertexIds.includes(singleHinge.v1) && face.vertexIds.includes(singleHinge.v2),
    );
    if (hingeFaces.length !== 2) {
      return notCertified('驱动折痕必须恰好连接两个刚性面片。');
    }
    if (
      qPointIds.length < 3
      || !hingeFaces.some((face) => qPointIds.every((qId) => face.vertexIds.includes(qId)))
    ) {
      return notCertified('所有 q 点必须位于同一个由驱动折痕连接的刚性面片上。');
    }
  }

  const firstPointAssembly = samples[0]?.pointAssembly;
  const referenceOrders = firstPointAssembly?.faceQPointOrders;
  if (
    !referenceOrders
    || firstPointAssembly.pointContactsClosed !== true
    || firstPointAssembly.usesPartialQPoints
  ) {
    return notCertified('首样本没有完整、通过检查的 q 点模板拟合。');
  }

  let maxTemplateFitResidual = 0;
  let maxSolidAngleResidual = 0;
  let roundoffTolerance = Infinity;
  let worstJacobianConditionNumber = 0;
  for (const sample of samples) {
    const pointAssembly = sample.pointAssembly;
    const points: Vec3[] = [];
    for (const qId of qPointIds) {
      const point = sample.fold.vertexPositions.get(qId);
      if (!point || point.some((coordinate) => !Number.isFinite(coordinate))) {
        return notCertified('样本间折叠约束、接触或固定 q 点对应关系未全部通过。');
      }
      points.push(point);
    }
    if (
      sample.fold.closureAudit?.status !== 'measured-constraints-satisfied'
      || !pointAssembly
      || pointAssembly.pointContactsClosed !== true
      || pointAssembly.usesPartialQPoints
      || !pointAssembly.faceQPointOrders
      || !sameQPointOrders(referenceOrders, pointAssembly.faceQPointOrders)
    ) {
      return notCertified('样本间折叠约束、接触或固定 q 点对应关系未全部通过。');
    }
    const faceSolidAngles = pointAssembly.faceSolidAngles;
    if (
      !faceSolidAngles
      || faceSolidAngles.length !== unitCount
      || faceSolidAngles.some((angle) => !Number.isFinite(angle) || angle <= 0)
    ) {
      return notCertified(`样本缺少 ${unitCount} 面正多面体立体角模板，无法验证球面覆盖约束。`);
    }
    const targetFaceSolidAngle = (4 * Math.PI) / unitCount;
    const solidAngleResidual = Math.max(
      Math.abs(faceSolidAngles.reduce((sum, angle) => sum + angle, 0) - 4 * Math.PI),
      ...faceSolidAngles.map((angle) => Math.abs(angle - targetFaceSolidAngle)),
    );
    if (solidAngleResidual > 1e-10) {
      return notCertified('正多面体模板的单面 Ω 或总立体角 4π 未达到数值精度门槛。');
    }
    maxSolidAngleResidual = Math.max(maxSolidAngleResidual, solidAngleResidual);
    const qSide = qSideLength(points);
    const fitResidual = pointAssembly.maxTemplateFitResidual;
    const tolerance = qSide * 1e-12;
    if (
      !Number.isFinite(qSide)
      || qSide <= 0
      || !Number.isFinite(fitResidual)
      || fitResidual! > tolerance
    ) {
      return notCertified('模板拟合误差未达到刚性面连续性证明的舍入误差门槛。');
    }
    if (!hasNonCollinearTriple(points, qSide * qSide * 1e-12)) {
      return notCertified('q 点退化或近共线，不能唯一确定连续刚体姿态。');
    }
    if (!isAnalyticSingleHinge) {
      const jacobian = sample.jacobian;
      const expectedDependentGroups = foldGroups.length - 1;
      if (
        !jacobian
        || jacobian.cols !== expectedDependentGroups
        || jacobian.rank !== expectedDependentGroups
        || jacobian.singular
        || !Number.isFinite(jacobian.conditionNumber)
      ) {
        return notCertified('多组路径至少一个样本的从属折痕雅可比未满列秩或接近奇异。');
      }
      worstJacobianConditionNumber = Math.max(
        worstJacobianConditionNumber,
        jacobian.conditionNumber,
      );
    }
    maxTemplateFitResidual = Math.max(maxTemplateFitResidual, fitResidual!);
    roundoffTolerance = Math.min(roundoffTolerance, tolerance);
  }
  const convexity = assessConvexitySamples(samples, unitCount);
  const polyhedronTarget = assessPolyhedronTarget(samples, qPointIds, unitCount);

  if (!isAnalyticSingleHinge) {
    const assemblySweep = assessAssemblyCenterSweep(
      model,
      qPointIds,
      connections,
      samples,
      unitCount,
      false,
      vertexDisplacementBound,
      maxTemplateFitResidual,
      templateVertexContacts,
    );
    return {
      status: 'sampled-regular',
      message: '所有离散样本均通过刚性闭环、固定 q 点对应、正多面体单面 Ω=4π/N 与总 Ω=4π 检查，且从属折痕雅可比满列秩；这不能证明多组内部解枝连续。若 q 点同属一个刚性面，则多单元点接触闭合在该内部解枝存在的条件下由刚体不变量保持；碰撞与边界贴合另行验证。',
      pointContactContinuity: qPointsShareRigidFace
        ? 'rigid-q-face-invariant'
        : 'sampled-only',
      maxTemplateFitResidual,
      maxSolidAngleResidual,
      roundoffTolerance,
      worstJacobianConditionNumber,
      pathSampleCount: samples.length,
      maxDriveAngleStepRad,
      assemblySweep,
      convexity,
      polyhedronTarget,
    };
  }

  const assemblySweep = assessAssemblyCenterSweep(
    model,
    qPointIds,
    connections,
    samples,
    unitCount,
    true,
    vertexDisplacementBound,
    maxTemplateFitResidual,
    templateVertexContacts,
  );
  return {
    status: 'certified',
    message: '单折痕路径中所有 q 点位于同一刚性面；其点集在全程只作刚体旋转，故一个样本上的正多面体模板拟合与固定对应关系可连续保持，点接触闭环和 Ω 覆盖由此成立。此证据仅覆盖点装配，不覆盖整边贴合、其它内部环路或碰撞。',
    proofScope: 'single-rigid-q-face-point-assembly',
    pointContactContinuity: 'rigid-q-face-invariant',
    maxTemplateFitResidual,
    maxSolidAngleResidual,
    roundoffTolerance,
    pathSampleCount: samples.length,
    maxDriveAngleStepRad,
    assemblySweep,
    convexity,
    polyhedronTarget,
  };
}
