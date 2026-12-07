import type { OrigamiModel } from './OrigamiModel';
import {
  NO_TOPOLOGICAL_INTERFERENCE,
  type TopologicalInterference,
  type TopologyAllocation,
  type VertexFaceBond,
} from './types';
import {
  asymmetricPentaSeed,
  clampStarDepth,
  DEFAULT_STAR_DEPTH,
  drivePentaDihedrals,
  foldPentagonFromTheta,
  pentaSlotEnds,
  searchStarDepth,
  type PentaTheta,
  type PentagonalSlotFrame,
} from './pentagonalReschKinematics';
import { orchestrateTopology } from '../parametric/topologyOrchestrator';
import { foldTo3D, type FoldResult, type FacePanelInfo } from './foldTo3D';
import {
  extractUnitRim,
  liftUnitRim,
  rimEdgeVertexIds,
  type LiftedUnitRim,
  type UnitRim,
} from './unitRim';
import {
  asymmetricThetaSeed,
  chiralityExpectedFreeRotation,
  clampUnitTheta,
  driveToDihedrals,
  foldUnitFromTheta,
  kabschAlign,
  measureUnitSolidAngle,
  unitTileApexDepth,
  twoUnitChiralitySeed,
  type UnitTheta,
} from './reschUnitKinematics';
import { alphaC, clampOmegaT, COMPACT_OMEGA_T } from './alphaDrive';
import {
  snapshotGreedyConnectionTable,
  buildPointContactLoopConnectionTable,
  buildPointContactNetworkConnectionTable,
  isRimSlot,
  slotPoint,
  slotEndpoints,
  inspectConnectionGraph,
  sphericalPointAssembly,
  extractAssemblyQPointIds,
  liftAssemblyQPoints,
  type ConnectionTable,
  type RimSlot,
  type UnitConnection,
} from './connectionTable';
import type { ReschUnitCount } from '../parametric/TopologyPreset';
import { closureAuditFailureMessage } from './kinematicClosure';
import { foldUnitKinematic } from './unitKinematics';
import { buildFaceTopology, facesForEdge, signedDihedralRad } from './faceTopology';
import {
  add,
  applyMat3,
  applyPose,
  axisAngleToMat,
  choleskySolve,
  cross,
  det3,
  dist,
  dot,
  hypot3,
  ensureSpreadPoses,
  identityPose,
  isFinitePose,
  mulMat3,
  normalise,
  paramsFromPose,
  poseFromParams,
  poseLoopResidual,
  radialPose,
  sanitizePose,
  sanitizePoseList,
  scale,
  jacobianSingularValues,
  jacobianSingularityReport,
  se3IdentityResidual,
  sub,
  transposeMat3,
  type JacobianSingularityReport,
  type RigidPose,
  type Vec3,
} from './se3';
import { checkRigidClosureOmega, type RigidOmegaCheck } from './patternClosure';
import type { CongruenceReport } from './geometryCongruence';
import {
  analyticPentagonVertexPose,
  analyticTriangleQs,
  bindSkeletonToField,
  icosahedralMetricMatch,
  icosahedralQSkeleton,
  verifyMotionConstraints,
  type IcosahedralMetric,
} from './icosahedralMetric';
import { analyticLiftedRim, analyticTriangleMesh } from './reschCoreGamma';
import {
  assemblyDirections,
  connectingHingeAngle,
  estimateFoldAxis,
  classifyUmbrellaFeasibility,
  extractUmbrellaSubassembly,
  icosahedronFrameField,
  sandwichTrianglePose,
  type ArrayedFoldMetrics,
  type UmbrellaVerdict,
  type AssemblyMesh,
  type EdgeFitMatch,
} from '../parametric/MultiUnitAssembler';
import { signedSolidAngleOfTriangle } from '../kinematics/SolidAngleSolver';
import { diagnoseUnit, makeDiagnosticRttModel, type UnitBaseline } from './geometryDiagnostics';
import {
  analyzeFoldCollisions,
  detectInterUnitZeroThicknessCollisions,
} from './interference';
import { liangAnalyticJacobian } from './liang2023';
import {
  createGenericSphericalPoseSeed,
  fitGenericUnitPoses,
} from './genericFoldObjective';
import {
  inspectPointAssemblyClosure,
  type PointAssemblyClosureInspection,
} from './pointAssemblyClosure';

/** Heterogeneous 20U joint LM. Unlocked after gamma-star / delta-star metric match. */
export const MIXED_20U_LM_ITERS = 16;

export const DIAG_TOL = {
  /** Absolute point / length residual in model units (side ≈ 20–40). */
  point: 1e-3,
  length: 1e-3,
  /** Direction: 1 − |dot|; ~2.6° at 1e-3. */
  direction: 1e-3,
  /** Radians. */
  angle: 1e-3,
  loop: 1e-3,
} as const;

export type SolverStatus =
  | 'converged'
  | 'point-seeded'
  | 'max-iterations'
  | 'underconstrained'
  | 'underdetermined'
  | 'overconstrained'
  | 'constraint-violation'
  | 'solver-failed'
  | 'incompatible'
  | 'no-table'
  | 'no-rim'
  | 'topological-interference'
  | 'geometry-mismatch'
  | 'ready-for-cad';

export type ClosureEvidence = 'none' | 'solid-angle-only' | 'residuals-pass' | 'closed';

/** Pattern/assembly layer status. Never equals foldability by itself. */
export type ClosureLayerStatus =
  | 'unverified'
  | 'residuals-pass'
  | 'topology-invalid'
  | 'solve-failed'
  | 'theoretically-verified';

export interface ClosureLayers {
  /** Authored/verified pairing and no non-manifold edges. Open boundary is allowed. */
  topologyClosed: boolean;
  /** Rigid and loop residuals within tolerance. Not a foldability certificate. */
  geometryClosed: boolean;
  /** True only when closureEvidence is 'closed' (all four flags). */
  kinematicLoopClosed: boolean;
  status: ClosureLayerStatus;
  note: string;
}

export interface ConnectionDiagnostic {
  id: string;
  label: string;
  kind: UnitConnection['kind'];
  source: UnitConnection['source'];
  endpointError: number;
  lengthError: number;
  directionError: number;
  vertexError: number;
  hingeGeometryStatus:
    | 'not-applicable'
    | 'missing-edge-ids'
    | 'missing-adjacent-face'
    | 'ambiguous-adjacent-faces'
    | 'non-manifold-edge'
    | 'missing-face-normal'
    | 'invalid-face-normal'
    | 'degenerate-axis'
    | 'valid';
  hingeFaceIds: [string, string] | null;
  hingeAxisError: number | null;
  currentHingeRad: number | null;
  referenceHingeRad: number | null;
  /** No target-angle field is currently authored by ConnectionTable. */
  targetHingeRad: null;
  hingeError: number | null;
  midpointGap: number;
}

export interface SquareHoleDiagnostic {
  defined: boolean;
  reason: string;
}

export interface SolverInfo {
  status: SolverStatus;
  ok: boolean;
  iterations: number;
  residualNorm: number;
  dof: number;
  residualCount: number;
  message: string;
  continuationSteps: number;
}

export interface GeometryDiagnostics {
  unit: UnitBaseline;
  table: ConnectionTable;
  connections: ConnectionDiagnostic[];
  maxEndpointError: number;
  maxLengthError: number;
  meanEndpointError: number;
  maxDirectionError: number;
  maxVertexError: number;
  maxHingeError: number | null;
  loopResidual: number;
  unitCollision: { hasCollision: boolean; creaseWarningCount: number; panelCollisionFaceCount: number };
  interUnitCollision: { pairCount: number; hasCollision: boolean };
  boundaryEdgeCount: number;
  nonManifoldEdgeCount: number;
  isWatertight: boolean;
  topologyVerified: boolean;
  rigidConstraintsSatisfied: boolean;
  loopConstraintsSatisfied: boolean;
  collisionFree: boolean;
  closureEvidence: ClosureEvidence;
  squareHole: SquareHoleDiagnostic;
  solver: SolverInfo;
  /** Deprecated alias: true only when closureEvidence is 'closed'. Never from Ω. */
  isKinematicallyClosed: boolean;
  closureLayers: ClosureLayers;
  /** SE(3) product residual max_cycles ||M_loop − I||. Independent of Ω. */
  se3LoopResidual: number;
  omegaRigid: RigidOmegaCheck;
  topologicalInterference: TopologicalInterference;
  topologyAllocation: TopologyAllocation | null;
  heterogeneousApplied: boolean;
  singularity?: JacobianSingularityReport | null;
  /** Shared rigid center-star depth broadcast to every PentagonalReschUnit. */
  starDepth?: number;
  icosahedralSeedApplied?: boolean;
  sandwichMaxResidual?: number;
  /** After γ*, κ should be 1: Q = L_gap at locked m. */
  metricKappa?: number;
  gapSide?: number;
  coreGamma?: number;
  /** Metric match for CAD. Independent of isKinematicallyClosed. */
  cadReadiness?: 'none' | 'theoretically-verified' | 'ready-for-cad';
  /** Generic q-point contact residual and rigid-body Jacobian; not a foldability proof. */
  pointAssembly?: PointAssemblyClosureInspection;
}

export interface AssemblySolveResult {
  poses: RigidPose[];
  table: ConnectionTable;
  diagnostics: GeometryDiagnostics;
  mesh: AssemblyMesh;
  creaseLines: Float32Array;
}

export interface AssemblyPoseContinuity {
  unitCount: number;
  maxOriginDisplacement: number;
  maxRotationStepRad: number;
  parityChangedUnits: number;
  qPointCorrespondencePreserved: boolean | null;
  possibleBranchJump: boolean;
}

export function measureAssemblyPoseContinuity(
  previous: readonly RigidPose[],
  current: readonly RigidPose[],
  previousQPointOrders?: readonly (readonly number[])[],
  currentQPointOrders?: readonly (readonly number[])[],
): AssemblyPoseContinuity | null {
  if (
    previous.length === 0
    || previous.length !== current.length
    || previous.some((pose) => !isFinitePose(pose))
    || current.some((pose) => !isFinitePose(pose))
  ) return null;

  let maxOriginDisplacement = 0;
  let maxRotationStepRad = 0;
  let parityChangedUnits = 0;
  let qPointCorrespondencePreserved: boolean | null = null;
  if (previousQPointOrders && currentQPointOrders) {
    qPointCorrespondencePreserved = previousQPointOrders.length === currentQPointOrders.length
      && previousQPointOrders.every((order, faceIndex) =>
        order.length === currentQPointOrders[faceIndex]?.length
        && order.every((qIndex, vertexIndex) =>
          qIndex === currentQPointOrders[faceIndex]?.[vertexIndex]));
  }
  for (let unit = 0; unit < previous.length; unit++) {
    const before = previous[unit]!;
    const after = current[unit]!;
    maxOriginDisplacement = Math.max(
      maxOriginDisplacement,
      dist(applyPose([0, 0, 0], before), applyPose([0, 0, 0], after)),
    );
    const parityBefore = Math.sign(det3(before.rotation));
    const parityAfter = Math.sign(det3(after.rotation));
    if (parityBefore !== parityAfter) {
      parityChangedUnits++;
      maxRotationStepRad = Math.PI;
      continue;
    }
    const relative = mulMat3(after.rotation, transposeMat3(before.rotation));
    const cosine = Math.max(-1, Math.min(1, (relative[0]! + relative[4]! + relative[8]! - 1) / 2));
    const sine = Math.hypot(
      relative[7]! - relative[5]!,
      relative[2]! - relative[6]!,
      relative[3]! - relative[1]!,
    ) / 2;
    maxRotationStepRad = Math.max(maxRotationStepRad, Math.atan2(sine, cosine));
  }
  return {
    unitCount: previous.length,
    maxOriginDisplacement,
    maxRotationStepRad,
    parityChangedUnits,
    qPointCorrespondencePreserved,
    possibleBranchJump: parityChangedUnits > 0
      || maxRotationStepRad > Math.PI / 2
      || qPointCorrespondencePreserved === false,
  };
}

export function isUsableAssemblyPreview(
  solved: AssemblySolveResult,
  expectedUnitCount: number,
): boolean {
  const { mesh } = solved;
  const vertexCount = mesh.positions.length / 3;
  const previewableStatus = solved.diagnostics.solver.status === 'converged'
    || solved.diagnostics.solver.status === 'ready-for-cad'
    || solved.diagnostics.solver.status === 'max-iterations'
    || solved.diagnostics.solver.status === 'point-seeded';
  return previewableStatus
    && solved.table.unitCount === expectedUnitCount
    && solved.poses.length === expectedUnitCount
    && solved.poses.every(isPreviewableRigidPose)
    && mesh.positions.length >= 9
    && mesh.positions.length % 3 === 0
    && mesh.normals.length === mesh.positions.length
    && mesh.indices.length >= 3
    && mesh.indices.length % 3 === 0
    && mesh.positions.every(Number.isFinite)
    && mesh.normals.every(Number.isFinite)
    && mesh.indices.every((index) => index < vertexCount)
    && solved.creaseLines.length % 6 === 0
    && solved.creaseLines.every(Number.isFinite);
}

const PREVIEW_ROTATION_TOL = 1e-3;

function isPreviewableRigidPose(pose: RigidPose): boolean {
  if (!isFinitePose(pose)) return false;
  const rotation = pose.rotation;
  for (let rowA = 0; rowA < 3; rowA++) {
    for (let rowB = 0; rowB < 3; rowB++) {
      const product = rotation[rowA * 3] * rotation[rowB * 3]
        + rotation[rowA * 3 + 1] * rotation[rowB * 3 + 1]
        + rotation[rowA * 3 + 2] * rotation[rowB * 3 + 2];
      const expected = rowA === rowB ? 1 : 0;
      if (Math.abs(product - expected) > PREVIEW_ROTATION_TOL) return false;
    }
  }
  const determinant = rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7])
    - rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6])
    + rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
  return Math.abs(Math.abs(determinant) - 1) <= PREVIEW_ROTATION_TOL;
}

export interface AssemblyPoseCacheEntry {
  compatibilityKey: string;
  unitCount: number;
  poses: RigidPose[];
}

function cacheNumber(value: number): string {
  if (Number.isNaN(value)) return 'NaN';
  if (value === Infinity) return '+Infinity';
  if (value === -Infinity) return '-Infinity';
  if (Object.is(value, -0)) return '-0';
  return value.toString();
}

function optionalCacheValue<T>(value: T | undefined, encode: (item: T) => unknown): unknown[] {
  return value === undefined ? ['undefined'] : ['value', encode(value)];
}

function codePointCompare(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

export function createRigidAssemblyPoseCacheKey(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  table: ConnectionTable,
  heterogeneous: boolean,
): string {
  // Preserve traversal order where rim selection, folding, welds, or residual layout observes it.
  const modelContent = [
    ['unit', unitCount, table.unitCount, heterogeneous, model.reschUnitKind, cacheNumber(model.thickness)],
    ['vertices', Array.from(model.vertices, ([mapId, vertex]) => [
      mapId,
      vertex.id,
      cacheNumber(vertex.x),
      cacheNumber(vertex.y),
      optionalCacheValue(vertex.rimRole, (role) => role),
    ])],
    ['creases', Array.from(model.creases, ([mapId, crease]) => [
      mapId,
      crease.id,
      crease.v1,
      crease.v2,
      crease.type,
      cacheNumber(crease.foldAngle),
      optionalCacheValue(crease.rimRole, (role) => role),
    ])],
    ['faces', Array.from(model.faces, ([mapId, face]) => [
      mapId,
      face.id,
      [...face.vertexIds],
      optionalCacheValue(face.atomicKind, (kind) => kind),
    ])],
    ['closedLoopWelds', Array.from(model.closedLoopWelds, ([mapId, weld]) => [
      mapId,
      weld.id,
      weld.v1,
      weld.v2,
      weld.targetFoldFraction === null ? ['null'] : ['number', cacheNumber(weld.targetFoldFraction)],
      weld.enabled,
    ])],
    ['groups', Array.from(model.groups, ([mapId, group]) => [
      mapId,
      cacheNumber(group.masterFraction),
      // Ratios are looked up by crease ID, so their map order is not semantic.
      Array.from(group.ratios.entries())
        .sort(([leftKey], [rightKey]) => codePointCompare(leftKey, rightKey))
        .map(([creaseId, ratio]) => [creaseId, cacheNumber(ratio)]),
    ])],
    ['motors', Array.from(model.actuators.values())
      .filter((actuator) => actuator.kind === 'motor')
      .map((actuator) => [actuator.kind, actuator.creaseId, cacheNumber(actuator.angle)])],
  ];
  const tableContent = [
    table.unitCount,
    table.verification,
    table.unit1Mirrored,
    table.unit1Flipped,
    table.connections.map((connection) => [
      connection.id,
      connection.unitA,
      connection.unitB,
      connection.slotA,
      connection.slotB,
      connection.kind,
      connection.source,
      connection.flip,
      optionalCacheValue(connection.restHingeRad, cacheNumber),
    ]),
    table.pointContactLoop
      ? [
          'point-contact-loop',
          table.pointContactLoop.cycleVertices,
          cacheNumber(table.pointContactLoop.edgeLength),
          table.pointContactLoop.apexRollsRad,
        ]
      : ['no-point-contact-loop'],
    table.pointContactNetwork
      ? [
          'point-contact-network',
          table.pointContactNetwork.vertices,
          table.pointContactNetwork.neighborsByUnit,
        ]
      : ['no-point-contact-network'],
    (table.dualConstraints ?? []).map((constraint) => [
      constraint.id,
      constraint.slotA,
      constraint.slotB,
      constraint.kind,
    ]),
    table.chirality
      ? [
          table.chirality.sense,
          table.chirality.sign,
          [...table.chirality.permutation],
          table.chirality.note,
        ]
      : ['undefined'],
  ];
  return JSON.stringify([modelContent, tableContent]);
}

function hasValidPoseList(poses: RigidPose[], unitCount: number): boolean {
  return poses.length === unitCount && poses.every(isPreviewableRigidPose);
}

function copyPoseList(poses: RigidPose[]): RigidPose[] {
  return poses.map((pose) => ({
    rotation: [...pose.rotation],
    translation: [...pose.translation] as Vec3,
    center: [...pose.center] as Vec3,
  }));
}

export function readCompatibleAssemblyPoseCache(
  cache: AssemblyPoseCacheEntry | null,
  compatibilityKey: string,
  unitCount: number,
): RigidPose[] | null {
  if (!cache || cache.compatibilityKey !== compatibilityKey || cache.unitCount !== unitCount) return null;
  if (!hasValidPoseList(cache.poses, unitCount)) return null;
  return copyPoseList(cache.poses);
}

export function createAssemblyPoseCacheEntry(
  solved: AssemblySolveResult,
  compatibilityKey: string,
  unitCount: number,
): AssemblyPoseCacheEntry | null {
  if (!solved.diagnostics.solver.ok || !isUsableAssemblyPreview(solved, unitCount)) return null;
  return {
    compatibilityKey,
    unitCount,
    poses: copyPoseList(solved.poses),
  };
}

const MZ = [1, 0, 0, 0, 1, 0, 0, 0, -1];
/** 180° about z, then z-mirror: Mz ∘ Rz(π) = −I. */
const FLIP_THEN_MIRROR = [-1, 0, 0, 0, -1, 0, 0, 0, -1];
const PROPER_IN_PLANE_FLIP = [-1, 0, 0, 0, -1, 0, 0, 0, 1];

function twoUnitPreRotation(table: ConnectionTable): number[] | null {
  if (table.unit1Flipped && table.unit1Mirrored) return FLIP_THEN_MIRROR;
  if (table.unit1Mirrored) return MZ;
  return null;
}

function composeTwoUnitCopy(rotation: number[], table: ConnectionTable, index: number): number[] {
  if (index !== 1) return rotation;
  const pre = twoUnitPreRotation(table);
  return pre ? mulMat3(rotation, pre) : rotation;
}

function stripTwoUnitCopy(rotation: number[], table: ConnectionTable, index: number): number[] {
  if (index !== 1) return rotation;
  const pre = twoUnitPreRotation(table);
  return pre ? mulMat3(rotation, pre) : rotation;
}

function meshCenter(positions: Float32Array): Vec3 {
  if (positions.length < 3) return [0, 0, 0];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    minX = Math.min(minX, positions[i]);
    minY = Math.min(minY, positions[i + 1]);
    minZ = Math.min(minZ, positions[i + 2]);
    maxX = Math.max(maxX, positions[i]);
    maxY = Math.max(maxY, positions[i + 1]);
    maxZ = Math.max(maxZ, positions[i + 2]);
  }
  return [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
}

function inPlaneRadius(positions: Float32Array, center: Vec3, axis: Vec3): number {
  const a = normalise(axis);
  let radius = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const d = sub([positions[i], positions[i + 1], positions[i + 2]], center);
    const along = dot(d, a);
    radius = Math.max(radius, hypot3(sub(d, scale(a, along))));
  }
  return Math.max(radius, 1e-6);
}

function rotationFromTo(from: Vec3, to: Vec3): number[] {
  const f = normalise(from);
  const t = normalise(to);
  const c = Math.max(-1, Math.min(1, dot(f, t)));
  if (c > 1 - 1e-6) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (c < -1 + 1e-6) {
    const ortho: Vec3 = Math.abs(f[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const axis = normalise([
      f[1] * ortho[2] - f[2] * ortho[1],
      f[2] * ortho[0] - f[0] * ortho[2],
      f[0] * ortho[1] - f[1] * ortho[0],
    ]);
    const [ax, ay, az] = axis;
    const C = 2;
    return [
      ax * ax * C - 1, ax * ay * C, ax * az * C,
      ax * ay * C, ay * ay * C - 1, ay * az * C,
      ax * az * C, ay * az * C, az * az * C - 1,
    ];
  }
  const axis = normalise([
    f[1] * t[2] - f[2] * t[1],
    f[2] * t[0] - f[0] * t[2],
    f[0] * t[1] - f[1] * t[0],
  ]);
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

function initialPoses(
  fold: FoldResult,
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  omegaT = 0,
): RigidPose[] {
  const n = table.unitCount;
  const center = meshCenter(fold.positions);
  const axis = estimateFoldAxis(fold);
  if (n === 2) {
    if (
      table.seedPoses?.length === 2
      && table.verification === 'verified'
      && table.unit1Flipped
      && table.unit1Mirrored
      && Math.abs(table.snapshotOmegaT - omegaT) <= 1e-8
    ) {
      return table.seedPoses.map((pose) => ({
        rotation: [...pose.rotation],
        translation: [...pose.translation] as Vec3,
        center: [...pose.center] as Vec3,
      }));
    }
    if (table.chirality && table.connections.length === 3) {
      const pre = twoUnitPreRotation(table);
      const copyLifted = pre
        ? {
          ...lifted,
          q: [
            applyMat3(pre, lifted.q[0]),
            applyMat3(pre, lifted.q[1]),
            applyMat3(pre, lifted.q[2]),
          ] as LiftedUnitRim['q'],
        }
        : lifted;
      const seed = twoUnitChiralitySeed(copyLifted);
      return pre
        ? [
          seed[0]!,
          { ...seed[1]!, rotation: mulMat3(seed[1]!.rotation, pre) },
        ]
        : seed;
    }
    const origin: Vec3 = [0, 0, 0];
    const p0 = identityPose(origin);
    const contact = table.connections.find((connection) => connection.kind === 'vertex-q');
    const pointA = contact ? slotEndpoints(lifted, contact.slotA, false)?.a : null;
    const pointB = contact ? slotEndpoints(lifted, contact.slotB, false)?.a : null;
    if (contact && pointA && pointB) {
      const tangent = sub(lifted.q[1], lifted.q[0]);
      const normal = normalise(cross(tangent, sub(lifted.q[2], lifted.q[0])));
      const hingeAxis = normalise(cross(normal, tangent));
      const rotation = axisAngleToMat(
        hingeAxis[0] * (Math.PI / 2),
        hingeAxis[1] * (Math.PI / 2),
        hingeAxis[2] * (Math.PI / 2),
      );
      const p1: RigidPose = {
        rotation,
        translation: sub(pointA, applyMat3(rotation, pointB)),
        center: origin,
      };
      return [p0, p1];
    }
    const p1: RigidPose = {
      rotation: [...(twoUnitPreRotation(table) ?? PROPER_IN_PLANE_FLIP)],
      translation: [0, 0, 0],
      center: origin,
    };
    return [p0, p1];
  }
  if (n !== 20 && table.connections.length > 0) {
    const dirs = assemblyDirections(n);
    const incident = Array.from({ length: n }, () => [] as Array<{
      slot: RimSlot;
      direction: Vec3;
    }>);
    for (const connection of table.connections) {
      if (connection.kind !== 'vertex-q') continue;
      const direction = normalise(add(dirs[connection.unitA]!, dirs[connection.unitB]!));
      incident[connection.unitA]?.push({ slot: connection.slotA as RimSlot, direction });
      incident[connection.unitB]?.push({ slot: connection.slotB as RimSlot, direction });
    }
    const chordLengths: number[] = [];
    for (const links of incident) {
      for (let i = 0; i < links.length; i++) {
        for (let j = i + 1; j < links.length; j++) {
          chordLengths.push(dist(links[i]!.direction, links[j]!.direction));
        }
      }
    }
    const qSide = lifted.q.reduce((sum, point, index) =>
      sum + dist(point, lifted.q[(index + 1) % lifted.q.length]!), 0) / lifted.q.length;
    const meanChord = chordLengths.length
      ? chordLengths.reduce((sum, length) => sum + length, 0) / chordLengths.length
      : 0;
    if (meanChord > 1e-12) {
      const center = meshCenter(fold.positions);
      const radius = qSide / meanChord;
      const poses = incident.map((links) => {
        const src = links.map(({ slot }) => slotPoint(lifted, slot, false)).filter((point): point is Vec3 => point != null);
        const dst = links.map(({ direction }) => add(center, scale(direction, radius)));
        if (src.length !== 3 || dst.length !== 3) return identityPose(center);
        const fit = kabschAlign(src, dst);
        return { rotation: fit.rotation, translation: fit.translation, center };
      });
      if (poses.every((pose) => isFinitePose(pose))) return poses;
    }
  }
  const radius = inPlaneRadius(fold.positions, center, axis);
  const dirs = assemblyDirections(n);
  let minAngle = Math.PI;
  for (let i = 0; i < dirs.length; i++) {
    for (let j = i + 1; j < dirs.length; j++) {
      const c = Math.max(-1, Math.min(1, dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1] + dirs[i][2] * dirs[j][2]));
      minAngle = Math.min(minAngle, Math.acos(c));
    }
  }
  const shellRadius = radius / Math.max(Math.tan(minAngle / 2), 0.15);
  return dirs.map((dir) => ({
    rotation: rotationFromTo(axis, dir),
    translation: scale(dir, shellRadius),
    center,
  }));
}

function assemblyResiduals(
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
): number[] {
  return connectionResiduals(table, lifted, poses);
}

export function connectionResiduals(
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
): number[] {
  const r: number[] = [];
  for (const c of table.connections) {
    if (c.kind === 'virtual') continue;
    const endsA = slotEndpoints(lifted, c.slotA, false);
    const endsB = slotEndpoints(lifted, c.slotB, false);
    if (!endsA || !endsB) continue;
    const a0 = applyPose(endsA.a, poses[c.unitA]);
    const a1 = applyPose(endsA.b, poses[c.unitA]);
    const b0 = applyPose(c.flip ? endsB.b : endsB.a, poses[c.unitB]);
    const b1 = applyPose(c.flip ? endsB.a : endsB.b, poses[c.unitB]);
    r.push(a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]);
    if (c.kind !== 'vertex-q') {
      r.push(a1[0] - b1[0], a1[1] - b1[1], a1[2] - b1[2]);
    }
    if (c.sharedQEdge) {
      const endA = slotEndpoints(lifted, c.sharedQEdge.slotAEnd, false);
      const endB = slotEndpoints(lifted, c.sharedQEdge.slotBEnd, false);
      if (!endA || !endB) continue;
      const pointA = applyPose(endA.a, poses[c.unitA]);
      const pointB = applyPose(endB.a, poses[c.unitB]);
      r.push(pointA[0] - pointB[0], pointA[1] - pointB[1], pointA[2] - pointB[2]);
    }
  }
  return r;
}

/** Dual crease-axis / reverse-vertex residuals. Kept off the LM vector so 20U dumps stay bounded. */
export function dualKinematicResiduals(
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
): number[] {
  const r: number[] = [];
  if (poses.length < 2) return r;
  for (const d of table.dualConstraints ?? []) {
    const endsA = slotEndpoints(lifted, d.slotA, false);
    const endsB = slotEndpoints(lifted, d.slotB, false);
    if (!endsA || !endsB) continue;
    const a0 = applyPose(endsA.a, poses[0]);
    const a1 = applyPose(endsA.b, poses[0]);
    const b0 = applyPose(endsB.a, poses[1]);
    const b1 = applyPose(endsB.b, poses[1]);
    if (d.kind === 'vertex-dual') {
      r.push(a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]);
      continue;
    }
    const midA = scale(add(a0, a1), 0.5);
    const midB = scale(add(b0, b1), 0.5);
    r.push(midA[0] - midB[0], midA[1] - midB[1], midA[2] - midB[2]);
    const dirA = normalise(sub(a1, a0));
    const dirB = normalise(sub(b1, b0));
    r.push(dirA[0] + dirB[0], dirA[1] + dirB[1], dirA[2] + dirB[2]);
  }
  return r;
}

function twoUnitMirrorLoopResidual(
  table: ConnectionTable,
  poses: RigidPose[],
  lifted: LiftedUnitRim,
): number {
  if (table.unitCount !== 2 || poses.length < 2) return 0;
  if (table.chirality && table.connections.length === 3) {
    const pre = twoUnitPreRotation(table);
    const copyLifted = pre
      ? {
        ...lifted,
        q: [
          applyMat3(pre, lifted.q[0]),
          applyMat3(pre, lifted.q[1]),
          applyMat3(pre, lifted.q[2]),
        ] as LiftedUnitRim['q'],
      }
      : lifted;
    const expected = chiralityExpectedFreeRotation(copyLifted);
    const relative = mulMat3(
      transposeMat3(poses[0].rotation),
      stripTwoUnitCopy(poses[1].rotation, table, 1),
    );
    const Rerr = mulMat3(transposeMat3(relative), expected);
    return se3IdentityResidual(Rerr, [0, 0, 0]);
  }
  const pre = twoUnitPreRotation(table);
  if (!pre) return poseLoopResidual(poses, [0, 1]);
  const r0 = poses[0].rotation;
  const r1free = stripTwoUnitCopy(poses[1].rotation, table, 1);
  const expected = chiralityExpectedFreeRotation(lifted);
  const Rerr = mulMat3(transposeMat3(r1free), mulMat3(r0, expected));
  return se3IdentityResidual(Rerr, [0, 0, 0]);
}

function assemblySe3LoopResidual(
  table: ConnectionTable,
  poses: RigidPose[],
  lifted: LiftedUnitRim,
): number {
  if (table.unitCount === 2) return twoUnitMirrorLoopResidual(table, poses, lifted);
  const graph = inspectConnectionGraph(table);
  let maxR = 0;
  for (const cycle of graph.triangles) {
    maxR = Math.max(maxR, poseLoopResidual(poses, cycle));
  }
  if (graph.triangles.length === 0 && poses.length >= 2) {
    maxR = poseLoopResidual(poses, [0, 1]);
  }
  return maxR;
}

function residualNorm(r: number[]): number {
  let s = 0;
  for (const v of r) s += v * v;
  return Math.sqrt(s);
}

function packParams(table: ConnectionTable, poses: RigidPose[], omegaT: number): number[] {
  const p: number[] = [clampOmegaT(omegaT)];
  for (let i = 1; i < poses.length; i++) {
    const so3 = { ...poses[i], rotation: stripTwoUnitCopy(poses[i].rotation, table, i) };
    const { t, r } = paramsFromPose(so3);
    p.push(t[0], t[1], t[2], r[0], r[1], r[2]);
  }
  return p;
}

function unpackPoseParams(table: ConnectionTable, base: RigidPose[], poseP: number[]): RigidPose[] {
  const out = base.map((pose) => ({
    rotation: [...pose.rotation],
    translation: [...pose.translation] as Vec3,
    center: [...pose.center] as Vec3,
  }));
  for (let i = 1; i < out.length; i++) {
    const o = (i - 1) * 6;
    const pose = poseFromParams(out[i].center, [poseP[o], poseP[o + 1], poseP[o + 2]], [poseP[o + 3], poseP[o + 4], poseP[o + 5]]);
    out[i] = {
      ...pose,
      rotation: composeTwoUnitCopy(pose.rotation, table, i),
    };
  }
  return out;
}

function unpackParams(table: ConnectionTable, base: RigidPose[], p: number[]): { omegaT: number; poses: RigidPose[] } {
  return {
    omegaT: clampOmegaT(p[0] ?? 0),
    poses: unpackPoseParams(table, base, p.slice(1)),
  };
}

function liftAtDrive(model: OrigamiModel, omegaT: number): { fold: FoldResult; lifted: LiftedUnitRim | null } {
  const fold = foldUnitFromTheta(model, driveToDihedrals(omegaT));
  const rim = extractUnitRim(model);
  const closureValid = !closureAuditFailureMessage(fold.closureAudit);
  return { fold, lifted: rim && closureValid ? liftUnitRim(model, rim, fold) : null };
}

function poseJacobian(
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
  poseCount: number,
  r0: number[],
): number[][] {
  const analytic = liangAnalyticJacobian(table, lifted, poses, poseCount);
  if (analytic.length === r0.length && (analytic[0]?.length ?? 0) === poseCount) {
    return analytic;
  }
  const J = Array.from({ length: r0.length }, () => new Array<number>(poseCount).fill(0));
  const eps = 1e-6;
  const dummy = packParams(table, poses, 0).slice(1);
  for (let j = 0; j < poseCount; j++) {
    const pp = dummy.slice();
    pp[j] += eps;
    const rj = assemblyResiduals(table, lifted, unpackPoseParams(table, poses, pp));
    for (let i = 0; i < r0.length; i++) J[i][j] = (rj[i] - r0[i]) / eps;
  }
  return J;
}

function generalizedJacobian(
  model: OrigamiModel,
  table: ConnectionTable,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
  p: number[],
  r0: number[],
): number[][] {
  const poseCount = Math.max(0, p.length - 1);
  let poseJ = poseJacobian(table, lifted, poses, poseCount, r0);
  const J = poseJ.map((row) => [0, ...row]);
  const eps = 1e-5;
  const plus = liftAtDrive(model, clampOmegaT((p[0] ?? 0) + eps));
  if (plus.lifted) {
    const rj = assemblyResiduals(table, plus.lifted, poses);
    for (let i = 0; i < r0.length; i++) J[i][0] = ((rj[i] ?? 0) - r0[i]) / eps;
  }
  return J;
}

function levenbergMarquardt(
  model: OrigamiModel,
  table: ConnectionTable,
  lifted0: LiftedUnitRim,
  poses0: RigidPose[],
  omegaT0: number,
  maxIter = 40,
): {
  poses: RigidPose[];
  omegaT: number;
  lifted: LiftedUnitRim;
  fold: FoldResult;
  iterations: number;
  residualNorm: number;
  status: SolverStatus;
  jacobian: number[][];
  residuals: number[];
} {
  let poses = poses0.map((p) => ({
    rotation: [...p.rotation],
    translation: [...p.translation] as Vec3,
    center: [...p.center] as Vec3,
  }));
  let omegaT = clampOmegaT(omegaT0);
  let { fold, lifted } = liftAtDrive(model, omegaT);
  if (!lifted) {
    return {
      poses,
      omegaT,
      lifted: lifted0,
      fold,
      iterations: 0,
      residualNorm: Infinity,
      status: 'no-rim',
      jacobian: [],
      residuals: [],
    };
  }
  let p = packParams(table, poses, omegaT);
  const dof = p.length;
  let r = assemblyResiduals(table, lifted, poses);
  if (r.length === 0) {
    return { poses, omegaT, lifted, fold, iterations: 0, residualNorm: 0, status: 'underdetermined', jacobian: [], residuals: r };
  }
  let chi = residualNorm(r);
  let lambda = 1e-3;
  let iterations = 0;
  let lastJ: number[][] = [];
  let numericalFailure = false;
  for (let iter = 0; iter < maxIter; iter++) {
    iterations = iter + 1;
    if (chi < DIAG_TOL.point * Math.sqrt(r.length)) {
      return { poses, omegaT, lifted, fold, iterations, residualNorm: chi, status: 'converged', jacobian: lastJ, residuals: r };
    }
    const J = generalizedJacobian(model, table, lifted, poses, p, r);
    lastJ = J;
    const dim = p.length;
    const A = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
    const g = new Array<number>(dim).fill(0);
    for (let k = 0; k < r.length; k++) {
      for (let i = 0; i < dim; i++) {
        g[i] -= J[k][i] * r[k];
        for (let j = 0; j < dim; j++) A[i][j] += J[k][i] * J[k][j];
      }
    }
    for (let i = 0; i < dim; i++) A[i][i] += lambda;
    const dp = choleskySolve(A, g);
    if (!dp) {
      lambda *= 8;
      if (lambda > 1e8) {
        numericalFailure = true;
        break;
      }
      continue;
    }
    const pTry = p.map((v, i) => v + dp[i]);
    const pointOnly = table.connections.length > 0
      && table.connections.every((connection) => connection.kind === 'vertex-q');
    const freezeDrive = table.verification === 'verified'
      && (table.unitCount === 8 || table.unitCount === 20 || pointOnly);
    pTry[0] = freezeDrive ? p[0] : clampOmegaT(pTry[0]);
    const unpacked = unpackParams(table, poses, pTry);
    const tryLift = liftAtDrive(model, unpacked.omegaT);
    if (!tryLift.lifted) {
      lambda *= 8;
      if (lambda > 1e8) {
        numericalFailure = true;
        break;
      }
      continue;
    }
    const rTry = assemblyResiduals(table, tryLift.lifted, unpacked.poses);
    const chiTry = residualNorm(rTry);
    if (chiTry < chi) {
      p = pTry;
      poses = unpacked.poses;
      omegaT = unpacked.omegaT;
      lifted = tryLift.lifted;
      fold = tryLift.fold;
      r = rTry;
      chi = chiTry;
      lambda = Math.max(lambda / 3, 1e-9);
    } else {
      lambda *= 8;
      if (lambda > 1e8) break;
    }
  }
  const rank = jacobianSingularityReport(lastJ).rank;
  const status: SolverStatus = !Number.isFinite(chi)
    ? 'solver-failed'
    : rank < dof
      ? 'underdetermined'
      : numericalFailure
        ? 'solver-failed'
        : 'constraint-violation';
  return { poses, omegaT, lifted, fold, iterations, residualNorm: chi, status, jacobian: lastJ, residuals: r };
}

type HingeGeometryStatus = ConnectionDiagnostic['hingeGeometryStatus'];

interface HingeGeometry {
  status: HingeGeometryStatus;
  faceIds: [string, string] | null;
  axisError: number | null;
  currentAngle: number | null;
}

function namedEdgeSlot(slot: UnitConnection['slotA']): slot is 'a1' | 'a2' | 'a3' | 'b1' | 'b2' | 'b3' {
  return slot === 'a1' || slot === 'a2' || slot === 'a3'
    || slot === 'b1' || slot === 'b2' || slot === 'b3';
}

function rotateFaceNormal(normal: Vec3, pose: RigidPose): Vec3 {
  const transformed = applyMat3(pose.rotation, normal);
  const orientation = applyMat3Det(pose.rotation) < 0 ? -1 : 1;
  return normalise(scale(transformed, orientation));
}

function measureConnectionHinge(
  rim: UnitRim | null,
  topology: ReturnType<typeof buildFaceTopology> | null,
  liftedA: LiftedUnitRim,
  liftedB: LiftedUnitRim,
  poseA: RigidPose,
  poseB: RigidPose,
  c: UnitConnection,
  a0: Vec3,
  a1: Vec3,
  b0: Vec3,
  b1: Vec3,
): HingeGeometry {
  if (c.kind === 'virtual' || c.kind === 'vertex-q') {
    return { status: 'not-applicable', faceIds: null, axisError: null, currentAngle: null };
  }
  if (!rim || !topology || !namedEdgeSlot(c.slotA) || !namedEdgeSlot(c.slotB)) {
    return { status: 'missing-edge-ids', faceIds: null, axisError: null, currentAngle: null };
  }
  const edgeIdsA = rimEdgeVertexIds(rim, c.slotA);
  const edgeIdsB = rimEdgeVertexIds(rim, c.slotB);
  if (!edgeIdsA || !edgeIdsB) {
    return { status: 'missing-edge-ids', faceIds: null, axisError: null, currentAngle: null };
  }
  const adjacentA = facesForEdge(topology, edgeIdsA[0], edgeIdsA[1]);
  const adjacentB = facesForEdge(topology, edgeIdsB[0], edgeIdsB[1]);
  if (adjacentA.length === 0 || adjacentB.length === 0) {
    return { status: 'missing-adjacent-face', faceIds: null, axisError: null, currentAngle: null };
  }
  if (adjacentA.length > 2 || adjacentB.length > 2) {
    return { status: 'non-manifold-edge', faceIds: null, axisError: null, currentAngle: null };
  }
  if (adjacentA.length !== 1 || adjacentB.length !== 1) {
    return { status: 'ambiguous-adjacent-faces', faceIds: null, axisError: null, currentAngle: null };
  }
  const faceIds: [string, string] = [adjacentA[0], adjacentB[0]];
  const normalA = liftedA.faceNormals?.get(faceIds[0]);
  const normalB = liftedB.faceNormals?.get(faceIds[1]);
  if (!normalA || !normalB) {
    return { status: 'missing-face-normal', faceIds, axisError: null, currentAngle: null };
  }
  if (normalA.status !== 'valid' || normalB.status !== 'valid' || !normalA.normal || !normalB.normal) {
    return { status: 'invalid-face-normal', faceIds, axisError: null, currentAngle: null };
  }

  const axisA = sub(a1, a0);
  const axisB = sub(b1, b0);
  const lengthA = Math.hypot(...axisA);
  const lengthB = Math.hypot(...axisB);
  if (lengthA < 1e-12 || lengthB < 1e-12) {
    return { status: 'degenerate-axis', faceIds, axisError: null, currentAngle: null };
  }
  const directionA = scale(axisA, 1 / lengthA);
  const directionB = scale(axisB, 1 / lengthB);
  const axisError = Math.acos(Math.max(-1, Math.min(1, dot(directionA, directionB))));
  const currentAngle = signedDihedralRad(
    rotateFaceNormal(normalA.normal, poseA),
    rotateFaceNormal(normalB.normal, poseB),
    directionA,
  );
  return currentAngle == null
    ? { status: 'degenerate-axis', faceIds, axisError, currentAngle: null }
    : { status: 'valid', faceIds, axisError, currentAngle };
}

function wrapAngleRad(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

function connectionDiagnostic(
  rim: UnitRim | null,
  topology: ReturnType<typeof buildFaceTopology> | null,
  lifted: LiftedUnitRim,
  poses: RigidPose[],
  c: UnitConnection,
): ConnectionDiagnostic {
  const endsA = slotEndpoints(lifted, c.slotA, false);
  const endsB = slotEndpoints(lifted, c.slotB, false);
  const empty: ConnectionDiagnostic = {
    id: c.id,
    label: `U${c.unitA}.${c.slotA}↔U${c.unitB}.${c.slotB}`,
    kind: c.kind,
    source: c.source,
    endpointError: Infinity,
    lengthError: 0,
    directionError: 0,
    vertexError: Infinity,
    hingeGeometryStatus: c.kind === 'vertex-q' || c.kind === 'virtual' ? 'not-applicable' : 'missing-edge-ids',
    hingeFaceIds: null,
    hingeAxisError: null,
    currentHingeRad: null,
    referenceHingeRad: c.restHingeRad ?? null,
    targetHingeRad: null,
    hingeError: null,
    midpointGap: Infinity,
  };
  if (c.kind === 'virtual') {
    return { ...empty, endpointError: 0, vertexError: 0, midpointGap: 0 };
  }
  if (!endsA || !endsB) return empty;
  const a0 = applyPose(endsA.a, poses[c.unitA]);
  const a1 = applyPose(endsA.b, poses[c.unitA]);
  const b0 = applyPose(c.flip ? endsB.b : endsB.a, poses[c.unitB]);
  const b1 = applyPose(c.flip ? endsB.a : endsB.b, poses[c.unitB]);
  const e0 = dist(a0, b0);
  const qEdgeEndA = c.sharedQEdge
    ? slotEndpoints(lifted, c.sharedQEdge.slotAEnd, false)
    : null;
  const qEdgeEndB = c.sharedQEdge
    ? slotEndpoints(lifted, c.sharedQEdge.slotBEnd, false)
    : null;
  const qEdgePointA = qEdgeEndA ? applyPose(qEdgeEndA.a, poses[c.unitA]) : null;
  const qEdgePointB = qEdgeEndB ? applyPose(qEdgeEndB.a, poses[c.unitB]) : null;
  const e1 = c.sharedQEdge && qEdgePointA && qEdgePointB
    ? dist(qEdgePointA, qEdgePointB)
    : c.kind === 'vertex-q' ? 0 : dist(a1, b1);
  const endpointError = c.sharedQEdge
    ? Math.max(e0, e1)
    : c.kind === 'vertex-q' ? e0 : e0 + e1;
  const lenA = c.sharedQEdge && qEdgePointA ? dist(a0, qEdgePointA) : dist(a0, a1);
  const lenB = c.sharedQEdge && qEdgePointB ? dist(b0, qEdgePointB) : dist(b0, b1);
  const lengthError = Math.abs(lenA - lenB);
  const dA = normalise(sub(c.sharedQEdge && qEdgePointA ? qEdgePointA : a1, a0));
  const dB = normalise(sub(c.sharedQEdge && qEdgePointB ? qEdgePointB : b1, b0));
  const directionError = c.sharedQEdge
    ? 1 - dot(dA, dB)
    : c.kind === 'vertex-q' ? 0 : 1 - dot(dA, dB);
  const midA = scale(add(a0, c.sharedQEdge && qEdgePointA ? qEdgePointA : a1), 0.5);
  const midB = scale(add(b0, c.sharedQEdge && qEdgePointB ? qEdgePointB : b1), 0.5);
  const hinge = measureConnectionHinge(
    rim,
    topology,
    lifted,
    lifted,
    poses[c.unitA],
    poses[c.unitB],
    c,
    a0,
    a1,
    b0,
    b1,
  );
  const hingeError = hinge.currentAngle == null || c.restHingeRad == null
    ? null
    : Math.abs(wrapAngleRad(hinge.currentAngle - c.restHingeRad));
  return {
    id: c.id,
    label: empty.label,
    kind: c.kind,
    source: c.source,
    endpointError,
    lengthError,
    directionError,
    vertexError: c.sharedQEdge ? Math.max(e0, e1) : e0,
    hingeGeometryStatus: hinge.status,
    hingeFaceIds: hinge.faceIds,
    hingeAxisError: hinge.axisError,
    currentHingeRad: hinge.currentAngle,
    referenceHingeRad: c.restHingeRad ?? null,
    targetHingeRad: null,
    hingeError,
    midpointGap: dist(midA, midB),
  };
}

function loopResidual(table: ConnectionTable, diags: ConnectionDiagnostic[]): number {
  if (table.connections.length === 0) return 0;
  const graph = inspectConnectionGraph(table);
  const byPair = new Map<string, number>();
  for (let i = 0; i < table.connections.length; i++) {
    const c = table.connections[i];
    const key = c.unitA < c.unitB ? `${c.unitA}-${c.unitB}` : `${c.unitB}-${c.unitA}`;
    byPair.set(key, Math.max(byPair.get(key) ?? 0, diags[i]?.endpointError ?? 0));
  }
  let maxCycle = 0;
  for (const [i, j, k] of graph.triangles) {
    const e =
      (byPair.get(`${i}-${j}`) ?? 0) +
      (byPair.get(`${j}-${k}`) ?? 0) +
      (byPair.get(`${i}-${k}`) ?? 0);
    maxCycle = Math.max(maxCycle, e);
  }
  const maxEdge = diags.reduce((m, d) => Math.max(m, d.endpointError), 0);
  return Math.max(maxCycle, maxEdge);
}

function posePanel(panel: FacePanelInfo, pose: RigidPose): FacePanelInfo {
  const safe = sanitizePose(pose);
  const verts = panel.midPlaneVerts.map((v) => applyPose(v, safe));
  const c = verts.reduce((s, v) => add(s, v), [0, 0, 0] as Vec3);
  const centroid = scale(c, 1 / Math.max(verts.length, 1)) as [number, number, number];
  const n0 = panel.normal;
  const n = normalise([
    safe.rotation[0] * n0[0] + safe.rotation[1] * n0[1] + safe.rotation[2] * n0[2],
    safe.rotation[3] * n0[0] + safe.rotation[4] * n0[1] + safe.rotation[5] * n0[2],
    safe.rotation[6] * n0[0] + safe.rotation[7] * n0[1] + safe.rotation[8] * n0[2],
  ]);
  return {
    ...panel,
    centroid,
    normal: n as [number, number, number],
    midPlaneVerts: verts as [number, number, number][],
  };
}

function interUnitCollisions(
  fold: FoldResult,
  poses: RigidPose[],
  thickness: number,
  table?: ConnectionTable,
): { pairCount: number; hasCollision: boolean } {
  const half = Math.max(thickness, 0) / 2;
  const slab = 1.55 * half + 1e-4;
  const connected = new Set<string>();
  for (const c of table?.connections ?? []) {
    if (c.kind === 'virtual') continue;
    connected.add(c.unitA < c.unitB ? `${c.unitA}-${c.unitB}` : `${c.unitB}-${c.unitA}`);
  }
  let pairCount = 0;
  const posed = poses.map((pose) => fold.facePanels.map((p) => posePanel(p, pose)));
  for (let ia = 0; ia < posed.length; ia++) {
    for (let ib = ia + 1; ib < posed.length; ib++) {
      const mated = connected.has(`${ia}-${ib}`);
      if (table?.unitCount === 2 && mated) continue;
      const k = mated ? 0 : 0.39;
      for (const a of posed[ia]) {
        for (const b of posed[ib]) {
          const d = dist(a.centroid, b.centroid);
          const minR = Math.min(a.inPlaneRadius, b.inPlaneRadius);
          if (d < 2 * half + k * minR + slab) pairCount += 1;
        }
      }
    }
  }
  return { pairCount, hasCollision: pairCount > 0 };
}

function applyMat3Det(m: number[]): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

export function sanitizeMesh(mesh: AssemblyMesh): AssemblyMesh {
  const positions = new Float32Array(mesh.positions);
  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) positions[i] = 0;
  }
  let normals = new Float32Array(mesh.normals);
  if (normals.length !== positions.length) {
    normals = new Float32Array(positions.length);
    for (let i = 2; i < normals.length; i += 3) normals[i] = 1;
  } else {
    for (let i = 0; i < normals.length; i++) {
      if (!Number.isFinite(normals[i])) normals[i] = i % 3 === 2 ? 1 : 0;
    }
  }
  return { positions, normals, indices: mesh.indices };
}

export function buildPosedFoldMesh(fold: Pick<FoldResult, 'positions' | 'normals' | 'indices'>, poses: RigidPose[]): AssemblyMesh {
  const vertexCount = fold.positions.length / 3;
  const safePoses = sanitizePoseList(poses, poses.length);
  const positions = new Float32Array(fold.positions.length * safePoses.length);
  const normals = new Float32Array(fold.normals.length * safePoses.length);
  const indices = new Uint32Array(fold.indices.length * safePoses.length);
  safePoses.forEach((pose, instanceIndex) => {
    const reverse = applyMat3Det(pose.rotation) < 0;
    for (let v = 0; v < vertexCount; v++) {
      const source = v * 3;
      const target = (instanceIndex * vertexCount + v) * 3;
      const p = applyPose(
        [fold.positions[source], fold.positions[source + 1], fold.positions[source + 2]],
        pose,
      );
      const n = normalise([
        pose.rotation[0] * fold.normals[source] + pose.rotation[1] * fold.normals[source + 1] + pose.rotation[2] * fold.normals[source + 2],
        pose.rotation[3] * fold.normals[source] + pose.rotation[4] * fold.normals[source + 1] + pose.rotation[5] * fold.normals[source + 2],
        pose.rotation[6] * fold.normals[source] + pose.rotation[7] * fold.normals[source + 1] + pose.rotation[8] * fold.normals[source + 2],
      ]);
      positions[target] = p[0];
      positions[target + 1] = p[1];
      positions[target + 2] = p[2];
      normals[target] = reverse ? -n[0] : n[0];
      normals[target + 1] = reverse ? -n[1] : n[1];
      normals[target + 2] = reverse ? -n[2] : n[2];
    }
    const vertexOffset = instanceIndex * vertexCount;
    const indexOffset = instanceIndex * fold.indices.length;
    for (let i = 0; i + 2 < fold.indices.length; i += 3) {
      const a = fold.indices[i] + vertexOffset;
      const b = fold.indices[i + 1] + vertexOffset;
      const c = fold.indices[i + 2] + vertexOffset;
      if (reverse) {
        indices[indexOffset + i] = a;
        indices[indexOffset + i + 1] = c;
        indices[indexOffset + i + 2] = b;
      } else {
        indices[indexOffset + i] = a;
        indices[indexOffset + i + 1] = b;
        indices[indexOffset + i + 2] = c;
      }
    }
  });
  return sanitizeMesh({ positions, normals, indices });
}

export function buildPosedLineSegments(source: Float32Array, poses: RigidPose[]): Float32Array {
  const per = source.length;
  const safePoses = sanitizePoseList(poses, poses.length);
  const out = new Float32Array(per * safePoses.length);
  safePoses.forEach((pose, i) => {
    for (let k = 0; k + 2 < per; k += 3) {
      const p = applyPose([source[k], source[k + 1], source[k + 2]], pose);
      const t = i * per + k;
      out[t] = Number.isFinite(p[0]) ? p[0] : 0;
      out[t + 1] = Number.isFinite(p[1]) ? p[1] : 0;
      out[t + 2] = Number.isFinite(p[2]) ? p[2] : 0;
    }
  });
  return out;
}

function inspectMesh(mesh: AssemblyMesh): { boundaryEdgeCount: number; nonManifoldEdgeCount: number; isWatertight: boolean } {
  const incidence = new Map<string, number>();
  const addEdge = (a: number, b: number) => {
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    incidence.set(key, (incidence.get(key) ?? 0) + 1);
  };
  for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
    addEdge(mesh.indices[i], mesh.indices[i + 1]);
    addEdge(mesh.indices[i + 1], mesh.indices[i + 2]);
    addEdge(mesh.indices[i + 2], mesh.indices[i]);
  }
  let boundaryEdgeCount = 0;
  let nonManifoldEdgeCount = 0;
  for (const count of incidence.values()) {
    if (count === 1) boundaryEdgeCount++;
    else if (count > 2) nonManifoldEdgeCount++;
  }
  return {
    boundaryEdgeCount,
    nonManifoldEdgeCount,
    isWatertight: mesh.indices.length > 0 && boundaryEdgeCount === 0 && nonManifoldEdgeCount === 0,
  };
}

function evidence(flags: {
  topologyVerified: boolean;
  rigidConstraintsSatisfied: boolean;
  loopConstraintsSatisfied: boolean;
  collisionFree: boolean;
}): ClosureEvidence {
  if (
    flags.topologyVerified
    && flags.rigidConstraintsSatisfied
    && flags.loopConstraintsSatisfied
    && flags.collisionFree
  ) {
    return 'closed';
  }
  if (flags.rigidConstraintsSatisfied && flags.loopConstraintsSatisfied) return 'residuals-pass';
  return 'none';
}

export function deriveClosureEvidence(input: {
  residualClosed: boolean;
  topologyVerified: boolean;
  rigidConstraintsSatisfied: boolean;
  loopConstraintsSatisfied: boolean;
  collisionFree: boolean;
  omegaRigidClosed?: boolean;
  metricMatched?: boolean;
}): {
  closureEvidence: ClosureEvidence;
  isKinematicallyClosed: boolean;
  cadReadiness: 'none' | 'theoretically-verified' | 'ready-for-cad';
} {
  const flags = {
    topologyVerified: input.topologyVerified,
    rigidConstraintsSatisfied: input.rigidConstraintsSatisfied,
    loopConstraintsSatisfied: input.loopConstraintsSatisfied,
    collisionFree: input.collisionFree,
  };
  const baseEvidence = evidence(flags);
  const closureEvidence = baseEvidence === 'closed' && !input.residualClosed
    ? 'residuals-pass'
    : baseEvidence;
  const isKinematicallyClosed = closureEvidence === 'closed';
  const cadReadiness = input.metricMatched || isKinematicallyClosed
    ? 'theoretically-verified'
    : 'none';
  return { closureEvidence, isKinematicallyClosed, cadReadiness };
}

export function classifyClosureLayers(input: {
  topologyVerified: boolean;
  nonManifoldEdgeCount: number;
  rigidConstraintsSatisfied: boolean;
  loopConstraintsSatisfied: boolean;
  closureEvidence: ClosureEvidence;
  solver: Pick<SolverInfo, 'ok' | 'status'>;
}): ClosureLayers {
  const topologyClosed = input.topologyVerified && input.nonManifoldEdgeCount === 0;
  const geometryClosed = input.rigidConstraintsSatisfied && input.loopConstraintsSatisfied;
  const kinematicLoopClosed = input.closureEvidence === 'closed';
  let status: ClosureLayerStatus = 'unverified';
  let note = 'Assembly closure is unverified. A small residual is not a foldability proof.';
  if (input.solver.status === 'topological-interference') {
    status = 'topology-invalid';
    note = 'The declared assembly topology failed its pre-solve validation.';
  } else if (input.solver.status === 'geometry-mismatch') {
    status = 'topology-invalid';
    note = 'Heterogeneous q-triangles are not congruent after metric matching. 306-DOF LM was not run.';
  } else if (input.closureEvidence === 'closed') {
    status = 'residuals-pass';
    note = '3D LM closed: residualNorm and max endpoint < 1e-10. Metric Q=L_gap is retained.';
  } else if (input.solver.status === 'ready-for-cad') {
    status = 'theoretically-verified';
    note = 'Analytically Closed (Metric Matched). Q=L_gap at locked m. 306-DOF LM has not yet reached 1e-10.';
  } else if (input.nonManifoldEdgeCount > 0) {
    status = 'topology-invalid';
    note = `Non-manifold edges: ${input.nonManifoldEdgeCount}.`;
  } else if (
    !input.solver.ok
    && (
      input.solver.status === 'incompatible'
      || input.solver.status === 'max-iterations'
      || input.solver.status === 'overconstrained'
      || input.solver.status === 'constraint-violation'
      || input.solver.status === 'underdetermined'
      || input.solver.status === 'solver-failed'
      || input.solver.status === 'no-table'
      || input.solver.status === 'no-rim'
    )
  ) {
    status = 'solve-failed';
    note = `Solver status ${input.solver.status}. Constraints were not dropped to hide the residual.`;
  } else if (input.closureEvidence === 'residuals-pass' || geometryClosed) {
    status = 'residuals-pass';
    note = 'Geometry residuals passed. This is not a kinematic closed-loop certificate.';
  }
  return { topologyClosed, geometryClosed, kinematicLoopClosed, status, note };
}

function emitSingularity(report: JacobianSingularityReport): JacobianSingularityReport {
  if (report.singular) {
    console.info('Kinematic Singularity Reached', {
      conditionNumber: report.conditionNumber,
      sigmaMin: report.sigmaMin,
      sigmaMax: report.sigmaMax,
      rank: report.rank,
    });
  }
  return report;
}

function meanOfThetas(thetas: UnitTheta[]): number {
  if (thetas.length === 0) return 0;
  let s = 0;
  for (const th of thetas) s += (th[0] + th[1] + th[2]) / 3;
  return s / thetas.length;
}

function connectionResidualsMulti(
  table: ConnectionTable,
  lifteds: LiftedUnitRim[],
  poses: RigidPose[],
): number[] {
  const r: number[] = [];
  for (const c of table.connections) {
    if (c.kind === 'virtual') continue;
    const endsA = slotEndpoints(lifteds[c.unitA], c.slotA, false);
    const endsB = slotEndpoints(lifteds[c.unitB], c.slotB, false);
    if (!endsA || !endsB) continue;
    const a0 = applyPose(endsA.a, poses[c.unitA]);
    const a1 = applyPose(endsA.b, poses[c.unitA]);
    const b0 = applyPose(c.flip ? endsB.b : endsB.a, poses[c.unitB]);
    const b1 = applyPose(c.flip ? endsB.a : endsB.b, poses[c.unitB]);
    r.push(a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]);
    if (c.kind !== 'vertex-q') {
      r.push(a1[0] - b1[0], a1[1] - b1[1], a1[2] - b1[2]);
    }
    if (c.sharedQEdge) {
      const endA = slotEndpoints(lifteds[c.unitA], c.sharedQEdge.slotAEnd, false);
      const endB = slotEndpoints(lifteds[c.unitB], c.sharedQEdge.slotBEnd, false);
      if (!endA || !endB) continue;
      const pointA = applyPose(endA.a, poses[c.unitA]);
      const pointB = applyPose(endB.a, poses[c.unitB]);
      r.push(pointA[0] - pointB[0], pointA[1] - pointB[1], pointA[2] - pointB[2]);
    }
  }
  return r;
}

function assemblyResidualsMulti(
  table: ConnectionTable,
  lifteds: LiftedUnitRim[],
  poses: RigidPose[],
): number[] {
  return connectionResidualsMulti(table, lifteds, poses);
}

function packThetaPoseParams(table: ConnectionTable, thetas: UnitTheta[], poses: RigidPose[]): number[] {
  const p: number[] = [];
  for (const th of thetas) p.push(th[0], th[1], th[2]);
  for (let i = 1; i < poses.length; i++) {
    const so3 = { ...poses[i], rotation: stripTwoUnitCopy(poses[i].rotation, table, i) };
    const { t, r } = paramsFromPose(so3);
    p.push(t[0], t[1], t[2], r[0], r[1], r[2]);
  }
  return p;
}

function unpackThetaPoseParams(
  table: ConnectionTable,
  base: RigidPose[],
  p: number[],
): { thetas: UnitTheta[]; poses: RigidPose[] } {
  const n = table.unitCount;
  const thetas: UnitTheta[] = [];
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    thetas.push(clampUnitTheta([p[o] ?? 0, p[o + 1] ?? 0, p[o + 2] ?? 0]));
  }
  return {
    thetas,
    poses: unpackPoseParams(table, base, p.slice(n * 3)),
  };
}

function liftUnitCached(
  model: OrigamiModel,
  theta: UnitTheta,
  cache: Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>,
): { fold: FoldResult; lifted: LiftedUnitRim | null } {
  const key = `${theta[0].toFixed(8)},${theta[1].toFixed(8)},${theta[2].toFixed(8)}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const fold = foldUnitFromTheta(model, theta);
  const rim = extractUnitRim(model);
  const closureValid = !closureAuditFailureMessage(fold.closureAudit);
  const lifted = rim && closureValid ? liftUnitRim(model, rim, fold) : null;
  const entry = { fold, lifted };
  cache.set(key, entry);
  return entry;
}

function liftAllUnits(
  model: OrigamiModel,
  thetas: UnitTheta[],
  cache: Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>,
): { folds: FoldResult[]; lifteds: LiftedUnitRim[] } | null {
  const folds: FoldResult[] = [];
  const lifteds: LiftedUnitRim[] = [];
  for (const th of thetas) {
    const { fold, lifted } = liftUnitCached(model, th, cache);
    if (!lifted) return null;
    folds.push(fold);
    lifteds.push(lifted);
  }
  return { folds, lifteds };
}

function asymmetricJacobian(
  model: OrigamiModel,
  table: ConnectionTable,
  thetas: UnitTheta[],
  lifteds: LiftedUnitRim[],
  poses: RigidPose[],
  p: number[],
  r0: number[],
  cache: Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>,
): number[][] {
  const n = table.unitCount;
  const thetaCount = n * 3;
  const poseCount = Math.max(0, p.length - thetaCount);
  const J = Array.from({ length: r0.length }, () => new Array<number>(p.length).fill(0));
  const eps = 1e-5;
  for (let u = 0; u < n; u++) {
    for (let k = 0; k < 3; k++) {
      const col = u * 3 + k;
      const step = thetas[u][k] >= Math.PI - eps ? -eps : eps;
      const trial = thetas.map((th) => clampUnitTheta([...th] as UnitTheta));
      trial[u] = clampUnitTheta([
        trial[u][0] + (k === 0 ? step : 0),
        trial[u][1] + (k === 1 ? step : 0),
        trial[u][2] + (k === 2 ? step : 0),
      ]);
      const hit = liftUnitCached(model, trial[u], cache);
      if (!hit.lifted) continue;
      const perturbedLifteds = lifteds.slice();
      perturbedLifteds[u] = hit.lifted;
      const rj = assemblyResidualsMulti(table, perturbedLifteds, poses);
      for (let i = 0; i < r0.length; i++) J[i][col] = ((rj[i] ?? 0) - r0[i]) / step;
    }
  }
  for (let j = 0; j < poseCount; j++) {
    const col = thetaCount + j;
    const step = j % 6 < 3 ? 1e-5 : 1e-6;
    const plus = p.slice();
    const minus = p.slice();
    plus[col] += step;
    minus[col] -= step;
    const posesPlus = unpackThetaPoseParams(table, poses, plus).poses;
    const posesMinus = unpackThetaPoseParams(table, poses, minus).poses;
    const rPlus = assemblyResidualsMulti(table, lifteds, posesPlus);
    const rMinus = assemblyResidualsMulti(table, lifteds, posesMinus);
    for (let i = 0; i < r0.length; i++) {
      J[i][col] = ((rPlus[i] ?? 0) - (rMinus[i] ?? 0)) / (2 * step);
    }
  }
  return J;
}

function connectionDiagnosticMulti(
  rim: UnitRim | null,
  topology: ReturnType<typeof buildFaceTopology> | null,
  lifteds: LiftedUnitRim[],
  poses: RigidPose[],
  c: UnitConnection,
): ConnectionDiagnostic {
  const empty: ConnectionDiagnostic = {
    id: c.id,
    label: `U${c.unitA}.${c.slotA}↔U${c.unitB}.${c.slotB}`,
    kind: c.kind,
    source: c.source,
    endpointError: Infinity,
    lengthError: 0,
    directionError: 0,
    vertexError: Infinity,
    hingeGeometryStatus: c.kind === 'vertex-q' || c.kind === 'virtual' ? 'not-applicable' : 'missing-edge-ids',
    hingeFaceIds: null,
    hingeAxisError: null,
    currentHingeRad: null,
    referenceHingeRad: c.restHingeRad ?? null,
    targetHingeRad: null,
    hingeError: null,
    midpointGap: Infinity,
  };
  if (c.kind === 'virtual') {
    return { ...empty, endpointError: 0, vertexError: 0, midpointGap: 0 };
  }
  const endsA = slotEndpoints(lifteds[c.unitA], c.slotA, false);
  const endsB = slotEndpoints(lifteds[c.unitB], c.slotB, false);
  if (!endsA || !endsB) return empty;
  const a0 = applyPose(endsA.a, poses[c.unitA]);
  const a1 = applyPose(endsA.b, poses[c.unitA]);
  const b0 = applyPose(c.flip ? endsB.b : endsB.a, poses[c.unitB]);
  const b1 = applyPose(c.flip ? endsB.a : endsB.b, poses[c.unitB]);
  const e0 = dist(a0, b0);
  const qEdgeEndA = c.sharedQEdge
    ? slotEndpoints(lifteds[c.unitA], c.sharedQEdge.slotAEnd, false)
    : null;
  const qEdgeEndB = c.sharedQEdge
    ? slotEndpoints(lifteds[c.unitB], c.sharedQEdge.slotBEnd, false)
    : null;
  const qEdgePointA = qEdgeEndA ? applyPose(qEdgeEndA.a, poses[c.unitA]) : null;
  const qEdgePointB = qEdgeEndB ? applyPose(qEdgeEndB.a, poses[c.unitB]) : null;
  const e1 = c.sharedQEdge && qEdgePointA && qEdgePointB
    ? dist(qEdgePointA, qEdgePointB)
    : c.kind === 'vertex-q' ? 0 : dist(a1, b1);
  const endpointError = c.sharedQEdge
    ? Math.max(e0, e1)
    : c.kind === 'vertex-q' ? e0 : e0 + e1;
  const secondA = c.sharedQEdge && qEdgePointA ? qEdgePointA : a1;
  const secondB = c.sharedQEdge && qEdgePointB ? qEdgePointB : b1;
  const dA = normalise(sub(secondA, a0));
  const dB = normalise(sub(secondB, b0));
  const midA = scale(add(a0, secondA), 0.5);
  const midB = scale(add(b0, secondB), 0.5);
  const hinge = measureConnectionHinge(
    rim,
    topology,
    lifteds[c.unitA],
    lifteds[c.unitB],
    poses[c.unitA],
    poses[c.unitB],
    c,
    a0,
    a1,
    b0,
    b1,
  );
  const hingeError = hinge.currentAngle == null || c.restHingeRad == null
    ? null
    : Math.abs(wrapAngleRad(hinge.currentAngle - c.restHingeRad));
  return {
    id: c.id,
    label: empty.label,
    kind: c.kind,
    source: c.source,
    endpointError,
    lengthError: Math.abs(dist(a0, secondA) - dist(b0, secondB)),
    directionError: c.sharedQEdge
      ? 1 - dot(dA, dB)
      : c.kind === 'vertex-q' ? 0 : 1 - dot(dA, dB),
    vertexError: c.sharedQEdge ? Math.max(e0, e1) : e0,
    hingeGeometryStatus: hinge.status,
    hingeFaceIds: hinge.faceIds,
    hingeAxisError: hinge.axisError,
    currentHingeRad: hinge.currentAngle,
    referenceHingeRad: c.restHingeRad ?? null,
    targetHingeRad: null,
    hingeError,
    midpointGap: dist(midA, midB),
  };
}

function levenbergMarquardtAsymmetric(
  model: OrigamiModel,
  table: ConnectionTable,
  thetas0: UnitTheta[],
  poses0: RigidPose[],
  maxIter = 24,
): {
  table: ConnectionTable;
  poses: RigidPose[];
  thetas: UnitTheta[];
  lifteds: LiftedUnitRim[];
  folds: FoldResult[];
  dof: number;
  iterations: number;
  residualNorm: number;
  status: SolverStatus;
  jacobian: number[][];
  residuals: number[];
} {
  const n = table.unitCount;
  let poses = poses0.map((p) => ({
    rotation: [...p.rotation],
    translation: [...p.translation] as Vec3,
    center: [...p.center] as Vec3,
  }));
  let thetas = thetas0.map((th) => clampUnitTheta(th));
  let p = packThetaPoseParams(table, thetas, poses);
  const dof = p.length;
  const cache = new Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>();
  let liftedState = liftAllUnits(model, thetas, cache);
  if (!liftedState) {
    return {
      table,
      poses,
      thetas,
      lifteds: [],
      folds: [],
      dof,
      iterations: 0,
      residualNorm: Infinity,
      status: 'no-rim',
      jacobian: [],
      residuals: [],
    };
  }
  let r = assemblyResidualsMulti(table, liftedState.lifteds, poses);
  if (r.length === 0) {
    return {
      table,
      poses,
      thetas,
      lifteds: liftedState.lifteds,
      folds: liftedState.folds,
      dof,
      iterations: 0,
      residualNorm: 0,
      status: 'underdetermined',
      jacobian: [],
      residuals: r,
    };
  }
  let chi = residualNorm(r);
  let lambda = 1e-3;
  let iterations = 0;
  let lastJ: number[][] = [];
  let numericalFailure = false;
  for (let iter = 0; iter < maxIter; iter++) {
    iterations = iter + 1;
    if (chi < 1e-10 * Math.sqrt(r.length)) {
      return {
        table,
        poses,
        thetas,
        lifteds: liftedState.lifteds,
        folds: liftedState.folds,
        dof,
        iterations,
        residualNorm: chi,
        status: 'converged',
        jacobian: lastJ,
        residuals: r,
      };
    }
    const J = asymmetricJacobian(model, table, thetas, liftedState.lifteds, poses, p, r, cache);
    lastJ = J;
    const dim = p.length;
    const A = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
    const g = new Array<number>(dim).fill(0);
    for (let k = 0; k < r.length; k++) {
      for (let i = 0; i < dim; i++) {
        g[i] -= J[k][i] * r[k];
        for (let j = 0; j < dim; j++) A[i][j] += J[k][i] * J[k][j];
      }
    }
    for (let i = 0; i < dim; i++) A[i][i] += lambda;
    const dp = choleskySolve(A, g);
    if (!dp) {
      lambda *= 8;
      if (lambda > 1e8) {
        numericalFailure = true;
        break;
      }
      continue;
    }
    const pTry = p.map((v, i) => v + dp[i]);
    const unpacked = unpackThetaPoseParams(table, poses, pTry);
    const tryLift = liftAllUnits(model, unpacked.thetas, cache);
    if (!tryLift) {
      lambda *= 8;
      if (lambda > 1e8) {
        numericalFailure = true;
        break;
      }
      continue;
    }
    const rTry = assemblyResidualsMulti(table, tryLift.lifteds, unpacked.poses);
    const chiTry = residualNorm(rTry);
    if (chiTry < chi) {
      p = packThetaPoseParams(table, unpacked.thetas, unpacked.poses);
      poses = unpacked.poses;
      thetas = unpacked.thetas;
      liftedState = tryLift;
      r = rTry;
      chi = chiTry;
      lambda = Math.max(lambda / 3, 1e-9);
    } else {
      lambda *= 8;
      if (lambda > 1e8) break;
    }
  }
  const rank = jacobianSingularityReport(lastJ).rank;
  const status: SolverStatus = !Number.isFinite(chi)
    ? 'solver-failed'
    : rank < dof
      ? 'underdetermined'
      : numericalFailure
        ? 'solver-failed'
        : 'constraint-violation';
  return {
    table,
    poses,
    thetas,
    lifteds: liftedState.lifteds,
    folds: liftedState.folds,
    dof,
    iterations,
    residualNorm: chi,
    status,
    jacobian: lastJ,
    residuals: r,
  };
}

function buildPosedMultiFoldMesh(folds: FoldResult[], poses: RigidPose[]): AssemblyMesh {
  const safePoses = sanitizePoseList(poses, Math.max(folds.length, poses.length));
  if (folds.length === 0) {
    return { positions: new Float32Array(0), normals: new Float32Array(0), indices: new Uint32Array(0) };
  }
  const used = safePoses.slice(0, folds.length);
  const same = folds.every((f) => f === folds[0]);
  if (same) return buildPosedFoldMesh(folds[0], used);
  let vertexTotal = 0;
  let indexTotal = 0;
  for (const fold of folds) {
    vertexTotal += fold.positions.length / 3;
    indexTotal += fold.indices.length;
  }
  const positions = new Float32Array(vertexTotal * 3);
  const normals = new Float32Array(vertexTotal * 3);
  const indices = new Uint32Array(indexTotal);
  let vOff = 0;
  let iOff = 0;
  folds.forEach((fold, instanceIndex) => {
    const pose = used[instanceIndex];
    const reverse = applyMat3Det(pose.rotation) < 0;
    const vertexCount = fold.positions.length / 3;
    for (let v = 0; v < vertexCount; v++) {
      const source = v * 3;
      const target = (vOff + v) * 3;
      const p = applyPose(
        [fold.positions[source], fold.positions[source + 1], fold.positions[source + 2]],
        pose,
      );
      const n = normalise([
        pose.rotation[0] * fold.normals[source] + pose.rotation[1] * fold.normals[source + 1] + pose.rotation[2] * fold.normals[source + 2],
        pose.rotation[3] * fold.normals[source] + pose.rotation[4] * fold.normals[source + 1] + pose.rotation[5] * fold.normals[source + 2],
        pose.rotation[6] * fold.normals[source] + pose.rotation[7] * fold.normals[source + 1] + pose.rotation[8] * fold.normals[source + 2],
      ]);
      positions[target] = p[0];
      positions[target + 1] = p[1];
      positions[target + 2] = p[2];
      normals[target] = reverse ? -n[0] : n[0];
      normals[target + 1] = reverse ? -n[1] : n[1];
      normals[target + 2] = reverse ? -n[2] : n[2];
    }
    for (let i = 0; i + 2 < fold.indices.length; i += 3) {
      const a = fold.indices[i] + vOff;
      const b = fold.indices[i + 1] + vOff;
      const c = fold.indices[i + 2] + vOff;
      if (reverse) {
        indices[iOff + i] = a;
        indices[iOff + i + 1] = c;
        indices[iOff + i + 2] = b;
      } else {
        indices[iOff + i] = a;
        indices[iOff + i + 1] = b;
        indices[iOff + i + 2] = c;
      }
    }
    vOff += vertexCount;
    iOff += fold.indices.length;
  });
  return sanitizeMesh({ positions, normals, indices });
}

function interUnitCollisionsMulti(
  folds: FoldResult[],
  poses: RigidPose[],
  thickness: number,
  table?: ConnectionTable,
): { pairCount: number; hasCollision: boolean } {
  const half = Math.max(thickness, 0) / 2;
  const slab = 1.55 * half + 1e-4;
  const connected = new Set<string>();
  for (const c of table?.connections ?? []) {
    if (c.kind === 'virtual') continue;
    connected.add(c.unitA < c.unitB ? `${c.unitA}-${c.unitB}` : `${c.unitB}-${c.unitA}`);
  }
  let pairCount = 0;
  const posed = folds.map((fold, i) => fold.facePanels.map((p) => posePanel(p, poses[i])));
  for (let ia = 0; ia < posed.length; ia++) {
    for (let ib = ia + 1; ib < posed.length; ib++) {
      const mated = connected.has(`${ia}-${ib}`);
      if (table?.unitCount === 2 && mated) continue;
      const k = mated ? 0 : 0.39;
      for (const a of posed[ia]) {
        for (const b of posed[ib]) {
          const d = dist(a.centroid, b.centroid);
          const minR = Math.min(a.inPlaneRadius, b.inPlaneRadius);
          if (d < 2 * half + k * minR + slab) pairCount += 1;
        }
      }
    }
  }
  return { pairCount, hasCollision: pairCount > 0 };
}

function designSideLength(lifted: LiftedUnitRim): number {
  return (
    dist(lifted.p[0], lifted.p[1])
    + dist(lifted.p[1], lifted.p[2])
    + dist(lifted.p[2], lifted.p[0])
  ) / 3;
}

function seedVertexPoses(facePoses: RigidPose[], verts: Vec3[]): RigidPose[] {
  const radius = facePoses.reduce((s, p) => s + hypot3(p.translation), 0) / Math.max(facePoses.length, 1);
  return verts.map((dir) => ({
    rotation: rotationFromTo([0, 0, 1], dir),
    translation: scale(dir, Math.max(radius, 1e-6)),
    center: [0, 0, 0] as Vec3,
  }));
}

function pushPointResidual(r: number[], a: Vec3, b: Vec3): void {
  r.push(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function outerEndpoint(ends: { a: Vec3; b: Vec3 }, q: Vec3): Vec3 {
  return dist(ends.a, q) >= dist(ends.b, q) ? ends.a : ends.b;
}

function mixedResiduals(
  _table: ConnectionTable,
  faceLifteds: LiftedUnitRim[],
  facePoses: RigidPose[],
  pentaFrames: PentagonalSlotFrame[],
  vertexPoses: RigidPose[],
  bonds: VertexFaceBond[],
): number[] {
  const r: number[] = [];
  for (const b of bonds) {
    const lifted = faceLifteds[b.face];
    const frame = pentaFrames[b.vertex];
    const poseF = facePoses[b.face];
    const poseV = vertexPoses[b.vertex];
    if (!lifted || !frame || !poseF || !poseV) continue;
    const triQ = lifted.q[b.faceCorner];
    const pentaQ = frame.q[b.vertexRay];
    const triA = slotEndpoints(lifted, b.faceA, false);
    const pentaA = pentaSlotEnds(frame, b.vertexA);
    const triB = slotEndpoints(lifted, b.faceB, false);
    const pentaB = pentaSlotEnds(frame, b.vertexB);
    if (triA && pentaA && triB && pentaB) {
      pushPointResidual(r, applyPose(triQ, poseF), applyPose(pentaQ, poseV));
      pushPointResidual(
        r,
        applyPose(outerEndpoint(triA, triQ), poseF),
        applyPose(outerEndpoint(pentaA, pentaQ), poseV),
      );
      pushPointResidual(
        r,
        applyPose(outerEndpoint(triB, triQ), poseF),
        applyPose(outerEndpoint(pentaB, pentaQ), poseV),
      );
    }
  }
  return r;
}

function refineTriangleThetaToTargets(
  model: OrigamiModel,
  base: UnitTheta,
  localOrder: number[],
  targetQs: Vec3[],
  cache: Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>,
): UnitTheta {
  let theta = clampUnitTheta(base);
  const pairResiduals = (th: UnitTheta): number[] | null => {
    const hit = liftUnitCached(model, th, cache);
    if (!hit.lifted) return null;
    const r: number[] = [];
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) {
        const a = localOrder[i] ?? i;
        const b = localOrder[j] ?? j;
        const qa = hit.lifted.q[a];
        const qb = hit.lifted.q[b];
        if (!qa || !qb || !targetQs[i] || !targetQs[j]) continue;
        r.push(dist(qa, qb) - dist(targetQs[i], targetQs[j]));
      }
    }
    return r;
  };
  let r = pairResiduals(theta);
  if (!r) return theta;
  let chi = residualNorm(r);
  const eps = 1e-4;
  for (let iter = 0; iter < 8; iter++) {
    if (chi < 1e-10) break;
    const J: number[][] = r.map(() => [0, 0, 0]);
    for (let k = 0; k < 3; k++) {
      const trial = clampUnitTheta([
        theta[0] + (k === 0 ? eps : 0),
        theta[1] + (k === 1 ? eps : 0),
        theta[2] + (k === 2 ? eps : 0),
      ]);
      const rj = pairResiduals(trial);
      if (!rj) continue;
      for (let i = 0; i < r.length; i++) J[i][k] = ((rj[i] ?? 0) - r[i]) / eps;
    }
    const jtJ: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const jtr = [0, 0, 0];
    for (let i = 0; i < r.length; i++) {
      for (let j = 0; j < 3; j++) {
        jtr[j] += J[i][j] * r[i];
        for (let k = 0; k < 3; k++) jtJ[j][k] += J[i][j] * J[i][k];
      }
    }
    const A = jtJ.map((row, i) => row.map((v, k) => v + (i === k ? 1e-4 : 0)));
    const step = choleskySolve(A, jtr.map((v) => -v));
    if (!step) break;
    const next = clampUnitTheta([theta[0] + step[0], theta[1] + step[1], theta[2] + step[2]]);
    const rTry = pairResiduals(next);
    if (!rTry) break;
    const chiTry = residualNorm(rTry);
    if (chiTry < chi) {
      theta = next;
      r = rTry;
      chi = chiTry;
    }
  }
  return theta;
}

function scaleLiftedRim(rim: LiftedUnitRim, kappa: number): LiftedUnitRim {
  if (Math.abs(kappa - 1) < 1e-15) return rim;
  const c = scale(add(add(rim.p[0], rim.p[1]), rim.p[2]), 1 / 3);
  const map = (p: Vec3): Vec3 => add(c, scale(sub(p, c), kappa));
  return {
    q: [map(rim.q[0]), map(rim.q[1]), map(rim.q[2])],
    p: [map(rim.p[0]), map(rim.p[1]), map(rim.p[2])],
    edges: rim.edges.map((e) => {
      const a = map(e.a);
      const b = map(e.b);
      return { ...e, a, b, mid: scale(add(a, b), 0.5), dir: sub(b, a), len: dist(a, b) };
    }),
    angles: rim.angles,
  };
}

function remapBondSlots(bond: VertexFaceBond, faceCorner: number, ray: number): VertexFaceBond {
  const faceIndex = ((faceCorner % 3 + 3) % 3) as 0 | 1 | 2;
  const fi = (faceIndex + 1) as 1 | 2 | 3;
  const vertexRay = ((ray % 5 + 5) % 5) as 0 | 1 | 2 | 3 | 4;
  const vi = (vertexRay + 1) as 1 | 2 | 3 | 4 | 5;
  return {
    ...bond,
    faceCorner: faceIndex,
    faceSlot: (`q${fi}`) as VertexFaceBond['faceSlot'],
    faceA: (`a${fi}`) as VertexFaceBond['faceA'],
    faceB: (`b${fi}`) as VertexFaceBond['faceB'],
    vertexRay,
    vertexSlot: (`q${vi}`) as VertexFaceBond['vertexSlot'],
    vertexA: (`a${vi}`) as VertexFaceBond['vertexA'],
    vertexB: (`b${vi}`) as VertexFaceBond['vertexB'],
  };
}

function prefoldHeterogeneousSeed(
  model: OrigamiModel,
  allocation: TopologyAllocation,
  omegaT: number,
  side: number,
  metric: IcosahedralMetric,
): {
  faceThetas: UnitTheta[];
  pentaThetas: PentaTheta[];
  facePoses: RigidPose[];
  vertexPoses: RigidPose[];
  bonds: VertexFaceBond[];
  sandwichMaxResidual: number;
  icosahedralSeedApplied: boolean;
  congruence: CongruenceReport | null;
  metric: IcosahedralMetric;
} {
  const nFace = allocation.faceCount;
  const nVert = allocation.fiveValentVertexCount;
  const baseTri = driveToDihedrals(omegaT);
  const alphaPenta = Number.isFinite(metric.alphaPenta) ? metric.alphaPenta : alphaC(omegaT);
  const basePenta = drivePentaDihedrals(alphaPenta);
  const faceThetas = Array.from({ length: nFace }, () => baseTri);
  const pentaThetas = Array.from({ length: nVert }, () => basePenta);
  const origin: Vec3 = [0, 0, 0];
  const identity: RigidPose = { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: origin, center: origin };
  const field = icosahedronFrameField(side);
  const penta0 = foldPentagonFromTheta(side, basePenta, metric.deltaStar);
  const skeleton = icosahedralQSkeleton(metric.L_gap);
  const unitQs = analyticTriangleQs(side, alphaC(omegaT), metric.gamma);
  const cyclicFit = (local: Vec3[], targets: Vec3[]): {
    pose: RigidPose;
    residual: number;
    targetToLocal: number[];
  } => {
    let best = { pose: identity, residual: Infinity, targetToLocal: [] as number[] };
    const n = Math.min(local.length, targets.length);
    if (n < 3) return best;
    for (const reversed of [false, true]) {
      const orderedIndices = Array.from({ length: n }, (_, i) => reversed ? n - 1 - i : i);
      for (let shift = 0; shift < n; shift++) {
        const targetToLocal = Array.from({ length: n }, (_, i) => orderedIndices[(i + shift) % n] ?? 0);
        const src = targetToLocal.map((index) => local[index] ?? origin);
        const fit = kabschAlign(src, targets.slice(0, n));
        if (fit.residual < best.residual) {
          best = {
            pose: { rotation: fit.rotation, translation: fit.translation, center: origin },
            residual: fit.residual,
            targetToLocal,
          };
        }
      }
    }
    return best;
  };
  const assigned = bindSkeletonToField(skeleton, field);
  const assignedTriangles = assigned.triangles;
  const assignedPentagons = assigned.pentagons;
  const gapQs: Vec3[][] = Array.from({ length: nFace }, () => []);
  const rawFacePoses: RigidPose[] = [];
  const faceTargetToLocal: number[][] = Array.from({ length: nFace }, () => [0, 1, 2]);
  let sandwichMaxResidual = 0;
  for (let f = 0; f < nFace; f++) {
    const targetQs = assignedTriangles[f] ?? [];
    gapQs[f] = targetQs;
    const localQs = [0, 1, 2].map((i) => unitQs[i] ?? origin);
    let pose: RigidPose = radialPose(field.faceCenters[f] ?? origin);
    if (targetQs.length >= 3) {
      const fit = cyclicFit(localQs, targetQs);
      pose = fit.pose;
      faceTargetToLocal[f] = fit.targetToLocal;
      if (fit.residual > sandwichMaxResidual) sandwichMaxResidual = fit.residual;
    }
    rawFacePoses.push(pose);
  }
  const rawVertexPoses: RigidPose[] = [];
  const pentaTargetToLocal: number[][] = Array.from({ length: nVert }, () => [0, 1, 2, 3, 4]);
  for (let v = 0; v < nVert; v++) {
    const targets = assignedPentagons[v] ?? [];
    const fit = targets.length >= 3
      ? cyclicFit([...penta0.q], targets)
      : { pose: identity, residual: Infinity, targetToLocal: [] };
    if (fit.targetToLocal.length === 5) pentaTargetToLocal[v] = fit.targetToLocal;
    rawVertexPoses.push(fit.residual < 1e6 ? fit.pose : analyticPentagonVertexPose(
      field.vertices[v] ?? origin,
      field.faceCenters[(allocation.units.find((u) => u.role === 'vertex' && u.index === v)?.incident[0]) ?? 0] ?? origin,
    ));
    if (fit.residual < 1e6 && fit.residual > sandwichMaxResidual) sandwichMaxResidual = fit.residual;
  }
  const facePoses = ensureSpreadPoses(rawFacePoses, field.faceCenters);
  const vertexPoses = ensureSpreadPoses(rawVertexPoses, field.vertices);
  const mappingTolerance = 1e-6 * Math.max(side, 1);
  const bonds = allocation.vertexFaceBonds.map((b) => {
    const triTargets = assignedTriangles[b.face] ?? [];
    const pentaTargets = assignedPentagons[b.vertex] ?? [];
    let faceTarget = -1;
    let vertexTarget = -1;
    let bestD = Infinity;
    for (let i = 0; i < triTargets.length; i++) {
      for (let j = 0; j < pentaTargets.length; j++) {
        const d = dist(triTargets[i] ?? origin, pentaTargets[j] ?? origin);
        if (d < bestD) {
          bestD = d;
          faceTarget = i;
          vertexTarget = j;
        }
      }
    }
    const faceCorner = faceTargetToLocal[b.face]?.[faceTarget];
    const vertexRay = pentaTargetToLocal[b.vertex]?.[vertexTarget];
    if (bestD > mappingTolerance || faceCorner == null || vertexRay == null) {
      throw new Error(`Could not preserve skeleton incidence for face ${b.face}, vertex ${b.vertex}.`);
    }
    return remapBondSlots(b, faceCorner, vertexRay);
  });
  return {
    faceThetas,
    pentaThetas,
    facePoses,
    vertexPoses,
    bonds,
    sandwichMaxResidual,
    icosahedralSeedApplied: true,
    congruence: metric.congruence,
    metric,
  };
}

function packMixed(
  faceThetas: UnitTheta[],
  pentaThetas: PentaTheta[],
  facePoses: RigidPose[],
  vertexPoses: RigidPose[],
): number[] {
  const p: number[] = [];
  for (const th of faceThetas) p.push(th[0], th[1], th[2]);
  for (const th of pentaThetas) p.push(th[0], th[1], th[2], th[3], th[4]);
  for (let i = 1; i < facePoses.length; i++) {
    const pr = paramsFromPose(facePoses[i]);
    p.push(pr.t[0], pr.t[1], pr.t[2], pr.r[0], pr.r[1], pr.r[2]);
  }
  for (const pose of vertexPoses) {
    const pr = paramsFromPose(pose);
    p.push(pr.t[0], pr.t[1], pr.t[2], pr.r[0], pr.r[1], pr.r[2]);
  }
  return p;
}

function unpackMixed(
  p: number[],
  _faceCount: number,
  _vertexCount: number,
  faceThetas0: UnitTheta[],
  pentaThetas0: PentaTheta[],
  facePoses0: RigidPose[],
  vertexPoses0: RigidPose[],
): {
  faceThetas: UnitTheta[];
  pentaThetas: PentaTheta[];
  facePoses: RigidPose[];
  vertexPoses: RigidPose[];
} {
  let o = 0;
  const faceThetas = faceThetas0.map((th) => {
    const next = clampUnitTheta([p[o] ?? th[0], p[o + 1] ?? th[1], p[o + 2] ?? th[2]]);
    o += 3;
    return next;
  });
  const pentaThetas = pentaThetas0.map((th) => {
    const next = [
      p[o] ?? th[0], p[o + 1] ?? th[1], p[o + 2] ?? th[2], p[o + 3] ?? th[3], p[o + 4] ?? th[4],
    ] as PentaTheta;
    o += 5;
    return next;
  });
  const facePoses = facePoses0.map((pose, i) => {
    if (i === 0) return pose;
    const t: Vec3 = [p[o] ?? 0, p[o + 1] ?? 0, p[o + 2] ?? 0];
    const r: Vec3 = [p[o + 3] ?? 0, p[o + 4] ?? 0, p[o + 5] ?? 0];
    o += 6;
    return poseFromParams(pose.center, t, r);
  });
  const vertexPoses = vertexPoses0.map((pose) => {
    const t: Vec3 = [p[o] ?? 0, p[o + 1] ?? 0, p[o + 2] ?? 0];
    const r: Vec3 = [p[o + 3] ?? 0, p[o + 4] ?? 0, p[o + 5] ?? 0];
    o += 6;
    return poseFromParams(pose.center, t, r);
  });
  return { faceThetas, pentaThetas, facePoses, vertexPoses };
}

function appendPentagonMesh(
  base: AssemblyMesh,
  frames: PentagonalSlotFrame[],
  poses: RigidPose[],
): AssemblyMesh {
  let extraV = 0;
  let extraI = 0;
  for (const frame of frames) {
    extraV += 10;
    extraI += 8 * 3;
  }
  const positions = new Float32Array(base.positions.length + extraV * 3);
  const normals = new Float32Array(base.normals.length + extraV * 3);
  const indices = new Uint32Array(base.indices.length + extraI);
  positions.set(base.positions);
  normals.set(base.normals);
  indices.set(base.indices);
  let vOff = base.positions.length / 3;
  let iOff = base.indices.length;
  frames.forEach((frame, i) => {
    const pose = sanitizePose(poses[i]);
    const pts = [...frame.p, ...frame.q].map((pt) => applyPose(pt, pose));
    const n = normalise(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0])));
    for (let k = 0; k < 10; k++) {
      const o = (vOff + k) * 3;
      positions[o] = pts[k][0];
      positions[o + 1] = pts[k][1];
      positions[o + 2] = pts[k][2];
      normals[o] = n[0];
      normals[o + 1] = n[1];
      normals[o + 2] = n[2];
    }
    const tris = [
      [0, 1, 2], [0, 2, 3], [0, 3, 4],
      [0, 5, 1], [1, 6, 2], [2, 7, 3], [3, 8, 4], [4, 9, 0],
    ];
    for (const t of tris) {
      indices[iOff] = vOff + t[0];
      indices[iOff + 1] = vOff + t[1];
      indices[iOff + 2] = vOff + t[2];
      iOff += 3;
    }
    vOff += 10;
  });
  return sanitizeMesh({ positions, normals, indices });
}

function levenbergMarquardtHeterogeneous(
  model: OrigamiModel,
  table: ConnectionTable,
  allocation: TopologyAllocation,
  faceThetas0: UnitTheta[],
  pentaThetas0: PentaTheta[],
  facePoses0: RigidPose[],
  vertexPoses0: RigidPose[],
  side: number,
  maxIter = 8,
  deltaStar = DEFAULT_STAR_DEPTH,
  kappa = 1,
  gamma?: number,
): {
  faceThetas: UnitTheta[];
  pentaThetas: PentaTheta[];
  facePoses: RigidPose[];
  vertexPoses: RigidPose[];
  faceLifteds: LiftedUnitRim[];
  faceFolds: FoldResult[];
  pentaFrames: PentagonalSlotFrame[];
  iterations: number;
  residualNorm: number;
  residuals: number[];
  jacobian: number[][];
  status: SolverStatus;
  dof: number;
} {
  const bonds = allocation.vertexFaceBonds;
  const vertexCount = allocation.fiveValentVertexCount;
  let faceThetas = faceThetas0.map((th) => clampUnitTheta(th));
  let pentaThetas = pentaThetas0.map((th) => th);
  let facePoses = facePoses0.map((p) => ({
    rotation: [...p.rotation],
    translation: [...p.translation] as Vec3,
    center: [...p.center] as Vec3,
  }));
  let vertexPoses = vertexPoses0.map((p) => ({
    rotation: [...p.rotation],
    translation: [...p.translation] as Vec3,
    center: [...p.center] as Vec3,
  }));
  const cache = new Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>();
  const liftFaces = (thetas: UnitTheta[]) => {
    if (gamma != null && Number.isFinite(gamma) && gamma > 0) {
      const lifteds = thetas.map((th) => scaleLiftedRim(analyticLiftedRim(side, th, gamma), kappa));
      const folds = thetas.map((th) => {
        const mesh = analyticTriangleMesh(side, th, gamma);
        return {
          positions: mesh.positions,
          normals: mesh.normals,
          indices: mesh.indices,
          faceIds: [] as string[],
          faceRanges: [] as FoldResult['faceRanges'],
          vertexPositions: new Map(),
          creaseEndpoints: new Map(),
          facePanels: [] as FacePanelInfo[],
        } satisfies FoldResult;
      });
      return { folds, lifteds };
    }
    const state = liftAllUnits(model, thetas, cache);
    if (!state) return null;
    return { folds: state.folds, lifteds: state.lifteds.map((rim) => scaleLiftedRim(rim, kappa)) };
  };
  let liftedState = liftFaces(faceThetas);
  if (!liftedState) {
    return {
      faceThetas,
      pentaThetas,
      facePoses,
      vertexPoses,
      faceLifteds: [],
      faceFolds: [],
      pentaFrames: [],
      iterations: 0,
      residualNorm: Infinity,
      residuals: [],
      jacobian: [],
      status: 'no-rim',
      dof: 0,
    };
  }
  let pentaFrames = pentaThetas.map((th) => foldPentagonFromTheta(side, th, deltaStar));
  let p = packMixed(faceThetas, pentaThetas, facePoses, vertexPoses);
  const dof = p.length;
  let r = mixedResiduals(table, liftedState.lifteds, facePoses, pentaFrames, vertexPoses, bonds);
  let chi = residualNorm(r);
  let lambda = 1e-3;
  let iterations = 0;
  let lastJ: number[][] = [];
  const evalAt = (params: number[]) => {
    const u = unpackMixed(params, table.unitCount, vertexCount, faceThetas, pentaThetas, facePoses, vertexPoses);
    const faces = liftFaces(u.faceThetas);
    if (!faces) return null;
    const pentas = u.pentaThetas.map((th) => foldPentagonFromTheta(side, th, deltaStar));
    return {
      ...u,
      faces,
      pentas,
      residuals: mixedResiduals(table, faces.lifteds, u.facePoses, pentas, u.vertexPoses, bonds),
    };
  };
  for (let iter = 0; iter < maxIter; iter++) {
    iterations = iter + 1;
    if (chi < 1e-12) break;
    const J: number[][] = r.map(() => new Array<number>(dof).fill(0));
    const eps = 1e-5;
    const faceThetaCount = faceThetas.length * 3;
    const pentaThetaCount = pentaThetas.length * 5;
    const fillCol = (col: number, rj: number[]) => {
      for (let i = 0; i < r.length; i++) J[i][col] = ((rj[i] ?? 0) - r[i]) / eps;
    };
    for (let u = 0; u < faceThetas.length; u++) {
      for (let k = 0; k < 3; k++) {
        const trial = faceThetas.map((th) => clampUnitTheta([...th] as UnitTheta));
        trial[u] = clampUnitTheta([
          trial[u][0] + (k === 0 ? eps : 0),
          trial[u][1] + (k === 1 ? eps : 0),
          trial[u][2] + (k === 2 ? eps : 0),
        ]);
        const hit = liftFaces(trial);
        if (!hit) continue;
        fillCol(u * 3 + k, mixedResiduals(table, hit.lifteds, facePoses, pentaFrames, vertexPoses, bonds));
      }
    }
    for (let v = 0; v < pentaThetas.length; v++) {
      for (let k = 0; k < 5; k++) {
        const trial = [...pentaThetas[v]] as PentaTheta;
        trial[k] = Math.min(Math.PI, trial[k] + eps);
        const frames = pentaFrames.slice();
        frames[v] = foldPentagonFromTheta(side, trial, deltaStar);
        fillCol(faceThetaCount + v * 5 + k, mixedResiduals(table, liftedState.lifteds, facePoses, frames, vertexPoses, bonds));
      }
    }
    for (let j = faceThetaCount + pentaThetaCount; j < dof; j++) {
      const trial = p.slice();
      trial[j] += eps;
      const u = unpackMixed(trial, table.unitCount, vertexCount, faceThetas, pentaThetas, facePoses, vertexPoses);
      fillCol(j, mixedResiduals(table, liftedState.lifteds, u.facePoses, pentaFrames, u.vertexPoses, bonds));
    }
    lastJ = J;
    const jtJ: number[][] = Array.from({ length: dof }, () => new Array<number>(dof).fill(0));
    const jtr = new Array<number>(dof).fill(0);
    for (let i = 0; i < r.length; i++) {
      for (let j = 0; j < dof; j++) {
        jtr[j] += J[i][j] * r[i];
        for (let k = 0; k < dof; k++) jtJ[j][k] += J[i][j] * J[i][k];
      }
    }
    const columnScales = Array.from({ length: dof }, (_, j) => {
      const norm = Math.sqrt(Math.max(jtJ[j]?.[j] ?? 0, 0));
      return norm > 1e-12 && Number.isFinite(norm) ? norm : 1;
    });
    let accepted = false;
    for (let attempt = 0; attempt < 4; attempt++) {
      const A = jtJ.map((row, i) => row.map((v, k) =>
        v / (columnScales[i]! * columnScales[k]!) + (i === k ? lambda : 0),
      ));
      const scaledStep = choleskySolve(A, jtr.map((v, i) => -v / columnScales[i]!));
      if (!scaledStep) {
        lambda *= 8;
        continue;
      }
      const step = scaledStep.map((v, i) => v / columnScales[i]!);
      const trialP = p.map((v, i) => v + step[i]);
      const hit = evalAt(trialP);
      if (!hit) {
        lambda *= 8;
        continue;
      }
      const chiTry = residualNorm(hit.residuals);
      if (chiTry < chi) {
        p = trialP;
        faceThetas = hit.faceThetas;
        pentaThetas = hit.pentaThetas;
        facePoses = hit.facePoses;
        vertexPoses = hit.vertexPoses;
        liftedState = hit.faces;
        pentaFrames = hit.pentas;
        r = hit.residuals;
        chi = chiTry;
        lambda = Math.max(lambda / 3, 1e-9);
        accepted = true;
        break;
      }
      lambda *= 8;
    }
    if (!accepted && lambda > 1e8) break;
  }
  return {
    faceThetas,
    pentaThetas,
    facePoses,
    vertexPoses,
    faceLifteds: liftedState.lifteds,
    faceFolds: liftedState.folds,
    pentaFrames,
    iterations,
    residualNorm: chi,
    residuals: r,
    jacobian: lastJ,
    status: chi < DIAG_TOL.point * 10 * Math.sqrt(Math.max(r.length, 1)) ? 'converged' : 'max-iterations',
    dof,
  };
}

export function solveRigidAssembly(opts: {
  model: OrigamiModel;
  unitCount: ReschUnitCount;
  omegaT: number;
  table?: ConnectionTable;
  initPoses?: RigidPose[] | null;
  sourceCreaseLines?: Float32Array;
  /** Exact local fold sample used for point-seeded multi-unit preview, not a closure proof. */
  foldPoseOverride?: FoldResult;
  /** Fixed template correspondence carried from the preceding path sample. */
  referenceQPointOrders?: readonly (readonly number[])[];
  /** When true, 5-valent vertices receive PentagonalReschUnit and 20U LM is unlocked. */
  heterogeneous?: boolean;
}): AssemblySolveResult {
  const { model, unitCount } = opts;
  let table = opts.table ?? snapshotGreedyConnectionTable(model, unitCount, 0, 0);
  const allocation = orchestrateTopology(unitCount, { injectPentagons: Boolean(opts.heterogeneous) });
  const applyMixed = Boolean(opts.heterogeneous) && allocation.injectedPentagons;
  const interference = NO_TOPOLOGICAL_INTERFERENCE;
  let omegaT = clampOmegaT(opts.omegaT);
  const configuredPointCount = model.assemblyPointCount ?? model.reschUnit().rimRayCount;
  const rim = extractUnitRim(model);
  const pointSeedOnly = opts.foldPoseOverride !== undefined
    || table.pointContactLoop !== undefined
    || table.pointContactNetwork !== undefined
    || model.assemblyContactPairing?.pointPairs !== undefined
    || model.assemblyPointCount != null
    || !model.validatedAnalyticRttUnitSource()
    || !rim
    || configuredPointCount !== 3
    || model.reschUnitKind !== 'triangular';
  const analyticPointLoopDrive = (table.pointContactLoop !== undefined || table.pointContactNetwork !== undefined)
    && opts.foldPoseOverride === undefined
    && rim !== null
    && configuredPointCount === 3
    && model.reschUnitKind === 'triangular'
    && model.validatedAnalyticRttUnitSource() !== null
    && model.isHomogeneousTriangularResch();
  const seeded = pointSeedOnly
    ? analyticPointLoopDrive
      ? { fold: foldUnitKinematic(model, omegaT), lifted: null }
      : {
        fold: opts.foldPoseOverride
          ?? foldTo3D(model, Math.max(0.01, Math.min(0.99, omegaT / Math.PI))),
        lifted: null,
      }
    : liftAtDrive(model, omegaT);
  const fold0 = seeded.fold;
  const lifted0 = seeded.lifted;
  const unit = diagnoseUnit(model, omegaT);
  const emptyMesh: AssemblyMesh = {
    positions: new Float32Array(0),
    normals: new Float32Array(0),
    indices: new Uint32Array(0),
  };

  const fail = (
    status: SolverStatus,
    message: string,
    poses: RigidPose[],
    extra?: {
      ok?: boolean;
      cadReadiness?: GeometryDiagnostics['cadReadiness'];
      metric?: IcosahedralMetric;
      pointAssembly?: PointAssemblyClosureInspection;
    },
  ): AssemblySolveResult => {
    const pointAssembly = extra?.pointAssembly;
    const pointContactsClosed = pointAssembly?.pointContactsClosed === true;
    const closureEvidence: ClosureEvidence = pointContactsClosed ? 'residuals-pass' : 'none';
    const safePoses = sanitizePoseList(poses, poses.length);
    const mesh = safePoses.length && fold0.positions.length >= 9
      ? buildPosedFoldMesh(fold0, safePoses)
      : emptyMesh;
    const topo = inspectMesh(mesh);
    const fullContactCount = model.assemblyPointCount ?? model.reschUnit().rimRayCount;
    const hasCompleteTwoUnitContactMap = unitCount !== 2 || table.connections.length === fullContactCount;
    const seedTopologyVerified = status === 'point-seeded'
      && table.verification === 'verified'
      && !table.pointContactSeed
      && hasCompleteTwoUnitContactMap;
    const solver: SolverInfo = {
      status,
      ok: extra?.ok ?? false,
      iterations: 0,
      residualNorm: pointAssembly?.rmsContactResidual ?? Infinity,
      dof: pointAssembly?.rigidBodyDof ?? Math.max(0, unitCount - 1) * 6 + 1,
      residualCount: (pointAssembly?.contactCount ?? 0) * 3,
      message,
      continuationSteps: 0,
    };
    const diagnostics: GeometryDiagnostics = {
      unit,
      table,
      connections: [],
      maxEndpointError: pointAssembly?.maxContactResidual ?? Infinity,
      maxLengthError: Infinity,
      meanEndpointError: pointAssembly?.rmsContactResidual ?? Infinity,
      maxDirectionError: Infinity,
      maxVertexError: pointAssembly?.maxContactResidual ?? Infinity,
      maxHingeError: null,
      loopResidual: Infinity,
      unitCollision: { hasCollision: false, creaseWarningCount: 0, panelCollisionFaceCount: 0 },
      interUnitCollision: { pairCount: 0, hasCollision: false },
      ...topo,
      topologyVerified: seedTopologyVerified,
      rigidConstraintsSatisfied: pointContactsClosed,
      loopConstraintsSatisfied: false,
      collisionFree: false,
      closureEvidence,
      squareHole: {
        defined: false,
        reason: 'Four hole vertices are not defined in code or available paper geometry.',
      },
      solver,
      isKinematicallyClosed: false,
      closureLayers: classifyClosureLayers({
        topologyVerified: seedTopologyVerified,
        nonManifoldEdgeCount: topo.nonManifoldEdgeCount,
        rigidConstraintsSatisfied: pointContactsClosed,
        loopConstraintsSatisfied: false,
        closureEvidence,
        solver: { status, ok: false },
      }),
      se3LoopResidual: Infinity,
      omegaRigid: checkRigidClosureOmega(unitCount),
      topologicalInterference: interference,
      topologyAllocation: allocation,
      heterogeneousApplied: applyMixed,
      pointAssembly,
      singularity: pointAssembly?.jacobian ?? null,
      cadReadiness: extra?.cadReadiness ?? 'none',
      metricKappa: extra?.metric?.kappa,
      gapSide: extra?.metric?.L_gap,
      coreGamma: extra?.metric?.gamma,
      starDepth: extra?.metric?.deltaStar,
    };
    return {
      poses: safePoses,
      table,
      diagnostics,
      mesh,
      creaseLines: opts.sourceCreaseLines && safePoses.length
        ? buildPosedLineSegments(opts.sourceCreaseLines, safePoses)
        : new Float32Array(0),
    };
  };

  const closureFailure = closureAuditFailureMessage(fold0.closureAudit);
  if (closureFailure) {
    return fail(
      'incompatible',
      closureFailure,
      [],
    );
  }

  if (
    !rim
    || !lifted0
    || (pointSeedOnly && unitCount > 2
      && (table.pointContactLoop !== undefined || table.pointContactNetwork !== undefined))
  ) {
    const orderedQPointIds = extractAssemblyQPointIds(model);
    const canOptimizeExplicitPointSeed = table.pointContactSeed === true
      && table.connections.length > 0
      && inspectConnectionGraph(table).connected
      && orderedQPointIds?.length === 4;
    if (
      !table.pointContactLoop
      && !table.pointContactNetwork
      && (
        (table.seedPoses && table.verification === 'verified')
        || canOptimizeExplicitPointSeed
      )
    ) {
      const qIds = orderedQPointIds;
      const qPoints = qIds ? liftAssemblyQPoints(model, qIds, fold0) : null;
      if (!qPoints) {
        return fail('no-rim', 'Point seed requires an ordered, liftable q1…qN rim.', []);
      }
      const seedPoses: RigidPose[] = (table.seedPoses ?? []).map(({ rotation, translation, center }) => ({
        rotation,
        translation,
        center,
      }));
      const qIdSet = new Set(qIds);
      const centerFaces = [...model.faces.values()].filter((face) =>
        face.vertexIds.length === 4 && face.vertexIds.every((id) => !qIdSet.has(id)));
      const centerFacePoints = centerFaces.length === 1
        ? centerFaces[0]!.vertexIds.map((id) => fold0.vertexPositions.get(id))
        : [];
      const localCenter = centerFacePoints.length === 4
        && centerFacePoints.every((point) => point !== undefined)
        ? centerFacePoints.reduce<Vec3>((sum, point) => [
          sum[0] + point![0] / centerFacePoints.length,
          sum[1] + point![1] / centerFacePoints.length,
          sum[2] + point![2] / centerFacePoints.length,
        ], [0, 0, 0])
        : null;
      const genericPoseSeeds = unitCount !== 2 && qPoints.length === 4 && localCenter
        ? [
          createGenericSphericalPoseSeed(qPoints, localCenter, unitCount, 0),
          createGenericSphericalPoseSeed(qPoints, localCenter, unitCount, 0.5),
        ].filter((candidate): candidate is RigidPose[] => candidate !== null)
        : [];
      const initialSeed = seedPoses.length > 0 ? seedPoses : genericPoseSeeds[0];
      if (!initialSeed || initialSeed.length !== unitCount) {
        return fail('no-rim', 'A connected explicit q-point graph needs a finite four-point unit seed.', []);
      }
      const warmStartPoses = opts.initPoses?.length === unitCount
        ? sanitizePoseList(opts.initPoses, unitCount)
        : null;
      const qSide = qPoints.reduce((sum, point, index) =>
        sum + dist(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
      const inspectSeed = (poses: RigidPose[]) => inspectPointAssemblyClosure(
        qPoints,
        poses,
        table.connections,
        qSide * 1e-8,
        fold0.closureAudit?.status === 'measured-constraints-satisfied',
      );
      const warmStartInspection = warmStartPoses ? inspectSeed(warmStartPoses) : null;
      const poseWarmStartAccepted = warmStartInspection?.pointContactsClosed === true;
      let poses = poseWarmStartAccepted ? warmStartPoses! : initialSeed;
      let pointAssembly: PointAssemblyClosureInspection = {
        ...(poseWarmStartAccepted ? warmStartInspection! : inspectSeed(initialSeed)),
        poseWarmStartAccepted,
      };
      if (unitCount !== 2 && qPoints.length === 4 && localCenter) {
        const poseSeeds = [
          poses,
          ...genericPoseSeeds,
        ];
        const fittedCandidates = poseSeeds
          .map((seed) => fitGenericUnitPoses(
            Array.from({ length: unitCount }, () => qPoints),
            Array.from({ length: unitCount }, () => localCenter),
            seed,
            table.connections,
          ))
          .filter((candidate) =>
            candidate !== null && candidate.maxContactGap <= qSide * 1e-8);
        const scoredCandidates = fittedCandidates.map((candidate) => {
          const collision = detectInterUnitZeroThicknessCollisions(
            model,
            fold0,
            candidate!.poses,
            qIds ?? [],
            table.connections,
            qSide * 1e-8,
          );
          return {
            fit: candidate!,
            collisionFree: collision.collidingUnitPairs.length === 0
              && collision.maxQContactGap <= qSide * 1e-8,
          };
        });
        const optimized = scoredCandidates
          .filter((candidate) => candidate.collisionFree)
          .sort((a, b) => a.fit.objective.cost - b.fit.objective.cost)[0]?.fit
          ?? scoredCandidates
            .sort((a, b) => a.fit.objective.cost - b.fit.objective.cost)[0]?.fit;
        if (optimized) {
          poses = optimized.poses;
          const centerPositions = poses.map((pose) => applyPose(localCenter, pose));
          pointAssembly = {
            ...inspectSeed(poses),
            faceSolidAngles: optimized.objective.unitSolidAngles,
            totalSolidAngle: optimized.objective.unitSolidAngles.reduce((sum, angle) => sum + angle, 0),
            solidAngleResidual: Math.abs(
              optimized.objective.unitSolidAngles.reduce((sum, angle) => sum + angle, 0) - 4 * Math.PI,
            ),
            unitCenters: centerPositions,
            targetFaceSolidAngle: optimized.objective.targetSolidAngle,
            maxFaceSolidAngleResidual: optimized.objective.maxSolidAngleResidual,
            unitCenterRadii: optimized.objective.unitCenterRadii,
            maxCenterRadiusResidual: optimized.objective.maxRelativeCenterRadiusResidual,
            qPointCount: qPoints.length,
            matchedQPointCounts: Array(unitCount).fill(qPoints.length),
            usesPartialQPoints: false,
          };
        }
      }
      if (!pointAssembly.pointContactsClosed) {
        return fail(
          'geometry-mismatch',
          `Explicit q-point contacts are not rigidly fitted; maximum gap `
            + `${pointAssembly.maxContactResidual.toExponential(2)} exceeds the exact-fit gate.`,
          poses,
          { pointAssembly },
        );
      }
      return fail(
        'point-seeded',
        `All ${pointAssembly.contactCount} selected q-point contacts are rigidly fitted; max gap `
          + `${pointAssembly.maxContactResidual.toExponential(2)}, rigid-body mobility `
          + `${pointAssembly.mobilityDof} DOF.`
          + (pointAssembly.maxFaceSolidAngleResidual != null
            ? ` Solid-angle objective max residual ${pointAssembly.maxFaceSolidAngleResidual.toExponential(2)} sr; `
              + `center-radius deviation ${pointAssembly.maxCenterRadiusResidual?.toExponential(2) ?? 'n/a'}.`
            : '')
          + ' Internal fold motion remains unverified.',
        poses,
        { pointAssembly },
      );
    }
    if (pointSeedOnly && unitCount > 2 && table.verification === 'verified') {
      const qIds = extractAssemblyQPointIds(model);
      const qPoints = qIds ? liftAssemblyQPoints(model, qIds, fold0) : null;
      if (!qPoints) {
        return fail('no-rim', 'Point seed requires an ordered, liftable q1…qN rim.', []);
      }
      if (table.pointContactLoop || table.pointContactNetwork) {
        const pointLayoutTable = table.pointContactNetwork
          ? buildPointContactNetworkConnectionTable(
            model,
            unitCount,
            omegaT,
            qPoints,
            table.pointContactNetwork,
          )
          : buildPointContactLoopConnectionTable(
          model,
          unitCount,
          omegaT,
          qPoints,
          table.pointContactLoop,
        );
        const pointLayoutPoses = pointLayoutTable.verification === 'verified' ? pointLayoutTable.seedPoses : null;
        if (!pointLayoutPoses || pointLayoutPoses.length !== unitCount) {
          return fail('geometry-mismatch', 'Point-contact layout could not produce a finite rigid-pose seed.', []);
        }
        const qSide = qPoints.reduce((sum, point, index) =>
          sum + dist(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
        const pointAssembly = inspectPointAssemblyClosure(
          qPoints,
          pointLayoutPoses,
          table.connections,
          qSide * 1e-8,
          fold0.closureAudit?.status === 'measured-constraints-satisfied',
        );
        if (!pointAssembly.pointContactsClosed) {
          return fail(
            'geometry-mismatch',
            `Point-contact layout residual ${pointAssembly.maxContactResidual.toExponential(2)} exceeds the exact-fit gate.`,
            pointLayoutPoses,
            { pointAssembly },
          );
        }
        return fail(
          'point-seeded',
          `All ${pointAssembly.contactCount} point-layout contacts are realized by rigid poses; max gap `
            + `${pointAssembly.maxContactResidual.toExponential(2)}. The open assembly is not a watertight shell.`,
          pointLayoutPoses,
          { pointAssembly },
        );
      }
      const warmStartPoses = opts.initPoses?.length === unitCount
        ? sanitizePoseList(opts.initPoses, unitCount)
        : null;
      const templateAssembly = sphericalPointAssembly(
        qPoints,
        unitCount,
        table.pointTemplate,
        warmStartPoses ?? undefined,
        opts.referenceQPointOrders ?? table.templateQPointOrders,
      );
      if (!templateAssembly) {
        return fail('geometry-mismatch', table.verificationNote, []);
      }
      const qSide = qPoints.reduce((sum, point, index) =>
        sum + dist(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
      if (
        !Number.isFinite(templateAssembly.maxFaceFitResidual)
        || templateAssembly.maxFaceFitResidual > qSide * 1e-8
      ) {
        return fail(
          'geometry-mismatch',
          `Template rigid-fit residual ${templateAssembly.maxFaceFitResidual} exceeds the exact-fit gate.`,
          [],
        );
      }
      table = { ...table, connections: templateAssembly.connections };
      const templatePoses: RigidPose[] = templateAssembly.poses.map(({ rotation, translation, center }) => ({
        rotation,
        translation,
        center,
      }));
      const warmStartInspection = warmStartPoses
        ? inspectPointAssemblyClosure(
            qPoints,
            warmStartPoses,
            table.connections,
            qSide * 1e-8,
            fold0.closureAudit?.status === 'measured-constraints-satisfied',
          )
        : null;
      const poseWarmStartAccepted = warmStartInspection?.pointContactsClosed === true;
      const poses = poseWarmStartAccepted ? warmStartPoses! : templatePoses;
      const unitCenters = templateAssembly.faceQPointOrders.map((order, unitIndex) => {
        const pose = poses[unitIndex];
        const matchedQIndices = order.filter((qIndex) => qIndex >= 0);
        if (!pose || !isFinitePose(pose) || matchedQIndices.length === 0) {
          throw new Error(`Cannot determine the fitted polyhedron-face center for unit ${unitIndex}.`);
        }
        const points = matchedQIndices.map((qIndex) => {
          const qPoint = qPoints[qIndex];
          if (!qPoint) {
            throw new Error(`Template maps unit ${unitIndex} to missing q point ${qIndex}.`);
          }
          return applyPose(qPoint, pose);
        });
        return scale(
          points.reduce((sum, point) => add(sum, point), [0, 0, 0] as Vec3),
          1 / points.length,
        );
      });
      const pointAssembly: PointAssemblyClosureInspection = {
        ...(poseWarmStartAccepted
          ? warmStartInspection!
          : inspectPointAssemblyClosure(
              qPoints,
              templatePoses,
              table.connections,
              qSide * 1e-8,
              fold0.closureAudit?.status === 'measured-constraints-satisfied',
            )),
        poseWarmStartAccepted,
        faceSolidAngles: templateAssembly.faceSolidAngles,
        totalSolidAngle: templateAssembly.totalSolidAngle,
        solidAngleResidual: Math.abs(templateAssembly.totalSolidAngle - 4 * Math.PI),
        unitCenters,
        qPointCount: qPoints.length,
        matchedQPointCounts: templateAssembly.matchedQPointCountByUnit,
        usesPartialQPoints: templateAssembly.usesPartialQPoints,
        faceQPointOrders: templateAssembly.faceQPointOrders,
        maxTemplateFitResidual: templateAssembly.maxFaceFitResidual,
      };
      const matchedCountRange = templateAssembly.matchedQPointCountByUnit.length
        ? `${Math.min(...templateAssembly.matchedQPointCountByUnit)}–${Math.max(...templateAssembly.matchedQPointCountByUnit)}`
        : '0';
      return fail(
        'point-seeded',
        `${templateAssembly.usesPartialQPoints ? 'Partial' : 'Exact'} "${templateAssembly.templateId}" point fit passed`
          + `${templateAssembly.usesPartialQPoints
            ? ` (${matchedCountRange} of ${qPoints.length} q points per unit; unmatched points are not contacts)`
            : ''}; max gap `
          + `${pointAssembly.maxContactResidual.toExponential(2)}, rigid-body mobility `
          + `${pointAssembly.mobilityDof} DOF. Internal fold motion remains unverified.`,
        poses,
        { pointAssembly },
      );
    }
    return fail('no-rim', 'RTT rim not detected; assembly solver skipped.', []);
  }
  const localFaceTopology = buildFaceTopology(model);
  if (table.connections.length === 0) return fail('no-table', table.verificationNote, initialPoses(fold0, table, lifted0, omegaT));

  const seed = (unitCount === 6 || unitCount === 8 || unitCount === 12 || unitCount === 20) && table.connections.length > 0
      && table.connections.every((connection) => connection.kind === 'vertex-q')
      ? sphericalPointAssembly(
        lifted0.q,
        unitCount,
        table.pointTemplate,
        undefined,
        table.templateQPointOrders,
      )?.poses
        ?? initialPoses(fold0, table, lifted0, omegaT)
    : unitCount === 2 && table.connections.length > 0
      && table.connections.every((connection) => connection.kind === 'vertex-q')
      ? initialPoses(fold0, table, lifted0, omegaT)
    : unitCount > 2 && unitCount < 20 && table.connections.length > 0
      && table.connections.every((connection) => connection.kind === 'vertex-q')
      ? initialPoses(fold0, table, lifted0, omegaT)
    : opts.initPoses && opts.initPoses.length === unitCount
      ? opts.initPoses
      : initialPoses(fold0, table, lifted0, omegaT);

  if (applyMixed && lifted0) {
    const side = designSideLength(lifted0);
    const seedPoses = sanitizePoseList(seed, unitCount);
    let renderPoses = seedPoses;
    let metric: IcosahedralMetric;
    try {
      metric = icosahedralMetricMatch({ mountain: side, omegaT: COMPACT_OMEGA_T });
      verifyMotionConstraints(metric);
    } catch (err) {
      const note = err instanceof Error ? err.message : 'Motion constraints failed.';
      return fail('geometry-mismatch', `${note} 306-DOF LM was not started.`, seedPoses);
    }

    try {
      const triNet = makeDiagnosticRttModel(side, metric.gamma);
      const prefold = prefoldHeterogeneousSeed(triNet.model, allocation, omegaT, side, metric);
      const seedFacePoses = prefold.facePoses;
      const seedVertexPoses = prefold.vertexPoses;
      const mixedAllocation: TopologyAllocation = {
        ...allocation,
        vertexFaceBonds: prefold.bonds.length ? prefold.bonds : allocation.vertexFaceBonds,
      };
      const mixed = levenbergMarquardtHeterogeneous(
        triNet.model,
        table,
        mixedAllocation,
        prefold.faceThetas,
        prefold.pentaThetas,
        seedFacePoses,
        seedVertexPoses,
        side,
        MIXED_20U_LM_ITERS,
        metric.deltaStar,
        1,
        metric.gamma,
      );
      const seedPentaFrames = prefold.pentaThetas.map((th) => foldPentagonFromTheta(side, th, metric.deltaStar));
      const seedLifteds = prefold.faceThetas.map((th) => analyticLiftedRim(side, th, metric.gamma));
      const seedChi = residualNorm(mixedResiduals(
        table,
        seedLifteds,
        seedFacePoses,
        seedPentaFrames,
        seedVertexPoses,
        mixedAllocation.vertexFaceBonds,
      ));
      const lmHelped = Number.isFinite(mixed.residualNorm)
        && mixed.residualNorm < seedChi * 0.999
        && mixed.facePoses.every(isFinitePose)
        && mixed.vertexPoses.every(isFinitePose);
      const lifteds = lmHelped && mixed.faceLifteds.length ? mixed.faceLifteds : seedLifteds;
      const poses = lmHelped && mixed.facePoses.length === allocation.faceCount
        ? mixed.facePoses
        : seedFacePoses;
      const vertexPoses = lmHelped && mixed.vertexPoses.length === allocation.fiveValentVertexCount
        ? mixed.vertexPoses
        : seedVertexPoses;
      renderPoses = poses;
      const folds = mixed.faceFolds.length === poses.length && mixed.faceFolds.length > 0
        ? mixed.faceFolds
        : poses.map(() => fold0);
      const fold = folds[0] ?? fold0;
      const pentaFrames = lmHelped && mixed.pentaFrames.length === vertexPoses.length && mixed.pentaFrames.length > 0
        ? mixed.pentaFrames
        : seedPentaFrames;
      const diags = mixedAllocation.vertexFaceBonds.map((b) => {
        const dummy: UnitConnection = {
          id: `penta-tri:${b.face}-${b.vertex}:${b.faceSlot}-${b.vertexSlot}`,
          unitA: b.face,
          unitB: b.vertex,
          slotA: b.faceSlot,
          slotB: b.faceSlot,
          kind: 'vertex-q',
          source: 'authored',
          flip: false,
        };
        const liftedF = lifteds[b.face];
        const frame = pentaFrames[b.vertex];
        const poseF = poses[b.face];
        const poseV = vertexPoses[b.vertex];
        if (!liftedF || !frame || !poseF || !poseV) {
          return connectionDiagnosticMulti(null, null, lifteds, poses, dummy);
        }
        const triA = slotEndpoints(liftedF, b.faceA, false);
        const pentaA = pentaSlotEnds(frame, b.vertexA);
        const triB = slotEndpoints(liftedF, b.faceB, false);
        const pentaB = pentaSlotEnds(frame, b.vertexB);
        let endpointError = Infinity;
        let lengthError = 0;
        const triQLocal = liftedF.q[b.faceCorner];
        const pentaQLocal = frame.q[b.vertexRay];
        const vertexError = dist(
          applyPose(triQLocal, poseF),
          applyPose(pentaQLocal, poseV),
        );
        if (triA && pentaA && triB && pentaB) {
          endpointError = Math.max(
            vertexError,
            dist(
              applyPose(outerEndpoint(triA, triQLocal), poseF),
              applyPose(outerEndpoint(pentaA, pentaQLocal), poseV),
            ),
            dist(
              applyPose(outerEndpoint(triB, triQLocal), poseF),
              applyPose(outerEndpoint(pentaB, pentaQLocal), poseV),
            ),
          );
          lengthError = Math.max(
            Math.abs(dist(triA.a, triA.b) - dist(pentaA.a, pentaA.b)),
            Math.abs(dist(triB.a, triB.b) - dist(pentaB.a, pentaB.b)),
          );
        }
        return {
          id: dummy.id,
          label: `T${b.face}.${b.faceA}↔P${b.vertex}.${b.vertexA}`,
          kind: dummy.kind,
          source: dummy.source,
          endpointError,
          lengthError,
          directionError: 0,
          vertexError,
          hingeGeometryStatus: 'not-applicable' as const,
          hingeFaceIds: null,
          hingeAxisError: null,
          currentHingeRad: null,
          referenceHingeRad: null,
          targetHingeRad: null,
          hingeError: null,
          midpointGap: vertexError,
        };
      });
      const maxEndpointError = diags.reduce((m, d) => Math.max(m, d.endpointError), 0);
      const meanEndpointError = diags.length
        ? diags.reduce((s, d) => s + d.endpointError, 0) / diags.length
        : 0;
      const maxLengthError = diags.reduce((m, d) => Math.max(m, d.lengthError), 0);
      const maxDirectionError = diags.reduce((m, d) => Math.max(m, d.directionError), 0);
      const maxVertexError = diags.reduce((m, d) => Math.max(m, d.vertexError), 0);
      const hingeVals = diags.map((d) => d.hingeError).filter((v): v is number => v != null);
      const maxHingeError = hingeVals.length ? Math.max(...hingeVals) : null;
      const loop = maxVertexError;
      const se3Loop = maxEndpointError;
      const unitCollision = analyzeFoldCollisions(triNet.model, omegaT / Math.PI, fold);
      const inter = interUnitCollisionsMulti(folds, poses, model.thickness, table);
      const mesh = appendPentagonMesh(buildPosedMultiFoldMesh(folds, poses), pentaFrames, vertexPoses);
      const topo = inspectMesh(mesh);
      const residualVec = mixedResiduals(table, lifteds, poses, pentaFrames, vertexPoses, mixedAllocation.vertexFaceBonds);
      const dof = mixed.dof;
      const omegaTotal = lifteds.reduce(
        (s, rim) => s + measureUnitSolidAngle(rim, unitTileApexDepth(rim, unitCount)),
        0,
      );
      const omegaRigid = checkRigidClosureOmega(unitCount, {
        omegaTotal,
        jacobian: mixed.jacobian,
        expectedDof: 6,
      });
      const reportNorm = residualNorm(residualVec);
      const rigidOk =
        unit.rigidTree
        && maxEndpointError <= DIAG_TOL.point
        && maxLengthError <= DIAG_TOL.length;
      const loopOk =
        loop <= DIAG_TOL.loop
        && se3Loop <= DIAG_TOL.loop
        && mixed.status === 'converged'
        && lmHelped;
      const residualClosed = rigidOk && loopOk;
      const collisionFree = !unitCollision.hasCollision && !inter.hasCollision;
      const hingeTopologyComplete = diags.every((diagnostic) =>
        diagnostic.kind === 'vertex-q'
        || diagnostic.kind === 'virtual'
        || diagnostic.hingeGeometryStatus === 'valid',
      );
      const topologyVerified = allocation.vertexFaceBonds.length === 60
        && allocation.triangleTriangleAdjacencies === 0
        && hingeTopologyComplete;
      const omegaRigidClosed = omegaRigid.isClosed;
      const metricMatched = Math.abs(metric.Q - metric.L_gap) <= 1e-12
        && metric.flapADelta <= 1e-12
        && metric.flapBDelta <= 1e-12
        && Math.abs(metric.kappa - 1) <= 1e-8;
      const { closureEvidence, isKinematicallyClosed, cadReadiness } = deriveClosureEvidence({
        residualClosed,
        topologyVerified,
        rigidConstraintsSatisfied: rigidOk,
        loopConstraintsSatisfied: loopOk,
        collisionFree,
        omegaRigidClosed,
      });
      const status: SolverStatus = isKinematicallyClosed
        ? 'converged'
        : mixed.status === 'solver-failed'
          ? 'solver-failed'
          : mixed.status === 'underconstrained' || mixed.status === 'underdetermined'
            ? 'underdetermined'
            : 'constraint-violation';
      const ok = isKinematicallyClosed;
      const message = isKinematicallyClosed
        ? `Heterogeneous assembly CLOSED: full residual ${reportNorm.toExponential(4)}, `
          + `max endpoint ${maxEndpointError.toExponential(4)}, max vertex ${maxVertexError.toExponential(4)}.`
        : `Heterogeneous assembly closure not verified (${status}); full residual ${reportNorm.toExponential(4)}, `
          + `max endpoint ${maxEndpointError.toExponential(4)}, max vertex ${maxVertexError.toExponential(4)}. `
          + (metricMatched ? `Metric γ*=${metric.gamma.toExponential(4)} and Q=L_gap are analytic CAD data, not closure proof.` : '');

      const diagnostics: GeometryDiagnostics = {
        unit,
        table,
        connections: diags,
        maxEndpointError,
        maxLengthError,
        meanEndpointError,
        maxDirectionError,
        maxVertexError,
        maxHingeError,
        loopResidual: loop,
        unitCollision: {
          hasCollision: unitCollision.hasCollision,
          creaseWarningCount: unitCollision.creaseWarnings.length,
          panelCollisionFaceCount: unitCollision.panelCollisionFaceIds.size,
        },
        interUnitCollision: inter,
        ...topo,
        topologyVerified,
        rigidConstraintsSatisfied: rigidOk,
        loopConstraintsSatisfied: loopOk,
        collisionFree,
        closureEvidence,
        squareHole: {
          defined: false,
          reason: 'Paper figure (d) square hole vertices/side/angles are not encoded. Not used as a constraint.',
        },
        solver: {
          status,
          ok,
          iterations: mixed.iterations,
          residualNorm: reportNorm,
          dof,
          residualCount: residualVec.length,
          message,
          continuationSteps: 0,
        },
        isKinematicallyClosed,
        closureLayers: classifyClosureLayers({
          topologyVerified,
          nonManifoldEdgeCount: topo.nonManifoldEdgeCount,
          rigidConstraintsSatisfied: rigidOk,
          loopConstraintsSatisfied: loopOk,
          closureEvidence,
          solver: { status, ok },
        }),
        se3LoopResidual: se3Loop,
        omegaRigid,
        topologicalInterference: interference,
        topologyAllocation: mixedAllocation,
        heterogeneousApplied: true,
        singularity: (status === 'underdetermined' || status === 'solver-failed' || status === 'constraint-violation')
          && mixed.jacobian.length
          ? emitSingularity(jacobianSingularityReport(mixed.jacobian))
          : null,
        starDepth: metric.deltaStar,
        icosahedralSeedApplied: prefold.icosahedralSeedApplied,
        sandwichMaxResidual: prefold.sandwichMaxResidual,
        metricKappa: metric.kappa,
        gapSide: metric.L_gap,
        coreGamma: metric.gamma,
        cadReadiness,
      };

      return {
        poses: renderPoses,
        table,
        diagnostics,
        mesh,
        creaseLines: opts.sourceCreaseLines
          ? buildPosedLineSegments(opts.sourceCreaseLines, renderPoses)
          : new Float32Array(0),
      };
    } catch (err) {
      const note = err instanceof Error ? err.stack ?? err.message : 'Prefold assembly failed.';
      return fail(
        'solver-failed',
        `Heterogeneous assembly failed before full closure verification: ${note}`,
        seedPoses,
      );
    }
  }

  const skipLm = false;
  const decoupled = false;
  const seedResiduals = skipLm ? assemblyResiduals(table, lifted0, seed) : [];
  const poseStage = decoupled
    ? levenbergMarquardt(model, table, lifted0, seed, omegaT)
    : null;
  const thetaSeed = decoupled
    ? asymmetricThetaSeed(unitCount, driveToDihedrals(poseStage?.omegaT ?? omegaT), 0.05)
    : null;
  const lmAsym = decoupled && thetaSeed
    ? levenbergMarquardtAsymmetric(model, table, thetaSeed, poseStage?.poses ?? seed, 200)
    : null;
  const lm = skipLm
    ? {
        poses: seed,
        fold: fold0,
        lifted: lifted0,
        iterations: 0,
        residualNorm: residualNorm(seedResiduals),
        status: 'topological-interference' as SolverStatus,
        jacobian: [] as number[][],
        residuals: seedResiduals,
        omegaT,
      }
    : lmAsym
      ? null
      : levenbergMarquardt(model, table, lifted0, seed, omegaT);
  const fold = lmAsym ? lmAsym.folds[0] ?? fold0 : lm!.fold;
  const lifted = lmAsym ? lmAsym.lifteds[0] ?? lifted0 : lm!.lifted;
  const lifteds = lmAsym?.lifteds ?? [lifted];
  const folds = lmAsym?.folds ?? [fold];
  const poses = lmAsym?.poses ?? lm!.poses;
  const omegaSolved = lmAsym ? meanOfThetas(lmAsym.thetas) : lm!.omegaT;
  const tableSolved = lmAsym?.table ?? table;
  const diags = tableSolved.connections.map((c) => (
    lmAsym
      ? connectionDiagnosticMulti(rim, localFaceTopology, lifteds, poses, c)
      : connectionDiagnostic(rim, localFaceTopology, lifted, poses, c)
  ));
  const maxEndpointError = diags.reduce((m, d) => Math.max(m, d.endpointError), 0);
  const meanEndpointError = diags.length
    ? diags.reduce((s, d) => s + d.endpointError, 0) / diags.length
    : 0;
  const maxLengthError = diags.reduce((m, d) => Math.max(m, d.lengthError), 0);
  const maxDirectionError = diags.reduce((m, d) => Math.max(m, d.directionError), 0);
  const maxVertexError = diags.reduce((m, d) => Math.max(m, d.vertexError), 0);
  const hingeVals = diags.map((d) => d.hingeError).filter((v): v is number => v != null);
  const maxHingeError = hingeVals.length ? Math.max(...hingeVals) : null;
  const pointOnlyAssembly = tableSolved.connections.length > 0
    && tableSolved.connections.every((connection) => connection.kind === 'vertex-q');
  const loop = pointOnlyAssembly ? maxEndpointError : loopResidual(tableSolved, diags);
  const dualR = residualNorm(dualKinematicResiduals(tableSolved, lifted, poses));
  const se3Loop = pointOnlyAssembly
    ? maxEndpointError
    : Math.max(assemblySe3LoopResidual(tableSolved, poses, lifted), dualR);
  const unitCollision = analyzeFoldCollisions(model, omegaSolved / Math.PI, fold);
  const inter = lmAsym
    ? interUnitCollisionsMulti(folds, poses, model.thickness, tableSolved)
    : interUnitCollisions(fold, poses, model.thickness, tableSolved);
  const mesh = lmAsym
    ? buildPosedMultiFoldMesh(folds, poses)
    : buildPosedFoldMesh(fold, poses);
  const topo = inspectMesh(mesh);
  const residualVec = lmAsym
    ? (lmAsym.residuals.length ? lmAsym.residuals : assemblyResidualsMulti(tableSolved, lifteds, poses))
    : (lm!.residuals.length ? lm!.residuals : assemblyResiduals(tableSolved, lifted, poses));
  const residualCount = residualVec.length;
  const jacobian = lmAsym
    ? lmAsym.jacobian
    : (lm!.jacobian.length
      ? lm!.jacobian
      : generalizedJacobian(model, tableSolved, lifted, poses, packParams(tableSolved, poses, omegaSolved), residualVec));
  const dof = skipLm ? 0 : lmAsym?.dof ?? jacobian[0]?.length ?? 0;
  let omegaTotal: number | undefined;
  if (unitCount === 2) {
    omegaTotal = 0;
  } else if (tableSolved.verification === 'verified' && lmAsym) {
    omegaTotal = lifteds.reduce((sum, rim) => sum + measureUnitSolidAngle(rim), 0);
  } else if (tableSolved.verification === 'verified') {
    omegaTotal = unitCount * measureUnitSolidAngle(lifted);
  }
  const omegaRigid = skipLm
    ? checkRigidClosureOmega(unitCount)
    : checkRigidClosureOmega(unitCount, {
        omegaTotal,
        jacobian,
        expectedDof: decoupled ? 0 : 1,
      });
  const rigidOk = !skipLm
    && unit.rigidTree
    && maxEndpointError <= DIAG_TOL.point * (unitCount === 2 ? 3 : 2)
    && maxLengthError <= DIAG_TOL.length;
  const loopOk = !skipLm
    && maxEndpointError <= DIAG_TOL.point * (unitCount === 2 ? 3 : 2)
    && loop <= DIAG_TOL.loop * (unitCount === 2 ? 3 : 6);
  const collisionFree = !unitCollision.hasCollision && !inter.hasCollision;
  const hingeTopologyComplete = diags.every((diagnostic) =>
    diagnostic.kind === 'vertex-q'
    || diagnostic.kind === 'virtual'
    || diagnostic.hingeGeometryStatus === 'valid',
  );
  const topologyVerified = !skipLm && tableSolved.verification === 'verified' && hingeTopologyComplete;
  const flags = {
    topologyVerified,
    rigidConstraintsSatisfied: rigidOk,
    loopConstraintsSatisfied: loopOk,
    collisionFree,
  };
  const closureEvidence = evidence(flags);
  const solvedStatus = lmAsym?.status ?? lm!.status;
  const ok = !skipLm && topologyVerified && rigidOk && loopOk && collisionFree;
  let status = solvedStatus;
  if (skipLm) {
    status = 'topological-interference';
  } else if (!ok && solvedStatus !== 'solver-failed') {
    status = solvedStatus === 'underdetermined' || residualCount === 0
      ? 'underdetermined'
      : 'constraint-violation';
  }
  const message = skipLm
    ? `${interference.title}: ${interference.detail} Need ${interference.requiredUnit}.`
    : ok
      ? (topologyVerified ? 'Residuals within tolerance.' : 'Residuals within tolerance on an unverified greedy snapshot. Not a paper-closed mechanism.')
      : `Solve ${status}: max endpoint ${maxEndpointError.toExponential(2)}, loop ${loop.toExponential(2)}.`;

  const diagnostics: GeometryDiagnostics = {
    unit,
    table: tableSolved,
    connections: diags,
    maxEndpointError,
    maxLengthError,
    meanEndpointError,
    maxDirectionError,
    maxVertexError,
    maxHingeError,
    loopResidual: loop,
    unitCollision: {
      hasCollision: unitCollision.hasCollision,
      creaseWarningCount: unitCollision.creaseWarnings.length,
      panelCollisionFaceCount: unitCollision.panelCollisionFaceIds.size,
    },
    interUnitCollision: inter,
    ...topo,
    topologyVerified,
    rigidConstraintsSatisfied: rigidOk,
    loopConstraintsSatisfied: loopOk,
    collisionFree,
    closureEvidence,
    squareHole: {
      defined: false,
      reason: 'Paper figure (d) square hole vertices/side/angles are not encoded. Not used as a constraint.',
    },
    solver: {
      status,
      ok,
      iterations: lmAsym ? lmAsym.iterations : lm!.iterations,
      residualNorm: lmAsym?.residualNorm ?? lm!.residualNorm,
      dof,
      residualCount,
      message,
      continuationSteps: opts.initPoses ? 1 : 0,
    },
    isKinematicallyClosed: closureEvidence === 'closed',
    closureLayers: classifyClosureLayers({
      topologyVerified,
      nonManifoldEdgeCount: topo.nonManifoldEdgeCount,
      rigidConstraintsSatisfied: rigidOk,
      loopConstraintsSatisfied: loopOk,
      closureEvidence,
      solver: { status, ok },
    }),
    se3LoopResidual: se3Loop,
    omegaRigid,
    topologicalInterference: interference,
    topologyAllocation: allocation,
    heterogeneousApplied: applyMixed,
    singularity: (unitCount === 20 || ['max-iterations', 'underdetermined', 'solver-failed'].includes(status))
      && jacobian.length
      ? emitSingularity(jacobianSingularityReport(jacobian))
      : null,
  };

  return {
    poses,
    table: tableSolved,
    diagnostics,
    mesh,
    creaseLines: opts.sourceCreaseLines
      ? buildPosedLineSegments(opts.sourceCreaseLines, poses)
      : new Float32Array(0),
  };
}

export function toArrayedFoldMetrics(solved: AssemblySolveResult): ArrayedFoldMetrics {
  const diagnostics = solved.diagnostics;
  const unitCount = solved.table.unitCount;
  const mesh = solved.mesh;
  let omegaSigned = 0;
  for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
    const ia = mesh.indices[i] * 3;
    const ib = mesh.indices[i + 1] * 3;
    const ic = mesh.indices[i + 2] * 3;
    omegaSigned += signedSolidAngleOfTriangle(
      [mesh.positions[ia], mesh.positions[ia + 1], mesh.positions[ia + 2]],
      [mesh.positions[ib], mesh.positions[ib + 1], mesh.positions[ib + 2]],
      [mesh.positions[ic], mesh.positions[ic + 1], mesh.positions[ic + 2]],
    );
  }
  const omegaTotal = Math.abs(omegaSigned);
  const fourPi = 4 * Math.PI;
  const radii: number[] = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    radii.push(Math.hypot(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]));
  }
  const radius = radii.length === 0 ? 0 : radii.reduce((sum, value) => sum + value, 0) / radii.length;
  const maxDeviation = radii.reduce((max, value) => Math.max(max, Math.abs(value - radius)), 0);
  const edgeFits: EdgeFitMatch[] = diagnostics.connections.map((connection, index) => {
    const tableConnection = solved.table.connections[index];
    const bond = /^T(\d+)\.(\S+)↔P(\d+)\.(\S+)$/.exec(connection.label ?? '');
    return {
      unitA: tableConnection?.unitA ?? (bond ? Number(bond[1]) : 0),
      unitB: tableConnection?.unitB ?? (bond ? Number(bond[3]) : 0),
      edgeA: index,
      edgeB: index,
      slotA: tableConnection?.slotA ?? bond?.[2],
      slotB: tableConnection?.slotB ?? bond?.[4],
      kind: connection.kind === 'vertex-q' || tableConnection?.kind === 'vertex-q'
        ? 'q'
        : tableConnection?.kind === 'edge-a' ? 'a' : 'b',
      length: 0,
      gap: Number.isFinite(connection.endpointError) ? connection.endpointError : Number.POSITIVE_INFINITY,
    };
  });
  return {
    unitCount,
    omegaTarget: fourPi / unitCount,
    omegaTotal,
    omegaGlobalResidual: Math.abs(omegaTotal - fourPi),
    templateId: solved.table.templateId,
    templateFaceSolidAngles: solved.table.templateFaceSolidAngles,
    templateSolidAngleTotal: solved.table.templateSolidAngleTotal,
    radius,
    radialEpsilon: radius > 1e-12 ? maxDeviation / radius : 0,
    boundaryEdgeCount: diagnostics.boundaryEdgeCount,
    nonManifoldEdgeCount: diagnostics.nonManifoldEdgeCount,
    isWatertight: diagnostics.isWatertight,
    connectingEdgeCount: solved.table.connections.length,
    unmatchedBorderCount: Math.max(0, unitCount * 6 - solved.table.connections.length * 2),
    edgeFits,
    connectingHingeAngle: connectingHingeAngle(unitCount),
    isKinematicallyClosed: diagnostics.isKinematicallyClosed,
    solidAngleRelErr: Math.abs(omegaTotal - fourPi) / fourPi,
    topologyVerified: diagnostics.topologyVerified,
    rigidConstraintsSatisfied: diagnostics.rigidConstraintsSatisfied,
    loopConstraintsSatisfied: diagnostics.loopConstraintsSatisfied,
    collisionFree: diagnostics.collisionFree,
    closureEvidence: diagnostics.closureEvidence,
    solverMessage: diagnostics.solver.message,
    topologyClosed: diagnostics.closureLayers.topologyClosed,
    geometryClosed: diagnostics.closureLayers.geometryClosed,
    kinematicLoopClosed: diagnostics.closureLayers.kinematicLoopClosed,
    closureLayerStatus: diagnostics.closureLayers.status,
    closureLayerNote: diagnostics.closureLayers.note,
    se3LoopResidual: diagnostics.se3LoopResidual,
    omegaRigidClosed: diagnostics.omegaRigid.isClosed,
    omegaRigidResidual: diagnostics.omegaRigid.omegaResidual,
    topologicalInterference: diagnostics.topologicalInterference,
    topologyAllocation: diagnostics.topologyAllocation ?? undefined,
    heterogeneousApplied: diagnostics.heterogeneousApplied,
    singularityMessage: diagnostics.singularity?.singular ? diagnostics.singularity.message : undefined,
    starDepth: diagnostics.starDepth,
    icosahedralSeedApplied: diagnostics.icosahedralSeedApplied,
    sandwichMaxResidual: diagnostics.sandwichMaxResidual,
    metricKappa: diagnostics.metricKappa,
    gapSide: diagnostics.gapSide,
    coreGamma: diagnostics.coreGamma,
    cadReadiness: diagnostics.cadReadiness,
  };
}

export function makeIncompatibleTable(base: ConnectionTable): ConnectionTable {
  if (base.connections.length === 0) return base;
  const bad: UnitConnection = {
    ...base.connections[0],
    id: 'incompatible:a1-b1',
    slotA: 'a1',
    slotB: 'b1',
    kind: 'edge-a',
    source: 'authored',
    flip: false,
  };
  return {
    ...base,
    verification: 'unverified',
    verificationNote: 'Intentionally mixed a1↔b1 (unequal design lengths) to test solver failure.',
    connections: [bad],
  };
}

export type { UmbrellaVerdict };

export interface UmbrellaSolveResult {
  vertex: number;
  faces: number[];
  bondCount: number;
  dof: number;
  iterations: number;
  residualNorm: number;
  maxEndpointError: number;
  status: SolverStatus;
  verdict: UmbrellaVerdict;
  nextStep: string;
  singularity: JacobianSingularityReport | null;
  deltaStar: number;
}

function packUmbrella(
  faceThetas: UnitTheta[],
  pentaTheta: PentaTheta,
  deltaStar: number,
  facePoses: RigidPose[],
): number[] {
  const p: number[] = [];
  for (const th of faceThetas) p.push(th[0], th[1], th[2]);
  p.push(pentaTheta[0], pentaTheta[1], pentaTheta[2], pentaTheta[3], pentaTheta[4]);
  p.push(deltaStar);
  for (const pose of facePoses) {
    const pr = paramsFromPose(pose);
    p.push(pr.t[0], pr.t[1], pr.t[2], pr.r[0], pr.r[1], pr.r[2]);
  }
  return p;
}

function unpackUmbrella(
  p: number[],
  faceThetas0: UnitTheta[],
  penta0: PentaTheta,
  facePoses0: RigidPose[],
): { faceThetas: UnitTheta[]; pentaTheta: PentaTheta; deltaStar: number; facePoses: RigidPose[] } {
  let o = 0;
  const faceThetas = faceThetas0.map((th) => {
    const next = clampUnitTheta([p[o] ?? th[0], p[o + 1] ?? th[1], p[o + 2] ?? th[2]]);
    o += 3;
    return next;
  });
  const pentaTheta = [
    p[o] ?? penta0[0], p[o + 1] ?? penta0[1], p[o + 2] ?? penta0[2], p[o + 3] ?? penta0[3], p[o + 4] ?? penta0[4],
  ] as PentaTheta;
  o += 5;
  const deltaStar = p[o] ?? 0;
  o += 1;
  const facePoses = facePoses0.map((pose) => {
    const t: Vec3 = [p[o] ?? 0, p[o + 1] ?? 0, p[o + 2] ?? 0];
    const r: Vec3 = [p[o + 3] ?? 0, p[o + 4] ?? 0, p[o + 5] ?? 0];
    o += 6;
    return poseFromParams(pose.center, t, r);
  });
  return { faceThetas, pentaTheta, deltaStar, facePoses };
}

function umbrellaEndpointError(
  lifteds: LiftedUnitRim[],
  facePoses: RigidPose[],
  frame: PentagonalSlotFrame,
  pentaPose: RigidPose,
  bonds: VertexFaceBond[],
): number {
  let max = 0;
  for (const b of bonds) {
    const lifted = lifteds[b.face];
    if (!lifted) continue;
    const triA = slotEndpoints(lifted, b.faceA, false);
    const pentaA = pentaSlotEnds(frame, b.vertexA);
    if (!triA || !pentaA) continue;
    const e = dist(applyPose(triA.a, facePoses[b.face]), applyPose(pentaA.a, pentaPose))
      + dist(applyPose(triA.b, facePoses[b.face]), applyPose(pentaA.b, pentaPose));
    if (e > max) max = e;
  }
  return max;
}

function alignUmbrellaFaces(
  lifteds: LiftedUnitRim[],
  frame: PentagonalSlotFrame,
  bonds: VertexFaceBond[],
  origin: Vec3,
): RigidPose[] {
  const identity: RigidPose = {
    rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    translation: origin,
    center: origin,
  };
  const poses = Array.from({ length: Math.max(lifteds.length, 1) }, () => identity);
  for (const b of bonds) {
    const lifted = lifteds[b.face];
    if (!lifted) continue;
    const triA = slotEndpoints(lifted, b.faceA, false);
    const triB = slotEndpoints(lifted, b.faceB, false);
    const pentaA = pentaSlotEnds(frame, b.vertexA);
    const pentaB = pentaSlotEnds(frame, b.vertexB);
    if (!triA || !triB || !pentaA || !pentaB) continue;
    const fit = kabschAlign([triA.a, triA.b, triB.a], [pentaA.a, pentaA.b, pentaB.a]);
    poses[b.face] = { rotation: fit.rotation, translation: fit.translation, center: origin };
  }
  return poses;
}

function pruneJacobianColumns(J: number[][], colThresh = 1e-8): number[][] {
  if (J.length === 0) return J;
  const n = J[0]?.length ?? 0;
  const keep: number[] = [];
  for (let j = 0; j < n; j++) {
    let nrm = 0;
    for (let i = 0; i < J.length; i++) nrm += J[i][j] * J[i][j];
    if (Math.sqrt(nrm) > colThresh) keep.push(j);
  }
  if (keep.length === 0 || keep.length === n) return J;
  return J.map((row) => keep.map((j) => row[j]));
}

/**
 * Local umbrella: 1 pentagon + 5 triangles. Pentagon pose is locked.
 * Generalized coordinates are the previous 50 DOF plus rigid δ_star.
 */
export function solveUmbrellaSubassembly(opts: {
  model: OrigamiModel;
  omegaT?: number;
  vertex?: number;
  reportJacobian?: boolean;
}): UmbrellaSolveResult {
  const omegaT = clampOmegaT(opts.omegaT ?? 0);
  const allocation = orchestrateTopology(20, { injectPentagons: true });
  const umbrella = extractUmbrellaSubassembly(allocation, opts.vertex ?? 0);
  const seeded = liftAtDrive(opts.model, omegaT);
  const side = seeded.lifted ? designSideLength(seeded.lifted) : 20;
  const nFace = umbrella.faces.length;
  const dummyTable = {
    unitCount: 20 as const,
    snapshotOmegaT: omegaT,
    snapshotAdsorb: 0,
    verification: 'unverified' as const,
    verificationNote: 'umbrella',
    unit1Mirrored: false,
    unit1Flipped: false,
    connections: [],
  };
  const origin: Vec3 = [0, 0, 0];
  const pentaPose: RigidPose = { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: origin, center: origin };
  const fail = (status: SolverStatus, note: string): UmbrellaSolveResult => ({
    vertex: umbrella.vertex,
    faces: umbrella.faces,
    bondCount: umbrella.bonds.length,
    dof: 0,
    iterations: 0,
    residualNorm: Infinity,
    maxEndpointError: Infinity,
    status,
    verdict: 'inconclusive',
    nextStep: note,
    singularity: null,
    deltaStar: 0,
  });
  const baseTri = driveToDihedrals(omegaT);
  const basePenta = drivePentaDihedrals(alphaC(omegaT));
  const cache = new Map<string, { fold: FoldResult; lifted: LiftedUnitRim | null }>();
  let faceThetas = Array.from({ length: nFace }, () => baseTri);
  let pentaTheta = basePenta;
  let liftedState = liftAllUnits(opts.model, faceThetas, cache);
  if (!liftedState || nFace !== 5 || umbrella.bonds.length !== 5) {
    return fail('no-rim', 'Umbrella extraction failed; cannot judge local feasibility.');
  }
  const scoreDelta = (frame: PentagonalSlotFrame) => {
    const poses = alignUmbrellaFaces(liftedState!.lifteds, frame, umbrella.bonds, origin);
    return residualNorm(mixedResiduals(dummyTable, liftedState!.lifteds, poses, [frame], [pentaPose], umbrella.bonds));
  };
  const scanned = searchStarDepth(side, pentaTheta, scoreDelta, 0);
  let deltaStar = clampStarDepth(scanned.deltaStar, side);
  let pentaFrame = foldPentagonFromTheta(side, pentaTheta, deltaStar);
  let facePoses = alignUmbrellaFaces(liftedState.lifteds, pentaFrame, umbrella.bonds, origin);
  const vertexPoses = [pentaPose];
  const polish = () => {
    pentaFrame = foldPentagonFromTheta(side, pentaTheta, deltaStar);
    facePoses = alignUmbrellaFaces(liftedState!.lifteds, pentaFrame, umbrella.bonds, origin);
    const residuals = mixedResiduals(dummyTable, liftedState!.lifteds, facePoses, [pentaFrame], vertexPoses, umbrella.bonds);
    return { residuals, chi: residualNorm(residuals) };
  };
  let { residuals: r, chi } = polish();
  let p = packUmbrella(faceThetas, pentaTheta, deltaStar, facePoses);
  const dof = p.length;
  let lambda = 1e-3;
  let iterations = 0;
  let lastJ: number[][] = [];
  const buildJacobian = () => {
    const J: number[][] = r.map(() => new Array<number>(dof).fill(0));
    const eps = 1e-5;
    const fill = (col: number, rj: number[]) => {
      for (let i = 0; i < r.length; i++) J[i][col] = ((rj[i] ?? 0) - r[i]) / eps;
    };
    for (let u = 0; u < nFace; u++) {
      for (let k = 0; k < 3; k++) {
        const trial = faceThetas.map((th) => clampUnitTheta([...th] as UnitTheta));
        trial[u] = clampUnitTheta([
          trial[u][0] + (k === 0 ? eps : 0),
          trial[u][1] + (k === 1 ? eps : 0),
          trial[u][2] + (k === 2 ? eps : 0),
        ]);
        const hit = liftUnitCached(opts.model, trial[u], cache);
        if (!hit.lifted) continue;
        const lifteds = liftedState!.lifteds.slice();
        lifteds[u] = hit.lifted;
        fill(u * 3 + k, mixedResiduals(dummyTable, lifteds, facePoses, [pentaFrame], vertexPoses, umbrella.bonds));
      }
    }
    for (let k = 0; k < 5; k++) {
      const trial = [...pentaTheta] as PentaTheta;
      trial[k] = Math.min(Math.PI, trial[k] + eps);
      const frames = [foldPentagonFromTheta(side, trial, deltaStar)];
      fill(nFace * 3 + k, mixedResiduals(dummyTable, liftedState!.lifteds, facePoses, frames, vertexPoses, umbrella.bonds));
    }
    {
      const trialD = clampStarDepth(deltaStar + eps, side);
      const frames = [foldPentagonFromTheta(side, pentaTheta, trialD)];
      fill(nFace * 3 + 5, mixedResiduals(dummyTable, liftedState!.lifteds, facePoses, frames, vertexPoses, umbrella.bonds));
    }
    for (let j = nFace * 3 + 6; j < dof; j++) {
      const trialP = p.slice();
      trialP[j] += eps;
      const u = unpackUmbrella(trialP, faceThetas, pentaTheta, facePoses);
      fill(j, mixedResiduals(dummyTable, liftedState!.lifteds, u.facePoses, [pentaFrame], vertexPoses, umbrella.bonds));
    }
    return J;
  };
  const maxIter = 24;
  for (let iter = 0; iter < maxIter; iter++) {
    if (chi < 1e-12) break;
    iterations = iter + 1;
    lastJ = buildJacobian();
    const jtJ: number[][] = Array.from({ length: dof }, () => new Array<number>(dof).fill(0));
    const jtr = new Array<number>(dof).fill(0);
    for (let i = 0; i < r.length; i++) {
      for (let j = 0; j < dof; j++) {
        jtr[j] += lastJ[i][j] * r[i];
        for (let k = 0; k < dof; k++) jtJ[j][k] += lastJ[i][j] * lastJ[i][k];
      }
    }
    let accepted = false;
    for (let attempt = 0; attempt < 6; attempt++) {
      const A = jtJ.map((row, i) => row.map((v, k) => v + (i === k ? lambda : 0)));
      const step = choleskySolve(A, jtr.map((v) => -v));
      if (!step) {
        lambda *= 8;
        continue;
      }
      const trialP = p.map((v, i) => v + step[i]);
      const u = unpackUmbrella(trialP, faceThetas, pentaTheta, facePoses);
      const faces = liftAllUnits(opts.model, u.faceThetas, cache);
      if (!faces) {
        lambda *= 8;
        continue;
      }
      const dTry = clampStarDepth(u.deltaStar, side);
      const frame = foldPentagonFromTheta(side, u.pentaTheta, dTry);
      const poses = alignUmbrellaFaces(faces.lifteds, frame, umbrella.bonds, origin);
      const rTry = mixedResiduals(dummyTable, faces.lifteds, poses, [frame], vertexPoses, umbrella.bonds);
      const chiTry = residualNorm(rTry);
      if (chiTry < chi) {
        p = packUmbrella(u.faceThetas, u.pentaTheta, dTry, poses);
        faceThetas = u.faceThetas;
        pentaTheta = u.pentaTheta;
        deltaStar = dTry;
        facePoses = poses;
        liftedState = faces;
        pentaFrame = frame;
        r = rTry;
        chi = chiTry;
        lambda = Math.max(lambda / 3, 1e-9);
        accepted = true;
        break;
      }
      lambda *= 8;
    }
    if (!accepted && lambda > 1e8) break;
  }
  const polished = polish();
  r = polished.residuals;
  chi = polished.chi;
  if (lastJ.length === 0 && opts.reportJacobian !== false) lastJ = buildJacobian();
  const maxEndpointError = umbrellaEndpointError(
    liftedState.lifteds,
    facePoses,
    pentaFrame,
    pentaPose,
    umbrella.bonds,
  );
  const status: SolverStatus = chi < 1e-10 && maxEndpointError < 1e-10 ? 'converged' : 'max-iterations';
  let singularity: JacobianSingularityReport | null = null;
  if (lastJ.length) {
    const activeJ = pruneJacobianColumns(lastJ);
    const raw = jacobianSingularityReport(activeJ);
    const closed = status === 'converged';
    const sigmas = jacobianSingularValues(activeJ);
    const kept = sigmas.filter((s) => s > 1e-8 * Math.max(sigmas[0] ?? 1, 1));
    const sigmaMinEff = kept[kept.length - 1] ?? 0;
    singularity = closed
      ? {
          ...raw,
          rank: kept.length,
          sigmaMin: sigmaMinEff,
          singular: false,
          conditionNumber: sigmaMinEff > 0 ? (sigmas[0] ?? 0) / sigmaMinEff : raw.conditionNumber,
          message: 'Closed; remaining kernel is gauge / δ–θ redundancy, not lock-up.',
        }
      : emitSingularity(raw);
  }
  const { verdict, nextStep } = classifyUmbrellaFeasibility(maxEndpointError, chi);
  return {
    vertex: umbrella.vertex,
    faces: umbrella.faces,
    bondCount: umbrella.bonds.length,
    dof,
    iterations: Math.max(iterations, 1),
    residualNorm: chi,
    maxEndpointError,
    status,
    verdict,
    nextStep,
    singularity,
    deltaStar,
  };
}
