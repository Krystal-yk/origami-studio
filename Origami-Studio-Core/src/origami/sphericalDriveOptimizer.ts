import { COMPACT_OMEGA_T } from './alphaDrive';
import {
  buildRuleBasedConnectionTable,
  extractAssemblyQPointIds,
  inferPointAssemblyTemplate,
  sphericalPointAssembly,
} from './connectionTable';
import { detectInterUnitZeroThicknessCollisions } from './interference';
import { foldUnitKinematic } from './unitKinematics';
import { buildPosedFoldMesh } from './rigidAssemblySolver';
import { measureUnitSolidAngle } from './reschUnitKinematics';
import { extractUnitRim, liftUnitRim } from './unitRim';
import { evaluateGeometricConstraints } from './constraintResiduals';
import { screenAnalyticDrivePath, type DriveSweepEvidence } from './sweptAssemblyCollision';
import { dist, type Vec3 } from './se3';
import type { ReschUnitCount } from '../parametric/TopologyPreset';
import type { OrigamiModel } from './OrigamiModel';

export type PolyhedralReschUnitCount = Exclude<ReschUnitCount, 2>;

export interface SphericalDriveChoice {
  omegaT: number;
  radialDeviation: number;
  /** Absolute local RTT Ω difference from the mean 4π/N target. */
  localSolidAngleResidual: number;
  /** Maximum local RTT Ω difference from any reference polyhedral face Ω. */
  maxTemplateFaceSolidAngleDeviation: number;
  maxFaceFitResidual: number;
  templateScaleFactor: number;
  templateFaceCenterRadii: number[];
  maxQContactGap: number;
  maxUnitWeldGap: number;
  maxUnitHingeResidual: number;
  maxUnitSharedVertexGap: number;
  evaluatedSampleCount: number;
  driveSweep: DriveSweepEvidence;
}

export function measureMeshRadialDeviation(positions: Float32Array): number {
  if (positions.length < 3 || positions.length % 3 !== 0) return Number.POSITIVE_INFINITY;
  const vertexCount = positions.length / 3;
  const center: Vec3 = [0, 0, 0];
  for (let index = 0; index < positions.length; index += 3) {
    center[0] += positions[index]! / vertexCount;
    center[1] += positions[index + 1]! / vertexCount;
    center[2] += positions[index + 2]! / vertexCount;
  }
  const radii: number[] = [];
  for (let index = 0; index < positions.length; index += 3) {
    radii.push(Math.hypot(
      positions[index]! - center[0],
      positions[index + 1]! - center[1],
      positions[index + 2]! - center[2],
    ));
  }
  const mean = radii.reduce((sum, radius) => sum + radius, 0) / radii.length;
  if (!(mean > 1e-12) || !Number.isFinite(mean)) return Number.POSITIVE_INFINITY;
  return Math.max(...radii.map((radius) => Math.abs(radius - mean))) / mean;
}

export function findSphericalDriveChoice(
  model: OrigamiModel,
  unitCount: PolyhedralReschUnitCount,
  startOmegaT = COMPACT_OMEGA_T,
): SphericalDriveChoice | null {
  if (
    model.reschUnitKind !== 'triangular'
    || !model.isHomogeneousTriangularResch()
    || !model.validatedAnalyticRttUnitSource()
  ) {
    throw new Error('Sampled spherical drive fitting requires an unchanged, registered analytic triangular RTT unit.');
  }
  if (
    model.actuators.size > 0
    || model.groups.size > 0
    || [...model.constraints.values()].some((constraint) => !constraint.kind.endsWith('2d'))
  ) {
    throw new Error('Sampled spherical drive fitting does not support live actuators, motion groups, or 3D user constraints.');
  }
  const geometricConstraints = evaluateGeometricConstraints(model);
  if (geometricConstraints.status !== 'ok') {
    throw new Error(`Sampled spherical drive fitting requires satisfied 2D constraints: ${geometricConstraints.message}`);
  }
  const qPointIds = extractAssemblyQPointIds(model);
  if (!qPointIds || qPointIds.length !== 3) {
    throw new Error('Sampled spherical drive fitting requires an ordered three-point Resch q rim.');
  }
  const template = inferPointAssemblyTemplate(unitCount, 3);
  if (!template) throw new Error(`No polyhedral solid-angle reference is available for ${unitCount}U.`);
  const rim = extractUnitRim(model);
  if (!rim) throw new Error('Sampled spherical drive fitting requires a valid Resch q rim.');
  const table = buildRuleBasedConnectionTable(model, unitCount, 0, template);
  if (table.verification !== 'verified' || !table.pointTemplate) {
    throw new Error(table.verificationNote || `${unitCount}U polyhedral face fit failed validation.`);
  }

  const candidates = new Set<number>([
    ...Array.from({ length: 64 }, (_, index) => (Math.PI * (index + 1)) / 64),
    COMPACT_OMEGA_T,
  ]);
  const choices: Array<Omit<SphericalDriveChoice, 'driveSweep'>> = [];
  let evaluatedSampleCount = 0;

  for (const omegaT of candidates) {
    const fold = foldUnitKinematic(model, omegaT);
    const closureAudit = fold.closureAudit;
    if (!closureAudit || closureAudit.status !== 'measured-constraints-satisfied') continue;

    const qPoints: Vec3[] = [];
    for (const id of qPointIds) {
      const point = fold.vertexPositions.get(id);
      if (!point) break;
      qPoints.push(point);
    }
    if (
      qPoints.length !== qPointIds.length
      || qPoints.some((point) => point.some((coordinate) => !Number.isFinite(coordinate)))
    ) continue;
    const assembly = sphericalPointAssembly(
      qPoints,
      unitCount,
      template,
      undefined,
      table.templateQPointOrders,
    );
    if (!assembly) continue;
    const qSide = qPoints.reduce((sum, point, index) =>
      sum + dist(point, qPoints[(index + 1) % qPoints.length]!), 0) / qPoints.length;
    if (
      !Number.isFinite(assembly.maxFaceFitResidual)
      || assembly.maxFaceFitResidual > qSide * 1e-8
    ) continue;

    const collision = detectInterUnitZeroThicknessCollisions(
      model,
      fold,
      assembly.poses,
      qPointIds,
      assembly.connections,
      1e-8,
      assembly.templateVertexContacts,
    );
    evaluatedSampleCount++;
    if (
      collision.collidingUnitPairs.length > 0
      || !Number.isFinite(collision.maxQContactGap)
      || collision.maxQContactGap >= 1e-8
    ) continue;

    const radialDeviation = measureMeshRadialDeviation(
      buildPosedFoldMesh(fold, assembly.poses).positions,
    );
    if (!Number.isFinite(radialDeviation)) continue;
    const lifted = liftUnitRim(model, rim, fold);
    if (!lifted) continue;
    const localSolidAngle = measureUnitSolidAngle(lifted);
    const localSolidAngleResidual = Math.abs(localSolidAngle - (4 * Math.PI) / unitCount);
    const templateFaceAngles = assembly.faceSolidAngles;
    if (
      !Number.isFinite(localSolidAngle)
      || templateFaceAngles.length !== unitCount
      || templateFaceAngles.some((angle) => !Number.isFinite(angle))
    ) continue;
    const maxTemplateFaceSolidAngleDeviation = Math.max(
      ...templateFaceAngles.map((angle) => Math.abs(localSolidAngle - angle)),
    );

    const choice: Omit<SphericalDriveChoice, 'driveSweep'> = {
      omegaT,
      radialDeviation,
      localSolidAngleResidual,
      maxTemplateFaceSolidAngleDeviation,
      maxFaceFitResidual: assembly.maxFaceFitResidual,
      templateScaleFactor: assembly.templateScaleFactor,
      templateFaceCenterRadii: [...assembly.faceCenterRadii],
      maxQContactGap: collision.maxQContactGap,
      maxUnitWeldGap: closureAudit.maxWeldGap,
      maxUnitHingeResidual: closureAudit.maxHingeResidual,
      maxUnitSharedVertexGap: closureAudit.maxSharedVertexGap,
      evaluatedSampleCount,
    };
    choices.push(choice);
  }

  const sortedChoices = choices.sort((a, b) =>
    a.radialDeviation - b.radialDeviation
    || Math.abs(a.omegaT - COMPACT_OMEGA_T) - Math.abs(b.omegaT - COMPACT_OMEGA_T));
  let bestCollisionChoice: SphericalDriveChoice | null = null;
  for (const choice of sortedChoices) {
    const driveSweep = screenAnalyticDrivePath(model, unitCount, choice.omegaT, table, startOmegaT);
    const completeChoice = { ...choice, evaluatedSampleCount, driveSweep };
    if (driveSweep.status === 'collision-detected') {
      bestCollisionChoice ??= completeChoice;
      continue;
    }
    return completeChoice;
  }
  return bestCollisionChoice;
}
