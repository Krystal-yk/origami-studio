import type { OrigamiModel } from './OrigamiModel';
import type { FoldResult } from './foldTo3D';
import {
  detectInterUnitZeroThicknessCollisions,
} from './interference';
import {
  extractAssemblyQPointIds,
  liftAssemblyQPoints,
  sphericalPointAssembly,
  type ConnectionTable,
} from './connectionTable';
import type { DriveSafety } from './motionClamp';
import { dist } from './se3';

const MAX_POINT_FIT_RELATIVE_RESIDUAL = 1e-8;
const MAX_CONTACT_GAP = 1e-8;

/** Check one fitted multi-unit pose using the fixed q topology and zero-thickness panels. */
export function inspectFittedAssemblyPose(
  model: OrigamiModel,
  table: ConnectionTable,
  fold: FoldResult,
): DriveSafety {
  if (table.verification !== 'verified' || (table.unitCount !== 2 && !table.pointTemplate)) {
    return { safe: false, reason: 'The multi-unit q-point template is not verified.' };
  }
  if (fold.closureAudit?.status === 'failed') {
    return { safe: false, reason: 'The local unit hinge or closure constraints are not satisfied.' };
  }
  if (fold.facePanels.length === 0) {
    return { safe: false, reason: 'The unit has no detected rigid panels for collision screening.' };
  }
  const qIds = extractAssemblyQPointIds(model);
  if (!qIds) {
    return { safe: false, reason: 'The registered q-point topology is invalid.' };
  }
  let poses = table.seedPoses;
  if (table.unitCount !== 2) {
    const qPoints = liftAssemblyQPoints(model, qIds, fold);
    if (!qPoints || qPoints.length < 3) {
      return { safe: false, reason: 'The registered q points could not be lifted for this pose.' };
    }
    const qScale = Math.max(
      ...qPoints.flatMap((point, index) =>
        qPoints.slice(index + 1).map((other) => dist(point, other))),
    );
    if (!Number.isFinite(qScale) || qScale <= 0) {
      return { safe: false, reason: 'The folded q-point geometry is degenerate.' };
    }

    const assembly = sphericalPointAssembly(
      qPoints,
      table.unitCount,
      table.pointTemplate,
      table.seedPoses,
      table.templateQPointOrders,
    );
    if (!assembly) {
      return { safe: false, reason: 'The registered template could not fit the folded q points.' };
    }
    if (assembly.maxFaceFitResidual > qScale * MAX_POINT_FIT_RELATIVE_RESIDUAL) {
      return { safe: false, reason: 'The folded q points no longer rigidly fit the registered template.' };
    }
    poses = assembly.poses;
  }
  if (!poses || poses.length !== table.unitCount) {
    return { safe: false, reason: 'The verified assembly does not provide a pose for every unit.' };
  }

  const report = detectInterUnitZeroThicknessCollisions(
    model,
    fold,
    poses,
    qIds,
    table.connections,
    MAX_CONTACT_GAP,
    table.templateVertexContacts ?? [],
  );
  if (report.maxQContactGap > MAX_CONTACT_GAP) {
    return { safe: false, reason: `A declared q contact exceeds ${MAX_CONTACT_GAP} model units.` };
  }
  if (report.collidingPanelPairs.length > 0) {
    const first = report.collidingPanelPairs[0]!;
    return {
      safe: false,
      reason: `Zero-thickness panels intersect between units ${first.unitA + 1} and ${first.unitB + 1}.`,
    };
  }
  return { safe: true };
}
