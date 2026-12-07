import { OrigamiModel } from './OrigamiModel';
import { alphaC, clampOmegaT } from './alphaDrive';
import { extractUnitRim, type UnitRim } from './unitRim';
import { foldTo3DCore, type FoldResult } from './foldTo3D';
import { evaluateIntervalFoldClosure } from './intervalFoldClosure';
import { weldsActiveAtFold } from './closure';
import {
  interval,
  intervalAdd,
  intervalAtan,
  intervalCos,
  intervalDivide,
  intervalMultiply,
  intervalSqrt,
  intervalSubtract,
  type Interval,
} from './intervalCertification';

type IntervalVec3 = [Interval, Interval, Interval];

export type IntervalUnitRimPointResult =
  | { q: [IntervalVec3, IntervalVec3, IntervalVec3] }
  | { q: null; reason: string };

// Binary64 endpoints bracketing the mathematical value of pi.
const PI_ENCLOSURE = interval(3.141592653589793, 3.141592653589794);

function alphaCEnclosure(omegaT: number): Interval {
  const drive = alphaC(omegaT);
  if (drive === 0) return interval(0);
  const wt = clampOmegaT(omegaT);
  const numerator = intervalAdd(
    intervalMultiply(interval(2), intervalCos(interval(wt))),
    interval(1),
  );
  const argument = intervalDivide(numerator, intervalSqrt(interval(3)));
  const analytic = intervalSubtract(
    intervalDivide(PI_ENCLOSURE, interval(3)),
    intervalAtan(argument),
  );
  const representedDrive = alphaC(omegaT);
  return interval(
    Math.min(analytic.lower, representedDrive),
    Math.max(analytic.upper, representedDrive),
  );
}

/** Face whose three vertices are the interior hubs (no q). */
export function centralFaceId(model: OrigamiModel, rim: UnitRim): string | undefined {
  const hubs = new Set(rim.rays.flatMap((r) => [r.p90Id, r.p30Id]));
  const tips = new Set(rim.rays.map((r) => r.qId));
  let tagged: string | undefined;
  for (const face of model.faces.values()) {
    if (face.atomicKind === 'rtt-unit') tagged = face.id;
    if (face.vertexIds.length !== 3) continue;
    if (face.vertexIds.some((id) => tips.has(id))) continue;
    if (face.vertexIds.every((id) => hubs.has(id))) return face.id;
  }
  return tagged;
}

/**
 * Write the analytic flap–base dihedral α_C onto m1,m2,m3 only.
 * Interior mountains transmit the 1-DOF; a/b borders stay rigid (angle 0).
 */
export function applyAlphaDrive(model: OrigamiModel, omegaT: number, rim: UnitRim): number {
  const aC = alphaC(omegaT);
  const interior = new Set(rim.rays.map((r) => r.mId));
  for (const crease of model.creases.values()) {
    if (interior.has(crease.id)) {
      crease.type = 'mountain';
      crease.foldAngle = aC;
    } else if (crease.rimRole?.startsWith('a') || crease.rimRole?.startsWith('b')) {
      crease.foldAngle = 0;
    }
  }
  return aC;
}

/**
 * Forward kinematics of an unchanged analytic RTT source: central triangle
 * held as root, each flap rotated about m_i by α_C(ωt). Other units retain
 * their stored fold angles through generic rigid-panel propagation.
 */
export function foldUnitKinematic(model: OrigamiModel, omegaT: number): FoldResult {
  const rim = extractUnitRim(model);
  if (!rim || !model.validatedAnalyticRttUnitSource()) {
    return foldTo3DCore(model, Math.max(0.01, Math.min(0.99, omegaT / Math.PI)));
  }
  const clone = model.clone();
  applyAlphaDrive(clone, omegaT, rim);
  const root = centralFaceId(clone, rim);
  return foldTo3DCore(clone, 1, {
    applyWeldClosure: true,
    useExactFoldAngles: true,
    rootFaceId: root,
  });
}

/** Encloses the three q points under the analytic unit drive without weld corrections. */
export function foldUnitRimPointsInterval(
  model: OrigamiModel,
  omegaT: number,
): IntervalUnitRimPointResult {
  const clone = model.clone();
  const rim = extractUnitRim(clone);
  if (!rim || !clone.validatedAnalyticRttUnitSource()) {
    return { q: null, reason: 'The model is not an unchanged, registered analytic RTT source.' };
  }
  applyAlphaDrive(clone, omegaT, rim);
  const activeWelds = weldsActiveAtFold(clone, 1);
  if (activeWelds.length > 0) {
    return {
      q: null,
      reason: 'Interval q-point propagation does not yet enclose active weld-subtree corrections.',
    };
  }
  const rootFaceId = centralFaceId(clone, rim);
  if (!rootFaceId) {
    return { q: null, reason: 'The RTT unit central face could not be identified.' };
  }
  const fold = foldTo3DCore(clone, 1, {
    applyWeldClosure: false,
    solveWeldClosure: false,
    useExactFoldAngles: true,
    rootFaceId,
    includeMesh: false,
  });
  if (!fold.kinematicTree || !fold.closureAudit) {
    return { q: null, reason: 'The interval fold tree lacks stable closure provenance.' };
  }

  const driverCreases = new Set(rim.rays.map((ray) => ray.mId));
  const groups = [{
    id: 'analytic-alpha-drive',
    creaseIds: [...driverCreases],
  }];
  const dependentAngleBoxes = new Map<string, Interval>();
  for (const crease of clone.creases.values()) {
    if (crease.type !== 'mountain' && crease.type !== 'valley') continue;
    if (driverCreases.has(crease.id)) continue;
    const id = `fixed-${crease.id}`;
    groups.push({ id, creaseIds: [crease.id] });
    dependentAngleBoxes.set(id, interval(crease.foldAngle));
  }
  const evaluation = evaluateIntervalFoldClosure({
    model: clone,
    fold,
    groups,
    driverGroupId: 'analytic-alpha-drive',
    driverAngle: alphaCEnclosure(omegaT),
    dependentAngleBoxes,
  });
  const qPoints = rim.rays.map((ray) => evaluation.vertexPositions.get(ray.qId));
  if (qPoints.some((point) => !point)) {
    return { q: null, reason: 'Interval fold propagation did not place all three q vertices.' };
  }
  return {
    q: qPoints as [IntervalVec3, IntervalVec3, IntervalVec3],
  };
}
