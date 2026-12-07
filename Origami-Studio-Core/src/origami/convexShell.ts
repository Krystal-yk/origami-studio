import type { FoldResult } from './foldTo3D';
import {
  applyPose,
  isFinitePose,
  type RigidPose,
  type Vec3,
} from './se3';

export interface ConvexPanelShellInspection {
  status: 'convex' | 'non-convex' | 'not-certified';
  panelCount: number;
  pointCount: number;
  tolerance: number;
  maxOutwardViolation: number;
  violatingPanelIds: string[];
}

function polygonNormal(points: readonly Vec3[]): Vec3 | null {
  const normal: Vec3 = [0, 0, 0];
  for (let index = 0; index < points.length; index++) {
    const current = points[index]!;
    const next = points[(index + 1) % points.length]!;
    normal[0] += (current[1] - next[1]) * (current[2] + next[2]);
    normal[1] += (current[2] - next[2]) * (current[0] + next[0]);
    normal[2] += (current[0] - next[0]) * (current[1] + next[1]);
  }
  const length = Math.hypot(...normal);
  if (!Number.isFinite(length) || length <= Number.EPSILON) return null;
  return [normal[0] / length, normal[1] / length, normal[2] / length];
}

/**
 * Checks that every transformed panel is an outward supporting patch of the
 * convex hull of all unit panel vertices. Gaps between panels are permitted.
 */
export function inspectConvexPanelShell(
  foldResult: FoldResult,
  poses: readonly RigidPose[],
): ConvexPanelShellInspection {
  if (
    poses.length === 0
    || poses.some((pose) => !isFinitePose(pose))
    || foldResult.facePanels.length === 0
  ) {
    return {
      status: 'not-certified',
      panelCount: foldResult.facePanels.length * poses.length,
      pointCount: 0,
      tolerance: 0,
      maxOutwardViolation: Infinity,
      violatingPanelIds: [],
    };
  }
  const panels = poses.flatMap((pose, unitIndex) =>
    foldResult.facePanels.map((panel) => ({
      id: `unit-${unitIndex}:${panel.faceId}`,
      points: panel.midPlaneVerts.map((point) => applyPose(point, pose)),
    })));
  if (panels.some(({ points }) =>
    points.length < 3
    || points.some((point) => point.some((coordinate) => !Number.isFinite(coordinate))))) {
    return {
      status: 'not-certified',
      panelCount: panels.length,
      pointCount: panels.reduce((sum, panel) => sum + panel.points.length, 0),
      tolerance: 0,
      maxOutwardViolation: Infinity,
      violatingPanelIds: [],
    };
  }

  const allPoints = panels.flatMap((panel) => panel.points);
  const center: Vec3 = [0, 0, 0];
  for (const point of allPoints) {
    center[0] += point[0] / allPoints.length;
    center[1] += point[1] / allPoints.length;
    center[2] += point[2] / allPoints.length;
  }
  const relativePoints = allPoints.map((point) => [
    point[0] - center[0],
    point[1] - center[1],
    point[2] - center[2],
  ] as Vec3);
  const scale = Math.max(1, ...relativePoints.map((point) => Math.hypot(...point)));
  const tolerance = 256 * Number.EPSILON * scale;
  let maxOutwardViolation = 0;
  const violatingPanelIds: string[] = [];

  for (const panel of panels) {
    const localCenter: Vec3 = [0, 0, 0];
    for (const point of panel.points) {
      localCenter[0] += point[0] / panel.points.length;
      localCenter[1] += point[1] / panel.points.length;
      localCenter[2] += point[2] / panel.points.length;
    }
    const normal = polygonNormal(panel.points);
    if (!normal) {
      return {
        status: 'not-certified',
        panelCount: panels.length,
        pointCount: allPoints.length,
        tolerance,
        maxOutwardViolation: Infinity,
        violatingPanelIds: [panel.id],
      };
    }
    const outwardSign = (
      normal[0] * (localCenter[0] - center[0])
      + normal[1] * (localCenter[1] - center[1])
      + normal[2] * (localCenter[2] - center[2])
    );
    if (!Number.isFinite(outwardSign) || Math.abs(outwardSign) <= tolerance) {
      return {
        status: 'not-certified',
        panelCount: panels.length,
        pointCount: allPoints.length,
        tolerance,
        maxOutwardViolation: Infinity,
        violatingPanelIds: [panel.id],
      };
    }
    const outward: Vec3 = outwardSign > 0
      ? normal
      : [-normal[0], -normal[1], -normal[2]];
    let panelViolation = 0;
    for (const point of allPoints) {
      const signedDistance = (
        (point[0] - localCenter[0]) * outward[0]
        + (point[1] - localCenter[1]) * outward[1]
        + (point[2] - localCenter[2]) * outward[2]
      );
      panelViolation = Math.max(panelViolation, signedDistance);
    }
    maxOutwardViolation = Math.max(maxOutwardViolation, panelViolation);
    if (panelViolation > tolerance) violatingPanelIds.push(panel.id);

    const nonPlanarity = Math.max(...panel.points.map((point) => Math.abs(
      (point[0] - localCenter[0]) * outward[0]
      + (point[1] - localCenter[1]) * outward[1]
      + (point[2] - localCenter[2]) * outward[2],
    )));
    if (nonPlanarity > tolerance) {
      return {
        status: 'not-certified',
        panelCount: panels.length,
        pointCount: allPoints.length,
        tolerance,
        maxOutwardViolation: Math.max(maxOutwardViolation, nonPlanarity),
        violatingPanelIds: [panel.id],
      };
    }
  }
  return {
    status: violatingPanelIds.length === 0 ? 'convex' : 'non-convex',
    panelCount: panels.length,
    pointCount: allPoints.length,
    tolerance,
    maxOutwardViolation,
    violatingPanelIds,
  };
}
