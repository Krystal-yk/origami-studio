/**
 * Shared 30-60-90 flap metric for TriangularReschUnit and PentagonalReschUnit.
 * Mountain m is the long leg (core side). Explicit trig, no fitted ratios.
 *
 *   a = m · tan(30°)     short leg
 *   b = m / cos(30°)     hypotenuse
 */

export const RESCH_ANGLE_30 = Math.PI / 6;
export const RESCH_ANGLE_60 = Math.PI / 3;
export const RESCH_ANGLE_90 = Math.PI / 2;

export interface ReschFlapMetric {
  mountain: number;
  a: number;
  b: number;
  angleAtP90: number;
  angleAtP30: number;
  angleAtQ: number;
}

export function reschFlapMetric(mountain: number): ReschFlapMetric {
  const m = Math.max(mountain, 1e-9);
  return {
    mountain: m,
    a: m * Math.tan(RESCH_ANGLE_30),
    b: m / Math.cos(RESCH_ANGLE_30),
    angleAtP90: RESCH_ANGLE_90,
    angleAtP30: RESCH_ANGLE_30,
    angleAtQ: RESCH_ANGLE_60,
  };
}
