import { TriangleToolParams } from './types';

export type TriangleAxisLeg = 'horizontal' | 'vertical';

/** Snap cursor to horizontal or vertical ray from anchor (smart template). */
export function snapAxisAlignedFromAnchor(
  anchor: { x: number; y: number },
  cursor: { x: number; y: number },
): { pt: { x: number; y: number }; leg: TriangleAxisLeg } {
  const dx = Math.abs(cursor.x - anchor.x);
  const dy = Math.abs(cursor.y - anchor.y);
  if (dx >= dy) {
    return { pt: { x: cursor.x, y: anchor.y }, leg: 'horizontal' };
  }
  return { pt: { x: anchor.x, y: cursor.y }, leg: 'vertical' };
}

/** Right triangle from anchor; legs from params only (90° at anchor). */
export function rightTrianglePointsSmart(
  anchor: { x: number; y: number },
  leg: TriangleAxisLeg,
  params: TriangleToolParams,
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const A = Math.max(0.1, params.rightLegA);
  const B = Math.max(0.1, params.rightLegB);
  if (leg === 'horizontal') {
    return [
      anchor,
      { x: anchor.x + A, y: anchor.y },
      { x: anchor.x, y: anchor.y + B },
    ];
  }
  return [
    anchor,
    { x: anchor.x, y: anchor.y + A },
    { x: anchor.x + B, y: anchor.y },
  ];
}

export function equilateralTrianglePointsSmart(
  anchor: { x: number; y: number },
  leg: TriangleAxisLeg,
  side: number,
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const s = Math.max(0.1, side);
  if (leg === 'horizontal') {
    return [
      anchor,
      { x: anchor.x + s, y: anchor.y },
      { x: anchor.x + s / 2, y: anchor.y + (s * Math.sqrt(3)) / 2 },
    ];
  }
  return [
    anchor,
    { x: anchor.x, y: anchor.y + s },
    { x: anchor.x - (s * Math.sqrt(3)) / 2, y: anchor.y + s / 2 },
  ];
}

/** Equilateral from directed edge p1→p2; apex on the left (CCW). */
export function equilateralFromEdge(
  p1: { x: number; y: number },
  p2: { x: number; y: number },
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const c = Math.cos(Math.PI / 3);
  const s = Math.sin(Math.PI / 3);
  return [p1, p2, { x: p1.x + dx * c - dy * s, y: p1.y + dx * s + dy * c }];
}

/** 30°-60°-90° with p1→p2 as the long right-angle leg. */
export function rightTriangle306090OnLongLeg(
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  awayFrom?: { x: number; y: number } | null,
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-9) return [p1, p2, p1];
  let nx = -dy / len;
  let ny = dx / len;
  const mx = (p1.x + p2.x) / 2;
  const my = (p1.y + p2.y) / 2;
  if (awayFrom && (mx - awayFrom.x) * nx + (my - awayFrom.y) * ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  const short = len / Math.sqrt(3);
  return [p1, p2, { x: p1.x + nx * short, y: p1.y + ny * short }];
}

export function isoscelesFromEdge(
  p1: { x: number; y: number },
  p2: { x: number; y: number },
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-9) return [p1, p2, p1];
  return [p1, p2, { x: p1.x - dy, y: p1.y + dx }];
}

export function isoscelesTrianglePointsSmart(
  anchor: { x: number; y: number },
  leg: TriangleAxisLeg,
  side: number,
): [{ x: number; y: number }, { x: number; y: number }, { x: number; y: number }] {
  const s = Math.max(0.1, side);
  if (leg === 'horizontal') {
    return [
      anchor,
      { x: anchor.x + s, y: anchor.y },
      { x: anchor.x, y: anchor.y + s },
    ];
  }
  return [
    anchor,
    { x: anchor.x, y: anchor.y + s },
    { x: anchor.x - s, y: anchor.y },
  ];
}
