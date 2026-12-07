/**
 * Screen-space snap *search*. Collects candidates and picks one for preview.
 * Never mutates the model — topology writes happen only when the caller
 * commits an edit using the chosen vertex/edge identity.
 */

import type { OrigamiModel } from './OrigamiModel';
import { undirectedEdgeKey } from './geometryIdentity';

export type SnapKind =
  | 'vertex'
  | 'edge'
  | 'intersection'
  | 'grid'
  | 'parallel'
  | 'perpendicular'
  | 'angle'
  | 'free';

export const DEFAULT_SNAP_PRIORITY: SnapKind[] = [
  'vertex',
  'intersection',
  'edge',
  'grid',
  'perpendicular',
  'parallel',
  'angle',
  'free',
];

export const DEFAULT_SNAP_RADIUS_PX = 12;

export interface SnapPoint {
  x: number;
  y: number;
}

export interface SnapCandidate {
  kind: SnapKind;
  point: SnapPoint;
  /** Distance used for ranking: screen pixels when ppu > 0, else model units. */
  screenDistance: number;
  vertexId?: string;
  creaseId?: string;
  guide?: { from: SnapPoint; to: SnapPoint };
}

export interface SnapSearchOptions {
  point: SnapPoint;
  /** Interactive radius in CSS pixels. */
  radiusPx?: number;
  /**
   * CSS pixels per model unit (svg width / viewBox.w).
   * When 0, distances fall back to model units against `radiusModel`.
   */
  pixelsPerModelUnit?: number;
  /** Used only when pixelsPerModelUnit is 0. */
  radiusModel?: number;
  enable?: Partial<Record<SnapKind, boolean>>;
  gridStep?: number;
  lastAnchor?: SnapPoint;
  angleIncrementDeg?: number;
  priority?: SnapKind[];
}

function dist(a: SnapPoint, b: SnapPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function rankingDistance(
  a: SnapPoint,
  b: SnapPoint,
  ppu: number,
): number {
  const d = dist(a, b);
  return ppu > 0 ? d * ppu : d;
}

function radiusLimit(opts: SnapSearchOptions): number {
  const ppu = opts.pixelsPerModelUnit ?? 0;
  if (ppu > 0) return opts.radiusPx ?? DEFAULT_SNAP_RADIUS_PX;
  return opts.radiusModel ?? 1e-2;
}

function enabled(opts: SnapSearchOptions, kind: SnapKind): boolean {
  return opts.enable?.[kind] !== false;
}

function closestPointOnSegment(
  p: SnapPoint,
  a: SnapPoint,
  b: SnapPoint,
): { point: SnapPoint; t: number } {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return { point: { x: a.x, y: a.y }, t: 0 };
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2));
  return { point: { x: a.x + t * dx, y: a.y + t * dy }, t };
}

function segmentIntersection(
  a: SnapPoint,
  b: SnapPoint,
  c: SnapPoint,
  d: SnapPoint,
): SnapPoint | null {
  const rX = b.x - a.x;
  const rY = b.y - a.y;
  const sX = d.x - c.x;
  const sY = d.y - c.y;
  const denom = rX * sY - rY * sX;
  if (Math.abs(denom) < 1e-14) return null;
  const t = ((c.x - a.x) * sY - (c.y - a.y) * sX) / denom;
  const u = ((c.x - a.x) * rY - (c.y - a.y) * rX) / denom;
  if (t < 1e-6 || t > 1 - 1e-6 || u < 1e-6 || u > 1 - 1e-6) return null;
  return { x: a.x + t * rX, y: a.y + t * rY };
}

export function collectSnapCandidates(
  model: OrigamiModel,
  opts: SnapSearchOptions,
): SnapCandidate[] {
  const p = opts.point;
  const ppu = opts.pixelsPerModelUnit ?? 0;
  const limit = radiusLimit(opts);
  const out: SnapCandidate[] = [];

  if (enabled(opts, 'vertex')) {
    for (const v of model.vertices.values()) {
      const d = rankingDistance(p, v, ppu);
      if (d <= limit) {
        out.push({
          kind: 'vertex',
          point: { x: v.x, y: v.y },
          screenDistance: d,
          vertexId: v.id,
        });
      }
    }
  }

  if (enabled(opts, 'edge')) {
    for (const c of model.creases.values()) {
      const a = model.getVertex(c.v1);
      const b = model.getVertex(c.v2);
      if (!a || !b) continue;
      const hit = closestPointOnSegment(p, a, b);
      const d = rankingDistance(p, hit.point, ppu);
      if (d <= limit) {
        const endpoint =
          dist(hit.point, a) <= 1e-12 ? a.id
            : dist(hit.point, b) <= 1e-12 ? b.id
              : undefined;
        out.push({
          kind: 'edge',
          point: hit.point,
          screenDistance: d,
          creaseId: c.id,
          vertexId: endpoint,
          guide: { from: { x: a.x, y: a.y }, to: { x: b.x, y: b.y } },
        });
      }
    }
  }

  if (enabled(opts, 'intersection')) {
    const creases = Array.from(model.creases.values());
    const seen = new Set<string>();
    for (let i = 0; i < creases.length; i++) {
      const ca = creases[i];
      const a1 = model.getVertex(ca.v1);
      const a2 = model.getVertex(ca.v2);
      if (!a1 || !a2) continue;
      for (let j = i + 1; j < creases.length; j++) {
        const cb = creases[j];
        if (undirectedEdgeKey(ca.v1, ca.v2) === undirectedEdgeKey(cb.v1, cb.v2)) continue;
        const b1 = model.getVertex(cb.v1);
        const b2 = model.getVertex(cb.v2);
        if (!b1 || !b2) continue;
        const hit = segmentIntersection(a1, a2, b1, b2);
        if (!hit) continue;
        const key = `${hit.x.toFixed(9)}:${hit.y.toFixed(9)}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const d = rankingDistance(p, hit, ppu);
        if (d <= limit) {
          out.push({
            kind: 'intersection',
            point: hit,
            screenDistance: d,
          });
        }
      }
    }
  }

  if (enabled(opts, 'grid') && (opts.gridStep ?? 0) > 0) {
    const step = opts.gridStep!;
    const gx = Math.round(p.x / step) * step;
    const gy = Math.round(p.y / step) * step;
    const gp = { x: gx, y: gy };
    const d = rankingDistance(p, gp, ppu);
    if (d <= limit) {
      out.push({ kind: 'grid', point: gp, screenDistance: d });
    }
  }

  const last = opts.lastAnchor;
  if (last) {
    const dx = p.x - last.x;
    const dy = p.y - last.y;
    const span = Math.hypot(dx, dy);
    if (span > 1e-9) {
      if (enabled(opts, 'parallel') || enabled(opts, 'perpendicular')) {
        for (const c of model.creases.values()) {
          const a = model.getVertex(c.v1);
          const b = model.getVertex(c.v2);
          if (!a || !b) continue;
          const ex = b.x - a.x;
          const ey = b.y - a.y;
          const elen = Math.hypot(ex, ey);
          if (elen < 1e-9) continue;
          const ux = ex / elen;
          const uy = ey / elen;
          if (enabled(opts, 'parallel')) {
            const t = (p.x - last.x) * ux + (p.y - last.y) * uy;
            const pt = { x: last.x + t * ux, y: last.y + t * uy };
            const d = rankingDistance(p, pt, ppu);
            if (d <= limit) {
              out.push({
                kind: 'parallel',
                point: pt,
                screenDistance: d,
                creaseId: c.id,
                guide: {
                  from: { x: last.x - ux * 1e3, y: last.y - uy * 1e3 },
                  to: { x: last.x + ux * 1e3, y: last.y + uy * 1e3 },
                },
              });
            }
          }
          if (enabled(opts, 'perpendicular')) {
            const nx = -uy;
            const ny = ux;
            const t = (p.x - last.x) * nx + (p.y - last.y) * ny;
            const pt = { x: last.x + t * nx, y: last.y + t * ny };
            const d = rankingDistance(p, pt, ppu);
            if (d <= limit) {
              out.push({
                kind: 'perpendicular',
                point: pt,
                screenDistance: d,
                creaseId: c.id,
                guide: {
                  from: { x: last.x - nx * 1e3, y: last.y - ny * 1e3 },
                  to: { x: last.x + nx * 1e3, y: last.y + ny * 1e3 },
                },
              });
            }
          }
        }
      }
      if (enabled(opts, 'angle')) {
        const inc = ((opts.angleIncrementDeg ?? 15) * Math.PI) / 180;
        const theta = Math.atan2(dy, dx);
        const snapped = Math.round(theta / inc) * inc;
        const pt = {
          x: last.x + span * Math.cos(snapped),
          y: last.y + span * Math.sin(snapped),
        };
        const d = rankingDistance(p, pt, ppu);
        if (d <= limit * 1.2) {
          out.push({
            kind: 'angle',
            point: pt,
            screenDistance: d,
            guide: {
              from: last,
              to: {
                x: last.x + Math.cos(snapped) * 1e3,
                y: last.y + Math.sin(snapped) * 1e3,
              },
            },
          });
        }
      }
    }
  }

  return out;
}

export function pickSnapCandidate(
  candidates: SnapCandidate[],
  priority: SnapKind[] = DEFAULT_SNAP_PRIORITY,
): SnapCandidate | null {
  if (candidates.length === 0) return null;
  const rank = new Map(priority.map((k, i) => [k, i]));
  const sorted = [...candidates].sort((a, b) => {
    const ra = rank.get(a.kind) ?? 99;
    const rb = rank.get(b.kind) ?? 99;
    if (ra !== rb) return ra - rb;
    return a.screenDistance - b.screenDistance;
  });
  return sorted[0];
}

/** Preview helper: search + pick, or a free point. Does not write topology. */
export function previewSnap(
  model: OrigamiModel,
  opts: SnapSearchOptions,
): SnapCandidate {
  const picked = pickSnapCandidate(
    collectSnapCandidates(model, opts),
    opts.priority,
  );
  if (picked) return picked;
  return {
    kind: 'free',
    point: opts.point,
    screenDistance: 0,
  };
}
