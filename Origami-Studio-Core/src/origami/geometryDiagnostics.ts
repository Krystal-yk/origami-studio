/**
 * Read-only geometric baseline. Does not change fold, pairing, or assembly.
 * Numbers here are measurements of the current engine, not targets.
 */

import { OrigamiModel } from './OrigamiModel';
import { alphaC, COMPACT_OMEGA_T, pairHingeTheta } from './alphaDrive';
import { extractUnitRim, liftUnitRim, type UnitRim } from './unitRim';
import { foldUnitKinematic } from './unitKinematics';
import type { FoldResult } from './foldTo3D';
import { analyzeFoldCollisions } from './interference';
import {
  estimateFoldAxis,
  evaluateArrayedFold,
  identifyConnectingBorders,
  connectingHingeAngle,
  neighborUnitPairs,
  type ArrayedFoldMetrics,
  type EdgeFitMatch,
} from '../parametric/MultiUnitAssembler';
import type { ReschUnitCount } from '../parametric/TopologyPreset';
import { rebuildFaces } from './facetDetection';
import { stampRttMinimumUnit } from './shapes';

export interface EdgeLengthError {
  faceId: string;
  edge: string;
  length2d: number;
  length3d: number;
  absError: number;
  relError: number;
}

export interface SharedVertexSplit {
  vertexId: string;
  maxSplit: number;
  faceCount: number;
}

export interface InteriorCreaseAngle {
  creaseId: string;
  rimRole?: string;
  commandedAlphaC: number;
  measuredNormalAngle: number;
  absError: number;
}

export interface ConnectionResidual {
  unitA: number;
  unitB: number;
  slotA?: string;
  slotB?: string;
  kind?: 'a' | 'b' | 'q';
  /** Midpoint gap as currently stored on EdgeFitMatch. */
  midpointGap: number;
  length: number;
}

export interface AssemblyBaseline {
  unitCount: ReschUnitCount;
  omegaT: number;
  adsorb: number;
  alphaC: number;
  pairHingeTheta: number;
  connectingHingeAngleFromAxes: number;
  neighborPairCount: number;
  connections: ConnectionResidual[];
  maxMidpointGap: number;
  meanMidpointGap: number;
  metrics: ArrayedFoldMetrics;
  unitCollision: {
    hasCollision: boolean;
    creaseWarningCount: number;
    panelCollisionFaceCount: number;
    note: string;
  };
}

export interface UnitBaseline {
  omegaT: number;
  alphaC: number;
  faceCount: number;
  creaseCount: number;
  weldCount: number;
  edgeLengthErrors: EdgeLengthError[];
  maxEdgeAbsError: number;
  maxRelEdgeError: number;
  sharedVertexSplits: SharedVertexSplit[];
  maxSharedSplit: number;
  interiorCreases: InteriorCreaseAngle[];
  maxInteriorAngleError: number;
  panelsPlanar: boolean;
  rigidTree: boolean;
}

function dist3(a: [number, number, number], b: [number, number, number]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function dist2(
  model: OrigamiModel,
  aId: string,
  bId: string,
): number {
  const a = model.getVertex(aId)!;
  const b = model.getVertex(bId)!;
  return Math.hypot(b.x - a.x, b.y - a.y);
}

function clampDot(a: [number, number, number], b: [number, number, number]): number {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return Math.max(-1, Math.min(1, d));
}

function facesSharingCrease(model: OrigamiModel, v1: string, v2: string) {
  const out: string[] = [];
  for (const face of model.faces.values()) {
    const ids = face.vertexIds;
    for (let i = 0; i < ids.length; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % ids.length];
      if ((a === v1 && b === v2) || (a === v2 && b === v1)) {
        out.push(face.id);
        break;
      }
    }
  }
  return out;
}

/** Angle between mid-plane normals of the two faces adjacent to a crease. */
export function measuredFoldAngle(
  model: OrigamiModel,
  fold: FoldResult,
  creaseId: string,
): number | null {
  const c = model.getCrease(creaseId);
  if (!c) return null;
  const faceIds = facesSharingCrease(model, c.v1, c.v2);
  if (faceIds.length < 2) return null;
  const pa = fold.facePanels.find((p) => p.faceId === faceIds[0]);
  const pb = fold.facePanels.find((p) => p.faceId === faceIds[1]);
  if (!pa || !pb) return null;
  return Math.acos(clampDot(pa.normal, pb.normal));
}

export function diagnoseUnit(model: OrigamiModel, omegaT: number): UnitBaseline {
  const rim = extractUnitRim(model);
  const fold = foldUnitKinematic(model, omegaT);
  const aC = alphaC(omegaT);
  const edgeLengthErrors: EdgeLengthError[] = [];

  for (const face of model.faces.values()) {
    const panel = fold.facePanels.find((p) => p.faceId === face.id);
    if (!panel) continue;
    const ids = face.vertexIds;
    const n = ids.length;
    for (let i = 0; i < n; i++) {
      const aId = ids[i];
      const bId = ids[(i + 1) % n];
      const l2 = dist2(model, aId, bId);
      const l3 = dist3(panel.midPlaneVerts[i], panel.midPlaneVerts[(i + 1) % n]);
      const absError = Math.abs(l3 - l2);
      edgeLengthErrors.push({
        faceId: face.id,
        edge: `${aId}-${bId}`,
        length2d: l2,
        length3d: l3,
        absError,
        relError: l2 > 1e-12 ? absError / l2 : 0,
      });
    }
  }

  const byVertex = new Map<string, [number, number, number][]>();
  for (const face of model.faces.values()) {
    const panel = fold.facePanels.find((p) => p.faceId === face.id);
    if (!panel) continue;
    face.vertexIds.forEach((id, i) => {
      const list = byVertex.get(id) ?? [];
      list.push(panel.midPlaneVerts[i]);
      byVertex.set(id, list);
    });
  }
  const sharedVertexSplits: SharedVertexSplit[] = [];
  for (const [vertexId, pts] of byVertex) {
    let maxSplit = 0;
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        maxSplit = Math.max(maxSplit, dist3(pts[i], pts[j]));
      }
    }
    sharedVertexSplits.push({ vertexId, maxSplit, faceCount: pts.length });
  }

  const interiorCreases: InteriorCreaseAngle[] = [];
  const mIds = rim ? rim.rays.map((r) => r.mId) : [];
  for (const crease of model.creases.values()) {
    if (!mIds.includes(crease.id) && crease.type !== 'mountain') continue;
    if (crease.type === 'cut' || crease.patternBoundary) continue;
    const measured = measuredFoldAngle(model, fold, crease.id);
    if (measured == null) continue;
    interiorCreases.push({
      creaseId: crease.id,
      rimRole: crease.rimRole,
      commandedAlphaC: aC,
      measuredNormalAngle: measured,
      absError: Math.abs(measured - aC),
    });
  }

  const maxEdgeAbsError = edgeLengthErrors.reduce((m, e) => Math.max(m, e.absError), 0);
  const maxRelEdgeError = edgeLengthErrors.reduce((m, e) => Math.max(m, e.relError), 0);
  const maxSharedSplit = sharedVertexSplits.reduce((m, s) => Math.max(m, s.maxSplit), 0);
  const maxInteriorAngleError = interiorCreases.reduce((m, c) => Math.max(m, c.absError), 0);

  return {
    omegaT,
    alphaC: aC,
    faceCount: model.faces.size,
    creaseCount: model.creases.size,
    weldCount: model.closedLoopWelds.size,
    edgeLengthErrors,
    maxEdgeAbsError,
    maxRelEdgeError,
    sharedVertexSplits,
    maxSharedSplit,
    interiorCreases,
    maxInteriorAngleError,
    panelsPlanar: fold.facePanels.every((p) => p.midPlaneVerts.length === 3),
    rigidTree: maxSharedSplit < 1e-8 && maxRelEdgeError < 1e-10,
  };
}

function connectionsFromFits(fits: EdgeFitMatch[]): ConnectionResidual[] {
  return fits.map((f) => ({
    unitA: f.unitA,
    unitB: f.unitB,
    slotA: f.slotA,
    slotB: f.slotB,
    kind: f.kind,
    midpointGap: f.gap,
    length: f.length,
  }));
}

export function diagnoseAssembly(
  model: OrigamiModel,
  unitCount: ReschUnitCount,
  omegaT: number,
  adsorb: number,
): AssemblyBaseline {
  const rim = extractUnitRim(model);
  const fold = foldUnitKinematic(model, omegaT);
  const axis = estimateFoldAxis(fold);
  const lifted = rim ? liftUnitRim(model, rim, fold) : null;
  const identified = identifyConnectingBorders(
    new Float32Array(0),
    fold.positions,
    unitCount,
    axis,
    undefined,
    adsorb,
    fold.indices,
    lifted,
    omegaT,
  );
  const metrics = evaluateArrayedFold(
    fold,
    unitCount,
    undefined,
    axis,
    new Float32Array(0),
    adsorb,
    lifted,
    omegaT,
  );
  const collision = analyzeFoldCollisions(model, omegaT / Math.PI, fold);
  const connections = connectionsFromFits(identified.edgeFits);
  const gaps = connections.map((c) => c.midpointGap);
  const maxMidpointGap = gaps.reduce((m, g) => Math.max(m, g), 0);
  const meanMidpointGap = gaps.length ? gaps.reduce((s, g) => s + g, 0) / gaps.length : 0;

  return {
    unitCount,
    omegaT,
    adsorb,
    alphaC: alphaC(omegaT),
    pairHingeTheta: pairHingeTheta(omegaT),
    connectingHingeAngleFromAxes: connectingHingeAngle(unitCount),
    neighborPairCount: unitCount === 2 ? 1 : neighborUnitPairs(unitCount).length,
    connections,
    maxMidpointGap,
    meanMidpointGap,
    metrics,
    unitCollision: {
      hasCollision: collision.hasCollision,
      creaseWarningCount: collision.creaseWarnings.length,
      panelCollisionFaceCount: collision.panelCollisionFaceIds.size,
      note:
        'Collision uses the source unit, not N arrayed copies. Crease warnings use model.foldAngle (stamp default π/2) via effectiveFold, not the kinematic clone α_C.',
    },
  };
}

export function makeDiagnosticRttModel(side = 20, gamma = 1): { model: OrigamiModel; rim: UnitRim } {
  const model = new OrigamiModel(0.05);
  stampRttMinimumUnit(model, { x: 0, y: 0 }, side, undefined, gamma);
  rebuildFaces(model);
  const rim = extractUnitRim(model);
  if (!rim) throw new Error('RTT rim not detected');
  return { model, rim };
}

export const DIAGNOSTIC_POSES = {
  flat: 0,
  compact: COMPACT_OMEGA_T,
  folded90: Math.PI,
} as const;
