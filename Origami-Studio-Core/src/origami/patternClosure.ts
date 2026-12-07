/**
 * Pattern-level closure layers. Distinct from rigid-assembly evidence:
 *   topologyClosed  — every interior crease is shared by exactly two faces
 *   geometryClosed  — no geometric-coincident vertex pair that is not shared
 *   kinematicLoopClosed — never decided here; that is the SE(3) solver
 *
 * An open boundary (incidence 1) is legal and does *not* mark the pattern
 * topology-invalid. A tiny residual is never enough to claim foldability.
 */

import type { OrigamiModel } from './OrigamiModel';
import {
  classifyVertexPair,
  creaseIncidenceCount,
  COORDINATE_NEAR_TOL,
  GEOMETRIC_COINCIDENT_TOL,
} from './geometryIdentity';
import { validatePattern, type TopologyIssue } from './topologyTxn';
import { omegaDefectResidual } from './constraintResiduals';
import { numericRank } from './se3';
import type { ReschUnitCount } from '../parametric/TopologyPreset';

export type SphericalUnitCount = 2 | 6 | 8 | 12 | 20;

export interface RigidOmegaCheck {
  unitCount: ReschUnitCount;
  chi: number;
  omegaTarget: number;
  omegaResidual: number;
  jacobianRank: number;
  jacobianNullity: number;
  expectedDof: number;
  mobilityOk: boolean;
  isClosed: boolean;
  note: string;
}

/**
 * Euler χ for the intended shell. 2U is a bipolar pair (χ=0), not a sphere.
 * 6/8/12/20 use spherical layouts (χ=2). Ω alone never unlocks isClosed.
 */
export function shellEulerChi(unitCount: ReschUnitCount): number {
  return unitCount === 2 ? 0 : 2;
}

/**
 * Gauss–Bonnet / solid-angle rigid-closure gate.
 * isClosed is true only when the measured Ω residual is within tolerance
 * *and* the assembly Jacobian has the expected mobility. A tiny Ω residual
 * or a boolean flag by itself is not enough.
 */
export function checkRigidClosureOmega(
  unitCount: ReschUnitCount,
  opts?: {
    omegaTotal?: number;
    jacobian?: number[][];
    expectedDof?: number;
    omegaTol?: number;
  },
): RigidOmegaCheck {
  const chi = shellEulerChi(unitCount);
  const omegaTarget = 2 * Math.PI * chi;
  const omegaTol = opts?.omegaTol ?? 1e-3;
  const expectedDof = opts?.expectedDof ?? 0;
  const measured = opts?.omegaTotal;
  const omegaResidual = measured == null
    ? Infinity
    : omegaDefectResidual(measured, chi);
  const nParams = opts?.jacobian?.[0]?.length ?? 0;
  const jacobianRank = opts?.jacobian ? numericRank(opts.jacobian) : 0;
  const jacobianNullity = Math.max(0, nParams - jacobianRank);
  const mobilityOk = opts?.jacobian != null
    && nParams > 0
    && jacobianNullity <= expectedDof
    && jacobianRank >= Math.max(1, nParams - expectedDof);
  const omegaOk = Number.isFinite(omegaResidual) && omegaResidual <= omegaTol;
  const isClosed = omegaOk && mobilityOk;
  let note = 'Ω residual and Jacobian mobility are both required.';
  if (measured == null) note = 'Ω was not measured; rigid closure stays locked.';
  else if (!opts?.jacobian) note = 'Jacobian was not supplied; a small Ω residual is not a foldability proof.';
  else if (!omegaOk) note = `Ω residual ${omegaResidual} exceeds tolerance ${omegaTol}.`;
  else if (!mobilityOk) note = `Jacobian nullity ${jacobianNullity} does not match expected DOF ${expectedDof}.`;
  else note = 'Ω residual and Jacobian mobility both passed. This is the rigid-closure gate, not a paper certificate.';
  return {
    unitCount,
    chi,
    omegaTarget,
    omegaResidual,
    jacobianRank,
    jacobianNullity,
    expectedDof,
    mobilityOk,
    isClosed,
    note,
  };
}

export type PatternClosureStatus =
  | 'unverified'
  | 'residuals-pass'
  | 'topology-invalid'
  | 'solve-failed';

export interface PatternClosureReport {
  topologyClosed: boolean;
  geometryClosed: boolean;
  kinematicLoopClosed: false;
  localAdjacencyOk: boolean;
  globalLoopClosed: boolean;
  openBoundaryLegal: boolean;
  boundaryEdgeCount: number;
  nonManifoldEdgeCount: number;
  coincidentUnsharedPairs: Array<{ a: string; b: string }>;
  issues: TopologyIssue[];
  status: PatternClosureStatus;
  message: string;
}

export function inspectPatternClosure(model: OrigamiModel): PatternClosureReport {
  const issues = validatePattern(model, { allowOpenBoundary: true });
  const incidence = creaseIncidenceCount(model);
  let boundaryEdgeCount = 0;
  let nonManifoldEdgeCount = 0;
  let interiorShared = 0;
  let interiorTotal = 0;
  for (const count of incidence.values()) {
    if (count === 1) boundaryEdgeCount++;
    else if (count > 2) nonManifoldEdgeCount++;
    else if (count === 2) {
      interiorShared++;
      interiorTotal++;
    } else if (count > 0) {
      interiorTotal++;
    }
  }

  const topologyInvalid = issues.some(
    (i) =>
      i.code === 'invalid-ref'
      || i.code === 'degenerate-face'
      || i.code === 'nonmanifold-edge'
      || i.code === 'self-loop'
      || i.code === 'duplicate-edge'
      || i.code === 'zero-length-edge',
  );

  const localAdjacencyOk = nonManifoldEdgeCount === 0 && !topologyInvalid;
  const topologyClosed = localAdjacencyOk && boundaryEdgeCount === 0 && incidence.size > 0;
  const openBoundaryLegal = boundaryEdgeCount > 0 && localAdjacencyOk;

  const coincidentUnsharedPairs: Array<{ a: string; b: string }> = [];
  const ids = Array.from(model.vertices.keys());
  for (let i = 0; i < ids.length; i++) {
    for (let j = i + 1; j < ids.length; j++) {
      const kind = classifyVertexPair(
        model,
        ids[i],
        ids[j],
        COORDINATE_NEAR_TOL,
        GEOMETRIC_COINCIDENT_TOL,
      );
      if (kind === 'geometric-coincident') {
        coincidentUnsharedPairs.push({ a: ids[i], b: ids[j] });
      }
    }
  }

  const geometryClosed = coincidentUnsharedPairs.length === 0;
  const globalLoopClosed = topologyClosed && geometryClosed;

  let status: PatternClosureStatus = 'unverified';
  let message = 'Pattern closure is unverified. A small gap is not a foldability proof.';
  if (topologyInvalid) {
    status = 'topology-invalid';
    message = issues[0]?.message ?? 'Pattern topology is invalid.';
  } else if (localAdjacencyOk && !globalLoopClosed) {
    status = 'unverified';
    message =
      'Local adjacency holds, but the pattern is not globally closed '
      + `(boundary edges: ${boundaryEdgeCount}, unshared coincident pairs: ${coincidentUnsharedPairs.length}).`;
  } else if (geometryClosed && topologyClosed) {
    status = 'residuals-pass';
    message =
      'Topology is closed and unshared coincident pairs are absent. '
      + 'This is not a kinematic / foldability certificate.';
  }

  return {
    topologyClosed,
    geometryClosed,
    kinematicLoopClosed: false,
    localAdjacencyOk,
    globalLoopClosed,
    openBoundaryLegal,
    boundaryEdgeCount,
    nonManifoldEdgeCount,
    coincidentUnsharedPairs,
    issues,
    status,
    message,
  };
}
