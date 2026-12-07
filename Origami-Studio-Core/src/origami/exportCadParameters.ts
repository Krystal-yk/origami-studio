/**
 * CAD parameter pack for SolidWorks API drive (EditRebuild3).
 *
 * Serializes the analytically matched mixed-20U metric: locked mountain m,
 * pentagon star depth δ_star, triangle core γ*, 1-DOF fold angles, and the
 * exact 2D net vertices. This legacy metric pack does not describe the active
 * q-point assembly, solid thickness, or a SolidWorks-ready assembly.
 */

import { alphaC, COMPACT_OMEGA_T } from './alphaDrive';
import { icosahedralMetricMatch, type IcosahedralMetric } from './icosahedralMetric';
import { foldPentagonFromTheta, regularPentagonVertices } from './pentagonalReschKinematics';
import { reschFlapMetric } from './reschFlapMetric';
import { triangleCoreFrame } from './reschCoreGamma';

export const CAD_PARAMETERS_SCHEMA = 'resch-cad-parameters/v1';

export interface CadPoint2 {
  name: string;
  x: number;
  y: number;
}

export interface CadUnitNet {
  kind: 'triangular' | 'pentagonal';
  vertices: CadPoint2[];
}

export interface CadParameters {
  schema: typeof CAD_PARAMETERS_SCHEMA;
  readiness: 'theoretically-verified';
  label: 'Legacy mixed-unit metric data (not assembly-ready)';
  drive: {
    omegaT: number;
    alphaC: number;
    thetaRad: number;
    thetaDeg: number;
  };
  mountain: number;
  metric: {
    L_gap: number;
    Q: number;
    kappa: number;
    qResidual: number;
    flapA: number;
    flapB: number;
    flapADelta: number;
    flapBDelta: number;
    c3Spread: number;
  };
  pentagon: {
    kind: 'PentagonalReschUnit';
    mountain: number;
    deltaStar: number;
    theta: [number, number, number, number, number];
    net: CadUnitNet;
  };
  triangle: {
    kind: 'TriangularReschUnit';
    mountain: number;
    gammaStar: number;
    theta: [number, number, number];
    net: CadUnitNet;
  };
}

function xy(name: string, x: number, y: number): CadPoint2 {
  return { name, x, y };
}

function pentagonNet2d(mountain: number): CadUnitNet {
  const p = regularPentagonVertices(mountain);
  const flat = foldPentagonFromTheta(mountain, [0, 0, 0, 0, 0], 0);
  const vertices: CadPoint2[] = [];
  for (let i = 0; i < 5; i++) {
    vertices.push(xy(`p${i + 1}`, p[i][0], p[i][1]));
  }
  for (let i = 0; i < 5; i++) {
    vertices.push(xy(`q${i + 1}`, flat.q[i][0], flat.q[i][1]));
  }
  return { kind: 'pentagonal', vertices };
}

function triangleNet2d(mountain: number, gamma: number): CadUnitNet {
  const frame = triangleCoreFrame(mountain, gamma);
  const vertices: CadPoint2[] = [];
  for (let i = 0; i < 3; i++) {
    vertices.push(xy(`p90_${i + 1}`, frame.p90[i].x, frame.p90[i].y));
    vertices.push(xy(`p30_${i + 1}`, frame.p30[i].x, frame.p30[i].y));
    vertices.push(xy(`q${i + 1}`, frame.qFlat[i].x, frame.qFlat[i].y));
  }
  return { kind: 'triangular', vertices };
}

export function exportCadParameters(opts: {
  mountain?: number;
  omegaT?: number;
  match?: IcosahedralMetric;
} = {}): CadParameters {
  const mountain = Math.max(opts.mountain ?? 20, 1e-9);
  const omegaT = opts.omegaT ?? COMPACT_OMEGA_T;
  const match = opts.match ?? icosahedralMetricMatch({ mountain, omegaT });
  const theta = match.theta;
  const flaps = reschFlapMetric(mountain);
  return {
    schema: CAD_PARAMETERS_SCHEMA,
    readiness: 'theoretically-verified',
    label: 'Legacy mixed-unit metric data (not assembly-ready)',
    drive: {
      omegaT,
      alphaC: theta,
      thetaRad: theta,
      thetaDeg: (theta * 180) / Math.PI,
    },
    mountain,
    metric: {
      L_gap: match.L_gap,
      Q: match.Q,
      kappa: match.kappa,
      qResidual: Math.abs(match.Q - match.L_gap),
      flapA: flaps.a,
      flapB: flaps.b,
      flapADelta: match.flapADelta,
      flapBDelta: match.flapBDelta,
      c3Spread: match.c3Spread,
    },
    pentagon: {
      kind: 'PentagonalReschUnit',
      mountain,
      deltaStar: match.deltaStar,
      theta: [
        match.alphaPenta ?? theta,
        match.alphaPenta ?? theta,
        match.alphaPenta ?? theta,
        match.alphaPenta ?? theta,
        match.alphaPenta ?? theta,
      ],
      net: pentagonNet2d(mountain),
    },
    triangle: {
      kind: 'TriangularReschUnit',
      mountain,
      gammaStar: match.gamma,
      theta: [theta, theta, theta],
      net: triangleNet2d(mountain, match.gamma),
    },
  };
}

export function serializeCadParameters(params: CadParameters = exportCadParameters()): string {
  return `${JSON.stringify(params, null, 2)}\n`;
}
