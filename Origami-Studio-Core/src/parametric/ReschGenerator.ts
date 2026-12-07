import type { ReschUnitCount } from './TopologyPreset';
import { OrigamiModel } from '../origami/OrigamiModel';
import { stampReschUnit } from '../origami/shapes';
import { rebuildFaces } from '../origami/facetDetection';
import { foldTo3D, type FoldResult } from '../origami/foldTo3D';
import { analyzeFoldCollisions } from '../origami/interference';
import { HalfEdgeMesh, type Vec3 as HEVec3 } from '../topology/HalfEdge';
import { solidAngleOfTriangle, type Vec3Like } from '../kinematics/SolidAngleSolver';

/**
 * True rigid 3D kinematics for a single Resch minimum unit.
 *
 * We reuse the existing OrigamiModel + foldTo3D pipeline to obtain the exact
 * 3D vertex positions P(θ) under the studio's rigid-fold propagation model,
 * then wrap those in a HalfEdgeMesh and compute the apex solid angle via the
 * Oosterom–Strackee formula.
 *
 * The master drive angle θ_main is defined as the effective dihedral of the
 * inner mountain creases. The current Resch stamp encodes those creases with a
 * design amplitude of π/2, so the global fold fraction used by the engine is
 *   foldFraction = clamp(|θ_main| / (π/2), 0, 1)
 * and the sign is handled by the crease type (mountain vs valley) and
 * OrigamiModel.effectiveFold.
 */

export interface ReschUnitConfig {
  /** Number of minimum units in the selected array topology. */
  unitCount: ReschUnitCount;
  /** Side length of the central equilateral triangle in model units (mm). */
  sideLength: number;
}

export const DEFAULT_SIDE_LENGTH = 10;

export function makeReschUnitConfig(
  unitCount: ReschUnitCount,
  sideLength: number = DEFAULT_SIDE_LENGTH,
): ReschUnitConfig {
  return { unitCount, sideLength };
}

interface ReschUnitInstance {
  model: OrigamiModel;
  /** Outer hexagon vertex ids, in CCW order. */
  outerVertexIds: string[];
}

const instanceCache = new Map<number, ReschUnitInstance>();

function getOrCreateReschInstance(sideLength: number): ReschUnitInstance {
  const key = Math.round(sideLength * 1e6);
  const cached = instanceCache.get(key);
  if (cached) return cached;

  const model = new OrigamiModel(Math.max(0.02, sideLength * 0.05));
  const center = { x: 0, y: 0 };
  const stamp = stampReschUnit(model, center, sideLength);
  rebuildFaces(model);

  // By construction stampReschUnit returns vertexIds as [...outerHex, ...innerTriangle].
  const outerVertexIds = stamp.vertexIds.slice(0, 6);

  const inst: ReschUnitInstance = { model, outerVertexIds };
  instanceCache.set(key, inst);
  return inst;
}

function foldFractionFromTheta(thetaMain: number): number {
  const design = Math.PI / 2; // inner mountain crease amplitude in stampReschUnit
  const f = Math.abs(thetaMain) / design;
  if (!Number.isFinite(f)) return 0;
  return Math.max(0, Math.min(1, f));
}

interface ReschFoldGeometry {
  mesh: HalfEdgeMesh;
  fold: FoldResult;
  /** Solid angle of one Resch unit in steradians. */
  omega: number;
  /** Geometric collision flag from the studio's interference checks. */
  isColliding: boolean;
  /** Mean radius of outer vertices measured from the global origin. */
  radiusMean: number;
  /** Max relative deviation of outer radii from radiusMean. */
  radialEpsilon: number;
}

/**
 * Evaluate the rigid Resch unit at master angle θ_main:
 *   1. Build / reuse a dedicated OrigamiModel with a single Resch unit.
 *   2. Fold it to 3D using the studio's BFS kinematics.
 *   3. Wrap the folded vertex positions in a HalfEdgeMesh.
 *   4. Compute the unit solid angle at an apex inside the outer hexagon.
 *   5. Run the existing interference / proximity checks to flag collisions.
 */
export function evalReschUnitGeometry(
  thetaMain: number,
  config: ReschUnitConfig,
): ReschFoldGeometry {
  const { sideLength } = config;
  const inst = getOrCreateReschInstance(sideLength);
  const { model, outerVertexIds } = inst;

  const foldFraction = foldFractionFromTheta(thetaMain);
  const fold = foldTo3D(model, foldFraction);

  // Build a dense vertex array in model.vertex insertion order.
  const ids = Array.from(model.vertices.keys());
  const positions: HEVec3[] = [];
  const idToIndex = new Map<string, number>();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const p = fold.vertexPositions.get(id);
    if (!p) {
      positions.push([0, 0, 0]);
    } else {
      positions.push([p[0], p[1], p[2]]);
    }
    idToIndex.set(id, i);
  }

  const polygons: number[][] = [];
  for (const face of model.faces.values()) {
    const poly: number[] = [];
    for (const vid of face.vertexIds) {
      const idx = idToIndex.get(vid);
      if (idx == null) continue;
      poly.push(idx);
    }
    if (poly.length >= 3) polygons.push(poly);
  }

  const mesh = HalfEdgeMesh.fromPolygons(positions, polygons);

  // Choose three alternating outer vertices (indices 0, 2, 4 of the hexagon)
  // as the spherical triangle corners and use the centroid of the outer
  // polygon as apex. This captures the effective cone of a single Resch unit
  // for the closure solve; the exact definition of the patch boundary does not
  // matter as long as Ω_unit(θ) is monotone and reaches 4π/N near closure.
  const outerPositions = outerVertexIds
    .map((vid) => fold.vertexPositions.get(vid))
    .filter((p): p is [number, number, number] => !!p);

  // Solid angle of the effective cone at the Resch unit.
  let omega = 0;
  if (outerPositions.length >= 3) {
    let apex: [number, number, number] = [0, 0, 0];
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const p of outerPositions) {
      cx += p[0];
      cy += p[1];
      cz += p[2];
    }
    const inv = 1 / outerPositions.length;
    apex = [cx * inv, cy * inv, cz * inv];

    const sample = (k: number): [number, number, number] => {
      const p = outerPositions[k % outerPositions.length];
      return [p[0] - apex[0], p[1] - apex[1], p[2] - apex[2]];
    };

    const a = sample(0);
    const b = sample(2);
    const c = sample(4);
    omega = solidAngleOfTriangle(a, b, c);
  }

  // Radial statistics of the outer rim w.r.t. the global origin. In a perfect
  // spherical assembly all outer vertices would lie on the same radius; the
  // deviation here is a local proxy for global shell sphericity.
  let radiusMean = 0;
  let radialEpsilon = 0;
  if (outerPositions.length > 0) {
    const radii = outerPositions.map(
      (p) => Math.hypot(p[0], p[1], p[2]),
    );
    const sum = radii.reduce((s, r) => s + r, 0);
    radiusMean = sum / radii.length;
    if (radiusMean > 0) {
      const maxDev = radii.reduce(
        (m, r) => Math.max(m, Math.abs(r - radiusMean)),
        0,
      );
      radialEpsilon = maxDev / radiusMean;
    }
  }

  const { hasCollision } = analyzeFoldCollisions(model, foldFraction, fold);

  return { mesh, fold, omega, isColliding: hasCollision, radiusMean, radialEpsilon };
}

/**
 * True solid angle Ω_unit(θ_main) of a Resch minimum unit, in steradians.
 */
export function reschUnitSolidAngleTheta(
  thetaMain: number,
  config: ReschUnitConfig,
): number {
  const { omega } = evalReschUnitGeometry(thetaMain, config);
  return omega;
}

/**
 * Geometric collision flag for the Resch unit at θ_main, based on facet
 * proximity / interference checks.
 */
export function reschUnitHasCollision(
  thetaMain: number,
  config: ReschUnitConfig,
): boolean {
  const { isColliding } = evalReschUnitGeometry(thetaMain, config);
  return isColliding;
}

