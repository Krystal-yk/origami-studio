/**
 * Icosahedral Resch motion constraints — closed form, not pose sampling.
 *
 * C5 at each vertex and C3 at each face force both q-triangles to be
 * equilateral. Shared mountain m_t = m_p locks a/b. The remaining 2D
 * parameter γ of the triangular core is the unique root of
 *
 *   Q(m, γ, α) − L_gap = 0
 *
 * so Q = L_gap with κ = 1. No 306-D search, no global scale.
 */

import { alphaC } from './alphaDrive';
import {
  compareCongruence,
  CONGRUENCE_TOL,
  GeometryMismatchError,
  type CongruenceReport,
  type TriangleSides,
} from './geometryCongruence';
import {
  analyticTriangleQs,
  flapMetricDelta,
  solveCoreGamma,
  triangleQSide,
} from './reschCoreGamma';
import { drivePentaDihedrals, foldPentagonFromTheta } from './pentagonalReschKinematics';
import {
  add,
  applyMat3,
  axisAngleToMat,
  cross,
  dist,
  dot,
  mulMat3,
  normalise,
  scale,
  sub,
  type RigidPose,
  type Vec3,
} from './se3';

export const GOLDEN_RATIO = (1 + Math.sqrt(5)) / 2;

export interface IcosahedronRadii {
  edge: number;
  circumradius: number;
  inradius: number;
  faceCircumradius: number;
  dihedral: number;
}

/** Regular icosahedron radii. Edge E. No vertex enumeration. */
export function icosahedronRadii(edge: number): IcosahedronRadii {
  const E = Math.max(edge, 1e-9);
  return {
    edge: E,
    circumradius: (E / 4) * Math.sqrt(10 + 2 * Math.sqrt(5)),
    inradius: (E / 12) * Math.sqrt(3) * (3 + Math.sqrt(5)),
    faceCircumradius: E / Math.sqrt(3),
    dihedral: Math.acos(-Math.sqrt(5) / 3),
  };
}

/**
 * Star sag that puts each sector plane (C, p_i, p_{i+1}) through the
 * direction (F − V). Derived from r and the pentagon apothem, not LM.
 *
 *   δ = (E / √3) · h / r ,   h = m / (2 tan(π/5))
 */
export function starDepthFromInradius(mountain: number, edge = mountain): number {
  const { inradius, faceCircumradius } = icosahedronRadii(edge);
  const h = Math.max(mountain, 1e-9) / (2 * Math.tan(Math.PI / 5));
  return faceCircumradius * h / inradius;
}

export { analyticTriangleQs, triangleQSide, solveCoreGamma, DEFAULT_CORE_GAMMA } from './reschCoreGamma';

function rotZ(p: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
}

function columns(ex: Vec3, ey: Vec3, ez: Vec3): number[] {
  return [ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2]];
}

/** Phase that sends local edge-0 outward (xy) to +x. */
function localEdge0Phase(mountain: number): number {
  const p = foldPentagonFromTheta(mountain, [0, 0, 0, 0, 0], 0).p;
  const out: Vec3 = [p[1][1] - p[0][1], p[0][0] - p[1][0], 0];
  return Math.atan2(out[1], out[0]);
}

/**
 * World pose of the pentagon at vertex V with edge 0 aimed at face center F.
 * Frame is built from (V, F) only — folded q tips are not used for phase.
 */
export function analyticPentagonVertexPose(vertex: Vec3, faceCenter: Vec3): RigidPose {
  const ez = normalise(vertex);
  const toward = sub(faceCenter, vertex);
  const tang = sub(toward, scale(ez, dot(toward, ez)));
  const ex = normalise(tang);
  const ey = cross(ez, ex);
  const phase = localEdge0Phase(1);
  return {
    rotation: mulMat3(columns(ex, ey, ez), axisAngleToMat(0, 0, -phase)),
    translation: [vertex[0], vertex[1], vertex[2]],
    center: [0, 0, 0],
  };
}

function worldPentagonQ(
  vertex: Vec3,
  faceCenter: Vec3,
  mountain: number,
  theta: number,
  deltaStar: number,
): Vec3 {
  const pose = analyticPentagonVertexPose(vertex, faceCenter);
  const frame = foldPentagonFromTheta(mountain, drivePentaDihedrals(theta), deltaStar);
  return add(pose.translation, applyMat3(pose.rotation, frame.q[0]));
}

/**
 * One face of the icosahedron in its symmetry frame (normal = +z).
 * Three vertices, C3 related. No 12-vertex walk.
 */
export function icosahedronFaceSites(edge: number): { vertices: [Vec3, Vec3, Vec3]; faceCenter: Vec3 } {
  const { inradius, faceCircumradius } = icosahedronRadii(edge);
  const v0: Vec3 = [faceCircumradius, 0, inradius];
  return {
    vertices: [v0, rotZ(v0, (2 * Math.PI) / 3), rotZ(v0, (4 * Math.PI) / 3)],
    faceCenter: [0, 0, inradius],
  };
}

/**
 * Void side L_gap from C3: place ONE pentagon at V0, take its face-pointing q,
 * orbit by 120° about the face normal. The three sides are equal by identity.
 */
export function c3GapTriangle(
  mountain: number,
  theta: number,
  deltaStar: number,
  edge = mountain,
): { qs: [Vec3, Vec3, Vec3]; sides: TriangleSides; L_gap: number } {
  const { vertices, faceCenter } = icosahedronFaceSites(edge);
  const q0 = worldPentagonQ(vertices[0], faceCenter, mountain, theta, deltaStar);
  const qs: [Vec3, Vec3, Vec3] = [q0, rotZ(q0, (2 * Math.PI) / 3), rotZ(q0, (4 * Math.PI) / 3)];
  const sides: TriangleSides = [dist(qs[0], qs[1]), dist(qs[1], qs[2]), dist(qs[2], qs[0])];
  return { qs, sides, L_gap: sides[0] };
}

/** Interior spatial angle at `vertex` of the polyline prev→vertex→next. */
export function spatialCornerAngle(prev: Vec3, vertex: Vec3, next: Vec3): number {
  const u = normalise(sub(prev, vertex));
  const v = normalise(sub(next, vertex));
  return Math.acos(Math.max(-1, Math.min(1, dot(u, v))));
}

/**
 * Regular icosahedron vertex figure: V on +z, five neighbors C5.
 * Central angle satisfies cos ψ = 1/√5, so |V − N_k| = edge.
 */
export function icosahedronVertexRing(edge: number): {
  vertex: Vec3;
  neighbors: [Vec3, Vec3, Vec3, Vec3, Vec3];
} {
  const R = icosahedronRadii(edge).circumradius;
  const cosPsi = 1 / Math.sqrt(5);
  const sinPsi = Math.sqrt(Math.max(0, 1 - cosPsi * cosPsi));
  const vertex: Vec3 = [0, 0, R];
  const neighbors = [0, 1, 2, 3, 4].map((k) => {
    const a = (2 * Math.PI * k) / 5;
    return [
      R * sinPsi * Math.cos(a),
      R * sinPsi * Math.sin(a),
      R * cosPsi,
    ] as Vec3;
  }) as [Vec3, Vec3, Vec3, Vec3, Vec3];
  return { vertex, neighbors };
}

export function qTrianglePolar(localQs: [Vec3, Vec3, Vec3]): { rho: number; lift: number } {
  const c: Vec3 = [
    (localQs[0][0] + localQs[1][0] + localQs[2][0]) / 3,
    (localQs[0][1] + localQs[1][1] + localQs[2][1]) / 3,
    (localQs[0][2] + localQs[1][2] + localQs[2][2]) / 3,
  ];
  return { rho: dist(localQs[0], c), lift: c[2] };
}

/**
 * Embed one triangular Q toward an icosahedron vertex: mountain plane at the
 * face, local +z along the outward face normal, in-plane +x toward V.
 */
export function embedTriangleQToward(
  faceCenter: Vec3,
  vertex: Vec3,
  rho: number,
  lift: number,
): Vec3 {
  const ez = normalise(faceCenter);
  const toward = sub(vertex, faceCenter);
  const tang = sub(toward, scale(ez, dot(toward, ez)));
  const ex = normalise(tang);
  return add(add(faceCenter, scale(ez, lift)), scale(ex, rho));
}

export interface C5GapPentagon {
  qs: [Vec3, Vec3, Vec3, Vec3, Vec3];
  side: number;
  diagonal: number;
  phi: number;
  c5Spread: number;
  liftSign: 1 | -1;
}

/**
 * C5 void at one vertex after the face metric Q = L_gap is locked.
 *
 * Five triangular units at α_t with side Q sit on the 20 triangular faces of
 * the expanded icosahedron (rhombicosidodecahedron). The hole they leave at
 * a 5-valent vertex is a regular pentagon of the same edge:
 *
 *   s_gap = Q = L_gap
 *   Φ_gap = 3π/5
 *   D_gap = φ · L_gap ,   φ = (1+√5)/2
 *
 * C5 about the vertex axis forces the five Q tips to be coplanar, so the
 * interior angle and the diagonal are identities of the regular pentagon.
 * The remaining 1-DOF is the pentagon unit's fold α_p, which must realise
 * the same edge (or the same diagonal).
 */
export function c5TriangleGap(opts: {
  mountain: number;
  theta: number;
  gamma: number;
  edge?: number;
  liftSign?: 1 | -1;
}): C5GapPentagon {
  const liftSign: 1 | -1 = opts.liftSign === -1 ? -1 : 1;
  const side = triangleQSide(opts.mountain, opts.theta, opts.gamma);
  const diagonal = GOLDEN_RATIO * side;
  const phi = (3 * Math.PI) / 5;
  const rho = side / (2 * Math.sin(Math.PI / 5));
  const qs = [0, 1, 2, 3, 4].map((k) => {
    const a = -Math.PI / 2 + (2 * Math.PI * k) / 5;
    return [rho * Math.cos(a), rho * Math.sin(a), 0] as Vec3;
  }) as [Vec3, Vec3, Vec3, Vec3, Vec3];
  return { qs, side, diagonal, phi, c5Spread: 0, liftSign };
}

function evenPermutations(p: Vec3): Vec3[] {
  return [p, [p[2], p[0], p[1]], [p[1], p[2], p[0]]];
}

function signedVariants(p: Vec3): Vec3[] {
  const out: Vec3[] = [];
  for (const sx of p[0] === 0 ? [1] : [-1, 1]) {
    for (const sy of p[1] === 0 ? [1] : [-1, 1]) {
      for (const sz of p[2] === 0 ? [1] : [-1, 1]) {
        out.push([sx * p[0], sy * p[1], sz * p[2]]);
      }
    }
  }
  return out;
}

/** Unit-edge rhombicosidodecahedron vertices (expand of the icosahedron). */
export function rhombicosidodecahedronRaw(): Vec3[] {
  const phi = GOLDEN_RATIO;
  const seeds: Vec3[] = [
    [1, 1, phi * phi * phi],
    [phi * phi, phi, 2 * phi],
    [2 + phi, 0, phi * phi],
  ];
  const pts: Vec3[] = [];
  for (const seed of seeds) {
    for (const perm of evenPermutations(seed)) {
      for (const signed of signedVariants(perm)) {
        if (!pts.some((q) => dist(signed, q) < 1e-9)) pts.push(signed);
      }
    }
  }
  return pts;
}

export interface IcosahedralQSkeleton {
  edge: number;
  vertices: Vec3[];
  triangles: Vec3[][];
  pentagons: Vec3[][];
}

/**
 * Q-skeleton of mixed 20U: 20 equilateral triangles + 12 regular pentagons,
 * all of edge `side`. This is the rhombicosidodecahedron (expanded icosahedron).
 * Each triangle Q-span is `side`; each vertex hole is a regular pentagon of
 * the same `side`, so D = φ side and Φ = 3π/5.
 */
export function icosahedralQSkeleton(side: number): IcosahedralQSkeleton {
  const raw = rhombicosidodecahedronRaw();
  let rawEdge = Infinity;
  for (let i = 0; i < raw.length; i++) {
    for (let j = i + 1; j < raw.length; j++) {
      const d = dist(raw[i], raw[j]);
      if (d > 1e-8 && d < rawEdge) rawEdge = d;
    }
  }
  const s = side / Math.max(rawEdge, 1e-9);
  const vertices = raw.map((p) => scale(p, s));
  const edge = side;
  const tol = 1e-6 * Math.max(edge, 1);
  const n = vertices.length;
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(dist(vertices[i], vertices[j]) - edge) < tol) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  const triangles: Vec3[][] = [];
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      if (j < i) continue;
      for (const k of adj[i]) {
        if (k <= j) continue;
        if (adj[j].includes(k)) {
          triangles.push([vertices[i], vertices[j], vertices[k]]);
        }
      }
    }
  }
  const pentagons: Vec3[][] = [];
  const seen = new Set<string>();
  const diag = GOLDEN_RATIO * edge;
  const walk = (path: number[]) => {
    if (path.length === 5) {
      const a = path[0];
      const last = path[4];
      if (!adj[last].includes(a)) return;
      const key = [...path].sort((x, y) => x - y).join(',');
      if (seen.has(key)) return;
      const pts = path.map((i) => vertices[i]);
      const d02 = dist(pts[0], pts[2]);
      const d03 = dist(pts[0], pts[3]);
      if (Math.abs(d02 - diag) < 10 * tol && Math.abs(d03 - diag) < 10 * tol) {
        seen.add(key);
        pentagons.push(pts);
      }
      return;
    }
    const last = path[path.length - 1];
    for (const nxt of adj[last]) {
      if (path.includes(nxt)) continue;
      walk([...path, nxt]);
    }
  };
  for (let i = 0; i < n; i++) walk([i]);
  return { edge, vertices, triangles, pentagons };
}

export function closestPolygon(
  polygons: Vec3[][],
  direction: Vec3,
): Vec3[] {
  const n = normalise(direction);
  let best = polygons[0] ?? [];
  let bestDot = -Infinity;
  for (const poly of polygons) {
    if (poly.length < 3) continue;
    const c = scale(poly.reduce((acc, p) => add(acc, p), [0, 0, 0] as Vec3), 1 / poly.length);
    const d = dot(normalise(c), n);
    if (d > bestDot) {
      bestDot = d;
      best = poly;
    }
  }
  return best;
}

function polygonsShareVertex(a: Vec3[], b: Vec3[], tol: number): boolean {
  for (const p of a) {
    for (const q of b) {
      if (dist(p, q) < tol) return true;
    }
  }
  return false;
}

function polygonCentroid(poly: Vec3[]): Vec3 {
  if (poly.length < 1) return [0, 0, 1];
  return scale(poly.reduce((acc, p) => add(acc, p), [0, 0, 0] as Vec3), 1 / poly.length);
}

function azimuthAround(axis: Vec3, point: Vec3): number {
  const n = normalise(axis);
  const ref = Math.abs(n[2]) < 0.9 ? normalise(cross(n, [0, 0, 1])) : normalise(cross(n, [1, 0, 0]));
  const y = cross(n, ref);
  return Math.atan2(dot(point, y), dot(point, ref));
}

function matchByAzimuth(
  idsA: number[],
  idsB: number[],
  axis: Vec3,
  dirA: Vec3[],
  dirB: Vec3[],
): Array<[number, number]> {
  if (!idsA.length || !idsB.length) return [];
  const a = [...idsA].sort((i, j) => azimuthAround(axis, dirA[i] ?? axis) - azimuthAround(axis, dirA[j] ?? axis));
  const b = [...idsB].sort((i, j) => azimuthAround(axis, dirB[i] ?? axis) - azimuthAround(axis, dirB[j] ?? axis));
  let bestPairs: Array<[number, number]> = [];
  let bestScore = -Infinity;
  const n = Math.min(a.length, b.length);
  for (const rev of [false, true]) {
    const bb = rev ? [...b].reverse() : b;
    for (let shift = 0; shift < n; shift++) {
      let score = 0;
      const pairs: Array<[number, number]> = [];
      for (let k = 0; k < n; k++) {
        const ia = a[k] ?? 0;
        const ib = bb[(k + shift) % n] ?? 0;
        score += dot(normalise(dirA[ia] ?? axis), normalise(dirB[ib] ?? axis));
        pairs.push([ia, ib]);
      }
      if (score > bestScore) {
        bestScore = score;
        bestPairs = pairs;
      }
    }
  }
  return bestPairs;
}

/**
 * Graph isomorphism of the icosahedron incidence graph onto the RID
 * triangle–pentagon incidence graph. Every field (face, vertex) pair then
 * shares exactly one Q-skeleton vertex.
 */
export function bindSkeletonToField(
  skeleton: IcosahedralQSkeleton,
  field: { faceCenters: Vec3[]; vertices: Vec3[]; faceVertices: number[][] },
): { triangles: Vec3[][]; pentagons: Vec3[][] } {
  const tol = 1e-6 * Math.max(skeleton.edge, 1);
  const nF = field.faceVertices.length;
  const nV = field.vertices.length;
  const triPenta = skeleton.triangles.map((T) =>
    skeleton.pentagons
      .map((P, i) => (polygonsShareVertex(T, P, tol) ? i : -1))
      .filter((i) => i >= 0),
  );
  const pentaTri = skeleton.pentagons.map((P) =>
    skeleton.triangles
      .map((T, i) => (polygonsShareVertex(T, P, tol) ? i : -1))
      .filter((i) => i >= 0),
  );
  const vertexFaces = field.vertices.map((_, v) =>
    field.faceVertices
      .map((vs, f) => (vs.includes(v) ? f : -1))
      .filter((f) => f >= 0),
  );
  const faceCent = field.faceCenters.map((c) => normalise(c));
  const vertCent = field.vertices.map((v) => normalise(v));
  const triCent = skeleton.triangles.map((poly) => normalise(polygonCentroid(poly)));
  const pentaCent = skeleton.pentagons.map((poly) => normalise(polygonCentroid(poly)));

  const tryWinding = (reverseSeed: boolean) => {
    const triOfFace = new Array<number>(nF).fill(-1);
    const faceOfTri = new Array<number>(skeleton.triangles.length).fill(-1);
    const pentaOfVert = new Array<number>(nV).fill(-1);
    const vertOfPenta = new Array<number>(skeleton.pentagons.length).fill(-1);
    let bestT = 0;
    let bestDot = -Infinity;
    for (let t = 0; t < triCent.length; t++) {
      const d = dot(triCent[t], faceCent[0] ?? [0, 0, 1]);
      if (d > bestDot) {
        bestDot = d;
        bestT = t;
      }
    }
    triOfFace[0] = bestT;
    faceOfTri[bestT] = 0;
    const vSeed = [...(field.faceVertices[0] ?? [])];
    const pSeed = [...(triPenta[bestT] ?? [])];
    const n0 = faceCent[0] ?? [0, 0, 1];
    vSeed.sort((a, b) => azimuthAround(n0, vertCent[a] ?? n0) - azimuthAround(n0, vertCent[b] ?? n0));
    pSeed.sort((a, b) => azimuthAround(n0, pentaCent[a] ?? n0) - azimuthAround(n0, pentaCent[b] ?? n0));
    if (reverseSeed) pSeed.reverse();
    for (let i = 0; i < Math.min(vSeed.length, pSeed.length); i++) {
      pentaOfVert[vSeed[i] ?? 0] = pSeed[i] ?? 0;
      vertOfPenta[pSeed[i] ?? 0] = vSeed[i] ?? 0;
    }
    const queue: Array<{ kind: 'face' | 'vert'; id: number }> = vSeed.map((id) => ({ kind: 'vert' as const, id }));
    const seenF = new Set<number>([0]);
    const seenV = new Set<number>(vSeed);
    while (queue.length) {
      const item = queue.shift();
      if (!item) break;
      if (item.kind === 'vert') {
        const p = pentaOfVert[item.id];
        if (p < 0) continue;
        const matched = matchByAzimuth(
          (vertexFaces[item.id] ?? []).filter((f) => triOfFace[f] < 0),
          (pentaTri[p] ?? []).filter((t) => faceOfTri[t] < 0),
          vertCent[item.id] ?? [0, 0, 1],
          faceCent,
          triCent,
        );
        for (const [f, t] of matched) {
          if (triOfFace[f] >= 0 || faceOfTri[t] >= 0) continue;
          triOfFace[f] = t;
          faceOfTri[t] = f;
          if (!seenF.has(f)) {
            seenF.add(f);
            queue.push({ kind: 'face', id: f });
          }
        }
      } else {
        const t = triOfFace[item.id];
        if (t < 0) continue;
        const matched = matchByAzimuth(
          (field.faceVertices[item.id] ?? []).filter((v) => pentaOfVert[v] < 0),
          (triPenta[t] ?? []).filter((p) => vertOfPenta[p] < 0),
          faceCent[item.id] ?? [0, 0, 1],
          vertCent,
          pentaCent,
        );
        for (const [v, p] of matched) {
          if (pentaOfVert[v] >= 0 || vertOfPenta[p] >= 0) continue;
          pentaOfVert[v] = p;
          vertOfPenta[p] = v;
          if (!seenV.has(v)) {
            seenV.add(v);
            queue.push({ kind: 'vert', id: v });
          }
        }
      }
    }
    const assigned = triOfFace.filter((x) => x >= 0).length + pentaOfVert.filter((x) => x >= 0).length;
    return { triOfFace, pentaOfVert, assigned };
  };

  let best = tryWinding(false);
  const alt = tryWinding(true);
  if (alt.assigned > best.assigned) best = alt;

  const triangles = field.faceCenters.map((_, f) =>
    skeleton.triangles[best.triOfFace[f]] ?? [],
  );
  const pentagons = field.vertices.map((_, v) =>
    skeleton.pentagons[best.pentaOfVert[v]] ?? [],
  );
  const missingT = triangles
    .map((p, i) => (p.length >= 3 ? -1 : i))
    .filter((i) => i >= 0);
  const missingP = pentagons
    .map((p, i) => (p.length >= 3 ? -1 : i))
    .filter((i) => i >= 0);
  if (missingT.length) {
    const fallback = assignPolygons(skeleton.triangles, field.faceCenters);
    for (const f of missingT) triangles[f] = fallback[f] ?? [];
  }
  if (missingP.length) {
    const fallback = assignPolygons(skeleton.pentagons, field.vertices);
    for (const v of missingP) pentagons[v] = fallback[v] ?? [];
  }
  return { triangles, pentagons };
}

/** One-to-one assignment of polygons to directions by centroid alignment. */
export function assignPolygons(polygons: Vec3[][], directions: Vec3[]): Vec3[][] {
  const cents = polygons.map((poly) => {
    if (poly.length < 3) return [0, 0, 1] as Vec3;
    return normalise(scale(poly.reduce((acc, p) => add(acc, p), [0, 0, 0] as Vec3), 1 / poly.length));
  });
  const dirs = directions.map((d) => normalise(d));
  const pairs: Array<{ p: number; d: number; score: number }> = [];
  for (let p = 0; p < polygons.length; p++) {
    for (let d = 0; d < dirs.length; d++) {
      pairs.push({ p, d, score: dot(cents[p], dirs[d]) });
    }
  }
  pairs.sort((a, b) => b.score - a.score);
  const usedP = new Set<number>();
  const usedD = new Set<number>();
  const out: Vec3[][] = dirs.map(() => []);
  for (const pair of pairs) {
    if (usedP.has(pair.p) || usedD.has(pair.d)) continue;
    usedP.add(pair.p);
    usedD.add(pair.d);
    out[pair.d] = polygons[pair.p];
    if (usedD.size === dirs.length) break;
  }
  return out;
}

export function pentaQPolygon(
  mountain: number,
  alpha: number,
  deltaStar: number,
): { qs: [Vec3, Vec3, Vec3, Vec3, Vec3]; side: number; diagonal: number; phi: number } {
  const frame = foldPentagonFromTheta(mountain, drivePentaDihedrals(alpha), deltaStar);
  const qs = frame.q;
  return {
    qs,
    side: dist(qs[0], qs[1]),
    diagonal: dist(qs[0], qs[2]),
    phi: spatialCornerAngle(qs[4], qs[0], qs[1]),
  };
}

/**
 * 1-D root D_penta(α_p) − D_gap = 0 (equivalent to s_penta = s_gap
 * for a C5-regular planar pentagon, since D = φ s).
 */
export function solvePentaAlpha(opts: {
  mountain: number;
  deltaStar: number;
  targetDiagonal: number;
}): number {
  const { mountain, deltaStar, targetDiagonal } = opts;
  const f = (a: number) => pentaQPolygon(mountain, a, deltaStar).diagonal - targetDiagonal;
  let bestA = Math.PI / 3;
  let bestAbs = Math.abs(f(bestA));
  let lo = 1e-4;
  let hi = Math.PI - 1e-4;
  let found = false;
  const samples = 48;
  let prevA = lo;
  let prevF = f(lo);
  if (Math.abs(prevF) < bestAbs) {
    bestA = prevA;
    bestAbs = Math.abs(prevF);
  }
  for (let i = 1; i <= samples; i++) {
    const a = lo + (hi - lo) * (i / samples);
    const fa = f(a);
    const abs = Math.abs(fa);
    if (abs < bestAbs) {
      bestA = a;
      bestAbs = abs;
    }
    if (prevF === 0 || fa === 0 || prevF * fa < 0) {
      lo = prevA;
      hi = a;
      found = true;
      break;
    }
    prevA = a;
    prevF = fa;
  }
  if (!found && bestAbs > 1e-8) {
    throw new GeometryMismatchError(
      `No α_p in (0,π) for D_penta(α_p)=D_gap=${targetDiagonal.toFixed(12)} `
      + `(min |ΔD|=${bestAbs.toExponential(3)} at α=${bestA.toFixed(6)}).`,
      {
        gapSides: [targetDiagonal, targetDiagonal, targetDiagonal],
        unitSides: [bestAbs, bestAbs, bestAbs],
        kappa: 1,
        maxSideDelta: bestAbs,
        similar: false,
      },
    );
  }
  if (!found) return bestA;
  let a0 = lo;
  let a1 = hi;
  let f0 = f(a0);
  let a = 0.5 * (a0 + a1);
  for (let iter = 0; iter < 40; iter++) {
    const mid = 0.5 * (a0 + a1);
    const fm = f(mid);
    a = mid;
    if (Math.abs(fm) < 1e-15 || Math.abs(a1 - a0) < 1e-15) break;
    if (f0 * fm <= 0) {
      a1 = mid;
    } else {
      a0 = mid;
      f0 = fm;
    }
  }
  const eps = 1e-8;
  for (let iter = 0; iter < 12; iter++) {
    const fa = f(a);
    if (Math.abs(fa) < 1e-15) break;
    const dfa = (f(Math.min(Math.PI - 1e-6, a + eps)) - fa) / eps;
    if (!Number.isFinite(dfa) || Math.abs(dfa) < 1e-12) break;
    const next = a - fa / dfa;
    if (!(next > 1e-6 && next < Math.PI - 1e-6)) break;
    a = next;
  }
  return a;
}

export interface IcosahedralMetric {
  edge: number;
  mountain: number;
  theta: number;
  deltaStar: number;
  L_gap: number;
  Q: number;
  /** Core inradius ratio. γ = 1 is the classical net; γ* solves Q = L_gap. */
  gamma: number;
  kappa: number;
  gapSides: TriangleSides;
  unitSides: TriangleSides;
  congruence: CongruenceReport;
  radii: IcosahedronRadii;
  /** max |L_i − L_j| / L_gap; C3 identity ⇒ 0. */
  c3Spread: number;
  flapADelta: number;
  flapBDelta: number;
  /** Independent pentagon fold. Solves D_penta(α_p)=D_gap. */
  alphaPenta: number;
  phiGap: number;
  phiPenta: number;
  D_gap: number;
  D_penta: number;
  gapPentagonSide: number;
  pentaQSide: number;
  c5Spread: number;
  liftSign: 1 | -1;
}

/**
 * Closed-form metric match. Evaluates the constraint once at the 1-DOF
 * drive angle. Does not sweep θ and does not place 12+20 units.
 */
export function icosahedralMetricMatch(opts: {
  mountain: number;
  omegaT: number;
  edge?: number;
}): IcosahedralMetric {
  const mountain = Math.max(opts.mountain, 1e-9);
  const edge = Math.max(opts.edge ?? mountain, 1e-9);
  const theta = alphaC(opts.omegaT);
  const deltaPlus = starDepthFromInradius(mountain, edge);
  const pick = (delta: number) => {
    const gap = c3GapTriangle(mountain, theta, delta, edge);
    return { delta, gap };
  };
  const plus = pick(deltaPlus);
  const minus = pick(-deltaPlus);
  const chosen = plus.gap.L_gap >= minus.gap.L_gap ? plus : minus;
  const { gap, delta } = chosen;
  const gamma = solveCoreGamma(mountain, theta, gap.L_gap);
  const Q = triangleQSide(mountain, theta, gamma);
  const unitQs = analyticTriangleQs(mountain, theta, gamma);
  const congruence = compareCongruence([...gap.qs], [...unitQs]);
  const spread = Math.max(
    Math.abs(gap.sides[0] - gap.sides[1]),
    Math.abs(gap.sides[1] - gap.sides[2]),
    Math.abs(gap.sides[2] - gap.sides[0]),
  );
  const flaps = flapMetricDelta(mountain);
  const void5 = c5TriangleGap({ mountain, theta, gamma, edge });
  const alphaPenta = solvePentaAlpha({
    mountain,
    deltaStar: delta,
    targetDiagonal: void5.diagonal,
  });
  const pentaPoly = pentaQPolygon(mountain, alphaPenta, delta);
  const c5 = { void5, alphaPenta, pentaPoly };
  return {
    edge,
    mountain,
    theta,
    deltaStar: delta,
    L_gap: gap.L_gap,
    Q,
    gamma,
    kappa: congruence.kappa,
    gapSides: gap.sides,
    unitSides: [Q, Q, Q],
    congruence,
    radii: icosahedronRadii(edge),
    c3Spread: gap.L_gap > 1e-15 ? spread / gap.L_gap : spread,
    flapADelta: flaps.aDelta,
    flapBDelta: flaps.bDelta,
    alphaPenta: c5.alphaPenta,
    phiGap: c5.void5.phi,
    phiPenta: c5.pentaPoly.phi,
    D_gap: c5.void5.diagonal,
    D_penta: c5.pentaPoly.diagonal,
    gapPentagonSide: c5.void5.side,
    pentaQSide: c5.pentaPoly.side,
    c5Spread: c5.void5.c5Spread,
    liftSign: c5.void5.liftSign,
  };
}

const FLAP_TOL = 1e-12;

/**
 * Assemble-time gate: C3 identity, Q = L_gap at γ*, a/b match, no κ scale.
 */
export function verifyMotionConstraints(
  match: IcosahedralMetric,
  tol = CONGRUENCE_TOL,
): IcosahedralMetric {
  if (match.c3Spread > 1e-10) {
    throw new Error(
      `C3 motion constraint broken: gap sides [${match.gapSides.join(', ')}] `
      + `spread ${match.c3Spread.toExponential(3)}.`,
    );
  }
  if (Math.abs(match.Q - match.L_gap) > tol) {
    throw new GeometryMismatchError(
      `Q(m,γ*,α)≠L_gap after γ*=${match.gamma.toExponential(4)}: `
      + `Q=${match.Q.toFixed(12)} L_gap=${match.L_gap.toFixed(12)}.`,
      match.congruence,
    );
  }
  if (match.flapADelta > FLAP_TOL || match.flapBDelta > FLAP_TOL) {
    throw new GeometryMismatchError(
      `a/b flap mismatch at locked m=${match.mountain}: `
      + `Δa=${match.flapADelta.toExponential(4)} Δb=${match.flapBDelta.toExponential(4)}.`,
      match.congruence,
    );
  }
  if (!match.congruence.ok || match.congruence.maxSideDelta > tol) {
    throw new GeometryMismatchError(
      `q-triangles not congruent at γ*=${match.gamma.toExponential(4)}: `
      + `maxSideΔ=${match.congruence.maxSideDelta.toExponential(4)}.`,
      match.congruence,
    );
  }
  if (match.c5Spread > 1e-10) {
    throw new Error(
      `C5 motion constraint broken: vertex-gap spread ${match.c5Spread.toExponential(3)}.`,
    );
  }
  if (Math.abs(match.D_penta - match.D_gap) > tol) {
    throw new GeometryMismatchError(
      `D_penta(α_p*)≠D_gap after α_p*=${match.alphaPenta.toExponential(4)}: `
      + `D_p=${match.D_penta.toFixed(12)} D_gap=${match.D_gap.toFixed(12)}.`,
      match.congruence,
    );
  }
  if (Math.abs(match.pentaQSide - match.gapPentagonSide) > tol) {
    throw new GeometryMismatchError(
      `s_penta(α_p*)≠s_gap after α_p*=${match.alphaPenta.toExponential(4)}: `
      + `s_p=${match.pentaQSide.toFixed(12)} s_gap=${match.gapPentagonSide.toFixed(12)}.`,
      match.congruence,
    );
  }
  if (Math.abs(match.phiPenta - match.phiGap) > 1e-8) {
    throw new GeometryMismatchError(
      `Φ_penta≠Φ_gap after α_p*: Φ_p=${match.phiPenta} Φ_gap=${match.phiGap}.`,
      match.congruence,
    );
  }
  return match;
}

export { scaleAboutCentroid } from './reschCoreGamma';
