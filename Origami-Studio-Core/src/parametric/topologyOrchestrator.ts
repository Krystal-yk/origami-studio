/** Unit allocator for assemblies with an explicitly requested heterogeneous topology. */

import {
  PentagonalReschUnit,
  TriangularReschUnit,
  type AllocatedReschUnit,
  type HeterogeneousReschAssembly,
  type TopologyAllocation,
  type VertexFaceBond,
} from '../origami/types';
import { cross, dot, normalise, type Vec3 } from '../origami/se3';
import { assemblyDirections, previewSphericalValency, regularIcosahedronFaces } from './MultiUnitAssembler';
import type { ReschUnitCount } from './TopologyPreset';

function azimuthAround(axis: Vec3, point: Vec3): number {
  const n = normalise(axis);
  const ref = Math.abs(n[2]) < 0.9 ? normalise(cross(n, [0, 0, 1])) : normalise(cross(n, [1, 0, 0]));
  const y = cross(n, ref);
  return Math.atan2(dot(point, y), dot(point, ref));
}

function icosahedronBonds(): { faceVertices: number[][]; vertexFaces: number[][]; bonds: VertexFaceBond[] } {
  const verts = assemblyDirections(12);
  const faceVertices = regularIcosahedronFaces(verts);
  const faceCenters = faceVertices.map((ids) => {
    const c: Vec3 = [0, 0, 0];
    for (const i of ids) {
      c[0] += verts[i][0];
      c[1] += verts[i][1];
      c[2] += verts[i][2];
    }
    const inv = 1 / Math.max(ids.length, 1);
    return [c[0] * inv, c[1] * inv, c[2] * inv] as Vec3;
  });
  const vertexFaces = verts.map((v, j) => {
    const incident: number[] = [];
    faceVertices.forEach((vs, i) => {
      if (vs.includes(j)) incident.push(i);
    });
    return incident.sort((a, b) => azimuthAround(v, faceCenters[a]) - azimuthAround(v, faceCenters[b]));
  });
  const bonds: VertexFaceBond[] = [];
  faceVertices.forEach((vs, face) => {
    vs.forEach((vertex, faceCorner) => {
      const rays = vertexFaces[vertex];
      const found = rays.indexOf(face);
      const vertexRay = ((found < 0 ? 0 : found) % 5) as 0 | 1 | 2 | 3 | 4;
      const corner = faceCorner as 0 | 1 | 2;
      const fi = (corner + 1) as 1 | 2 | 3;
      const vi = (vertexRay + 1) as 1 | 2 | 3 | 4 | 5;
      bonds.push({
        face,
        faceCorner: corner,
        faceSlot: (`q${fi}`) as VertexFaceBond['faceSlot'],
        faceA: (`a${fi}`) as VertexFaceBond['faceA'],
        faceB: (`b${fi}`) as VertexFaceBond['faceB'],
        vertex,
        vertexRay,
        vertexSlot: (`q${vi}`) as VertexFaceBond['vertexSlot'],
        vertexA: (`a${vi}`) as VertexFaceBond['vertexA'],
        vertexB: (`b${vi}`) as VertexFaceBond['vertexB'],
      });
    });
  });
  return { faceVertices, vertexFaces, bonds };
}

/**
 * Allocate face units. Pentagon insertion is opt-in; a valency preview alone
 * does not author new units or connections in the assembly.
 */
export function orchestrateTopology(
  unitCount: ReschUnitCount,
  options: { injectPentagons?: boolean } = {},
): TopologyAllocation {
  const preview = previewSphericalValency(unitCount);
  const faceKind = preview.faceUnitKind;
  const inject = Boolean(options.injectPentagons) && preview.injectPentagonalAtVertices;
  const faceUnits: AllocatedReschUnit[] = Array.from({ length: preview.faces }, (_, index) => ({
    index,
    kind: faceKind,
    role: 'face' as const,
    valence: preview.faceSides,
    incident: [] as number[],
  }));
  const vertexUnits: AllocatedReschUnit[] = inject
    ? Array.from({ length: preview.vertices }, (_, index) => ({
        index,
        kind: 'pentagonal' as const,
        role: 'vertex' as const,
        valence: preview.vertexValence,
        incident: [] as number[],
      }))
    : [];

  let bonds: VertexFaceBond[] = [];
  if (inject && unitCount === 20) {
    const inc = icosahedronBonds();
    bonds = inc.bonds;
    inc.faceVertices.forEach((vs, i) => {
      faceUnits[i].incident = vs;
    });
    inc.vertexFaces.forEach((fs, j) => {
      vertexUnits[j].incident = fs;
    });
  }

  const units = [...faceUnits, ...vertexUnits];
  const triangularCount = units.filter((u) => u.kind === 'triangular').length;
  const pentagonalCount = units.filter((u) => u.kind === 'pentagonal').length;
  return {
    polyhedron: preview.polyhedron,
    chi: preview.chi,
    faceCount: preview.faces,
    vertexCount: preview.vertices,
    edgeCount: preview.edges,
    faceSideCount: preview.faceSides,
    vertexValence: preview.vertexValence,
    units,
    triangularCount,
    pentagonalCount,
    fiveValentVertexCount: preview.fiveValentVertexCount,
    injectedPentagons: inject && pentagonalCount > 0,
    vertexFaceBonds: bonds,
    triangleTriangleAdjacencies: inject ? 0 : preview.edges,
    note: preview.note,
  };
}

export function icosahedronIncidences(): {
  faceVertices: number[][];
  vertexFaces: number[][];
  bonds: VertexFaceBond[];
} {
  return icosahedronBonds();
}

/** Regular icosahedron scaled so adjacent vertices are `edge` apart. */
export function icosahedronShell(edge: number): {
  vertices: Vec3[];
  faceVertices: number[][];
  vertexFaces: number[][];
  faceCorners: Vec3[][];
} {
  const dirs = assemblyDirections(12);
  let minEdge = Infinity;
  for (let i = 0; i < dirs.length; i++) {
    for (let j = i + 1; j < dirs.length; j++) {
      const d = Math.hypot(dirs[i][0] - dirs[j][0], dirs[i][1] - dirs[j][1], dirs[i][2] - dirs[j][2]);
      if (d > 0.2 && d < minEdge) minEdge = d;
    }
  }
  const s = edge / Math.max(minEdge, 1e-9);
  const vertices = dirs.map((v) => [v[0] * s, v[1] * s, v[2] * s] as Vec3);
  const { faceVertices, vertexFaces } = icosahedronBonds();
  const faceCorners = faceVertices.map((ids) => ids.map((i) => vertices[i]));
  return { vertices, faceVertices, vertexFaces, faceCorners };
}

export function allocationAssembly(allocation: TopologyAllocation): HeterogeneousReschAssembly {
  const units = allocation.units.map((u) =>
    u.kind === 'pentagonal' ? PentagonalReschUnit : TriangularReschUnit,
  );
  return {
    units,
    triangularCount: allocation.triangularCount,
    pentagonalCount: allocation.pentagonalCount,
  };
}

export function vertexDirections(): Vec3[] {
  return assemblyDirections(12);
}
