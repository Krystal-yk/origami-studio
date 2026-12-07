import { describe, expect, it } from 'vitest';
import { HalfEdge, HalfEdgeMesh, OrigamiVertex, type Vec3 } from './HalfEdge';

const TAU = Math.PI * 2;

/**
 * Triangle fan around a central vertex (index 0) with `spokes` rim vertices
 * laid out CCW in the z=0 plane. `closed` adds the wrap-around triangle, which
 * is the difference between an interior vertex and a rim vertex.
 */
function triangleFan(spokes: number, closed: boolean): HalfEdgeMesh {
  const positions: Vec3[] = [[0, 0, 0]];
  for (let i = 0; i < spokes; i++) {
    const a = (TAU * i) / spokes;
    positions.push([Math.cos(a), Math.sin(a), 0]);
  }

  const polygons: number[][] = [];
  const count = closed ? spokes : spokes - 1;
  for (let i = 0; i < count; i++) {
    polygons.push([0, i + 1, ((i + 1) % spokes) + 1]);
  }

  return HalfEdgeMesh.fromPolygons(positions, polygons);
}

/** Angular steps between consecutive neighbours, normalised into (0, 2π]. */
function angularSteps(center: OrigamiVertex, neighbors: OrigamiVertex[]): number[] {
  const angles = neighbors.map((v) => Math.atan2(v.y - center.y, v.x - center.x));
  const steps: number[] = [];
  for (let i = 0; i < angles.length - 1; i++) {
    let d = angles[i + 1] - angles[i];
    while (d <= 1e-9) d += TAU;
    while (d > TAU) d -= TAU;
    steps.push(d);
  }
  return steps;
}

function collect(vertex: OrigamiVertex, cap = 64): HalfEdge[] {
  const out: HalfEdge[] = [];
  for (const h of vertex.getOutgoingHalfEdges()) {
    out.push(h);
    if (out.length > cap) break;
  }
  return out;
}

describe('HalfEdgeMesh construction', () => {
  it('builds a well-formed closed fan', () => {
    const mesh = triangleFan(6, true);
    expect(mesh.validate()).toEqual([]);
    expect(mesh.faces).toHaveLength(6);
    expect(mesh.vertices).toHaveLength(7);
  });

  it('builds a well-formed open fan', () => {
    const mesh = triangleFan(6, false);
    expect(mesh.validate()).toEqual([]);
    expect(mesh.faces).toHaveLength(5);
  });

  it('rejects non-manifold input', () => {
    const positions: Vec3[] = [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
    ];
    expect(() =>
      HalfEdgeMesh.fromPolygons(positions, [
        [0, 1, 2],
        [0, 1, 2],
      ]),
    ).toThrow(/non-manifold/i);
  });

  it('orients faces CCW so the Newell normal points along +Z', () => {
    const mesh = triangleFan(3, true);
    const [nx, ny, nz] = mesh.faces[0].normal();
    expect(nx).toBeCloseTo(0, 10);
    expect(ny).toBeCloseTo(0, 10);
    expect(nz).toBeCloseTo(1, 10);
  });
});

describe('OrigamiVertex.getOutgoingHalfEdges', () => {
  it('visits every spoke of an interior vertex exactly once', () => {
    const mesh = triangleFan(6, true);
    const center = mesh.vertices[0];
    const fan = collect(center);

    expect(fan).toHaveLength(6);
    expect(new Set(fan).size).toBe(6);
    expect(fan.every((h) => h.vertex === center)).toBe(true);
    expect(center.degree).toBe(6);
    expect(center.isBoundary()).toBe(false);
  });

  it('walks counter-clockwise around an interior vertex', () => {
    const spokes = 8;
    const mesh = triangleFan(spokes, true);
    const center = mesh.vertices[0];

    const neighbors = center.getNeighbors();
    expect(new Set(neighbors).size).toBe(spokes);

    for (const step of angularSteps(center, neighbors)) {
      expect(step).toBeCloseTo(TAU / spokes, 9);
    }
  });

  it('covers the whole open fan of a rim vertex, including the last spoke', () => {
    const spokes = 6;
    const mesh = triangleFan(spokes, false);
    const center = mesh.vertices[0];

    // Every rim vertex stays reachable even though the wrap-around face is
    // missing; the last spoke is only carried by a boundary half-edge.
    const neighbors = center.getNeighbors();
    expect(new Set(neighbors).size).toBe(spokes);
    expect(neighbors).toContain(mesh.vertices[spokes]);
    expect(center.isBoundary()).toBe(true);
    expect(center.getIncidentFaces()).toHaveLength(spokes - 1);

    // The fan is rewound to the clockwise-most spoke, so it starts at rim 0.
    expect(neighbors[0]).toBe(mesh.vertices[1]);
    for (const step of angularSteps(center, neighbors)) {
      expect(step).toBeCloseTo(TAU / spokes, 9);
    }
  });

  it('yields nothing for an isolated vertex', () => {
    const mesh = new HalfEdgeMesh();
    const lonely = mesh.addVertex(0, 0, 0);
    expect(collect(lonely)).toHaveLength(0);
    expect(lonely.degree).toBe(0);
  });
});

describe('OrigamiVertex fan termination on corrupt connectivity', () => {
  it('stops when the CCW circulator forms a cycle that skips the start', () => {
    const mesh = triangleFan(6, true);
    const center = mesh.vertices[0];
    const fan = collect(center);

    // Wire fan[1] -> fan[2] -> fan[1], a 2-cycle that never returns to fan[0].
    fan[1].prev!.twin = fan[2];
    fan[2].prev!.twin = fan[1];

    const walked = collect(center, 512);
    expect(walked.length).toBeLessThanOrEqual(6);
    expect(new Set(walked).size).toBe(walked.length);
  });

  it('stops when a spoke points back at itself', () => {
    const mesh = triangleFan(5, true);
    const center = mesh.vertices[0];
    const fan = collect(center);

    fan[0].prev!.twin = fan[0];

    const walked = collect(center, 512);
    expect(walked.length).toBeLessThanOrEqual(5);
  });

  it('stops when the clockwise rewind never reaches a rim or the start', () => {
    const mesh = triangleFan(6, true);
    const center = mesh.vertices[0];
    const fan = collect(center);

    // Rewind path first -> fan[1] -> fan[2] -> fan[1] -> ... never revisits
    // fan[0], so only the MAX_FAN guard can break it.
    fan[0].twin!.next = fan[1];
    fan[1].twin!.next = fan[2];
    fan[2].twin!.next = fan[1];

    const walked = collect(center, 512);
    expect(walked.length).toBeLessThanOrEqual(512);
    expect(new Set(walked).size).toBe(walked.length);
  });

  it('stops when a face loop is broken', () => {
    const mesh = triangleFan(4, true);
    const face = mesh.faces[0];
    const first = face.halfEdge!;
    first.next!.next = first.next;

    const loop: HalfEdge[] = [];
    for (const h of face.getHalfEdges()) {
      loop.push(h);
      if (loop.length > 128) break;
    }
    expect(loop.length).toBeLessThanOrEqual(3);
  });
});

describe('OrigamiEdge crease assignment', () => {
  it('marks rim edges boundary and interior creases foldable', () => {
    const mesh = triangleFan(6, false);
    const boundary = mesh.edges.filter((e) => e.creaseType === 'boundary');
    const interior = mesh.edges.filter((e) => e.creaseType !== 'boundary');

    expect(boundary.length).toBeGreaterThan(0);
    expect(interior.length).toBeGreaterThan(0);
    expect(boundary.every((e) => e.foldSign === 0)).toBe(true);
    expect(interior.every((e) => e.isBoundary === false)).toBe(true);
    expect(mesh.edges.every((e) => e.dihedralAngle === 0)).toBe(true);
  });

  it('reports fold direction from the crease type', () => {
    const mesh = triangleFan(4, true);
    const edge = mesh.edges.find((e) => !e.isBoundary)!;

    edge.creaseType = 'mountain';
    expect(edge.foldSign).toBe(-1);
    edge.creaseType = 'valley';
    expect(edge.foldSign).toBe(1);
  });
});
