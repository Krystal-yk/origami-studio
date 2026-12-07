/**
 * Lightweight half-edge mesh tailored for rigid-origami kinematics.
 *
 * Orientation contract: every face stores its half-edges in counter-clockwise
 * order when viewed from the face normal side, so the face always lies to the
 * *left* of each of its half-edges. Given that, the CCW successor of an
 * outgoing half-edge `h` around its origin vertex is `h.prev.twin`, and the CW
 * predecessor is `h.twin.next`. Both circulators are used by
 * {@link OrigamiVertex.getOutgoingHalfEdges}.
 *
 * Rim edges get a paired boundary half-edge with `face === null`, so every
 * vertex fan is a closed cycle. Without it the circulator would drop the last
 * spoke of an open fan and the sector angles around rim vertices would be
 * incomplete, which the Kawasaki and closure checks depend on. Traversal still
 * tolerates `twin === null` so hand-built or partially wired meshes terminate
 * instead of hanging.
 *
 * The module is intentionally dependency-free (no three.js) so the kinematic
 * layer and unit tests can use it outside the renderer.
 */

export type CreaseType = 'mountain' | 'valley' | 'boundary';

export type Vec3 = [number, number, number];

/** Upper bound on a single vertex fan; guards against corrupt connectivity. */
const MAX_FAN = 1024;

export class OrigamiVertex {
  readonly id: number;
  x: number;
  y: number;
  z: number;

  /** Any half-edge whose origin is this vertex, or null for an isolated vertex. */
  halfEdge: HalfEdge | null = null;

  constructor(id: number, x = 0, y = 0, z = 0) {
    this.id = id;
    this.x = x;
    this.y = y;
    this.z = z;
  }

  get position(): Vec3 {
    return [this.x, this.y, this.z];
  }

  set(x: number, y: number, z: number): void {
    this.x = x;
    this.y = y;
    this.z = z;
  }

  /**
   * Yields every outgoing half-edge exactly once, in counter-clockwise order.
   *
   * Interior vertices produce a closed fan; boundary vertices are rewound to
   * the clockwise-most edge first so the open fan is emitted from one rim to
   * the other. Traversal is bounded by a visited set, so a malformed mesh
   * terminates early instead of hanging the renderer.
   */
  *getOutgoingHalfEdges(): Generator<HalfEdge, void, void> {
    const start = this.fanStart();
    if (start === null) return;

    const visited = new Set<HalfEdge>();
    let h: HalfEdge | null = start;
    while (h !== null && !visited.has(h)) {
      visited.add(h);
      yield h;
      const prev: HalfEdge | null = h.prev;
      h = prev === null ? null : prev.twin;
    }
  }

  /** Neighbouring vertices in the same CCW order as the outgoing fan. */
  getNeighbors(): OrigamiVertex[] {
    const out: OrigamiVertex[] = [];
    for (const h of this.getOutgoingHalfEdges()) out.push(h.targetVertex);
    return out;
  }

  /** Incident faces in CCW order; boundary gaps are simply absent. */
  getIncidentFaces(): OrigamiFace[] {
    const out: OrigamiFace[] = [];
    for (const h of this.getOutgoingHalfEdges()) {
      if (h.face !== null) out.push(h.face);
    }
    return out;
  }

  get degree(): number {
    let n = 0;
    for (const _ of this.getOutgoingHalfEdges()) n++;
    return n;
  }

  /** True when the fan is open, i.e. the vertex sits on the sheet rim. */
  isBoundary(): boolean {
    for (const h of this.getOutgoingHalfEdges()) {
      if (h.twin === null || h.face === null) return true;
    }
    return false;
  }

  /**
   * Rewinds clockwise to the first outgoing half-edge of the fan. For an
   * interior vertex the fan is cyclic and the stored half-edge is returned.
   */
  private fanStart(): HalfEdge | null {
    const first = this.halfEdge;
    if (first === null) return null;

    let h: HalfEdge = first;
    for (let guard = 0; guard < MAX_FAN; guard++) {
      const twin = h.twin;
      if (twin === null) return h;
      const back = twin.next;
      if (back === null) return h;
      if (back === first) return first;
      h = back;
    }
    return first;
  }
}

export class HalfEdge {
  readonly id: number;

  /** Origin of this half-edge. */
  vertex: OrigamiVertex;
  /** Destination of this half-edge. */
  targetVertex: OrigamiVertex;

  face: OrigamiFace | null = null;
  next: HalfEdge | null = null;
  prev: HalfEdge | null = null;
  /** Opposite half-edge, or null on a boundary edge. */
  twin: HalfEdge | null = null;
  /** Undirected edge carrying the crease assignment and dihedral angle. */
  edge: OrigamiEdge | null = null;

  constructor(id: number, vertex: OrigamiVertex, targetVertex: OrigamiVertex) {
    this.id = id;
    this.vertex = vertex;
    this.targetVertex = targetVertex;
  }

  /** True when this half-edge is the face-less side of a rim edge. */
  get isGhost(): boolean {
    return this.face === null;
  }

  /** True when the underlying undirected edge lies on the sheet rim. */
  get isBoundary(): boolean {
    return this.face === null || this.twin === null || this.twin.face === null;
  }

  /** Direction vector from origin to target (unnormalised). */
  vector(): Vec3 {
    return [
      this.targetVertex.x - this.vertex.x,
      this.targetVertex.y - this.vertex.y,
      this.targetVertex.z - this.vertex.z,
    ];
  }

  length(): number {
    const [dx, dy, dz] = this.vector();
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }
}

export class OrigamiEdge {
  readonly id: number;

  /** One of the two half-edges; the other is `halfEdge.twin`. */
  halfEdge: HalfEdge;

  creaseType: CreaseType;
  /**
   * Current dihedral angle in radians. 0 is flat (unfolded); the magnitude is
   * the deviation from flat and the sign follows {@link foldSign}.
   */
  dihedralAngle = 0;

  constructor(id: number, halfEdge: HalfEdge, creaseType: CreaseType = 'boundary') {
    this.id = id;
    this.halfEdge = halfEdge;
    this.creaseType = creaseType;
  }

  get twinHalfEdge(): HalfEdge | null {
    return this.halfEdge.twin;
  }

  get isBoundary(): boolean {
    return this.creaseType === 'boundary' || this.halfEdge.isBoundary;
  }

  get v1(): OrigamiVertex {
    return this.halfEdge.vertex;
  }

  get v2(): OrigamiVertex {
    return this.halfEdge.targetVertex;
  }

  /** Sign convention consumed by the kinematic solver: valley folds positive. */
  get foldSign(): -1 | 0 | 1 {
    if (this.creaseType === 'valley') return 1;
    if (this.creaseType === 'mountain') return -1;
    return 0;
  }

  length(): number {
    return this.halfEdge.length();
  }
}

export class OrigamiFace {
  readonly id: number;

  /** Any half-edge of this face's CCW boundary loop. */
  halfEdge: HalfEdge | null = null;

  constructor(id: number) {
    this.id = id;
  }

  /** Boundary half-edges in CCW order, bounded against broken `next` chains. */
  *getHalfEdges(): Generator<HalfEdge, void, void> {
    const start = this.halfEdge;
    if (start === null) return;

    const visited = new Set<HalfEdge>();
    let h: HalfEdge | null = start;
    while (h !== null && !visited.has(h)) {
      visited.add(h);
      yield h;
      h = h.next;
    }
  }

  getVertices(): OrigamiVertex[] {
    const out: OrigamiVertex[] = [];
    for (const h of this.getHalfEdges()) out.push(h.vertex);
    return out;
  }

  get degree(): number {
    let n = 0;
    for (const _ of this.getHalfEdges()) n++;
    return n;
  }

  /** Newell normal, normalised; robust for the near-planar facets we fold. */
  normal(): Vec3 {
    const verts = this.getVertices();
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let i = 0; i < verts.length; i++) {
      const a = verts[i];
      const b = verts[(i + 1) % verts.length];
      nx += (a.y - b.y) * (a.z + b.z);
      ny += (a.z - b.z) * (a.x + b.x);
      nz += (a.x - b.x) * (a.y + b.y);
    }
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len < 1e-15) return [0, 0, 0];
    return [nx / len, ny / len, nz / len];
  }

  centroid(): Vec3 {
    const verts = this.getVertices();
    if (verts.length === 0) return [0, 0, 0];
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const v of verts) {
      cx += v.x;
      cy += v.y;
      cz += v.z;
    }
    return [cx / verts.length, cy / verts.length, cz / verts.length];
  }
}

function directedKey(from: number, to: number): string {
  return `${from}->${to}`;
}

export class HalfEdgeMesh {
  vertices: OrigamiVertex[] = [];
  halfEdges: HalfEdge[] = [];
  edges: OrigamiEdge[] = [];
  faces: OrigamiFace[] = [];

  addVertex(x: number, y: number, z: number): OrigamiVertex {
    const v = new OrigamiVertex(this.vertices.length, x, y, z);
    this.vertices.push(v);
    return v;
  }

  /**
   * Builds connectivity from an indexed polygon soup. Each polygon must list
   * its vertex indices counter-clockwise; shared edges are paired into twins
   * and unmatched ones become boundary creases.
   *
   * Throws on non-manifold input (the same directed edge used twice), because
   * rigid-origami kinematics has no meaningful interpretation for it.
   */
  static fromPolygons(
    positions: readonly Vec3[],
    polygons: readonly (readonly number[])[],
  ): HalfEdgeMesh {
    const mesh = new HalfEdgeMesh();
    for (const [x, y, z] of positions) mesh.addVertex(x, y, z);

    const directed = new Map<string, HalfEdge>();

    for (const loop of polygons) {
      if (loop.length < 3) {
        throw new Error(`Polygon needs at least 3 vertices, got ${loop.length}.`);
      }

      const face = new OrigamiFace(mesh.faces.length);
      mesh.faces.push(face);

      const ring: HalfEdge[] = [];
      for (let i = 0; i < loop.length; i++) {
        const from = loop[i];
        const to = loop[(i + 1) % loop.length];
        const origin = mesh.vertices[from];
        const target = mesh.vertices[to];
        if (origin === undefined || target === undefined) {
          throw new Error(`Polygon references unknown vertex index ${origin === undefined ? from : to}.`);
        }

        const key = directedKey(from, to);
        if (directed.has(key)) {
          throw new Error(`Non-manifold mesh: directed edge ${key} is used by two faces.`);
        }

        const he = new HalfEdge(mesh.halfEdges.length, origin, target);
        he.face = face;
        mesh.halfEdges.push(he);
        directed.set(key, he);
        ring.push(he);

        if (origin.halfEdge === null) origin.halfEdge = he;
      }

      for (let i = 0; i < ring.length; i++) {
        ring[i].next = ring[(i + 1) % ring.length];
        ring[i].prev = ring[(i - 1 + ring.length) % ring.length];
      }
      face.halfEdge = ring[0];
    }

    for (const he of mesh.halfEdges) {
      if (he.twin !== null) continue;
      const opposite = directed.get(directedKey(he.targetVertex.id, he.vertex.id));
      if (opposite === undefined) continue;
      he.twin = opposite;
      opposite.twin = he;
    }

    mesh.buildBoundaryLoops();
    mesh.buildEdges();
    return mesh;
  }

  /**
   * Pairs every unmatched half-edge with a face-less boundary half-edge and
   * chains those into rim loops, so vertex circulation never dead-ends.
   *
   * Assumes a manifold boundary: each rim vertex has exactly one outgoing
   * boundary half-edge. Pinch vertices touching two rim loops are left
   * unchained and reported by {@link validate}.
   */
  private buildBoundaryLoops(): void {
    const ghosts: HalfEdge[] = [];
    for (const he of this.halfEdges.slice()) {
      if (he.twin !== null) continue;
      const ghost = new HalfEdge(this.halfEdges.length, he.targetVertex, he.vertex);
      ghost.face = null;
      ghost.twin = he;
      he.twin = ghost;
      this.halfEdges.push(ghost);
      ghosts.push(ghost);
    }

    const ghostByOrigin = new Map<number, HalfEdge>();
    for (const g of ghosts) {
      if (!ghostByOrigin.has(g.vertex.id)) ghostByOrigin.set(g.vertex.id, g);
    }
    for (const g of ghosts) {
      const nxt = ghostByOrigin.get(g.targetVertex.id);
      if (nxt === undefined) continue;
      g.next = nxt;
      nxt.prev = g;
    }
  }

  private buildEdges(): void {
    for (const he of this.halfEdges) {
      if (he.edge !== null) continue;
      const twin = he.twin;
      const primary = he.face !== null ? he : twin !== null && twin.face !== null ? twin : he;
      const type: CreaseType = primary.isBoundary ? 'boundary' : 'valley';
      const edge = new OrigamiEdge(this.edges.length, primary, type);
      this.edges.push(edge);
      he.edge = edge;
      if (twin !== null) twin.edge = edge;
    }
  }

  /**
   * Connectivity self-check. Returns a list of human-readable problems; an
   * empty list means the mesh is well-formed. Used by tests and by the
   * parametric generators before handing a mesh to the solver.
   */
  validate(): string[] {
    const problems: string[] = [];

    for (const he of this.halfEdges) {
      if (he.next === null) problems.push(`half-edge ${he.id} has no next`);
      if (he.prev === null) problems.push(`half-edge ${he.id} has no prev`);
      if (he.next !== null && he.next.prev !== he) {
        problems.push(`half-edge ${he.id}: next.prev mismatch`);
      }
      if (he.prev !== null && he.prev.next !== he) {
        problems.push(`half-edge ${he.id}: prev.next mismatch`);
      }
      if (he.twin !== null) {
        if (he.twin.twin !== he) problems.push(`half-edge ${he.id}: twin is not symmetric`);
        if (he.twin.vertex !== he.targetVertex || he.twin.targetVertex !== he.vertex) {
          problems.push(`half-edge ${he.id}: twin endpoints do not match`);
        }
      }
      if (he.next !== null && he.next.vertex !== he.targetVertex) {
        problems.push(`half-edge ${he.id}: next does not start at this target`);
      }
    }

    for (const face of this.faces) {
      if (face.degree < 3) problems.push(`face ${face.id} has degree ${face.degree}`);
    }

    for (const v of this.vertices) {
      if (v.halfEdge === null) continue;
      const seen = new Set<HalfEdge>();
      for (const h of v.getOutgoingHalfEdges()) {
        if (h.vertex !== v) {
          problems.push(`vertex ${v.id}: fan yielded a half-edge owned by ${h.vertex.id}`);
        }
        seen.add(h);
      }
      const actual = this.halfEdges.filter((h) => h.vertex === v).length;
      if (seen.size !== actual) {
        problems.push(`vertex ${v.id}: fan visited ${seen.size} of ${actual} outgoing half-edges`);
      }
    }

    return problems;
  }
}
