import {
  Vertex,
  Crease,
  Face,
  CreaseType,
  MotionGroup,
  Actuator,
  LinearActuator,
  MotorActuator,
  ClosedLoopWeld,
  PatternLayer,
  UserConstraint,
  ConstraintKind,
  ConstraintSpace,
  IReschUnit,
  PointAssemblyTemplate,
  AssemblyContactPairing,
  ReschUnitKind,
  TopologicalInterference,
  foldAngleForCreaseType,
  reschUnitByKind,
  diagnoseHomogeneousIcosahedronInterference,
} from './types';
import { bindReschPleatsToInnerMotor, getReschEffectiveFoldOverride } from './reschCoupling';
import { undirectedEdgeKey } from './geometryIdentity';

const GROUP_PALETTE = [
  'hsl(280 70% 60%)',
  'hsl(170 70% 50%)',
  'hsl(30 90% 55%)',
  'hsl(330 75% 60%)',
  'hsl(210 80% 60%)',
  'hsl(95 60% 50%)',
];

export function isBoundaryCrease(
  model: Pick<OrigamiModel, 'creases' | 'assemblyBoundaryCreaseIds'>,
  creaseId: string,
): boolean {
  const crease = model.creases.get(creaseId);
  return Boolean(crease?.patternBoundary || crease?.assemblyBoundary)
    || model.assemblyBoundaryCreaseIds?.includes(creaseId) === true;
}

export class OrigamiModel {
  vertices: Map<string, Vertex> = new Map();
  creases: Map<string, Crease> = new Map();
  faces: Map<string, Face> = new Map();
  groups: Map<string, MotionGroup> = new Map();
  actuators: Map<string, Actuator> = new Map();
  layers: Map<string, PatternLayer> = new Map();
  closedLoopWelds: Map<string, ClosedLoopWeld> = new Map();
  constraints: Map<string, UserConstraint> = new Map();
  /** Vertices that may snap to form fold-time coincidence (not 2D merge). */
  private weldAnchorByVertex = new Map<string, string>();
  /** Union-find for coincident2d / stamp shares. Does not merge vertex IDs. */
  private equivParent = new Map<string, string>();
  stampShares: Array<{ stampId: string; localIndex: number; vertexId: string; shared: boolean }> = [];
  thickness: number;
  /**
   * Active Resch unit family for this pattern. The current 2D net is a
   * TriangularReschUnit. PentagonalReschUnit is reserved and does not
   * rewrite the crease pattern.
   */
  reschUnitKind: ReschUnitKind = 'triangular';
  /** Ordered q-point count for a custom assembly profile, when it differs from its family default. */
  assemblyPointCount?: number;
  assemblyPointTemplate?: PointAssemblyTemplate;
  analyticRttUnitSource?: {
    layerId: string;
    side: number;
    gamma: number;
    center: { x: number; y: number };
    geometryFingerprint: string;
  };
  /** Creases explicitly identified as one cyclic unit boundary. */
  assemblyBoundaryCreaseIds?: string[];
  /** User-authored cyclic correspondence for opposed two-unit assembly. */
  assemblyContactPairing?: AssemblyContactPairing;

  private nextVertexId = 0;
  private nextCreaseId = 0;
  private nextFaceId = 0;
  private nextGroupId = 0;
  private nextActuatorId = 0;
  private nextLayerId = 0;
  private nextWeldId = 0;
  private nextConstraintId = 0;

  constructor(thickness = 0.05) {
    this.thickness = thickness;
  }

  reschUnit(): IReschUnit {
    return reschUnitByKind(this.reschUnitKind);
  }

  /** True when every stamped unit is the traditional 3-edge triangular Resch. */
  isHomogeneousTriangularResch(): boolean {
    if (this.reschUnitKind !== 'triangular') return false;
    for (const face of this.faces.values()) {
      if (face.atomicKind === 'pentagon') return false;
    }
    return true;
  }

  diagnoseIcosahedronInterference(unitCount: number): TopologicalInterference {
    return diagnoseHomogeneousIcosahedronInterference(
      this.reschUnit(),
      unitCount,
      this.isHomogeneousTriangularResch(),
    );
  }

  registerAnalyticRttUnitSource(source: {
    layerId: string;
    side: number;
    gamma: number;
    center: { x: number; y: number };
  }): void {
    const geometryFingerprint = this.analyticRttGeometryFingerprint(source.layerId);
    if (!geometryFingerprint) {
      throw new Error(`Cannot register analytic RTT source for missing layer "${source.layerId}".`);
    }
    this.analyticRttUnitSource = {
      ...source,
      center: { ...source.center },
      geometryFingerprint,
    };
  }

  validatedAnalyticRttUnitSource(): {
    layerId: string;
    side: number;
    gamma: number;
    center: { x: number; y: number };
  } | null {
    const source = this.analyticRttUnitSource;
    if (
      !source
      || !Number.isFinite(source.side)
      || source.side <= 0
      || !Number.isFinite(source.gamma)
      || !Number.isFinite(source.center.x)
      || !Number.isFinite(source.center.y)
      || this.analyticRttGeometryFingerprint(source.layerId) !== source.geometryFingerprint
    ) {
      return null;
    }
    return {
      layerId: source.layerId,
      side: source.side,
      gamma: source.gamma,
      center: { ...source.center },
    };
  }

  private analyticRttGeometryFingerprint(layerId: string): string | null {
    const layer = this.layers.get(layerId);
    if (!layer) return null;
    const vertices = layer.vertexIds.map((id) => {
      const vertex = this.getVertex(id);
      return vertex ? [id, vertex.x, vertex.y, vertex.rimRole ?? null] : [id, null, null, null];
    });
    const creases = layer.creaseIds.map((id) => {
      const crease = this.getCrease(id);
      return crease
        ? [id, crease.v1, crease.v2, crease.type, crease.rimRole ?? null]
        : [id, null, null, null, null];
    });
    return JSON.stringify({
      layerId,
      vertices,
      creases,
      faces: [...this.faces.values()].map((face) => [
        face.id,
        face.panelId ?? null,
        face.atomicKind ?? null,
        ...face.vertexIds,
      ]),
      atomicShell: layer.atomicShell
        ? [layer.atomicShell.kind, ...layer.atomicShell.vertexIds]
        : null,
    });
  }

  addVertex(x: number, y: number, id?: string, layerId?: string): Vertex {
    const vId = id ?? `v${this.nextVertexId++}`;
    const v: Vertex = { id: vId, x, y, layerId };
    this.vertices.set(vId, v);
    if (layerId) {
      const layer = this.layers.get(layerId);
      if (layer && !layer.vertexIds.includes(vId)) layer.vertexIds.push(vId);
    }
    return v;
  }

  addCrease(
    v1Id: string,
    v2Id: string,
    type: CreaseType,
    foldAngle = 0,
    id?: string,
    layerId?: string,
  ): Crease {
    const cId = id ?? `c${this.nextCreaseId++}`;
    const c: Crease = {
      id: cId,
      v1: v1Id,
      v2: v2Id,
      type,
      foldAngle,
      layerId,
      assemblyBoundary: false,
    };
    this.creases.set(cId, c);
    if (layerId) {
      const layer = this.layers.get(layerId);
      if (layer && !layer.creaseIds.includes(cId)) layer.creaseIds.push(cId);
    }
    return c;
  }

  addFace(vertexIds: string[], id?: string): Face {
    const fId = id ?? `f${this.nextFaceId++}`;
    const f: Face = { id: fId, vertexIds };
    this.faces.set(fId, f);
    return f;
  }

  getVertex(id: string): Vertex | undefined { return this.vertices.get(id); }
  getCrease(id: string): Crease | undefined { return this.creases.get(id); }
  getGroup(id: string): MotionGroup | undefined { return this.groups.get(id); }

  removeCrease(id: string): void {
    this.creases.delete(id);
    this.assemblyBoundaryCreaseIds = this.assemblyBoundaryCreaseIds?.filter((creaseId) => creaseId !== id);
    for (const g of this.groups.values()) g.ratios.delete(id);
    for (const a of Array.from(this.actuators.values())) {
      if (a.kind === 'motor' && a.creaseId === id) this.actuators.delete(a.id);
    }
  }

  setAssemblyBoundaryCreases(creaseIds: readonly string[]): void {
    const selected = new Set(creaseIds);
    for (const crease of this.creases.values()) {
      crease.assemblyBoundary = selected.has(crease.id);
    }
    this.assemblyBoundaryCreaseIds = [...selected].filter((creaseId) => this.creases.has(creaseId));
  }

  setAssemblyContactPairing(pairing: AssemblyContactPairing | undefined): void {
    if (!pairing) {
      this.assemblyContactPairing = undefined;
      return;
    }
    const count = this.assemblyPointCount ?? this.reschUnit().rimRayCount;
    if (
      !Number.isInteger(pairing.offset)
      || pairing.offset < 0
      || pairing.offset >= count
      || (pairing.direction !== 'forward' && pairing.direction !== 'reverse')
    ) {
      throw new Error('Contact pairing must have a valid cyclic offset and direction.');
    }
    if (pairing.pointPairs !== undefined) {
      const seenPairs = new Set<string>();
      const usedUnitPointA = new Set<string>();
      const usedUnitPointB = new Set<string>();
      for (const pair of pairing.pointPairs) {
        const unitA = pair.unitA ?? 1;
        const unitB = pair.unitB ?? 2;
        const reversed = unitA > unitB;
        const lowerUnit = reversed ? unitB : unitA;
        const higherUnit = reversed ? unitA : unitB;
        const lowerPoint = reversed ? pair.pointB : pair.pointA;
        const higherPoint = reversed ? pair.pointA : pair.pointB;
        const pairGroup = `${lowerUnit}:${higherUnit}`;
        const pairKey = `${pairGroup}:${lowerPoint}-${higherPoint}`;
        const pointAKey = `${pairGroup}:${lowerPoint}`;
        const pointBKey = `${pairGroup}:${higherPoint}`;
        if (
          !Number.isInteger(unitA)
          || unitA < 1
          || !Number.isInteger(unitB)
          || unitB < 1
          || unitA === unitB
          || !Number.isInteger(pair.pointA)
          || pair.pointA < 1
          || pair.pointA > count
          || !Number.isInteger(pair.pointB)
          || pair.pointB < 1
          || pair.pointB > count
          || seenPairs.has(pairKey)
          || usedUnitPointA.has(pointAKey)
          || usedUnitPointB.has(pointBKey)
        ) {
          throw new Error(`Explicit contacts must use distinct units and unique q points per unit pair in the range 1…${count}.`);
        }
        seenPairs.add(pairKey);
        usedUnitPointA.add(pointAKey);
        usedUnitPointB.add(pointBKey);
      }
    }
    this.assemblyContactPairing = {
      ...pairing,
      pointPairs: pairing.pointPairs?.map((pair) => ({
        unitA: pair.unitA ?? 1,
        pointA: pair.pointA,
        unitB: pair.unitB ?? 2,
        pointB: pair.pointB,
      })),
    };
  }

  isAssemblyBoundaryCrease(creaseId: string): boolean {
    const crease = this.creases.get(creaseId);
    return Boolean(crease?.assemblyBoundary)
      || this.assemblyBoundaryCreaseIds?.includes(creaseId) === true;
  }

  removeVertex(id: string): void {
    this.vertices.delete(id);
    for (const c of Array.from(this.creases.values())) {
      if (c.v1 === id || c.v2 === id) this.removeCrease(c.id);
    }
    for (const f of Array.from(this.faces.values())) {
      if (f.vertexIds.includes(id)) this.faces.delete(f.id);
    }
    for (const a of Array.from(this.actuators.values())) {
      if (a.kind === 'linear' && (a.v1 === id || a.v2 === id)) this.actuators.delete(a.id);
    }
  }

  setCreaseType(id: string, type: CreaseType, foldAngle?: number): void {
    const c = this.creases.get(id);
    if (!c) return;
    c.type = type;
    c.foldAngle = foldAngleForCreaseType(type, foldAngle ?? c.foldAngle);
  }

  setVertexPosition(id: string, x: number, y: number): void {
    const v = this.vertices.get(id);
    if (v) { v.x = x; v.y = y; }
  }

  findVertexAt(x: number, y: number, tol = 1e-3): Vertex | null {
    const tolSq = tol * tol;
    for (const v of this.vertices.values()) {
      const dx = v.x - x;
      const dy = v.y - y;
      if (dx * dx + dy * dy <= tolSq) return v;
    }
    return null;
  }

  findOrAddVertex(x: number, y: number, tol = 1e-3): Vertex {
    return this.findVertexAt(x, y, tol) ?? this.addVertex(x, y);
  }

  findCrease(v1Id: string, v2Id: string): Crease | null {
    const key = undirectedEdgeKey(v1Id, v2Id);
    for (const c of this.creases.values()) {
      if (undirectedEdgeKey(c.v1, c.v2) === key) return c;
    }
    return null;
  }

  addOrMergeCrease(v1Id: string, v2Id: string, type: CreaseType, foldAngle = 0): Crease {
    const existing = this.findCrease(v1Id, v2Id);
    if (existing) {
      const rank = (t: CreaseType) =>
        t === 'mountain' || t === 'valley' ? 3 : t === 'border' ? 2 : 1;
      if (rank(type) > rank(existing.type)) {
        existing.type = type;
        existing.foldAngle = foldAngle;
      }
      return existing;
    }
    return this.addCrease(v1Id, v2Id, type, foldAngle);
  }

  pruneOrphanVertices(): void {
    const used = new Set<string>();
    for (const c of this.creases.values()) { used.add(c.v1); used.add(c.v2); }
    for (const f of this.faces.values()) for (const v of f.vertexIds) used.add(v);
    for (const id of Array.from(this.vertices.keys())) if (!used.has(id)) this.vertices.delete(id);
  }

  clear(): void {
    this.vertices.clear();
    this.creases.clear();
    this.faces.clear();
    this.groups.clear();
    this.actuators.clear();
    this.layers.clear();
    this.closedLoopWelds.clear();
    this.weldAnchorByVertex.clear();
    this.equivParent.clear();
    this.stampShares = [];
    this.assemblyPointCount = undefined;
    this.assemblyPointTemplate = undefined;
    this.assemblyBoundaryCreaseIds = undefined;
    this.assemblyContactPairing = undefined;
    this.nextVertexId = 0;
    this.nextCreaseId = 0;
    this.nextFaceId = 0;
    this.nextGroupId = 0;
    this.nextActuatorId = 0;
    this.nextLayerId = 0;
    this.nextWeldId = 0;
  }

  clearFaces(): void {
    this.faces.clear();
    this.nextFaceId = 0;
  }

  // --- Motion groups ---

  addGroup(name: string, members: string[] = [], color?: string): MotionGroup {
    const gId = `g${this.nextGroupId++}`;
    const c = color ?? GROUP_PALETTE[this.nextGroupId % GROUP_PALETTE.length];
    const ratios = new Map<string, number>();
    for (const cid of members) if (this.creases.has(cid)) ratios.set(cid, 1);
    const g: MotionGroup = { id: gId, name, color: c, masterFraction: 0.5, ratios };
    this.groups.set(gId, g);
    return g;
  }

  removeGroup(id: string): void {
    this.groups.delete(id);
  }

  setGroupMaster(id: string, fraction: number): void {
    const g = this.groups.get(id);
    if (g) g.masterFraction = Math.max(0, Math.min(1, fraction));
  }

  setGroupName(id: string, name: string): void {
    const g = this.groups.get(id);
    if (g) g.name = name;
  }

  setMemberRatio(groupId: string, creaseId: string, ratio: number): void {
    const g = this.groups.get(groupId);
    if (!g) return;
    if (this.creases.has(creaseId)) g.ratios.set(creaseId, ratio);
  }

  addCreasesToGroup(groupId: string, creaseIds: string[], ratio = 1): void {
    const g = this.groups.get(groupId);
    if (!g) return;
    for (const cid of creaseIds) if (this.creases.has(cid)) g.ratios.set(cid, ratio);
  }

  removeCreasesFromGroup(groupId: string, creaseIds: string[]): void {
    const g = this.groups.get(groupId);
    if (!g) return;
    for (const cid of creaseIds) g.ratios.delete(cid);
  }

  /** Returns the FIRST group that owns this crease, or undefined. */
  groupOfCrease(creaseId: string): MotionGroup | undefined {
    for (const g of this.groups.values()) if (g.ratios.has(creaseId)) return g;
    return undefined;
  }

  /**
   * Effective fold angle for a crease. Precedence (highest first):
   *   1. Attached motor — drive `angle ∈ [-π,π]` maps linearly to
   *      `(angle/π) × c.foldAngle` (±180° UI ↔ full design dihedral).
   *   2. Motion group — `c.foldAngle × group.master × ratio`.
   *   3. Default — `c.foldAngle × defaultFraction`.
   */
  effectiveFold(creaseId: string, defaultFraction: number): number {
    const c = this.creases.get(creaseId);
    if (!c) return 0;

    const resch = getReschEffectiveFoldOverride(this, creaseId, defaultFraction);
    if (resch !== null) return resch;

    const a = this.actuatorOnCrease(creaseId);
    if (a && a.kind === 'motor') {
      const drive = a.angle;
      if (Math.abs(c.foldAngle) < 1e-12) return 0;
      return (drive / Math.PI) * c.foldAngle;
    }
    const g = this.groupOfCrease(creaseId);
    if (g) return c.foldAngle * g.masterFraction * (g.ratios.get(creaseId) ?? 1);
    return c.foldAngle * defaultFraction;
  }

  // --- Actuators ---

  /** One motor per crease; replaces any existing motor on that crease. */
  addMotor(creaseId: string, driveAngle = Math.PI / 2): MotorActuator | null {
    if (!this.creases.has(creaseId)) return null;
    for (const a of Array.from(this.actuators.values())) {
      if (a.kind === 'motor' && a.creaseId === creaseId) this.actuators.delete(a.id);
    }
    const aId = `a${this.nextActuatorId++}`;
    const clamped = Math.max(-Math.PI, Math.min(Math.PI, driveAngle));
    const motor: MotorActuator = { id: aId, kind: 'motor', creaseId, angle: clamped };
    this.actuators.set(aId, motor);
    return motor;
  }

  /** Motor on inner Resch crease — auto-binds pleat creases to the same motion group. */
  addMotorWithReschCoupling(creaseId: string, driveAngle = Math.PI / 2): MotorActuator | null {
    const motor = this.addMotor(creaseId, driveAngle);
    if (motor) bindReschPleatsToInnerMotor(this, creaseId);
    return motor;
  }

  /** Linear link between two vertices (pattern coordinates). */
  addLinearActuator(v1Id: string, v2Id: string, initialTargetLength?: number): LinearActuator | null {
    if (!this.vertices.has(v1Id) || !this.vertices.has(v2Id) || v1Id === v2Id) return null;
    const p1 = this.vertices.get(v1Id)!;
    const p2 = this.vertices.get(v2Id)!;
    const flat = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const len = initialTargetLength ?? Math.max(0.02, flat);
    const aId = `a${this.nextActuatorId++}`;
    const lin: LinearActuator = {
      id: aId,
      kind: 'linear',
      v1: v1Id,
      v2: v2Id,
      targetLength: Math.max(0.02, len),
    };
    this.actuators.set(aId, lin);
    return lin;
  }

  removeActuator(id: string): void {
    this.actuators.delete(id);
  }

  removeActuatorOnCrease(creaseId: string): void {
    for (const a of Array.from(this.actuators.values())) {
      if (a.kind === 'motor' && a.creaseId === creaseId) this.actuators.delete(a.id);
    }
  }

  setActuatorAngle(id: string, angle: number): void {
    const a = this.actuators.get(id);
    if (a && a.kind === 'motor') {
      a.angle = Math.max(-Math.PI, Math.min(Math.PI, angle));
    }
  }

  setLinearTargetLength(id: string, length: number): void {
    const a = this.actuators.get(id);
    if (a && a.kind === 'linear') {
      a.targetLength = Math.max(0.02, length);
    }
  }

  actuatorOnCrease(creaseId: string): MotorActuator | undefined {
    for (const a of this.actuators.values()) {
      if (a.kind === 'motor' && a.creaseId === creaseId) return a;
    }
    return undefined;
  }

  clone(): OrigamiModel {
    const m = new OrigamiModel(this.thickness);
    m.nextVertexId = this.nextVertexId;
    m.nextCreaseId = this.nextCreaseId;
    m.nextFaceId = this.nextFaceId;
    m.nextGroupId = this.nextGroupId;
    m.nextActuatorId = this.nextActuatorId;
    m.nextLayerId = this.nextLayerId;
    m.nextWeldId = this.nextWeldId;
    m.nextConstraintId = this.nextConstraintId;
    for (const [id, v] of this.vertices) m.vertices.set(id, { ...v });
    for (const [id, c] of this.creases) m.creases.set(id, { ...c });
    for (const [id, f] of this.faces) {
      m.faces.set(id, {
        id: f.id,
        vertexIds: [...f.vertexIds],
        panelId: f.panelId,
        atomicKind: f.atomicKind,
      });
    }
    for (const [id, g] of this.groups) {
      m.groups.set(id, {
        id: g.id,
        name: g.name,
        color: g.color,
        masterFraction: g.masterFraction,
        ratios: new Map(g.ratios),
      });
    }
    for (const [id, a] of this.actuators) m.actuators.set(id, { ...a });
    for (const [id, L] of this.layers) {
      m.layers.set(id, {
        id: L.id,
        name: L.name,
        locked: L.locked,
        hidden: L.hidden,
        vertexIds: [...L.vertexIds],
        creaseIds: [...L.creaseIds],
        atomicShell: L.atomicShell
          ? { vertexIds: [...L.atomicShell.vertexIds], kind: L.atomicShell.kind }
          : undefined,
      });
    }
    for (const [id, w] of this.closedLoopWelds) {
      m.closedLoopWelds.set(id, { ...w });
    }
    for (const [vid, lid] of this.weldAnchorByVertex) {
      m.weldAnchorByVertex.set(vid, lid);
    }
    for (const [id, c] of this.constraints) {
      m.constraints.set(id, { ...c, refs: [...c.refs] });
    }
    for (const [id, parent] of this.equivParent) m.equivParent.set(id, parent);
    m.stampShares = this.stampShares.map((s) => ({ ...s }));
    m.reschUnitKind = this.reschUnitKind;
    m.assemblyPointCount = this.assemblyPointCount;
    m.analyticRttUnitSource = this.analyticRttUnitSource
      ? {
          ...this.analyticRttUnitSource,
          center: { ...this.analyticRttUnitSource.center },
        }
      : undefined;
    m.assemblyPointTemplate = this.assemblyPointTemplate
      ? {
          ...this.assemblyPointTemplate,
          vertices: this.assemblyPointTemplate.vertices.map((vertex) => [...vertex] as [number, number, number]),
          faces: this.assemblyPointTemplate.faces.map((face) => [...face]),
          facePointOrders: this.assemblyPointTemplate.facePointOrders
            ? this.assemblyPointTemplate.facePointOrders.map((order) => [...order])
            : undefined,
          center: this.assemblyPointTemplate.center
            ? [...this.assemblyPointTemplate.center] as [number, number, number]
            : undefined,
        }
      : undefined;
    m.assemblyBoundaryCreaseIds = this.assemblyBoundaryCreaseIds
      ? [...this.assemblyBoundaryCreaseIds]
      : undefined;
    m.assemblyContactPairing = this.assemblyContactPairing
      ? {
          ...this.assemblyContactPairing,
          pointPairs: this.assemblyContactPairing.pointPairs?.map((pair) => ({ ...pair })),
        }
      : undefined;
    return m;
  }

  /** Replace this instance's contents with a clone of `source` (transaction rollback). */
  restoreFrom(source: OrigamiModel): void {
    const c = source.clone();
    this.thickness = c.thickness;
    this.vertices = c.vertices;
    this.creases = c.creases;
    this.faces = c.faces;
    this.groups = c.groups;
    this.actuators = c.actuators;
    this.layers = c.layers;
    this.closedLoopWelds = c.closedLoopWelds;
    this.constraints = c.constraints;
    this.weldAnchorByVertex = c.weldAnchorByVertex;
    this.equivParent = c.equivParent;
    this.stampShares = c.stampShares;
    this.reschUnitKind = c.reschUnitKind;
    this.assemblyPointCount = c.assemblyPointCount;
    this.analyticRttUnitSource = c.analyticRttUnitSource;
    this.assemblyPointTemplate = c.assemblyPointTemplate;
    this.assemblyBoundaryCreaseIds = c.assemblyBoundaryCreaseIds;
    this.assemblyContactPairing = c.assemblyContactPairing;
    this.nextVertexId = c.nextVertexId;
    this.nextCreaseId = c.nextCreaseId;
    this.nextFaceId = c.nextFaceId;
    this.nextGroupId = c.nextGroupId;
    this.nextActuatorId = c.nextActuatorId;
    this.nextLayerId = c.nextLayerId;
    this.nextWeldId = c.nextWeldId;
    this.nextConstraintId = c.nextConstraintId;
  }

  addConstraint(
    kind: ConstraintKind,
    refs: string[],
    value?: number,
  ): UserConstraint {
    const space: ConstraintSpace = kind.endsWith('3d') ? '3d' : '2d';
    const id = `k${this.nextConstraintId++}`;
    const constraint: UserConstraint = { id, kind, space, refs, value };
    this.constraints.set(id, constraint);
    if (kind === 'coincident2d' && refs.length >= 2) {
      this.linkEquivalent(refs[0], refs[1]);
    }
    return constraint;
  }

  findEquivalent(id: string): string {
    let x = id;
    const seen = new Set<string>();
    while (this.equivParent.has(x) && !seen.has(x)) {
      seen.add(x);
      x = this.equivParent.get(x)!;
    }
    for (const s of seen) this.equivParent.set(s, x);
    return x;
  }

  linkEquivalent(a: string, b: string): void {
    if (!a || !b) return;
    const ra = this.findEquivalent(a);
    const rb = this.findEquivalent(b);
    if (ra !== rb) this.equivParent.set(rb, ra);
  }

  recordStampVertex(
    stampId: string,
    localIndex: number,
    vertexId: string,
    shared: boolean,
  ): void {
    this.stampShares.push({ stampId, localIndex, vertexId, shared });
  }

  equivalencyClasses(): string[][] {
    const buckets = new Map<string, string[]>();
    for (const id of this.vertices.keys()) {
      const root = this.findEquivalent(id);
      const list = buckets.get(root) ?? [];
      list.push(id);
      buckets.set(root, list);
    }
    return [...buckets.values()].filter((c) => c.length > 1);
  }

  removeConstraint(id: string): void {
    this.constraints.delete(id);
  }

  // --- Pattern layers ---

  addLayer(name: string, vertexIds: string[], creaseIds: string[] = []): PatternLayer {
    const id = `L${this.nextLayerId++}`;
    const layer: PatternLayer = {
      id,
      name,
      locked: false,
      hidden: false,
      vertexIds: [...vertexIds],
      creaseIds: [...creaseIds],
    };
    this.layers.set(id, layer);
    for (const vid of vertexIds) {
      const v = this.vertices.get(vid);
      if (v) v.layerId = id;
    }
    for (const cid of creaseIds) {
      const c = this.creases.get(cid);
      if (c) c.layerId = id;
    }
    return layer;
  }

  getLayer(id: string): PatternLayer | undefined {
    return this.layers.get(id);
  }

  layerOfVertex(vertexId: string): string | undefined {
    return this.vertices.get(vertexId)?.layerId;
  }

  isLayerLocked(vertexId: string): boolean {
    const lid = this.layerOfVertex(vertexId);
    if (!lid) return false;
    return this.layers.get(lid)?.locked ?? false;
  }

  isLayerHidden(vertexId: string): boolean {
    const lid = this.layerOfVertex(vertexId);
    if (!lid) return false;
    return this.layers.get(lid)?.hidden ?? false;
  }

  setLayerLocked(layerId: string, locked: boolean): void {
    const L = this.layers.get(layerId);
    if (L) L.locked = locked;
  }

  setLayerHidden(layerId: string, hidden: boolean): void {
    const L = this.layers.get(layerId);
    if (L) L.hidden = hidden;
  }

  // --- Fold-time closure (2D separated, 3D coincident) ---

  addClosedLoopWeld(
    v1Id: string,
    v2Id: string,
    targetFoldFraction: number | null = null,
  ): ClosedLoopWeld | null {
    if (!this.vertices.has(v1Id) || !this.vertices.has(v2Id) || v1Id === v2Id) return null;
    const wId = `w${this.nextWeldId++}`;
    const w: ClosedLoopWeld = {
      id: wId,
      v1: v1Id,
      v2: v2Id,
      targetFoldFraction,
      enabled: true,
    };
    this.closedLoopWelds.set(wId, w);
    return w;
  }

  removeClosedLoopWeld(id: string): void {
    this.closedLoopWelds.delete(id);
  }

  setClosedLoopTargetFold(id: string, fraction: number): void {
    const w = this.closedLoopWelds.get(id);
    if (w) w.targetFoldFraction = fraction;
  }

  registerWeldAnchor(vertexId: string, layerId: string): void {
    this.weldAnchorByVertex.set(vertexId, layerId);
  }

  mergeWeldAnchors(survivorId: string, removedId: string): void {
    if (this.weldAnchorByVertex.has(removedId)) {
      this.weldAnchorByVertex.set(survivorId, this.weldAnchorByVertex.get(removedId)!);
      this.weldAnchorByVertex.delete(removedId);
    }
  }

  weldAnchorVertexIds(): string[] {
    return [...this.weldAnchorByVertex.keys()];
  }

  isWeldAnchor(vertexId: string): boolean {
    return this.weldAnchorByVertex.has(vertexId);
  }
}
