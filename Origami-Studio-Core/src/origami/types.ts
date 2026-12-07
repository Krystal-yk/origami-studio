export type CreaseType = 'mountain' | 'valley' | 'cut' | 'border';

export function foldAngleForCreaseType(type: CreaseType, magnitude: number): number {
  const angle = Math.abs(magnitude);
  if (type === 'mountain') return angle;
  if (type === 'valley') return -angle;
  return 0;
}

export type RimVertexRole = `p${number}` | `q${number}`;
export type RimCreaseRole = `a${number}` | `b${number}` | `m${number}`;
export type AssemblyVec3 = [number, number, number];

export interface PointAssemblyTemplate {
  id: string;
  unitCount: number;
  vertices: AssemblyVec3[];
  /** Outward, cyclically ordered face vertex indices; one face per unit. */
  faces: number[][];
  /** Optional per-face mapping: each face-cycle vertex maps to a zero-based local q-point index. */
  facePointOrders?: number[][];
  /** Spherical center used for solid-angle validation; defaults to vertex centroid. */
  center?: AssemblyVec3;
  /** Defaults to equal 4π/N per face; false allows nonuniform face Ω while requiring total 4π. */
  requireEqualSolidAngle?: boolean;
  /** Pick shared q vertex by numeric id instead of face order. */
  sortContactVertexByIndex?: boolean;
  /** Allows fitting only cyclic q-point subsets; unused boundary points are not shell contacts. */
  allowPartialQPointFit?: boolean;
}

export function isPointAssemblyTemplate(value: unknown): value is PointAssemblyTemplate {
  if (typeof value !== 'object' || value === null) return false;
  const candidate = value as Record<string, unknown>;
  const isVec3 = (vec: unknown): vec is AssemblyVec3 =>
    Array.isArray(vec)
    && vec.length === 3
    && vec.every((coordinate) => typeof coordinate === 'number' && Number.isFinite(coordinate));
  return typeof candidate.id === 'string'
    && Number.isInteger(candidate.unitCount)
    && Array.isArray(candidate.vertices)
    && candidate.vertices.every(isVec3)
    && Array.isArray(candidate.faces)
    && candidate.faces.every((face) =>
      Array.isArray(face) && face.every((index) => Number.isInteger(index)))
    && (candidate.facePointOrders === undefined
      || (Array.isArray(candidate.facePointOrders)
        && candidate.facePointOrders.every((order) =>
          Array.isArray(order) && order.every((index) => Number.isInteger(index)))))
    && (candidate.center === undefined || isVec3(candidate.center))
    && (candidate.requireEqualSolidAngle === undefined
      || typeof candidate.requireEqualSolidAngle === 'boolean')
    && (candidate.sortContactVertexByIndex === undefined
      || typeof candidate.sortContactVertexByIndex === 'boolean')
    && (candidate.allowPartialQPointFit === undefined
      || typeof candidate.allowPartialQPointFit === 'boolean');
}

export interface Vertex {
  id: string;
  x: number;
  y: number;
  /** Pattern layer / module this vertex belongs to (for group move). */
  layerId?: string;
  /** Exterior / interior name on a 3-ray Resch-type unit. */
  rimRole?: RimVertexRole;
}

export interface Crease {
  id: string;
  v1: string;
  v2: string;
  type: CreaseType;
  foldAngle: number;
  /** Single-face paper outline; does not change the mountain/valley assignment. */
  patternBoundary?: boolean;
  /** Explicit multi-unit boundary/contact role, independent of fold assignment. */
  assemblyBoundary?: boolean;
  layerId?: string;
  /** a=short leg, b=hypotenuse, m=interior long-leg (not fitted). */
  rimRole?: RimCreaseRole;
}

export type ContactPairDirection = 'forward' | 'reverse';

export interface AssemblyContactPointPair {
  /** One-based unit index; omitted for the opposed 2U pair (defaults to 1). */
  unitA?: number;
  /** One-based q-point index on the first unit. */
  pointA: number;
  /** One-based unit index; omitted for the opposed 2U pair (defaults to 2). */
  unitB?: number;
  /** One-based q-point index on the second unit. */
  pointB: number;
}

/** Cyclic point correspondence used when two copies of a unit are paired. */
export interface AssemblyContactPairing {
  offset: number;
  direction: ContactPairDirection;
  /** When set, use only these explicit contacts instead of the complete cyclic map. */
  pointPairs?: AssemblyContactPointPair[];
}

export interface Face {
  id: string;
  vertexIds: string[];
  /** Logical panel (layer) — all vertices should share this when possible. */
  panelId?: string;
  /**
   * Atomic shapes (triangle, hex, …) occupy exactly one tagged face per panel.
   * Internal Resch facets omit this or use 'resch-internal'.
   */
  atomicKind?: AtomicFaceKind;
}

export type AtomicFaceKind =
  | 'triangle'
  | 'quad'
  | 'hex'
  | 'pentagon'
  | 'rtt-unit'
  | 'resch-unit'
  | 'resch-internal'
  | 'custom';

/** Supported Resch unit geometries; assembly topology chooses which are used. */
export type ReschUnitKind = 'triangular' | 'pentagonal';

export interface IReschUnit {
  readonly kind: ReschUnitKind;
  readonly sideCount: 3 | 5;
  readonly designedVertexValence: 6 | 5;
  readonly rimRayCount: number;
  readonly implemented: boolean;
  readonly label: string;
  readonly note: string;
}

export type PentagonalRimVertexRole =
  | 'p1' | 'p2' | 'p3' | 'p4' | 'p5'
  | 'q1' | 'q2' | 'q3' | 'q4' | 'q5';

export type PentagonalRimCreaseRole =
  | 'a1' | 'a2' | 'a3' | 'a4' | 'a5'
  | 'b1' | 'b2' | 'b3' | 'b4' | 'b5'
  | 'm1' | 'm2' | 'm3' | 'm4' | 'm5';

export interface TriangularReschUnitSpec extends IReschUnit {
  readonly kind: 'triangular';
  readonly sideCount: 3;
  readonly designedVertexValence: 6;
  readonly implemented: true;
}

export interface PentagonalReschUnitSpec extends IReschUnit {
  readonly kind: 'pentagonal';
  readonly sideCount: 5;
  readonly designedVertexValence: 5;
  readonly implemented: true;
  readonly reservedRimVertices: readonly PentagonalRimVertexRole[];
  readonly reservedRimCreases: readonly PentagonalRimCreaseRole[];
}

export const TriangularReschUnit: TriangularReschUnitSpec = {
  kind: 'triangular',
  sideCount: 3,
  designedVertexValence: 6,
  rimRayCount: 3,
  implemented: true,
  label: 'TriangularReschUnit',
  note: 'Equilateral core + three 30° flaps. 3-regular dual of a planar 6-valent tiling.',
};

export const PentagonalReschUnit: PentagonalReschUnitSpec = {
  kind: 'pentagonal',
  sideCount: 5,
  designedVertexValence: 5,
  rimRayCount: 5,
  implemented: true,
  label: 'PentagonalReschUnit',
  note: '5-edge genus unit for 5-valent spherical vertices. Independent flap vector θ_penta ∈ R^5.',
  reservedRimVertices: ['p1', 'p2', 'p3', 'p4', 'p5', 'q1', 'q2', 'q3', 'q4', 'q5'],
  reservedRimCreases: [
    'a1', 'a2', 'a3', 'a4', 'a5',
    'b1', 'b2', 'b3', 'b4', 'b5',
    'm1', 'm2', 'm3', 'm4', 'm5',
  ],
};

export function reschUnitByKind(kind: ReschUnitKind): IReschUnit {
  return kind === 'pentagonal' ? PentagonalReschUnit : TriangularReschUnit;
}

/** Mixed triangle + pentagon assembly needed for a closed Resch sphere. */
export interface HeterogeneousReschAssembly {
  units: IReschUnit[];
  triangularCount: number;
  pentagonalCount: number;
}

export function isHomogeneousTriangularUnits(units: readonly IReschUnit[]): boolean {
  return units.length > 0 && units.every((u) => u.kind === 'triangular');
}

export type TopologyNodeRole = 'face' | 'vertex';

export interface VertexFaceBond {
  face: number;
  faceCorner: 0 | 1 | 2;
  faceSlot: 'q1' | 'q2' | 'q3';
  faceA: 'a1' | 'a2' | 'a3';
  faceB: 'b1' | 'b2' | 'b3';
  vertex: number;
  vertexRay: 0 | 1 | 2 | 3 | 4;
  vertexSlot: 'q1' | 'q2' | 'q3' | 'q4' | 'q5';
  vertexA: 'a1' | 'a2' | 'a3' | 'a4' | 'a5';
  vertexB: 'b1' | 'b2' | 'b3' | 'b4' | 'b5';
}

export interface AllocatedReschUnit {
  index: number;
  kind: ReschUnitKind;
  role: TopologyNodeRole;
  valence: number;
  incident: number[];
}

export interface TopologyAllocation {
  polyhedron: string;
  chi: number;
  faceCount: number;
  vertexCount: number;
  edgeCount: number;
  faceSideCount: 3 | 4 | 5;
  vertexValence: number;
  units: AllocatedReschUnit[];
  triangularCount: number;
  pentagonalCount: number;
  fiveValentVertexCount: number;
  injectedPentagons: boolean;
  vertexFaceBonds: VertexFaceBond[];
  /** Mixed 20U drops every triangle–triangle adjacency. */
  triangleTriangleAdjacencies: number;
  note: string;
}

export const TOPOLOGICAL_INTERFERENCE_CODE = 'EULER_CHI2_MISMATCH';

export interface TopologicalInterference {
  blocked: boolean;
  code: typeof TOPOLOGICAL_INTERFERENCE_CODE | 'none';
  title: string;
  detail: string;
  requiredUnit: string;
  unitKind: ReschUnitKind | 'none';
}

export const NO_TOPOLOGICAL_INTERFERENCE: TopologicalInterference = {
  blocked: false,
  code: 'none',
  title: '',
  detail: '',
  requiredUnit: '',
  unitKind: 'none',
};

/** Unit kind and count alone do not define an assembly topology or prove interference. */
export function diagnoseHomogeneousIcosahedronInterference(
  unit: IReschUnit,
  unitCount: number,
  homogeneousTriangular: boolean,
): TopologicalInterference {
  void unit;
  void unitCount;
  void homogeneousTriangular;
  return NO_TOPOLOGICAL_INTERFERENCE;
}

export function closureBannerLabel(
  evidence: 'none' | 'solid-angle-only' | 'residuals-pass' | 'closed' | undefined,
  interference?: Pick<TopologicalInterference, 'blocked'> | null,
): string {
  if (interference?.blocked) return 'TOPOLOGICAL INTERFERENCE';
  if (evidence === 'closed') return 'CLOSED';
  if (evidence === 'residuals-pass') return 'RESIDUALS PASS';
  if (evidence === 'solid-angle-only') return 'Ω ONLY';
  return 'UNVERIFIED';
}

export const ANALYTIC_METRIC_LABEL = 'Metric match only · assembly not verified';

export type CadReadiness = 'none' | 'theoretically-verified' | 'ready-for-cad';

/** CAD/metric flag. Independent of kinematic CLOSED. */
export function cadReadinessLabel(readiness?: CadReadiness | null): string | null {
  if (readiness === 'ready-for-cad') return 'CAD assembly-ready';
  if (readiness === 'theoretically-verified') return ANALYTIC_METRIC_LABEL;
  return null;
}

export type ConstraintSpace = '2d' | '3d';

export type ConstraintKind =
  | 'distance2d'
  | 'equalLength2d'
  | 'angle2d'
  | 'parallel2d'
  | 'coincident2d'
  | 'dihedral3d'
  | 'length3d'
  | 'weld3d';

/** A user-authored constraint that becomes a live entity on the model. */
export interface UserConstraint {
  id: string;
  kind: ConstraintKind;
  space: ConstraintSpace;
  /** Vertex or crease ids, in the order the kind expects. */
  refs: string[];
  value?: number;
}

/**
 * A motion group binds several creases so they fold in coordinated motion.
 * Effective fold angle of a member crease c =
 *   c.foldAngle × group.masterFraction × group.ratios.get(c.id)
 *
 * `ratio` defaults to 1; negative values invert direction. This is the
 * minimum-viable Master/Slave coupling — the rigid-foldability solver will
 * later refine ratios automatically for constrained patterns.
 */
export interface MotionGroup {
  id: string;
  name: string;
  color: string;
  masterFraction: number;
  /** creaseId → coupling ratio. */
  ratios: Map<string, number>;
}

export type Tool =
  | 'select'
  | 'segment'
  | 'triangle-eq'
  | 'triangle-iso'
  | 'triangle-right'
  | 'triangle-free'
  | 'rectangle'
  | 'square'
  | 'parallelogram'
  | 'rhombus'
  | 'polygon'
  | 'circle'
  | 'sector'
  | 'annulus'
  | 'motor'
  | 'linear'
  | 'delete';

/**
 * Rotary motor: `angle` is a drive command in [-π, π] (UI ±180°). Effective
 * dihedral = (angle / π) × crease.foldAngle — linear in design amplitude.
 */
export interface MotorActuator {
  id: string;
  kind: 'motor';
  creaseId: string;
  angle: number;
}

/**
 * Linear actuator between two pattern vertices. `targetLength` is the
 * desired Euclidean distance in 3D after folding; the studio may invert
 * this into global foldFraction (single-DOF solve).
 */
export interface LinearActuator {
  id: string;
  kind: 'linear';
  v1: string;
  v2: string;
  targetLength: number;
}

export type Actuator = MotorActuator | LinearActuator;

/** 2D net keeps vertices separate; 3D fold forces coincidence at target fold %. */
export interface ClosedLoopWeld {
  id: string;
  v1: string;
  v2: string;
  targetFoldFraction: number | null;
  enabled: boolean;
}

/** Movable / lockable pattern module (Resch unit, twist module, custom preset, …). */
export interface PatternLayer {
  id: string;
  name: string;
  locked: boolean;
  hidden: boolean;
  vertexIds: string[];
  creaseIds: string[];
  /** When set, `rebuildFaces` tags exactly one detected face as this atomic panel. */
  atomicShell?: { vertexIds: string[]; kind: AtomicFaceKind };
}

/**
 * A multi-selection. Single-element arrays drive the per-item inspectors;
 * multi-element arrays unlock bulk operations.
 */
export interface Selection {
  creases: string[];
  vertices: string[];
  actuators: string[];
}

export const EMPTY_SELECTION: Selection = { creases: [], vertices: [], actuators: [] };

export function isSelectionEmpty(s: Selection): boolean {
  return (
    s.creases.length === 0 &&
    s.vertices.length === 0 &&
    (s.actuators?.length ?? 0) === 0
  );
}

export function selectionHas(
  s: Selection,
  kind: 'crease' | 'vertex' | 'actuator',
  id: string,
): boolean {
  if (kind === 'crease') return s.creases.includes(id);
  if (kind === 'vertex') return s.vertices.includes(id);
  return (s.actuators ?? []).includes(id);
}

/** Parametric dimensions for standard triangles (mm, math y-up). */
export interface TriangleToolParams {
  equilateralSide: number;
  isoscelesLeg: number;
  rightLegA: number;
  rightLegB: number;
}

export const DEFAULT_TRIANGLE_PARAMS: TriangleToolParams = {
  equilateralSide: 10,
  isoscelesLeg: 10,
  rightLegA: 10,
  rightLegB: 10 * Math.sqrt(3),
};

export interface ToolSettings {
  creaseType: CreaseType;
  polygonSides: number;
  snapToVertex: boolean;
  snapToEdge: boolean;
  snapToIntersection: boolean;
  snapToGrid: boolean;
  snapPerpendicular: boolean;
  snapParallel: boolean;
  snapAngle: boolean;
  /** Interactive snap radius in CSS pixels. */
  snapRadiusPx: number;
  /** Grid pitch in model units; used only when snapToGrid is on. */
  gridStep: number;
  /** snap-direction angle increment, in degrees (e.g. 15) */
  angleIncrement: number;
  defaultFoldAngle: number;
  triangleParams: TriangleToolParams;
  /** One-click parametric placement at canvas click (standard triangles). */
  triangleParametricPlace: boolean;
  /** Smart templates: axis-locked drawing (right = 90°, eq/iso = horizontal base). */
  triangleSmartTemplate: boolean;
  /** Show edge lengths (mm) and interior angles (°) on the 2D canvas. */
  showDimensionLabels: boolean;
}
