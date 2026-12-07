/**
 * High-level topologies for Resch-type spherical assemblies. In this stage we
 * do not attempt to reconstruct the full half-edge mesh; the closure solver
 * only needs the target solid angle per minimum unit.
 */

export type ReschUnitCount = 2 | 6 | 8 | 12 | 20;

export interface TopologyPreset {
  readonly id: ReschUnitCount;
  readonly label: string;
  /** Number of identical units tiling the closed shell. */
  readonly unitCount: ReschUnitCount;
  /** Target solid angle per unit, Ω_target = 4π / N. */
  readonly omegaTarget: number;
}

const TAU = Math.PI * 2;

const PRESETS: Record<ReschUnitCount, TopologyPreset> = {
  2: {
    id: 2,
    label: '2-unit (opposed triangular pair)',
    unitCount: 2,
    omegaTarget: (4 * Math.PI) / 2,
  },
  6: {
    id: 6,
    label: '6-unit (spherical triangulation)',
    unitCount: 6,
    omegaTarget: (4 * Math.PI) / 6,
  },
  8: {
    id: 8,
    label: '8-unit (octahedral faces)',
    unitCount: 8,
    omegaTarget: (4 * Math.PI) / 8,
  },
  12: {
    id: 12,
    label: '12-unit (spherical triangulation)',
    unitCount: 12,
    omegaTarget: (4 * Math.PI) / 12,
  },
  20: {
    id: 20,
    label: '20-unit (icosahedral)',
    unitCount: 20,
    omegaTarget: (4 * Math.PI) / 20,
  },
};

export const DEFAULT_TOPOLOGY: ReschUnitCount = 20;

export interface EulerShellInfo {
  polyhedron: string;
  faces: number;
  vertices: number;
  edges: number;
  chi: number;
  neighborsPerUnit: number;
  /** Extra pentagon/triangle tiles on the unit itself. */
  extraTilesOnUnit: boolean;
  note: string;
}

/**
 * Euler χ = V − E + F = 2 for a spherical shell.
 * 20 triangular units → icosahedron: the 12 five-valent vertices ARE the
 * Euler defect (dual of 12 pentagons). Do not glue extra pentagons onto
 * each triangular Resch unit. Extra pentagons belong to *hexagonal* tilings
 * (12 pentagons + hexagons), which cannot be a 20-unit shell.
 */
export function eulerShellInfo(unitCount: ReschUnitCount): EulerShellInfo {
  if (unitCount === 2) {
    return {
      polyhedron: 'opposed triangular pair',
      faces: 2,
      vertices: 0,
      edges: 0,
      chi: 0,
      neighborsPerUnit: 1,
      extraTilesOnUnit: false,
      note: '2U 是特殊相向配对：所有有序 q 点按反向循环对应吸附，两个 unit 的面/折叠朝向相反。四 q 五面单元使用镜翻变换反转内部 Mountain/Valley 感；三 q Resch 单元使用奇置换正旋转种子。它不是球面壳，不应用正多面体面数或 4π/N 立体角闭合规则。',
    };
  }
  if (unitCount === 6) {
    return {
      polyhedron: 'triangular bipyramid',
      faces: 6,
      vertices: 5,
      edges: 9,
      chi: 2,
      neighborsPerUnit: 3,
      extraTilesOnUnit: false,
      note: '6 个等边三角单元拟合三角双锥面；这是等边三角面球壳，不是正多面体。共享 q 边按点对应约束；拓扑闭合不等于网格水密焊接。',
    };
  }
  if (unitCount === 8) {
    return {
      polyhedron: 'octahedron',
      faces: 8,
      vertices: 6,
      edges: 12,
      chi: 2,
      neighborsPerUnit: 3,
      extraTilesOnUnit: false,
      note: '内置三角单元预览将 8 个单元映射到八面体面并对齐共享 q 边；模板拓扑闭合不等于网格已水密焊接，碰撞仅按当前姿态筛查。',
    };
  }
  if (unitCount === 12) {
    return {
      polyhedron: 'snub disphenoid',
      faces: 12,
      vertices: 8,
      edges: 18,
      chi: 2,
      neighborsPerUnit: 3,
      extraTilesOnUnit: false,
      note: '12 个等边三角单元拟合 snub disphenoid 面；它不是正多面体，且各面立体角不相等。共享 q 边按点对应约束；拓扑闭合不等于网格水密焊接。',
    };
  }
  return {
    polyhedron: 'icosahedron',
    faces: 20,
    vertices: 12,
    edges: 30,
    chi: 2,
    neighborsPerUnit: 3,
    extraTilesOnUnit: false,
    note: '内置三角单元预览将 20 个单元映射到二十面体面并对齐共享 q 边；模板拓扑闭合不等于网格已水密焊接，碰撞仅按当前姿态筛查。',
  };
}

export function getTopologyPreset(id: ReschUnitCount): TopologyPreset {
  const p = PRESETS[id];
  if (!p) throw new Error(`Unknown Resch unit count: ${id}`);
  return p;
}

export function listTopologyPresets(): TopologyPreset[] {
  return Object.values(PRESETS);
}

/**
 * Analytic closure angle of a symmetric spherical cap which tiles the sphere
 * with N identical patches. This is a reference for testing the numeric
 * closure solver, not the main engine: we approximate the Resch minimum unit
 * as a rotationally symmetric cone of half-angle α(θ) = |θ| / 2.
 *
 *  Spherical cap Ω(α) = 2π · (1 − cos α)
 *  Require           N · Ω(α) = 4π
 *  ⇒ Ω(α) = 4π / N
 *  ⇒ 1 − cos α = 2 / N
 *  ⇒ cos α = 1 − 2 / N
 *  ⇒ α = arccos(1 − 2 / N)
 *  ⇒ θ_closure = 2α
 */
export function analyticCapClosureAngle(unitCount: ReschUnitCount): number {
  const N = unitCount;
  const cosAlpha = 1 - 2 / N;
  const alpha = Math.acos(cosAlpha);
  return 2 * alpha;
}

/** Spherical cap solid angle Ω(θ) with half-angle α = |θ| / 2, clamped to [0, 4π]. */
export function sphericalCapOmega(theta: number): number {
  const alpha = Math.min(Math.max(Math.abs(theta) / 2, 0), Math.PI);
  const omega = TAU * (1 - Math.cos(alpha));
  return Math.min(Math.max(omega, 0), 4 * Math.PI);
}
