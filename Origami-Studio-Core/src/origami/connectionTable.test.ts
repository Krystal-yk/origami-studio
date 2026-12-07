import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { makeDiagnosticRttModel } from './geometryDiagnostics';
import { rebuildFaces } from './facetDetection';
import { foldTo3D } from './foldTo3D';
import { detectInterUnitZeroThicknessCollisions } from './interference';
import { addSegment, addSquare } from './shapes';
import { cross, det3, dot, normalise, sub } from './se3';
import {
  buildRuleBasedConnectionTable,
  dodecahedronPointTemplate,
  extractAssemblyQPointIds,
  fitPointAssemblyTemplate,
  inferPointAssemblyTemplate,
  inspectAssemblyBoundary,
  inspectConnectionGraph,
  sixUnitFourQCubeContactPairs,
  snapshotGreedyConnectionTable,
  sphericalPointAssembly,
} from './connectionTable';
import {
  isUsableAssemblyPreview,
  measureAssemblyPoseContinuity,
  solveRigidAssembly,
} from './rigidAssemblySolver';
import { traceRigidFoldPath } from './rigidFoldPathSolver';

function makePentagonalPointUnit() {
  const model = new OrigamiModel();
  model.reschUnitKind = 'pentagonal';
  for (let index = 0; index < 5; index++) {
    const angle = (2 * Math.PI * index) / 5;
    const vertex = model.addVertex(Math.cos(angle), Math.sin(angle));
    vertex.rimRole = `q${index + 1}`;
  }
  return model;
}

function makeQuadrilateralPointUnit() {
  const model = new OrigamiModel();
  model.assemblyPointCount = 4;
  const qIds: string[] = [];
  for (let index = 0; index < 4; index++) {
    const angle = (2 * Math.PI * index) / 4;
    const vertex = model.addVertex(Math.cos(angle), Math.sin(angle));
    vertex.rimRole = `q${index + 1}`;
    qIds.push(vertex.id);
  }
  model.addFace(qIds);
  return model;
}

function makeSquareFourRightTriangleUnit(hingeAngle: number) {
  const model = new OrigamiModel();
  model.assemblyPointCount = 4;
  const qPoints = [
    [-0.5, -0.5],
    [0, -1],
    [0.5, -0.5],
    [1, 0],
    [0.5, 0.5],
    [0, 1],
    [-0.5, 0.5],
    [-1, 0],
  ] as const;
  const perimeterVertexIds = qPoints.map(([x, y]) => model.addVertex(x, y).id);
  const qPointIds = perimeterVertexIds.filter((_, index) => index % 2 === 1);
  qPointIds.forEach((vertexId, index) => {
    model.getVertex(vertexId)!.rimRole = `q${index + 1}`;
  });
  const qIds = perimeterVertexIds;
  const boundaryCreases = qIds.map((vertexId, index) =>
    model.addCrease(
      vertexId,
      qIds[(index + 1) % qIds.length]!,
      index % 2 === 0 ? 'mountain' : 'valley',
      hingeAngle,
    ));
  for (let index = 0; index < 4; index++) {
    model.addCrease(
      qIds[index * 2]!,
      qIds[(index * 2 + 2) % qIds.length]!,
      index % 2 === 0 ? 'mountain' : 'valley',
      hingeAngle,
    );
  }
  model.setAssemblyBoundaryCreases(boundaryCreases.map((crease) => crease.id));
  rebuildFaces(model);
  return model;
}

function makeHandDrawnSquareFourTriangleUnit(foldType: 'mountain' | 'valley') {
  const model = new OrigamiModel();
  model.assemblyPointCount = 4;
  const bl = model.addVertex(-3, -3);
  const br = model.addVertex(3, -3);
  const tr = model.addVertex(3, 3);
  const tl = model.addVertex(-3, 3);
  const north = model.addVertex(0, 6);
  const east = model.addVertex(6, 0);
  const south = model.addVertex(0, -6);
  const west = model.addVertex(-6, 0);
  for (const [vertex, role] of [[north, 'q1'], [east, 'q2'], [south, 'q3'], [west, 'q4']] as const) {
    vertex.rimRole = role;
  }

  const foldAngle = foldType === 'mountain' ? Math.PI / 2 : -Math.PI / 2;
  for (const [v1, v2] of [
    [bl, br], [br, tr], [tr, tl], [tl, bl],
  ] as const) {
    model.addCrease(v1.id, v2.id, foldType, foldAngle);
  }
  const boundary = [
    [tl, north], [north, tr],
    [tr, east], [east, br],
    [br, south], [south, bl],
    [bl, west], [west, tl],
  ] as const;
  const boundaryCreases = boundary.map(([v1, v2]) =>
    model.addCrease(v1.id, v2.id, 'border', 0));
  model.setAssemblyBoundaryCreases(boundaryCreases.map((crease) => crease.id));
  rebuildFaces(model);
  return model;
}

function makeEightPointUnit(qPoints: readonly [number, number][]) {
  const model = new OrigamiModel();
  model.assemblyPointCount = qPoints.length;
  const qIds = qPoints.map(([x, y], index) => {
    const vertex = model.addVertex(x, y);
    vertex.rimRole = `q${index + 1}`;
    return vertex.id;
  });
  const boundaryCreases = qIds.map((vertexId, index) =>
    model.addCrease(vertexId, qIds[(index + 1) % qIds.length]!, 'border', 0));
  model.setAssemblyBoundaryCreases(boundaryCreases.map((crease) => crease.id));
  rebuildFaces(model);
  return model;
}

const cubeFaceTemplate = {
  id: 'cube-quadrilateral-faces',
  unitCount: 6,
  vertices: [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
  ] as [number, number, number][],
  faces: [
    [0, 3, 2, 1], [4, 5, 6, 7],
    [0, 1, 5, 4], [1, 2, 6, 5],
    [2, 3, 7, 6], [3, 0, 4, 7],
  ],
};

describe('connection table snapshot', () => {
  it('recognizes one simple closed assembly boundary loop', () => {
    const model = new OrigamiModel();
    const vertices = [
      model.addVertex(0, 0),
      model.addVertex(1, 0),
      model.addVertex(1, 1),
      model.addVertex(0, 1),
    ];
    const edges = vertices.map((vertex, index) =>
      model.addCrease(vertex.id, vertices[(index + 1) % vertices.length]!.id, 'border', 0).id);

    expect(inspectAssemblyBoundary(model, edges)).toMatchObject({
      valid: true,
      vertexIds: vertices.map((vertex) => vertex.id),
      creaseIds: edges,
      edgeLengths: [1, 1, 1, 1],
      turningAnglesRad: [Math.PI / 2, Math.PI / 2, Math.PI / 2, Math.PI / 2],
    });
    expect(inspectAssemblyBoundary(model, [...edges].reverse())).toMatchObject({
      valid: true,
      vertexIds: vertices.map((vertex) => vertex.id),
      creaseIds: edges,
    });
    expect(inspectAssemblyBoundary(model, edges.slice(0, 3)).valid).toBe(false);
  });

  it('rejects multiple closed boundary loops', () => {
    const model = new OrigamiModel();
    const loopEdges = [0, 3].flatMap((x) => {
      const vertices = [
        model.addVertex(x, 0),
        model.addVertex(x + 1, 0),
        model.addVertex(x + 0.5, 1),
      ];
      return vertices.map((vertex, index) =>
        model.addCrease(vertex.id, vertices[(index + 1) % vertices.length]!.id, 'border', 0).id);
    });

    expect(inspectAssemblyBoundary(model, loopEdges)).toMatchObject({
      valid: false,
      message: 'Selected boundary edges form multiple disconnected loops.',
    });
  });

  it('registers all three q points across the 2U opposed-face pair', () => {
    const { model } = makeDiagnosticRttModel(20);
    const a = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const b = snapshotGreedyConnectionTable(model, 2, 0, 0);
    expect(a.connections).toEqual(b.connections);
    expect(a.verification).toBe('verified');
    expect(a.unit1Mirrored).toBe(false);
    expect(a.unit1Flipped).toBe(false);
    expect(a.chirality?.permutation).toEqual([0, 2, 1]);
    expect(a.connections).toHaveLength(3);
    expect(a.connections.every((c) => c.kind === 'vertex-q' && c.source === 'authored')).toBe(true);
    expect(a.connections.map((c) => `${c.slotA}-${c.slotB}`)).toEqual([
      'q1-q1',
      'q2-q3',
      'q3-q2',
    ]);
    expect(a.dualConstraints).toBeUndefined();
  });

  it('uses an authored cyclic offset for opposed 2U contact pairing', () => {
    const model = makePentagonalPointUnit();
    model.assemblyContactPairing = { offset: 1, direction: 'reverse' };
    const table = snapshotGreedyConnectionTable(model, 2);

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.unit1Mirrored).toBe(true);
    expect(table.unit1Flipped).toBe(true);
    expect(det3(table.seedPoses![1]!.rotation)).toBeCloseTo(-1, 8);
    expect(table.connections.map((connection) => `${connection.slotA}-${connection.slotB}`)).toEqual([
      'q1-q2', 'q2-q1', 'q3-q5', 'q4-q4', 'q5-q3',
    ]);
  });

  it('fits a pre-generated Resch unit as an opposed 2U pair', () => {
    const { model } = makeDiagnosticRttModel(20);
    const qPointIds = extractAssemblyQPointIds(model)!;
    const table = buildRuleBasedConnectionTable(model, 2, Math.PI / 2);
    const solved = solveRigidAssembly({
      model,
      unitCount: 2,
      omegaT: Math.PI / 2,
      table,
    });

    expect(qPointIds).toHaveLength(3);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(solved.table.connections).toHaveLength(qPointIds.length);
    expect(solved.diagnostics.rigidConstraintsSatisfied).toBe(true);
    expect(solved.diagnostics.maxEndpointError).toBeLessThan(1e-8);
    expect(solved.diagnostics.solver.residualNorm).toBeLessThan(1e-8);
  });

  it('rejects forward cyclic correspondence for an opposed 2U pair', () => {
    const model = makePentagonalPointUnit();
    model.assemblyContactPairing = { offset: 0, direction: 'forward' };
    const table = snapshotGreedyConnectionTable(model, 2);

    expect(table.verification).toBe('unverified');
    expect(table.verificationNote).toContain('requires a reverse cyclic correspondence');
  });

  it('does not drift when the drive pose changes after snapshot', () => {
    const { model } = makeDiagnosticRttModel(20);
    const frozen = snapshotGreedyConnectionTable(model, 2, 0, 0);
    const later = snapshotGreedyConnectionTable(model, 2, (2 * Math.PI) / 3, 1);
    expect(frozen.connections.map((c) => `${c.unitA}.${c.slotA}-${c.unitB}.${c.slotB}`)).toEqual(
      ['0.q1-1.q1', '0.q2-1.q3', '0.q3-1.q2'],
    );
    expect(frozen.connections.map((c) => c.id)).not.toEqual([]);
    expect(later.connections.map((c) => `${c.slotA}-${c.slotB}`)).toEqual(
      frozen.connections.map((c) => `${c.slotA}-${c.slotB}`),
    );
  });

  it('records 20U greedy graph structure without claiming paper topology', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = snapshotGreedyConnectionTable(model, 20, 0, 0);
    expect(table.verification).toBe('unverified');
    expect(table.connections.every((c) => c.restHingeRad === undefined)).toBe(true);
    const g = inspectConnectionGraph(table);
    expect(g.nodeCount).toBe(20);
    expect(g.edgeCount).toBe(30);
    expect(g.connected).toBe(true);
    expect(g.selfLoops).toBe(0);
    expect(g.minDegree).toBe(3);
    expect(g.maxDegree).toBe(3);
    expect(table.connections.every((c) => c.kind === 'edge-a' || c.kind === 'edge-b')).toBe(true);
  });

  it('represents both q-edge endpoints for every 20U face adjacency', () => {
    const { model } = makeDiagnosticRttModel(20);
    const table = buildRuleBasedConnectionTable(model, 20, 0);
    const graph = inspectConnectionGraph(table);
    for (const connection of table.connections) {
      expect(connection.kind).toBe('vertex-q');
      expect(connection.slotA).toMatch(/^q[1-3]$/);
      expect(connection.slotB).toMatch(/^q[1-3]$/);
      expect(connection.sharedQEdge).toBeDefined();
    }
    expect(table.connections).toHaveLength(30);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.templateFaceSolidAngles).toHaveLength(20);
    expect(table.templateSolidAngleTotal).toBeCloseTo(4 * Math.PI, 10);
    expect(graph.edgeCount).toBe(30);
    expect(graph.degrees).toEqual(Array(20).fill(3));
    expect(table.verificationNote).toContain('max face-fit residual');
  });

  it('tracks template vertex-only coincidences separately from solver edge constraints', () => {
    const { model } = makeDiagnosticRttModel(20);
    const cases = [
      [6, 6],
      [8, 12],
      [12, 28],
      [20, 60],
    ] as const;
    for (const [unitCount, expectedVertexContacts] of cases) {
      const table = buildRuleBasedConnectionTable(model, unitCount, 0);
      expect(table.verification, table.verificationNote).toBe('verified');
      expect(table.templateVertexContacts).toHaveLength(expectedVertexContacts);
      expect(table.templateVertexContacts!.every((contact) =>
        contact.kind === 'vertex-q'
        && contact.sharedQEdge === undefined,
      )).toBe(true);
      expect(new Set(table.templateVertexContacts!.map((contact) => contact.id)).size)
        .toBe(expectedVertexContacts);
    }
  });

  it('reports each face solid angle for the built-in 12U template', () => {
    const { model } = makeDiagnosticRttModel();
    const table = buildRuleBasedConnectionTable(model, 12, 0);

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.templateFaceSolidAngles).toHaveLength(12);
    expect(table.templateSolidAngleTotal).toBeCloseTo(4 * Math.PI, 10);
    expect(Math.max(...table.templateFaceSolidAngles!) - Math.min(...table.templateFaceSolidAngles!))
      .toBeGreaterThan(1e-8);
  });

  it('uses one automatic template registry for triangular units from 6U through 20U', () => {
    const qPoints = [
      [1, 0, 0],
      [-0.5, Math.sqrt(3) / 2, 0],
      [-0.5, -Math.sqrt(3) / 2, 0],
    ] as const;
    const cases = [
      [6, '6u-triangular-faces'],
      [8, '8u-triangular-faces'],
      [12, 'snub-disphenoid-triangular-faces'],
      [20, 'icosahedron-triangular-faces'],
    ] as const;

    for (const [unitCount, expectedTemplateId] of cases) {
      const template = inferPointAssemblyTemplate(unitCount, 3);
      const assembly = sphericalPointAssembly(qPoints, unitCount);

      expect(template?.id).toBe(expectedTemplateId);
      expect(assembly?.templateId).toBe(expectedTemplateId);
      expect(assembly?.poses).toHaveLength(unitCount);
      expect(assembly?.maxFaceFitResidual).toBeLessThan(1e-8);
      expect(assembly?.totalSolidAngle).toBeCloseTo(4 * Math.PI, 8);
    }
  });

  it('lets the built-in Resch face template override a stale point-contact graph', () => {
    const { model } = makeDiagnosticRttModel(20);
    model.setAssemblyContactPairing({ offset: 0, direction: 'reverse', pointPairs: [] });
    const template = inferPointAssemblyTemplate(20, 3)!;
    const table = buildRuleBasedConnectionTable(model, 20, 0, template);

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.pointTemplate).toEqual(template);
    expect(table.pointContactSeed).toBeUndefined();
    expect(table.connections).toHaveLength(30);
    expect(table.templateSolidAngleTotal).toBeCloseTo(4 * Math.PI, 10);
  });

  it('matches partial q-point rims for all built-in triangular unit counts', () => {
    const qPoints = [
      [1, 0, 0],
      [-0.5, Math.sqrt(3) / 2, 0],
      [-0.5, -Math.sqrt(3) / 2, 0],
      [2, 0, 0],
      [2.5, 0.866, 0],
      [3, 0, 0],
      [2.5, -0.866, 0],
      [2, -1.5, 0],
    ] as const;

    for (const unitCount of [6, 8, 12, 20] as const) {
      const assembly = sphericalPointAssembly(qPoints, unitCount);
      const template = inferPointAssemblyTemplate(unitCount, qPoints.length);

      expect(template?.allowPartialQPointFit).toBe(true);
      expect(assembly?.usesPartialQPoints).toBe(true);
      expect(assembly?.matchedQPointCountByUnit).toEqual(Array(unitCount).fill(3));
      expect(assembly?.maxFaceFitResidual).toBeLessThan(1e-8);
      expect(assembly?.connections).toHaveLength(
        template!.faces.reduce((sum, face) => sum + face.length, 0) / 2,
      );
      expect(assembly?.connections.every((connection) =>
        Number(connection.slotA.slice(1)) <= 3 && Number(connection.slotB.slice(1)) <= 3,
      )).toBe(true);
    }
  });

  it('rejects unit geometries that the triangular q-point adapter cannot represent', () => {
    const { model } = makeDiagnosticRttModel(20);
    model.reschUnitKind = 'pentagonal';

    const snapshot = snapshotGreedyConnectionTable(model, 20, 0, 0);
    const ruleBased = buildRuleBasedConnectionTable(model, 20, 0);

    for (const table of [snapshot, ruleBased]) {
      expect(table.verification).toBe('unverified');
      expect(table.connections).toEqual([]);
      expect(table.verificationNote).toContain('declares 5 rim points');
      expect(table.verificationNote).toContain('provides 3');
    }
  });

  it('fits a five-point unit to an exact pentagonal face template', () => {
    const pentagon = Array.from({ length: 5 }, (_, index) => {
      const angle = (2 * Math.PI * index) / 5;
      return [Math.cos(angle), Math.sin(angle), 0] as [number, number, number];
    });
    const assembly = fitPointAssemblyTemplate(pentagon, dodecahedronPointTemplate());

    expect(assembly.templateId).toBe('dodecahedron-pentagonal-faces');
    expect(assembly.poses).toHaveLength(12);
    expect(assembly.connections).toHaveLength(30);
    expect(assembly.maxFaceFitResidual).toBeLessThan(1e-10);
    expect(assembly.connections.every((connection) =>
      /^q[1-5]$/.test(connection.slotA) && /^q[1-5]$/.test(connection.slotB))).toBe(true);
  });

  it('uses all ordered q points for 2U mirror-flip pairing', () => {
    const model = makePentagonalPointUnit();
    const table = snapshotGreedyConnectionTable(model, 2);

    expect(table.verification).toBe('verified');
    expect(table.connections).toHaveLength(5);
    expect(table.connections.map((connection) => `${connection.slotA}-${connection.slotB}`)).toEqual([
      'q1-q1', 'q2-q5', 'q3-q4', 'q4-q3', 'q5-q2',
    ]);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: 0, table });
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly).toMatchObject({
      contactCount: 5,
      pointContactsClosed: true,
      rigidBodyDof: 6,
      mobilityDof: 0,
    });
    expect(solved.poses).toHaveLength(2);
  });

  it('fits a four-q 2U pair without requiring a central quadrilateral face', () => {
    const model = makeQuadrilateralPointUnit();
    const table = buildRuleBasedConnectionTable(model, 2, 0);

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections).toHaveLength(4);
    expect(table.twoUnitCenterPanelsParallel).toBeUndefined();
  });

  it('creates an exact flat 2U point seed for a square with four right-isosceles triangles', () => {
    const model = makeSquareFourRightTriangleUnit(0);

    const table = buildRuleBasedConnectionTable(model, 2, 0);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: 0, table });

    expect(model.faces.size).toBe(5);
    expect(model.creases.size).toBe(12);
    expect(model.assemblyBoundaryCreaseIds).toHaveLength(8);
    expect(extractAssemblyQPointIds(model)).toEqual(
      [...model.vertices.values()]
        .filter((vertex) => vertex.rimRole?.startsWith('q'))
        .map((vertex) => vertex.id),
    );
    expect(extractAssemblyQPointIds(model)).toHaveLength(4);
    expect([...model.vertices.values()].filter((vertex) => !vertex.rimRole?.startsWith('q')))
      .toHaveLength(4);
    expect([...model.creases.values()].every((crease) =>
      crease.type === 'mountain' || crease.type === 'valley',
    )).toBe(true);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections.map((connection) => `${connection.slotA}-${connection.slotB}`)).toEqual([
      'q1-q4', 'q2-q3', 'q3-q2', 'q4-q1',
    ]);
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(table.unit1Flipped).toBe(true);
    expect(table.unit1Mirrored).toBe(false);
    expect(det3(table.seedPoses![1]!.rotation)).toBeCloseTo(1, 8);
    expect(det3(solved.poses[1]!.rotation)).toBeCloseTo(1, 8);
    expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
    expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeLessThan(1e-8);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
    expect(solved.diagnostics.solver.message).toContain('Internal fold motion remains unverified');
  });

  it.each([
    { foldType: 'mountain' as const, expectedCollidingUnitPairs: 12 },
    { foldType: 'valley' as const, expectedCollidingUnitPairs: 0 },
  ])('fits a hand-drawn four-q $foldType unit on the six cube-face point-contact graph', ({
    foldType,
    expectedCollidingUnitPairs,
  }) => {
    const model = makeHandDrawnSquareFourTriangleUnit(foldType);
    const pointPairs = sixUnitFourQCubeContactPairs();
    expect(pointPairs).toHaveLength(24);
    for (let unit = 1; unit <= 6; unit++) {
      for (let point = 1; point <= 4; point++) {
        expect(pointPairs.filter((pair) =>
          (pair.unitA === unit && pair.pointA === point)
          || (pair.unitB === unit && pair.pointB === point),
        )).toHaveLength(2);
      }
    }
    model.setAssemblyContactPairing({ offset: 0, direction: 'reverse', pointPairs });
    const omegaT = Math.PI / 2;
    const table = buildRuleBasedConnectionTable(model, 6, omegaT);
    const solved = solveRigidAssembly({ model, unitCount: 6, omegaT, table });
    const pointAssembly = solved.diagnostics.pointAssembly;

    expect(table.connections).toHaveLength(24);
    expect(table.pointTemplate).toBeUndefined();
    expect(pointAssembly, solved.diagnostics.solver.message).toBeDefined();
    expect(pointAssembly!.pointContactsClosed, solved.diagnostics.solver.message).toBe(true);
    expect(pointAssembly!.maxContactResidual).toBeLessThan(1e-8);
    expect(pointAssembly!.maxFaceSolidAngleResidual).toBeLessThan(1e-3);
    expect(pointAssembly!.maxCenterRadiusResidual).toBeLessThan(1e-3);
    const qPointIds = extractAssemblyQPointIds(model)!;
    const collision = detectInterUnitZeroThicknessCollisions(
      model,
      foldTo3D(model, omegaT / Math.PI),
      solved.poses,
      qPointIds,
      table.connections,
      1e-8,
      table.templateVertexContacts,
    );
    expect(collision.maxQContactGap).toBeLessThan(1e-8);
    expect(collision.collidingUnitPairs).toHaveLength(expectedCollidingUnitPairs);
  });

  it('rejects an explicit point seed when the selected q contacts do not fit', () => {
    const model = makeHandDrawnSquareFourTriangleUnit('valley');
    const qPointIds = extractAssemblyQPointIds(model)!;
    const distortedTip = model.getVertex(qPointIds[3]!)!;
    distortedTip.x += 1.3;
    distortedTip.y += 0.7;
    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: sixUnitFourQCubeContactPairs(),
    });

    const omegaT = Math.PI / 2;
    const table = buildRuleBasedConnectionTable(model, 6, omegaT);
    const solved = solveRigidAssembly({ model, unitCount: 6, omegaT, table });

    expect(table.verification).toBe('unverified');
    expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(false);
    expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeGreaterThan(1e-8);
    expect(solved.diagnostics.solver.status).not.toBe('point-seeded');
    expect(solved.diagnostics.solver.message).toContain('not rigidly fitted');
  });

  it('requires explicit q contacts for hand-drawn units and rejects incompatible unit counts', () => {
    const model = makeHandDrawnSquareFourTriangleUnit('mountain');
    const missingContacts = buildRuleBasedConnectionTable(model, 6);

    expect(missingContacts.verification).toBe('unverified');
    expect(missingContacts.pointTemplate).toBeUndefined();
    expect(missingContacts.verificationNote).toContain('require explicit q-point contact pairs');
    for (const unitCount of [8, 12, 20] as const) {
      const incompatibleCount = buildRuleBasedConnectionTable(model, unitCount);
      expect(incompatibleCount.verification).toBe('unverified');
      expect(incompatibleCount.connections).toEqual([]);
      expect(incompatibleCount.verificationNote).toContain('此条件下此单元无法拟合');
    }
  });

  it.each([
    { type: 'valley' as const, angle: -Math.PI / 2 },
    { type: 'mountain' as const, angle: Math.PI / 2 },
  ])('rigidly fits the hand-drawn five-face unit at a non-flat $type pose', ({ type, angle }) => {
    const model = makeHandDrawnSquareFourTriangleUnit(type);
    const omegaT = 2 * Math.PI / 3;
    const table = buildRuleBasedConnectionTable(model, 2, omegaT);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT, table });

    expect(model.faces.size).toBe(5);
    expect(model.vertices.size).toBe(8);
    expect(model.creases.size).toBe(12);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections).toHaveLength(4);
    expect(table.twoUnitCenterPanelsParallel).toBe(true);
    expect(Math.abs(table.twoUnitCenterPanelNormalDot ?? 0)).toBeCloseTo(1, 8);
    expect(table.twoUnitCenterPanelNormalDot).toBeCloseTo(-1, 8);
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
    expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeLessThan(1e-8);
    expect([...model.creases.values()].filter((crease) => crease.type === type))
      .toHaveLength(4);
    expect([...model.creases.values()].filter((crease) => crease.type === type)
      .every((crease) => crease.foldAngle === angle)).toBe(true);
  });

  it('keeps the 2U central-panel constraint separate from inter-unit collision acceptance', () => {
    const model = makeHandDrawnSquareFourTriangleUnit('mountain');
    const qPointIds = extractAssemblyQPointIds(model)!;
    const verticalSeedModel = makeHandDrawnSquareFourTriangleUnit('mountain');
    for (const crease of verticalSeedModel.creases.values()) {
      if (crease.type === 'mountain' || crease.type === 'valley') {
        crease.foldAngle = Math.sign(crease.foldAngle) * Math.PI / (2 * 0.99);
      }
    }
    const verticalQIds = extractAssemblyQPointIds(verticalSeedModel)!;
    const verticalQIdSet = new Set(verticalQIds);
    const centerFace = [...verticalSeedModel.faces.values()].find((face) =>
      face.vertexIds.length === 4 && face.vertexIds.every((vertexId) => !verticalQIdSet.has(vertexId)),
    )!;
    const qFaces = [...verticalSeedModel.faces.values()].filter((face) =>
      face.vertexIds.filter((vertexId) => verticalQIdSet.has(vertexId)).length === 1,
    );
    const verticalFold = foldTo3D(verticalSeedModel, 1);
    const centerNormal = verticalFold.facePanels.find((panel) => panel.faceId === centerFace.id)!.normal;
    expect(qFaces).toHaveLength(4);
    for (const qFace of qFaces) {
      const qNormal = verticalFold.facePanels.find((panel) => panel.faceId === qFace.id)!.normal;
      expect(Math.abs(dot(centerNormal, qNormal))).toBeLessThan(1e-8);
    }
    const verticalOmegaT = Math.PI;
    const verticalTable = buildRuleBasedConnectionTable(verticalSeedModel, 2, verticalOmegaT);
    const verticalSolved = solveRigidAssembly({
      model: verticalSeedModel,
      unitCount: 2,
      omegaT: verticalOmegaT,
      table: verticalTable,
    });
    const verticalCollision = detectInterUnitZeroThicknessCollisions(
      verticalSeedModel,
      verticalFold,
      verticalSolved.poses,
      verticalQIds,
      verticalTable.connections,
      1e-8,
      verticalTable.templateVertexContacts,
    );
    expect(verticalTable.twoUnitCenterPanelsParallel).toBe(true);
    expect(verticalSolved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
    expect(verticalCollision.maxQContactGap).toBeLessThan(1e-8);
    expect(verticalCollision.collidingUnitPairs).toEqual([]);

    for (const foldFraction of [0.9, 0.75, 0.6, 0.5, 0.4, 0.25, 0.1]) {
      const omegaT = Math.PI * foldFraction;
      const table = buildRuleBasedConnectionTable(model, 2, omegaT);
      const solved = solveRigidAssembly({ model, unitCount: 2, omegaT, table });
      const collision = detectInterUnitZeroThicknessCollisions(
        model,
        foldTo3D(model, foldFraction),
        solved.poses,
        qPointIds,
        table.connections,
        1e-8,
        table.templateVertexContacts,
      );

      expect(table.twoUnitCenterPanelsParallel).toBe(true);
      expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
      expect(collision.maxQContactGap).toBeLessThan(1e-8);
      expect(collision.collidingUnitPairs).toEqual([]);
    }
  });

  it('does not invent a dependency between independent crease groups on the five-face unit', () => {
    const model = makeHandDrawnSquareFourTriangleUnit('mountain');
    const hinges = [...model.creases.values()]
      .filter((crease) => crease.type === 'mountain' || crease.type === 'valley');
    expect(hinges).toHaveLength(4);
    const independentGroups = traceRigidFoldPath(model, {
      groups: [
        { id: 'group-a', creaseIds: hinges.slice(0, 2).map((crease) => crease.id) },
        { id: 'group-b', creaseIds: hinges.slice(2).map((crease) => crease.id) },
      ],
      driverGroupId: 'group-a',
      driveAngles: [Math.PI / 6, Math.PI / 3],
      initialDriveAngle: 0,
      initialGroupAngles: new Map([['group-a', 0], ['group-b', 0]]),
      maxStepRad: Math.PI / 6,
    });

    expect(independentGroups.status).toBe('underdetermined');
    expect(independentGroups.message).toContain('Jacobian 秩不足');

    const synchronizedGroup = traceRigidFoldPath(model, {
      groups: [{ id: 'symmetric', creaseIds: hinges.map((crease) => crease.id) }],
      driverGroupId: 'symmetric',
      driveAngles: [Math.PI / 6, Math.PI / 3],
      initialDriveAngle: 0,
      initialGroupAngles: new Map([['symmetric', 0]]),
      maxStepRad: Math.PI / 6,
    });
    expect(synchronizedGroup.status, synchronizedGroup.message).toBe('completed');
    expect(synchronizedGroup.samples.at(-1)?.closure.status).toBe('measured-constraints-satisfied');
  });

  it.each(['mountain', 'valley'] as const)(
    'keeps all four internal square hinges in the same signed direction for %s',
    (foldType) => {
      const model = makeHandDrawnSquareFourTriangleUnit(foldType);
      const qIds = new Set(extractAssemblyQPointIds(model)!);
      const centerFace = [...model.faces.values()].find((face) =>
        face.vertexIds.length === 4 && face.vertexIds.every((vertexId) => !qIds.has(vertexId)),
      )!;
      const fold = foldTo3D(model, 0.5);
      const centerNormal = fold.facePanels.find((panel) => panel.faceId === centerFace.id)!.normal;
      const signedAngles = centerFace.vertexIds.map((vertexA, index) => {
        const vertexB = centerFace.vertexIds[(index + 1) % centerFace.vertexIds.length]!;
        const crease = [...model.creases.values()].find((candidate) =>
          (candidate.v1 === vertexA && candidate.v2 === vertexB)
          || (candidate.v1 === vertexB && candidate.v2 === vertexA),
        )!;
        expect(crease.type).toBe(foldType);
        const flapFace = [...model.faces.values()].find((face) =>
          face.id !== centerFace.id
          && face.vertexIds.includes(vertexA)
          && face.vertexIds.includes(vertexB)
          && face.vertexIds.some((vertexId) => qIds.has(vertexId)),
        )!;
        const flapNormal = fold.facePanels.find((panel) => panel.faceId === flapFace.id)!.normal;
        const axis = normalise(sub(fold.vertexPositions.get(vertexB)!, fold.vertexPositions.get(vertexA)!));
        return Math.atan2(dot(axis, cross(centerNormal, flapNormal)), dot(centerNormal, flapNormal));
      });

      expect(signedAngles).toHaveLength(4);
      expect(signedAngles.every((angle) => Math.sign(angle) === Math.sign(signedAngles[0]!))).toBe(true);
      expect(signedAngles.every((angle) => Math.abs(angle - signedAngles[0]!) < 1e-8)).toBe(true);
    },
  );

  it('fits a UI-built square-and-four-triangle unit with valley boundary segments', () => {
    const model = new OrigamiModel();
    const foldAngle = -Math.PI / 2;
    addSquare(model, { x: 0, y: 0 }, { x: 3, y: 3 }, 'valley', foldAngle);
    const boundary = [
      [[-3, 3], [0, 6]],
      [[0, 6], [3, 3]],
      [[3, 3], [6, 0]],
      [[6, 0], [3, -3]],
      [[3, -3], [0, -6]],
      [[0, -6], [-3, -3]],
      [[-3, -3], [-6, 0]],
      [[-6, 0], [-3, 3]],
    ] as const;
    const boundaryCreaseIds = boundary.map(([[x1, y1], [x2, y2]]) => {
      const v1 = model.findOrAddVertex(x1, y1, 1e-6);
      const v2 = model.findOrAddVertex(x2, y2, 1e-6);
      addSegment(
        model,
        { x: x1, y: y1 },
        { x: x2, y: y2 },
        'valley',
        foldAngle,
        { v1: v1.id, v2: v2.id },
      );
      return [...model.creases.values()].find((crease) =>
        (crease.v1 === v1.id && crease.v2 === v2.id)
        || (crease.v1 === v2.id && crease.v2 === v1.id),
      )!.id;
    });
    const qPoints = [[0, 6], [6, 0], [0, -6], [-6, 0]] as const;
    qPoints.forEach(([x, y], index) => {
      model.findVertexAt(x, y, 1e-6)!.rimRole = `q${index + 1}`;
    });
    model.assemblyPointCount = qPoints.length;
    model.setAssemblyBoundaryCreases(boundaryCreaseIds);
    rebuildFaces(model);

    const omegaT = 0.67 * Math.PI;
    const table = buildRuleBasedConnectionTable(model, 2, omegaT);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT, table });

    expect(model.faces.size).toBe(5);
    expect(model.vertices.size).toBe(8);
    expect(model.creases.size).toBe(12);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeLessThan(1e-8);
  });

  it('accepts rigid 2U q-point seeds at the tested non-flat fold pose', () => {
    const model = makeSquareFourRightTriangleUnit(Math.PI / 2);
    const candidateTables = Array.from({ length: 4 }, (_, offset) => {
      model.setAssemblyContactPairing({ offset, direction: 'reverse' });
      return buildRuleBasedConnectionTable(model, 2, Math.PI / 2);
    });

    expect(candidateTables.every((candidate) => candidate.verification === 'verified')).toBe(true);
    expect(candidateTables.every((candidate) =>
      candidate.verificationNote.includes('for all 4 q points'),
    )).toBe(true);
  });

  it('seeds a folded 2U preview from one explicitly selected point contact', () => {
    const model = makeSquareFourRightTriangleUnit(Math.PI / 2);
    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: [{ pointA: 1, pointB: 1 }],
    });
    const table = buildRuleBasedConnectionTable(model, 2, Math.PI / 2);
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: Math.PI / 2, table });

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections).toHaveLength(1);
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly).toMatchObject({
      contactCount: 1,
      pointContactsClosed: true,
      mobilityDof: 3,
    });
    expect(solved.diagnostics.topologyVerified).toBe(false);
    expect(solved.diagnostics.closureLayers.topologyClosed).toBe(false);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
  });

  it('seeds an open multi-unit contact graph without requiring a closed polyhedron template', () => {
    const model = makePentagonalPointUnit();
    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: Array.from({ length: 5 }, (_, index) => ({
        unitA: index + 1,
        pointA: 1,
        unitB: index + 2,
        pointB: 1,
      })),
    });
    const table = buildRuleBasedConnectionTable(model, 6);
    const solved = solveRigidAssembly({ model, unitCount: 6, omegaT: 0, table });

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections).toHaveLength(5);
    expect(solved.poses).toHaveLength(6);
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly).toMatchObject({
      contactCount: 5,
      pointContactsClosed: true,
      mobilityDof: 15,
    });
    expect(solved.diagnostics.topologyVerified).toBe(false);
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
  });

  it('accepts a consistent cyclic contact graph and rejects an inconsistent cycle', () => {
    const model = makePentagonalPointUnit();
    const cycle = Array.from({ length: 6 }, (_, index) => ({
      unitA: index + 1,
      pointA: 1,
      unitB: (index + 1) % 6 + 1,
      pointB: 1,
    }));
    model.setAssemblyContactPairing({ offset: 0, direction: 'reverse', pointPairs: cycle });

    const consistent = buildRuleBasedConnectionTable(model, 6);
    expect(consistent.verification, consistent.verificationNote).toBe('verified');
    expect(consistent.seedPoses).toHaveLength(6);

    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: cycle.map((pair, index) => index === 5 ? { ...pair, pointB: 2 } : pair),
    });
    const inconsistent = buildRuleBasedConnectionTable(model, 6);

    expect(inconsistent.verification).toBe('unverified');
    expect(inconsistent.seedPoses).toBeUndefined();
    expect(inconsistent.verificationNote).toContain('maximum fit gap');
  });

  it('reports disconnected explicit contact graphs instead of inventing unit poses', () => {
    const model = makePentagonalPointUnit();
    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: [{ unitA: 1, pointA: 1, unitB: 2, pointB: 1 }],
    });
    const table = buildRuleBasedConnectionTable(model, 6);

    expect(table.verification).toBe('unverified');
    expect(table.seedPoses).toBeUndefined();
    expect(table.verificationNote).toContain('graph is disconnected');
  });

  it('deep-clones explicit unit and q-point contact mappings', () => {
    const model = makePentagonalPointUnit();
    model.setAssemblyContactPairing({
      offset: 0,
      direction: 'reverse',
      pointPairs: [{ unitA: 1, pointA: 2, unitB: 2, pointB: 4 }],
    });
    const clone = model.clone();
    clone.assemblyContactPairing!.pointPairs![0]!.pointA = 5;

    expect(model.assemblyContactPairing?.pointPairs?.[0]?.pointA).toBe(2);
  });

  it('routes a compatible five-point unit through the 12U dodecahedral template', () => {
    const model = makePentagonalPointUnit();
    const template = dodecahedronPointTemplate();
    const table = buildRuleBasedConnectionTable(model, 12, 0, template);
    const graph = inspectConnectionGraph(table);

    expect(table.verification).toBe('verified');
    expect(table.connections).toHaveLength(30);
    expect(graph.degrees).toEqual(Array(12).fill(5));
    expect(table.verificationNote).toContain('point-template seed');
    expect(table.pointTemplate).toEqual(template);
    expect(table.templateFaceSolidAngles).toHaveLength(12);
    expect(table.templateSolidAngleTotal).toBeCloseTo(4 * Math.PI, 10);
  });

  it('fits any ordered q-point count when supplied an exact matching polyhedron template', () => {
    const model = makeQuadrilateralPointUnit();
    model.assemblyPointTemplate = cubeFaceTemplate;
    const localPoints = [...model.vertices.values()]
      .filter((vertex) => vertex.rimRole?.startsWith('q'))
      .map((vertex) => [vertex.x, vertex.y, 0] as [number, number, number]);
    expect(fitPointAssemblyTemplate(localPoints, cubeFaceTemplate).maxFaceFitResidual).toBeLessThan(1e-10);
    const table = buildRuleBasedConnectionTable(model, 6);
    const graph = inspectConnectionGraph(table);

    expect(model.clone().assemblyPointCount).toBe(4);
    expect(model.clone().assemblyPointTemplate).toEqual(cubeFaceTemplate);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.connections).toHaveLength(12);
    expect(graph.degrees).toEqual(Array(6).fill(4));
    expect(table.pointTemplate).toBe(cubeFaceTemplate);

    const solved = solveRigidAssembly({ model, unitCount: 6, omegaT: 0, table });
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.solver.message).toContain('Internal fold motion remains unverified');
    expect(solved.poses).toHaveLength(6);
    expect(isUsableAssemblyPreview(solved, 6)).toBe(true);
  });

  it('uses a prior pose to break exact symmetric fit ties without changing residual accuracy', () => {
    const qPoints = Array.from({ length: 4 }, (_, index) => {
      const angle = (2 * Math.PI * index) / 4;
      return [Math.cos(angle), Math.sin(angle), 0] as [number, number, number];
    });
    const shiftedQPoints = [...qPoints.slice(1), qPoints[0]!];
    const reference = fitPointAssemblyTemplate(shiftedQPoints, cubeFaceTemplate);
    const independentlyFitted = fitPointAssemblyTemplate(qPoints, cubeFaceTemplate);
    const tracked = fitPointAssemblyTemplate(qPoints, cubeFaceTemplate, reference.poses);
    const independentStep = measureAssemblyPoseContinuity(reference.poses, independentlyFitted.poses);
    const trackedStep = measureAssemblyPoseContinuity(reference.poses, tracked.poses);

    expect(tracked.maxFaceFitResidual).toBeLessThan(1e-12);
    expect(tracked.maxFaceFitResidual)
      .toBeLessThanOrEqual(independentlyFitted.maxFaceFitResidual + 1e-12);
    expect(independentStep).not.toBeNull();
    expect(trackedStep).not.toBeNull();
    expect(trackedStep!.maxRotationStepRad).toBeLessThan(1e-10);
    expect(trackedStep!.maxOriginDisplacement).toBeLessThan(1e-10);
    expect(trackedStep!.maxRotationStepRad).toBeLessThan(independentStep!.maxRotationStepRad);
  });

  it('honors explicit per-face q-point correspondence orders', () => {
    const template = {
      ...cubeFaceTemplate,
      facePointOrders: cubeFaceTemplate.faces.map(() => [0, 1, 2, 3]),
    };
    const qPoints = Array.from({ length: 4 }, (_, index) => {
      const angle = (2 * Math.PI * index) / 4;
      return [Math.cos(angle), Math.sin(angle), 0] as [number, number, number];
    });
    const fit = fitPointAssemblyTemplate(qPoints, template);

    expect(fit.maxFaceFitResidual).toBeLessThan(1e-10);
    expect(fit.connections).toHaveLength(12);
    expect(fit.totalSolidAngle).toBeCloseTo(4 * Math.PI, 10);
    expect(fit.faceSolidAngles).toHaveLength(6);
  });

  it('uses an explicitly selected quadrilateral template and reports point closure mobility', () => {
    const model = makeQuadrilateralPointUnit();
    model.assemblyPointTemplate = cubeFaceTemplate;
    const table = buildRuleBasedConnectionTable(model, 6);

    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.pointTemplate?.id).toBe('cube-quadrilateral-faces');
    expect(table.connections).toHaveLength(12);

    const solved = solveRigidAssembly({ model, unitCount: 6, omegaT: 0, table });
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.pointAssembly).toMatchObject({
      contactCount: 12,
      pointContactsClosed: true,
      rigidBodyDof: 30,
    });
    expect(solved.diagnostics.pointAssembly?.mobilityDof).toBe(0);
    expect(solved.diagnostics.pointAssembly?.jacobian.rank).toBe(30);
    expect(solved.diagnostics.closureEvidence).toBe('residuals-pass');
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
  });

  it('allows an explicitly templated three-point unit without Resch rim metadata as a seed preview', () => {
    const model = new OrigamiModel();
    model.assemblyPointCount = 3;
    const points = [
      [1, 0],
      [-0.5, Math.sqrt(3) / 2],
      [-0.5, -Math.sqrt(3) / 2],
    ] as const;
    const vertexIds = points.map(([x, y], index) => {
      const vertex = model.addVertex(x, y);
      vertex.rimRole = `q${index + 1}`;
      return vertex.id;
    });
    vertexIds.forEach((vertexId, index) => {
      model.addCrease(vertexId, vertexIds[(index + 1) % vertexIds.length]!, 'border', 0);
    });
    model.assemblyBoundaryCreaseIds = [...model.creases.keys()];
    rebuildFaces(model);
    model.assemblyPointTemplate = inferPointAssemblyTemplate(8, 3);

    const table = buildRuleBasedConnectionTable(model, 8);
    expect(table.verification, table.verificationNote).toBe('verified');
    expect(table.pointTemplate?.id).toBe('8u-triangular-faces');

    const solved = solveRigidAssembly({ model, unitCount: 8, omegaT: 0, table });
    expect(solved.diagnostics.solver.status).toBe('point-seeded');
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
    expect(solved.diagnostics.closureEvidence).toBe('residuals-pass');
    expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
    expect(solved.poses).toHaveLength(8);
    expect(isUsableAssemblyPreview(solved, 8)).toBe(true);
  });

  it('fits hand-drawn units across the supported counts and screens their panels for collision', () => {
    const triangle = new OrigamiModel();
    triangle.assemblyPointCount = 3;
    const trianglePoints = [
      [1, 0],
      [-0.5, Math.sqrt(3) / 2],
      [-0.5, -Math.sqrt(3) / 2],
    ] as const;
    const triangleIds = trianglePoints.map(([x, y], index) => {
      const vertex = triangle.addVertex(x, y);
      vertex.rimRole = `q${index + 1}`;
      return vertex.id;
    });
    triangle.addFace(triangleIds);

    const square = makeQuadrilateralPointUnit();
    square.assemblyPointTemplate = inferPointAssemblyTemplate(6, 4);
    const pentagon = makePentagonalPointUnit();
    pentagon.addFace([...pentagon.vertices.keys()]);
    pentagon.assemblyPointTemplate = dodecahedronPointTemplate();
    const triangleCases = [2, 8, 20].map((unitCount) => {
      const model = triangle.clone();
      if (unitCount !== 2) {
        model.assemblyPointTemplate = inferPointAssemblyTemplate(unitCount as 8 | 20, 3);
      }
      return {
        model,
        unitCount: unitCount as 2 | 8 | 20,
        contacts: unitCount === 2 ? 3 : (unitCount * 3) / 2,
      };
    });
    const cases = [
      ...triangleCases,
      { model: square, unitCount: 2 as const, contacts: 4 },
      { model: square, unitCount: 6 as const, contacts: 12 },
      { model: pentagon, unitCount: 2 as const, contacts: 5 },
      { model: pentagon, unitCount: 12 as const, contacts: 30 },
    ];

    for (const { model, unitCount, contacts } of cases) {
      const table = buildRuleBasedConnectionTable(model, unitCount);
      expect(table.verification, table.verificationNote).toBe('verified');
      expect(table.connections).toHaveLength(contacts);

      const solved = solveRigidAssembly({ model, unitCount, omegaT: 0, table });
      expect(solved.diagnostics.solver.status).toBe('point-seeded');
      expect(solved.diagnostics.pointAssembly?.pointContactsClosed).toBe(true);
      expect(solved.diagnostics.pointAssembly?.maxContactResidual).toBeLessThan(1e-8);
      expect(solved.poses).toHaveLength(unitCount);
      expect(isUsableAssemblyPreview(solved, unitCount), `${unitCount}U hand-drawn preview`).toBe(true);
      if (unitCount > 2) {
        const qPointIds = [...model.vertices.values()]
          .filter((vertex) => /^q[1-9]\d*$/.test(vertex.rimRole ?? ''))
          .sort((a, b) => Number(a.rimRole!.slice(1)) - Number(b.rimRole!.slice(1)))
          .map((vertex) => vertex.id);
        const fold = foldTo3D(model, 0);
        for (const qPointId of qPointIds) {
          expect(
            fold.vertexPositions.has(qPointId),
            `${unitCount}U hand-drawn folded q point (faces=${model.faces.size}, `
              + `q=${qPointIds.join(',')}, folded=${[...fold.vertexPositions.keys()].join(',')})`,
          ).toBe(true);
        }
        const collision = detectInterUnitZeroThicknessCollisions(
          model,
          fold,
          solved.poses,
          qPointIds,
          table.connections,
          1e-8,
          table.templateVertexContacts,
        );
        expect(collision.maxQContactGap, `${unitCount}U hand-drawn q gap`).toBeLessThan(1e-8);
        expect(collision.collidingUnitPairs, `${unitCount}U hand-drawn panels`).toEqual([]);
      }
    }
  });

  it('requires explicit contact pairing instead of inferring a partial-q template', () => {
    const model = makeEightPointUnit([
      [0, 0],
      [1, 0],
      [0.5, Math.sqrt(3) / 2],
      [2, 1],
      [3, 0],
      [2, -1],
      [1, -2],
      [-1, -1],
    ]);
    const table = buildRuleBasedConnectionTable(model, 6);

    expect(table.verification).toBe('unverified');
    expect(table.pointTemplate).toBeUndefined();
    expect(table.verificationNote).toContain('require explicit q-point contact pairs');
  });

  it('rejects a four-q-point unit at the incompatible 20U polyhedron count', () => {
    const model = makeSquareFourRightTriangleUnit(0);
    const table = buildRuleBasedConnectionTable(model, 20);

    expect(table.verification).toBe('unverified');
    expect(table.verificationNote).toContain('此条件下此单元无法拟合');
    expect(table.pointTemplate).toBeUndefined();
  });

  it('rejects templates whose unit faces do not carry the target solid angle', () => {
    const model = makeQuadrilateralPointUnit();
    const invalidTemplate = {
      ...cubeFaceTemplate,
      vertices: cubeFaceTemplate.vertices.map((vertex, index) =>
        index === 6 ? [vertex[0], vertex[1], vertex[2] + 0.25] as [number, number, number] : vertex),
    };
    model.assemblyPointTemplate = invalidTemplate;

    const table = buildRuleBasedConnectionTable(model, 6);

    expect(table.verification).toBe('unverified');
    expect(table.connections).toEqual([]);
    expect(table.verificationNote).toContain('solid angle 4π/6');
  });
});
