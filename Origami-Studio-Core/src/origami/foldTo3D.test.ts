import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { foldTo3DCore, type FacePanelInfo, type FoldResult } from './foldTo3D';

function sharedEdgeGap(
  fold: FoldResult,
  faceA: { id: string; vertexIds: string[] },
  faceB: { id: string; vertexIds: string[] },
  edge: [string, string],
): number {
  const panelA = fold.facePanels.find((panel) => panel.faceId === faceA.id) as FacePanelInfo;
  const panelB = fold.facePanels.find((panel) => panel.faceId === faceB.id) as FacePanelInfo;
  return Math.max(...edge.map((vertexId) => {
    const pointA = panelA.midPlaneVerts[faceA.vertexIds.indexOf(vertexId)];
    const pointB = panelB.midPlaneVerts[faceB.vertexIds.indexOf(vertexId)];
    return Math.hypot(pointA[0] - pointB[0], pointA[1] - pointB[1], pointA[2] - pointB[2]);
  }));
}

describe('BFS fold closure limits', () => {
  it('keeps Mountain and Valley labels consistent with signed fold angles', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(1, 0);
    const crease = model.addCrease(a.id, b.id, 'mountain', Math.PI / 2);

    model.setCreaseType(crease.id, 'valley');
    expect(crease.foldAngle).toBeCloseTo(-Math.PI / 2);
    model.setCreaseType(crease.id, 'mountain', -Math.PI / 3);
    expect(crease.foldAngle).toBeCloseTo(Math.PI / 3);
    model.setCreaseType(crease.id, 'border');
    expect(crease.foldAngle).toBe(0);
  });

  it.each([
    { type: 'valley' as const, foldAngle: -Math.PI / 2, expectedTipSign: 1 },
    { type: 'mountain' as const, foldAngle: Math.PI / 2, expectedTipSign: -1 },
  ])('folds four equal $type creases consistently across forward and reverse face traversal', ({
    type,
    foldAngle,
    expectedTipSign,
  }) => {
    const model = new OrigamiModel();
    const bl = model.addVertex(-3, -3);
    const br = model.addVertex(3, -3);
    const tr = model.addVertex(3, 3);
    const tl = model.addVertex(-3, 3);
    const north = model.addVertex(0, 6);
    const east = model.addVertex(6, 0);
    const south = model.addVertex(0, -6);
    const west = model.addVertex(-6, 0);

    model.addFace([bl.id, south.id, br.id], 'south');
    model.addFace([bl.id, br.id, tr.id, tl.id], 'center');
    model.addFace([bl.id, tl.id, west.id], 'west');
    model.addFace([tr.id, br.id, east.id], 'east');
    model.addFace([tr.id, north.id, tl.id], 'north');

    const internalCreases = [
      model.addCrease(bl.id, br.id, type, foldAngle),
      model.addCrease(br.id, tr.id, type, foldAngle),
      model.addCrease(tr.id, tl.id, type, foldAngle),
      model.addCrease(tl.id, bl.id, type, foldAngle),
    ];
    for (const [v1, v2] of [
      [tl, north], [north, tr],
      [tr, east], [east, br],
      [br, south], [south, bl],
      [bl, west], [west, tl],
    ] as const) {
      model.addCrease(v1.id, v2.id, 'border');
    }

    const folded = foldTo3DCore(model, 1, {
      useExactFoldAngles: true,
      solveWeldClosure: false,
    });
    const tipHeights = [north, east, south, west].map(
      (tip) => folded.vertexPositions.get(tip.id)![2],
    );

    expect(internalCreases.every((crease) =>
      crease.type === type && crease.foldAngle === foldAngle,
    )).toBe(true);
    expect(tipHeights.every((height) => height * expectedTipSign > 0)).toBe(true);
    expect(folded.closureAudit?.hinges).toHaveLength(4);
    expect(folded.closureAudit?.hinges.every((hinge) =>
      hinge.status === 'within-tolerance',
    )).toBe(true);
  });

  it('skips render geometry while preserving solver positions and closure audit', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    model.addFace([a.id, b.id, c.id], 'root');
    model.addFace([b.id, a.id, d.id], 'moving');
    const hinge = model.addCrease(a.id, b.id, 'mountain', 0);
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, a.id, 'border');
    model.addCrease(a.id, d.id, 'border');
    model.addCrease(d.id, b.id, 'border');
    const options = {
      useExactFoldAngles: true,
      solveWeldClosure: false,
      creaseAngleOverrides: new Map([[hinge.id, Math.PI / 3]]),
    };

    const full = foldTo3DCore(model, 1, options);
    const solverOnly = foldTo3DCore(model, 1, { ...options, includeMesh: false });

    expect(solverOnly.vertexPositions).toEqual(full.vertexPositions);
    expect(solverOnly.closureAudit).toEqual(full.closureAudit);
    expect(solverOnly.kinematicTree?.rootFaceId).toBe(full.kinematicTree?.rootFaceId);
    expect(solverOnly.kinematicTree?.parent).toEqual(full.kinematicTree?.parent);
    expect(solverOnly.kinematicTree?.hinges).toEqual(full.kinematicTree?.hinges);
    expect(solverOnly.positions).toHaveLength(0);
    expect(solverOnly.facePanels).toHaveLength(0);
  });

  it('applies per-crease fold-angle variables without mutating the design angle', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    model.addFace([a.id, b.id, c.id], 'root');
    model.addFace([b.id, a.id, d.id], 'moving');
    const hinge = model.addCrease(a.id, b.id, 'mountain', 0, 'drive');
    model.addCrease(b.id, c.id, 'border');
    model.addCrease(c.id, a.id, 'border');
    model.addCrease(a.id, d.id, 'border');
    model.addCrease(d.id, b.id, 'border');

    const folded = foldTo3DCore(model, 1, {
      useExactFoldAngles: true,
      solveWeldClosure: false,
      creaseAngleOverrides: new Map([[hinge.id, Math.PI / 3]]),
    });
    const hingeAudit = folded.closureAudit?.hinges.find((entry) => entry.creaseId === hinge.id);

    expect(hingeAudit?.targetAngle).toBeCloseTo(Math.PI / 3, 10);
    expect(Math.abs(hingeAudit?.actualAngle ?? 0)).toBeCloseTo(Math.PI / 3, 8);
    expect(hingeAudit?.signedResidual).toBeCloseTo(0, 8);
    expect(model.getCrease(hinge.id)?.foldAngle).toBe(0);
  });

  it('rejects fold-angle overrides for missing, rigid, or non-finite creases', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(1, 0);
    const c = model.addVertex(0, 1);
    model.addFace([a.id, b.id, c.id]);
    const mountain = model.addCrease(a.id, c.id, 'mountain');
    const border = model.addCrease(a.id, b.id, 'border');

    expect(() => foldTo3DCore(model, 1, {
      creaseAngleOverrides: new Map([['missing', 0.5]]),
    })).toThrow('finite mountain or valley crease');
    expect(() => foldTo3DCore(model, 1, {
      creaseAngleOverrides: new Map([[border.id, 0.5]]),
    })).toThrow('finite mountain or valley crease');
    expect(() => foldTo3DCore(model, 1, {
      creaseAngleOverrides: new Map([[mountain.id, Number.NaN]]),
    })).toThrow('finite mountain or valley crease');
  });

  it('can satisfy every BFS tree hinge while leaving a non-tree cycle edge open', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    const face1 = model.addFace([a.id, b.id, c.id], 'f1');
    const face2 = model.addFace([a.id, b.id, d.id], 'f2');
    const face3 = model.addFace([b.id, c.id, d.id], 'f3');
    const edges: Array<[string, string]> = [
      [a.id, b.id], [b.id, c.id], [c.id, a.id],
      [b.id, d.id], [d.id, a.id], [c.id, d.id],
    ];
    for (const [v1, v2] of edges) model.addCrease(v1, v2, 'mountain', Math.PI / 2);

    const folded = foldTo3DCore(model, 0.5);
    const treeEdgeABGap = sharedEdgeGap(folded, face1, face2, [a.id, b.id]);
    const treeEdgeBCGap = sharedEdgeGap(folded, face1, face3, [b.id, c.id]);
    const nonTreeEdgeBDGap = sharedEdgeGap(folded, face2, face3, [b.id, d.id]);

    expect(treeEdgeABGap).toBeLessThan(1e-8);
    expect(treeEdgeBCGap).toBeLessThan(1e-8);
    expect(Number.isFinite(nonTreeEdgeBDGap)).toBe(true);
    expect(nonTreeEdgeBDGap).toBeGreaterThan(1e-3);
    const residualVector = folded.closureAudit?.residualVector ?? [];
    expect(residualVector.length).toBeGreaterThan(0);
    expect(residualVector.every(Number.isFinite)).toBe(true);
    expect(Math.hypot(...residualVector)).toBeGreaterThan(1e-3);
    const fundamentalCycles = folded.closureAudit!.fundamentalCycles;
    expect(folded.closureAudit!.structuralInvariants.filter((item) =>
      item.kind === 'rigid-face-transform')).toHaveLength(model.faces.size);
    expect(folded.closureAudit!.structuralInvariants.filter((item) =>
      item.kind === 'tree-hinge-rotation')).toHaveLength(folded.kinematicTree!.parent.size);
    expect(fundamentalCycles).toHaveLength(
      folded.closureAudit!.hinges.filter((hinge) => hinge.kind === 'non-tree').length,
    );
    for (const cycle of fundamentalCycles) {
      expect(cycle.facePath[0]).toBe(cycle.facePath.at(-1));
      expect(cycle.edges.filter((edge) => edge.kind === 'non-tree')).toHaveLength(1);
    }
  });
});