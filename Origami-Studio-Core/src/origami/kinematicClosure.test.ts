import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { OrigamiModel } from './OrigamiModel';
import {
  applyRigidWeldClosure,
  auditClosure,
  closureAuditFailureMessage,
  type BfsFoldTree,
} from './kinematicClosure';
import { foldTo3DCore, sampleWorkspaceTrajectory } from './foldTo3D';
import { vertexDistance3D } from './constraintSolver';
import { buildOrigamiSceneOBJ } from './exportSceneOBJ';
import { buildRobotSpecsCSV } from './exportRobotSpecs';
import { solveRigidAssembly } from './rigidAssemblySolver';

function makeFoldTree(model: OrigamiModel, movingVertexIds: string[]): BfsFoldTree {
  const hingeStart = model.addVertex(0, 0);
  const hingeEnd = model.addVertex(1, 0);
  const rootVertexIds = [...model.vertices.keys()].filter((id) => !movingVertexIds.includes(id));
  return {
    rootFaceId: 'root',
    parent: new Map([
      ['moving', { parentFaceId: 'root', v1: hingeStart.id, v2: hingeEnd.id }],
    ]),
    children: new Map([
      ['root', ['moving']],
      ['moving', []],
    ]),
    transforms: new Map([
      ['root', new THREE.Matrix4()],
      ['moving', new THREE.Matrix4()],
    ]),
    vertexFace: new Map([
      ...rootVertexIds.map((id) => [id, 'root'] as [string, string]),
      ...movingVertexIds.map((id) => [id, 'moving'] as [string, string]),
      [hingeStart.id, 'root'],
      [hingeEnd.id, 'root'],
    ]),
  };
}

function addWeld(model: OrigamiModel, v1: string, v2: string) {
  const weld = model.addClosedLoopWeld(v1, v2);
  if (!weld) throw new Error('Could not create test weld.');
  return weld;
}

function makeImpossibleFoldWeldModel() {
  const model = new OrigamiModel();
  const h1 = model.addVertex(0, 0);
  const h2 = model.addVertex(1, 0);
  const master = model.addVertex(0, 1);
  const slave = model.addVertex(0, -2);
  model.addFace([h1.id, h2.id, master.id]);
  model.addFace([h2.id, h1.id, slave.id]);
  model.addCrease(h1.id, h2.id, 'border');
  model.addCrease(h2.id, master.id, 'border');
  model.addCrease(master.id, h1.id, 'border');
  model.addCrease(h1.id, slave.id, 'border');
  model.addCrease(slave.id, h2.id, 'border');
  addWeld(model, master.id, slave.id);
  return { model, master, slave };
}

describe('fold-time rigid weld closure validation', () => {
  it('reports an unresolved cycle in a disconnected fold-tree component without throwing', () => {
    const model = new OrigamiModel();
    const v1 = model.addVertex(0, 0);
    const v2 = model.addVertex(1, 0);
    const tree: BfsFoldTree = {
      rootFaceId: 'root',
      parent: new Map(),
      children: new Map([['root', []]]),
      transforms: new Map([['root', new THREE.Matrix4()]]),
      vertexFace: new Map(),
      hinges: [{
        faceAId: 'detached-a',
        faceBId: 'detached-b',
        creaseId: 'c9',
        v1: v1.id,
        v2: v2.id,
        foldAngle: 0,
      }],
    };

    const audit = auditClosure(model, tree);

    expect(audit.status).toBe('failed');
    expect(audit.fundamentalCycles).toEqual([]);
    expect(audit.notMeasured).toContain('fundamental cycle path unavailable for creases: c9');
  });

  it('rejects a closed weld when subtree correction breaks the target hinge angle', () => {
    const model = new OrigamiModel();
    const h1 = model.addVertex(0, 0);
    const h2 = model.addVertex(1, 0);
    const master = model.addVertex(0, 1);
    const slave = model.addVertex(0, -1);
    const rootFace = model.addFace([h1.id, h2.id, master.id], 'root');
    const movingFace = model.addFace([h2.id, h1.id, slave.id], 'moving');
    model.addCrease(h1.id, h2.id, 'border');
    model.addCrease(h2.id, master.id, 'border');
    model.addCrease(master.id, h1.id, 'border');
    model.addCrease(h1.id, slave.id, 'border');
    model.addCrease(slave.id, h2.id, 'border');
    const weld = addWeld(model, master.id, slave.id);
    const tree: BfsFoldTree = {
      rootFaceId: 'root',
      parent: new Map([['moving', { parentFaceId: 'root', v1: h1.id, v2: h2.id }]]),
      children: new Map([['root', ['moving']], ['moving', []]]),
      transforms: new Map([['root', new THREE.Matrix4()], ['moving', new THREE.Matrix4()]]),
      vertexFace: new Map([
        [h1.id, 'root'],
        [h2.id, 'root'],
        [master.id, 'root'],
        [slave.id, 'moving'],
      ]),
      hinges: [{
        faceAId: 'root',
        faceBId: 'moving',
        creaseId: 'border-hinge',
        v1: h1.id,
        v2: h2.id,
        foldAngle: 0,
      }],
    };

    const weldReport = applyRigidWeldClosure(model, tree, [weld]);
    const audit = auditClosure(model, tree, [weld]);

    expect(weldReport.status).toBe('all-within-tolerance');
    expect(weldReport.welds[0].gap).toBeLessThanOrEqual(weldReport.tolerance);
    expect(audit.status).toBe('failed');
    expect(audit.hinges).toMatchObject([{
      faceAId: rootFace.id,
      faceBId: movingFace.id,
      kind: 'tree',
      targetAngle: 0,
      actualAngle: Math.PI,
      residual: Math.PI,
      status: 'failed',
    }]);
    expect(closureAuditFailureMessage(audit)).toMatch(/max hinge-angle residual 3\.142e\+0 rad/);
    expect(audit.maxSharedVertexGap).toBeLessThanOrEqual(audit.weldTolerance);

    const reschStyleFold = foldTo3DCore(model, 1, { applyWeldClosure: true });
    expect(reschStyleFold.weldClosure?.status, JSON.stringify(reschStyleFold.weldClosure)).toBe('all-within-tolerance');
    expect(reschStyleFold.closureAudit?.status).toBe('failed');
    expect(closureAuditFailureMessage(reschStyleFold.closureAudit)).not.toBeNull();
    expect(reschStyleFold.closureAudit?.residualComponents.map((component) => component.value))
      .toEqual(reschStyleFold.closureAudit?.residualVector);
    expect(reschStyleFold.closureAudit?.residualComponents.every((component, index) =>
      component.index === index && component.sourceId.length > 0)).toBe(true);
    expect(reschStyleFold.closureAudit?.residualComponents.some((component) =>
      component.kind === 'shared-vertex'
      && component.faceIds?.length === 2
      && component.vertexIds?.[0] === component.vertexIds?.[1])).toBe(true);
    expect(reschStyleFold.closureAudit?.residualComponents.some((component) =>
      component.kind === 'shared-vertex'
      && component.structuralProof?.kind === 'tree-hinge-path'
      && component.structuralProof.facePath.length >= 2)).toBe(true);
  });

  it('reports a failed weld when hinge rotation cannot eliminate the positional gap', () => {
    const model = new OrigamiModel();
    const master = model.addVertex(0, 1);
    const slave = model.addVertex(0, -2);
    const tree = makeFoldTree(model, [slave.id]);
    const weld = addWeld(model, master.id, slave.id);

    const report = applyRigidWeldClosure(model, tree, [weld]);

    expect(report.status).toBe('failed');
    expect(report.maxGap).toBeCloseTo(1, 8);
    expect(report.welds[0]).toMatchObject({ status: 'failed', reason: 'gap-exceeds-tolerance' });
  });

  it('reports non-finite endpoint coordinates as failed, never as closed', () => {
    const model = new OrigamiModel();
    const master = model.addVertex(0, 1);
    const slave = model.addVertex(0, Number.NaN);
    const tree = makeFoldTree(model, [slave.id]);
    const weld = addWeld(model, master.id, slave.id);

    const report = applyRigidWeldClosure(model, tree, [weld]);

    expect(report.status).toBe('failed');
    expect(report.maxGap).toBe(Infinity);
    expect(report.welds[0]).toMatchObject({ status: 'failed', reason: 'non-finite-position' });
  });

  it('reports conflicting welds after measuring every final pair', () => {
    const model = new OrigamiModel();
    const masterNear = model.addVertex(0, 1);
    const masterFar = model.addVertex(0, 2);
    const slaveNear = model.addVertex(0, -1);
    const slaveFar = model.addVertex(0, 2);
    const tree = makeFoldTree(model, [slaveNear.id, slaveFar.id]);
    const weldNear = addWeld(model, masterNear.id, slaveNear.id);
    const weldFar = addWeld(model, masterFar.id, slaveFar.id);

    const report = applyRigidWeldClosure(model, tree, [weldNear, weldFar]);

    expect(report.status).toBe('failed');
    expect(report.welds).toHaveLength(2);
    expect(report.welds.some((weld) => weld.status === 'failed' && weld.gap > report.tolerance)).toBe(true);
    expect(report.maxGap).toBeGreaterThan(report.tolerance);
  });

  it('surfaces the weld report on the folded result', () => {
    const model = new OrigamiModel();
    const h1 = model.addVertex(0, 0);
    const h2 = model.addVertex(1, 0);
    const master = model.addVertex(0, 1);
    const slave = model.addVertex(0, -1);
    model.addFace([h1.id, h2.id, master.id]);
    model.addFace([h2.id, h1.id, slave.id]);
    model.addCrease(h1.id, h2.id, 'border');
    model.addCrease(h2.id, master.id, 'border');
    model.addCrease(master.id, h1.id, 'border');
    model.addCrease(h1.id, slave.id, 'border');
    model.addCrease(slave.id, h2.id, 'border');
    addWeld(model, master.id, slave.id);

    const folded = foldTo3DCore(model, 1);

    expect(folded.weldClosure?.status).toBe('failed');
    expect(folded.closureAudit?.status).toBe('failed');
    expect(folded.closureAudit?.hinges[0].residual).toBeLessThanOrEqual(
      folded.closureAudit!.hingeAngleTolerance,
    );
  });

  it('does not let failed weld geometry feed distance solves or geometry exports', () => {
    const { model, master, slave } = makeImpossibleFoldWeldModel();
    const folded = foldTo3DCore(model, 1);
    expect(folded.weldClosure?.status).toBe('failed');
    expect(vertexDistance3D(model, 1, master.id, slave.id)).toBeNull();
    expect(() => buildOrigamiSceneOBJ(model, 1)).toThrow(/Fold-time weld gap check failed/);
    expect(() => buildRobotSpecsCSV(model, 1)).toThrow(/Fold-time weld gap check failed/);
    expect(() => sampleWorkspaceTrajectory(model, master.id, 10)).toThrow(/Fold-time weld gap check failed/);
  });

  it('rejects a failed local weld fold before rigid assembly optimization', () => {
    const { model } = makeImpossibleFoldWeldModel();
    const solved = solveRigidAssembly({ model, unitCount: 2, omegaT: Math.PI });
    expect(solved.diagnostics.solver.status).toBe('incompatible');
    expect(solved.diagnostics.solver.message).toMatch(/Fold-time weld gap check failed/);
    expect(solved.diagnostics.closureEvidence).not.toBe('closed');
    expect(solved.diagnostics.isKinematicallyClosed).toBe(false);
  });
});