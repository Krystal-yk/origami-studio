import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { OrigamiModel } from './OrigamiModel';
import { foldTo3DCore } from './foldTo3D';
import { solveRigidClosure } from './rigidClosureSolver';
import type { BfsFoldTree } from './kinematicClosure';

function makeTwoFaceWeldModel() {
  const model = new OrigamiModel();
  const h1 = model.addVertex(0, 0);
  const h2 = model.addVertex(1, 0);
  const master = model.addVertex(0, 1);
  const slave = model.addVertex(0, -1);
  model.addFace([h1.id, h2.id, master.id], 'root');
  model.addFace([h2.id, h1.id, slave.id], 'moving');
  const hinge = model.addCrease(h1.id, h2.id, 'mountain');
  hinge.foldAngle = Math.PI;
  model.addCrease(h2.id, master.id, 'border');
  model.addCrease(master.id, h1.id, 'border');
  model.addCrease(h1.id, slave.id, 'border');
  model.addCrease(slave.id, h2.id, 'border');
  const weld = model.addClosedLoopWeld(master.id, slave.id);
  if (!weld) throw new Error('Could not create test weld.');
  return { model, h1, h2, master, slave, weld };
}

describe('joint rigid-face closure solver', () => {
  it('recovers a valid rigid closure from a perturbed two-panel seed', () => {
    const { model, h1, h2, master, slave, weld } = makeTwoFaceWeldModel();
    const root = new THREE.Matrix4();
    const moving = new THREE.Matrix4()
      .makeTranslation(0.1, -0.08, 0.15)
      .multiply(new THREE.Matrix4().makeRotationX(0.18))
      .multiply(new THREE.Matrix4().makeRotationX(Math.PI));
    const tree: BfsFoldTree = {
      rootFaceId: 'root',
      parent: new Map([['moving', {
        parentFaceId: 'root',
        v1: h1.id,
        v2: h2.id,
        creaseId: 'hinge',
        foldAngle: Math.PI,
      }]]),
      children: new Map([['root', ['moving']], ['moving', []]]),
      transforms: new Map([['root', root], ['moving', moving]]),
      vertexFace: new Map([
        [h1.id, 'root'],
        [h2.id, 'root'],
        [master.id, 'root'],
        [slave.id, 'moving'],
      ]),
      hinges: [{
        faceAId: 'root',
        faceBId: 'moving',
        creaseId: 'hinge',
        v1: h1.id,
        v2: h2.id,
        foldAngle: Math.PI,
      }],
    };

    const result = solveRigidClosure(model, tree, [weld]);

    expect(result.diagnostics.status, JSON.stringify({ diagnostics: result.diagnostics, audit: result.audit }))
      .toBe('converged');
    expect(result.diagnostics.finalResidualNorm).toBeLessThan(result.diagnostics.initialResidualNorm);
    expect(result.audit.status).toBe('measured-constraints-satisfied');
    expect(result.audit.maxWeldGap).toBeLessThanOrEqual(result.audit.weldTolerance);
    expect(result.audit.maxHingeResidual).toBeLessThanOrEqual(result.audit.hingeAngleTolerance);
    expect(result.audit.maxSharedVertexGap).toBeLessThanOrEqual(result.audit.weldTolerance);
    expect(tree.transforms.get('moving')).toBe(moving);
  });

  it('uses the joint solver on the normal fold path and independently verifies the result', () => {
    const { model } = makeTwoFaceWeldModel();

    const folded = foldTo3DCore(model, 1, { useExactFoldAngles: true });

    expect(folded.closureSolve?.status, JSON.stringify(folded.closureSolve)).toBe('converged');
    expect(folded.closureAudit?.status).toBe('measured-constraints-satisfied');
  });

  it('does not trade hinge error for a closed weld on an incompatible loop', () => {
    const { model, h1, h2, master, slave, weld } = makeTwoFaceWeldModel();
    const impossible = model.clone();
    impossible.getVertex(slave.id)!.y = -2;
    const tree: BfsFoldTree = {
      rootFaceId: 'root',
      parent: new Map([['moving', {
        parentFaceId: 'root',
        v1: h1.id,
        v2: h2.id,
        creaseId: 'hinge',
        foldAngle: Math.PI,
      }]]),
      children: new Map([['root', ['moving']], ['moving', []]]),
      transforms: new Map([
        ['root', new THREE.Matrix4()],
        ['moving', new THREE.Matrix4().makeRotationX(Math.PI)],
      ]),
      vertexFace: new Map([
        [h1.id, 'root'],
        [h2.id, 'root'],
        [master.id, 'root'],
        [slave.id, 'moving'],
      ]),
      hinges: [{
        faceAId: 'root',
        faceBId: 'moving',
        creaseId: 'hinge',
        v1: h1.id,
        v2: h2.id,
        foldAngle: Math.PI,
      }],
    };

    const result = solveRigidClosure(impossible, tree, [impossible.closedLoopWelds.get(weld.id)!]);

    expect(result.diagnostics.status).not.toBe('converged');
    expect(result.audit.status).toBe('failed');
    expect(result.audit.maxHingeResidual).toBeLessThanOrEqual(result.audit.hingeAngleTolerance);
    expect(result.audit.maxWeldGap).toBeGreaterThan(result.audit.weldTolerance);
  });
});
