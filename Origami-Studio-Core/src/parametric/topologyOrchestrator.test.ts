import { describe, expect, it } from 'vitest';
import { previewSphericalValency } from './MultiUnitAssembler';
import { allocationAssembly, orchestrateTopology } from './topologyOrchestrator';

describe('topology orchestrator / unit allocator', () => {
  it('previews Euler valency and injects pentagons only at 5-valent vertices', () => {
    const two = previewSphericalValency(2);
    const eight = previewSphericalValency(8);
    const twelve = previewSphericalValency(12);
    const twenty = previewSphericalValency(20);
    expect(two.injectPentagonalAtVertices).toBe(false);
    expect(eight.vertexValence).toBe(4);
    expect(eight.injectPentagonalAtVertices).toBe(false);
    expect(twelve.faceSides).toBe(5);
    expect(twelve.faceUnitKind).toBe('pentagonal');
    expect(twelve.injectPentagonalAtVertices).toBe(false);
    expect(twenty.chi).toBe(2);
    expect(twenty.vertexValence).toBe(5);
    expect(twenty.fiveValentVertexCount).toBe(12);
    expect(twenty.injectPentagonalAtVertices).toBe(true);
  });

  it('does not add pentagonal units unless heterogeneous topology is requested', () => {
    const triangularPlan = orchestrateTopology(20);
    expect(triangularPlan.injectedPentagons).toBe(false);
    expect(triangularPlan.triangularCount).toBe(20);
    expect(triangularPlan.pentagonalCount).toBe(0);
    expect(triangularPlan.vertexFaceBonds).toHaveLength(0);
    expect(triangularPlan.triangleTriangleAdjacencies).toBe(30);

    const plan = orchestrateTopology(20, { injectPentagons: true });
    expect(plan.injectedPentagons).toBe(true);
    expect(plan.triangularCount).toBe(20);
    expect(plan.pentagonalCount).toBe(12);
    expect(plan.vertexFaceBonds).toHaveLength(60);
    expect(plan.triangleTriangleAdjacencies).toBe(0);
    expect(plan.vertexFaceBonds.every((b) => b.faceA.startsWith('a') && b.vertexA.startsWith('a'))).toBe(true);
    expect(plan.vertexFaceBonds.every((b) => b.faceB.startsWith('b') && b.vertexB.startsWith('b'))).toBe(true);
    expect(plan.units.filter((u) => u.role === 'vertex').every((u) => u.kind === 'pentagonal')).toBe(true);
    const assembly = allocationAssembly(plan);
    expect(assembly.pentagonalCount).toBe(12);
    expect(assembly.triangularCount).toBe(20);
    const eight = orchestrateTopology(8);
    expect(eight.injectedPentagons).toBe(false);
    expect(eight.pentagonalCount).toBe(0);
    expect(eight.triangularCount).toBe(8);
  });
});
