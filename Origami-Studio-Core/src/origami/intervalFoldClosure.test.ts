import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { foldTo3DCore } from './foldTo3D';
import {
  diagnoseIntervalFoldSystem,
  evaluateIntervalFoldClosure,
} from './intervalFoldClosure';
import { interval } from './intervalCertification';

describe('interval fold closure evaluation', () => {
  it('encloses the measured closure residuals using the fold tree topology', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    model.addFace([a.id, b.id, c.id], 'f1');
    model.addFace([a.id, b.id, d.id], 'f2');
    model.addFace([b.id, c.id, d.id], 'f3');
    const creaseIds = [
      model.addCrease(a.id, b.id, 'mountain', 0, 'ab').id,
      model.addCrease(b.id, c.id, 'mountain', 0, 'bc').id,
      model.addCrease(c.id, a.id, 'mountain', 0, 'ca').id,
      model.addCrease(b.id, d.id, 'mountain', 0, 'bd').id,
      model.addCrease(d.id, a.id, 'mountain', 0, 'da').id,
      model.addCrease(c.id, d.id, 'mountain', 0, 'cd').id,
    ];
    const angle = 0.37;
    const overrides = new Map(creaseIds.map((id) => [id, angle]));
    const fold = foldTo3DCore(model, 1, {
      useExactFoldAngles: true,
      solveWeldClosure: false,
      includeMesh: false,
      creaseAngleOverrides: overrides,
    });
    const evaluation = evaluateIntervalFoldClosure({
      model,
      fold,
      groups: [{ id: 'all', creaseIds }],
      driverGroupId: 'all',
      driverAngle: interval(angle - 1e-5, angle + 1e-5),
      dependentAngleBoxes: new Map(),
    });

    expect(evaluation.dependentGroupIds).toEqual([]);
    expect(evaluation.residuals).toHaveLength(fold.closureAudit!.residualComponents.length);
    expect(evaluation.cycleClosures).toHaveLength(fold.closureAudit!.fundamentalCycles.length);
    for (const [index, cycleClosure] of evaluation.cycleClosures.entries()) {
      const cycle = fold.closureAudit!.fundamentalCycles[index]!;
      expect(cycleClosure.cycleId).toBe(cycle.id);
      expect(cycleClosure.closingCreaseId).toBe(cycle.closingCreaseId);
      expect(cycleClosure.facePath).toEqual(cycle.facePath);
      expect(cycleClosure.translationResidual).toHaveLength(3);
      expect(cycleClosure.rotationResidual).toHaveLength(3);
      expect(cycleClosure.translationJacobian.every((row) => row.length === 0)).toBe(true);
      expect(cycleClosure.rotationJacobian.every((row) => row.length === 0)).toBe(true);
      expect(cycleClosure.rotationBranchMargin.lower).toBeGreaterThan(0);
    }
    for (const [index, component] of fold.closureAudit!.residualComponents.entries()) {
      const expected = component.kind === 'non-tree-hinge-angle'
        ? Math.sin(component.value)
        : component.value;
      const enclosure = evaluation.residuals[index]!;
      expect(enclosure.lower, `lower bound for ${JSON.stringify(component)}`).toBeLessThanOrEqual(expected);
      expect(enclosure.upper, `upper bound for ${JSON.stringify(component)}`).toBeGreaterThanOrEqual(expected);
    }
    expect(evaluation.jacobian.every((row) => row.length === 0)).toBe(true);

    const diagnostics = diagnoseIntervalFoldSystem({
      model,
      fold,
      groups: [
        { id: 'drive', creaseIds: [creaseIds[0]!] },
        { id: 'dependent', creaseIds: creaseIds.slice(1) },
      ],
      driverGroupId: 'drive',
      driverAngle: interval(angle - 1e-5, angle + 1e-5),
      dependentAngleBoxes: new Map([['dependent', interval(angle - 1e-5, angle + 1e-5)]]),
    });
    expect(diagnostics.unknownCount).toBe(1);
    expect(diagnostics.constraintCount).toBe(fold.closureAudit!.residualComponents.length);
    expect(diagnostics.structuralIdentityIndices.length).toBeGreaterThan(0);
    expect(diagnostics.constraintAssessments.filter((assessment) =>
      assessment.disposition === 'structurally-proved').map((assessment) => assessment.index))
      .toEqual(diagnostics.structuralIdentityIndices);
    expect(diagnostics.constraintAssessments.filter((assessment) =>
      assessment.disposition === 'unverified').map((assessment) => assessment.index))
      .toEqual(diagnostics.canonicalOmittedConstraintIndices
        .map((index) => diagnostics.canonicalEquations[index]!.legacyResidualIndex)
        .filter((index): index is number => index !== undefined));
    expect(diagnostics.constraintAssessments.some((assessment) =>
      assessment.disposition === 'cycle-derived'
      && assessment.proof?.kind === 'fundamental-cycle-compatibility')).toBe(true);
    for (const assessment of diagnostics.constraintAssessments.filter((entry) =>
      entry.disposition === 'cycle-derived')) {
      expect(assessment.proof?.kind).toBe('fundamental-cycle-compatibility');
      if (assessment.proof?.kind === 'fundamental-cycle-compatibility') {
        expect(assessment.proof.cycleIds.length).toBeGreaterThan(0);
        expect(assessment.proof.cycleIds.every((cycleId) =>
          fold.closureAudit!.fundamentalCycles.some((cycle) => cycle.id === cycleId))).toBe(true);
      }
    }
    expect(diagnostics.constraintAssessments
      .filter((assessment) => assessment.kind === 'non-tree-hinge-angle')
      .every((assessment) => assessment.disposition === 'cycle-derived')).toBe(true);
    expect(diagnostics.constraintAssessments
      .filter((assessment) => assessment.disposition === 'candidate-selected')
      .every((assessment) => assessment.proof === undefined)).toBe(true);
    expect(diagnostics.effectiveConstraintCount).toBeLessThan(diagnostics.constraintCount);
    expect(diagnostics.intervalResiduals).toHaveLength(diagnostics.constraintCount);
    expect(diagnostics.intervalJacobian).toHaveLength(diagnostics.constraintCount);
    expect(diagnostics.intervalJacobian.every((row) => row.length === diagnostics.unknownCount)).toBe(true);
    expect(diagnostics.selectedConstraintIndices).toHaveLength(diagnostics.numericalRank);
    expect(diagnostics.fundamentalCycleCount).toBe(fold.closureAudit!.fundamentalCycles.length);
    expect(diagnostics.cycleConstraintCount).toBe(diagnostics.fundamentalCycleCount * 6);
    expect(diagnostics.cycleResiduals).toHaveLength(diagnostics.cycleConstraintCount);
    expect(diagnostics.cycleCenterResiduals).toHaveLength(diagnostics.cycleConstraintCount);
    expect(diagnostics.cycleJacobian).toHaveLength(diagnostics.cycleConstraintCount);
    expect(diagnostics.cycleJacobian.every((row) => row.length === diagnostics.unknownCount)).toBe(true);
    expect(diagnostics.cycleSelectedConstraintIndices).toHaveLength(diagnostics.cycleNumericalRank);
    expect(diagnostics.cycleOmittedConstraintIndices).toHaveLength(
      diagnostics.cycleConstraintCount - diagnostics.cycleSelectedConstraintIndices.length,
    );
    expect(diagnostics.canonicalConstraintCount).toBe(
      diagnostics.canonicalEquations.length,
    );
    expect(diagnostics.canonicalEquations.filter((equation) =>
      equation.kind === 'fundamental-cycle-translation'
      || equation.kind === 'fundamental-cycle-rotation')).toHaveLength(diagnostics.cycleConstraintCount);
    expect(diagnostics.canonicalEquations.some((equation) =>
      equation.kind === 'fallback-hinge-angle')).toBe(false);
    expect(diagnostics.canonicalResiduals).toHaveLength(diagnostics.canonicalConstraintCount);
    expect(diagnostics.canonicalCenterResiduals).toHaveLength(diagnostics.canonicalConstraintCount);
    expect(diagnostics.canonicalJacobian).toHaveLength(diagnostics.canonicalConstraintCount);
    expect(diagnostics.canonicalJacobian.every((row) => row.length === diagnostics.unknownCount)).toBe(true);
    expect(diagnostics.canonicalSelectedConstraintIndices).toHaveLength(diagnostics.canonicalNumericalRank);
    expect(diagnostics.canonicalOmittedConstraintIndices).toHaveLength(
      diagnostics.canonicalConstraintCount - diagnostics.canonicalSelectedConstraintIndices.length,
    );
    expect(diagnostics.omittedConstraintIndices).toHaveLength(
      diagnostics.effectiveConstraintCount - diagnostics.selectedConstraintIndices.length,
    );
  });

  it('encloses identity holonomy for a flat pose and exposes derivatives per cycle', () => {
    const model = new OrigamiModel();
    const a = model.addVertex(0, 0);
    const b = model.addVertex(2, 0);
    const c = model.addVertex(1, 2);
    const d = model.addVertex(1, -0.5);
    model.addFace([a.id, b.id, c.id], 'f1');
    model.addFace([a.id, b.id, d.id], 'f2');
    model.addFace([b.id, c.id, d.id], 'f3');
    const creaseIds = [
      model.addCrease(a.id, b.id, 'mountain', 0, 'ab').id,
      model.addCrease(b.id, c.id, 'mountain', 0, 'bc').id,
      model.addCrease(c.id, a.id, 'mountain', 0, 'ca').id,
      model.addCrease(b.id, d.id, 'mountain', 0, 'bd').id,
      model.addCrease(d.id, a.id, 'mountain', 0, 'da').id,
      model.addCrease(c.id, d.id, 'mountain', 0, 'cd').id,
    ];
    const fold = foldTo3DCore(model, 1, {
      useExactFoldAngles: true,
      solveWeldClosure: false,
      includeMesh: false,
      creaseAngleOverrides: new Map(creaseIds.map((id) => [id, 0])),
    });
    const evaluation = evaluateIntervalFoldClosure({
      model,
      fold,
      groups: [
        { id: 'drive', creaseIds: [creaseIds[0]!] },
        { id: 'dependent', creaseIds: creaseIds.slice(1) },
      ],
      driverGroupId: 'drive',
      driverAngle: interval(-1e-8, 1e-8),
      dependentAngleBoxes: new Map([['dependent', interval(-1e-8, 1e-8)]]),
    });

    expect(evaluation.cycleClosures.length).toBeGreaterThan(0);
    for (const cycleClosure of evaluation.cycleClosures) {
      for (const residual of [...cycleClosure.translationResidual, ...cycleClosure.rotationResidual]) {
        expect(residual.lower).toBeLessThanOrEqual(0);
        expect(residual.upper).toBeGreaterThanOrEqual(0);
      }
      expect(cycleClosure.translationJacobian).toHaveLength(3);
      expect(cycleClosure.rotationJacobian).toHaveLength(3);
      expect(cycleClosure.translationJacobian.every((row) => row.length === 1)).toBe(true);
      expect(cycleClosure.rotationJacobian.every((row) => row.length === 1)).toBe(true);
      expect(cycleClosure.rotationBranchMargin.lower).toBeGreaterThan(0);
    }

    const driverAngle = 0.15;
    const dependentAngle = 0.22;
    const step = 1e-5;
    const atDependentAngle = (angle: number) => evaluateIntervalFoldClosure({
      model,
      fold,
      groups: [
        { id: 'drive', creaseIds: [creaseIds[0]!] },
        { id: 'dependent', creaseIds: creaseIds.slice(1) },
      ],
      driverGroupId: 'drive',
      driverAngle: interval(driverAngle),
      dependentAngleBoxes: new Map([['dependent', interval(angle)]]),
    });
    const center = atDependentAngle(dependentAngle);
    const lower = atDependentAngle(dependentAngle - step);
    const upper = atDependentAngle(dependentAngle + step);
    for (let cycleIndex = 0; cycleIndex < center.cycleClosures.length; cycleIndex++) {
      const centerCycle = center.cycleClosures[cycleIndex]!;
      const lowerCycle = lower.cycleClosures[cycleIndex]!;
      const upperCycle = upper.cycleClosures[cycleIndex]!;
      for (let component = 0; component < 3; component++) {
        const translationDifference =
          (upperCycle.translationResidual[component].lower
            + upperCycle.translationResidual[component].upper
            - lowerCycle.translationResidual[component].lower
            - lowerCycle.translationResidual[component].upper) / (4 * step);
        const rotationDifference =
          (upperCycle.rotationResidual[component].lower
            + upperCycle.rotationResidual[component].upper
            - lowerCycle.rotationResidual[component].lower
            - lowerCycle.rotationResidual[component].upper) / (4 * step);
        const translationDerivative = centerCycle.translationJacobian[component]![0]!;
        const rotationDerivative = centerCycle.rotationJacobian[component]![0]!;
        expect(translationDerivative.lower - 1e-4).toBeLessThanOrEqual(translationDifference);
        expect(translationDerivative.upper + 1e-4).toBeGreaterThanOrEqual(translationDifference);
        expect(rotationDerivative.lower - 1e-4).toBeLessThanOrEqual(rotationDifference);
        expect(rotationDerivative.upper + 1e-4).toBeGreaterThanOrEqual(rotationDifference);
      }
    }
  });
});
