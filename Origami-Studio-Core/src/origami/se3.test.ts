import { describe, expect, it } from 'vitest';
import { jacobianSingularityReport, jacobianSingularValues } from './se3';

describe('large Jacobian singular values', () => {
  it('detects a dependent column without forming the normal matrix', () => {
    const size = 81;
    const jacobian = Array.from({ length: size }, (_, row) =>
      Array.from({ length: size }, (_, column) => row === column ? 1 : 0),
    );
    for (let row = 0; row < size; row++) jacobian[row][size - 1] = jacobian[row][size - 2];

    const report = jacobianSingularityReport(jacobian);
    const singularValues = jacobianSingularValues(jacobian);
    expect(singularValues).toHaveLength(size);
    expect(singularValues[0]).toBeCloseTo(Math.SQRT2, 12);
    expect(singularValues.at(-1)).toBeLessThan(1e-12);
    expect(report.rank).toBe(size - 1);
    expect(report.singular).toBe(true);
  });
});
