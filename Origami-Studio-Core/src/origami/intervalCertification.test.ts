import { describe, expect, it } from 'vitest';
import {
  certifyIsolatedRoot,
  certifyParametricRootBranch,
  interval,
  intervalAdd,
  intervalContainsZero,
  intervalCos,
  intervalDivide,
  intervalAtan,
  intervalMultiply,
  intervalSin,
  intervalSqrt,
  intervalSquare,
  intervalSubtract,
} from './intervalCertification';

describe('outward interval arithmetic', () => {
  it('encloses arithmetic and trigonometric values', () => {
    const a = interval(0.1, 0.2);
    const b = interval(0.3, 0.4);
    const sum = intervalAdd(a, b);
    const difference = intervalSubtract(a, b);
    const product = intervalMultiply(a, b);
    const quotient = intervalDivide(a, b);

    expect(sum.lower).toBeLessThanOrEqual(0.4);
    expect(sum.upper).toBeGreaterThanOrEqual(0.6);
    expect(difference.lower).toBeLessThanOrEqual(-0.3);
    expect(difference.upper).toBeGreaterThanOrEqual(-0.1);
    expect(product.lower).toBeLessThanOrEqual(0.03);
    expect(product.upper).toBeGreaterThanOrEqual(0.08);
    expect(quotient.lower).toBeLessThanOrEqual(0.25);
    expect(quotient.upper).toBeGreaterThanOrEqual(2 / 3);
    const square = intervalSquare(interval(-2, 3));
    expect(square.lower).toBe(0);
    expect(square.upper).toBeGreaterThanOrEqual(9);
    const sqrt = intervalSqrt(interval(2, 9));
    expect(sqrt.lower).toBeLessThanOrEqual(Math.sqrt(2));
    expect(sqrt.upper).toBeGreaterThanOrEqual(3);

    const sine = intervalSin(interval(0.2, 0.3));
    const cosine = intervalCos(interval(0.2, 0.3));
    expect(sine.lower).toBeLessThanOrEqual(Math.sin(0.2));
    expect(sine.upper).toBeGreaterThanOrEqual(Math.sin(0.3));
    expect(cosine.lower).toBeLessThanOrEqual(Math.cos(0.3));
    expect(cosine.upper).toBeGreaterThanOrEqual(Math.cos(0.2));
    expect(intervalContainsZero(intervalSin(interval(3.2, 3.3)))).toBe(true);
    for (const value of [-Number.MAX_VALUE, -10, -1, -0.2, 0, 0.7, 4, Number.MAX_VALUE]) {
      const enclosure = intervalAtan(interval(value));
      expect(enclosure.lower).toBeLessThanOrEqual(Math.atan(value));
      expect(enclosure.upper).toBeGreaterThanOrEqual(Math.atan(value));
    }
  });

  it('rejects division across zero', () => {
    expect(() => intervalDivide(interval(1), interval(-1, 1))).toThrow(/zero/);
  });
});

describe('Krawczyk root certification', () => {
  it('certifies a unique isolated scalar root', () => {
    const result = certifyIsolatedRoot(
      [interval(0.9, 1.1)],
      [1],
      [interval(0)],
      [interval(-0.19, 0.21)],
      [[interval(1.8, 2.2)]],
      [[0.5]],
    );
    expect(result.status).toBe('certified-unique');
    expect(result.krawczykImage?.[0]?.lower).toBeGreaterThan(0.9);
    expect(result.krawczykImage?.[0]?.upper).toBeLessThan(1.1);
  });

  it('uses interval elimination for systems larger than eight variables', () => {
    const dimension = 9;
    const result = certifyIsolatedRoot(
      Array.from({ length: dimension }, () => interval(-0.1, 0.1)),
      Array.from({ length: dimension }, () => 0),
      Array.from({ length: dimension }, () => interval(0)),
      Array.from({ length: dimension }, () => interval(-0.1, 0.1)),
      Array.from({ length: dimension }, (_, row) =>
        Array.from({ length: dimension }, (_, column) =>
          interval(row === column ? 1 : 0))),
      Array.from({ length: dimension }, (_, row) =>
        Array.from({ length: dimension }, (_, column) =>
          Number(row === column))),
    );
    expect(result.status).toBe('certified-unique');
  });

  it('certifies emptiness only when a full-box residual excludes zero', () => {
    const result = certifyIsolatedRoot(
      [interval(-1, 1)],
      [0],
      [interval(4)],
      [interval(4, 6)],
      [[interval(1)]],
      [[1]],
    );
    expect(result.status).toBe('certified-empty');
  });

  it('rejects malformed root enclosures before attempting exclusion', () => {
    const result = certifyIsolatedRoot(
      [interval(-1, 1)],
      [0],
      [interval(4)],
      [interval(4, 6), interval(8, 9)],
      [[interval(1)]],
      [[1]],
    );
    expect(result.status).toBe('unresolved');
    expect(result.reason).toContain('matching dimensions');
  });

  it('certifies a unique branch uniformly over a parameter interval', () => {
    const result = certifyParametricRootBranch(
      [interval(0.9, 1.1)],
      [1],
      [interval(-0.1, 0.1)],
      [interval(-0.29, 0.31)],
      [[interval(1.8, 2.2)]],
      [[0.5]],
    );
    expect(result.status).toBe('certified-unique');
  });

  it('does not promote a singular candidate box to a root certificate', () => {
    const result = certifyIsolatedRoot(
      [interval(-0.1, 0.1)],
      [0],
      [interval(0)],
      [interval(0, 0.01)],
      [[interval(-0.2, 0.2)]],
      [[1]],
    );
    expect(result.status).toBe('singular-or-branch-point');
  });

  it('leaves overdetermined systems unresolved until constraints are reduced safely', () => {
    const result = certifyIsolatedRoot(
      [interval(0.9, 1.1)],
      [1],
      [interval(0), interval(0)],
      [interval(-0.1, 0.1), interval(-0.1, 0.1)],
      [[interval(1.8, 2.2)], [interval(1.8, 2.2)]],
      [[0.5]],
    );
    expect(result.status).toBe('unresolved');
    expect(result.reason).toContain('square system');
  });
});
