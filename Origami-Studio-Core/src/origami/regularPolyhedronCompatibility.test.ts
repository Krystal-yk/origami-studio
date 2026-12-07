import { describe, expect, it } from 'vitest';
import {
  findRegularPolyhedronFaceFit,
  listRegularPolyhedronFaceFits,
} from './regularPolyhedronCompatibility';

describe('regular polyhedron face-count compatibility', () => {
  it('uses the q polygon or an evenly spaced divisor of its ordered q points', () => {
    expect(listRegularPolyhedronFaceFits(4)).toEqual([
      { unitCount: 6, faceSideCount: 4, vertexValence: 3, qPointStep: 1 },
    ]);
    expect(findRegularPolyhedronFaceFit(6, 4)).toMatchObject({
      faceSideCount: 4,
      vertexValence: 3,
    });
    expect(findRegularPolyhedronFaceFit(8, 4)).toBeNull();
    expect(findRegularPolyhedronFaceFit(12, 4)).toBeNull();
    expect(findRegularPolyhedronFaceFit(20, 4)).toBeNull();
  });

  it('recognizes the regular triangular and pentagonal face counts', () => {
    expect(listRegularPolyhedronFaceFits(3).map(({ unitCount, vertexValence }) => [
      unitCount,
      vertexValence,
    ])).toEqual([[4, 3], [8, 4], [20, 5]]);
    expect(findRegularPolyhedronFaceFit(12, 5)).toMatchObject({
      faceSideCount: 5,
      vertexValence: 3,
    });
  });

  it('rejects invalid q counts', () => {
    expect(listRegularPolyhedronFaceFits(0)).toEqual([]);
    expect(listRegularPolyhedronFaceFits(2)).toEqual([]);
    expect(listRegularPolyhedronFaceFits(3.5)).toEqual([]);
  });
});
