import { FoldResult } from './foldTo3D';

/** Line segment pairs (xyz xyz...) for edges of triangles belonging to colliding faces. */
export function buildCollisionEdgeLines(
  fold: FoldResult,
  collisionFaceIds: Set<string>,
): Float32Array {
  const pos = fold.positions;
  const idx = fold.indices;
  const edgeSet = new Set<string>();
  const lines: number[] = [];

  for (const fr of fold.faceRanges) {
    if (!collisionFaceIds.has(fr.faceId)) continue;
    const end = fr.start + fr.count;
    for (let t = fr.start; t < end; t += 3) {
      const tri = [idx[t], idx[t + 1], idx[t + 2]];
      const es: [number, number][] = [
        [Math.min(tri[0], tri[1]), Math.max(tri[0], tri[1])],
        [Math.min(tri[1], tri[2]), Math.max(tri[1], tri[2])],
        [Math.min(tri[0], tri[2]), Math.max(tri[0], tri[2])],
      ];
      for (const [a, b] of es) {
        const key = `${a}_${b}`;
        if (edgeSet.has(key)) continue;
        edgeSet.add(key);
        lines.push(
          pos[a * 3],
          pos[a * 3 + 1],
          pos[a * 3 + 2],
          pos[b * 3],
          pos[b * 3 + 1],
          pos[b * 3 + 2],
        );
      }
    }
  }
  return new Float32Array(lines);
}
