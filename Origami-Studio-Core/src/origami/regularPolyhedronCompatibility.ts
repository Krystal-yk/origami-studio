export interface RegularPolyhedronFaceFit {
  unitCount: number;
  faceSideCount: number;
  vertexValence: number;
  qPointStep: number;
}

export function listRegularPolyhedronFaceFits(qPointCount: number): RegularPolyhedronFaceFit[] {
  if (!Number.isInteger(qPointCount) || qPointCount < 3) return [];

  const fits: RegularPolyhedronFaceFit[] = [];
  for (let faceSideCount = 3; faceSideCount <= qPointCount; faceSideCount++) {
    if (qPointCount % faceSideCount !== 0) continue;
    for (let vertexValence = 3; vertexValence < (2 * faceSideCount) / (faceSideCount - 2); vertexValence++) {
      const denominator = 2 * faceSideCount + 2 * vertexValence - faceSideCount * vertexValence;
      if (denominator <= 0) continue;
      const faceCount = (4 * vertexValence) / denominator;
      if (!Number.isInteger(faceCount)) continue;
      fits.push({
        unitCount: faceCount,
        faceSideCount,
        vertexValence,
        qPointStep: qPointCount / faceSideCount,
      });
    }
  }
  return fits.sort((a, b) =>
    a.unitCount - b.unitCount
    || a.faceSideCount - b.faceSideCount
    || a.vertexValence - b.vertexValence);
}

export function findRegularPolyhedronFaceFit(
  unitCount: number,
  qPointCount: number,
): RegularPolyhedronFaceFit | null {
  return listRegularPolyhedronFaceFits(qPointCount)
    .find((fit) => fit.unitCount === unitCount) ?? null;
}
