import { OrigamiModel } from './OrigamiModel';

/** Translate every vertex in a pattern layer (group move for closed modules). */
export function translateLayer(
  model: OrigamiModel,
  layerId: string,
  dx: number,
  dy: number,
): void {
  const layer = model.getLayer(layerId);
  if (!layer || layer.locked) return;
  for (const vid of layer.vertexIds) {
    const v = model.getVertex(vid);
    if (v) model.setVertexPosition(vid, v.x + dx, v.y + dy);
  }
}

export function layerCentroid(
  model: OrigamiModel,
  layerId: string,
): { x: number; y: number } | null {
  const layer = model.getLayer(layerId);
  if (!layer || layer.vertexIds.length === 0) return null;
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (const vid of layer.vertexIds) {
    const v = model.getVertex(vid);
    if (!v) continue;
    sx += v.x;
    sy += v.y;
    n++;
  }
  if (n === 0) return null;
  return { x: sx / n, y: sy / n };
}
