import { describe, expect, it } from 'vitest';
import { OrigamiModel } from './OrigamiModel';
import { computeVertexAngleLabels } from './creaseAngle';

describe('vertex angle labels', () => {
  it('keeps label positions finite when incident creases include horizontal edges', () => {
    const model = new OrigamiModel();
    const pivot = model.addVertex(0, 0, 'pivot');
    const east = model.addVertex(4, 0, 'east');
    const northeast = model.addVertex(2, 2 * Math.sqrt(3), 'northeast');

    model.addCrease(pivot.id, east.id, 'mountain');
    model.addCrease(pivot.id, northeast.id, 'valley');

    const labels = computeVertexAngleLabels(model, pivot.id);

    expect(labels).toHaveLength(2);
    expect(labels.every((label) =>
      Number.isFinite(label.angleDeg)
      && Number.isFinite(label.bisector.x)
      && Number.isFinite(label.bisector.y),
    )).toBe(true);
  });
});
