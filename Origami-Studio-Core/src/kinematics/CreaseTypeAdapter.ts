import type { CreaseType as EngineCreaseType } from '../topology/HalfEdge';
import type { CreaseType as UiCreaseType } from '../origami/types';

/**
 * Bridge between the zero-dependency engine crease types and the richer UI /
 * authoring types used in the existing studio.
 *
 * Engine: 'mountain' | 'valley' | 'boundary'
 * UI:     'mountain' | 'valley' | 'border' | 'cut'
 */

export function engineToUiCreaseType(type: EngineCreaseType): UiCreaseType {
  if (type === 'boundary') return 'border';
  return type;
}

/**
 * Maps a UI crease tag back into engine space. Both 'border' and 'cut' are
 * treated as kinematic boundaries; they are not driven by closure solvers and
 * never carry a dihedral angle.
 */
export function uiToEngineCreaseType(
  type: UiCreaseType,
): EngineCreaseType | null {
  if (type === 'mountain' || type === 'valley') return type;
  if (type === 'border' || type === 'cut') return 'boundary';
  return null;
}

