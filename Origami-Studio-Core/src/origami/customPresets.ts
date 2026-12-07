import { OrigamiModel } from './OrigamiModel';
import { CreaseType, PointAssemblyTemplate, Vertex } from './types';
import { rebuildFaces } from './facetDetection';

export interface PresetCrease {
  v1: number;
  v2: number;
  type: CreaseType;
  foldAngle: number;
  assemblyBoundary?: boolean;
  patternBoundary?: boolean;
}

export interface CustomPreset {
  id: string;
  name: string;
  /** Vertex positions in local frame (centroid at origin). */
  vertices: { x: number; y: number; qPointOrder?: number }[];
  creases: PresetCrease[];
  assemblyPointCount?: number;
  assemblyPointTemplate?: PointAssemblyTemplate;
  assemblyContactPairing?: OrigamiModel['assemblyContactPairing'];
}

const STORAGE_KEY = 'origami-studio-custom-presets';

export function loadCustomPresets(): CustomPreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as CustomPreset[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveCustomPresets(presets: CustomPreset[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(presets));
}

export function capturePresetFromModel(
  model: OrigamiModel,
  creaseIds: string[],
  vertexIds: string[],
  name: string,
): CustomPreset | null {
  const vSet = new Set(vertexIds);
  for (const cid of creaseIds) {
    const c = model.getCrease(cid);
    if (c) {
      vSet.add(c.v1);
      vSet.add(c.v2);
    }
  }
  if (vSet.size < 2) return null;

  const verts = [...vSet]
    .map((id) => model.getVertex(id))
    .filter(Boolean) as Vertex[];
  if (verts.length < 2) return null;

  let cx = 0;
  let cy = 0;
  for (const v of verts) {
    cx += v.x;
    cy += v.y;
  }
  cx /= verts.length;
  cy /= verts.length;

  const index = new Map<string, number>();
  const localVerts = verts.map((v, i) => {
    index.set(v.id, i);
    const qMatch = v.rimRole?.match(/^q(\d+)$/);
    return {
      x: v.x - cx,
      y: v.y - cy,
      ...(qMatch ? { qPointOrder: Number(qMatch[1]) } : {}),
    };
  });

  const creaseSet = new Set(creaseIds);
  for (const c of model.creases.values()) {
    if (index.has(c.v1) && index.has(c.v2)) creaseSet.add(c.id);
  }

  const creases: PresetCrease[] = [];
  for (const cid of creaseSet) {
    const c = model.getCrease(cid);
    if (!c) continue;
    const i1 = index.get(c.v1);
    const i2 = index.get(c.v2);
    if (i1 === undefined || i2 === undefined) continue;
    creases.push({
      v1: i1,
      v2: i2,
      type: c.type,
      foldAngle: c.foldAngle,
      assemblyBoundary: model.isAssemblyBoundaryCrease(c.id),
      patternBoundary: c.patternBoundary ?? false,
    });
  }

  return {
    id: `preset-${Date.now()}`,
    name,
    vertices: localVerts,
    creases,
    assemblyPointCount: model.assemblyPointCount,
    assemblyPointTemplate: model.assemblyPointTemplate,
    assemblyContactPairing: model.assemblyContactPairing
      ? {
          ...model.assemblyContactPairing,
          pointPairs: model.assemblyContactPairing.pointPairs?.map((pair) => ({ ...pair })),
        }
      : undefined,
  };
}

export function stampCustomPreset(
  model: OrigamiModel,
  preset: CustomPreset,
  at: { x: number; y: number },
): void {
  if (preset.assemblyPointCount != null) {
    for (const vertex of model.vertices.values()) {
      if (vertex.rimRole?.startsWith('q')) delete vertex.rimRole;
    }
    model.assemblyPointCount = preset.assemblyPointCount;
    model.assemblyPointTemplate = preset.assemblyPointTemplate;
    model.assemblyContactPairing = preset.assemblyContactPairing
      ? {
          ...preset.assemblyContactPairing,
          pointPairs: preset.assemblyContactPairing.pointPairs?.map((pair) => ({ ...pair })),
        }
      : undefined;
  }
  const hasBoundaryMetadata = preset.creases.some((crease) => crease.assemblyBoundary);
  if (hasBoundaryMetadata) model.setAssemblyBoundaryCreases([]);

  const idMap: string[] = [];
  for (const p of preset.vertices) {
    const v = model.findOrAddVertex(at.x + p.x, at.y + p.y, 1e-3);
    if (p.qPointOrder != null) v.rimRole = `q${p.qPointOrder}`;
    idMap.push(v.id);
  }
  for (const c of preset.creases) {
    const a = idMap[c.v1];
    const b = idMap[c.v2];
    if (a && b && a !== b) {
      const crease = model.addOrMergeCrease(a, b, c.type, c.foldAngle);
      crease.patternBoundary = c.patternBoundary ?? crease.patternBoundary;
      if (c.assemblyBoundary) {
        model.setAssemblyBoundaryCreases([
          ...(model.assemblyBoundaryCreaseIds ?? []),
          crease.id,
        ]);
      }
    }
  }
  rebuildFaces(model);
}
