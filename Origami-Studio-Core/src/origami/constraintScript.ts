import { OrigamiModel } from './OrigamiModel';
import type { ConstraintKind, CreaseType } from './types';
import { rebuildFaces } from './facetDetection';
import { solveGeometricConstraints } from './constraintResiduals';

function nthVertex(model: OrigamiModel, index: number) {
  return Array.from(model.vertices.values())[index];
}

function nthCrease(model: OrigamiModel, index: number) {
  return Array.from(model.creases.values())[index];
}

function parseIndex(token: string): number | null {
  const t = token.trim().replace(/^[vc]/i, '');
  const n = parseInt(t, 10);
  return Number.isFinite(n) ? n : null;
}

function parseAngle(token: string): number | null {
  const t = token.trim().toLowerCase();
  if (t.endsWith('deg')) {
    const n = parseFloat(t.slice(0, -3));
    return Number.isFinite(n) ? (n * Math.PI) / 180 : null;
  }
  if (t.endsWith('rad')) {
    const n = parseFloat(t.slice(0, -3));
    return Number.isFinite(n) ? n : null;
  }
  const n = parseFloat(t);
  return Number.isFinite(n) ? n : null;
}

function addKind(
  model: OrigamiModel,
  kind: ConstraintKind,
  refs: string[],
  value?: number,
): string | null {
  if (refs.some((id) => !id)) return 'Constraint refers to a missing vertex or crease.';
  model.addConstraint(kind, refs, value);
  return null;
}

function handleLine(model: OrigamiModel, raw: string): string | null {
  const line = raw.trim();
  if (!line || line.startsWith('#') || line.startsWith('//')) return null;
  const parts = line.split(/[\s,()]+/).filter(Boolean);
  const cmd = parts[0]?.toLowerCase();
  if (!cmd) return null;

  if (cmd === 'distance' || cmd === 'distance2d') {
    const a = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const b = nthVertex(model, parseIndex(parts[2]) ?? -1);
    const len = parseFloat(parts[3]);
    if (!a || !b || !Number.isFinite(len)) return 'distance v_i v_j length';
    return addKind(model, 'distance2d', [a.id, b.id], len);
  }
  if (cmd === 'equal' || cmd === 'equallength') {
    const a = nthCrease(model, parseIndex(parts[1]) ?? -1);
    const b = nthCrease(model, parseIndex(parts[2]) ?? -1);
    if (!a || !b) return 'equal c_i c_j';
    return addKind(model, 'equalLength2d', [a.id, b.id]);
  }
  if (cmd === 'angle' || cmd === 'angle2d') {
    const p = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const a = nthVertex(model, parseIndex(parts[2]) ?? -1);
    const b = nthVertex(model, parseIndex(parts[3]) ?? -1);
    const deg = parseFloat(parts[4]);
    if (!p || !a || !b || !Number.isFinite(deg)) return 'angle v_pivot v_a v_b degrees';
    return addKind(model, 'angle2d', [p.id, a.id, b.id], deg);
  }
  if (cmd === 'parallel') {
    const a = nthCrease(model, parseIndex(parts[1]) ?? -1);
    const b = nthCrease(model, parseIndex(parts[2]) ?? -1);
    if (!a || !b) return 'parallel c_i c_j';
    return addKind(model, 'parallel2d', [a.id, b.id]);
  }
  if (cmd === 'coincident') {
    const a = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const b = nthVertex(model, parseIndex(parts[2]) ?? -1);
    if (!a || !b) return 'coincident v_i v_j';
    return addKind(model, 'coincident2d', [a.id, b.id]);
  }
  if (cmd === 'dihedral' || cmd === 'dihedral3d') {
    const cr = nthCrease(model, parseIndex(parts[1]) ?? -1);
    const rad = parseAngle(parts[2]);
    if (!cr || rad == null) return 'dihedral c_i 90deg';
    return addKind(model, 'dihedral3d', [cr.id], rad);
  }
  if (cmd === 'length3d') {
    const a = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const b = nthVertex(model, parseIndex(parts[2]) ?? -1);
    const len = parseFloat(parts[3]);
    if (!a || !b || !Number.isFinite(len)) return 'length3d v_i v_j length';
    return addKind(model, 'length3d', [a.id, b.id], len);
  }
  if (cmd === 'weld' || cmd === 'weld3d') {
    const a = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const b = nthVertex(model, parseIndex(parts[2]) ?? -1);
    if (!a || !b) return 'weld v_i v_j';
    return addKind(model, 'weld3d', [a.id, b.id]);
  }
  if (cmd === 'loop') {
    const ids = parts.slice(1).map((t) => nthVertex(model, parseIndex(t) ?? -1)?.id);
    if (ids.length < 3 || ids.some((id) => !id)) return 'loop v_i v_j v_k ...';
    for (let i = 0; i < ids.length; i++) {
      const a = ids[i]!;
      const b = ids[(i + 1) % ids.length]!;
      model.addCrease(a, b, 'border', 0);
    }
    for (let i = 1; i < ids.length; i++) {
      const c0 = [...model.creases.values()].find(
        (c) =>
          (c.v1 === ids[0] && c.v2 === ids[1]) || (c.v1 === ids[1] && c.v2 === ids[0]),
      );
      const ci = [...model.creases.values()].find(
        (c) =>
          (c.v1 === ids[i] && c.v2 === ids[(i + 1) % ids.length]) ||
          (c.v1 === ids[(i + 1) % ids.length] && c.v2 === ids[i]),
      );
      if (c0 && ci) model.addConstraint('equalLength2d', [c0.id, ci.id]);
    }
    return null;
  }
  if (cmd === 'addvertex') {
    const x = parseFloat(parts[1]);
    const y = parseFloat(parts[2]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return 'addVertex x y';
    model.addVertex(x, y);
    return null;
  }
  if (cmd === 'addcrease') {
    const v1 = nthVertex(model, parseIndex(parts[1]) ?? -1);
    const v2 = nthVertex(model, parseIndex(parts[2]) ?? -1);
    const type = (parts[3] as CreaseType) || 'mountain';
    if (!v1 || !v2) return 'addCrease v_i v_j mountain|valley|border|cut';
    model.addCrease(v1.id, v2.id, type, 0);
    return null;
  }
  return `Unknown command: ${cmd}`;
}

export function applyConstraintScript(model: OrigamiModel, source: string): string | null {
  const trimmed = source.trim();
  if (!trimmed) return 'Empty script.';
  const withoutComments = trimmed
    .split('\n')
    .filter((line) => {
      const t = line.trim();
      return t.length > 0 && !t.startsWith('#') && !t.startsWith('//');
    })
    .join('\n')
    .trim();

  if (withoutComments.startsWith('{')) {
    try {
      const spec = JSON.parse(withoutComments) as {
        constraints?: {
          kind: ConstraintKind;
          a?: number;
          b?: number;
          pivot?: number;
          crease?: number;
          length?: number;
          degrees?: number;
        }[];
      };
      if (!Array.isArray(spec.constraints)) {
        return 'JSON must include a "constraints" array.';
      }
      for (const item of spec.constraints) {
        if (item.kind === 'distance2d' && item.a != null && item.b != null) {
          const va = nthVertex(model, item.a);
          const vb = nthVertex(model, item.b);
          if (va && vb) model.addConstraint('distance2d', [va.id, vb.id], item.length);
        } else if (item.kind === 'dihedral3d' && item.crease != null) {
          const cr = nthCrease(model, item.crease);
          if (cr) {
            const rad = item.degrees != null ? (item.degrees * Math.PI) / 180 : item.length;
            model.addConstraint('dihedral3d', [cr.id], rad);
          }
        } else if (item.kind === 'weld3d' && item.a != null && item.b != null) {
          const va = nthVertex(model, item.a);
          const vb = nthVertex(model, item.b);
          if (va && vb) model.addConstraint('weld3d', [va.id, vb.id]);
        } else if (item.kind === 'length3d' && item.a != null && item.b != null) {
          const va = nthVertex(model, item.a);
          const vb = nthVertex(model, item.b);
          if (va && vb) model.addConstraint('length3d', [va.id, vb.id], item.length);
        } else if (item.kind === 'equalLength2d' && item.a != null && item.b != null) {
          const ca = nthCrease(model, item.a);
          const cb = nthCrease(model, item.b);
          if (ca && cb) model.addConstraint('equalLength2d', [ca.id, cb.id]);
        }
      }
    } catch (err: unknown) {
      return err instanceof Error ? err.message : 'Invalid JSON.';
    }
  } else {
    for (const line of withoutComments.split('\n')) {
      const err = handleLine(model, line);
      if (err) return err;
    }
  }

  const report = solveGeometricConstraints(model);
  rebuildFaces(model);
  if (report.status === 'failed' || report.status === 'conflict') return report.message;
  return null;
}
