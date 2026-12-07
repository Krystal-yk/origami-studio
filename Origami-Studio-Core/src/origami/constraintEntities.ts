import { OrigamiModel } from './OrigamiModel';
import type { UserConstraint } from './types';
import { addFoldCoincidence } from './closure';

function vertex(model: OrigamiModel, id: string) {
  return model.getVertex(id);
}

function crease(model: OrigamiModel, id: string) {
  return model.getCrease(id);
}

function movePair(
  a: { x: number; y: number },
  b: { x: number; y: number },
  target: number,
) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-9 || !Number.isFinite(target)) return;
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const ux = dx / len;
  const uy = dy / len;
  const h = target / 2;
  a.x = mx - ux * h;
  a.y = my - uy * h;
  b.x = mx + ux * h;
  b.y = my + uy * h;
}

function applyDistance2d(model: OrigamiModel, c: UserConstraint) {
  const a = vertex(model, c.refs[0]);
  const b = vertex(model, c.refs[1]);
  if (!a || !b || c.value == null) return;
  movePair(a, b, c.value);
}

function applyEqualLength2d(model: OrigamiModel, c: UserConstraint) {
  const ca = crease(model, c.refs[0]);
  const cb = crease(model, c.refs[1]);
  if (!ca || !cb) return;
  const a1 = vertex(model, ca.v1);
  const a2 = vertex(model, ca.v2);
  const b1 = vertex(model, cb.v1);
  const b2 = vertex(model, cb.v2);
  if (!a1 || !a2 || !b1 || !b2) return;
  const la = Math.hypot(a2.x - a1.x, a2.y - a1.y);
  const lb = Math.hypot(b2.x - b1.x, b2.y - b1.y);
  const target = (la + lb) / 2;
  movePair(a1, a2, target);
  movePair(b1, b2, target);
}

function applyAngle2d(model: OrigamiModel, c: UserConstraint) {
  const pivot = vertex(model, c.refs[0]);
  const va = vertex(model, c.refs[1]);
  const vb = vertex(model, c.refs[2]);
  if (!pivot || !va || !vb || c.value == null) return;
  const target = (c.value * Math.PI) / 180;
  const ax = va.x - pivot.x;
  const ay = va.y - pivot.y;
  const bx = vb.x - pivot.x;
  const by = vb.y - pivot.y;
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-9 || lb < 1e-9) return;
  const current = Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
  const delta = (target - current) / 2;
  const rot = (x: number, y: number, s: number) => {
    const cs = Math.cos(s);
    const sn = Math.sin(s);
    return { x: x * cs - y * sn, y: x * sn + y * cs };
  };
  const ra = rot(ax, ay, -delta);
  const rb = rot(bx, by, delta);
  va.x = pivot.x + ra.x;
  va.y = pivot.y + ra.y;
  vb.x = pivot.x + rb.x;
  vb.y = pivot.y + rb.y;
}

function applyParallel2d(model: OrigamiModel, c: UserConstraint) {
  const ca = crease(model, c.refs[0]);
  const cb = crease(model, c.refs[1]);
  if (!ca || !cb) return;
  const a1 = vertex(model, ca.v1);
  const a2 = vertex(model, ca.v2);
  const b1 = vertex(model, cb.v1);
  const b2 = vertex(model, cb.v2);
  if (!a1 || !a2 || !b1 || !b2) return;
  const ax = a2.x - a1.x;
  const ay = a2.y - a1.y;
  const al = Math.hypot(ax, ay) || 1;
  const bl = Math.hypot(b2.x - b1.x, b2.y - b1.y);
  const mx = (b1.x + b2.x) / 2;
  const my = (b1.y + b2.y) / 2;
  const ux = ax / al;
  const uy = ay / al;
  b1.x = mx - ux * bl / 2;
  b1.y = my - uy * bl / 2;
  b2.x = mx + ux * bl / 2;
  b2.y = my + uy * bl / 2;
}

function applyCoincident2d(model: OrigamiModel, c: UserConstraint) {
  const a = vertex(model, c.refs[0]);
  const b = vertex(model, c.refs[1]);
  if (!a || !b) return;
  const x = (a.x + b.x) / 2;
  const y = (a.y + b.y) / 2;
  a.x = x; a.y = y;
  b.x = x; b.y = y;
}

function applyDihedral3d(model: OrigamiModel, c: UserConstraint) {
  const cr = crease(model, c.refs[0]);
  if (!cr || c.value == null) return;
  const rad = c.value;
  if (cr.type === 'valley') cr.foldAngle = -Math.abs(rad);
  else if (cr.type === 'mountain') cr.foldAngle = Math.abs(rad);
  else {
    cr.type = rad >= 0 ? 'mountain' : 'valley';
    cr.foldAngle = rad;
  }
}

function applyLength3d(model: OrigamiModel, c: UserConstraint) {
  if (c.refs.length < 2 || c.value == null) return;
  for (const actuator of model.actuators.values()) {
    if (actuator.kind !== 'linear') continue;
    if (
      (actuator.v1 === c.refs[0] && actuator.v2 === c.refs[1]) ||
      (actuator.v1 === c.refs[1] && actuator.v2 === c.refs[0])
    ) {
      actuator.targetLength = c.value;
      return;
    }
  }
  model.addLinearActuator(c.refs[0], c.refs[1], c.value);
}

function applyWeld3d(model: OrigamiModel, c: UserConstraint) {
  if (c.refs.length < 2) return;
  addFoldCoincidence(model, c.refs[0], c.refs[1], null);
}

/** Project 2D constraints and instantiate 3D constraint entities. */
export function realizeConstraints(model: OrigamiModel, iterations = 24): void {
  for (let i = 0; i < iterations; i++) {
    for (const c of model.constraints.values()) {
      if (c.kind === 'distance2d') applyDistance2d(model, c);
      else if (c.kind === 'equalLength2d') applyEqualLength2d(model, c);
      else if (c.kind === 'angle2d') applyAngle2d(model, c);
      else if (c.kind === 'parallel2d') applyParallel2d(model, c);
      else if (c.kind === 'coincident2d') applyCoincident2d(model, c);
    }
  }
  for (const c of model.constraints.values()) {
    if (c.kind === 'dihedral3d') applyDihedral3d(model, c);
    else if (c.kind === 'length3d') applyLength3d(model, c);
    else if (c.kind === 'weld3d') applyWeld3d(model, c);
  }
}
