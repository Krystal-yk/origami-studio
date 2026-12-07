import { OrigamiModel } from './OrigamiModel';
import { hasPhysicalCollision } from './motionClamp';

/** Sample global fold fraction [0,1] for collision (for UI strip). */
export function sampleFoldCollisionBins(model: OrigamiModel, bins = 32): boolean[] {
  const n = Math.max(8, bins);
  const out: boolean[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const t = n === 1 ? 0.5 : i / (n - 1);
    out[i] = hasPhysicalCollision(model, t);
  }
  return out;
}

/** Sample motor drive angle [-π,π] at fixed global fold (for UI strip). */
export function sampleMotorCollisionBins(
  model: OrigamiModel,
  motorId: string,
  foldFraction: number,
  bins = 28,
): boolean[] {
  const n = Math.max(8, bins);
  const out: boolean[] = new Array(n);
  const lo = -Math.PI;
  const hi = Math.PI;
  for (let i = 0; i < n; i++) {
    const ang = n === 1 ? 0 : lo + (i / (n - 1)) * (hi - lo);
    const m = model.clone();
    const mot = m.actuators.get(motorId);
    if (!mot || mot.kind !== 'motor') {
      out[i] = false;
      continue;
    }
    mot.angle = ang;
    out[i] = hasPhysicalCollision(m, foldFraction);
  }
  return out;
}
