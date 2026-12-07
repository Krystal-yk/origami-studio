import { describe, expect, it } from 'vitest';
import { alphaC, COMPACT_OMEGA_T } from './alphaDrive';
import { makeDiagnosticRttModel } from './geometryDiagnostics';
import {
  OCTAHEDRON_DIHEDRAL,
  ICOSAHEDRON_DIHEDRAL,
  chiralityRegistrationResidual,
  driveToDihedrals,
  foldUnitFromTheta,
  forwardUnitKinematics,
  inverseDriveForPolyhedron,
  inverseDriveForSolidAngle,
  kabschAlign,
  platonicDihedral,
  platonicSolidAngle,
  twoUnitChiralitySeed,
  asymmetricThetaSeed,
  clampUnitTheta,
  forwardUnitKinematicsFromTheta,
} from './reschUnitKinematics';
import { extractUnitRim, liftUnitRim } from './unitRim';
import { det3 } from './se3';

describe('single-unit dihedral engine', () => {
  it('maps the 1-DOF drive onto a symmetric θ vector', () => {
    expect(driveToDihedrals(0)[0]).toBeCloseTo(0, 12);
    expect(driveToDihedrals(0)[1]).toBeCloseTo(0, 12);
    expect(driveToDihedrals(0)[2]).toBeCloseTo(0, 12);
    const compact = driveToDihedrals(COMPACT_OMEGA_T);
    expect(compact[0]).toBeCloseTo(alphaC(COMPACT_OMEGA_T), 10);
    expect(compact[1]).toBeCloseTo(compact[0], 12);
    expect(compact[2]).toBeCloseTo(compact[0], 12);
    expect(driveToDihedrals(Math.PI)[0]).toBeCloseTo(Math.PI / 2, 10);
  });

  it('exposes platonic dihedrals for 8U / 20U', () => {
    expect(platonicDihedral(8)).toBeCloseTo(OCTAHEDRON_DIHEDRAL, 12);
    expect(platonicDihedral(20)).toBeCloseTo(ICOSAHEDRON_DIHEDRAL, 12);
    expect((OCTAHEDRON_DIHEDRAL * 180) / Math.PI).toBeCloseTo(109.47, 1);
    expect((ICOSAHEDRON_DIHEDRAL * 180) / Math.PI).toBeCloseTo(138.19, 1);
    expect(platonicSolidAngle(8)).toBeCloseTo(Math.PI / 2, 12);
    expect(platonicSolidAngle(20)).toBeCloseTo((4 * Math.PI) / 20, 12);
  });

  it('forward-maps θ onto three outer slots and lifts q off the plane', () => {
    const { model } = makeDiagnosticRttModel(20);
    const flat = forwardUnitKinematics(model, 0);
    const packed = forwardUnitKinematics(model, COMPACT_OMEGA_T);
    expect(flat).not.toBeNull();
    expect(packed).not.toBeNull();
    expect(packed!.slots.filter((s) => s.slot.startsWith('q'))).toHaveLength(3);
    expect(packed!.slots.filter((s) => s.slot.startsWith('a') || s.slot.startsWith('b'))).toHaveLength(6);
    const qz = (frame: NonNullable<typeof packed>) => Math.max(...frame.q.map((q) => Math.abs(q[2])));
    expect(qz(packed!)).toBeGreaterThan(qz(flat!) + 1);
    expect(packed!.unitSolidAngle).toBeGreaterThan(flat!.unitSolidAngle);
  });

  it('seeds a deterministic asymmetric θ field off the 1-DOF diagonal', () => {
    const base = driveToDihedrals(COMPACT_OMEGA_T);
    const field = asymmetricThetaSeed(20, base, 0.12);
    expect(field).toHaveLength(20);
    expect(field.some((th, i) => i > 0 && th[0] !== field[0][0])).toBe(true);
    expect(field.some((th) => Math.abs(th[0] - th[1]) > 1e-9 || Math.abs(th[1] - th[2]) > 1e-9)).toBe(true);
    const again = asymmetricThetaSeed(20, base, 0.12);
    expect(again).toEqual(field);
    expect(clampUnitTheta([-1, 4, 0.2])).toEqual([0, Math.PI, 0.2]);
  });

  it('tilts the q-triangle solid angle when the three flaps differ', () => {
    const { model } = makeDiagnosticRttModel(20);
    const sym = forwardUnitKinematicsFromTheta(model, [Math.PI / 3, Math.PI / 3, Math.PI / 3])!;
    const puckered = forwardUnitKinematicsFromTheta(model, [Math.PI / 2, Math.PI / 8, Math.PI / 12])!;
    expect(puckered.q[0][2]).not.toBeCloseTo(puckered.q[1][2], 3);
    expect(Math.abs(puckered.unitSolidAngle - sym.unitSolidAngle)).toBeGreaterThan(1e-4);
    expect(puckered.slots).toHaveLength(9);
  });

  it('lets independent flap dihedrals change a single ray', () => {
    const { model } = makeDiagnosticRttModel(20);
    const rim = extractUnitRim(model)!;
    const symmetric = foldUnitFromTheta(model, [Math.PI / 6, Math.PI / 6, Math.PI / 6]);
    const biased = foldUnitFromTheta(model, [Math.PI / 2, Math.PI / 12, Math.PI / 12]);
    const z0 = Math.abs(symmetric.vertexPositions.get(rim.rays[0].qId)?.[2] ?? 0);
    const zBias = Math.abs(biased.vertexPositions.get(rim.rays[0].qId)?.[2] ?? 0);
    expect(zBias).toBeGreaterThan(z0);
  });

  it('inverts the drive toward a spherical-tile solid angle', () => {
    const { model } = makeDiagnosticRttModel(20);
    for (const unitCount of [6, 8, 12] as const) {
      const target = platonicSolidAngle(unitCount);
      const inv = inverseDriveForSolidAngle(model, target, COMPACT_OMEGA_T, unitCount);
      expect(inv.frame, `${unitCount}U closure drive`).not.toBeNull();
      expect(inv.error, `${unitCount}U Ω residual`).toBeLessThan(1e-4);
      expect(inv.theta[0]).toBeGreaterThan(0);
    }
    const icosahedron = inverseDriveForSolidAngle(
      model,
      platonicSolidAngle(20),
      COMPACT_OMEGA_T,
      20,
    );
    expect(icosahedron.frame).not.toBeNull();
    expect(Number.isFinite(icosahedron.error)).toBe(true);
  });

  it('seeds a polyhedron drive for 8U and 20U', () => {
    const { model } = makeDiagnosticRttModel(20);
    const octa = inverseDriveForPolyhedron(model, 8);
    const icosa = inverseDriveForPolyhedron(model, 20);
    expect(octa.targetDihedral).toBeCloseTo(OCTAHEDRON_DIHEDRAL, 12);
    expect(icosa.targetDihedral).toBeCloseTo(ICOSAHEDRON_DIHEDRAL, 12);
    expect(octa.error).toBeLessThan(1);
    expect(icosa.error).toBeLessThan(1);
  });
});

describe('chirality registration', () => {
  it('aligns identical triangles with near-zero residual', () => {
    const src: Array<[number, number, number]> = [[1, 0, 0], [-0.5, Math.sqrt(3) / 2, 0], [-0.5, -Math.sqrt(3) / 2, 0]];
    const fit = kabschAlign(src, src);
    expect(fit.residual).toBeLessThan(1e-9);
    expect(det3(fit.rotation)).toBeCloseTo(1, 8);
  });

  it('registers the odd 2U pairing with a proper rotation', () => {
    const { model } = makeDiagnosticRttModel(20);
    const rim = extractUnitRim(model)!;
    const fold = foldUnitFromTheta(model, driveToDihedrals(COMPACT_OMEGA_T));
    const lifted = liftUnitRim(model, rim, fold)!;
    expect(chiralityRegistrationResidual(lifted)).toBeLessThan(1e-6);
    const seed = twoUnitChiralitySeed(lifted);
    expect(det3(seed[1].rotation)).toBeCloseTo(1, 8);
  });
});
