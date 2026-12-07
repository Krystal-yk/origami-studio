/**
 * Closed-form 1-DOF drive of the RTT / Resch triangular unit
 * (Liang et al., Mechanism and Machine Theory 179 (2023) 105101, eq. 3):
 *
 *   α_C(ωt) = 60° − arctan((2 cos ωt + 1) / √3)
 *
 * ωt = 0 → α_C = 0 (flat). ωt = 2π/3 → α_C = 60° (figure (d) compact).
 * ωt = π → α_C = 90°.
 */

export const OMEGA_T_MAX = Math.PI;

/** ωt at which α_C = 60° (paper figure (d)). */
export const COMPACT_OMEGA_T = (2 * Math.PI) / 3;

/** Flap–base dihedral from the analytic drive. */
export function alphaC(omegaT: number): number {
  const wt = clampOmegaT(omegaT);
  const angle = Math.PI / 3 - Math.atan((2 * Math.cos(wt) + 1) / Math.sqrt(3));
  return Math.abs(angle) < 1e-12 ? 0 : angle;
}

/**
 * 2-unit book angle θ in the paper (0 → 90°). Coupled to the same ωt so
 * one slider drives both the intra-unit flaps and the inter-unit hinge.
 */
export function pairHingeTheta(omegaT: number): number {
  return 0.5 * clampOmegaT(omegaT);
}

/** Connecting-hinge rest angle between mated named edges (30°). */
export const CONNECTING_HINGE = Math.PI / 6;

export function clampOmegaT(omegaT: number): number {
  if (!Number.isFinite(omegaT)) return 0;
  return Math.max(0, Math.min(OMEGA_T_MAX, omegaT));
}

export function omegaTFromFoldFraction(fraction: number): number {
  const f = Math.max(0, Math.min(1, fraction));
  return f * OMEGA_T_MAX;
}

export function foldFractionFromOmegaT(omegaT: number): number {
  return clampOmegaT(omegaT) / OMEGA_T_MAX;
}
