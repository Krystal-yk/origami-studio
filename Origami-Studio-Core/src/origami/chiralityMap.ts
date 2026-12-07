/**
 * The opposed-face 2U pairing uses an odd q-label permutation. This reverses
 * the triangle winding and is realized by a proper 3D rotation that flips the
 * face normal; it does not reflect the rigid unit.
 */

export type ChiralitySense = 'cw' | 'ccw';

/** 0-based σ such that unit0.q[i] ↔ unit1.q[σ[i]]. */
export type ChiralityPermutation = [number, number, number];

export interface ChiralityMap {
  sense: ChiralitySense;
  /** det(P) as a permutation of {1,2,3}: +1 even (C3), −1 odd (reflection). */
  sign: 1 | -1;
  permutation: ChiralityPermutation;
  matrix: number[][];
  note: string;
}

/** Forward C3: q1→q2→q3→q1. Even; it preserves face winding. */
export const C3_CCW: ChiralityPermutation = [1, 2, 0];

/** Reverse C3: q1→q3→q2→q1. Also even. */
export const C3_CW: ChiralityPermutation = [2, 0, 1];

/**
 * Odd correspondence: q1↔q1, q2↔q3, q3↔q2.
 * In 3D this is achieved by a proper rotation with the triangular faces opposed.
 */
export const CHIRALITY_REFLECT_Q1: ChiralityPermutation = [0, 2, 1];

export function permutationMatrix(sigma: ChiralityPermutation): number[][] {
  const P = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) P[sigma[i]][i] = 1;
  return P;
}

export function permutationSign(sigma: ChiralityPermutation): 1 | -1 {
  const seen = [false, false, false];
  let cycles = 0;
  for (let i = 0; i < 3; i++) {
    if (seen[i]) continue;
    cycles += 1;
    let j = i;
    while (!seen[j]) {
      seen[j] = true;
      j = sigma[j];
    }
  }
  const transpositions = 3 - cycles;
  return transpositions % 2 === 0 ? 1 : -1;
}

export function applyPermutation(sigma: ChiralityPermutation, index0: number): number {
  return sigma[index0] ?? index0;
}

/** Slot names follow 1-based rim indices. */
export function pairSlotIndex(sigma: ChiralityPermutation, oneBased: 1 | 2 | 3): 1 | 2 | 3 {
  return (applyPermutation(sigma, oneBased - 1) + 1) as 1 | 2 | 3;
}

/**
 * The odd label pairing reverses the face winding while the rigid pose stays
 * in SO(3).
 */
export function twoUnitChiralityMap(sense: ChiralitySense = 'cw'): ChiralityMap {
  const permutation = sense === 'cw' ? CHIRALITY_REFLECT_Q1 : CHIRALITY_REFLECT_Q1;
  return {
    sense,
    sign: permutationSign(permutation),
    permutation,
    matrix: permutationMatrix(permutation),
    note: 'Opposed-face q pairing: q1↔q1, q2↔q3, q3↔q2, realized by a proper 3D rotation.',
  };
}
