/**
 * Solid angle of a spherical triangle, via the van Oosterom & Strackee vector
 * formula:
 *
 *   tan(Ω / 2) = |a · (b × c)| / (1 + a·b + b·c + c·a)
 *
 * with a, b, c the unit vectors towards the triangle corners from the apex at
 * the origin.
 *
 * Two details that the bare formula hides:
 *
 * 1. The denominator can go negative once the triangle grows past a certain
 *    size, so the quotient must be resolved with `atan2`, not `atan`. Using
 *    `atan` would wrap every triangle larger than a hemisphere-like cap back
 *    into the small-angle branch and silently under-report Ω.
 * 2. At a perfectly degenerate configuration the numerator vanishes while the
 *    denominator may still be negative, and `2 · atan2(0, negative)` evaluates
 *    to 2π — a full sphere conjured out of a flat triangle. Degeneracy is
 *    therefore detected up front and reported as 0 sr.
 *
 * The module is dependency-free so the closure solver can call it from a
 * worker or a tight animation loop.
 */

export type Vec3 = [number, number, number];

/** Accepts raw tuples as well as `{x,y,z}`-shaped objects. */
export type Vec3Like =
  | readonly [number, number, number]
  | { x: number; y: number; z: number };

/**
 * Below this the scalar triple product of the three unit vectors is treated as
 * zero, i.e. the corners are coplanar with the apex and span no cone.
 */
export const DEGENERACY_EPSILON = 1e-12;

function toXYZ(v: Vec3Like): Vec3 | null {
  let x: number;
  let y: number;
  let z: number;

  if (typeof (v as { x?: unknown }).x === 'number') {
    const p = v as { x: number; y: number; z: number };
    x = p.x;
    y = p.y;
    z = p.z;
  } else {
    const t = v as readonly [number, number, number];
    x = t[0];
    y = t[1];
    z = t[2];
  }

  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return null;
  }
  return [x, y, z];
}

/** Unit vector, or null when the input is zero-length or non-finite. */
function unit(v: Vec3Like): Vec3 | null {
  const p = toXYZ(v);
  if (p === null) return null;

  const [x, y, z] = p;
  const len = Math.sqrt(x * x + y * y + z * z);
  if (!Number.isFinite(len) || len < Number.MIN_VALUE) return null;

  return [x / len, y / len, z / len];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Scalar triple product a · (b × c); its sign encodes the winding. */
function tripleProduct(a: Vec3, b: Vec3, c: Vec3): number {
  return (
    a[0] * (b[1] * c[2] - b[2] * c[1]) +
    a[1] * (b[2] * c[0] - b[0] * c[2]) +
    a[2] * (b[0] * c[1] - b[1] * c[0])
  );
}

/**
 * Signed solid angle in steradians, in (-2π, 2π). The sign follows the winding
 * of A → B → C as seen from the origin: positive for counter-clockwise.
 *
 * Fan-summing this over a polygon works because neighbouring triangles
 * contribute with opposite signs where they overlap; the unsigned
 * {@link solidAngleOfTriangle} cannot be summed that way.
 */
export function signedSolidAngleOfTriangle(
  A: Vec3Like,
  B: Vec3Like,
  C: Vec3Like,
): number {
  const a = unit(A);
  const b = unit(B);
  const c = unit(C);
  if (a === null || b === null || c === null) return 0;

  const numerator = tripleProduct(a, b, c);
  if (Math.abs(numerator) < DEGENERACY_EPSILON) return 0;

  const denominator = 1 + dot(a, b) + dot(b, c) + dot(c, a);
  return 2 * Math.atan2(numerator, denominator);
}

/**
 * Solid angle Ω in steradians of the spherical triangle A, B, C seen from the
 * origin, in [0, 2π]. Vertex order and vector magnitudes do not matter.
 *
 * Returns 0 for the degenerate cases: a zero or non-finite vertex, two
 * collinear directions, or three directions coplanar with the origin. Note
 * that Ω is genuinely discontinuous there — a triangle perturbed a hair off
 * the degenerate plane can subtend nearly 2π — so callers that sweep a fold
 * angle through a flat state should treat an exact 0 as \"no cone\", not as a
 * small cone.
 */
export function solidAngleOfTriangle(
  A: Vec3Like,
  B: Vec3Like,
  C: Vec3Like,
): number {
  return Math.abs(signedSolidAngleOfTriangle(A, B, C));
}

