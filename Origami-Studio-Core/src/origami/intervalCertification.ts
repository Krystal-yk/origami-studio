export interface Interval {
  readonly lower: number;
  readonly upper: number;
}

export type CertificationStatus =
  | 'certified-unique'
  | 'certified-exists'
  | 'certified-empty'
  | 'unresolved'
  | 'singular-or-branch-point';

export interface RootCertificationResult {
  status: CertificationStatus;
  reason: string;
  box: Interval[];
  krawczykImage?: Interval[];
}

const floatBuffer = new ArrayBuffer(8);
const floatView = new DataView(floatBuffer);

function nextUp(value: number): number {
  if (Number.isNaN(value) || value === Infinity) return value;
  if (value === 0) return Number.MIN_VALUE;
  floatView.setFloat64(0, value, false);
  let bits = floatView.getBigUint64(0, false);
  bits = value > 0 ? bits + 1n : bits - 1n;
  floatView.setBigUint64(0, bits, false);
  return floatView.getFloat64(0, false);
}

function nextDown(value: number): number {
  if (Number.isNaN(value) || value === -Infinity) return value;
  if (value === 0) return -Number.MIN_VALUE;
  floatView.setFloat64(0, value, false);
  let bits = floatView.getBigUint64(0, false);
  bits = value > 0 ? bits - 1n : bits + 1n;
  floatView.setBigUint64(0, bits, false);
  return floatView.getFloat64(0, false);
}

export function interval(lower: number, upper = lower): Interval {
  if (Number.isNaN(lower) || Number.isNaN(upper) || lower > upper) {
    throw new Error('Invalid interval endpoints.');
  }
  return { lower, upper };
}

export function intervalMidpoint(value: Interval): number {
  return value.lower + (value.upper - value.lower) / 2;
}

export function intervalWidth(value: Interval): number {
  return value.upper - value.lower;
}

export function intervalContainsZero(value: Interval): boolean {
  return value.lower <= 0 && value.upper >= 0;
}

export function intervalStrictlyInside(inner: Interval, outer: Interval): boolean {
  return inner.lower > outer.lower && inner.upper < outer.upper;
}

export function intervalAdd(a: Interval, b: Interval): Interval {
  return interval(nextDown(a.lower + b.lower), nextUp(a.upper + b.upper));
}

export function intervalNegate(value: Interval): Interval {
  return interval(-value.upper, -value.lower);
}

export function intervalSubtract(a: Interval, b: Interval): Interval {
  return intervalAdd(a, intervalNegate(b));
}

export function intervalMultiply(a: Interval, b: Interval): Interval {
  const products = [
    a.lower * b.lower,
    a.lower * b.upper,
    a.upper * b.lower,
    a.upper * b.upper,
  ];
  if (products.some(Number.isNaN)) {
    throw new Error('Interval multiplication encountered an indeterminate endpoint product.');
  }
  return interval(nextDown(Math.min(...products)), nextUp(Math.max(...products)));
}

export function intervalSquare(value: Interval): Interval {
  if (value.lower >= 0) return intervalMultiply(value, value);
  if (value.upper <= 0) return intervalMultiply(interval(-value.upper, -value.lower), interval(-value.upper, -value.lower));
  const maximum = Math.max(value.lower * value.lower, value.upper * value.upper);
  return interval(0, nextUp(maximum));
}

function positiveDoubleRational(value: number): { mantissa: bigint; exponent: number } {
  floatView.setFloat64(0, value, false);
  const bits = floatView.getBigUint64(0, false);
  const exponentBits = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  if (exponentBits === 0) return { mantissa: fraction, exponent: -1074 };
  return {
    mantissa: (1n << 52n) | fraction,
    exponent: exponentBits - 1023 - 52,
  };
}

function comparePositiveDoubleSquare(value: number, target: number): number {
  if (value === 0) return target === 0 ? 0 : -1;
  const left = positiveDoubleRational(value);
  const right = positiveDoubleRational(target);
  const leftExponent = 2 * left.exponent;
  const commonExponent = Math.min(leftExponent, right.exponent);
  const leftInteger = left.mantissa * left.mantissa
    << BigInt(leftExponent - commonExponent);
  const rightInteger = right.mantissa << BigInt(right.exponent - commonExponent);
  return leftInteger < rightInteger ? -1 : leftInteger > rightInteger ? 1 : 0;
}

function positiveSqrtBounds(value: number): [number, number] {
  if (value === 0) return [0, 0];
  floatView.setFloat64(0, Number.MAX_VALUE, false);
  let lowerBits = 0n;
  let upperBits = floatView.getBigUint64(0, false);
  while (upperBits - lowerBits > 1n) {
    const midpointBits = (lowerBits + upperBits) >> 1n;
    floatView.setBigUint64(0, midpointBits, false);
    const midpoint = floatView.getFloat64(0, false);
    if (comparePositiveDoubleSquare(midpoint, value) <= 0) lowerBits = midpointBits;
    else upperBits = midpointBits;
  }
  floatView.setBigUint64(0, lowerBits, false);
  const lower = floatView.getFloat64(0, false);
  if (comparePositiveDoubleSquare(lower, value) === 0) return [lower, lower];
  floatView.setBigUint64(0, upperBits, false);
  return [lower, floatView.getFloat64(0, false)];
}

export function intervalSqrt(value: Interval): Interval {
  if (value.lower < 0) throw new Error('Interval square root requires a non-negative lower bound.');
  if (value.lower === Infinity) return interval(Infinity);
  const lower = positiveSqrtBounds(value.lower)[0];
  const upper = value.upper === Infinity
    ? Infinity
    : positiveSqrtBounds(value.upper)[1];
  return interval(lower, upper);
}

export function intervalDivide(a: Interval, b: Interval): Interval {
  if (intervalContainsZero(b)) {
    throw new Error('Interval division by a range containing zero is undefined.');
  }
  const reciprocals = [
    1 / b.lower,
    1 / b.upper,
  ];
  const reciprocal = interval(nextDown(Math.min(...reciprocals)), nextUp(Math.max(...reciprocals)));
  return intervalMultiply(a, reciprocal);
}

function intervalPowerNonNegative(value: Interval, exponent: number): Interval {
  if (value.lower < 0 || exponent < 0 || !Number.isInteger(exponent)) {
    throw new Error('Non-negative interval power requires a non-negative base and integer exponent.');
  }
  let result = interval(1);
  let base = value;
  let power = exponent;
  while (power > 0) {
    if (power % 2 === 1) result = intervalMultiply(result, base);
    power = Math.floor(power / 2);
    if (power > 0) base = intervalMultiply(base, base);
  }
  return result;
}

function bigintInterval(value: bigint): Interval {
  const rounded = Number(value);
  if (!Number.isFinite(rounded)) return interval(Number.MAX_VALUE, Infinity);
  const represented = BigInt(rounded);
  if (represented === value) return interval(rounded);
  return represented < value
    ? interval(rounded, nextUp(rounded))
    : interval(nextDown(rounded), rounded);
}

function factorial(value: number): bigint {
  let result = 1n;
  for (let factor = 2n; factor <= BigInt(value); factor++) result *= factor;
  return result;
}

function taylorTrig(value: Interval, cosine: boolean): Interval {
  const piBound = Math.PI;
  if (value.lower < -piBound || value.upper > piBound) return interval(-1, 1);
  const square = intervalMultiply(value, value);
  const terms = 18;
  let polynomial = interval(0);
  for (let index = terms; index >= 0; index--) {
    const power = cosine ? 2 * index : 2 * index + 1;
    const sign = index % 2 === 0 ? 1 : -1;
    const coefficient = intervalDivide(
      interval(sign),
      bigintInterval(factorial(power)),
    );
    polynomial = intervalAdd(
      intervalMultiply(polynomial, square),
      coefficient,
    );
  }
  if (!cosine) polynomial = intervalMultiply(value, polynomial);

  const remainderPower = cosine ? 2 * terms + 1 : 2 * terms + 3;
  const magnitude = Math.max(Math.abs(value.lower), Math.abs(value.upper));
  const remainder = intervalDivide(
    intervalPowerNonNegative(interval(magnitude), remainderPower),
    bigintInterval(factorial(remainderPower)),
  );
  const boundedRemainder = remainder.upper;
  const withRemainder = interval(
    nextDown(polynomial.lower - boundedRemainder),
    nextUp(polynomial.upper + boundedRemainder),
  );
  return interval(Math.max(-1, withRemainder.lower), Math.min(1, withRemainder.upper));
}

/** Taylor enclosure with an explicit Lagrange remainder; wide ranges fall back to [-1, 1]. */
export function intervalSin(value: Interval): Interval {
  return taylorTrig(value, false);
}

/** Taylor enclosure with an explicit Lagrange remainder; wide ranges fall back to [-1, 1]. */
export function intervalCos(value: Interval): Interval {
  return taylorTrig(value, true);
}

function atanSeries(value: Interval): Interval {
  if (value.lower < -0.5 || value.upper > 0.5) {
    throw new Error('Reduced interval arctangent input must lie within [-0.5, 0.5].');
  }
  const square = intervalSquare(value);
  const termCount = 32;
  let power = value;
  let sum = interval(0);
  for (let index = 0; index < termCount; index++) {
    const term = intervalDivide(power, interval(2 * index + 1));
    sum = index % 2 === 0
      ? intervalAdd(sum, term)
      : intervalSubtract(sum, term);
    power = intervalMultiply(power, square);
  }
  const maximumMagnitude = Math.max(Math.abs(value.lower), Math.abs(value.upper));
  const remainder = intervalDivide(
    intervalPowerNonNegative(interval(maximumMagnitude), 2 * termCount + 1),
    interval(2 * termCount + 1),
  ).upper;
  return intervalAdd(sum, interval(-remainder, remainder));
}

function halfAngleReduction(value: number): Interval {
  if (Math.abs(value) > 1) {
    const reciprocal = intervalDivide(interval(1), interval(Math.abs(value)));
    const magnitude = intervalDivide(
      interval(1),
      intervalAdd(
        reciprocal,
        intervalSqrt(intervalAdd(interval(1), intervalSquare(reciprocal))),
      ),
    );
    return value < 0 ? intervalNegate(magnitude) : magnitude;
  }
  const point = interval(value);
  const denominator = intervalAdd(
    interval(1),
    intervalSqrt(intervalAdd(interval(1), intervalSquare(point))),
  );
  return intervalDivide(point, denominator);
}

/** Monotone, outward enclosure of atan using half-angle reduction and a Taylor remainder. */
export function intervalAtan(value: Interval): Interval {
  if (!Number.isFinite(value.lower) || !Number.isFinite(value.upper)) {
    throw new Error('Interval arctangent requires finite endpoints.');
  }
  const lowerReduced = halfAngleReduction(value.lower);
  const upperReduced = halfAngleReduction(value.upper);
  const onceReduced = interval(lowerReduced.lower, upperReduced.upper);
  const twiceLower = halfAngleReduction(onceReduced.lower);
  const twiceUpper = halfAngleReduction(onceReduced.upper);
  const twiceReduced = interval(twiceLower.lower, twiceUpper.upper);
  return intervalMultiply(interval(4), atanSeries(twiceReduced));
}

function dotInterval(row: readonly Interval[], vector: readonly Interval[]): Interval {
  if (row.length !== vector.length) throw new Error('Interval dot product dimension mismatch.');
  return row.reduce(
    (sum, value, index) => intervalAdd(sum, intervalMultiply(value, vector[index]!)),
    interval(0),
  );
}

function matrixVectorInterval(
  matrix: readonly (readonly Interval[])[],
  vector: readonly Interval[],
): Interval[] {
  return matrix.map((row) => dotInterval(row, vector));
}

function matrixMultiplyInterval(
  a: readonly (readonly Interval[])[],
  b: readonly (readonly Interval[])[],
): Interval[][] {
  const columns = b[0]?.length ?? 0;
  if (a.length === 0 || columns === 0 || a[0]!.length !== b.length) {
    throw new Error('Interval matrix multiplication dimension mismatch.');
  }
  return a.map((row) => Array.from({ length: columns }, (_, column) =>
    dotInterval(row, b.map((bRow) => bRow[column]!))));
}

function intervalMatrixInfinityNormUpper(
  matrix: readonly (readonly Interval[])[],
): number {
  return Math.max(0, ...matrix.map((row) =>
    row.reduce((sum, value) =>
      nextUp(sum + Math.max(Math.abs(value.lower), Math.abs(value.upper))), 0)));
}

function intervalMatrixProvenNonsingular(
  matrix: readonly (readonly Interval[])[],
): boolean {
  const size = matrix.length;
  if (size === 0 || matrix.some((row) => row.length !== size)) return false;
  const work = matrix.map((row) => [...row]);
  for (let column = 0; column < size; column++) {
    let pivot = -1;
    let pivotSeparation = 0;
    for (let row = column; row < size; row++) {
      const candidate = work[row]![column]!;
      const separation = candidate.lower > 0
        ? candidate.lower
        : candidate.upper < 0
          ? -candidate.upper
          : 0;
      if (separation > pivotSeparation) {
        pivot = row;
        pivotSeparation = separation;
      }
    }
    if (pivot < 0) return false;
    [work[column], work[pivot]] = [work[pivot]!, work[column]!];
    const pivotInterval = work[column]![column]!;
    for (let row = column + 1; row < size; row++) {
      const factor = intervalDivide(work[row]![column]!, pivotInterval);
      for (let entry = column + 1; entry < size; entry++) {
        work[row]![entry] = intervalSubtract(
          work[row]![entry]!,
          intervalMultiply(factor, work[column]![entry]!),
        );
      }
      work[row]![column] = interval(0);
    }
  }
  return true;
}

function validateRootInputs(
  box: readonly Interval[],
  center: readonly number[],
  functionAtCenter: readonly Interval[],
  functionOverBox: readonly Interval[],
  jacobianOverBox: readonly (readonly Interval[])[],
  preconditioner: readonly (readonly number[])[],
): string | null {
  const dimension = box.length;
  if (
    dimension === 0
    || center.length !== dimension
    || functionAtCenter.length !== dimension
    || functionOverBox.length !== dimension
    || jacobianOverBox.length !== dimension
    || jacobianOverBox.some((row) => row.length !== dimension)
    || preconditioner.length !== dimension
    || preconditioner.some((row) => row.length !== dimension)
  ) {
    return 'Root certification requires a square system with matching dimensions.';
  }
  if (box.some((bound, index) =>
    !Number.isFinite(bound.lower)
    || !Number.isFinite(bound.upper)
    || bound.lower > bound.upper
    || !Number.isFinite(center[index])
    || center[index]! < bound.lower
    || center[index]! > bound.upper)) {
    return 'Root certification requires finite boxes and a center contained in each box.';
  }
  if (
    [...functionAtCenter, ...functionOverBox, ...jacobianOverBox.flat()]
      .some((bound) =>
        Number.isNaN(bound.lower)
        || Number.isNaN(bound.upper)
        || bound.lower > bound.upper)
  ) {
    return 'Root certification received an invalid interval enclosure.';
  }
  if (preconditioner.flat().some((entry) => !Number.isFinite(entry))) {
    return 'Root certification requires a finite numeric preconditioner.';
  }
  return null;
}

function krawczyk(
  box: readonly Interval[],
  center: readonly number[],
  centerResidual: readonly Interval[],
  jacobian: readonly (readonly Interval[])[],
  preconditioner: readonly (readonly number[])[],
): RootCertificationResult {
  const dimension = box.length;
  if (
    dimension === 0
    || center.length !== dimension
    || centerResidual.length !== dimension
    || jacobian.length !== dimension
    || jacobian.some((row) => row.length !== dimension)
    || preconditioner.length !== dimension
    || preconditioner.some((row) => row.length !== dimension)
  ) {
    return {
      status: 'unresolved',
      reason: 'Krawczyk certification requires a square system with matching dimensions.',
      box: [...box],
    };
  }
  const C: Interval[][] = preconditioner.map((row) =>
    row.map((entry) => interval(entry)));
  if (!intervalMatrixProvenNonsingular(C)) {
    return {
      status: 'unresolved',
      reason: 'The interval preconditioner could not be proven nonsingular.',
      box: [...box],
    };
  }
  const preconditionedJacobian = matrixMultiplyInterval(C, jacobian);
  const identityMinusCJ = C.map((row, rowIndex) =>
    row.map((_, columnIndex) => intervalSubtract(
      interval(rowIndex === columnIndex ? 1 : 0),
      preconditionedJacobian[rowIndex]![columnIndex]!,
    )));
  const centerIntervals = center.map((value) => interval(value));
  const displacement = box.map((bound, index) =>
    intervalSubtract(bound, centerIntervals[index]!));
  const preconditionedResidual = matrixVectorInterval(C, centerResidual);
  const imageOffset = preconditionedResidual.map((residual, index) =>
    intervalSubtract(centerIntervals[index]!, residual));
  const linearRemainder = matrixVectorInterval(identityMinusCJ, displacement);
  const image = imageOffset.map((offset, index) => intervalAdd(
    offset,
    linearRemainder[index]!,
  ));
  const contractionBound = intervalMatrixInfinityNormUpper(identityMinusCJ);
  if (
    contractionBound < 1
    && image.every((bound, index) => intervalStrictlyInside(bound, box[index]!))
  ) {
    return {
      status: 'certified-unique',
      reason: 'Krawczyk image lies inside the box and its Jacobian deviation is contractive.',
      box: [...box],
      krawczykImage: image,
    };
  }
  if (!intervalMatrixProvenNonsingular(jacobian)) {
    return {
      status: 'singular-or-branch-point',
      reason: 'The interval Jacobian could not be separated from singularity; a branch point remains possible.',
      box: [...box],
      krawczykImage: image,
    };
  }
  return {
    status: 'unresolved',
    reason: 'Krawczyk image is not strictly contained in the angle box.',
    box: [...box],
    krawczykImage: image,
  };
}

export function certifyIsolatedRoot(
  box: readonly Interval[],
  center: readonly number[],
  functionAtCenter: readonly Interval[],
  functionOverBox: readonly Interval[],
  jacobianOverBox: readonly (readonly Interval[])[],
  preconditioner: readonly (readonly number[])[],
): RootCertificationResult {
  // All supplied function and Jacobian intervals must be outward enclosures
  // produced by validated interval evaluation, not widened point samples.
  const invalidReason = validateRootInputs(
    box,
    center,
    functionAtCenter,
    functionOverBox,
    jacobianOverBox,
    preconditioner,
  );
  if (invalidReason) {
    return { status: 'unresolved', reason: invalidReason, box: [...box] };
  }
  if (functionOverBox.some((bound) => !intervalContainsZero(bound))) {
    return {
      status: 'certified-empty',
      reason: 'At least one residual component excludes zero over the full box.',
      box: [...box],
    };
  }
  return krawczyk(box, center, functionAtCenter, jacobianOverBox, preconditioner);
}

export function certifyParametricRootBranch(
  angleBox: readonly Interval[],
  centerAngles: readonly number[],
  functionAtCenterOverParameter: readonly Interval[],
  functionOverBox: readonly Interval[],
  jacobianOverBox: readonly (readonly Interval[])[],
  preconditioner: readonly (readonly number[])[],
): RootCertificationResult {
  // functionAtCenterOverParameter encloses F(x0, s) for every s in the parameter box.
  const invalidReason = validateRootInputs(
    angleBox,
    centerAngles,
    functionAtCenterOverParameter,
    functionOverBox,
    jacobianOverBox,
    preconditioner,
  );
  if (invalidReason) {
    return { status: 'unresolved', reason: invalidReason, box: [...angleBox] };
  }
  if (functionOverBox.some((bound) => !intervalContainsZero(bound))) {
    return {
      status: 'certified-empty',
      reason: 'At least one residual component excludes zero over the full parameter-angle box.',
      box: [...angleBox],
    };
  }
  return krawczyk(
    angleBox,
    centerAngles,
    functionAtCenterOverParameter,
    jacobianOverBox,
    preconditioner,
  );
}
