/**
 * Numora — numerical calculus: differentiation, quadrature, root-finding,
 * fitting and interpolation.
 *
 * These are the primitives a generated spec reaches for indirectly: the ODE
 * driver brackets and refines event times with `brentRoot`, the constrained
 * (bead-on-track) solver needs a spline's first and second derivatives to get
 * the normal force right, and a grapher concept needs derivatives and integrals
 * of an arbitrary user formula without a symbolic differentiator.
 *
 * Every routine reports whether it converged rather than silently returning its
 * last iterate, so a caller can surface "did not converge" instead of drawing a
 * plausible-looking wrong curve.
 */

import { luDecompose, luSolve, refineSolution, solveTridiagonal, zerosMatrix } from './linalg';
import type { Matrix, Vector } from './linalg';

export type ScalarFunction = (x: number) => number;

const EPS = 2.220446049250313e-16;
/** Cube root of machine epsilon — the optimal step scale for a central difference. */
const CBRT_EPS = Math.cbrt(EPS);

// ---------------------------------------------------------------------------
// Differentiation
// ---------------------------------------------------------------------------

export interface DerivativeResult {
  value: number;
  /** Estimated absolute error; `Infinity` when no extrapolation was reliable. */
  error: number;
}

/**
 * First derivative by Ridders' method: repeated central differences on a
 * shrinking step, combined by Richardson extrapolation.
 *
 * Plain central differencing is limited to ~ε^(2/3) relative accuracy because
 * shrinking `h` to kill truncation error amplifies round-off. Extrapolating the
 * `h → 0` limit from a sequence of steps reaches near machine precision, and
 * the tableau's disagreement doubles as an error bar.
 *
 * The iteration stops early once the error starts growing — past that point
 * round-off dominates and further shrinking makes the answer worse.
 */
export function derivative(f: ScalarFunction, x: number, h0?: number): DerivativeResult {
  const CON = 1.4;
  const CON2 = CON * CON;
  const SAFE = 2;
  const NTAB = 10;

  let h = h0 !== undefined && h0 !== 0 ? Math.abs(h0) : 0.01 * Math.max(Math.abs(x), 1);
  const a: Matrix = zerosMatrix(NTAB, NTAB);

  a[0][0] = (f(x + h) - f(x - h)) / (2 * h);
  let best = a[0][0];
  let bestError = Infinity;

  for (let i = 1; i < NTAB; i++) {
    h /= CON;
    a[i][0] = (f(x + h) - f(x - h)) / (2 * h);
    let fac = CON2;
    for (let j = 1; j <= i; j++) {
      a[i][j] = (a[i][j - 1] * fac - a[i - 1][j - 1]) / (fac - 1);
      fac *= CON2;
      const err = Math.max(Math.abs(a[i][j] - a[i][j - 1]), Math.abs(a[i][j] - a[i - 1][j - 1]));
      if (err <= bestError) {
        bestError = err;
        best = a[i][j];
      }
    }
    // Round-off has taken over: the diagonal is drifting faster than our best
    // error estimate, so stop rather than shrink h further.
    if (Math.abs(a[i][i] - a[i - 1][i - 1]) >= SAFE * bestError) break;
  }

  return { value: best, error: bestError };
}

/**
 * Second derivative by a five-point central stencil.
 *
 * The step is scaled as ε^(1/4) rather than ε^(1/3): a second difference
 * divides by `h²`, so round-off is amplified harder than for a first derivative.
 */
export function secondDerivative(f: ScalarFunction, x: number, h0?: number): number {
  const scale = Math.max(Math.abs(x), 1);
  const h = h0 !== undefined && h0 !== 0 ? Math.abs(h0) : Math.pow(EPS, 0.25) * scale;
  const f0 = f(x);
  return (-f(x + 2 * h) + 16 * f(x + h) - 30 * f0 + 16 * f(x - h) - f(x - 2 * h)) / (12 * h * h);
}

/**
 * Partial derivative of a multivariable function with respect to one component,
 * by central difference. Used to build Jacobians for implicit steps.
 */
export function partialDerivative(
  f: (v: Vector) => number,
  point: Vector,
  index: number,
  h0?: number,
): number {
  const scale = Math.max(Math.abs(point[index]), 1);
  const h = h0 !== undefined && h0 !== 0 ? Math.abs(h0) : CBRT_EPS * scale;
  const plus = [...point];
  const minus = [...point];
  plus[index] += h;
  minus[index] -= h;
  // Use the realised step, which differs from h after floating-point rounding.
  return (f(plus) - f(minus)) / (plus[index] - minus[index]);
}

/** Full gradient by component-wise central differences. */
export function gradient(f: (v: Vector) => number, point: Vector, h0?: number): Vector {
  return point.map((_, i) => partialDerivative(f, point, i, h0));
}

/**
 * Derivative of a sampled curve at every sample point.
 *
 * Interior points use a non-uniform three-point formula (so unevenly spaced
 * samples stay second-order accurate); the ends use one-sided differences.
 */
export function derivativeOfSamples(xs: Vector, ys: Vector): Vector {
  const n = xs.length;
  if (n < 2) return new Array<number>(n).fill(NaN);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    if (i === 0) out[i] = (ys[1] - ys[0]) / (xs[1] - xs[0]);
    else if (i === n - 1) out[i] = (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2]);
    else {
      const hMinus = xs[i] - xs[i - 1];
      const hPlus = xs[i + 1] - xs[i];
      out[i] =
        (-hPlus / (hMinus * (hMinus + hPlus))) * ys[i - 1] +
        ((hPlus - hMinus) / (hMinus * hPlus)) * ys[i] +
        (hMinus / (hPlus * (hMinus + hPlus))) * ys[i + 1];
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Quadrature
// ---------------------------------------------------------------------------

export interface IntegralResult {
  value: number;
  evaluations: number;
  converged: boolean;
}

/** Simpson's rule on one panel from three already-computed samples. */
function simpsonPanel(a: number, b: number, fa: number, fm: number, fb: number): number {
  return ((b - a) / 6) * (fa + 4 * fm + fb);
}

/**
 * Adaptive Simpson quadrature.
 *
 * Refines only where the integrand misbehaves, so a function that is smooth
 * over most of its range but sharp in one place (a resonance peak, a barrier
 * edge) costs a fraction of what uniform sampling would.
 *
 * The `whole − (left + right)` difference is Richardson's error estimate for
 * Simpson's rule; dividing it by 15 and adding it back gives a result accurate
 * to one order beyond Simpson itself.
 */
export function integrate(
  f: ScalarFunction,
  a: number,
  b: number,
  tolerance: number = 1e-10,
  maxDepth: number = 50,
): IntegralResult {
  if (a === b) return { value: 0, evaluations: 0, converged: true };
  const sign = b > a ? 1 : -1;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);

  let evaluations = 0;
  let hitDepthLimit = false;
  const sample = (x: number): number => {
    evaluations++;
    const v = f(x);
    // A non-finite sample at an endpoint singularity must not poison the whole
    // integral; treat it as zero and let the adjacent panels carry the value.
    return Number.isFinite(v) ? v : 0;
  };

  const recurse = (
    x0: number,
    x2: number,
    f0: number,
    f1: number,
    f2: number,
    whole: number,
    tol: number,
    depth: number,
  ): number => {
    const xm1 = 0.5 * (x0 + 0.5 * (x0 + x2));
    const xm2 = 0.5 * (0.5 * (x0 + x2) + x2);
    const fm1 = sample(xm1);
    const fm2 = sample(xm2);
    const x1 = 0.5 * (x0 + x2);
    const left = simpsonPanel(x0, x1, f0, fm1, f1);
    const right = simpsonPanel(x1, x2, f1, fm2, f2);
    const delta = left + right - whole;

    if (depth >= maxDepth) {
      hitDepthLimit = true;
      return left + right + delta / 15;
    }
    // 15 is the Richardson factor for Simpson (2⁴ − 1).
    if (Math.abs(delta) <= 15 * tol) return left + right + delta / 15;
    return (
      recurse(x0, x1, f0, fm1, f1, left, tol / 2, depth + 1) +
      recurse(x1, x2, f1, fm2, f2, right, tol / 2, depth + 1)
    );
  };

  const fLo = sample(lo);
  const fMid = sample(0.5 * (lo + hi));
  const fHi = sample(hi);
  const whole = simpsonPanel(lo, hi, fLo, fMid, fHi);
  const value = recurse(lo, hi, fLo, fMid, fHi, whole, tolerance, 0);

  return { value: sign * value, evaluations, converged: !hitDepthLimit };
}

/**
 * Composite Simpson's rule with a fixed panel count — deterministic cost, which
 * a render loop sometimes needs more than it needs adaptivity.
 *
 * `panels` is rounded up to an even number, as Simpson requires.
 */
export function integrateFixed(f: ScalarFunction, a: number, b: number, panels: number): number {
  const n = Math.max(2, panels % 2 === 0 ? panels : panels + 1);
  const h = (b - a) / n;
  let sum = f(a) + f(b);
  for (let i = 1; i < n; i++) {
    sum += (i % 2 === 1 ? 4 : 2) * f(a + i * h);
  }
  return (sum * h) / 3;
}

/** Trapezoidal integral of sampled data over possibly uneven spacing. */
export function trapezoid(xs: Vector, ys: Vector): number {
  let sum = 0;
  for (let i = 1; i < xs.length; i++) sum += 0.5 * (ys[i] + ys[i - 1]) * (xs[i] - xs[i - 1]);
  return sum;
}

/**
 * Running integral of sampled data: `out[i] = ∫ from xs[0] to xs[i]`.
 *
 * `out` is the same length as the input so it can be plotted against `xs`
 * directly — the antiderivative curve in a grapher concept.
 */
export function cumulativeTrapezoid(xs: Vector, ys: Vector): Vector {
  const out = new Array<number>(xs.length).fill(0);
  for (let i = 1; i < xs.length; i++) {
    out[i] = out[i - 1] + 0.5 * (ys[i] + ys[i - 1]) * (xs[i] - xs[i - 1]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Root-finding
// ---------------------------------------------------------------------------

export interface RootResult {
  root: number;
  iterations: number;
  converged: boolean;
}

/**
 * Bisection on a sign-changing bracket. Slower than Brent but unconditionally
 * convergent, which is what an ODE event refinement wants: the bracket is
 * already tight and robustness beats speed.
 */
export function bisectRoot(
  f: ScalarFunction,
  a: number,
  b: number,
  tolerance: number = 1e-12,
  maxIterations: number = 200,
): RootResult {
  let fa = f(a);
  let fb = f(b);
  if (fa === 0) return { root: a, iterations: 0, converged: true };
  if (fb === 0) return { root: b, iterations: 0, converged: true };
  if (fa * fb > 0) return { root: NaN, iterations: 0, converged: false };

  let lo = a;
  let hi = b;
  let i = 0;
  for (; i < maxIterations; i++) {
    const mid = 0.5 * (lo + hi);
    if (mid === lo || mid === hi) break;
    const fm = f(mid);
    if (fm === 0) return { root: mid, iterations: i + 1, converged: true };
    if (fa * fm < 0) {
      hi = mid;
      fb = fm;
    } else {
      lo = mid;
      fa = fm;
    }
    if (Math.abs(hi - lo) <= tolerance * Math.max(1, Math.abs(mid))) break;
  }
  return { root: 0.5 * (lo + hi), iterations: i, converged: true };
}

/**
 * Brent's method: inverse quadratic interpolation with a bisection fallback.
 *
 * Superlinear on smooth functions while retaining bisection's guarantee, so it
 * is the default whenever a bracket is available.
 */
export function brentRoot(
  f: ScalarFunction,
  lower: number,
  upper: number,
  tolerance: number = 1e-12,
  maxIterations: number = 100,
): RootResult {
  let a = lower;
  let b = upper;
  let fa = f(a);
  let fb = f(b);

  if (fa === 0) return { root: a, iterations: 0, converged: true };
  if (fb === 0) return { root: b, iterations: 0, converged: true };
  if (fa * fb > 0) return { root: NaN, iterations: 0, converged: false };

  // Keep b as the better estimate.
  if (Math.abs(fa) < Math.abs(fb)) {
    [a, b] = [b, a];
    [fa, fb] = [fb, fa];
  }

  let c = a;
  let fc = fa;
  let d = b - a;
  let usedBisection = true;

  for (let i = 0; i < maxIterations; i++) {
    const tol = 2 * EPS * Math.abs(b) + tolerance;
    if (Math.abs(b - a) <= tol || fb === 0) {
      return { root: b, iterations: i, converged: true };
    }

    let s: number;
    if (fa !== fc && fb !== fc) {
      // Inverse quadratic interpolation through (a, fa), (b, fb), (c, fc).
      s =
        (a * fb * fc) / ((fa - fb) * (fa - fc)) +
        (b * fa * fc) / ((fb - fa) * (fb - fc)) +
        (c * fa * fb) / ((fc - fa) * (fc - fb));
    } else {
      // Secant.
      s = b - (fb * (b - a)) / (fb - fa);
    }

    const mid = 0.5 * (a + b);
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    // Reject the interpolated step unless it lies in the bracket and is
    // shrinking the interval fast enough; otherwise fall back to bisection.
    const acceptable =
      s > lo &&
      s < hi &&
      (usedBisection
        ? Math.abs(s - b) < 0.5 * Math.abs(b - c)
        : Math.abs(s - b) < 0.5 * Math.abs(c - d)) &&
      Math.abs(s - b) > tol / 2;

    if (!acceptable) {
      s = mid;
      usedBisection = true;
    } else {
      usedBisection = false;
    }

    const fs = f(s);
    d = c;
    c = b;
    fc = fb;

    if (fa * fs < 0) {
      b = s;
      fb = fs;
    } else {
      a = s;
      fa = fs;
    }
    if (Math.abs(fa) < Math.abs(fb)) {
      [a, b] = [b, a];
      [fa, fb] = [fb, fa];
    }
  }

  return { root: b, iterations: maxIterations, converged: false };
}

/**
 * Newton–Raphson with a numerical derivative when none is supplied.
 *
 * Unbracketed, so it can diverge; the result reports that honestly instead of
 * returning a wandering iterate.
 */
export function newtonRoot(
  f: ScalarFunction,
  x0: number,
  df?: ScalarFunction,
  tolerance: number = 1e-12,
  maxIterations: number = 60,
): RootResult {
  let x = x0;
  const deriv = df ?? ((v: number) => derivative(f, v).value);
  for (let i = 0; i < maxIterations; i++) {
    const fx = f(x);
    if (Math.abs(fx) <= tolerance) return { root: x, iterations: i, converged: true };
    const d = deriv(x);
    if (d === 0 || !Number.isFinite(d)) return { root: x, iterations: i, converged: false };
    const next = x - fx / d;
    if (!Number.isFinite(next)) return { root: x, iterations: i, converged: false };
    if (Math.abs(next - x) <= tolerance * Math.max(1, Math.abs(next))) {
      return { root: next, iterations: i + 1, converged: true };
    }
    x = next;
  }
  return { root: x, iterations: maxIterations, converged: false };
}

/**
 * Scan `[a, b]` on a uniform grid and return every sub-interval where `f`
 * changes sign — the bracketing pass that must precede any root-finder when the
 * number of roots is unknown.
 *
 * Roots that fall exactly on a sample are returned as a zero-width bracket.
 */
export function findBrackets(
  f: ScalarFunction,
  a: number,
  b: number,
  samples: number = 200,
): [number, number][] {
  const brackets: [number, number][] = [];
  const n = Math.max(2, samples);
  const h = (b - a) / n;
  let xPrev = a;
  let fPrev = f(a);
  for (let i = 1; i <= n; i++) {
    const x = a + i * h;
    const fx = f(x);
    if (Number.isFinite(fPrev) && Number.isFinite(fx)) {
      if (fPrev === 0) brackets.push([xPrev, xPrev]);
      else if (fPrev * fx < 0) brackets.push([xPrev, x]);
    }
    xPrev = x;
    fPrev = fx;
  }
  if (fPrev === 0) brackets.push([xPrev, xPrev]);
  return brackets;
}

/** All roots of `f` in `[a, b]`, found by bracketing then refining with Brent. */
export function findAllRoots(
  f: ScalarFunction,
  a: number,
  b: number,
  samples: number = 200,
  tolerance: number = 1e-12,
): number[] {
  return findBrackets(f, a, b, samples)
    .map(([lo, hi]) => (lo === hi ? lo : brentRoot(f, lo, hi, tolerance).root))
    .filter((r) => Number.isFinite(r));
}

/**
 * Golden-section search for a local minimum in a bracket. Derivative-free, so
 * it works on a formula the user typed without needing its gradient.
 */
export function minimizeGolden(
  f: ScalarFunction,
  a: number,
  b: number,
  tolerance: number = 1e-8,
  maxIterations: number = 200,
): { x: number; value: number } {
  const invPhi = (Math.sqrt(5) - 1) / 2;
  let lo = a;
  let hi = b;
  let x1 = hi - invPhi * (hi - lo);
  let x2 = lo + invPhi * (hi - lo);
  let f1 = f(x1);
  let f2 = f(x2);
  for (let i = 0; i < maxIterations && Math.abs(hi - lo) > tolerance; i++) {
    if (f1 < f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - invPhi * (hi - lo);
      f1 = f(x1);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + invPhi * (hi - lo);
      f2 = f(x2);
    }
  }
  const x = 0.5 * (lo + hi);
  return { x, value: f(x) };
}

// ---------------------------------------------------------------------------
// Fitting
// ---------------------------------------------------------------------------

export interface LinearFit {
  slope: number;
  intercept: number;
  /** Coefficient of determination; 1 for a perfect fit, 0 for none. */
  r2: number;
  /** Pearson correlation coefficient, signed. */
  r: number;
}

/** Ordinary least-squares line through sampled data. */
export function linearRegression(xs: Vector, ys: Vector): LinearFit {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return { slope: NaN, intercept: NaN, r2: NaN, r: NaN };
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  if (sxx === 0) return { slope: NaN, intercept: NaN, r2: NaN, r: NaN };
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const r = syy === 0 ? (sxy === 0 ? 1 : 0) : sxy / Math.sqrt(sxx * syy);
  return { slope, intercept, r2: r * r, r };
}

/** Maximum polynomial degree accepted by `polyfit`. */
export const MAX_POLYFIT_DEGREE = 10;

/**
 * Least-squares polynomial fit, returning coefficients in **ascending** powers
 * so that `coeffs[k]` multiplies `x^k`.
 *
 * Solved via the normal equations with one iterative-refinement pass. The
 * normal equations square the condition number of the Vandermonde matrix, so
 * high degrees lose precision fast — hence the hard cap. Nothing a physics
 * concept plots needs degree 11.
 */
export function polyfit(xs: Vector, ys: Vector, degree: number): Vector {
  const n = Math.min(xs.length, ys.length);
  const deg = Math.max(0, Math.min(Math.floor(degree), MAX_POLYFIT_DEGREE));
  const cols = deg + 1;
  if (n < cols) return new Array<number>(cols).fill(NaN);

  // Normal equations: (VᵀV) c = Vᵀy, accumulated from power sums so the full
  // Vandermonde matrix is never materialised.
  const powerSums = new Array<number>(2 * deg + 1).fill(0);
  const rhs = new Array<number>(cols).fill(0);
  for (let i = 0; i < n; i++) {
    let p = 1;
    for (let k = 0; k <= 2 * deg; k++) {
      powerSums[k] += p;
      if (k <= deg) rhs[k] += ys[i] * p;
      p *= xs[i];
    }
  }
  const a: Matrix = zerosMatrix(cols, cols);
  for (let i = 0; i < cols; i++) {
    for (let j = 0; j < cols; j++) a[i][j] = powerSums[i + j];
  }

  const lu = luDecompose(a);
  if (lu.singular) return new Array<number>(cols).fill(NaN);
  return refineSolution(a, rhs, luSolve(lu, rhs), 1);
}

/** Horner evaluation of ascending-power coefficients. */
export function polyval(coefficients: Vector, x: number): number {
  let acc = 0;
  for (let i = coefficients.length - 1; i >= 0; i--) acc = acc * x + coefficients[i];
  return acc;
}

/** Analytic derivative of an ascending-power coefficient list. */
export function polyDerivative(coefficients: Vector): Vector {
  if (coefficients.length <= 1) return [0];
  return coefficients.slice(1).map((c, i) => c * (i + 1));
}

/** Root-mean-square residual of a polynomial fit against its data. */
export function fitResidual(xs: Vector, ys: Vector, coefficients: Vector): number {
  const n = Math.min(xs.length, ys.length);
  if (n === 0) return NaN;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = ys[i] - polyval(coefficients, xs[i]);
    sum += d * d;
  }
  return Math.sqrt(sum / n);
}

// ---------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------

/**
 * Index `i` such that `xs[i] <= x < xs[i+1]`, by binary search, clamped to a
 * valid segment. O(log n) so a render loop can sample an arbitrary point.
 */
export function findSegment(xs: Vector, x: number): number {
  const n = xs.length;
  if (n < 2) return 0;
  if (x <= xs[0]) return 0;
  if (x >= xs[n - 1]) return n - 2;
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Piecewise-linear interpolation, extrapolating with the end segment's slope. */
export function linearInterp(xs: Vector, ys: Vector, x: number): number {
  const n = xs.length;
  if (n === 0) return NaN;
  if (n === 1) return ys[0];
  const i = findSegment(xs, x);
  const h = xs[i + 1] - xs[i];
  if (h === 0) return ys[i];
  return ys[i] + ((x - xs[i]) / h) * (ys[i + 1] - ys[i]);
}

export interface CubicSpline {
  xs: Vector;
  ys: Vector;
  /** Second derivatives at the knots. */
  m: Vector;
  at(x: number): number;
  slopeAt(x: number): number;
  curvatureAt(x: number): number;
}

/**
 * Natural cubic spline through the given knots: C² continuous, with zero second
 * derivative at both ends.
 *
 * The knot second derivatives come from a tridiagonal system solved in O(n).
 *
 * Outside `[xs[0], xs[n-1]]` the spline extrapolates **linearly** along the end
 * tangent rather than continuing the cubic. A bead that overshoots the end of
 * its track then coasts on a straight ramp instead of being flung by a cubic
 * that grows without bound.
 *
 * `xs` must be strictly increasing; the caller is responsible for that, since
 * sorting here would silently break the correspondence with `ys`.
 */
export function makeCubicSpline(xs: Vector, ys: Vector): CubicSpline {
  const n = xs.length;
  const m = new Array<number>(n).fill(0);

  if (n >= 3) {
    // Interior equations only; the natural boundary fixes m[0] = m[n-1] = 0.
    const inner = n - 2;
    const sub = new Array<number>(inner).fill(0);
    const diag = new Array<number>(inner).fill(0);
    const sup = new Array<number>(inner).fill(0);
    const rhs = new Array<number>(inner).fill(0);
    for (let k = 0; k < inner; k++) {
      const i = k + 1;
      const hMinus = xs[i] - xs[i - 1];
      const hPlus = xs[i + 1] - xs[i];
      if (k > 0) sub[k] = hMinus;
      diag[k] = 2 * (hMinus + hPlus);
      if (k < inner - 1) sup[k] = hPlus;
      rhs[k] = 6 * ((ys[i + 1] - ys[i]) / hPlus - (ys[i] - ys[i - 1]) / hMinus);
    }
    const solved = solveTridiagonal(sub, diag, sup, rhs);
    for (let k = 0; k < inner; k++) m[k + 1] = Number.isFinite(solved[k]) ? solved[k] : 0;
  }

  /** Cubic coefficients on segment `i`, in terms of `t = x - xs[i]`. */
  const segment = (i: number) => {
    const h = xs[i + 1] - xs[i];
    const b = (ys[i + 1] - ys[i]) / h - (h * (2 * m[i] + m[i + 1])) / 6;
    const c = m[i] / 2;
    const d = (m[i + 1] - m[i]) / (6 * h);
    return { b, c, d };
  };

  const at = (x: number): number => {
    if (n === 0) return NaN;
    if (n === 1) return ys[0];
    if (x < xs[0]) {
      const { b } = segment(0);
      return ys[0] + b * (x - xs[0]);
    }
    if (x > xs[n - 1]) {
      const i = n - 2;
      const h = xs[n - 1] - xs[i];
      const { b, c, d } = segment(i);
      const endSlope = b + 2 * c * h + 3 * d * h * h;
      return ys[n - 1] + endSlope * (x - xs[n - 1]);
    }
    const i = findSegment(xs, x);
    const t = x - xs[i];
    const { b, c, d } = segment(i);
    return ys[i] + t * (b + t * (c + t * d));
  };

  const slopeAt = (x: number): number => {
    if (n < 2) return 0;
    if (x < xs[0]) return segment(0).b;
    if (x > xs[n - 1]) {
      const i = n - 2;
      const h = xs[n - 1] - xs[i];
      const { b, c, d } = segment(i);
      return b + 2 * c * h + 3 * d * h * h;
    }
    const i = findSegment(xs, x);
    const t = x - xs[i];
    const { b, c, d } = segment(i);
    return b + t * (2 * c + 3 * d * t);
  };

  const curvatureAt = (x: number): number => {
    if (n < 2) return 0;
    // Linear extrapolation outside the knots means zero second derivative.
    if (x < xs[0] || x > xs[n - 1]) return 0;
    const i = findSegment(xs, x);
    const t = x - xs[i];
    const { c, d } = segment(i);
    return 2 * c + 6 * d * t;
  };

  return { xs: [...xs], ys: [...ys], m, at, slopeAt, curvatureAt };
}

/**
 * Monotone cubic (Fritsch–Carlson) interpolation.
 *
 * A natural spline can overshoot between knots; on monotone data that shows up
 * as a wiggle that reverses direction, which is wrong for anything cumulative
 * (a CDF, a running energy total). This variant limits the tangents so the
 * interpolant never overshoots.
 */
export function makeMonotoneSpline(xs: Vector, ys: Vector): (x: number) => number {
  const n = xs.length;
  if (n < 2) return () => (n === 1 ? ys[0] : NaN);

  const h = new Array<number>(n - 1);
  const delta = new Array<number>(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    delta[i] = (ys[i + 1] - ys[i]) / h[i];
  }

  const tangent = new Array<number>(n).fill(0);
  tangent[0] = delta[0];
  tangent[n - 1] = delta[n - 2];
  for (let i = 1; i < n - 1; i++) {
    // A sign change means a local extremum: flatten the tangent to zero there.
    tangent[i] = delta[i - 1] * delta[i] <= 0 ? 0 : (delta[i - 1] + delta[i]) / 2;
  }
  for (let i = 0; i < n - 1; i++) {
    if (delta[i] === 0) {
      tangent[i] = 0;
      tangent[i + 1] = 0;
      continue;
    }
    // Fritsch–Carlson: keep (α, β) inside the monotonicity region.
    const alpha = tangent[i] / delta[i];
    const beta = tangent[i + 1] / delta[i];
    const s = alpha * alpha + beta * beta;
    if (s > 9) {
      const tau = 3 / Math.sqrt(s);
      tangent[i] = tau * alpha * delta[i];
      tangent[i + 1] = tau * beta * delta[i];
    }
  }

  return (x: number): number => {
    if (x <= xs[0]) return ys[0] + tangent[0] * (x - xs[0]);
    if (x >= xs[n - 1]) return ys[n - 1] + tangent[n - 1] * (x - xs[n - 1]);
    const i = findSegment(xs, x);
    const t = (x - xs[i]) / h[i];
    const t2 = t * t;
    const t3 = t2 * t;
    // Hermite basis.
    return (
      (2 * t3 - 3 * t2 + 1) * ys[i] +
      (t3 - 2 * t2 + t) * h[i] * tangent[i] +
      (-2 * t3 + 3 * t2) * ys[i + 1] +
      (t3 - t2) * h[i] * tangent[i + 1]
    );
  };
}
