/**
 * Numerical calculus correctness.
 *
 * Analytic answers are used wherever one exists, so a failure means the
 * algorithm is wrong rather than that a golden number drifted.
 */

import { describe, it, expect } from 'vitest';
import {
  derivative,
  secondDerivative,
  partialDerivative,
  gradient,
  derivativeOfSamples,
  integrate,
  integrateFixed,
  trapezoid,
  cumulativeTrapezoid,
  bisectRoot,
  brentRoot,
  newtonRoot,
  findBrackets,
  findAllRoots,
  minimizeGolden,
  linearRegression,
  polyfit,
  polyval,
  polyDerivative,
  fitResidual,
  findSegment,
  linearInterp,
  makeCubicSpline,
  makeMonotoneSpline,
  MAX_POLYFIT_DEGREE,
} from '../calculus';

describe('differentiation', () => {
  it('differentiates polynomials exactly', () => {
    // d/dx x³ = 3x² → 12 at x = 2
    expect(derivative((x) => x ** 3, 2).value).toBeCloseTo(12, 9);
    expect(derivative((_x) => 5, 3).value).toBeCloseTo(0, 12);
    expect(derivative((x) => 7 * x - 2, 100).value).toBeCloseTo(7, 8);
  });

  it('differentiates transcendentals and reports a tight error bar', () => {
    const r = derivative(Math.sin, Math.PI / 3);
    expect(r.value).toBeCloseTo(Math.cos(Math.PI / 3), 11);
    expect(r.error).toBeLessThan(1e-9);

    expect(derivative(Math.exp, 1).value).toBeCloseTo(Math.E, 9);
    expect(derivative(Math.log, 2).value).toBeCloseTo(0.5, 10);
    // d/dx tan(x) = sec²(x)
    expect(derivative(Math.tan, 0.4).value).toBeCloseTo(1 / Math.cos(0.4) ** 2, 9);
  });

  it('works at x = 0, where a relative step size would collapse', () => {
    expect(derivative(Math.cos, 0).value).toBeCloseTo(0, 9);
    expect(derivative((x) => x ** 2 + 3 * x, 0).value).toBeCloseTo(3, 9);
  });

  it('computes second derivatives', () => {
    // d²/dx² x⁴ = 12x² → 48 at x = 2
    expect(secondDerivative((x) => x ** 4, 2)).toBeCloseTo(48, 5);
    expect(secondDerivative(Math.sin, 1)).toBeCloseTo(-Math.sin(1), 6);
    expect(secondDerivative((x) => 3 * x + 1, 5)).toBeCloseTo(0, 6);
  });

  it('takes partial derivatives and gradients', () => {
    // f(x, y) = x²y + y³ → ∇f = (2xy, x² + 3y²)
    const f = (v: number[]) => v[0] ** 2 * v[1] + v[1] ** 3;
    expect(partialDerivative(f, [2, 3], 0)).toBeCloseTo(12, 6);
    expect(partialDerivative(f, [2, 3], 1)).toBeCloseTo(4 + 27, 6);
    const g = gradient(f, [2, 3]);
    expect(g[0]).toBeCloseTo(12, 6);
    expect(g[1]).toBeCloseTo(31, 6);
  });

  it('differentiates sampled data, including uneven spacing', () => {
    const xs = [0, 0.5, 1, 2, 4];
    const ys = xs.map((x) => x * x);
    const d = derivativeOfSamples(xs, ys);
    // Interior points of a quadratic are exact under a three-point formula.
    expect(d[1]).toBeCloseTo(1, 9);
    expect(d[2]).toBeCloseTo(2, 9);
    expect(d[3]).toBeCloseTo(4, 9);
    // One-sided ends carry first-order error.
    expect(d[0]).toBeCloseTo(0.5, 9);
    expect(derivativeOfSamples([1], [1])[0]).toBeNaN();
  });
});

describe('quadrature', () => {
  it('integrates polynomials exactly', () => {
    // ∫₀¹ x² = 1/3
    const r = integrate((x) => x * x, 0, 1);
    expect(r.value).toBeCloseTo(1 / 3, 12);
    expect(r.converged).toBe(true);
    expect(integrate((_x) => 3, 0, 4).value).toBeCloseTo(12, 12);
  });

  it('integrates transcendentals', () => {
    // ∫₀^π sin = 2
    expect(integrate(Math.sin, 0, Math.PI).value).toBeCloseTo(2, 11);
    // ∫₁^e 1/x = 1
    expect(integrate((x) => 1 / x, 1, Math.E).value).toBeCloseTo(1, 11);
    // ∫₋₆⁶ exp(−x²) ≈ √π; the tail beyond ±6 is ~4e-17, far below the ask, so
    // the tolerance must be requested rather than assumed — the default 1e-10
    // is honoured to 8e-11, which is correct but not what is asserted here.
    expect(integrate((x) => Math.exp(-x * x), -6, 6, 1e-14).value)
      .toBeCloseTo(Math.sqrt(Math.PI), 13);
  });

  it('respects orientation and the degenerate interval', () => {
    expect(integrate(Math.sin, Math.PI, 0).value).toBeCloseTo(-2, 11);
    expect(integrate(Math.sin, 1, 1).value).toBe(0);
  });

  it('concentrates its samples on a sharp peak', () => {
    // A narrow Lorentzian: ∫ 1/(1 + 10000x²) over [−1,1] = atan(100)/50, with
    // essentially all of the area inside |x| < 0.05.
    const exact = Math.atan(100) / 50;
    const sampledAt: number[] = [];
    const peak = (x: number) => {
      sampledAt.push(x);
      return 1 / (1 + 10000 * x * x);
    };

    const r = integrate(peak, -1, 1, 1e-11);
    expect(r.value).toBeCloseTo(exact, 10);
    expect(r.converged).toBe(true);
    // It meets the tolerance it was given, which is the contract.
    expect(Math.abs(r.value - exact)).toBeLessThan(1e-11);

    // The peak occupies 2.5% of the domain but takes most of the samples. This
    // is the property adaptivity buys — not raw accuracy per evaluation, since
    // uniform Simpson happens to converge geometrically on a Lorentzian.
    const nearPeak = sampledAt.filter((x) => Math.abs(x) < 0.05).length;
    expect(nearPeak / sampledAt.length).toBeGreaterThan(0.5);
  });

  it('survives an endpoint singularity without returning NaN', () => {
    // 1/√x diverges at 0 but is integrable; the sample there is skipped.
    const r = integrate((x) => 1 / Math.sqrt(x), 0, 1, 1e-6);
    expect(Number.isFinite(r.value)).toBe(true);
    expect(r.value).toBeGreaterThan(1.9);
  });

  it('reports non-convergence rather than pretending', () => {
    const r = integrate((x) => Math.sin(1 / (x + 1e-12)), 0, 1, 1e-14, 6);
    expect(r.converged).toBe(false);
  });

  it('integrates with a fixed panel count', () => {
    expect(integrateFixed((x) => x * x, 0, 1, 100)).toBeCloseTo(1 / 3, 12);
    // Odd panel counts are rounded up to satisfy Simpson's rule.
    expect(integrateFixed(Math.sin, 0, Math.PI, 51)).toBeCloseTo(2, 6);
    expect(integrateFixed((x) => x, 0, 1, 1)).toBeCloseTo(0.5, 12);
  });

  it('integrates sampled data by trapezoid, cumulatively too', () => {
    const xs = Array.from({ length: 201 }, (_, i) => i / 200);
    const ys = xs.map((x) => x * x);
    expect(trapezoid(xs, ys)).toBeCloseTo(1 / 3, 4);
    const cum = cumulativeTrapezoid(xs, ys);
    expect(cum.length).toBe(xs.length);
    expect(cum[0]).toBe(0);
    expect(cum[cum.length - 1]).toBeCloseTo(1 / 3, 4);
    // The running total at the halfway point is (1/2)³/3.
    expect(cum[100]).toBeCloseTo(1 / 24, 4);
  });
});

describe('root-finding', () => {
  it('bisects to a root', () => {
    const r = bisectRoot((x) => x * x - 2, 0, 2);
    expect(r.converged).toBe(true);
    expect(r.root).toBeCloseTo(Math.SQRT2, 10);
  });

  it('refuses an unbracketed interval instead of guessing', () => {
    expect(bisectRoot((x) => x * x + 1, -1, 1).converged).toBe(false);
    expect(bisectRoot((x) => x * x + 1, -1, 1).root).toBeNaN();
    expect(brentRoot((x) => x * x + 1, -1, 1).converged).toBe(false);
  });

  it('returns an endpoint that is already a root', () => {
    expect(bisectRoot((x) => x, 0, 1).root).toBe(0);
    expect(brentRoot((x) => x - 1, 0, 1).root).toBe(1);
  });

  it('finds roots with Brent, faster than bisection', () => {
    const f = (x: number) => x * x - 2;
    const brent = brentRoot(f, 0, 2);
    const bisect = bisectRoot(f, 0, 2);
    expect(brent.root).toBeCloseTo(Math.SQRT2, 12);
    expect(brent.converged).toBe(true);
    expect(brent.iterations).toBeLessThan(bisect.iterations);
  });

  it('handles a Brent case that defeats naive secant', () => {
    // A near-flat region beside a steep one; pure secant crawls here.
    const r = brentRoot((x) => x ** 3 - 2 * x - 5, 2, 3);
    expect(r.root).toBeCloseTo(2.0945514815423265, 10);
    expect(r.converged).toBe(true);

    // Root at a bracket edge with an extreme scale difference.
    const s = brentRoot((x) => Math.exp(x) - 1e-8, -30, 0);
    expect(s.converged).toBe(true);
    expect(Math.exp(s.root)).toBeCloseTo(1e-8, 12);
  });

  it('converges with Newton and reports divergence', () => {
    expect(newtonRoot((x) => x * x - 2, 1).root).toBeCloseTo(Math.SQRT2, 12);
    // Analytic derivative path.
    expect(newtonRoot((x) => Math.cos(x) - x, 1, (x) => -Math.sin(x) - 1).root)
      .toBeCloseTo(0.7390851332151607, 10);
    // Zero derivative at the start cannot proceed.
    expect(newtonRoot((x) => x * x + 1, 0).converged).toBe(false);
  });

  it('brackets and then finds every root in a range', () => {
    // sin has roots at 0, ±π, ±2π …
    const brackets = findBrackets(Math.sin, -0.5, 7, 100);
    expect(brackets.length).toBe(3);
    const roots = findAllRoots(Math.sin, -0.5, 7, 100);
    expect(roots.length).toBe(3);
    expect(roots[0]).toBeCloseTo(0, 9);
    expect(roots[1]).toBeCloseTo(Math.PI, 9);
    expect(roots[2]).toBeCloseTo(2 * Math.PI, 9);
  });

  it('reports a root that lands exactly on a sample as a zero-width bracket', () => {
    const brackets = findBrackets((x) => x, -1, 1, 2);
    expect(brackets).toEqual([[0, 0]]);
    expect(findAllRoots((x) => x, -1, 1, 2)).toEqual([0]);
  });

  it('finds a local minimum without derivatives', () => {
    // (x − 3)² + 1 minimised at x = 3.
    const r = minimizeGolden((x) => (x - 3) ** 2 + 1, 0, 10);
    expect(r.x).toBeCloseTo(3, 6);
    expect(r.value).toBeCloseTo(1, 10);
    // The projectile-range analogue: maximise sin(2θ) by minimising its negative.
    const best = minimizeGolden((t) => -Math.sin(2 * t), 0, Math.PI / 2);
    expect(best.x).toBeCloseTo(Math.PI / 4, 6);
  });
});

describe('fitting', () => {
  it('regresses a perfect line', () => {
    const xs = [0, 1, 2, 3, 4];
    const fit = linearRegression(xs, xs.map((x) => 3 * x + 1));
    expect(fit.slope).toBeCloseTo(3, 12);
    expect(fit.intercept).toBeCloseTo(1, 12);
    expect(fit.r2).toBeCloseTo(1, 12);
  });

  it('reports a negative correlation and a poor fit honestly', () => {
    const down = linearRegression([0, 1, 2, 3], [3, 2, 1, 0]);
    expect(down.slope).toBeCloseTo(-1, 12);
    expect(down.r).toBeCloseTo(-1, 12);
    // Flat data has no explanatory power.
    const flat = linearRegression([0, 1, 2, 3], [5, 5, 5, 5]);
    expect(flat.slope).toBeCloseTo(0, 12);
    expect(linearRegression([1], [1]).slope).toBeNaN();
    // A vertical relation has no least-squares slope.
    expect(linearRegression([2, 2, 2], [1, 2, 3]).slope).toBeNaN();
  });

  it('fits a polynomial that passes through exact data', () => {
    const xs = [-2, -1, 0, 1, 2, 3];
    // 2x² − 3x + 1, ascending coefficients [1, −3, 2].
    const ys = xs.map((x) => 2 * x * x - 3 * x + 1);
    const c = polyfit(xs, ys, 2);
    expect(c[0]).toBeCloseTo(1, 8);
    expect(c[1]).toBeCloseTo(-3, 8);
    expect(c[2]).toBeCloseTo(2, 8);
    expect(fitResidual(xs, ys, c)).toBeLessThan(1e-8);
  });

  it('fits a mean when asked for degree 0 and clamps an absurd degree', () => {
    expect(polyfit([0, 1, 2], [1, 2, 3], 0)[0]).toBeCloseTo(2, 10);
    const wide = polyfit(
      Array.from({ length: 30 }, (_, i) => i / 29),
      Array.from({ length: 30 }, (_, i) => Math.sin(i / 29)),
      50,
    );
    expect(wide.length).toBe(MAX_POLYFIT_DEGREE + 1);
  });

  it('returns NaN when there is not enough data to determine the fit', () => {
    expect(polyfit([1, 2], [1, 2], 5).every(Number.isNaN)).toBe(true);
  });

  it('evaluates and differentiates coefficient lists', () => {
    // 1 + 2x + 3x² at x = 2 → 1 + 4 + 12 = 17
    expect(polyval([1, 2, 3], 2)).toBe(17);
    expect(polyval([], 5)).toBe(0);
    expect(polyDerivative([1, 2, 3])).toEqual([2, 6]);
    expect(polyDerivative([7])).toEqual([0]);
  });
});

describe('interpolation', () => {
  const xs = [0, 1, 2, 3, 4];

  it('locates the containing segment, clamping at both ends', () => {
    expect(findSegment(xs, -5)).toBe(0);
    expect(findSegment(xs, 0)).toBe(0);
    expect(findSegment(xs, 2.5)).toBe(2);
    expect(findSegment(xs, 4)).toBe(3);
    expect(findSegment(xs, 99)).toBe(3);
    expect(findSegment([7], 3)).toBe(0);
  });

  it('interpolates linearly and extrapolates on the end slope', () => {
    const ys = xs.map((x) => 2 * x);
    expect(linearInterp(xs, ys, 1.5)).toBeCloseTo(3, 12);
    expect(linearInterp(xs, ys, -1)).toBeCloseTo(-2, 12);
    expect(linearInterp(xs, ys, 10)).toBeCloseTo(20, 12);
    expect(linearInterp([], [], 1)).toBeNaN();
    expect(linearInterp([3], [9], 1)).toBe(9);
  });

  it('builds a cubic spline that passes through every knot', () => {
    const ys = [0, 1, 0, -1, 0];
    const s = makeCubicSpline(xs, ys);
    for (let i = 0; i < xs.length; i++) expect(s.at(xs[i])).toBeCloseTo(ys[i], 12);
    // Natural boundary: zero curvature at both ends.
    expect(s.curvatureAt(xs[0])).toBeCloseTo(0, 10);
    expect(s.m[0]).toBe(0);
    expect(s.m[xs.length - 1]).toBe(0);
  });

  it('reproduces a cubic exactly where the natural boundary allows', () => {
    // A spline through samples of a smooth function must track it closely away
    // from the ends, where the zero-curvature condition is wrong for x³.
    const knots = Array.from({ length: 21 }, (_, i) => i * 0.25);
    const s = makeCubicSpline(knots, knots.map((x) => Math.sin(x)));
    for (const x of [1.1, 2.37, 3.9]) {
      expect(s.at(x)).toBeCloseTo(Math.sin(x), 4);
      expect(s.slopeAt(x)).toBeCloseTo(Math.cos(x), 3);
      expect(s.curvatureAt(x)).toBeCloseTo(-Math.sin(x), 2);
    }
  });

  it('is C¹ and C² continuous across a knot', () => {
    const s = makeCubicSpline(xs, [0, 2, 1, 3, 0]);
    // Probing at ±eps cannot show exact continuity: the two samples legitimately
    // differ by 2·eps·|S''| even for a perfectly C¹ spline. What distinguishes
    // C¹ from a kink is that the gap *vanishes with eps*, so assert it shrinks
    // by the same factor eps does. A C⁰ join would hold the gap constant.
    for (const knot of [1, 2, 3]) {
      const gapAt = (eps: number) => Math.abs(s.slopeAt(knot - eps) - s.slopeAt(knot + eps));
      const coarse = gapAt(1e-5);
      const fine = gapAt(1e-7);
      expect(coarse).toBeGreaterThan(0);
      expect(fine).toBeLessThan(coarse / 50);
      // The gap is 2·eps·curvature, so it predicts the second derivative.
      expect(coarse / 2e-5).toBeCloseTo(Math.abs(s.curvatureAt(knot)), 3);
      // Curvature is continuous too, which is what makes the spline C². The
      // residual gap is 2·eps·S''', and S''' jumps across a knot, so the probe
      // offset shows up here as well — hence a tolerance, not equality.
      expect(s.curvatureAt(knot - 1e-9)).toBeCloseTo(s.curvatureAt(knot + 1e-9), 7);
    }
  });

  it('extrapolates linearly rather than letting the cubic run away', () => {
    const s = makeCubicSpline(xs, [0, 1, 4, 9, 16]);
    const endSlope = s.slopeAt(4);
    expect(s.at(10)).toBeCloseTo(16 + endSlope * 6, 9);
    expect(s.curvatureAt(10)).toBe(0);
    // The same on the low side.
    const startSlope = s.slopeAt(0);
    expect(s.at(-3)).toBeCloseTo(0 + startSlope * -3, 9);
  });

  it('degrades gracefully to a line for two knots and a constant for one', () => {
    const two = makeCubicSpline([0, 2], [1, 5]);
    expect(two.at(1)).toBeCloseTo(3, 12);
    expect(two.curvatureAt(1)).toBeCloseTo(0, 12);
    expect(makeCubicSpline([4], [9]).at(100)).toBe(9);
    expect(makeCubicSpline([], []).at(0)).toBeNaN();
  });

  it('keeps a monotone spline monotone where a natural spline overshoots', () => {
    // A step-like monotone dataset is the classic overshoot case.
    const mx = [0, 1, 2, 3, 4, 5];
    const my = [0, 0, 0, 1, 1, 1];
    const mono = makeMonotoneSpline(mx, my);
    const natural = makeCubicSpline(mx, my);

    let monoMin = Infinity;
    let naturalMin = Infinity;
    for (let x = 0; x <= 5; x += 0.01) {
      monoMin = Math.min(monoMin, mono(x));
      naturalMin = Math.min(naturalMin, natural.at(x));
    }
    // The monotone variant never dips below the data's own minimum.
    expect(monoMin).toBeGreaterThanOrEqual(-1e-12);
    // The natural spline does, which is exactly why the variant exists.
    expect(naturalMin).toBeLessThan(-1e-6);

    for (let i = 0; i < mx.length; i++) expect(mono(mx[i])).toBeCloseTo(my[i], 12);
    // Monotone and non-decreasing throughout.
    let prev = -Infinity;
    for (let x = 0; x <= 5; x += 0.05) {
      const v = mono(x);
      expect(v).toBeGreaterThanOrEqual(prev - 1e-12);
      prev = v;
    }
  });

  it('handles the degenerate monotone cases', () => {
    expect(makeMonotoneSpline([1], [2])(99)).toBe(2);
    expect(makeMonotoneSpline([], [])(0)).toBeNaN();
    const line = makeMonotoneSpline([0, 1], [0, 2]);
    expect(line(0.5)).toBeCloseTo(1, 12);
    expect(line(-1)).toBeCloseTo(-2, 12);
    expect(line(2)).toBeCloseTo(4, 12);
  });
});
