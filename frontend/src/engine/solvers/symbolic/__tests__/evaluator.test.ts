/**
 * Regression suite for the formula evaluator.
 *
 * The first block pins the seven defects the physics-kernel audit found — each
 * `it` there corresponds to a behaviour that was previously wrong.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import {
  evaluate,
  evaluateOverRange,
  evaluateOver2DGrid,
  evaluateWithDiagnostics,
  clearDiagnostics,
  getDiagnostics,
  compile,
  tryCompile,
  parseFormula,
  preprocess,
  tokenize,
  findUnresolvedSymbols,
  isEvaluable,
  floorMod,
  erf,
  gammaFn,
  factorial,
  besselJ0,
  besselJ1,
  hermite,
  legendre,
  laguerre,
} from '../evaluator';

beforeEach(() => {
  clearDiagnostics();
});

describe('audit regressions', () => {
  it('multiplies implicitly across a whole product chain', () => {
    // Previously stopped after `1/2` and silently dropped `m v^2`.
    expect(evaluate('1/2 m v^2', { m: 2, v: 3 })).toBeCloseTo(9, 10);
  });

  it('handles number-adjacent-variable implicit multiplication', () => {
    expect(evaluate('2x', { x: 5 })).toBe(10);
    expect(evaluate('3a b', { a: 2, b: 4 })).toBe(24);
    expect(evaluate('2PI', {})).toBeCloseTo(2 * Math.PI, 10);
  });

  it('handles call-adjacent-call implicit multiplication', () => {
    expect(evaluate('sin(x)cos(x)', { x: 0.5 })).toBeCloseTo(0.4207, 4);
  });

  it('handles paren-adjacent-paren implicit multiplication', () => {
    expect(evaluate('(1+2)(3+4)', {})).toBe(21);
  });

  it('returns NaN for an unresolved symbol instead of fuzzy-matching it', () => {
    // The old prefix fallback resolved `theta` to `t`, the simulation time.
    expect(evaluate('theta', { t: 5 })).toBeNaN();
    expect(evaluate('theta', { theta: 0.3 })).toBe(0.3);
  });

  it('does not treat a trailing unit as an implicit success', () => {
    expect(evaluate('5 kg', {})).toBeNaN();
  });

  it('supports conditionals', () => {
    expect(evaluate('if(x>0,1,-1)', { x: 1 })).toBe(1);
    expect(evaluate('if(x>0,1,-1)', { x: -1 })).toBe(-1);
  });

  it('uses floor semantics for mod', () => {
    expect(evaluate('mod(-1,3)', {})).toBe(2);
    expect(floorMod(-1, 3)).toBe(2);
    expect(floorMod(7, 3)).toBe(1);
    // JS `%` keeps truncated semantics, on purpose.
    expect(evaluate('-1 % 3', {})).toBe(-1);
  });

  it('rejects trailing garbage rather than silently truncating', () => {
    expect(() => parseFormula('2 + 3 )')).toThrow();
    expect(evaluate('2 + 3 )', {})).toBeNaN();
  });

  it('rejects unknown characters rather than skipping them', () => {
    expect(() => tokenize('2 @ 3')).toThrow('Unexpected character');
  });
});

describe('arithmetic & precedence', () => {
  it('applies standard precedence', () => {
    expect(evaluate('2 + 3 * 4', {})).toBe(14);
    expect(evaluate('(2 + 3) * 4', {})).toBe(20);
    expect(evaluate('2 - 3 - 4', {})).toBe(-5);
    expect(evaluate('12 / 3 / 2', {})).toBe(2);
  });

  it('makes ^ right-associative and tighter than unary minus', () => {
    expect(evaluate('2^3^2', {})).toBe(512);
    expect(evaluate('-2^2', {})).toBe(-4);
    expect(evaluate('2^-3', {})).toBeCloseTo(0.125, 10);
    expect(evaluate('2**3', {})).toBe(8);
  });

  it('handles stacked unary operators', () => {
    expect(evaluate('--5', {})).toBe(5);
    expect(evaluate('-(-5)', {})).toBe(5);
    expect(evaluate('2 - -3', {})).toBe(5);
    expect(evaluate('!0', {})).toBe(1);
    expect(evaluate('!5', {})).toBe(0);
  });

  it('parses scientific notation without eating a following variable', () => {
    expect(evaluate('1.5e3', {})).toBe(1500);
    expect(evaluate('2e-3', {})).toBeCloseTo(0.002, 12);
    expect(evaluate('2 e', { e: 7 })).toBe(14);
    expect(evaluate('.5', {})).toBe(0.5);
  });

  it('returns NaN for non-finite results', () => {
    expect(evaluate('1/0', {})).toBeNaN();
    expect(evaluate('ln(0)', {})).toBeNaN();
    expect(evaluate('sqrt(-1)', {})).toBeNaN();
    expect(evaluate('', {})).toBeNaN();
  });
});

describe('comparison, logic and ternary', () => {
  it('evaluates comparisons to 1 or 0', () => {
    expect(evaluate('3 < 5', {})).toBe(1);
    expect(evaluate('3 >= 5', {})).toBe(0);
    expect(evaluate('3 == 3', {})).toBe(1);
    expect(evaluate('3 != 3', {})).toBe(0);
    expect(evaluate('3 = 3', {})).toBe(1); // a lone `=` is read as `==`
  });

  it('short-circuits && and ||', () => {
    expect(evaluate('0 && unknown_symbol', {})).toBe(0);
    expect(getDiagnostics().filter((d) => d.kind === 'unknown_variable')).toHaveLength(0);
    expect(evaluate('1 || unknown_symbol', {})).toBe(1);
  });

  it('accepts the ternary operator, right-associatively', () => {
    expect(evaluate('x > 0 ? 1 : -1', { x: 3 })).toBe(1);
    expect(evaluate('x > 0 ? 1 : x < 0 ? -1 : 0', { x: 0 })).toBe(0);
    expect(evaluate('x > 0 ? 1 : x < 0 ? -1 : 0', { x: -2 })).toBe(-1);
  });

  it('accepts word forms of the logical operators', () => {
    expect(evaluate('1 and 1', {})).toBe(1);
    expect(evaluate('0 or 1', {})).toBe(1);
  });

  it('treats comparison as looser than arithmetic', () => {
    expect(evaluate('2 + 3 > 4', {})).toBe(1);
    expect(evaluate('2 * 3 == 6', {})).toBe(1);
  });
});

describe('functions', () => {
  it('evaluates trigonometry and its inverses', () => {
    expect(evaluate('sin(PI/2)', {})).toBeCloseTo(1, 12);
    expect(evaluate('cos(0)', {})).toBe(1);
    expect(evaluate('atan2(1,1)', {})).toBeCloseTo(Math.PI / 4, 12);
    expect(evaluate('sinc(0)', {})).toBe(1);
    expect(evaluate('degrees(PI)', {})).toBeCloseTo(180, 10);
    expect(evaluate('radians(180)', {})).toBeCloseTo(Math.PI, 12);
  });

  it('evaluates logs with an optional base', () => {
    expect(evaluate('ln(E)', {})).toBeCloseTo(1, 12);
    expect(evaluate('log10(1000)', {})).toBeCloseTo(3, 12);
    expect(evaluate('log2(8)', {})).toBeCloseTo(3, 12);
    expect(evaluate('log(8, 2)', {})).toBeCloseTo(3, 12);
    expect(evaluate('log(E)', {})).toBeCloseTo(1, 12);
  });

  it('evaluates clamp, lerp, hypot and heaviside', () => {
    expect(evaluate('clamp(5, 0, 3)', {})).toBe(3);
    expect(evaluate('clamp(-5, 0, 3)', {})).toBe(0);
    expect(evaluate('lerp(0, 10, 0.25)', {})).toBe(2.5);
    expect(evaluate('hypot(3, 4)', {})).toBe(5);
    expect(evaluate('heaviside(-1)', {})).toBe(0);
    expect(evaluate('heaviside(1)', {})).toBe(1);
    expect(evaluate('heaviside(0)', {})).toBe(0.5);
    expect(evaluate('heaviside(0, 1)', {})).toBe(1);
  });

  it('evaluates piecewise with and without a default', () => {
    const f = 'piecewise(x < 0, -1, x > 0, 1, 0)';
    expect(evaluate(f, { x: -3 })).toBe(-1);
    expect(evaluate(f, { x: 3 })).toBe(1);
    expect(evaluate(f, { x: 0 })).toBe(0);
    expect(evaluate('piecewise(x > 0, 1)', { x: -1 })).toBeNaN();
  });

  it('evaluates sum() with a bound index', () => {
    expect(evaluate('sum(i, 1, 10, i)', {})).toBe(55);
    expect(evaluate('sum(i, 1, 3, i^2)', {})).toBe(14);
    expect(evaluate('sum(n, 1, 4, n x)', { x: 2 })).toBe(20);
    expect(evaluate('prod(i, 1, 5, i)', {})).toBe(120);
  });

  it('does not leak the sum index into the caller scope', () => {
    const params = { x: 2 };
    expect(evaluate('sum(i, 1, 3, i)', params)).toBe(6);
    expect('i' in params).toBe(false);
  });

  it('evaluates flat-list vector helpers', () => {
    expect(evaluate('norm(3, 4)', {})).toBe(5);
    expect(evaluate('dot(1, 2, 3, 4)', {})).toBe(11); // (1,2)·(3,4)
    expect(evaluate('cross(1, 0, 0, 1)', {})).toBe(1);
    expect(evaluate('cross(1, 0, 0, 0, 1, 0)', {})).toBeCloseTo(1, 12);
  });

  it('reports arity and unknown-function errors', () => {
    const a = evaluateWithDiagnostics('sin(1, 2)', {});
    expect(a.value).toBeNaN();
    expect(a.diagnostics[0].kind).toBe('bad_arity');

    const b = evaluateWithDiagnostics('flurb(2)', {});
    expect(b.value).toBeNaN();
    expect(b.diagnostics[0].kind).toBe('unknown_function');
  });

  it('is case-insensitive in function names', () => {
    expect(evaluate('SIN(0)', {})).toBe(0);
    expect(evaluate('Sqrt(9)', {})).toBe(3);
  });
});

describe('special functions', () => {
  it('computes erf accurately', () => {
    expect(erf(0)).toBe(0);
    expect(erf(0.5)).toBeCloseTo(0.5204998778, 9);
    expect(erf(1)).toBeCloseTo(0.8427007929, 9);
    expect(erf(2)).toBeCloseTo(0.995322265, 9);
    expect(erf(-1)).toBeCloseTo(-0.8427007929, 9);
    expect(evaluate('erfc(1)', {})).toBeCloseTo(0.1572992071, 9);
  });

  it('computes gamma and factorial', () => {
    expect(gammaFn(5)).toBeCloseTo(24, 8);
    expect(gammaFn(0.5)).toBeCloseTo(Math.sqrt(Math.PI), 10);
    expect(factorial(5)).toBe(120);
    expect(factorial(0)).toBe(1);
    expect(factorial(0.5)).toBeCloseTo(Math.sqrt(Math.PI) / 2, 8);
    expect(evaluate('binomial(5, 2)', {})).toBe(10);
  });

  it('computes Bessel J0 and J1', () => {
    expect(besselJ0(0)).toBeCloseTo(1, 7);
    expect(besselJ0(1)).toBeCloseTo(0.7651976866, 7);
    expect(besselJ0(2.404825558)).toBeCloseTo(0, 7); // first zero
    expect(besselJ1(0)).toBeCloseTo(0, 7);
    expect(besselJ1(1)).toBeCloseTo(0.4400505857, 7);
    expect(besselJ0(10)).toBeCloseTo(-0.2459357644, 7);
  });

  it('computes orthogonal polynomials', () => {
    // H0..H3 = 1, 2x, 4x²−2, 8x³−12x
    expect(hermite(0, 3)).toBe(1);
    expect(hermite(1, 3)).toBe(6);
    expect(hermite(2, 3)).toBeCloseTo(34, 10);
    expect(hermite(3, 2)).toBeCloseTo(40, 10);

    // P2(x) = (3x²−1)/2
    expect(legendre(2, 0.5)).toBeCloseTo(-0.125, 10);
    expect(legendre(3, 1)).toBeCloseTo(1, 10);

    // L2(x) = 1 − 2x + x²/2
    expect(laguerre(2, 1)).toBeCloseTo(-0.5, 10);
    expect(laguerre(0, 7)).toBe(1);
  });
});

describe('constants and aliases', () => {
  it('exposes math constants', () => {
    expect(evaluate('PI', {})).toBeCloseTo(Math.PI, 12);
    expect(evaluate('TAU', {})).toBeCloseTo(2 * Math.PI, 12);
    expect(evaluate('pi', {})).toBeCloseTo(Math.PI, 12);
  });

  it('exposes physical constants under unambiguous names only', () => {
    expect(evaluate('c_light', {})).toBe(299792458);
    expect(evaluate('hbar', {})).toBeCloseTo(1.054571817e-34, 40);
    expect(evaluate('k_B', {})).toBeCloseTo(1.380649e-23, 30);
    // Single letters stay free for spec variables.
    expect(evaluate('c', {})).toBeNaN();
    expect(evaluate('e', {})).toBeNaN();
    expect(evaluate('h', {})).toBeNaN();
    expect(evaluate('G', {})).toBeNaN();
  });

  it('lets spec parameters shadow constants', () => {
    expect(evaluate('c_light', { c_light: 3 })).toBe(3);
    expect(evaluate('e', { e: 0.8 })).toBe(0.8);
  });

  it('resolves Greek symbols through the explicit alias table', () => {
    expect(evaluate('θ', { theta: 0.4 })).toBe(0.4);
    expect(evaluate('ω t', { omega: 2, t: 3 })).toBe(6);
    expect(evaluate('λ', { wavelength: 500 })).toBe(500);
    expect(evaluate('π', {})).toBeCloseTo(Math.PI, 12);
  });
});

describe('preprocessing', () => {
  it('strips language prefixes', () => {
    expect(preprocess('Math.sin(x)')).toBe('sin(x)');
    expect(preprocess('np.cos(x)')).toBe('cos(x)');
    expect(evaluate('Math.sqrt(16)', {})).toBe(4);
    expect(evaluate('np.pi', {})).toBeCloseTo(Math.PI, 12);
  });

  it('normalises unicode operators and superscripts', () => {
    expect(evaluate('2 × 3', {})).toBe(6);
    expect(evaluate('6 ÷ 3', {})).toBe(2);
    expect(evaluate('x²', { x: 4 })).toBe(16);
    expect(evaluate('x³ + 1', { x: 2 })).toBe(9);
    expect(evaluate('3 ≤ 3', {})).toBe(1);
    expect(evaluate('√16', {})).toBe(4);
    expect(evaluate('√(x)', { x: 25 })).toBe(5);
  });
});

describe('compile & caching', () => {
  it('parses once and evaluates many times', () => {
    const fn = compile('a x^2 + b x + c0');
    expect(fn({ a: 1, b: 2, c0: 3, x: 2 })).toBe(11);
    expect(fn({ a: 1, b: 2, c0: 3, x: 0 })).toBe(3);
    expect(fn({ a: 2, b: 0, c0: 0, x: 3 })).toBe(18);
  });

  it('throws from compile but not from tryCompile', () => {
    expect(() => compile('2 +')).toThrow();
    expect(tryCompile('2 +')).toBeNull();
    expect(getDiagnostics().some((d) => d.kind === 'parse_error')).toBe(true);
  });
});

describe('range and grid sampling', () => {
  it('samples a range inclusively and drops non-finite points', () => {
    const { x, y } = evaluateOverRange('x^2', 'x', 0, 4, 5, {});
    expect(x).toEqual([0, 1, 2, 3, 4]);
    expect(y).toEqual([0, 1, 4, 9, 16]);

    const g = evaluateOverRange('1/x', 'x', -1, 1, 3, {});
    expect(g.x).toEqual([-1, 1]); // x = 0 dropped
  });

  it('samples a 2D grid row-major with row 0 at yRange[0]', () => {
    const grid = evaluateOver2DGrid('x + 10 y', 'x', 'y', [0, 1], [0, 1], [2, 2], {});
    expect(grid).toEqual([
      [0, 1],
      [10, 11],
    ]);
  });

  it('returns empty output for an unparseable formula', () => {
    expect(evaluateOverRange('x +', 'x', 0, 1, 3, {})).toEqual({ x: [], y: [] });
    expect(evaluateOver2DGrid('x +', 'x', 'y', [0, 1], [0, 1], [2, 2], {})).toEqual([]);
  });
});

describe('symbol introspection', () => {
  it('lists only the genuinely unresolved symbols', () => {
    expect(findUnresolvedSymbols('a + b + PI', { a: 1 }).sort()).toEqual(['b']);
    expect(findUnresolvedSymbols('a + hbar', { a: 1 })).toEqual([]);
    expect(findUnresolvedSymbols('sum(i, 1, 3, i a)', { a: 1 })).toEqual([]);
    expect(findUnresolvedSymbols('θ', { theta: 1 })).toEqual([]);
  });

  it('reports evaluability', () => {
    expect(isEvaluable('m g h', { m: 1, g: 9.8, h: 2 })).toBe(true);
    expect(isEvaluable('m g h', { m: 1 })).toBe(false);
    expect(isEvaluable('m g (', { m: 1 })).toBe(false);
  });
});

describe('diagnostics', () => {
  it('names the unresolved symbol and the formula it came from', () => {
    const { value, diagnostics } = evaluateWithDiagnostics('omega t', { t: 1 });
    expect(value).toBeNaN();
    expect(diagnostics).toHaveLength(1);
    expect(diagnostics[0].kind).toBe('unknown_variable');
    expect(diagnostics[0].symbol).toBe('omega');
    expect(diagnostics[0].formula).toBe('omega t');
  });

  it('deduplicates repeated reports so a 60fps loop cannot flood', () => {
    for (let i = 0; i < 100; i++) evaluate('bogus_symbol', {});
    expect(getDiagnostics()).toHaveLength(1);
  });
});
