/**
 * Unit parsing, dimensional algebra, and dimensional inference over an AST.
 */

import { describe, it, expect } from 'vitest';
import {
  dim,
  DIMENSIONLESS,
  NAMED_DIMENSIONS,
  dimMultiply,
  dimDivide,
  dimPower,
  dimEquals,
  isDimensionless,
  formatDimension,
  describeDimension,
  parseUnit,
  dimensionOfUnit,
  convert,
  dimensionOfAST,
  PHYSICAL_CONSTANTS,
} from '../units';
import { parseFormula } from '../solvers/symbolic/evaluator';

const infer = (formula: string, vars: Record<string, ReturnType<typeof dim>>) =>
  dimensionOfAST(parseFormula(formula), vars);

describe('dimension algebra', () => {
  it('multiplies, divides and exponentiates', () => {
    const velocity = dim({ m: 1, s: -1 });
    const time = dim({ s: 1 });
    expect(dimMultiply(velocity, time)).toEqual(dim({ m: 1 }));
    expect(dimDivide(velocity, time)).toEqual(dim({ m: 1, s: -2 }));
    expect(dimPower(dim({ m: 1 }), 3)).toEqual(dim({ m: 3 }));
    expect(dimPower(dim({ m: 2 }), 0.5)).toEqual(dim({ m: 1 }));
  });

  it('compares with a tolerance', () => {
    expect(dimEquals(dim({ m: 1 }), dim({ m: 1 + 1e-12 }))).toBe(true);
    expect(dimEquals(dim({ m: 1 }), dim({ m: 2 }))).toBe(false);
    expect(isDimensionless(DIMENSIONLESS)).toBe(true);
    expect(isDimensionless(dim({ s: -1 }))).toBe(false);
  });

  it('formats and names dimensions', () => {
    expect(formatDimension(DIMENSIONLESS)).toBe('dimensionless');
    expect(formatDimension(dim({ m: 1, s: -1 }))).toBe('m·s⁻¹');
    expect(formatDimension(dim({ kg: 1, m: 1, s: -2 }))).toBe('m·kg·s⁻²');
    expect(describeDimension(NAMED_DIMENSIONS.energy)).toBe('energy');
    expect(describeDimension(dim({ m: 1, s: -2 }))).toBe('acceleration');
  });
});

describe('unit parsing', () => {
  it('parses base units', () => {
    expect(parseUnit('m')!.dim).toEqual(dim({ m: 1 }));
    expect(parseUnit('kg')!.dim).toEqual(dim({ kg: 1 }));
    expect(parseUnit('s')!.dim).toEqual(dim({ s: 1 }));
    expect(parseUnit('mol')!.dim).toEqual(dim({ mol: 1 }));
  });

  it('parses compound units with / and ^', () => {
    expect(parseUnit('m/s')!.dim).toEqual(dim({ m: 1, s: -1 }));
    expect(parseUnit('m/s^2')!.dim).toEqual(dim({ m: 1, s: -2 }));
    expect(parseUnit('kg*m/s^2')!.dim).toEqual(NAMED_DIMENSIONS.force);
    expect(parseUnit('kg m/s^2')!.dim).toEqual(NAMED_DIMENSIONS.force);
    expect(parseUnit('kg·m²/s²')!.dim).toEqual(NAMED_DIMENSIONS.energy);
    expect(parseUnit('m·s⁻¹')!.dim).toEqual(dim({ m: 1, s: -1 }));
  });

  it('divides left-associatively so J/kg/K is J·kg⁻¹·K⁻¹', () => {
    expect(parseUnit('J/kg/K')!.dim).toEqual(dim({ m: 2, s: -2, K: -1 }));
    expect(parseUnit('J/(kg*K)')!.dim).toEqual(dim({ m: 2, s: -2, K: -1 }));
  });

  it('resolves derived SI units to base dimensions', () => {
    expect(parseUnit('N')!.dim).toEqual(NAMED_DIMENSIONS.force);
    expect(parseUnit('J')!.dim).toEqual(NAMED_DIMENSIONS.energy);
    expect(parseUnit('W')!.dim).toEqual(NAMED_DIMENSIONS.power);
    expect(parseUnit('Pa')!.dim).toEqual(NAMED_DIMENSIONS.pressure);
    expect(parseUnit('V')!.dim).toEqual(NAMED_DIMENSIONS.voltage);
    expect(parseUnit('ohm')!.dim).toEqual(NAMED_DIMENSIONS.resistance);
    expect(parseUnit('T')!.dim).toEqual(NAMED_DIMENSIONS.magnetic_field);
    expect(parseUnit('N*m')!.dim).toEqual(NAMED_DIMENSIONS.energy);
  });

  it('applies SI prefixes without mangling exact symbols', () => {
    expect(parseUnit('km')!.factor).toBeCloseTo(1000, 9);
    expect(parseUnit('mm')!.factor).toBeCloseTo(1e-3, 12);
    expect(parseUnit('nm')!.factor).toBeCloseTo(1e-9, 20);
    expect(parseUnit('ms')!.factor).toBeCloseTo(1e-3, 12);
    expect(parseUnit('MeV')!.factor).toBeCloseTo(1.602176634e-13, 20);
    // Exact symbols must win over prefix splitting.
    expect(parseUnit('m')!.factor).toBe(1);
    expect(parseUnit('kg')!.factor).toBe(1);
    expect(parseUnit('min')!.factor).toBe(60);
    expect(parseUnit('mol')!.dim).toEqual(dim({ mol: 1 }));
    expect(parseUnit('cd')!.dim).toEqual(dim({ cd: 1 }));
  });

  it('treats angles and percentages as dimensionless with a factor', () => {
    expect(parseUnit('rad')!.dim).toEqual(DIMENSIONLESS);
    expect(parseUnit('deg')!.factor).toBeCloseTo(Math.PI / 180, 12);
    expect(parseUnit('deg')!.dim).toEqual(DIMENSIONLESS);
    expect(parseUnit('%')!.factor).toBeCloseTo(0.01, 12);
  });

  it('accepts an empty or unity unit', () => {
    expect(parseUnit('')!.dim).toEqual(DIMENSIONLESS);
    expect(parseUnit('1')!.dim).toEqual(DIMENSIONLESS);
    expect(parseUnit('-')!.dim).toEqual(DIMENSIONLESS);
    expect(parseUnit('1/s')!.dim).toEqual(dim({ s: -1 }));
  });

  it('reads lowercase h as the hour and uppercase H as the henry', () => {
    // `resolveAtom`'s last resort is a case-insensitive sweep, so without an exact
    // `h` entry the hour falls through to the henry and `km/h` parses as
    // "kilometre per henry" — dimensionally absurd and silently wrong.
    expect(parseUnit('km/h')!.dim).toEqual(dim({ m: 1, s: -1 }));
    expect(parseUnit('km/h')!.factor).toBeCloseTo(1000 / 3600, 12);
    expect(parseUnit('h')!.dim).toEqual(dim({ s: 1 }));
    expect(parseUnit('H')!.dim).toEqual(dim({ m: 2, kg: 1, s: -2, A: -2 }));
  });

  it('returns null for an unrecognised unit rather than assuming dimensionless', () => {
    expect(parseUnit('flurbs')).toBeNull();
    expect(parseUnit('m/flurbs')).toBeNull();
    expect(parseUnit('m^')).toBeNull();
    expect(dimensionOfUnit('widgets')).toBeNull();
  });

  it('converts between compatible units', () => {
    expect(convert(1, 'km', 'm')).toBeCloseTo(1000, 9);
    expect(convert(3.6, 'km/hr', 'm/s')).toBeCloseTo(1, 12);
    expect(convert(1, 'eV', 'J')).toBeCloseTo(1.602176634e-19, 25);
    expect(convert(0, 'degC', 'K')).toBeCloseTo(273.15, 9);
    expect(convert(100, 'degC', 'K')).toBeCloseTo(373.15, 9);
    expect(convert(1, 'm', 's')).toBeNaN();
  });
});

describe('physical constants', () => {
  it('carries correct dimensions', () => {
    expect(PHYSICAL_CONSTANTS.c_light.dim).toEqual(dim({ m: 1, s: -1 }));
    expect(PHYSICAL_CONSTANTS.hbar.dim).toEqual(NAMED_DIMENSIONS.action);
    expect(PHYSICAL_CONSTANTS.k_B.dim).toEqual(dim({ m: 2, kg: 1, s: -2, K: -1 }));
    expect(PHYSICAL_CONSTANTS.G_grav.dim).toEqual(dim({ m: 3, kg: -1, s: -2 }));
    expect(PHYSICAL_CONSTANTS.g_earth.dim).toEqual(NAMED_DIMENSIONS.acceleration);
    expect(PHYSICAL_CONSTANTS.e_charge.dim).toEqual(NAMED_DIMENSIONS.charge);
    expect(PHYSICAL_CONSTANTS.alpha_fs.dim).toEqual(DIMENSIONLESS);
  });

  it('never resolves a unit string to the wrong dimension', () => {
    for (const [name, c] of Object.entries(PHYSICAL_CONSTANTS)) {
      if (c.unit !== '') {
        expect(dimensionOfUnit(c.unit), `unit of ${name}`).not.toBeNull();
      }
    }
  });
});

describe('dimensional inference over an AST', () => {
  const V = {
    m: dim({ kg: 1 }),
    v: dim({ m: 1, s: -1 }),
    g: dim({ m: 1, s: -2 }),
    h: dim({ m: 1 }),
    t: dim({ s: 1 }),
    k: dim({ kg: 1, s: -2 }),
    x: dim({ m: 1 }),
    theta: DIMENSIONLESS,
  };

  it('infers kinetic energy', () => {
    const r = infer('1/2 m v^2', V);
    expect(r.errors).toEqual([]);
    expect(dimEquals(r.dim!, NAMED_DIMENSIONS.energy)).toBe(true);
  });

  it('infers potential energy and accepts the sum of the two', () => {
    expect(dimEquals(infer('m g h', V).dim!, NAMED_DIMENSIONS.energy)).toBe(true);
    const total = infer('1/2 m v^2 + m g h', V);
    expect(total.errors).toEqual([]);
    expect(dimEquals(total.dim!, NAMED_DIMENSIONS.energy)).toBe(true);
  });

  it('flags adding incompatible dimensions', () => {
    const r = infer('m + v', V);
    expect(r.errors).toHaveLength(1);
    expect(r.errors[0]).toMatch(/cannot add/);
  });

  it('treats a literal zero as the additive identity in every dimension', () => {
    // Zero is dimensionally neutral, so `t > 0` and `x - 0` are both sound.
    expect(infer('t > 0', V).errors).toEqual([]);
    expect(infer('x - 0', V).errors).toEqual([]);
    expect(dimEquals(infer('x - 0', V).dim!, dim({ m: 1 }))).toBe(true);
    expect(dimEquals(infer('0 + v', V).dim!, dim({ m: 1, s: -1 }))).toBe(true);
    // A non-zero literal is still an error.
    expect(infer('t > 1', V).errors).toHaveLength(1);
  });

  it('flags a dimensional argument to a transcendental function', () => {
    const bad = infer('sin(t)', V);
    expect(bad.errors).toHaveLength(1);
    expect(bad.errors[0]).toMatch(/dimensionless/);

    const good = infer('sin(theta)', V);
    expect(good.errors).toEqual([]);
    expect(good.dim).toEqual(DIMENSIONLESS);
  });

  it('accepts sqrt(k/m) as a frequency', () => {
    const r = infer('sqrt(k/m)', V);
    expect(r.errors).toEqual([]);
    expect(dimEquals(r.dim!, dim({ s: -1 }))).toBe(true);
  });

  it('accepts the pendulum period 2 PI sqrt(h/g)', () => {
    const r = infer('2 PI sqrt(h/g)', V);
    expect(r.errors).toEqual([]);
    expect(dimEquals(r.dim!, dim({ s: 1 }))).toBe(true);
  });

  it('flags comparing incompatible dimensions', () => {
    const r = infer('x > t', V);
    expect(r.errors).toHaveLength(1);
    expect(r.errors[0]).toMatch(/cannot compare/);
    expect(r.dim).toEqual(DIMENSIONLESS);
  });

  it('requires a dimensionless base for a non-constant exponent', () => {
    const bad = infer('m^t', { ...V, t: dim({ s: 1 }) });
    expect(bad.errors.length).toBeGreaterThan(0);
    const good = infer('exp(-t/t)', V);
    expect(good.errors).toEqual([]);
  });

  it('treats an unannotated variable as indeterminate, not as an error', () => {
    const r = infer('m + unknown_thing', V);
    expect(r.errors).toEqual([]);
    expect(dimEquals(r.dim!, dim({ kg: 1 }))).toBe(true);
  });

  it('reads dimensions off physical constants', () => {
    const r = infer('hbar omega', { omega: dim({ s: -1 }) });
    expect(r.errors).toEqual([]);
    expect(dimEquals(r.dim!, NAMED_DIMENSIONS.energy)).toBe(true);
  });

  it('flags mismatched branches of a conditional', () => {
    const r = infer('t > 0 ? x : t', V);
    expect(r.errors).toHaveLength(1);
    expect(r.errors[0]).toMatch(/different dimensions/);
  });

  it('flags min/max over mismatched dimensions', () => {
    expect(infer('max(x, t)', V).errors).toHaveLength(1);
    expect(infer('max(x, h)', V).errors).toEqual([]);
  });
});
