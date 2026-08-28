/**
 * Spec-level dimensional checking.
 *
 * The claims under test are not about `units.ts` — that engine has its own suite.
 * They are about the policy layered on top of it:
 *
 * - a dimensionally impossible formula is an **error**
 * - an *uncheckable* formula is a **skip**, not an error, because a gate that
 *   fails every real spec is a gate someone turns off
 * - the three encodings of `validation` that the schema, the TypeScript types and
 *   the backend disagree about are all accepted
 * - findings name their target precisely enough to act on
 */

import { describe, it, expect } from 'vitest';
import {
  checkSpecDimensions,
  collectSymbolDimensions,
  formatReport,
  type DimensionalReport,
} from '../dimensional_check';
import type { ConceptSpec, Variable } from '../../types/conceptSpec';

// ─── Fixtures ─────────────────────────────────────────────────────────────────

function v(id: string, unit: string | undefined, def = 1, extra: Partial<Variable> = {}): Variable {
  return { id, label: id, unit, default: def, control: 'slider', ...extra };
}

/** A spec with only the fields this module reads; the rest of ConceptSpec is noise here. */
function spec(partial: Partial<ConceptSpec>): ConceptSpec {
  return partial as ConceptSpec;
}

function errors(r: DimensionalReport) { return r.findings.filter(f => f.level === 'error'); }
function warnings(r: DimensionalReport) { return r.findings.filter(f => f.level === 'warning'); }
function messages(r: DimensionalReport) { return r.findings.map(f => f.message).join(' | '); }

// ─── Symbol table ─────────────────────────────────────────────────────────────

describe('dimensional check — symbol table', () => {
  it('resolves declared units for variables and derived quantities alike', () => {
    const { dims } = collectSymbolDimensions(spec({
      variables: [v('m', 'kg'), v('L', 'm')],
      derived_quantities: [{ id: 'T', formula: '2*PI*sqrt(L/9.81)', unit: 's' }],
    }));
    expect(dims.m).toBeDefined();
    expect(dims.L).toBeDefined();
    // A derived quantity is a legitimate input to a later one, so it belongs in
    // the table too — otherwise half of a chained spec is unresolvable.
    expect(dims.T).toBeDefined();
  });

  it('seeds t as a time without the spec having to declare it', () => {
    // Essentially every time-dependent formula uses `t`, and no spec declares it.
    const { dims } = collectSymbolDimensions(spec({ variables: [] }));
    expect(dims.t).toEqual([0, 0, 1, 0, 0, 0, 0]);
  });

  it('lets a spec override t', () => {
    const { dims } = collectSymbolDimensions(spec({ variables: [v('t', 'ms')] }));
    expect(dims.t).toEqual([0, 0, 1, 0, 0, 0, 0]);
  });

  it('maps a symbol alias onto its id dimension', () => {
    const { dims } = collectSymbolDimensions(spec({
      variables: [v('length', 'm', 1, { symbol: 'L' })],
    }));
    expect(dims.L).toEqual(dims.length);
  });

  it('treats an unannotated variable as unknown, not dimensionless', () => {
    // Assuming dimensionless would turn every missing annotation into a false
    // error the moment it was added to a length.
    const { dims, unresolved } = collectSymbolDimensions(spec({ variables: [v('k', undefined)] }));
    expect(dims.k).toBe(undefined);
    expect(unresolved).toContain('k');
  });

  it('treats an unrecognised unit as unknown', () => {
    const { dims, unresolved } = collectSymbolDimensions(spec({ variables: [v('psi', 'arbitrary units')] }));
    expect(dims.psi).toBe(undefined);
    expect(unresolved).toContain('psi');
  });
});

// ─── Derived quantities ───────────────────────────────────────────────────────

describe('dimensional check — derived quantities', () => {
  const mechanics = { variables: [v('m', 'kg', 2), v('vel', 'm/s', 3), v('L', 'm', 1), v('g', 'm/s^2', 9.81)] };

  it('passes a correct spec clean', () => {
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [
        { id: 'KE', formula: '0.5*m*vel^2', unit: 'J' },
        { id: 'p', formula: 'm*vel', unit: 'kg*m/s' },
        { id: 'T', formula: '2*PI*sqrt(L/g)', unit: 's' },
      ],
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(3);
    expect(r.skipped).toBe(0);
    expect(r.ok).toBe(true);
  });

  it('reports a formula whose dimension contradicts its declared unit', () => {
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [{ id: 'KE', formula: '0.5*m*vel', unit: 'J' }],
    }));
    expect(errors(r)).toHaveLength(1);
    const e = errors(r)[0];
    expect(e.source).toBe('derived_quantity');
    // The finding must locate itself: "dimension mismatch" alone is unactionable.
    expect(e.target).toContain('KE');
    expect(e.message).toContain('J');
    expect(e.expected).toBe('m²·kg·s⁻²');
    expect(e.actual).toBe('m·kg·s⁻¹');
    expect(r.ok).toBe(false);
  });

  it('surfaces an internal inconsistency regardless of the declared unit', () => {
    // Adding a mass to a velocity is wrong whatever the result was meant to be.
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [{ id: 'nonsense', formula: 'm + vel', unit: 'kg' }],
    }));
    expect(errors(r).length).toBeGreaterThanOrEqual(1);
    expect(messages(r)).toContain('cannot add');
  });

  it('surfaces a transcendental applied to a dimensional argument', () => {
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [{ id: 'bad', formula: 'sin(L)', unit: '' }],
    }));
    expect(errors(r).length).toBeGreaterThanOrEqual(1);
    expect(messages(r)).toContain('dimensionless');
  });

  it('reports a formula that does not parse', () => {
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [{ id: 'broken', formula: '0.5*m*(', unit: 'J' }],
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('does not parse');
    expect(r.checked).toBe(0);
    expect(r.skipped).toBe(1);
  });

  it('skips a derived quantity with no declared unit', () => {
    const r = checkSpecDimensions(spec({
      ...mechanics,
      derived_quantities: [{ id: 'KE', formula: '0.5*m*vel^2' }],
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(0);
    expect(r.skipped).toBe(1);
    expect(r.ok).toBe(true);
  });

  it('skips — with an info note — a formula whose inputs are unannotated', () => {
    // The declared unit is fine and the formula is fine; only the inference is
    // impossible. That is information, not a defect.
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('mystery', undefined)],
      derived_quantities: [{ id: 'E', formula: 'm*mystery', unit: 'J' }],
    }));
    expect(errors(r)).toEqual([]);
    expect(r.findings.some(f => f.level === 'info' && f.message.includes('indeterminate'))).toBe(true);
    expect(r.skipped).toBe(1);
    expect(r.ok).toBe(true);
  });

  it('warns when the declared unit itself is unrecognised', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('vel', 'm/s')],
      derived_quantities: [{ id: 'KE', formula: '0.5*m*vel^2', unit: 'jiggawatts' }],
    }));
    expect(errors(r)).toEqual([]);
    expect(warnings(r).some(f => f.message.includes('not recognised'))).toBe(true);
    expect(r.ok).toBe(true);
  });

  it('accepts equivalent spellings of the same dimension', () => {
    // `J`, `N*m` and `kg*m^2/s^2` are the same physics; only the dimension counts.
    for (const unit of ['J', 'N*m', 'kg*m^2/s^2', 'kJ', 'eV']) {
      const r = checkSpecDimensions(spec({
        variables: [v('m', 'kg'), v('vel', 'm/s')],
        derived_quantities: [{ id: 'KE', formula: '0.5*m*vel^2', unit }],
      }));
      expect(errors(r)).toEqual([]);
    }
  });

  it('lets a declared constant take the unit it is given', () => {
    // `{id: 'G', formula: '6.674e-11', unit: 'm^3/(kg*s^2)'}` is how every spec
    // declares a physical constant. The number carries no dimension of its own, so
    // the unit is an annotation — reporting it as a contradiction would flag every
    // constant in every spec and drown the real findings.
    const r = checkSpecDimensions(spec({
      derived_quantities: [
        { id: 'G', formula: '6.674e-11', unit: 'm^3/(kg*s^2)' },
        { id: 'c', formula: '2.998e8', unit: 'm/s' },
        { id: 'halved', formula: '1/2 * 4', unit: 'J' },
      ],
    }));
    expect(r.findings).toEqual([]);
    // Not counted as verified, because nothing was verified.
    expect(r.checked).toBe(0);
    expect(r.skipped).toBe(3);
  });

  it('still checks a formula that mentions a symbol', () => {
    // The escape hatch above must be narrow: one symbol and the claim is real again.
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg')],
      derived_quantities: [{ id: 'E', formula: 'm*6.674e-11', unit: 'J' }],
    }));
    expect(errors(r)).toHaveLength(1);
  });

  it('flags a derived quantity with no formula at all', () => {
    const r = checkSpecDimensions(spec({
      derived_quantities: [{ id: 'ghost', unit: 'J' } as any],
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('formula');
  });
});

// ─── validation.dimensional_checks ────────────────────────────────────────────

describe('dimensional check — validation.dimensional_checks', () => {
  const base = { variables: [v('m', 'kg'), v('vel', 'm/s'), v('L', 'm'), v('g', 'm/s^2', 9.81)] };

  it('consumes the object form', () => {
    const r = checkSpecDimensions(spec({
      ...base,
      validation: { dimensional_checks: [{ expression: '0.5*m*vel^2', expected_unit: 'J' }] } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(1);
  });

  it('consumes the string form with any of its separators', () => {
    for (const entry of ['m*vel = kg*m/s', 'm*vel: kg*m/s', 'm*vel -> kg*m/s', 'm*vel [kg*m/s]']) {
      const r = checkSpecDimensions(spec({
        ...base,
        validation: { dimensional_checks: [entry] } as any,
      }));
      expect(errors(r)).toEqual([]);
      expect(r.checked).toBe(1);
    }
  });

  it('catches a wrong declared unit in either form', () => {
    const asObject = checkSpecDimensions(spec({
      ...base,
      validation: { dimensional_checks: [{ expression: '0.5*m*vel^2', expected_unit: 'm' }] } as any,
    }));
    const asString = checkSpecDimensions(spec({
      ...base,
      validation: { dimensional_checks: ['0.5*m*vel^2 = m'] } as any,
    }));
    expect(errors(asObject)).toHaveLength(1);
    expect(errors(asString)).toHaveLength(1);
    expect(errors(asObject)[0].source).toBe('dimensional_check');
  });

  it('diagnoses an unusable entry instead of guessing at it', () => {
    // A check the author believes is running and is not is worse than no check.
    const r = checkSpecDimensions(spec({
      ...base,
      validation: { dimensional_checks: [42, null, 'no separator here', { nope: 1 }] } as any,
    }));
    expect(errors(r)).toEqual([]);
    expect(warnings(r)).toHaveLength(4);
    expect(warnings(r)[0].message).toContain('unreadable');
    expect(r.skipped).toBe(4);
  });

  it('tolerates the empty array the backend actually emits', () => {
    const r = checkSpecDimensions(spec({
      ...base,
      validation: { dimensional_checks: [], sanity_ranges: [], conserved_quantities: [] } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.ok).toBe(true);
  });
});

// ─── Sanity ranges ────────────────────────────────────────────────────────────

describe('dimensional check — sanity ranges', () => {
  it('accepts the record encoding the TypeScript type declares', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1, { min: 0.1, max: 10 })],
      validation: { sanity_ranges: { L: [0.1, 10] } } as any,
    }));
    expect(r.findings).toEqual([]);
  });

  it('accepts the array encoding the backend actually emits', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1, { min: 0.1, max: 10 })],
      validation: { sanity_ranges: [{ variable: 'L', min: 0.1, max: 10 }] } as any,
    }));
    expect(r.findings).toEqual([]);
  });

  it('catches a default outside its own sanity range in both encodings', () => {
    // The spec is invalid before the user touches anything.
    const asRecord = checkSpecDimensions(spec({
      variables: [v('L', 'm', 50)],
      validation: { sanity_ranges: { L: [0.1, 10] } } as any,
    }));
    const asArray = checkSpecDimensions(spec({
      variables: [v('L', 'm', 50)],
      validation: { sanity_ranges: [{ variable: 'L', min: 0.1, max: 10 }] } as any,
    }));
    for (const r of [asRecord, asArray]) {
      expect(errors(r)).toHaveLength(1);
      expect(errors(r)[0].source).toBe('sanity_range');
      expect(errors(r)[0].message).toContain('outside');
    }
  });

  it('catches an inverted sanity range', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1)],
      validation: { sanity_ranges: { L: [10, 0.1] } } as any,
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('exceeds');
  });

  it('warns when a slider can be dragged outside the sanity range', () => {
    // A control that reaches an invalid state is a trap the spec itself sets.
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1, { min: 0, max: 100 })],
      validation: { sanity_ranges: { L: [0.1, 10] } } as any,
    }));
    expect(errors(r)).toEqual([]);
    expect(warnings(r)).toHaveLength(2);
    expect(messages(r)).toContain('below the sanity minimum');
    expect(messages(r)).toContain('above the sanity maximum');
  });

  it('treats a range on a derived quantity as run-time-only information', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('vel', 'm/s')],
      derived_quantities: [{ id: 'KE', formula: '0.5*m*vel^2', unit: 'J' }],
      validation: { sanity_ranges: { KE: [0, 1000] } } as any,
    }));
    expect(errors(r)).toEqual([]);
    expect(warnings(r)).toEqual([]);
    expect(r.findings.some(f => f.level === 'info' && f.message.includes('run time'))).toBe(true);
  });

  it('warns when a range names nothing at all', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm')],
      validation: { sanity_ranges: { nonexistent: [0, 1] } } as any,
    }));
    expect(warnings(r)).toHaveLength(1);
    expect(warnings(r)[0].message).toContain('nonexistent');
  });

  it('ignores malformed range entries rather than throwing', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm')],
      validation: { sanity_ranges: { L: 'nope', M: [1], N: [1, 2, 3] } } as any,
    }));
    expect(() => formatReport(r)).not.toThrow();
    expect(errors(r)).toEqual([]);
  });
});

// ─── Variable self-consistency ────────────────────────────────────────────────

describe('dimensional check — variables', () => {
  it('catches min above max', () => {
    const r = checkSpecDimensions(spec({ variables: [v('L', 'm', 5, { min: 10, max: 1 })] }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('no valid range');
  });

  it('catches a default outside the slider range', () => {
    const low = checkSpecDimensions(spec({ variables: [v('L', 'm', 0, { min: 1, max: 10 })] }));
    const high = checkSpecDimensions(spec({ variables: [v('L', 'm', 99, { min: 1, max: 10 })] }));
    expect(errors(low)[0].message).toContain('below min');
    expect(errors(high)[0].message).toContain('above max');
  });

  it('catches a non-positive step', () => {
    const r = checkSpecDimensions(spec({ variables: [v('L', 'm', 1, { step: 0 })] }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('step');
  });

  it('accepts a string default on a dropdown', () => {
    const r = checkSpecDimensions(spec({
      variables: [{ id: 'mode', label: 'Mode', default: 'wave', control: 'dropdown', options: ['wave', 'particle'] }],
    }));
    expect(r.findings).toEqual([]);
  });

  it('warns about a string default on a slider', () => {
    const r = checkSpecDimensions(spec({
      variables: [{ id: 'L', label: 'L', unit: 'm', default: 'one', control: 'slider' }],
    }));
    expect(warnings(r).some(f => f.message.includes('not numeric'))).toBe(true);
  });

  it('warns once about an unrecognised unit', () => {
    const r = checkSpecDimensions(spec({ variables: [v('L', 'furlongs per fortnight')] }));
    expect(warnings(r)).toHaveLength(1);
    expect(warnings(r)[0].message).toContain('cannot be dimension-checked');
  });

  it('says nothing about a deliberately unitless variable', () => {
    // `""`, `"-"` and `"arbitrary units"` are authorial statements, not typos.
    for (const unit of ['', '-', 'arbitrary units', 'a.u.', 'dimensionless', 'count']) {
      expect(checkSpecDimensions(spec({ variables: [v('k', unit)] })).findings).toEqual([]);
    }
  });
});

// ─── Model block ──────────────────────────────────────────────────────────────

describe('dimensional check — model block', () => {
  it('passes a correct pendulum', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1), v('g', 'm/s^2', 9.81), v('theta', 'rad', 0.2), v('omega', 'rad/s', 0)],
      model: {
        kind: 'ode',
        state: ['theta', 'omega'],
        derivatives: { theta: 'omega', omega: '-(g/L)*sin(theta)' },
        initial: { theta: '0.2', omega: '0' },
      } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(2);
  });

  it('catches a pendulum missing its length', () => {
    // `-g*sin(theta)` instead of `-(g/L)*sin(theta)` is off by a length. On screen
    // it just swings at the wrong rate, which looks like a parameter choice —
    // dimensions are the only thing that catches it.
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1), v('g', 'm/s^2', 9.81), v('theta', 'rad', 0.2), v('omega', 'rad/s', 0)],
      model: {
        kind: 'ode',
        state: ['theta', 'omega'],
        derivatives: { theta: 'omega', omega: '-g*sin(theta)' },
      } as any,
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].source).toBe('model_derivative');
    expect(errors(r)[0].target).toContain('omega');
    expect(errors(r)[0].message).toContain('d(omega)/dt');
  });

  it('catches a velocity derivative that is not an acceleration', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('x', 'm', 0), v('vel', 'm/s', 0), v('g', 'm/s^2', 9.81)],
      model: {
        kind: 'ode',
        state: ['x', 'vel'],
        derivatives: { x: 'vel', vel: 'g*x' },
      } as any,
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].target).toContain('vel');
  });

  it('infers a state dimension from its initial condition when undeclared', () => {
    // Specs routinely declare `theta0` and leave `theta` implicit; without this
    // the whole model block would be unverifiable.
    const r = checkSpecDimensions(spec({
      variables: [v('L', 'm', 1), v('g', 'm/s^2', 9.81), v('v0', 'm/s', 3)],
      model: {
        kind: 'ode',
        state: ['vel'],
        derivatives: { vel: 'g' },
        initial: { vel: 'v0' },
      } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(1);
  });

  it('skips a derivative whose state dimension is unknowable', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('k', undefined)],
      model: { kind: 'ode', state: ['u'], derivatives: { u: 'k*u' } } as any,
    }));
    expect(errors(r)).toEqual([]);
    expect(r.skipped).toBe(1);
    expect(r.ok).toBe(true);
  });

  it('reports a derivative that does not parse', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('x', 'm', 0)],
      model: { kind: 'ode', state: ['x'], derivatives: { x: 'sin(' } } as any,
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].message).toContain('does not parse');
  });

  it('checks an invariant for internal consistency only', () => {
    // A spec rarely declares the unit of its own energy expression, and demanding
    // one would be noise — but `m*vel + L` is still wrong.
    const good = checkSpecDimensions(spec({
      variables: [v('m', 'kg', 1), v('vel', 'm/s', 1)],
      model: { kind: 'ode', derivatives: {}, invariants: [{ name: 'E', expr: '0.5*m*vel^2' }] } as any,
    }));
    expect(good.findings).toEqual([]);

    const bad = checkSpecDimensions(spec({
      variables: [v('m', 'kg', 1), v('vel', 'm/s', 1), v('L', 'm', 1)],
      model: { kind: 'ode', derivatives: {}, invariants: [{ name: 'E', expr: 'm*vel + L' }] } as any,
    }));
    expect(errors(bad).length).toBeGreaterThanOrEqual(1);
    expect(errors(bad)[0].source).toBe('model_invariant');
  });

  it('defaults the state list to the derivative keys', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('x', 'm', 0), v('vel', 'm/s', 0)],
      model: { kind: 'ode', derivatives: { x: 'vel' } } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(1);
  });
});

// ─── Conserved quantities ─────────────────────────────────────────────────────

describe('dimensional check — conserved quantities', () => {
  it('accepts a name defined as a derived quantity or an invariant', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('vel', 'm/s')],
      derived_quantities: [{ id: 'KE', formula: '0.5*m*vel^2', unit: 'J' }],
      model: { kind: 'ode', derivatives: {}, invariants: [{ name: 'p', expr: 'm*vel' }] } as any,
      validation: { conserved_quantities: ['KE', 'p'] } as any,
    }));
    expect(r.findings).toEqual([]);
  });

  it('warns about a conserved quantity nothing defines', () => {
    // Otherwise the conservation badge silently tracks nothing.
    const r = checkSpecDimensions(spec({
      validation: { conserved_quantities: ['energy'] } as any,
    }));
    expect(warnings(r)).toHaveLength(1);
    expect(warnings(r)[0].message).toContain('energy');
  });
});

// ─── Robustness and reporting ─────────────────────────────────────────────────

describe('dimensional check — robustness', () => {
  it('never throws on a malformed spec', () => {
    for (const bad of [null, undefined, 42, 'spec', [], {}] as any[]) {
      expect(() => checkSpecDimensions(bad)).not.toThrow();
    }
    expect(checkSpecDimensions(null as any).ok).toBe(false);
    expect(checkSpecDimensions({} as any).ok).toBe(true);
  });

  it('treats an empty spec as clean but unverified', () => {
    const r = checkSpecDimensions(spec({ variables: [], derived_quantities: [] }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(0);
    expect(r.skipped).toBe(0);
    expect(r.ok).toBe(true);
  });

  it('does not mutate the spec it was handed', () => {
    const s = spec({
      variables: [v('m', 'kg')],
      derived_quantities: [{ id: 'p', formula: 'm*t', unit: 'kg*s' }],
      validation: { sanity_ranges: { m: [0, 10] } } as any,
    });
    const before = JSON.stringify(s);
    checkSpecDimensions(s);
    expect(JSON.stringify(s)).toBe(before);
  });

  it('reports a clean spec in one line', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('vel', 'm/s')],
      derived_quantities: [{ id: 'p', formula: 'm*vel', unit: 'kg*m/s' }],
    }));
    expect(formatReport(r)).toContain('clean');
    expect(formatReport(r)).toContain('1 checked');
  });

  it('renders each finding with its level and target', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('vel', 'm/s')],
      derived_quantities: [{ id: 'KE', formula: 'm*vel', unit: 'J' }],
    }));
    const text = formatReport(r);
    expect(text).toContain('[error]');
    expect(text).toContain('KE');
    expect(text).toContain('1 error(s)');
  });

  it('counts checked and skipped separately', () => {
    // "0 errors over 12 skipped formulas" means nothing; a caller must be able to
    // tell a verified spec from an unverifiable one.
    const r = checkSpecDimensions(spec({
      variables: [v('m', 'kg'), v('mystery', undefined)],
      derived_quantities: [
        { id: 'p', formula: 'm*mystery', unit: 'kg*m/s' },
        { id: 'q', formula: 'm*m', unit: 'kg^2' },
      ],
    }));
    expect(r.checked).toBe(1);
    expect(r.skipped).toBe(1);
    expect(r.ok).toBe(true);
  });
});

// ─── End-to-end on a realistic spec ───────────────────────────────────────────

describe('dimensional check — realistic specs', () => {
  it('passes a projectile spec of the shape the backend emits', () => {
    const r = checkSpecDimensions(spec({
      variables: [
        v('v0', 'm/s', 20, { min: 1, max: 50 }),
        v('theta', 'deg', 45, { min: 0, max: 90 }),
        v('g', 'm/s^2', 9.81, { min: 1, max: 25 }),
      ],
      derived_quantities: [
        { id: 'range', formula: 'v0^2*sin(2*theta*PI/180)/g', unit: 'm' },
        { id: 'apex', formula: '(v0*sin(theta*PI/180))^2/(2*g)', unit: 'm' },
        { id: 'flight_time', formula: '2*v0*sin(theta*PI/180)/g', unit: 's' },
      ],
      validation: {
        conserved_quantities: [],
        dimensional_checks: [{ expression: 'v0^2/g', expected_unit: 'm' }],
        sanity_ranges: [{ variable: 'v0', min: 0, max: 100 }],
      } as any,
    }));
    expect(r.findings).toEqual([]);
    expect(r.checked).toBe(4);
    expect(r.ok).toBe(true);
  });

  it('flags the classic unit slip in an orbital spec', () => {
    // Kepler's third law needs `a^3`, not `a^2`. The animation still draws an
    // ellipse; only the period is wrong.
    const r = checkSpecDimensions(spec({
      variables: [v('M', 'kg', 2e30), v('a', 'm', 1.5e11)],
      derived_quantities: [
        { id: 'G', formula: '6.674e-11', unit: 'm^3/(kg*s^2)' },
        { id: 'T', formula: '2*PI*sqrt(a^2/(G*M))', unit: 's' },
      ],
    }));
    expect(errors(r)).toHaveLength(1);
    expect(errors(r)[0].target).toContain('T');
  });

  it('passes that spec once the exponent is right', () => {
    const r = checkSpecDimensions(spec({
      variables: [v('M', 'kg', 2e30), v('a', 'm', 1.5e11)],
      derived_quantities: [
        { id: 'G', formula: '6.674e-11', unit: 'm^3/(kg*s^2)' },
        { id: 'T', formula: '2*PI*sqrt(a^3/(G*M))', unit: 's' },
      ],
    }));
    expect(errors(r)).toEqual([]);
  });
});
