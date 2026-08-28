/**
 * Guards the curated concept library against evaluator regressions.
 *
 * The invariant every derived quantity must satisfy is that its `formula` is
 * *computable*: it parses, references only variables the spec itself declares
 * (plus math constants and known functions), and yields a finite number from
 * the spec's own defaults. The library is the contract with the front end, so a
 * formula that references an undeclared symbol is a bug in the spec — not
 * something the evaluator should paper over with a fuzzy match.
 *
 * `NOT_COMPUTABLE` pins the quantities that currently violate that invariant,
 * one entry per quantity with the reason. Adding to this table should be a
 * deliberate act; removing from it is progress.
 */

import { describe, it, expect } from 'vitest';
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { evaluate, findUnresolvedSymbols, parseFormula } from '../solvers/symbolic/evaluator';

const CURATED_DIR = fileURLToPath(new URL('../../../../concept-library/curated/', import.meta.url));

interface Variable { id: string; default?: unknown }
interface DerivedQuantity { id: string; formula: string; unit?: string; compute_fn?: string }
interface Spec {
  id: string;
  variables?: Variable[];
  derived_quantities?: DerivedQuantity[];
  validation?: { conserved_quantities?: string[] };
}

/**
 * Derived quantities that are not computable from params alone, keyed
 * `<specId>.<quantityId>`. Each needs Phase 5 work: either a registered
 * `compute_fn` reading live solver state, or a real expression in `formula`.
 */
const NOT_COMPUTABLE: Record<string, string> = {
  // Raw LaTeX in `formula`; K and U need integrated r and v at time t.
  'orbital_motion.kinetic_energy': 'LaTeX, needs solver state',
  'orbital_motion.potential_energy': 'LaTeX, needs solver state',
  // Parses as `E == K + U` — E is Euler's number and K, U are undeclared, so
  // this silently evaluates to 0 rather than failing loudly.
  'orbital_motion.total_energy': 'LaTeX, silently yields 0',
  // Display notation: `f` is the user-chosen function, not a spec variable.
  'derivative_as_slope.secant_slope': 'notation, f is chosen at runtime',
  'derivative_as_slope.derivative_value': 'notation, f is chosen at runtime',
};

function loadSpecs(): { file: string; spec: Spec }[] {
  return readdirSync(CURATED_DIR)
    .filter((n) => n.endsWith('.json'))
    .sort()
    .map((file) => ({ file, spec: JSON.parse(readFileSync(CURATED_DIR + file, 'utf8')) as Spec }));
}

function defaultParams(spec: Spec): Record<string, number> {
  const params: Record<string, number> = {};
  for (const v of spec.variables ?? []) {
    if (typeof v.default === 'number') params[v.id] = v.default;
  }
  return params;
}

/** Returns null when the quantity is computable, else why it is not. */
function computabilityFault(dq: DerivedQuantity, params: Record<string, number>): string | null {
  try {
    parseFormula(dq.formula);
  } catch (err) {
    return `does not parse: ${err instanceof Error ? err.message : String(err)}`;
  }
  const missing = findUnresolvedSymbols(dq.formula, params);
  if (missing.length > 0) return `undeclared symbols: ${missing.join(', ')}`;
  const value = evaluate(dq.formula, params);
  if (!Number.isFinite(value)) return `evaluates to ${value}`;
  return null;
}

const SPECS = loadSpecs();

describe('curated concept library', () => {
  it('is non-empty and every file parses as JSON', () => {
    expect(SPECS.length).toBeGreaterThan(0);
    for (const { spec } of SPECS) {
      expect(typeof spec.id).toBe('string');
      expect(Array.isArray(spec.variables)).toBe(true);
    }
  });

  it('has exactly the known set of non-computable derived quantities', () => {
    const faults: Record<string, string> = {};
    for (const { spec } of SPECS) {
      const params = defaultParams(spec);
      for (const dq of spec.derived_quantities ?? []) {
        const fault = computabilityFault(dq, params);
        if (fault) faults[`${spec.id}.${dq.id}`] = fault;
      }
    }
    // Compare key sets: the reasons in NOT_COMPUTABLE are prose, the faults are
    // generated, so only the membership is asserted.
    expect(Object.keys(faults).sort()).toEqual(Object.keys(NOT_COMPUTABLE).sort());
  });

  for (const { file, spec } of SPECS) {
    const params = defaultParams(spec);
    const computable = (spec.derived_quantities ?? []).filter(
      (dq) => !(`${spec.id}.${dq.id}` in NOT_COMPUTABLE),
    );
    if (computable.length === 0) continue;

    it(`${file}: every computable derived quantity yields a finite number`, () => {
      for (const dq of computable) {
        const value = evaluate(dq.formula, params);
        expect(Number.isFinite(value)).toBe(true);
        expect(findUnresolvedSymbols(dq.formula, params)).toEqual([]);
      }
    });
  }
});

describe('projectile_motion closed-form readouts', () => {
  const spec = SPECS.find((s) => s.spec.id === 'projectile_motion')!.spec;
  const params = defaultParams(spec);
  const byId = (id: string) => spec.derived_quantities!.find((d) => d.id === id)!;

  it('converts degrees to radians before taking the sine', () => {
    // v₀ = 20 m/s, θ = 45°, g = 9.81 → R = v₀² sin(2θ)/g = 400/9.81 = 40.77 m.
    // The old fuzzy symbol matcher resolved the spec's `launch_angle_rad` to the
    // degree value and computed sin(90 rad) = 0.894, giving 36.4 m — off by 11%.
    expect(params.launch_angle).toBe(45);
    expect(evaluate(byId('range_no_drag').formula, params)).toBeCloseTo(400 / 9.81, 6);
  });

  it('matches the closed-form max height and time of flight', () => {
    const { launch_angle: a, initial_velocity: v, gravity: g } = params;
    const rad = (a * Math.PI) / 180;
    expect(evaluate(byId('max_height_no_drag').formula, params))
      .toBeCloseTo((v * v * Math.sin(rad) ** 2) / (2 * g), 9);
    expect(evaluate(byId('time_of_flight_no_drag').formula, params))
      .toBeCloseTo((2 * v * Math.sin(rad)) / g, 9);
  });
});

describe('ydse closed-form readout', () => {
  const spec = SPECS.find((s) => s.spec.id === 'ydse')!.spec;

  it('computes fringe spacing as λD/d', () => {
    const params = defaultParams(spec);
    const dq = spec.derived_quantities!.find((d) => d.id === 'fringe_spacing')!;
    const expected = (params.wavelength * params.screen_distance) / params.slit_separation;
    expect(evaluate(dq.formula, params)).toBeCloseTo(expected, 9);
  });
});

describe('conserved-quantity references', () => {
  it('has exactly the known set of dangling conserved-quantity ids', () => {
    // A conserved id that names no derived quantity means the drift badge
    // silently tracks nothing at all.
    const dangling: string[] = [];
    for (const { spec } of SPECS) {
      const ids = new Set((spec.derived_quantities ?? []).map((d) => d.id));
      for (const q of spec.validation?.conserved_quantities ?? []) {
        if (!ids.has(q)) dangling.push(`${spec.id}.${q}`);
      }
    }
    expect(dangling.sort()).toEqual(['projectile_motion.total_energy_no_drag']);
  });

  it('never tracks a conserved quantity that is not computable', () => {
    // orbital_motion.total_energy is both declared conserved *and* silently 0 —
    // the worst combination, since zero drifts perfectly. Pinned until Phase 5.
    const tracked: string[] = [];
    for (const { spec } of SPECS) {
      for (const q of spec.validation?.conserved_quantities ?? []) {
        if (`${spec.id}.${q}` in NOT_COMPUTABLE) tracked.push(`${spec.id}.${q}`);
      }
    }
    expect(tracked.sort()).toEqual(['orbital_motion.total_energy']);
  });
});
