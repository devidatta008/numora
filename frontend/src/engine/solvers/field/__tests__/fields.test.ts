/**
 * Static E and B fields by superposition — analytic checks.
 *
 * Two invariants carry most of this file, because each one is a statement about
 * two functions agreeing that neither can be checked alone:
 *
 *   `E⃗ = −∇V` — a field and a potential that disagree each look perfectly
 *   plausible in isolation. Central-differencing the potential and comparing to
 *   the closed-form field catches a softening term applied to one and not the
 *   other, which is the failure the module's doc comment is written to prevent.
 *
 *   `Bx = ∂A_z/∂y, By = −∂A_z/∂x` — same argument, plus it is what makes the
 *   contours of `A_z` genuinely be field lines rather than approximately so.
 *
 * The orientation suite compares *every node* of *every buffer* against the
 * pointwise evaluator at that node's world coordinates. A transposed field is
 * the most convincing wrong picture in this codebase — still finite, still
 * smooth, still symmetric-looking — so symmetry arguments are worthless here and
 * only world coordinates settle it. Every such grid is `nx ≠ ny` with sources at
 * non-node, non-mirror positions, because a square grid with a centred source is
 * invariant under the exact bug the test exists to find.
 */

import { describe, it, expect } from 'vitest';
import { makeGrid, gridIndex, gridX, gridY } from '../grid';
import { PHYSICAL_CONSTANTS } from '../../../units';
import {
  makeFields,
  fieldsAddCharge,
  fieldsAddCurrent,
  fieldsMoveCharge,
  fieldsSetCharges,
  fieldsSetCurrents,
  fieldsClearSources,
  fieldsSetSoftening,
  fieldsTotalCharge,
  electricPotentialAt,
  electricFieldAt,
  magneticFieldAt,
  magneticVectorPotentialAt,
  electricMagnitudeAt,
  magneticMagnitudeAt,
  chargePotentialEnergy,
  fieldsInteractionEnergy,
  fieldsRecompute,
  fieldsEnsure,
  fieldsMagnitude,
  fieldsMagnitudeInto,
  fieldsPotentialHeatmap,
  fieldsMagnitudeHeatmap,
  fieldsPotentialExtent,
  fieldsIsFinite,
  fieldsVectorSamples,
  fieldsEquipotentials,
  fieldsMagneticFieldLines,
  fieldsSuggestLevels,
  fieldsStreamline,
  fieldsChargeFieldLines,
  COULOMB_CONSTANT,
  VACUUM_PERMEABILITY,
  VACUUM_PERMITTIVITY,
  type FieldsState,
} from '../fields';

/** Probe points for the differential-identity suites, all well clear of every source. */
const PROBES: [number, number][] = [
  [0.7, 0.35],
  [-1.2, 0.9],
  [0.1, -1.4],
  [2.2, 1.7],
  [-0.4, -0.6],
  [1.5, -2.1],
];

/** Step for the central differences. Balances truncation (~h²) against roundoff (~ε/h). */
const FD_H = 1e-5;

/** Three charges, no mirror symmetry, in unit-`k` scale so the numbers stay readable. */
function threeCharges(softening = 0): FieldsState {
  return makeFields({
    grid: makeGrid(9, 7, -3, 3, -2.5, 2.5),
    charges: [
      { x: 0, y: 0, q: 2 },
      { x: 1.3, y: -0.7, q: -3 },
      { x: -0.6, y: 0.9, q: 1.5 },
    ],
    softening,
    k: 1,
  });
}

/** Two wires of unequal, opposite-signed current — shared by the contour suites. */
const TWO_WIRES = [
  { x: -0.6, y: 0.2, current: 3 },
  { x: 0.7, y: -0.4, current: -1 },
];

/** Three `A_z` levels that cross the `TWO_WIRES` domain in different topologies. */
const WIRE_LEVELS = [-0.2, 0, 0.35];

/** Two wires of unequal, opposite-signed current. */
function twoWires(softening = 0): FieldsState {
  return makeFields({
    grid: makeGrid(9, 7, -3, 3, -2.5, 2.5),
    currents: [
      { x: 0.2, y: -0.3, current: 5 },
      { x: -1.1, y: 0.4, current: -2 },
    ],
    softening,
    mu0: 1,
  });
}

/** Largest absolute value in a buffer. */
function maxAbs(f: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < f.length; i++) m = Math.max(m, Math.abs(f[i]));
  return m;
}

// ---------------------------------------------------------------------------

describe('makeFields', () => {
  it('sizes every buffer to the grid and starts uncomputed', () => {
    const g = makeGrid(11, 7, -1, 1, -2, 2);
    const s = makeFields({ grid: g });
    const n = 11 * 7;
    expect(s.potential).toHaveLength(n);
    expect(s.ex).toHaveLength(n);
    expect(s.ey).toHaveLength(n);
    expect(s.bx).toHaveLength(n);
    expect(s.by).toHaveLength(n);
    expect(s.az).toHaveLength(n);
    expect(s.computed).toBe(false);
    expect(s.softening).toBe(0);
    expect(s.k).toBe(COULOMB_CONSTANT);
    expect(s.mu0).toBe(VACUUM_PERMEABILITY);
  });

  it('copies the source lists instead of aliasing the caller’s arrays', () => {
    const charges = [{ x: 1, y: 2, q: 3 }];
    const currents = [{ x: 4, y: 5, current: 6 }];
    const s = makeFields({ grid: makeGrid(5, 5, 0, 1, 0, 1), charges, currents });

    // Mutating the caller's objects must not reach into the solver, or a UI that
    // rebuilds its own list every frame would be editing solver state by accident.
    charges[0].q = 99;
    currents[0].current = 99;
    charges.push({ x: 0, y: 0, q: 7 });

    expect(s.charges).toHaveLength(1);
    expect(s.charges[0].q).toBe(3);
    expect(s.currents[0].current).toBe(6);
  });

  it('rejects negative or non-finite softening and non-finite constants', () => {
    const g = makeGrid(5, 5, 0, 1, 0, 1);
    expect(() => makeFields({ grid: g, softening: -1 })).toThrow('non-negative');
    expect(() => makeFields({ grid: g, softening: NaN })).toThrow('non-negative');
    expect(() => makeFields({ grid: g, k: Infinity })).toThrow('finite');
    expect(() => makeFields({ grid: g, mu0: NaN })).toThrow('finite');
    expect(() => makeFields({ grid: g, softening: 0 })).not.toThrow();
  });

  it('accepts a source-free state as a uniformly zero field, not an error', () => {
    const s = makeFields({ grid: makeGrid(7, 5, -1, 1, -1, 1) });
    fieldsEnsure(s);
    expect(maxAbs(s.potential)).toBe(0);
    expect(maxAbs(s.ex)).toBe(0);
    expect(maxAbs(s.by)).toBe(0);
    expect(maxAbs(s.az)).toBe(0);
    expect(fieldsIsFinite(s)).toBe(true);
    expect(fieldsPotentialExtent(s)).toEqual({ min: 0, max: 0 });
    // No scale to hang levels off, so no levels — rather than a degenerate set at 0.
    expect(fieldsSuggestLevels(s)).toEqual([]);
  });
});

describe('constants', () => {
  it('match units.ts’ PHYSICAL_CONSTANTS table', () => {
    // The module restates these rather than importing `units.ts`, because it sits
    // below it in the layering. This test is the only thing standing between that
    // decision and a silent drift between the two tables.
    expect(COULOMB_CONSTANT).toBe(PHYSICAL_CONSTANTS.k_coulomb.value);
    expect(COULOMB_CONSTANT).toBe(PHYSICAL_CONSTANTS.coulomb_constant.value);
    expect(VACUUM_PERMEABILITY).toBe(PHYSICAL_CONSTANTS.mu_0.value);
    expect(VACUUM_PERMEABILITY).toBe(PHYSICAL_CONSTANTS.vacuum_permeability.value);
    expect(VACUUM_PERMITTIVITY).toBe(PHYSICAL_CONSTANTS.epsilon_0.value);
    expect(VACUUM_PERMITTIVITY).toBe(PHYSICAL_CONSTANTS.vacuum_permittivity.value);
  });

  it('are mutually consistent: k = 1/(4πε₀) and ε₀μ₀c² = 1', () => {
    const kFromEps = 1 / (4 * Math.PI * VACUUM_PERMITTIVITY);
    expect(Math.abs(kFromEps / COULOMB_CONSTANT - 1)).toBeLessThan(1e-9);
    const c = PHYSICAL_CONSTANTS.c_light.value;
    expect(Math.abs(VACUUM_PERMITTIVITY * VACUUM_PERMEABILITY * c * c - 1)).toBeLessThan(1e-9);
  });
});

describe('Coulomb potential and field', () => {
  it('reproduce kq/r and kq/r² exactly for one charge, in unit-k scale', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: 2 }], k: 1 });
    // The 3–4–5 triangle, so r = 5 with no rounding of its own.
    expect(electricPotentialAt(s, 3, 4)).toBeCloseTo(2 / 5, 15);
    const e = electricFieldAt(s, 3, 4);
    expect(e.x).toBeCloseTo(0.048, 15); // (2/125)·3
    expect(e.y).toBeCloseTo(0.064, 15); // (2/125)·4
    expect(electricMagnitudeAt(s, 3, 4)).toBeCloseTo(2 / 25, 15);
  });

  it('reproduce the SI numbers for a 2 nC charge at 5 m', () => {
    const q = 2e-9;
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q }] });
    const kq = COULOMB_CONSTANT * q; // 17.9751035846 V·m
    expect(electricPotentialAt(s, 3, 4)).toBeCloseTo(kq / 5, 12);
    const e = electricFieldAt(s, 3, 4);
    expect(e.x).toBeCloseTo((kq / 125) * 3, 12);
    expect(e.y).toBeCloseTo((kq / 125) * 4, 12);
    expect(electricMagnitudeAt(s, 3, 4)).toBeCloseTo(kq / 25, 12);
  });

  it('point away from a positive charge and toward a negative one', () => {
    const pos = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const neg = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: -1 }], k: 1 });
    const ep = electricFieldAt(pos, 2, 0);
    const en = electricFieldAt(neg, 2, 0);
    expect(ep.x).toBeGreaterThan(0);
    expect(en.x).toBeLessThan(0);
    expect(electricPotentialAt(pos, 2, 0)).toBeGreaterThan(0);
    expect(electricPotentialAt(neg, 2, 0)).toBeLessThan(0);
  });

  it('superpose linearly', () => {
    const g = makeGrid(5, 5, -1, 1, -1, 1);
    const a = makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 2 }], k: 1 });
    const b = makeFields({ grid: g, charges: [{ x: 1.3, y: -0.7, q: -3 }], k: 1 });
    const both = makeFields({
      grid: g,
      charges: [
        { x: 0, y: 0, q: 2 },
        { x: 1.3, y: -0.7, q: -3 },
      ],
      k: 1,
    });
    for (const [x, y] of PROBES) {
      expect(electricPotentialAt(both, x, y)).toBeCloseTo(
        electricPotentialAt(a, x, y) + electricPotentialAt(b, x, y),
        13,
      );
      const eb = electricFieldAt(both, x, y);
      const ea = electricFieldAt(a, x, y);
      const ec = electricFieldAt(b, x, y);
      expect(eb.x).toBeCloseTo(ea.x + ec.x, 13);
      expect(eb.y).toBeCloseTo(ea.y + ec.y, 13);
    }
  });

  it('falls off as 1/r², not as the 2D log', () => {
    // A 2D line-charge potential would give ln(r) and a 1/r field. Every sim in
    // the catalogue that shows a Coulomb field would then be wrong, so pin the
    // exponent rather than trusting the formula to have been typed correctly.
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    expect(electricMagnitudeAt(s, 1, 0) / electricMagnitudeAt(s, 2, 0)).toBeCloseTo(4, 12);
    expect(electricMagnitudeAt(s, 2, 0) / electricMagnitudeAt(s, 4, 0)).toBeCloseTo(4, 12);
    expect(electricPotentialAt(s, 1, 0) / electricPotentialAt(s, 2, 0)).toBeCloseTo(2, 12);
  });

  it('returns a finite hole rather than Infinity exactly on an unsoftened charge', () => {
    // One Infinity in a grid buffer flattens the renderer's colour scale for the
    // entire frame, so every other node collapses to one colour. A finite hole
    // keeps the rest of the picture readable.
    const s = makeFields({
      grid: makeGrid(5, 5, -1, 1, -1, 1),
      charges: [
        { x: 0, y: 0, q: 1 },
        { x: 1, y: 0, q: 2 },
      ],
      k: 1,
    });
    const v = electricPotentialAt(s, 0, 0);
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeCloseTo(2 / 1, 15); // only the other charge contributes
    const e = electricFieldAt(s, 0, 0);
    expect(Number.isFinite(e.x)).toBe(true);
    expect(e.x).toBeCloseTo(-2, 15); // pushed back toward −x by the +2 at x = 1
    expect(e.y).toBeCloseTo(0, 15);
  });

  it('gives a finite, bounded core when softened', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: 1 }], k: 1, softening: 0.5 });
    expect(electricPotentialAt(s, 0, 0)).toBeCloseTo(2, 15); // 1/√0.25
    expect(electricPotentialAt(s, 1, 0)).toBeCloseTo(1 / Math.sqrt(1.25), 15);
    // E → 0 at the centre of a Plummer core, and rises before it falls.
    const e0 = electricFieldAt(s, 0, 0);
    expect(Math.hypot(e0.x, e0.y)).toBe(0);
    expect(electricFieldAt(s, 1, 0).x).toBeCloseTo(1 / Math.pow(1.25, 1.5), 15);
    expect(electricMagnitudeAt(s, 0.5, 0)).toBeGreaterThan(electricMagnitudeAt(s, 0.05, 0));
  });

  it('softening weakens each charge’s own contribution monotonically, and vanishes at large r', () => {
    // Note the claim is *per charge*. The total |V| of a mixed-sign configuration
    // can genuinely *rise* with ε, because a nearby cancelling term is softened
    // more than a distant one — so "softening always reduces |V|" is false for the
    // sum and only true term by term.
    const g = makeGrid(5, 5, -1, 1, -1, 1);
    const one = (eps: number) => makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 2 }], k: 1, softening: eps });
    const epsilons = [0, 0.1, 0.25, 0.5, 1];
    for (const [x, y] of PROBES) {
      let prevV = Infinity;
      let prevE = Infinity;
      for (const eps of epsilons) {
        const s = one(eps);
        const v = Math.abs(electricPotentialAt(s, x, y));
        const e = electricMagnitudeAt(s, x, y);
        expect(v).toBeLessThan(prevV);
        expect(e).toBeLessThan(prevE);
        prevV = v;
        prevE = e;
      }
    }

    // And 100 m out, ε = 0.35 is a ~6e-6 relative correction — softening is a core
    // treatment, not a global rescale.
    const far = electricPotentialAt(threeCharges(0.35), 100, 0) / electricPotentialAt(threeCharges(0), 100, 0);
    expect(far).toBeGreaterThan(0.9999);
    expect(far).toBeLessThan(1.0001);
  });
});

describe('E⃗ = −∇V', () => {
  const check = (s: FieldsState) => {
    for (const [x, y] of PROBES) {
      const gx = (electricPotentialAt(s, x + FD_H, y) - electricPotentialAt(s, x - FD_H, y)) / (2 * FD_H);
      const gy = (electricPotentialAt(s, x, y + FD_H) - electricPotentialAt(s, x, y - FD_H)) / (2 * FD_H);
      const e = electricFieldAt(s, x, y);
      const scale = Math.hypot(e.x, e.y);
      // Guard against the identity holding trivially because the field is ~0.
      expect(scale).toBeGreaterThan(1e-3);
      expect(Math.abs(-gx - e.x) / scale).toBeLessThan(1e-7);
      expect(Math.abs(-gy - e.y) / scale).toBeLessThan(1e-7);
    }
  };

  it('holds for the bare Coulomb field', () => check(threeCharges(0)));

  it('holds for the softened field too — the pair is exact for any ε', () => {
    // `V = kq/√(r²+ε²)` and `E⃗ = kq r⃗/(r²+ε²)^{3/2}` are an exact −∇ pair. Softening
    // the field while leaving the potential bare would put the equipotentials and
    // the arrows in disagreement about where the energy is: internally inconsistent,
    // and completely invisible in either picture alone.
    check(threeCharges(0.4));
  });

  it('is curl-free: ∂Ex/∂y = ∂Ey/∂x', () => {
    const s = threeCharges(0.25);
    for (const [x, y] of PROBES) {
      const dExdy = (electricFieldAt(s, x, y + FD_H).x - electricFieldAt(s, x, y - FD_H).x) / (2 * FD_H);
      const dEydx = (electricFieldAt(s, x + FD_H, y).y - electricFieldAt(s, x - FD_H, y).y) / (2 * FD_H);
      const scale = Math.abs(dExdy) + Math.abs(dEydx);
      expect(scale).toBeGreaterThan(1e-6);
      expect(Math.abs(dExdy - dEydx) / scale).toBeLessThan(1e-6);
    }
  });
});

describe('magnetostatics', () => {
  it('gives μ₀I/2πr with counter-clockwise handedness for +z current', () => {
    const s = makeFields({
      grid: makeGrid(5, 5, -1, 1, -1, 1),
      currents: [{ x: 0, y: 0, current: 1 }],
      mu0: 1,
    });
    // Directly on the +x side of a wire carrying current out of the screen, B is +y.
    // A sign slip here is invisible in a magnitude heatmap and wrong in every arrow.
    const b = magneticFieldAt(s, 2, 0);
    expect(b.x).toBeCloseTo(0, 15);
    expect(b.y).toBeCloseTo(1 / (4 * Math.PI), 15); // (1/2π)/2
    expect(b.y).toBeGreaterThan(0);

    // Walk the four compass points: the field must rotate CCW with the position.
    expect(magneticFieldAt(s, 0, 2).x).toBeLessThan(0);
    expect(magneticFieldAt(s, -2, 0).y).toBeLessThan(0);
    expect(magneticFieldAt(s, 0, -2).x).toBeGreaterThan(0);

    // Reversing the current reverses the circulation.
    fieldsSetCurrents(s, [{ x: 0, y: 0, current: -1 }]);
    expect(magneticFieldAt(s, 2, 0).y).toBeLessThan(0);
  });

  it('is perpendicular to the radius and falls off as 1/r', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), currents: [{ x: 0, y: 0, current: 3 }], mu0: 1 });
    for (const [x, y] of PROBES) {
      const b = magneticFieldAt(s, x, y);
      const dot = x * b.x + y * b.y;
      expect(Math.abs(dot) / (Math.hypot(x, y) * Math.hypot(b.x, b.y))).toBeLessThan(1e-14);
    }
    expect(magneticMagnitudeAt(s, 1, 0) / magneticMagnitudeAt(s, 2, 0)).toBeCloseTo(2, 12);
    expect(magneticMagnitudeAt(s, 2, 0) / magneticMagnitudeAt(s, 6, 0)).toBeCloseTo(3, 12);
  });

  it('reproduces the SI textbook number: 10 A at 2 m is 1 μT', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), currents: [{ x: 0, y: 0, current: 10 }] });
    // μ₀ is 4π×10⁻⁷ to nine figures, so μ₀·10/(2π·2) lands on 1e-6 T.
    expect(magneticMagnitudeAt(s, 2, 0)).toBeCloseTo(1e-6, 14);
  });

  it('B⃗ = ∇×A⃗ exactly: Bx = ∂A_z/∂y, By = −∂A_z/∂x', () => {
    for (const eps of [0, 0.45]) {
      const s = twoWires(eps);
      for (const [x, y] of PROBES) {
        const dAdx =
          (magneticVectorPotentialAt(s, x + FD_H, y) - magneticVectorPotentialAt(s, x - FD_H, y)) / (2 * FD_H);
        const dAdy =
          (magneticVectorPotentialAt(s, x, y + FD_H) - magneticVectorPotentialAt(s, x, y - FD_H)) / (2 * FD_H);
        const b = magneticFieldAt(s, x, y);
        const scale = Math.max(1e-12, Math.hypot(b.x, b.y));
        expect(scale).toBeGreaterThan(1e-3);
        expect(Math.abs(dAdy - b.x) / scale).toBeLessThan(1e-7);
        expect(Math.abs(-dAdx - b.y) / scale).toBeLessThan(1e-7);
      }
    }
  });

  it('is divergence-free, as a consequence of coming from A_z', () => {
    const s = twoWires(0.3);
    for (const [x, y] of PROBES) {
      const dBxdx = (magneticFieldAt(s, x + FD_H, y).x - magneticFieldAt(s, x - FD_H, y).x) / (2 * FD_H);
      const dBydy = (magneticFieldAt(s, x, y + FD_H).y - magneticFieldAt(s, x, y - FD_H).y) / (2 * FD_H);
      const scale = Math.abs(dBxdx) + Math.abs(dBydy);
      expect(scale).toBeGreaterThan(1e-6);
      // The two terms are individually large and cancel — that cancellation is
      // the content of ∇·B⃗ = 0, and it is exact here rather than approximate.
      expect(Math.abs(dBxdx + dBydy) / scale).toBeLessThan(1e-6);
    }
  });

  it('satisfies Ampère’s law: ∮B⃗·dl⃗ = μ₀I_enclosed', () => {
    const circulation = (s: FieldsState, cx: number, cy: number, R: number, n = 2048): number => {
      let sum = 0;
      for (let m = 0; m < n; m++) {
        const th = (2 * Math.PI * (m + 0.5)) / n;
        const b = magneticFieldAt(s, cx + R * Math.cos(th), cy + R * Math.sin(th));
        // t̂ = (−sinθ, cosθ), |dl⃗| = R dθ.
        sum += (-Math.sin(th) * b.x + Math.cos(th) * b.y) * R * ((2 * Math.PI) / n);
      }
      return sum;
    };

    const s = makeFields({
      grid: makeGrid(5, 5, -1, 1, -1, 1),
      currents: [{ x: 0, y: 0, current: 3 }],
      mu0: 1,
    });
    // B⃗·t̂ is exactly constant on a centred circle, so this is exact, not converged.
    expect(circulation(s, 0, 0, 1)).toBeCloseTo(3, 12);
    expect(circulation(s, 0, 0, 7.5)).toBeCloseTo(3, 12);
    // An off-centre loop still enclosing the wire gets the same answer.
    expect(circulation(s, 0.4, -0.25, 2)).toBeCloseTo(3, 9);
    // A loop enclosing nothing gets zero.
    expect(circulation(s, 6, 0, 1)).toBeCloseTo(0, 9);

    // Two wires: the loop sees the algebraic sum of what it encloses.
    fieldsSetCurrents(s, [
      { x: 0, y: 0, current: 3 },
      { x: 5, y: 0, current: -8 },
    ]);
    expect(circulation(s, 0, 0, 1)).toBeCloseTo(3, 9);
    expect(circulation(s, 5, 0, 1)).toBeCloseTo(-8, 9);
    expect(circulation(s, 2.5, 0, 6)).toBeCloseTo(-5, 9);

    // Softening smears the current over a core, so a loop of radius R only
    // encloses the fraction R²/(R²+ε²) of it. This is the *right* answer for a
    // softened field, and it is an independent prediction: nothing in the module
    // computes it.
    const soft = makeFields({
      grid: makeGrid(5, 5, -1, 1, -1, 1),
      currents: [{ x: 0, y: 0, current: 3 }],
      mu0: 1,
      softening: 0.3,
    });
    expect(circulation(soft, 0, 0, 1)).toBeCloseTo((3 * 1) / (1 + 0.09), 12);
    expect(circulation(soft, 0, 0, 0.3)).toBeCloseTo((3 * 0.09) / (0.09 + 0.09), 12);
  });

  it('returns a finite hole exactly on an unsoftened wire', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), currents: [{ x: 0, y: 0, current: 4 }], mu0: 1 });
    expect(magneticMagnitudeAt(s, 0, 0)).toBe(0);
    expect(Number.isFinite(magneticVectorPotentialAt(s, 0, 0))).toBe(true);
    expect(magneticVectorPotentialAt(s, 0, 0)).toBe(0);
  });

  it('keeps charges and currents in separate channels', () => {
    // The two source types deliberately do not share a kernel; a charge must
    // contribute nothing to B and a wire nothing to V.
    const s = makeFields({
      grid: makeGrid(7, 5, -2, 2, -1, 1),
      charges: [{ x: 0.3, y: 0.2, q: 5 }],
      currents: [{ x: -0.4, y: 0.1, current: 7 }],
      k: 1,
      mu0: 1,
    });
    fieldsEnsure(s);
    expect(electricPotentialAt(s, 1.1, 0.6)).not.toBe(0);
    expect(magneticMagnitudeAt(s, 1.1, 0.6)).toBeGreaterThan(0);

    fieldsSetCurrents(s, []);
    const vNoWire = electricPotentialAt(s, 1.1, 0.6);
    fieldsSetCurrents(s, [{ x: -0.4, y: 0.1, current: 7 }]);
    expect(electricPotentialAt(s, 1.1, 0.6)).toBe(vNoWire);

    fieldsSetCharges(s, []);
    expect(magneticMagnitudeAt(s, 1.1, 0.6)).toBeGreaterThan(0);
    expect(electricPotentialAt(s, 1.1, 0.6)).toBe(0);
  });
});

describe('energy', () => {
  it('U = qV for a test charge', () => {
    const s = threeCharges(0.2);
    for (const [x, y] of PROBES) {
      expect(chargePotentialEnergy(s, x, y, -2.5)).toBeCloseTo(-2.5 * electricPotentialAt(s, x, y), 13);
    }
    expect(chargePotentialEnergy(s, 0.7, 0.35, 0)).toBe(0);
  });

  it('pair-sums the configuration energy with no self-term', () => {
    const s = makeFields({
      grid: makeGrid(5, 5, -1, 1, -1, 1),
      charges: [
        { x: 0, y: 0, q: 2 },
        { x: 4, y: 0, q: -3 },
        { x: 0, y: 3, q: 1 },
      ],
      k: 1,
    });
    // 2·(−3)/4 + 2·1/3 + (−3)·1/5 = −1.5 + 0.6̄ − 0.6
    expect(fieldsInteractionEnergy(s)).toBeCloseTo(-1.5 + 2 / 3 - 0.6, 14);

    // A lone charge has no interaction energy — a self-energy term would make
    // this diverge, and would double-count every pair in a larger system.
    fieldsSetCharges(s, [{ x: 1, y: 2, q: 9 }]);
    expect(fieldsInteractionEnergy(s)).toBe(0);
    fieldsSetCharges(s, []);
    expect(fieldsInteractionEnergy(s)).toBe(0);
  });

  it('is negative for unlike charges and positive for like ones', () => {
    const g = makeGrid(5, 5, -1, 1, -1, 1);
    const like = makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 1 }, { x: 1, y: 0, q: 2 }], k: 1 });
    const unlike = makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 1 }, { x: 1, y: 0, q: -2 }], k: 1 });
    expect(fieldsInteractionEnergy(like)).toBeCloseTo(2, 14);
    expect(fieldsInteractionEnergy(unlike)).toBeCloseTo(-2, 14);
  });

  it('tracks the work done bringing two like charges together', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1), charges: [{ x: 0, y: 0, q: 1 }, { x: 4, y: 0, q: 1 }], k: 1 });
    const far = fieldsInteractionEnergy(s);
    fieldsMoveCharge(s, 1, 1, 0);
    expect(fieldsInteractionEnergy(s)).toBeGreaterThan(far);
    expect(fieldsInteractionEnergy(s) - far).toBeCloseTo(1 - 0.25, 14);
  });

  it('counts total charge, and reduces to the multipole expansion far away', () => {
    const s = threeCharges();
    expect(fieldsTotalCharge(s)).toBeCloseTo(0.5, 14); // 2 − 3 + 1.5

    // The far field is *not* just the monopole at any finite distance: with
    // Q = 0.5 and p_x = Σqᵢxᵢ = −4.8, the dipole term is a 1% correction even at
    // 1000 m, because the configuration is nearly neutral. Asserting kQ/r alone
    // to tight tolerance would fail for an entirely correct field — so assert the
    // expansion the field actually obeys.
    const px = 2 * 0 + -3 * 1.3 + 1.5 * -0.6;
    expect(px).toBeCloseTo(-4.8, 14);
    // Along +x, V ≈ kQ/r + k·p_x/r². The residual here is the quadrupole, ~4e-9.
    expect(electricPotentialAt(s, 1000, 0)).toBeCloseTo(0.5 / 1000 + px / 1e6, 7);
    // Only in the true limit does r·V → Q.
    expect(electricPotentialAt(s, 1e6, 0) * 1e6).toBeCloseTo(0.5, 4);

    fieldsClearSources(s);
    expect(fieldsTotalCharge(s)).toBe(0);
  });
});

describe('grid evaluation and orientation', () => {
  it('fills every node with exactly what the pointwise evaluator gives there', () => {
    // The load-bearing orientation test. `nx ≠ ny`, sources at non-node,
    // non-mirror positions, and *every* buffer compared against the analytic
    // value at that node's world coordinates. A transposed buffer is smooth,
    // finite and plausible; only world coordinates catch it.
    const g = makeGrid(23, 17, -2.7, 3.1, -1.9, 2.3);
    const s = makeFields({
      grid: g,
      charges: [
        { x: 0.37, y: -0.51, q: 2 },
        { x: -1.13, y: 1.07, q: -3 },
      ],
      currents: [{ x: 1.29, y: 0.43, current: 4 }],
      k: 1,
      mu0: 1,
      softening: 0.11,
    });
    fieldsRecompute(s);

    const e = { x: 0, y: 0 };
    const b = { x: 0, y: 0 };
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        const k = gridIndex(g, i, j);
        const x = gridX(g, i);
        const y = gridY(g, j);
        electricFieldAt(s, x, y, e);
        magneticFieldAt(s, x, y, b);
        expect(s.potential[k]).toBeCloseTo(electricPotentialAt(s, x, y), 14);
        expect(s.ex[k]).toBeCloseTo(e.x, 14);
        expect(s.ey[k]).toBeCloseTo(e.y, 14);
        expect(s.bx[k]).toBeCloseTo(b.x, 14);
        expect(s.by[k]).toBeCloseTo(b.y, 14);
        expect(s.az[k]).toBeCloseTo(magneticVectorPotentialAt(s, x, y), 14);
      }
    }
  });

  it('puts the hot node at the row/column the charge actually sits in', () => {
    // dx = dy = 1, charge at (3.2, 1.9) → nearest node is i = 3, j = 2.
    const g = makeGrid(5, 3, 0, 4, 0, 2);
    const s = makeFields({ grid: g, charges: [{ x: 3.2, y: 1.9, q: 1 }], k: 1 });
    const rows = fieldsPotentialHeatmap(s);
    expect(rows).toHaveLength(3); // ny rows
    expect(rows[0]).toHaveLength(5); // nx columns

    let best = -Infinity;
    let bi = -1;
    let bj = -1;
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        if (rows[j][i] > best) {
          best = rows[j][i];
          bi = i;
          bj = j;
        }
      }
    }
    // A transposed heatmap would report (2, 3) — which does not even exist on a
    // 5×3 grid, and on a square grid would silently be the wrong corner.
    expect(bi).toBe(3);
    expect(bj).toBe(2);

    // And the nesting is out[j][i] over the whole grid, not just at the peak.
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        expect(rows[j][i]).toBe(s.potential[gridIndex(g, i, j)]);
      }
    }
  });

  it('recomputes lazily and invalidates on every source mutation', () => {
    const s = makeFields({ grid: makeGrid(9, 7, -2, 2, -1.5, 1.5), charges: [{ x: 0.3, y: 0.2, q: 1 }], k: 1 });
    expect(s.computed).toBe(false);
    expect(maxAbs(s.potential)).toBe(0); // untouched until asked

    expect(fieldsEnsure(s)).toBe(s);
    expect(s.computed).toBe(true);
    const before = s.potential.slice();

    // Every mutator marks dirty.
    const mutators: [string, () => void][] = [
      ['addCharge', () => fieldsAddCharge(s, 1, 1, 1)],
      ['addCurrent', () => fieldsAddCurrent(s, -1, 0, 2)],
      ['moveCharge', () => fieldsMoveCharge(s, 0, -0.9, 0.4)],
      ['setCharges', () => fieldsSetCharges(s, [{ x: 0, y: 0, q: 1 }])],
      ['setCurrents', () => fieldsSetCurrents(s, [])],
      ['setSoftening', () => fieldsSetSoftening(s, 0.2)],
      ['clearSources', () => fieldsClearSources(s)],
    ];
    for (const [name, mutate] of mutators) {
      fieldsEnsure(s);
      expect(s.computed).toBe(true);
      mutate();
      expect(s.computed).toBe(false);
      expect(name.length).toBeGreaterThan(0);
    }

    // And a move genuinely changes the field, so `computed` is not just a flag
    // that happens to flip while the buffers stay stale. Restore ε too — the
    // mutator loop above left it at 0.2, which alone shifts the peak.
    fieldsSetSoftening(s, 0);
    fieldsSetCharges(s, [{ x: 0.3, y: 0.2, q: 1 }]);
    fieldsEnsure(s);
    expect(maxAbs(s.potential)).toBeCloseTo(maxAbs(before), 12);
    fieldsMoveCharge(s, 0, -1.4, -1.1);
    fieldsEnsure(s);
    let differs = 0;
    for (let k = 0; k < before.length; k++) if (Math.abs(before[k] - s.potential[k]) > 1e-9) differs++;
    expect(differs).toBeGreaterThan(before.length / 2);
  });

  it('rejects an out-of-range charge index rather than silently no-op’ing', () => {
    const s = threeCharges();
    expect(() => fieldsMoveCharge(s, 3, 0, 0)).toThrow('no charge at index 3');
    expect(() => fieldsMoveCharge(s, -1, 0, 0)).toThrow('no charge');
    expect(() => fieldsMoveCharge(s, 2, 0, 0)).not.toThrow();
    expect(() => fieldsSetSoftening(s, -0.1)).toThrow('non-negative');
  });

  it('returns indices from the add helpers so a caller can move a source later', () => {
    const s = makeFields({ grid: makeGrid(5, 5, -1, 1, -1, 1) });
    expect(fieldsAddCharge(s, 0, 0, 1)).toBe(0);
    expect(fieldsAddCharge(s, 1, 0, 2)).toBe(1);
    expect(fieldsAddCurrent(s, 0, 1, 3)).toBe(0);
    expect(fieldsAddCurrent(s, 0, 2, 4)).toBe(1);
    fieldsMoveCharge(s, 1, 5, 5);
    expect(s.charges[1]).toEqual({ x: 5, y: 5, q: 2 });
  });

  it('reports magnitudes consistent with the component buffers', () => {
    const s = threeCharges(0.15);
    fieldsAddCurrent(s, 0.4, -0.2, 6);
    const em = fieldsMagnitude(s, 'E');
    const bm = fieldsMagnitude(s, 'B');
    for (let k = 0; k < em.length; k++) {
      expect(em[k]).toBeCloseTo(Math.hypot(s.ex[k], s.ey[k]), 14);
      expect(bm[k]).toBeCloseTo(Math.hypot(s.bx[k], s.by[k]), 14);
      expect(em[k]).toBeGreaterThanOrEqual(0);
    }
    // `Into` writes the same numbers without allocating.
    const out = new Float64Array(em.length);
    fieldsMagnitudeInto(s, 'E', out);
    for (let k = 0; k < em.length; k++) expect(out[k]).toBe(em[k]);

    const rows = fieldsMagnitudeHeatmap(s, 'B');
    expect(rows).toHaveLength(s.grid.ny);
    expect(rows[0]).toHaveLength(s.grid.nx);
    expect(rows[2][3]).toBeCloseTo(bm[gridIndex(s.grid, 3, 2)], 14);
  });

  it('decimates vector samples by stride, in nodes', () => {
    const g = makeGrid(7, 5, 0, 6, 0, 4);
    const s = makeFields({ grid: g, charges: [{ x: 2.5, y: 1.5, q: 1 }], k: 1 });
    const all = fieldsVectorSamples(s, 'E');
    expect(all).toHaveLength(35);
    expect(all[0]).toEqual({ x: 0, y: 0, vx: s.ex[0], vy: s.ey[0], magnitude: Math.hypot(s.ex[0], s.ey[0]) });

    // i ∈ {0,3,6}, j ∈ {0,3} → 6 samples.
    const strided = fieldsVectorSamples(s, 'E', 3);
    expect(strided).toHaveLength(6);
    expect(strided[0].x).toBe(0);
    expect(strided[0].y).toBe(0);
    expect(strided[1].x).toBe(gridX(g, 3));
    expect(strided[3].y).toBe(gridY(g, 3));
    for (const sample of strided) {
      const e = electricFieldAt(s, sample.x, sample.y);
      expect(sample.vx).toBeCloseTo(e.x, 14);
      expect(sample.vy).toBeCloseTo(e.y, 14);
      expect(sample.magnitude).toBeCloseTo(Math.hypot(e.x, e.y), 14);
    }

    expect(() => fieldsVectorSamples(s, 'E', 0)).toThrow('positive integer');
    expect(() => fieldsVectorSamples(s, 'E', 1.5)).toThrow('positive integer');
  });

  it('reports finiteness and the potential’s extent', () => {
    const s = threeCharges(0.2);
    expect(fieldsIsFinite(s)).toBe(true);
    const { min, max } = fieldsPotentialExtent(s);
    expect(min).toBeLessThan(0); // the −3 charge is in range
    expect(max).toBeGreaterThan(0);
    expect(min).toBeLessThan(max);
  });
});

describe('equipotentials', () => {
  it('trace the exact circle V = kq/r for a single charge', () => {
    // 160 nodes over [−2, 2] puts no node at the origin, so there is no zeroed
    // hole at the charge to produce a spurious level-1 crossing beside it.
    const g = makeGrid(160, 160, -2, 2, -2, 2);
    const s = makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const [set] = fieldsEquipotentials(s, [1]); // V = 1 ⇒ r = 1
    expect(set.level).toBe(1);
    expect(set.segments.length).toBeGreaterThan(200);
    expect(set.segments.length).toBeLessThan(400);

    let worst = 0;
    for (const seg of set.segments) {
      for (const [x, y] of seg) worst = Math.max(worst, Math.abs(Math.hypot(x, y) - 1));
    }
    // Linear interpolation along a cell edge on a 1/r profile: error ≈ h²/4.
    expect(worst).toBeLessThan(1e-3);
  });

  it('nest correctly: higher levels are smaller circles', () => {
    const g = makeGrid(160, 160, -2, 2, -2, 2);
    const s = makeFields({ grid: g, charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const sets = fieldsEquipotentials(s, [0.75, 1, 2]);
    const radius = (segments: [number, number][][]) => {
      let sum = 0;
      let n = 0;
      for (const seg of segments) for (const [x, y] of seg) { sum += Math.hypot(x, y); n++; }
      return sum / n;
    };
    expect(radius(sets[0].segments)).toBeCloseTo(1 / 0.75, 3);
    expect(radius(sets[1].segments)).toBeCloseTo(1, 3);
    expect(radius(sets[2].segments)).toBeCloseTo(0.5, 3);
  });

  it('put a dipole’s V = 0 contour exactly on the perpendicular bisector', () => {
    // dx = 0.05, so x = 0 is a node (the contour can land on it exactly) while
    // ±1.03 is not — a charge sitting on a node would zero that node and ring the
    // charge in spurious level-0 crossings.
    const g = makeGrid(81, 61, -2, 2, -1.5, 1.5);
    const s = makeFields({
      grid: g,
      charges: [
        { x: -1.03, y: 0, q: 1 },
        { x: 1.03, y: 0, q: -1 },
      ],
      k: 1,
    });
    const [set] = fieldsEquipotentials(s, [0]);
    expect(set.segments.length).toBeGreaterThan(0);
    for (const seg of set.segments) {
      for (const [x] of seg) expect(Math.abs(x)).toBeLessThan(1e-9);
    }
  });

  it('keep the result index-aligned with the requested levels', () => {
    const s = threeCharges();
    // 1e9 is nowhere on this grid; the level must survive as an empty entry so a
    // caller zipping levels to colours does not shift by one.
    const sets = fieldsEquipotentials(s, [1e9, 0.5, -1e9]);
    expect(sets).toHaveLength(3);
    expect(sets[0].level).toBe(1e9);
    expect(sets[0].segments).toEqual([]);
    expect(sets[1].segments.length).toBeGreaterThan(0);
    expect(sets[2].segments).toEqual([]);
    expect(fieldsEquipotentials(s, [])).toEqual([]);
  });
});

describe('magnetic field lines from A_z', () => {
  it('are exact circles around a single wire', () => {
    // A_z = −(μ₀I/4π)ln(r²) = 0 at r = 1 for μ₀ = I = 1.
    const g = makeGrid(160, 160, -2, 2, -2, 2);
    const s = makeFields({ grid: g, currents: [{ x: 0, y: 0, current: 1 }], mu0: 1 });
    const [set] = fieldsMagneticFieldLines(s, [0]);
    expect(set.segments.length).toBeGreaterThan(200);
    let worst = 0;
    for (const seg of set.segments) {
      for (const [x, y] of seg) worst = Math.max(worst, Math.abs(Math.hypot(x, y) - 1));
    }
    expect(worst).toBeLessThan(1e-3);
  });

  it('lie on a true level set of A_z, to second order in h', () => {
    // The direct statement of what these segments are. Evaluating `A_z` back at
    // each emitted point and comparing to the requested level tests the whole
    // chain — the buffer fill, the row-major indexing, and the edge interpolation —
    // against the analytic generator, with no geometry to argue about.
    const r = (n: number) => {
      const s = makeFields({ grid: makeGrid(n, n, -2, 2, -2, 2), currents: TWO_WIRES, mu0: 1 });
      let worst = 0;
      let points = 0;
      for (const set of fieldsMagneticFieldLines(s, WIRE_LEVELS)) {
        for (const seg of set.segments) {
          for (const [px, py] of seg) {
            worst = Math.max(worst, Math.abs(magneticVectorPotentialAt(s, px, py) - set.level));
            points++;
          }
        }
      }
      return { worst, points };
    };

    const coarse = r(81);
    const fine = r(161);
    expect(coarse.points).toBeGreaterThan(500);
    expect(coarse.worst).toBeLessThan(1e-3);
    // Linear interpolation along a cell edge is second order, so halving h must
    // quarter the error. A first-order rate here would mean the segment endpoints
    // are being placed by something other than interpolation on this field.
    expect(coarse.worst / fine.worst).toBeGreaterThan(3);
  });

  it('run along the field, not across it', () => {
    // The whole justification for contouring A_z instead of tracing streamlines:
    // a level set of A_z *is* a field line, exactly, because B⃗ = ∇×A⃗ identically.
    //
    // A marching-squares chord is a secant, though, so its direction differs from
    // the tangent by O(h) — worst case on the shortest chords, which clip a cell
    // corner and have the least angular resolution. That rate is the assertion;
    // a fixed offset that refused to shrink would mean the contours follow a
    // different field, which no single tolerance can distinguish from discretization.
    const worstSin = (n: number): { worst: number; checked: number } => {
      const s = makeFields({ grid: makeGrid(n, n, -2, 2, -2, 2), currents: TWO_WIRES, mu0: 1 });
      let worst = 0;
      let checked = 0;
      for (const set of fieldsMagneticFieldLines(s, WIRE_LEVELS)) {
        for (const [[x0, y0], [x1, y1]] of set.segments) {
          const mx = 0.5 * (x0 + x1);
          const my = 0.5 * (y0 + y1);
          const b = magneticFieldAt(s, mx, my);
          const bm = Math.hypot(b.x, b.y);
          const sm = Math.hypot(x1 - x0, y1 - y0);
          if (bm < 1e-6 || sm < 1e-12) continue;
          // |sin θ| between the chord and B⃗, from the 2D cross product.
          worst = Math.max(worst, Math.abs((x1 - x0) * b.y - (y1 - y0) * b.x) / (sm * bm));
          checked++;
        }
      }
      return { worst, checked };
    };

    const coarse = worstSin(81);
    expect(coarse.checked).toBeGreaterThan(300);
    expect(coarse.worst).toBeLessThan(0.06);
    expect(coarse.worst / worstSin(161).worst).toBeGreaterThan(1.7);
  });
});

describe('fieldsSuggestLevels', () => {
  it('gives ascending same-sign levels for a single-sign field', () => {
    const s = makeFields({ grid: makeGrid(41, 41, -2, 2, -2, 2), charges: [{ x: 0.05, y: 0.05, q: 1 }], k: 1 });
    const levels = fieldsSuggestLevels(s, 8);
    expect(levels).toHaveLength(8);
    for (const v of levels) expect(v).toBeGreaterThan(0);
    for (let m = 1; m < levels.length; m++) expect(levels[m]).toBeGreaterThan(levels[m - 1]);
    // Evenly spaced in V — equal work between adjacent contours.
    const d = levels[1] - levels[0];
    for (let m = 1; m < levels.length; m++) expect(levels[m] - levels[m - 1]).toBeCloseTo(d, 12);

    const neg = makeFields({ grid: makeGrid(41, 41, -2, 2, -2, 2), charges: [{ x: 0.05, y: 0.05, q: -1 }], k: 1 });
    const nl = fieldsSuggestLevels(neg, 8);
    expect(nl).toHaveLength(8);
    for (const v of nl) expect(v).toBeLessThan(0);
    for (let m = 1; m < nl.length; m++) expect(nl[m]).toBeGreaterThan(nl[m - 1]);
  });

  it('gives levels symmetric about zero, excluding zero, for a mixed-sign field', () => {
    const s = makeFields({
      grid: makeGrid(41, 41, -2, 2, -2, 2),
      charges: [
        { x: -0.95, y: 0.05, q: 1 },
        { x: 1.05, y: 0.05, q: -1 },
      ],
      k: 1,
    });
    const levels = fieldsSuggestLevels(s, 8);
    expect(levels).toHaveLength(8);
    for (let m = 1; m < levels.length; m++) expect(levels[m]).toBeGreaterThan(levels[m - 1]);
    for (const v of levels) expect(v).not.toBe(0);
    // V = 0 identically on the bisector; a contour along an exactly flat line is
    // a degenerate case marching squares should not be handed.
    for (let m = 0; m < 4; m++) expect(levels[m]).toBeCloseTo(-levels[7 - m], 14);
    expect(levels[0]).toBeLessThan(0);
    expect(levels[7]).toBeGreaterThan(0);
  });

  it('clips to a quantile so the levels are not all inside the first cell', () => {
    const s = makeFields({ grid: makeGrid(81, 81, -2, 2, -2, 2), charges: [{ x: 0.025, y: 0.025, q: 1 }], k: 1 });
    const { max } = fieldsPotentialExtent(s);
    const levels = fieldsSuggestLevels(s, 6, 0.9);
    // The near-charge peak is enormous; a plain min-to-max ramp would put every
    // level within one cell of it and draw six coincident circles.
    expect(levels[levels.length - 1]).toBeLessThan(max / 4);
    expect(levels[levels.length - 1]).toBeGreaterThan(0);
    // Higher quantile ⇒ levels reach further up the peak.
    const hi = fieldsSuggestLevels(s, 6, 0.99);
    expect(hi[hi.length - 1]).toBeGreaterThan(levels[levels.length - 1]);

    // Most of the suggested levels are ones the grid actually crosses. Not all:
    // the lowest level can fall below the domain's own minimum |V| (here ~1/2.8
    // at the far corner), and the quantile clip is a display heuristic that makes
    // no promise about that — so the assertion is "nearly all", not "all".
    const crossed = fieldsEquipotentials(s, levels).filter((set) => set.segments.length > 0).length;
    expect(crossed).toBeGreaterThanOrEqual(levels.length - 1);
    expect(fieldsEquipotentials(s, [levels[levels.length - 1]])[0].segments.length).toBeGreaterThan(0);
  });

  it('degenerates safely', () => {
    const s = threeCharges();
    expect(fieldsSuggestLevels(s, 0)).toEqual([]);
    expect(fieldsSuggestLevels(s, -3)).toEqual([]);
    expect(fieldsSuggestLevels(s, 2.5)).toEqual([]);
    expect(fieldsSuggestLevels(s, 1)).toHaveLength(2); // mixed sign ⇒ ±1 about zero
    expect(fieldsSuggestLevels(makeFields({ grid: makeGrid(5, 5, 0, 1, 0, 1) }))).toEqual([]);
  });
});

describe('streamlines', () => {
  it('trace an exact circle around one wire, and close after arc length 2π', () => {
    // A magnetic field line at radius 1 is a unit circle traversed at unit speed,
    // so arc-length parametrization makes this a pure integrator-accuracy test:
    // the radius is conserved by the true flow, and any drift is RK4 error.
    const s = makeFields({ grid: makeGrid(41, 41, -2, 2, -2, 2), currents: [{ x: 0, y: 0, current: 1 }], mu0: 1 });
    const path = fieldsStreamline(s, 1, 0, { field: 'B', step: 0.01, maxPoints: 700 });
    expect(path).toHaveLength(700);

    // +I is out of the screen ⇒ counter-clockwise ⇒ the first step goes to +y.
    expect(path[1][1]).toBeGreaterThan(0);
    expect(path[1][0]).toBeLessThan(1);

    let worst = 0;
    for (const [x, y] of path) worst = Math.max(worst, Math.abs(Math.hypot(x, y) - 1));
    expect(worst).toBeLessThan(1e-5);

    // 628 steps of 0.01 is arc 6.28, just short of 2π ≈ 6.2832.
    const [cx, cy] = path[628];
    expect(Math.hypot(cx - 1, cy - 0)).toBeLessThan(0.01);
  });

  it('follow the radius exactly outward from a single positive charge', () => {
    const s = makeFields({ grid: makeGrid(41, 41, -3, 3, -3, 3), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const path = fieldsStreamline(s, 0.5, 0.5, { step: 0.02, maxPoints: 5000 });
    let prev = Math.hypot(0.5, 0.5);
    for (let n = 1; n < path.length; n++) {
      const [x, y] = path[n];
      expect(y / x).toBeCloseTo(1, 10); // stays on the 45° ray
      const r = Math.hypot(x, y);
      expect(r).toBeGreaterThan(prev);
      prev = r;
    }
    // Terminates by leaving the box, not by running out of points.
    expect(path.length).toBeLessThan(5000);
    const [lx, ly] = path[path.length - 1];
    expect(Math.max(Math.abs(lx), Math.abs(ly))).toBeGreaterThan(3);
  });

  it('walk inward when direction is −1, and stop on reaching the source', () => {
    const s = makeFields({ grid: makeGrid(41, 41, -3, 3, -3, 3), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const out = fieldsStreamline(s, 2, 0, { step: 0.02, maxPoints: 400 });
    const back = fieldsStreamline(s, 2, 0, { step: 0.02, maxPoints: 400, direction: -1 });
    const [ox, oy] = out[out.length - 1];
    expect(Math.hypot(ox, oy)).toBeGreaterThan(2);
    const [bx, by] = back[back.length - 1];
    expect(Math.hypot(bx, by)).toBeLessThan(2);
    // Stops within stopRadius of the charge rather than tunnelling through it.
    expect(Math.hypot(bx, by)).toBeLessThan(0.5 * Math.min(s.grid.dx, s.grid.dy) + 0.02);
    expect(back.length).toBeLessThan(400);
  });

  it('stop at a null point, where the field has no direction', () => {
    // Two equal positive charges: E⃗ = 0 exactly at the midpoint.
    const s = makeFields({
      grid: makeGrid(41, 41, -2, 2, -2, 2),
      charges: [
        { x: -1, y: 0, q: 1 },
        { x: 1, y: 0, q: 1 },
      ],
      k: 1,
    });
    expect(electricMagnitudeAt(s, 0, 0)).toBeCloseTo(0, 15);
    // Seeded exactly on the null, the walk cannot start — only the seed comes back.
    expect(fieldsStreamline(s, 0, 0, { step: 0.01 })).toHaveLength(1);
    // And `minMagnitude` stops a line before it reaches a weak region.
    const weak = fieldsStreamline(s, 0.0, 1.6, { step: 0.01, direction: -1, minMagnitude: 0.4, maxPoints: 2000 });
    expect(weak.length).toBeGreaterThan(1);
    expect(weak.length).toBeLessThan(2000);
    const [wx, wy] = weak[weak.length - 1];
    expect(electricMagnitudeAt(s, wx, wy)).toBeLessThan(0.6);
  });

  it('respect maxPoints and always return at least the seed', () => {
    const s = threeCharges();
    expect(fieldsStreamline(s, 2.4, 1.8, { step: 0.001, maxPoints: 1 })).toHaveLength(1);
    expect(fieldsStreamline(s, 2.4, 1.8, { step: 0.001, maxPoints: 5 })).toHaveLength(5);
    // A source-free state has nowhere to go.
    const empty = makeFields({ grid: makeGrid(9, 9, -1, 1, -1, 1) });
    expect(fieldsStreamline(empty, 0.3, 0.2)).toEqual([[0.3, 0.2]]);
  });

  it('default the step to the grid spacing and reject a bad one', () => {
    const s = makeFields({ grid: makeGrid(21, 21, -2, 2, -2, 2), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const path = fieldsStreamline(s, 1, 0, { maxPoints: 3 });
    // dx = dy = 0.2, so each step advances 0.2 along the ray.
    expect(path[1][0] - path[0][0]).toBeCloseTo(0.2, 6);
    expect(() => fieldsStreamline(s, 1, 0, { step: 0 })).toThrow('positive');
    expect(() => fieldsStreamline(s, 1, 0, { step: -1 })).toThrow('positive');
    expect(() => fieldsStreamline(s, 1, 0, { step: NaN })).toThrow('positive');
  });

  it('do not need the grid buffers at all', () => {
    // The pointwise path must be independent of `computed`, or a field-line walker
    // would silently pay O(nx·ny·sources) on its first call.
    const s = makeFields({ grid: makeGrid(401, 401, -2, 2, -2, 2), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const path = fieldsStreamline(s, 1, 0, { step: 0.05, maxPoints: 20 });
    expect(path).toHaveLength(20);
    expect(s.computed).toBe(false);
    expect(maxAbs(s.potential)).toBe(0);
  });
});

describe('fieldsChargeFieldLines', () => {
  it('seeds evenly in angle and traces away from a positive charge', () => {
    const s = makeFields({ grid: makeGrid(61, 61, -3, 3, -3, 3), charges: [{ x: 0, y: 0, q: 1 }], k: 1 });
    const lines = fieldsChargeFieldLines(s, 0, 12, { step: 0.05, maxPoints: 300 });
    expect(lines).toHaveLength(12);
    const seedR = 0.5 * Math.min(s.grid.dx, s.grid.dy);
    const angles: number[] = [];
    for (const line of lines) {
      expect(line.length).toBeGreaterThan(2);
      const [sx, sy] = line[0];
      expect(Math.hypot(sx, sy)).toBeCloseTo(seedR, 12);
      angles.push(Math.atan2(sy, sx));
      // Radially outward the whole way.
      const [lx, ly] = line[line.length - 1];
      expect(Math.hypot(lx, ly)).toBeGreaterThan(Math.hypot(sx, sy));
    }
    // Twelve distinct directions, 30° apart.
    angles.sort((a, b) => a - b);
    for (let n = 1; n < angles.length; n++) {
      expect(angles[n] - angles[n - 1]).toBeCloseTo(Math.PI / 6, 9);
    }
  });

  it('traces inward from a negative charge instead of terminating on step one', () => {
    // Following the field away from a negative charge walks straight back into it,
    // so the sign is chosen inside the helper rather than left to the caller.
    const s = makeFields({ grid: makeGrid(61, 61, -3, 3, -3, 3), charges: [{ x: 0, y: 0, q: -1 }], k: 1 });
    const lines = fieldsChargeFieldLines(s, 0, 6, { step: 0.05, maxPoints: 300 });
    expect(lines).toHaveLength(6);
    for (const line of lines) {
      expect(line.length).toBeGreaterThan(2);
      const r0 = Math.hypot(line[0][0], line[0][1]);
      const rN = Math.hypot(line[line.length - 1][0], line[line.length - 1][1]);
      expect(rN).toBeGreaterThan(r0);
    }
  });

  it('connects a dipole’s lines from the + charge to the − charge', () => {
    const s = makeFields({
      grid: makeGrid(121, 121, -3, 3, -3, 3),
      charges: [
        { x: -1, y: 0, q: 1 },
        { x: 1, y: 0, q: -1 },
      ],
      k: 1,
    });
    const lines = fieldsChargeFieldLines(s, 0, 16, { step: 0.01, maxPoints: 4000 });
    expect(lines).toHaveLength(16);

    let landed = 0;
    for (const line of lines) {
      const [ex, ey] = line[line.length - 1];
      const onMinus = Math.hypot(ex - 1, ey) < 0.1;
      if (onMinus) landed++;
      // The sharp claim: a dipole field line has nowhere else to go. Every line
      // must end on the − charge or leave the box — never just stop in open space,
      // which is what a stalled or NaN-ed integrator looks like.
      const leftBox = Math.abs(ex) > 3 - 0.02 || Math.abs(ey) > 3 - 0.02;
      expect(onMinus || leftBox).toBe(true);
      // And none of them curls back onto the charge they started from.
      expect(Math.hypot(ex + 1, ey)).toBeGreaterThan(0.1);
    }
    // Half the lines head into the outer hemisphere and exit the box before they
    // can return, so a bare majority landing is the honest expectation.
    expect(landed).toBeGreaterThanOrEqual(8);
  });

  it('degenerates safely', () => {
    const s = makeFields({
      grid: makeGrid(21, 21, -2, 2, -2, 2),
      charges: [{ x: 0, y: 0, q: 0 }, { x: 1, y: 0, q: 1 }],
      k: 1,
    });
    expect(fieldsChargeFieldLines(s, 0)).toEqual([]); // q = 0 has no field lines
    expect(fieldsChargeFieldLines(s, 1, 0)).toEqual([]);
    expect(fieldsChargeFieldLines(s, 1, -2)).toEqual([]);
    expect(() => fieldsChargeFieldLines(s, 7)).toThrow('no charge at index 7');
  });
});
