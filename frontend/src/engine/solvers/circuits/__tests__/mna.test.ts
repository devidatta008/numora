/**
 * Numora — MNA circuit solver tests.
 *
 * Every assertion is against a closed-form circuit result, an exact conservation
 * identity, or a cross-check between two independent analysis paths in this module.
 * The blueprint's Phase 6 rows for this solver are "known series/parallel/divider
 * circuits" and `ω₀ = 1/√(LC)`; both are here, along with the checks that catch the
 * failure modes a divider test cannot see — a mis-signed stamp (Tellegen and KCL),
 * a history off-by-one (charge and flux quadrature), and an integration rule that
 * is secretly first order (trapezoidal vs backward Euler on the same problem).
 */

import { describe, it, expect } from 'vitest';
import {
  type CircuitElement,
  type CircuitSolution,
  type ACSolution,
  makeCircuit,
  circuitAddElement,
  circuitIndexOf,
  circuitElement,
  circuitSetValue,
  circuitSetSwitch,
  circuitNodeCount,
  sourceAt,
  solveDC,
  solveWithInitialConditions,
  makeTransient,
  transientReset,
  CircuitSolver,
  solveAC,
  acSweep,
  acLogSpace,
  acFindPeak,
  acPolar,
  acTransfer,
  resonantAngularFrequency,
  seriesDampingRatio,
  seriesQualityFactor,
  rcTimeConstant,
  rlTimeConstant,
  kclResidual,
  totalPower,
  capacitiveEnergy,
  inductiveEnergy,
  storedEnergy,
  solutionIsFinite,
  GROUND_ALIASES,
  DEFAULT_CLOSED_RESISTANCE,
  DEFAULT_OPEN_RESISTANCE,
} from '../mna';
import { cAbs, cArg } from '../../symbolic/complex';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const build = (elements: CircuitElement[], gmin?: number) => makeCircuit({ elements, gmin });

/** Relative difference, falling back to absolute when the reference is ~0. */
function relerr(got: number, want: number): number {
  const scale = Math.abs(want);
  return scale > 1e-30 ? Math.abs(got - want) / scale : Math.abs(got - want);
}

/**
 * The two audits that every solution must pass.
 *
 * KCL is checked against the *reported* element currents rather than the solution
 * vector, so it catches a reporting bug that the linear residual cannot; Tellegen is
 * checked as a fraction of the circulating power, because an absolute watt tolerance
 * is meaningless across circuits that span microwatts to kilowatts.
 */
function expectConsistent(circuit: ReturnType<typeof build>, s: CircuitSolution): void {
  expect(solutionIsFinite(s)).toBe(true);
  let scale = 0;
  for (const e of s.elements) scale += Math.abs(e.power);
  const tol = Math.max(scale, 1) * 1e-9;
  expect(Math.abs(s.diagnostics.powerBalance)).toBeLessThan(tol);

  let iScale = 0;
  for (const e of s.elements) iScale = Math.max(iScale, Math.abs(e.current));
  expect(kclResidual(circuit, s)).toBeLessThan(Math.max(iScale, 1) * 1e-9);
}

// ---------------------------------------------------------------------------
// Construction and validation
// ---------------------------------------------------------------------------

describe('makeCircuit', () => {
  it('maps every ground alias to the reference and numbers the rest in order', () => {
    const c = build([
      { kind: 'vsource', id: 'V', a: 'in', b: 'gnd', voltage: 1 },
      { kind: 'resistor', id: 'R1', a: 'in', b: 'mid', resistance: 1 },
      { kind: 'resistor', id: 'R2', a: 'mid', b: 0, resistance: 1 },
    ]);
    expect(circuitNodeCount(c)).toBe(2);
    expect(c.nodeNames).toEqual(['in', 'mid']);
    expect(c.nodeIndex.get('in')).toBe(0);
    expect(c.nodeIndex.get('mid')).toBe(1);
    for (const alias of GROUND_ALIASES) expect(c.nodeIndex.get(alias)).toBe(-1);
  });

  it('treats only the named node as ground when one is given', () => {
    const c = makeCircuit({
      ground: 'chassis',
      elements: [
        { kind: 'vsource', a: 'hot', b: 'chassis', voltage: 5 },
        { kind: 'resistor', a: 'hot', b: '0', resistance: 10 },
      ],
    });
    expect(c.nodeIndex.get('chassis')).toBe(-1);
    // '0' is an ordinary node once ground has been named explicitly — and it takes
    // row 1, because rows are numbered by first appearance and 'hot' came first.
    expect(c.nodeIndex.get('0')).toBe(1);
    expect(c.nodeNames).toEqual(['hot', '0']);
  });

  it('stringifies numeric node ids so 1 and "1" are one node', () => {
    const c = build([
      { kind: 'vsource', a: 1, b: 'gnd', voltage: 1 },
      { kind: 'resistor', a: '1', b: 'gnd', resistance: 1 },
    ]);
    expect(circuitNodeCount(c)).toBe(1);
  });

  it('rejects a zero-ohm resistor by name and points at the alternative', () => {
    expect(() => build([{ kind: 'resistor', a: 'a', b: 'b', resistance: 0 }])).toThrow(
      'closed switch',
    );
  });

  it('rejects negative and non-finite element values', () => {
    expect(() => build([{ kind: 'resistor', a: 'a', b: 'b', resistance: -5 }])).toThrow(
      'strictly positive',
    );
    expect(() => build([{ kind: 'capacitor', a: 'a', b: 'b', capacitance: 0 }])).toThrow(
      'strictly positive',
    );
    expect(() => build([{ kind: 'inductor', a: 'a', b: 'b', inductance: NaN }])).toThrow('finite');
    expect(() =>
      build([{ kind: 'vsource', a: 'a', b: 'gnd', voltage: Infinity }]),
    ).toThrow('finite');
    expect(() => build([{ kind: 'vcvs', a: 'a', b: 'gnd', ctrlPlus: 'a', ctrlMinus: 'gnd', gain: NaN }])).toThrow('finite');
  });

  it('rejects duplicate ids, naming the collision', () => {
    expect(() =>
      build([
        { kind: 'resistor', id: 'R1', a: 'a', b: 'gnd', resistance: 1 },
        { kind: 'resistor', id: 'R1', a: 'a', b: 'gnd', resistance: 2 },
      ]),
    ).toThrow('duplicate id "R1"');
  });

  it('rejects a negative gmin', () => {
    expect(() => makeCircuit({ elements: [], gmin: -1 })).toThrow('non-negative');
  });

  it('accepts a functional source without demanding a finite number', () => {
    const c = build([{ kind: 'vsource', a: 'a', b: 'gnd', voltage: (t) => 3 * t }]);
    expect(c.elements.length).toBe(1);
  });

  it('copies elements so the caller cannot mutate the circuit behind its back', () => {
    const el: CircuitElement = { kind: 'resistor', id: 'R', a: 'a', b: 'gnd', resistance: 10 };
    const c = build([{ kind: 'vsource', a: 'a', b: 'gnd', voltage: 10 }, el]);
    el.resistance = 1;
    expect((circuitElement(c, 'R') as { resistance: number }).resistance).toBe(10);
  });
});

describe('circuit mutation', () => {
  it('adds elements, introducing nodes and bumping the revision', () => {
    const c = build([{ kind: 'vsource', a: 'a', b: 'gnd', voltage: 5 }]);
    const rev = c.revision;
    const n = circuitAddElement(c, { kind: 'resistor', id: 'R', a: 'a', b: 'b', resistance: 5 });
    expect(n).toBe(1);
    expect(c.revision).toBeGreaterThan(rev);
    expect(c.nodeNames).toEqual(['a', 'b']);
  });

  it('rejects a duplicate id on add', () => {
    const c = build([{ kind: 'resistor', id: 'R', a: 'a', b: 'gnd', resistance: 1 }]);
    expect(() =>
      circuitAddElement(c, { kind: 'resistor', id: 'R', a: 'a', b: 'gnd', resistance: 2 }),
    ).toThrow('duplicate id');
  });

  it('resolves references by index and by id, and reports bad ones', () => {
    const c = build([{ kind: 'resistor', id: 'R7', a: 'a', b: 'gnd', resistance: 1 }]);
    expect(circuitIndexOf(c, 0)).toBe(0);
    expect(circuitIndexOf(c, 'R7')).toBe(0);
    expect(() => circuitIndexOf(c, 3)).toThrow('no element at index 3');
    expect(() => circuitIndexOf(c, 'nope')).toThrow('no element with id "nope"');
  });

  it('sets the primary value of each kind through one setter, and re-validates', () => {
    const c = build([
      { kind: 'resistor', id: 'R', a: 'a', b: 'gnd', resistance: 1 },
      { kind: 'capacitor', id: 'C', a: 'a', b: 'gnd', capacitance: 1 },
    ]);
    circuitSetValue(c, 'R', 47);
    expect((circuitElement(c, 'R') as { resistance: number }).resistance).toBe(47);
    circuitSetValue(c, 'C', 2e-6);
    expect((circuitElement(c, 'C') as { capacitance: number }).capacitance).toBe(2e-6);
    expect(() => circuitSetValue(c, 'R', -1)).toThrow('strictly positive');
  });

  it('refuses to set a switch state on a non-switch instead of no-opping', () => {
    const c = build([{ kind: 'resistor', id: 'R', a: 'a', b: 'gnd', resistance: 1 }]);
    expect(() => circuitSetSwitch(c, 'R', true)).toThrow('is a resistor, not a switch');
  });
});

describe('sourceAt', () => {
  it('passes constants through and evaluates functions at t', () => {
    expect(sourceAt(4, 99)).toBe(4);
    expect(sourceAt((t) => 2 * t, 3)).toBe(6);
  });
});

// ---------------------------------------------------------------------------
// DC: known series / parallel / divider circuits
// ---------------------------------------------------------------------------

describe('DC — Ohm’s law and the sign conventions', () => {
  const c = build([
    { kind: 'vsource', id: 'V', a: 'n', b: 'gnd', voltage: 10 },
    { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 5 },
  ]);
  const s = solveDC(c);

  it('solves v = 10, i = V/R', () => {
    expect(s.voltages.n).toBeCloseTo(10, 12);
    expect(s.voltages.gnd).toBe(0);
    expect(s.byId.R.current).toBeCloseTo(2, 12);
    expect(s.byId.R.voltage).toBeCloseTo(10, 12);
  });

  it('reports the source current as negative — it delivers rather than absorbs', () => {
    expect(s.byId.V.current).toBeCloseTo(-2, 12);
    expect(s.byId.V.power).toBeCloseTo(-20, 10);
    expect(s.byId.R.power).toBeCloseTo(20, 10);
  });

  it('balances power and current', () => {
    expectConsistent(c, s);
  });

  it('needs one unknown per node plus one per voltage source', () => {
    expect(s.diagnostics.nodes).toBe(1);
    expect(s.diagnostics.extraUnknowns).toBe(1);
    expect(s.diagnostics.unknowns).toBe(2);
    expect(s.diagnostics.singular).toBe(false);
    expect(s.diagnostics.gminApplied).toBe(false);
  });
});

describe('DC — voltage divider', () => {
  it('splits 12 V across 1 k and 2 k as 4 V and 8 V', () => {
    const c = build([
      { kind: 'vsource', id: 'V', a: 'in', b: 'gnd', voltage: 12 },
      { kind: 'resistor', id: 'R1', a: 'in', b: 'mid', resistance: 1000 },
      { kind: 'resistor', id: 'R2', a: 'mid', b: 'gnd', resistance: 2000 },
    ]);
    const s = solveDC(c);
    expect(s.voltages.mid).toBeCloseTo(8, 10);
    expect(s.byId.R1.voltage).toBeCloseTo(4, 10);
    expect(s.byId.R2.voltage).toBeCloseTo(8, 10);
    expect(s.byId.R1.current).toBeCloseTo(4e-3, 12);
    expect(s.byId.R2.current).toBeCloseTo(4e-3, 12);
    expectConsistent(c, s);
  });

  it('divides in proportion to resistance for three in series', () => {
    const c = build([
      { kind: 'vsource', a: 'a', b: 'gnd', voltage: 6 },
      { kind: 'resistor', id: 'R1', a: 'a', b: 'b', resistance: 1 },
      { kind: 'resistor', id: 'R2', a: 'b', b: 'c', resistance: 2 },
      { kind: 'resistor', id: 'R3', a: 'c', b: 'gnd', resistance: 3 },
    ]);
    const s = solveDC(c);
    // 6 V over 6 Ω is 1 A, so each resistor drops its own resistance in volts.
    expect(s.byId.R1.current).toBeCloseTo(1, 12);
    expect(s.byId.R1.voltage).toBeCloseTo(1, 12);
    expect(s.byId.R2.voltage).toBeCloseTo(2, 12);
    expect(s.byId.R3.voltage).toBeCloseTo(3, 12);
    expect(s.voltages.b).toBeCloseTo(5, 10);
    expect(s.voltages.c).toBeCloseTo(3, 10);
  });
});

describe('DC — parallel resistors', () => {
  it('draws V/R_parallel in total and splits by conductance', () => {
    const c = build([
      { kind: 'vsource', id: 'V', a: 'n', b: 'gnd', voltage: 12 },
      { kind: 'resistor', id: 'R1', a: 'n', b: 'gnd', resistance: 4 },
      { kind: 'resistor', id: 'R2', a: 'n', b: 'gnd', resistance: 12 },
    ]);
    const s = solveDC(c);
    // 4 ∥ 12 = 3 Ω, so 4 A total, split 3 A and 1 A.
    expect(s.byId.R1.current).toBeCloseTo(3, 12);
    expect(s.byId.R2.current).toBeCloseTo(1, 12);
    expect(s.byId.V.current).toBeCloseTo(-4, 12);
    expectConsistent(c, s);
  });
});

describe('DC — current sources', () => {
  it('drives v = I·R through a single resistor, with the source oriented into the node', () => {
    const c = build([
      { kind: 'isource', id: 'I', a: 'gnd', b: 'n', current: 2 },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 5 },
    ]);
    const s = solveDC(c);
    expect(s.voltages.n).toBeCloseTo(10, 10);
    expect(s.byId.R.current).toBeCloseTo(2, 12);
    expect(s.byId.I.current).toBe(2);
    expectConsistent(c, s);
  });

  it('splits between parallel resistors by conductance', () => {
    const c = build([
      { kind: 'isource', a: 'gnd', b: 'n', current: 1 },
      { kind: 'resistor', id: 'R1', a: 'n', b: 'gnd', resistance: 10 },
      { kind: 'resistor', id: 'R2', a: 'n', b: 'gnd', resistance: 40 },
    ]);
    const s = solveDC(c);
    // 10 ∥ 40 = 8 Ω, so v = 8 V and the currents are 0.8 A and 0.2 A.
    expect(s.voltages.n).toBeCloseTo(8, 10);
    expect(s.byId.R1.current).toBeCloseTo(0.8, 12);
    expect(s.byId.R2.current).toBeCloseTo(0.2, 12);
  });
});

describe('DC — resistive ladder', () => {
  it('matches the hand-solved two-rung ladder', () => {
    const c = build([
      { kind: 'vsource', a: 'n1', b: 'gnd', voltage: 1 },
      { kind: 'resistor', a: 'n1', b: 'n2', resistance: 1 },
      { kind: 'resistor', a: 'n2', b: 'gnd', resistance: 1 },
      { kind: 'resistor', a: 'n2', b: 'n3', resistance: 1 },
      { kind: 'resistor', a: 'n3', b: 'gnd', resistance: 1 },
    ]);
    const s = solveDC(c);
    // 3v2 − v3 = 1 and 2v3 = v2  →  v2 = 2/5, v3 = 1/5.
    expect(s.voltages.n2).toBeCloseTo(0.4, 12);
    expect(s.voltages.n3).toBeCloseTo(0.2, 12);
    expectConsistent(c, s);
  });
});

describe('DC — Wheatstone bridge', () => {
  const bridge = (r4: number) =>
    build([
      { kind: 'vsource', a: 'top', b: 'gnd', voltage: 10 },
      { kind: 'resistor', a: 'top', b: 'l', resistance: 100 },
      { kind: 'resistor', a: 'l', b: 'gnd', resistance: 200 },
      { kind: 'resistor', a: 'top', b: 'r', resistance: 300 },
      { kind: 'resistor', a: 'r', b: 'gnd', resistance: r4 },
      { kind: 'resistor', id: 'Rg', a: 'l', b: 'r', resistance: 50 },
    ]);

  it('carries no galvanometer current when balanced', () => {
    // R1/R2 = R3/R4 ⇒ 100/200 = 300/600.
    const c = bridge(600);
    const s = solveDC(c);
    expect(Math.abs(s.byId.Rg.current)).toBeLessThan(1e-15);
    expect(s.voltages.l).toBeCloseTo(s.voltages.r, 12);
    expectConsistent(c, s);
  });

  it('carries current in the expected direction when unbalanced', () => {
    const c = bridge(300);
    const s = solveDC(c);
    // The right leg is now a 50/50 divider (5 V) while the left is still 2/3 (6.67 V),
    // so current flows left to right through the bridge.
    expect(s.byId.Rg.current).toBeGreaterThan(0);
    expectConsistent(c, s);
  });
});

describe('DC — superposition', () => {
  it('sums the single-source responses, because every element here is linear', () => {
    const elements = (v: number, i: number): CircuitElement[] => [
      { kind: 'vsource', a: 'a', b: 'gnd', voltage: v },
      { kind: 'resistor', a: 'a', b: 'b', resistance: 100 },
      { kind: 'resistor', id: 'Rb', a: 'b', b: 'gnd', resistance: 220 },
      { kind: 'isource', a: 'gnd', b: 'b', current: i },
    ];
    const both = solveDC(build(elements(5, 0.01)));
    const onlyV = solveDC(build(elements(5, 0)));
    const onlyI = solveDC(build(elements(0, 0.01)));
    expect(both.voltages.b).toBeCloseTo(onlyV.voltages.b + onlyI.voltages.b, 12);
    expect(both.byId.Rb.current).toBeCloseTo(onlyV.byId.Rb.current + onlyI.byId.Rb.current, 12);
  });
});

describe('DC — Thévenin equivalent', () => {
  it('recovers R_th = V_oc / I_sc for a loaded divider', () => {
    const network = (extra: CircuitElement[]): CircuitElement[] => [
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 9 },
      { kind: 'resistor', a: 'in', b: 'out', resistance: 300 },
      { kind: 'resistor', a: 'out', b: 'gnd', resistance: 600 },
      ...extra,
    ];
    // Open circuit: a 300/600 divider of 9 V.
    const oc = solveDC(build(network([])));
    const vOc = oc.voltages.out;
    expect(vOc).toBeCloseTo(6, 10);

    // Short circuit: a 0 V source is the sanctioned zero-ohm element. Current runs
    // out → gnd through it, which is a→b, so the reported current is positive.
    const sc = solveDC(
      build(network([{ kind: 'vsource', id: 'short', a: 'out', b: 'gnd', voltage: 0 }])),
    );
    const iSc = sc.byId.short.current;
    expect(iSc).toBeCloseTo(0.03, 12);

    // 300 ∥ 600 = 200 Ω.
    expect(vOc / iSc).toBeCloseTo(200, 8);
  });
});

describe('DC — switches', () => {
  it('conducts when closed and blocks when open, without changing the matrix size', () => {
    const c = build([
      { kind: 'vsource', id: 'V', a: 'n', b: 'gnd', voltage: 10 },
      { kind: 'switch', id: 'S', a: 'n', b: 'load', closed: true },
      { kind: 'resistor', id: 'R', a: 'load', b: 'gnd', resistance: 1000 },
    ]);
    const closed = solveDC(c);
    // The default closed contact is 1 mΩ, not zero, and the current shows it.
    expect(closed.byId.R.current).toBeCloseTo(10 / (1000 + DEFAULT_CLOSED_RESISTANCE), 12);
    expect(closed.byId.R.current).toBeLessThan(0.01);
    const unknowns = closed.diagnostics.unknowns;

    circuitSetSwitch(c, 'S', false);
    const open = solveDC(c);
    expect(open.diagnostics.unknowns).toBe(unknowns);
    // 1 GΩ in series with 1 kΩ leaks ~10 nA, i.e. six orders below the closed current.
    expect(Math.abs(open.byId.R.current)).toBeLessThan(1e-7);
    expect(open.byId.R.current).toBeGreaterThan(0);
    expectConsistent(c, open);
  });

  it('honours explicit contact resistances', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 1 },
      { kind: 'switch', id: 'S', a: 'n', b: 'gnd', closed: true, closedResistance: 2 },
    ]);
    expect(solveDC(c).byId.S.current).toBeCloseTo(0.5, 12);
  });

  it('defaults an open switch to the documented 1 GΩ', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 1 },
      { kind: 'switch', id: 'S', a: 'n', b: 'gnd', closed: false },
    ]);
    expect(solveDC(c).byId.S.current).toBeCloseTo(1 / DEFAULT_OPEN_RESISTANCE, 15);
  });
});

describe('DC — reactive elements at steady state', () => {
  it('treats a capacitor as open: no current, full source voltage across it', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 10 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'c', resistance: 100 },
      { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: 1e-6 },
    ]);
    const s = solveDC(c);
    expect(s.byId.C.current).toBe(0);
    expect(s.byId.R.current).toBeCloseTo(0, 12);
    expect(s.byId.C.voltage).toBeCloseTo(10, 10);
  });

  it('treats an inductor as a short, and solves its current exactly', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 10 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'l', resistance: 100 },
      { kind: 'inductor', id: 'L', a: 'l', b: 'gnd', inductance: 0.5 },
    ]);
    const s = solveDC(c);
    expect(s.byId.L.voltage).toBeCloseTo(0, 12);
    expect(s.byId.L.current).toBeCloseTo(0.1, 12);
    expect(s.byId.R.current).toBeCloseTo(0.1, 12);
    expectConsistent(c, s);
  });
});

describe('DC — controlled sources', () => {
  it('inverts and scales through a VCCS: v_out = −gm·R·v_in', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 1 },
      {
        kind: 'vccs',
        id: 'G',
        a: 'out',
        b: 'gnd',
        ctrlPlus: 'in',
        ctrlMinus: 'gnd',
        transconductance: 0.1,
      },
      { kind: 'resistor', id: 'RL', a: 'out', b: 'gnd', resistance: 100 },
    ]);
    const s = solveDC(c);
    expect(s.voltages.out).toBeCloseTo(-10, 10);
    expect(s.byId.G.current).toBeCloseTo(0.1, 12);
    expectConsistent(c, s);
  });

  it('matches the exact finite-gain result for an inverting op-amp', () => {
    const A = 1e6;
    const c = build([
      { kind: 'vsource', a: 'src', b: 'gnd', voltage: 1 },
      { kind: 'resistor', a: 'src', b: 'inv', resistance: 1e3 },
      { kind: 'resistor', a: 'inv', b: 'out', resistance: 1e4 },
      // Op-amp: output driven to gain × (v+ − v−), with v+ grounded.
      { kind: 'vcvs', id: 'OA', a: 'out', b: 'gnd', ctrlPlus: 'gnd', ctrlMinus: 'inv', gain: A },
    ]);
    const s = solveDC(c);
    // 11·v_inv − v_out = 10 with v_out = −A·v_inv ⇒ v_out = −10A/(11+A).
    const exact = (-10 * A) / (11 + A);
    expect(relerr(s.voltages.out, exact)).toBeLessThan(1e-9);
    expect(s.voltages.out).toBeCloseTo(-10, 3);
    // The virtual ground is not exactly ground, and by exactly the amount theory says.
    expect(relerr(s.voltages.inv, 10 / (11 + A))).toBeLessThan(1e-8);
    expectConsistent(c, s);
  });

  it('handles a unity-gain buffer, whose output is also its own control node', () => {
    const A = 1e6;
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 2 },
      { kind: 'vcvs', id: 'OA', a: 'out', b: 'gnd', ctrlPlus: 'in', ctrlMinus: 'out', gain: A },
      { kind: 'resistor', id: 'RL', a: 'out', b: 'gnd', resistance: 1000 },
    ]);
    const s = solveDC(c);
    // v_out = A(v_in − v_out) ⇒ v_out = A·v_in/(1+A). Only correct if the control
    // stamp accumulates into a row that the terminal stamp already touched.
    expect(relerr(s.voltages.out, (A * 2) / (1 + A))).toBeLessThan(1e-10);
    expect(s.byId.RL.current).toBeCloseTo(2e-3, 8);
    expectConsistent(c, s);
  });

  it('drives a load through the op-amp output without disturbing the gain', () => {
    const A = 1e7;
    const make = (rl: number) =>
      build([
        { kind: 'vsource', a: 'src', b: 'gnd', voltage: 0.5 },
        { kind: 'resistor', a: 'src', b: 'inv', resistance: 1e3 },
        { kind: 'resistor', a: 'inv', b: 'out', resistance: 2e3 },
        { kind: 'vcvs', a: 'out', b: 'gnd', ctrlPlus: 'gnd', ctrlMinus: 'inv', gain: A },
        { kind: 'resistor', id: 'RL', a: 'out', b: 'gnd', resistance: rl },
      ]);
    const light = solveDC(make(1e6));
    const heavy = solveDC(make(50));
    // An ideal output impedance means the load cannot move the output.
    expect(relerr(heavy.voltages.out, light.voltages.out)).toBeLessThan(1e-6);
    expect(heavy.voltages.out).toBeCloseTo(-1, 4);
  });
});

// ---------------------------------------------------------------------------
// Singular circuits
// ---------------------------------------------------------------------------

describe('DC — ill-posed circuits', () => {
  it('rescues a floating sub-circuit with gmin and reports that it did', () => {
    const c = build([
      { kind: 'isource', a: 'a', b: 'b', current: 1 },
      { kind: 'resistor', id: 'R', a: 'a', b: 'b', resistance: 1000 },
    ]);
    const s = solveDC(c);
    expect(s.diagnostics.gminApplied).toBe(true);
    expect(s.diagnostics.singular).toBe(false);
    expect(solutionIsFinite(s)).toBe(true);
    // The loop is real even though its potential relative to ground is not: 1 A
    // returns through 1 kΩ, so b sits 1000 V above a.
    expect(s.voltages.b - s.voltages.a).toBeCloseTo(1000, 6);
    // gmin splits the common mode about ground, but only weakly — it is pinned by a
    // picosiemens against a millisiemens loop, so the common mode carries ~g/gmin
    // times the round-off of the differential mode. Small *relative to the answer*
    // is the only claim worth making here; demanding an absolute zero would be
    // demanding that a deliberately near-singular matrix behave like a well-posed one.
    const common = Math.abs(s.voltages.a + s.voltages.b);
    expect(common).toBeLessThan(Math.abs(s.voltages.b - s.voltages.a) * 1e-6);
  });

  it('reports NaN rather than a wrong answer when gmin is disabled', () => {
    const c = build(
      [
        { kind: 'isource', a: 'a', b: 'b', current: 1 },
        { kind: 'resistor', a: 'a', b: 'b', resistance: 1000 },
      ],
      0,
    );
    const s = solveDC(c);
    expect(s.diagnostics.singular).toBe(true);
    expect(s.diagnostics.gminApplied).toBe(false);
    expect(solutionIsFinite(s)).toBe(false);
    expect(s.voltages.a).toBeNaN();
  });

  it('stays singular for contradictory parallel voltage sources, which gmin cannot fix', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 5 },
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 3 },
    ]);
    const s = solveDC(c);
    expect(s.diagnostics.singular).toBe(true);
    expect(s.diagnostics.gminApplied).toBe(true);
  });

  it('solves a circuit with no non-ground nodes at all', () => {
    const c = build([{ kind: 'resistor', a: 'gnd', b: '0', resistance: 1 }]);
    const s = solveDC(c);
    expect(s.diagnostics.unknowns).toBe(0);
    expect(s.diagnostics.singular).toBe(false);
    expect(s.elements[0].voltage).toBe(0);
    expect(s.elements[0].current).toBe(0);
  });

  it('keeps the residual at round-off on a badly scaled circuit', () => {
    // Megaohms beside milliohms — the case `refineSolution` was written for.
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 1 },
      { kind: 'resistor', id: 'Rbig', a: 'in', b: 'mid', resistance: 4e6 },
      { kind: 'resistor', id: 'Rsmall', a: 'mid', b: 'gnd', resistance: 4e-3 },
    ]);
    const s = solveDC(c);
    expect(s.diagnostics.residual).toBeLessThan(1e-18);
    expect(relerr(s.byId.Rbig.current, 1 / (4e6 + 4e-3))).toBeLessThan(1e-12);
    expectConsistent(c, s);
  });
});

// ---------------------------------------------------------------------------
// Initial conditions
// ---------------------------------------------------------------------------

describe('initial conditions', () => {
  it('holds a capacitor at its stated voltage and solves the current the circuit forces', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'c', resistance: 1000 },
      { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: 1e-6, initialVoltage: 0 },
    ]);
    const v0 = new Float64Array([0, 0, 0]);
    const i0 = new Float64Array(3);
    const s = solveWithInitialConditions(c, v0, i0);
    expect(s.byId.C.voltage).toBeCloseTo(0, 12);
    // A capacitor at 0 V is a short, so the full 5 V is across the resistor.
    expect(s.byId.C.current).toBeCloseTo(5e-3, 12);
    expectConsistent(c, s);
  });

  it('holds an inductor at its stated current and solves the voltage across it', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'l', resistance: 100 },
      { kind: 'inductor', id: 'L', a: 'l', b: 'gnd', inductance: 1 },
    ]);
    const s = solveWithInitialConditions(c, new Float64Array(3), new Float64Array([0, 0, 0]));
    expect(s.byId.L.current).toBe(0);
    // No current means no drop across R, so the whole source appears across L.
    expect(s.byId.L.voltage).toBeCloseTo(5, 10);
  });

  it('starts a DC-initialised run with zero capacitor current and zero inductor voltage', () => {
    // A true DC operating point already satisfies the complementary conditions, so
    // the initial-condition re-solve must reproduce them rather than perturb them.
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 12 },
      { kind: 'resistor', a: 'in', b: 'm', resistance: 470 },
      { kind: 'capacitor', id: 'C', a: 'm', b: 'gnd', capacitance: 2.2e-6 },
      { kind: 'resistor', a: 'm', b: 'l', resistance: 220 },
      { kind: 'inductor', id: 'L', a: 'l', b: 'gnd', inductance: 0.01 },
    ]);
    const st = makeTransient(c);
    expect(Math.abs(st.solution.byId.C.current)).toBeLessThan(1e-12);
    expect(Math.abs(st.solution.byId.L.voltage)).toBeLessThan(1e-12);
    // 470 + 220 with the capacitor open: 12 V over 690 Ω.
    expect(st.solution.byId.L.current).toBeCloseTo(12 / 690, 10);
  });

  it('skips the operating point when told to, leaving everything at rest', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 12 },
      { kind: 'resistor', a: 'in', b: 'm', resistance: 470 },
      { kind: 'capacitor', id: 'C', a: 'm', b: 'gnd', capacitance: 2.2e-6 },
    ]);
    const st = makeTransient(c, { startFromDC: false });
    expect(st.solution.byId.C.voltage).toBeCloseTo(0, 12);
  });

  it('rejects a non-finite start time', () => {
    const c = build([{ kind: 'resistor', a: 'a', b: 'gnd', resistance: 1 }]);
    expect(() => makeTransient(c, { t0: NaN })).toThrow('finite');
  });
});

// ---------------------------------------------------------------------------
// Transient: RC and RL against the closed form
// ---------------------------------------------------------------------------

const R_RC = 1000;
const C_RC = 1e-6;
const V_RC = 5;
const TAU_RC = rcTimeConstant(R_RC, C_RC);

function rcCircuit() {
  return build([
    { kind: 'vsource', id: 'V', a: 'in', b: 'gnd', voltage: V_RC },
    { kind: 'resistor', id: 'R', a: 'in', b: 'c', resistance: R_RC },
    { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: C_RC, initialVoltage: 0 },
  ]);
}

describe('transient — RC step response', () => {
  it('tracks 5(1 − e^{−t/τ}) with trapezoidal integration', () => {
    const c = rcCircuit();
    const st = makeTransient(c, { method: 'trapezoidal' });
    const solver = new CircuitSolver();
    const dt = TAU_RC / 100;

    expect(st.solution.byId.C.voltage).toBeCloseTo(0, 12);
    let worst = 0;
    for (let n = 1; n <= 300; n++) {
      const s = solver.step(st, dt);
      const exact = V_RC * (1 - Math.exp(-s.t / TAU_RC));
      worst = Math.max(worst, Math.abs(s.byId.C.voltage - exact));
    }
    // Second order at h = τ/100 leaves ~1e-5 V on a 5 V swing.
    expect(worst).toBeLessThan(1e-4);
    // After 3τ the capacitor is at 95 % of the supply.
    expect(st.solution.byId.C.voltage).toBeCloseTo(V_RC * (1 - Math.exp(-3)), 4);
  });

  it('starts with the resistor carrying the full initial current', () => {
    const st = makeTransient(rcCircuit());
    expect(st.solution.byId.R.current).toBeCloseTo(V_RC / R_RC, 12);
    expect(st.solution.byId.C.current).toBeCloseTo(V_RC / R_RC, 12);
  });

  it('beats backward Euler by orders of magnitude at the same step size', () => {
    const dt = TAU_RC / 100;
    const errorOf = (method: 'trapezoidal' | 'backward-euler'): number => {
      const st = makeTransient(rcCircuit(), { method });
      const solver = new CircuitSolver();
      const s = solver.integrate(st, dt, 100);
      const exact = V_RC * (1 - Math.exp(-s.t / TAU_RC));
      return Math.abs(s.byId.C.voltage - exact);
    };
    const tr = errorOf('trapezoidal');
    const be = errorOf('backward-euler');
    expect(be).toBeGreaterThan(tr * 50);
    // Both are still stable and heading the right way — this is an accuracy gap,
    // not a stability one.
    expect(be).toBeLessThan(0.05);
  });

  it('halves the error four times over when the step is halved — second order', () => {
    const errorAt = (steps: number): number => {
      const st = makeTransient(rcCircuit(), { method: 'trapezoidal' });
      const s = new CircuitSolver().integrate(st, TAU_RC / steps, steps);
      return Math.abs(s.byId.C.voltage - V_RC * (1 - Math.exp(-1)));
    };
    const coarse = errorAt(40);
    const fine = errorAt(80);
    expect(coarse / fine).toBeGreaterThan(3.5);
    expect(coarse / fine).toBeLessThan(4.5);
  });

  it('discharges from an initial voltage as 5·e^{−t/τ}', () => {
    const c = build([
      { kind: 'resistor', id: 'R', a: 'c', b: 'gnd', resistance: R_RC },
      { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: C_RC, initialVoltage: V_RC },
    ]);
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    const dt = TAU_RC / 200;
    for (let n = 0; n < 400; n++) solver.step(st, dt);
    expect(st.solution.byId.C.voltage).toBeCloseTo(V_RC * Math.exp(-2), 5);
    // Discharging means the capacitor delivers power.
    expect(st.solution.byId.C.power).toBeLessThan(0);
    expect(st.solution.byId.R.power).toBeGreaterThan(0);
  });

  it('remains A-stable at a step far larger than the time constant', () => {
    const st = makeTransient(rcCircuit(), { method: 'backward-euler' });
    const s = new CircuitSolver().integrate(st, TAU_RC * 50, 20);
    // Inaccurate transiently, but it converges to the right steady state instead of
    // oscillating or diverging — which is the whole reason backward Euler is kept.
    expect(s.byId.C.voltage).toBeCloseTo(V_RC, 6);
    expect(solutionIsFinite(s)).toBe(true);
  });
});

describe('transient — RL step response', () => {
  it('tracks (V/R)(1 − e^{−t/τ}) and settles at the DC current', () => {
    const R = 100;
    const L = 0.05;
    const tau = rlTimeConstant(R, L);
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 10 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'l', resistance: R },
      { kind: 'inductor', id: 'L', a: 'l', b: 'gnd', inductance: L, initialCurrent: 0 },
    ]);
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    const dt = tau / 100;

    // At t = 0 the inductor blocks: no current, full source voltage across it.
    expect(st.solution.byId.L.current).toBe(0);
    expect(st.solution.byId.L.voltage).toBeCloseTo(10, 10);

    let worst = 0;
    const steps = 2000; // 20 time constants, so e^{−20} ≈ 2e-9 is genuinely settled
    for (let n = 1; n <= steps; n++) {
      const s = solver.step(st, dt);
      const exact = (10 / R) * (1 - Math.exp(-s.t / tau));
      worst = Math.max(worst, Math.abs(s.byId.L.current - exact));
    }
    expect(worst).toBeLessThan(1e-6);
    expect(st.solution.byId.L.current).toBeCloseTo(0.1, 8);
    expect(st.solution.byId.L.voltage).toBeCloseTo(0, 6);
  });
});

// ---------------------------------------------------------------------------
// Exact companion-model identities
// ---------------------------------------------------------------------------

describe('transient — companion model identities', () => {
  /**
   * The trapezoidal companion says `(h/2)(i⁺ + i) = C(v⁺ − v)` at every step, so
   * summing it telescopes: the trapezoidal quadrature of the capacitor current over
   * a whole run must equal `C·Δv` to round-off.
   *
   * This is the companion equation restated, which is exactly what makes it useful —
   * it fails the moment the history bookkeeping is off by one step, or the reported
   * current is not the current the matrix actually solved for. Neither shows up in a
   * comparison against `5(1 − e^{−t/τ})`, which tolerates small errors by design.
   */
  it('conserves charge exactly under trapezoidal integration', () => {
    const c = rcCircuit();
    const st = makeTransient(c, { method: 'trapezoidal' });
    const solver = new CircuitSolver();
    const dt = TAU_RC / 37;
    const capIdx = circuitIndexOf(c, 'C');

    const v0 = st.solution.elements[capIdx].voltage;
    let iPrev = st.solution.elements[capIdx].current;
    let quadrature = 0;
    for (let n = 0; n < 250; n++) {
      const s = solver.step(st, dt);
      const i = s.elements[capIdx].current;
      quadrature += (dt / 2) * (i + iPrev);
      iPrev = i;
    }
    const dq = C_RC * (st.solution.elements[capIdx].voltage - v0);
    expect(relerr(quadrature, dq)).toBeLessThan(1e-11);
  });

  it('conserves charge exactly under backward Euler too, with its own quadrature', () => {
    const c = rcCircuit();
    const st = makeTransient(c, { method: 'backward-euler' });
    const solver = new CircuitSolver();
    const dt = TAU_RC / 23;
    const capIdx = circuitIndexOf(c, 'C');

    const v0 = st.solution.elements[capIdx].voltage;
    let quadrature = 0;
    for (let n = 0; n < 200; n++) {
      const s = solver.step(st, dt);
      // Backward Euler integrates with the end-of-step value alone.
      quadrature += dt * s.elements[capIdx].current;
    }
    const dq = C_RC * (st.solution.elements[capIdx].voltage - v0);
    expect(relerr(quadrature, dq)).toBeLessThan(1e-11);
  });

  it('conserves flux linkage exactly for an inductor', () => {
    const L = 0.02;
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 3 },
      { kind: 'resistor', a: 'in', b: 'l', resistance: 47 },
      { kind: 'inductor', id: 'L', a: 'l', b: 'gnd', inductance: L, initialCurrent: 0 },
    ]);
    const st = makeTransient(c, { method: 'trapezoidal' });
    const solver = new CircuitSolver();
    const dt = rlTimeConstant(47, L) / 31;
    const li = circuitIndexOf(c, 'L');

    const i0 = st.solution.elements[li].current;
    let vPrev = st.solution.elements[li].voltage;
    let quadrature = 0;
    for (let n = 0; n < 200; n++) {
      const s = solver.step(st, dt);
      const v = s.elements[li].voltage;
      quadrature += (dt / 2) * (v + vPrev);
      vPrev = v;
    }
    const dPhi = L * (st.solution.elements[li].current - i0);
    expect(relerr(quadrature, dPhi)).toBeLessThan(1e-11);
  });

  it('keeps KCL and power balance on every transient step', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: (t) => 4 * Math.sin(2000 * t) },
      { kind: 'resistor', a: 'in', b: 'm', resistance: 220 },
      { kind: 'capacitor', a: 'm', b: 'gnd', capacitance: 4.7e-7 },
      { kind: 'inductor', a: 'm', b: 'out', inductance: 1e-3 },
      { kind: 'resistor', a: 'out', b: 'gnd', resistance: 680 },
    ]);
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    for (let n = 0; n < 120; n++) {
      const s = solver.step(st, 5e-6);
      expectConsistent(c, s);
    }
  });
});

// ---------------------------------------------------------------------------
// LC: the integrator choice made visible
// ---------------------------------------------------------------------------

describe('transient — LC tank', () => {
  const L = 1;
  const C = 1;
  const omega = resonantAngularFrequency(L, C);
  const dt = (2 * Math.PI) / 1000;
  const steps = 10000; // exactly ten periods

  const tank = () =>
    build([
      { kind: 'capacitor', id: 'C', a: 'n', b: 'gnd', capacitance: C, initialVoltage: 1 },
      { kind: 'inductor', id: 'L', a: 'n', b: 'gnd', inductance: L, initialCurrent: 0 },
    ]);

  it('starts at the stated charge with nothing yet flowing', () => {
    const st = makeTransient(tank());
    expect(omega).toBeCloseTo(1, 12);
    expect(st.solution.byId.C.voltage).toBeCloseTo(1, 12);
    expect(st.solution.byId.L.current).toBe(0);
    // v_L = L·di/dt, so the full capacitor voltage appears across the inductor.
    expect(st.solution.byId.L.voltage).toBeCloseTo(1, 12);
    expect(storedEnergy(tank(), st.solution)).toBeCloseTo(0.5, 12);
  });

  it('conserves energy to round-off under trapezoidal integration', () => {
    const c = tank();
    const st = makeTransient(c, { method: 'trapezoidal' });
    const solver = new CircuitSolver();
    let lo = Infinity;
    let hi = -Infinity;
    for (let n = 0; n < steps; n++) {
      const s = solver.step(st, dt);
      const e = storedEnergy(c, s);
      lo = Math.min(lo, e);
      hi = Math.max(hi, e);
    }
    // |amplification| is exactly 1 for the Cayley transform, so the only drift is
    // accumulated round-off over ten thousand steps.
    expect(relerr(hi, 0.5)).toBeLessThan(1e-9);
    expect(relerr(lo, 0.5)).toBeLessThan(1e-9);
  });

  it('oscillates at 1/√(LC), returning to its start after ten periods', () => {
    const c = tank();
    const st = makeTransient(c, { method: 'trapezoidal' });
    new CircuitSolver().integrate(st, dt, steps);
    // Trapezoidal's phase per step is 2·atan(ωh/2), a hair short of ωh, so after
    // 10⁴ steps the solution lags by ~2e-4 rad and no more.
    expect(st.solution.byId.C.voltage).toBeCloseTo(1, 6);
    expect(Math.abs(st.solution.byId.L.current)).toBeLessThan(1e-3);
  });

  it('splits energy evenly between the two elements after an eighth of a period', () => {
    const c = tank();
    const st = makeTransient(c, { method: 'trapezoidal' });
    // 125 steps of 2π/1000 is exactly π/4: v_C = cos(π/4), i_L = sin(π/4), so
    // ½Cv² = ½Li². They are not bit-identical, because the trapezoidal phase lag of
    // ~2e-8 rad per step has accumulated to ~2.6e-6 rad by here and the two energies
    // sit on opposite slopes of it — which is the size the discrepancy should be.
    new CircuitSolver().integrate(st, dt, 125);
    const ec = capacitiveEnergy(c, st.solution);
    const el = inductiveEnergy(c, st.solution);
    expect(relerr(ec, el)).toBeLessThan(1e-4);
    expect(ec).toBeCloseTo(0.25, 5);
    expect(st.solution.byId.C.voltage).toBeCloseTo(Math.cos(Math.PI / 4), 5);
    expect(st.solution.byId.L.current).toBeCloseTo(Math.sin(Math.PI / 4), 5);
  });

  it('is visibly damped by backward Euler, which is why it is not the default', () => {
    const c = tank();
    const st = makeTransient(c, { method: 'backward-euler' });
    new CircuitSolver().integrate(st, dt, steps);
    const e = storedEnergy(c, st.solution);
    // Per-step modulus 1/√(1 + (ωh)²) compounds to ~0.82 in amplitude over ten
    // periods, i.e. ~0.67 in energy — a lossless circuit losing a third of its energy.
    expect(e).toBeLessThan(0.4);
    expect(e).toBeGreaterThan(0.25);
  });
});

describe('transient — series RLC ringing', () => {
  const R = 10;
  const L = 1;
  const C = 1e-4;
  const w0 = resonantAngularFrequency(L, C);
  const zeta = seriesDampingRatio(R, L, C);
  const wd = w0 * Math.sqrt(1 - zeta * zeta);
  const Td = (2 * Math.PI) / wd;

  it('agrees with the analytic damping ratio and quality factor', () => {
    expect(w0).toBeCloseTo(100, 10);
    expect(zeta).toBeCloseTo(0.05, 12);
    expect(seriesQualityFactor(R, L, C)).toBeCloseTo(10, 10);
    // Q = 1/(2ζ) for a series RLC.
    expect(seriesQualityFactor(R, L, C)).toBeCloseTo(1 / (2 * zeta), 10);
  });

  it('rings at ω_d = ω₀√(1 − ζ²) and decays at R/2L', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', a: 'in', b: 'a', resistance: R },
      { kind: 'inductor', a: 'a', b: 'b', inductance: L, initialCurrent: 0 },
      { kind: 'capacitor', id: 'C', a: 'b', b: 'gnd', capacitance: C, initialVoltage: 0 },
    ]);
    const stepsPerPeriod = 1000;
    const dt = Td / stepsPerPeriod;
    const st = makeTransient(c);
    const solver = new CircuitSolver();

    const v: number[] = [st.solution.byId.C.voltage];
    const total = 5 * stepsPerPeriod;
    for (let n = 0; n < total; n++) v.push(solver.step(st, dt).byId.C.voltage);

    // v_C − 5 is a damped cosine, so its zeros are spaced exactly T_d/2 — no
    // envelope bias, unlike the spacing between successive peaks.
    const crossings: number[] = [];
    for (let n = 1; n < v.length; n++) {
      const a = v[n - 1] - 5;
      const b = v[n] - 5;
      if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) {
        crossings.push((n - 1 + a / (a - b)) * dt);
      }
    }
    expect(crossings.length).toBeGreaterThanOrEqual(9);
    const halfPeriod = (crossings[8] - crossings[0]) / 8;
    expect(relerr((2 * Math.PI) / (2 * halfPeriod), wd)).toBeLessThan(1e-4);

    // One period apart at identical phase, the overshoot shrinks by e^{−σT_d}.
    const k = Math.round(0.25 * stepsPerPeriod);
    const ratio = Math.abs(v[k + stepsPerPeriod] - 5) / Math.abs(v[k] - 5);
    expect(relerr(ratio, Math.exp((-R / (2 * L)) * Td))).toBeLessThan(2e-3);
  });

  it('settles at the supply voltage with no current left flowing', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'a', resistance: R },
      { kind: 'inductor', id: 'L', a: 'a', b: 'b', inductance: L, initialCurrent: 0 },
      { kind: 'capacitor', id: 'C', a: 'b', b: 'gnd', capacitance: C, initialVoltage: 0 },
    ]);
    const st = makeTransient(c);
    new CircuitSolver().integrate(st, Td / 200, 20000);
    expect(st.solution.byId.C.voltage).toBeCloseTo(5, 6);
    expect(Math.abs(st.solution.byId.L.current)).toBeLessThan(1e-6);
    expect(totalPower(st.solution, (e) => e.kind === 'resistor')).toBeCloseTo(0, 6);
  });
});

// ---------------------------------------------------------------------------
// Stepping mechanics
// ---------------------------------------------------------------------------

describe('CircuitSolver', () => {
  it('rejects a non-positive or non-finite dt instead of producing infinities', () => {
    const st = makeTransient(rcCircuit());
    const solver = new CircuitSolver();
    expect(() => solver.step(st, 0)).toThrow('finite and positive');
    expect(() => solver.step(st, -1e-6)).toThrow('finite and positive');
    expect(() => solver.step(st, NaN)).toThrow('finite and positive');
    expect(() => solver.step(st, Infinity)).toThrow('finite and positive');
  });

  it('rejects a non-integer step count', () => {
    const st = makeTransient(rcCircuit());
    expect(() => new CircuitSolver().integrate(st, 1e-6, 2.5)).toThrow('non-negative integer');
    expect(() => new CircuitSolver().integrate(st, 1e-6, -1)).toThrow('non-negative integer');
  });

  it('advances time by exactly dt and mirrors the last solution onto the state', () => {
    const st = makeTransient(rcCircuit(), { t0: 0.5 });
    const solver = new CircuitSolver();
    const s = solver.step(st, 1e-5);
    expect(st.t).toBeCloseTo(0.5 + 1e-5, 15);
    expect(s.t).toBeCloseTo(st.t, 15);
    expect(st.solution).toBe(s);
    expect(solver.diagnostics.unknowns).toBe(s.diagnostics.unknowns);
  });

  it('reuses the factorisation across steps without going stale', () => {
    // A cached matrix that were wrong would show up immediately as a departure from
    // the closed form, since only the first step would be right.
    const st = makeTransient(rcCircuit());
    const solver = new CircuitSolver();
    const dt = TAU_RC / 50;
    for (let n = 0; n < 150; n++) solver.step(st, dt);
    const exact = V_RC * (1 - Math.exp(-st.t / TAU_RC));
    expect(st.solution.byId.C.voltage).toBeCloseTo(exact, 4);
  });

  it('notices a mid-run element change through the revision counter', () => {
    const c = rcCircuit();
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    const dt = TAU_RC / 50;
    solver.integrate(st, dt, 10);
    const before = st.solution.byId.R.current;

    // Ten times the resistance must cut the current roughly tenfold. If the stale
    // factorisation were reused, nothing would change at all.
    circuitSetValue(c, 'R', R_RC * 10);
    solver.step(st, dt);
    expect(st.solution.byId.R.current).toBeLessThan(before / 5);
  });

  it('recovers from an explicit invalidate', () => {
    const st = makeTransient(rcCircuit());
    const solver = new CircuitSolver();
    const dt = TAU_RC / 50;
    solver.integrate(st, dt, 20);
    const before = st.solution.byId.C.voltage;
    solver.invalidate();
    solver.step(st, dt);
    expect(st.solution.byId.C.voltage).toBeGreaterThan(before);
  });

  it('refactorises when dt changes, staying accurate across the switch', () => {
    const st = makeTransient(rcCircuit());
    const solver = new CircuitSolver();
    for (let n = 0; n < 50; n++) solver.step(st, TAU_RC / 100);
    for (let n = 0; n < 50; n++) solver.step(st, TAU_RC / 40);
    const exact = V_RC * (1 - Math.exp(-st.t / TAU_RC));
    expect(Math.abs(st.solution.byId.C.voltage - exact)).toBeLessThan(1e-3);
  });

  it('rewinds to the operating point on reset', () => {
    const st = makeTransient(rcCircuit(), { t0: 0 });
    const solver = new CircuitSolver();
    solver.integrate(st, TAU_RC / 20, 60);
    expect(st.solution.byId.C.voltage).toBeGreaterThan(1);
    transientReset(st);
    expect(st.t).toBe(0);
    expect(st.solution.byId.C.voltage).toBeCloseTo(0, 12);
    // And it steps forward again from there.
    solver.step(st, TAU_RC / 20);
    expect(st.solution.byId.C.voltage).toBeGreaterThan(0);
  });

  it('integrates zero steps as a no-op', () => {
    const st = makeTransient(rcCircuit());
    const s = new CircuitSolver().integrate(st, TAU_RC / 10, 0);
    expect(st.t).toBe(0);
    expect(s).toBe(st.solution);
  });
});

describe('transient — time-varying sources', () => {
  it('evaluates the source at the end of the step being solved', () => {
    // A ramp source: after one step of 1 ms the source, and so the resistor, is at
    // its t = 1 ms value, not its t = 0 value.
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: (t) => 1000 * t },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 10 },
    ]);
    const st = makeTransient(c, { startFromDC: false });
    const s = new CircuitSolver().step(st, 1e-3);
    expect(s.voltages.n).toBeCloseTo(1, 10);
    expect(s.byId.R.current).toBeCloseTo(0.1, 10);
  });

  it('switches a load in mid-run without changing the matrix', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', a: 'in', b: 'c', resistance: R_RC },
      { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: C_RC, initialVoltage: 0 },
      { kind: 'switch', id: 'S', a: 'c', b: 'gnd', closed: false },
    ]);
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    const dt = TAU_RC / 100;
    solver.integrate(st, dt, 500);
    const charged = st.solution.byId.C.voltage;
    expect(relerr(charged, 5 * (1 - Math.exp(-5)))).toBeLessThan(1e-5);

    // Closing a 1 mΩ switch across the capacitor makes its time constant 1 ns, four
    // decades below dt. Trapezoidal integration does not resolve that decay — its
    // amplification tends to −1, so the residual alternates sign instead of settling
    // monotonically — but it stays bounded and three decades below the charge it
    // dumped, which is the property that matters for a switch closing on screen.
    circuitSetSwitch(c, 'S', true);
    solver.integrate(st, dt, 50);
    expect(Math.abs(st.solution.byId.C.voltage)).toBeLessThan(charged * 1e-2);
    expect(solutionIsFinite(st.solution)).toBe(true);

    // Backward Euler does settle monotonically, which is what it is kept for.
    const be = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 5 },
      { kind: 'resistor', a: 'in', b: 'c', resistance: R_RC },
      { kind: 'capacitor', id: 'C', a: 'c', b: 'gnd', capacitance: C_RC, initialVoltage: 5 },
      { kind: 'switch', id: 'S', a: 'c', b: 'gnd', closed: true },
    ]);
    const beState = makeTransient(be, { method: 'backward-euler', startFromDC: false });
    const beSolver = new CircuitSolver();
    let prev = Math.abs(beState.solution.byId.C.voltage);
    for (let n = 0; n < 20; n++) {
      const v = Math.abs(beSolver.step(beState, dt).byId.C.voltage);
      expect(v).toBeLessThanOrEqual(prev);
      prev = v;
    }
    // Settles onto the divider the closed switch forms with the source resistor —
    // 5 V across 1 kΩ + 1 mΩ — rather than onto zero. The switch is a small
    // resistance, not a short.
    expect(relerr(prev, (5 * DEFAULT_CLOSED_RESISTANCE) / (R_RC + DEFAULT_CLOSED_RESISTANCE)))
      .toBeLessThan(1e-9);
  });
});

// ---------------------------------------------------------------------------
// AC analysis
// ---------------------------------------------------------------------------

describe('AC — degenerate and resistive cases', () => {
  it('rejects a non-finite frequency', () => {
    const c = build([{ kind: 'resistor', a: 'a', b: 'gnd', resistance: 1 }]);
    expect(() => solveAC(c, NaN)).toThrow('finite');
  });

  it('reproduces the DC solution at ω = 0, shorting the inductor and opening the cap', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 8 },
      { kind: 'resistor', a: 'in', b: 'm', resistance: 300 },
      { kind: 'capacitor', a: 'm', b: 'gnd', capacitance: 1e-6 },
      { kind: 'inductor', a: 'm', b: 'out', inductance: 1e-3 },
      { kind: 'resistor', a: 'out', b: 'gnd', resistance: 600 },
    ]);
    const dc = solveDC(c);
    const ac = solveAC(c, 0);
    for (const name of c.nodeNames) {
      expect(ac.voltages[name].re).toBeCloseTo(dc.voltages[name], 12);
      expect(ac.voltages[name].im).toBeCloseTo(0, 15);
    }
  });

  it('matches the DC divider at any frequency when the circuit is purely resistive', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 12 },
      { kind: 'resistor', a: 'in', b: 'mid', resistance: 1000 },
      { kind: 'resistor', a: 'mid', b: 'gnd', resistance: 2000 },
    ]);
    for (const w of [0, 1, 1e5]) {
      const s = solveAC(c, w);
      expect(s.voltages.mid.re).toBeCloseTo(8, 10);
      expect(s.voltages.mid.im).toBeCloseTo(0, 12);
    }
  });

  it('honours acMagnitude and acPhase over the DC value', () => {
    const c = build([
      { kind: 'vsource', id: 'V', a: 'n', b: 'gnd', voltage: 0, acMagnitude: 2, acPhase: Math.PI / 2 },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 4 },
    ]);
    const s = solveAC(c, 1000);
    const p = acPolar(s.voltages.n);
    expect(p.magnitude).toBeCloseTo(2, 12);
    expect(p.phase).toBeCloseTo(Math.PI / 2, 12);
    expect(cAbs(s.byId.R.current)).toBeCloseTo(0.5, 12);
  });
});

describe('AC — element impedances', () => {
  it('gives a capacitor |Z| = 1/(ωC) with the current leading by 90°', () => {
    const w = 1000;
    const C = 1e-6;
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 2 },
      { kind: 'capacitor', id: 'C', a: 'n', b: 'gnd', capacitance: C },
    ]);
    const s = solveAC(c, w);
    expect(s.byId.C.impedance).toBeCloseTo(1 / (w * C), 6);
    expect(cAbs(s.byId.C.current)).toBeCloseTo(w * C * 2, 12);
    expect(cArg(s.byId.C.current) - cArg(s.byId.C.voltage)).toBeCloseTo(Math.PI / 2, 12);
  });

  it('gives an inductor |Z| = ωL with the current lagging by 90°', () => {
    const w = 1000;
    const L = 1;
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 2 },
      { kind: 'inductor', id: 'L', a: 'n', b: 'gnd', inductance: L },
    ]);
    const s = solveAC(c, w);
    expect(s.byId.L.impedance).toBeCloseTo(w * L, 6);
    expect(cArg(s.byId.L.current) - cArg(s.byId.L.voltage)).toBeCloseTo(-Math.PI / 2, 12);
  });

  it('gives a resistor a real, frequency-independent impedance', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 1 },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 47 },
    ]);
    for (const w of [10, 1e4, 1e7]) {
      const s = solveAC(c, w);
      expect(s.byId.R.impedance).toBeCloseTo(47, 8);
      expect(cArg(s.byId.R.current)).toBeCloseTo(0, 12);
    }
  });
});

describe('AC — RC low-pass', () => {
  const R = 1000;
  const C = 1e-6;
  const lowpass = build([
    { kind: 'vsource', id: 'V', a: 'in', b: 'gnd', voltage: 1 },
    { kind: 'resistor', id: 'R', a: 'in', b: 'out', resistance: R },
    { kind: 'capacitor', id: 'C', a: 'out', b: 'gnd', capacitance: C },
  ]);

  it('matches |H| = 1/√(1 + (ωRC)²) and ∠H = −atan(ωRC)', () => {
    for (const w of [10, 100, 1000, 1e4, 1e5]) {
      const s = solveAC(lowpass, w);
      const h = acTransfer(s, 'out', 'in');
      const x = w * R * C;
      expect(relerr(cAbs(h), 1 / Math.sqrt(1 + x * x))).toBeLessThan(1e-10);
      expect(cArg(h)).toBeCloseTo(-Math.atan(x), 10);
    }
  });

  it('is 3 dB down at the corner, with 45° of lag', () => {
    const s = solveAC(lowpass, 1 / (R * C));
    const h = acTransfer(s, 'out', 'in');
    expect(cAbs(h)).toBeCloseTo(Math.SQRT1_2, 10);
    expect(cArg(h)).toBeCloseTo(-Math.PI / 4, 10);
  });

  it('rolls off at 20 dB per decade well above the corner', () => {
    const a = cAbs(acTransfer(solveAC(lowpass, 1e5), 'out', 'in'));
    const b = cAbs(acTransfer(solveAC(lowpass, 1e6), 'out', 'in'));
    expect(relerr(a / b, 10)).toBeLessThan(1e-4);
  });

  it('reports an unknown node rather than returning a silent NaN transfer', () => {
    const s = solveAC(lowpass, 100);
    expect(() => acTransfer(s, 'nowhere', 'in')).toThrow('unknown node');
  });

  it('agrees with the transient solver in steady state', () => {
    // The sharpest cross-check available: two independent code paths — complex
    // phasors through the block-real LU, and trapezoidal companion models stepped
    // twelve thousand times — must land on the same amplitude.
    const w = 1000;
    const T = (2 * Math.PI) / w;
    const amp = 5;
    const c = build([
      {
        kind: 'vsource',
        a: 'in',
        b: 'gnd',
        voltage: (t) => amp * Math.sin(w * t),
        acMagnitude: amp,
      },
      { kind: 'resistor', a: 'in', b: 'out', resistance: R },
      { kind: 'capacitor', id: 'C', a: 'out', b: 'gnd', capacitance: C },
    ]);
    const perPeriod = 2000;
    const dt = T / perPeriod;
    const st = makeTransient(c);
    const solver = new CircuitSolver();
    // Four periods is 25 time constants here, so the natural response is ~1e-11.
    solver.integrate(st, dt, 4 * perPeriod);

    // Uniform sampling over whole periods makes the discrete RMS of a sinusoid
    // exactly amplitude/√2, so no peak-finding and no windowing bias.
    let sumSq = 0;
    const measured = 2 * perPeriod;
    for (let n = 0; n < measured; n++) sumSq += solver.step(st, dt).byId.C.voltage ** 2;
    const rms = Math.sqrt(sumSq / measured);

    const acAmp = cAbs(solveAC(c, w).byId.C.voltage);
    expect(acAmp).toBeCloseTo(amp * Math.SQRT1_2, 10);
    expect(relerr(rms, acAmp * Math.SQRT1_2)).toBeLessThan(1e-3);
  });
});

describe('AC — series RLC resonance', () => {
  const R = 10;
  const L = 1e-3;
  const C = 1e-6;
  const w0 = resonantAngularFrequency(L, C);
  const rlc = build([
    { kind: 'vsource', id: 'V', a: 'in', b: 'gnd', voltage: 1 },
    { kind: 'resistor', id: 'R', a: 'in', b: 'a', resistance: R },
    { kind: 'inductor', id: 'L', a: 'a', b: 'b', inductance: L },
    { kind: 'capacitor', id: 'C', a: 'b', b: 'gnd', capacitance: C },
  ]);

  it('places ω₀ at 1/√(LC)', () => {
    expect(w0).toBeCloseTo(31622.7766, 4);
    expect(w0 * w0 * L * C).toBeCloseTo(1, 12);
  });

  it('is purely resistive at ω₀: |I| = V/R, in phase, reactances cancelling exactly', () => {
    const s = solveAC(rlc, w0);
    expect(relerr(cAbs(s.byId.R.current), 1 / R)).toBeLessThan(1e-10);
    expect(cArg(s.byId.R.current)).toBeCloseTo(0, 10);
    // v_L and v_C are equal in magnitude and opposite in phase, each Q times the
    // supply — the reason a high-Q series RLC can destroy its own capacitor.
    const vl = cAbs(s.byId.L.voltage);
    const vc = cAbs(s.byId.C.voltage);
    expect(relerr(vl, vc)).toBeLessThan(1e-9);
    expect(relerr(vl, seriesQualityFactor(R, L, C))).toBeLessThan(1e-9);
    expect(Math.abs(cArg(s.byId.L.voltage) - cArg(s.byId.C.voltage))).toBeCloseTo(Math.PI, 8);
  });

  it('peaks the current at ω₀ across a decade-wide log sweep', () => {
    const omegas = acLogSpace(w0 / 10, w0 * 10, 201);
    const sweep = acSweep(rlc, omegas);
    const peak = acFindPeak(sweep, (s: ACSolution) => cAbs(s.byId.R.current));
    // The sweep is geometric and symmetric about ω₀, so the midpoint is exactly it.
    expect(peak.index).toBe(100);
    expect(relerr(peak.omega, w0)).toBeLessThan(1e-9);
    expect(relerr(peak.value, 1 / R)).toBeLessThan(1e-9);
  });

  it('falls to 1/√2 of the peak at the half-power frequencies', () => {
    // ω = ω₀(√(1 + 1/4Q²) ± 1/2Q).
    const Q = seriesQualityFactor(R, L, C);
    const mid = Math.sqrt(1 + 1 / (4 * Q * Q));
    for (const sign of [-1, 1]) {
      const w = w0 * (mid + (sign * 1) / (2 * Q));
      const i = cAbs(solveAC(rlc, w).byId.R.current);
      expect(relerr(i, Math.SQRT1_2 / R)).toBeLessThan(1e-8);
    }
  });

  it('is capacitive below resonance and inductive above it', () => {
    // Below ω₀ the capacitor dominates and the current leads; above, the inductor.
    expect(cArg(solveAC(rlc, w0 / 4).byId.R.current)).toBeGreaterThan(0);
    expect(cArg(solveAC(rlc, w0 * 4).byId.R.current)).toBeLessThan(0);
  });

  it('carries less current as R rises, with the peak frequency unmoved', () => {
    const damped = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 1 },
      { kind: 'resistor', id: 'R', a: 'in', b: 'a', resistance: 1000 },
      { kind: 'inductor', a: 'a', b: 'b', inductance: L },
      { kind: 'capacitor', a: 'b', b: 'gnd', capacitance: C },
    ]);
    const s = solveAC(damped, w0);
    // Resonance is a property of L and C alone; R only sets how sharp it is.
    expect(relerr(cAbs(s.byId.R.current), 1 / 1000)).toBeLessThan(1e-10);
    const sweep = acSweep(damped, acLogSpace(w0 / 10, w0 * 10, 201));
    expect(acFindPeak(sweep, (x) => cAbs(x.byId.R.current)).index).toBe(100);
  });
});

describe('acLogSpace and acFindPeak', () => {
  it('spaces values geometrically and hits both endpoints exactly', () => {
    const xs = acLogSpace(1, 1000, 4);
    expect(xs).toHaveLength(4);
    expect(xs[0]).toBe(1);
    expect(xs[3]).toBe(1000);
    expect(xs[1]).toBeCloseTo(10, 10);
    expect(xs[2]).toBeCloseTo(100, 10);
  });

  it('rejects non-positive bounds and degenerate counts', () => {
    expect(() => acLogSpace(0, 10, 5)).toThrow('strictly positive');
    expect(() => acLogSpace(-1, 10, 5)).toThrow('strictly positive');
    expect(() => acLogSpace(1, 10, 1)).toThrow('≥ 2');
    expect(() => acLogSpace(1, 10, 2.5)).toThrow('integer');
  });

  it('rejects an empty sweep and ignores non-finite metric values', () => {
    expect(() => acFindPeak([], () => 1)).toThrow('empty sweep');
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 1 },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 1 },
    ]);
    const sweep = acSweep(c, [1, 2, 3]);
    const peak = acFindPeak(sweep, (s) => (s.omega === 2 ? NaN : s.omega));
    expect(peak.omega).toBe(3);
  });
});

// ---------------------------------------------------------------------------
// Reference formulas and energy readouts
// ---------------------------------------------------------------------------

describe('reference formulas', () => {
  it('computes the standard time constants and RLC parameters', () => {
    expect(rcTimeConstant(1000, 1e-6)).toBeCloseTo(1e-3, 15);
    expect(rlTimeConstant(100, 0.5)).toBeCloseTo(5e-3, 15);
    expect(resonantAngularFrequency(1, 1)).toBeCloseTo(1, 15);
    expect(resonantAngularFrequency(1e-3, 1e-6)).toBeCloseTo(1 / Math.sqrt(1e-9), 6);
    // Critical damping is ζ = 1, i.e. R = 2√(L/C).
    expect(seriesDampingRatio(2 * Math.sqrt(1 / 1e-4), 1, 1e-4)).toBeCloseTo(1, 12);
  });
});

describe('energy readouts', () => {
  it('sums ½Cv² and ½Li² over the reactive elements only', () => {
    const c = build([
      { kind: 'vsource', a: 'in', b: 'gnd', voltage: 4 },
      { kind: 'resistor', a: 'in', b: 'm', resistance: 10 },
      { kind: 'capacitor', a: 'm', b: 'gnd', capacitance: 2 },
      { kind: 'inductor', a: 'm', b: 'gnd', inductance: 8 },
    ]);
    const st = makeTransient(c);
    // DC: the capacitor holds the full 4 V (no current, so no drop across R) and the
    // inductor shorts it out — the two cannot both be true, and the inductor wins,
    // which is exactly why a capacitor in parallel with an inductor reads 0 V at DC.
    const s = st.solution;
    expect(capacitiveEnergy(c, s)).toBeCloseTo(0.5 * 2 * s.elements[2].voltage ** 2, 12);
    expect(inductiveEnergy(c, s)).toBeCloseTo(0.5 * 8 * s.elements[3].current ** 2, 12);
    expect(storedEnergy(c, s)).toBeCloseTo(capacitiveEnergy(c, s) + inductiveEnergy(c, s), 12);
  });

  it('filters total power by predicate', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 10 },
      { kind: 'resistor', a: 'n', b: 'gnd', resistance: 5 },
      { kind: 'resistor', a: 'n', b: 'gnd', resistance: 20 },
    ]);
    const s = solveDC(c);
    // 100/5 + 100/20 = 25 W dissipated, all of it delivered by the source.
    expect(totalPower(s, (e) => e.kind === 'resistor')).toBeCloseTo(25, 8);
    expect(totalPower(s, (e) => e.kind === 'vsource')).toBeCloseTo(-25, 8);
    expect(totalPower(s)).toBeCloseTo(0, 8);
  });
});

describe('solution shape', () => {
  it('exposes results by index, by id, and by node name consistently', () => {
    const c = build([
      { kind: 'vsource', id: 'V1', a: 'in', b: 'gnd', voltage: 3 },
      { kind: 'resistor', a: 'in', b: 'gnd', resistance: 3 },
    ]);
    const s = solveDC(c);
    expect(s.elements).toHaveLength(2);
    expect(s.byId.V1).toBe(s.elements[0]);
    // The unlabelled resistor is absent from byId but present positionally.
    expect(Object.keys(s.byId)).toEqual(['V1']);
    expect(s.elements[1].id).toBeUndefined();
    expect(s.elements[1].kind).toBe('resistor');
    expect(s.nodeVoltages).toHaveLength(1);
    expect(s.nodeVoltages[0]).toBeCloseTo(s.voltages.in, 15);
    expect(s.t).toBe(0);
  });

  it('reports ground as exactly zero under every alias', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: 3 },
      { kind: 'resistor', a: 'n', b: 'gnd', resistance: 3 },
    ]);
    const s = solveDC(c);
    for (const alias of GROUND_ALIASES) expect(s.voltages[alias]).toBe(0);
  });

  it('evaluates functional sources at the requested DC time', () => {
    const c = build([
      { kind: 'vsource', a: 'n', b: 'gnd', voltage: (t) => 2 * t },
      { kind: 'resistor', id: 'R', a: 'n', b: 'gnd', resistance: 1 },
    ]);
    expect(solveDC(c, { t: 3 }).byId.R.current).toBeCloseTo(6, 10);
    expect(solveDC(c).byId.R.current).toBeCloseTo(0, 12);
  });
});
