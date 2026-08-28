/**
 * Numora — Modified Nodal Analysis with companion models for reactive elements.
 *
 * The same method PhET's Circuit Construction Kit uses, and for the same reason:
 * nodal analysis alone cannot accommodate an ideal voltage source (its current is
 * not a function of its terminal voltages), so MNA appends one unknown branch
 * current per voltage-defined element and one constraint row to match. The result
 * is a square system
 *
 * ```
 *   ┌       ┐ ┌   ┐   ┌   ┐
 *   │ G   B │ │ v │   │ I │
 *   │ C   D │ │ j │ = │ E │
 *   └       ┘ └   ┘   └   ┘
 * ```
 *
 * with `v` the node voltages (ground excluded — it is the reference, not an
 * unknown) and `j` the branch currents of the voltage-defined elements.
 *
 * **Ground is excluded from the matrix rather than pinned to zero.** Adding a row
 * `v_gnd = 0` would work and is how it is often taught, but it makes the matrix one
 * larger for no information and, more importantly, invites the bug where two
 * different parts of the assembler disagree about whether ground has a row. Here
 * `nodeIndex` maps ground to `-1` and every stamp skips negative indices, so there
 * is exactly one rule and it is applied in one place.
 *
 * **Reactive elements become companion models, not extra state equations.** A
 * capacitor at timestep `h` is a conductance in parallel with a current source that
 * remembers the last step; likewise an inductor. Every companion here has the form
 *
 * ```
 *   i_ab = g_eq · v_ab − I_eq
 * ```
 *
 * so the assembler has a single reactive case rather than one per element type per
 * integration rule, and adding a new rule means adding two lines to a table
 * instead of a branch to the stamping loop.
 *
 * **Trapezoidal is the default, and the difference from backward Euler is not
 * cosmetic.** Applied to an LC tank, trapezoidal's amplification factor is
 * `(1 + iωh/2)/(1 − iωh/2)`, whose modulus is *exactly* 1 — the oscillation neither
 * grows nor decays, to round-off, forever. Backward Euler's is `1/(1 − iωh)`, with
 * modulus `1/√(1 + ω²h²) < 1`: it damps a lossless resonator, so an LC demo built on
 * it dies out on screen and looks like it has resistance that the schematic does not
 * show. Backward Euler is kept because it is unconditionally monotone and therefore
 * the right choice when a switch closes into a capacitor and trapezoidal would ring;
 * it is not kept because it is equivalent.
 *
 * **`dt` is validated, not sub-cycled.** The field solvers sub-cycle because an
 * explicit scheme has a hard stability limit that a caller's frame time will
 * routinely exceed. Both methods here are A-stable, so a large `dt` is merely
 * inaccurate and silently splitting it would hide that from the caller. The only
 * unusable `dt` is a non-positive or non-finite one — the companion conductances are
 * `∝ 1/dt` — and that is a programmer error, so it throws.
 *
 * **AC analysis reuses the real LU rather than growing a complex one.** A complex
 * `n × n` system is equivalent to the real `2n × 2n` system
 * `[[Gr, −Gi], [Gi, Gr]] · [xr; xi] = [br; bi]`, so the pivoting and the iterative
 * refinement in `symbolic/linalg.ts` — already exercised by its own tests — carry
 * over unchanged. A second, separately-debugged complex factorisation would be the
 * only alternative, and circuit matrices are small enough that the 8× flop cost of
 * the block form is irrelevant.
 *
 * **Nonlinear elements are deliberately absent.** Diodes and transistors need a
 * Newton–Raphson outer loop with damping and continuation to converge reliably;
 * there is no half-measure that is honest. Every element here is linear, so one
 * factorisation is the exact answer, and nothing in this module claims otherwise.
 */

import {
  type Matrix,
  type Vector,
  type LUDecomposition,
  luDecompose,
  luSolve,
  zerosMatrix,
} from '../symbolic/linalg';
import { type Complex, cx, cAbs, cArg, cDiv, cMul, cSub } from '../symbolic/complex';

export type { Matrix, Vector, Complex };

// ---------------------------------------------------------------------------
// Element description
// ---------------------------------------------------------------------------

/** A node label. Numbers are stringified, so `1` and `'1'` are the same node. */
export type NodeId = string | number;

/**
 * A source value: constant, or a function of time in seconds.
 *
 * Functional sources are evaluated at the *end* of the step being solved, which is
 * where the algebraic constraints hold. They do not change the matrix, only the
 * right-hand side, so a stepped or swept source costs nothing extra per frame.
 */
export type SourceValue = number | ((t: number) => number);

/** Node names treated as ground when the caller does not name one explicitly. */
export const GROUND_ALIASES: readonly string[] = ['gnd', 'ground', '0'];

/** Default resistance of a closed switch, in ohms. Small but finite — see `switch`. */
export const DEFAULT_CLOSED_RESISTANCE = 1e-3;
/** Default resistance of an open switch, in ohms. */
export const DEFAULT_OPEN_RESISTANCE = 1e9;

interface ElementBase {
  /** Optional label. Must be unique; `solution.byId` keys on it. */
  id?: string;
  /** The `+` / reference terminal. Branch voltage and current are both `a → b`. */
  a: NodeId;
  b: NodeId;
}

export interface Resistor extends ElementBase {
  kind: 'resistor';
  /** Ohms. Must be strictly positive — a zero-ohm element is a `switch`, not a resistor. */
  resistance: number;
}

export interface VoltageSource extends ElementBase {
  kind: 'vsource';
  /** Volts, `v_a − v_b`. */
  voltage: SourceValue;
  /** Phasor magnitude for `solveAC`. Defaults to the DC value, or 1 if functional. */
  acMagnitude?: number;
  /** Phasor phase in radians for `solveAC`. Default 0. */
  acPhase?: number;
}

export interface CurrentSource extends ElementBase {
  kind: 'isource';
  /** Amperes flowing `a → b` *through the source*, i.e. out of `a` into the element. */
  current: SourceValue;
  acMagnitude?: number;
  acPhase?: number;
}

export interface Capacitor extends ElementBase {
  kind: 'capacitor';
  /** Farads, strictly positive. */
  capacitance: number;
  /** `v_a − v_b` at `t = 0`. Omitted means "whatever the DC operating point says". */
  initialVoltage?: number;
}

export interface Inductor extends ElementBase {
  kind: 'inductor';
  /** Henries, strictly positive. */
  inductance: number;
  /** Current `a → b` at `t = 0`. Omitted means "whatever the DC operating point says". */
  initialCurrent?: number;
}

/**
 * A switch, modelled as a resistor with two values.
 *
 * Deleting the element when open would be more literal and is the wrong choice: it
 * changes the matrix dimension mid-simulation, and it can strand a node with no DC
 * path to ground, turning a legal circuit into a singular one at the instant the
 * user flips the switch. A 1 GΩ open resistance leaks 1 nA per volt, which is below
 * anything a circuit demo displays, and keeps the topology fixed.
 */
export interface Switch extends ElementBase {
  kind: 'switch';
  closed: boolean;
  closedResistance?: number;
  openResistance?: number;
}

/** Voltage-controlled current source: `i_ab = gm · (v_cp − v_cm)`. */
export interface VCCS extends ElementBase {
  kind: 'vccs';
  ctrlPlus: NodeId;
  ctrlMinus: NodeId;
  /** Siemens. */
  transconductance: number;
}

/** Voltage-controlled voltage source: `v_ab = gain · (v_cp − v_cm)`. An ideal op-amp. */
export interface VCVS extends ElementBase {
  kind: 'vcvs';
  ctrlPlus: NodeId;
  ctrlMinus: NodeId;
  gain: number;
}

export type CircuitElement =
  | Resistor
  | VoltageSource
  | CurrentSource
  | Capacitor
  | Inductor
  | Switch
  | VCCS
  | VCVS;

export type ElementKind = CircuitElement['kind'];

// ---------------------------------------------------------------------------
// Circuit
// ---------------------------------------------------------------------------

export interface CircuitConfig {
  elements: CircuitElement[];
  /**
   * Ground node. When given, it is the *only* ground; when omitted, any of
   * `GROUND_ALIASES` is ground. Naming it explicitly is how you get a node
   * literally called `'0'` that is not the reference.
   */
  ground?: NodeId;
  /**
   * Conductance from every node to ground, in siemens, applied only as a fallback
   * when the circuit is otherwise singular. Default `1e-12`. Set to 0 to disable
   * the retry entirely and get `singular: true` instead.
   */
  gmin?: number;
}

export interface Circuit {
  /** Owned by the circuit. Mutate through the helpers so `revision` stays honest. */
  readonly elements: CircuitElement[];
  /** Matrix row → node name. Ground is absent. */
  readonly nodeNames: string[];
  /** Node name → matrix row, with every ground alias mapped to `-1`. */
  readonly nodeIndex: Map<string, number>;
  readonly groundNames: ReadonlySet<string>;
  gmin: number;
  /** Bumped by every mutator, so a cached factorisation can tell it went stale. */
  revision: number;
}

/** Either an array index or an element `id`. */
export type ElementRef = number | string;

function elementValueChecks(el: CircuitElement, at: string): void {
  const finite = (v: number, what: string): void => {
    if (!Number.isFinite(v)) throw new Error(`${at}: ${what} must be finite, got ${v}`);
  };
  const positive = (v: number, what: string): void => {
    finite(v, what);
    if (!(v > 0)) throw new Error(`${at}: ${what} must be strictly positive, got ${v}`);
  };
  const source = (v: SourceValue, what: string): void => {
    if (typeof v === 'function') return;
    finite(v, what);
  };

  switch (el.kind) {
    case 'resistor':
      if (el.resistance === 0) {
        throw new Error(
          `${at}: a zero-ohm resistor has infinite conductance; use a closed switch or a 0 V source`,
        );
      }
      positive(el.resistance, 'resistance');
      break;
    case 'vsource':
      source(el.voltage, 'voltage');
      if (el.acMagnitude !== undefined) finite(el.acMagnitude, 'acMagnitude');
      if (el.acPhase !== undefined) finite(el.acPhase, 'acPhase');
      break;
    case 'isource':
      source(el.current, 'current');
      if (el.acMagnitude !== undefined) finite(el.acMagnitude, 'acMagnitude');
      if (el.acPhase !== undefined) finite(el.acPhase, 'acPhase');
      break;
    case 'capacitor':
      positive(el.capacitance, 'capacitance');
      if (el.initialVoltage !== undefined) finite(el.initialVoltage, 'initialVoltage');
      break;
    case 'inductor':
      positive(el.inductance, 'inductance');
      if (el.initialCurrent !== undefined) finite(el.initialCurrent, 'initialCurrent');
      break;
    case 'switch':
      if (el.closedResistance !== undefined) positive(el.closedResistance, 'closedResistance');
      if (el.openResistance !== undefined) positive(el.openResistance, 'openResistance');
      break;
    case 'vccs':
      finite(el.transconductance, 'transconductance');
      break;
    case 'vcvs':
      finite(el.gain, 'gain');
      break;
  }
}

/**
 * Build a circuit: validate every element, then assign a matrix row to each
 * non-ground node in first-appearance order.
 *
 * Validation is at construction rather than at solve time because these are all
 * modelling errors — a negative capacitance or a duplicate `id` cannot become valid
 * later, and reporting them here names the offending element instead of surfacing
 * as a NaN three frames into an animation.
 */
export function makeCircuit(config: CircuitConfig): Circuit {
  const groundNames = new Set<string>(
    config.ground !== undefined ? [String(config.ground)] : GROUND_ALIASES,
  );
  const gmin = config.gmin ?? 1e-12;
  if (!Number.isFinite(gmin) || gmin < 0) {
    throw new Error(`makeCircuit: gmin must be finite and non-negative, got ${gmin}`);
  }

  const elements: CircuitElement[] = [];
  const nodeNames: string[] = [];
  const nodeIndex = new Map<string, number>();
  for (const name of groundNames) nodeIndex.set(name, -1);

  const seenIds = new Set<string>();
  const touch = (id: NodeId): void => {
    const name = String(id);
    if (nodeIndex.has(name)) return;
    nodeIndex.set(name, nodeNames.length);
    nodeNames.push(name);
  };

  config.elements.forEach((el, n) => {
    const at = `makeCircuit: element ${n} (${el.kind}${el.id ? ` "${el.id}"` : ''})`;
    if (el.id !== undefined) {
      if (seenIds.has(el.id)) throw new Error(`${at}: duplicate id "${el.id}"`);
      seenIds.add(el.id);
    }
    elementValueChecks(el, at);
    elements.push({ ...el } as CircuitElement);
    touch(el.a);
    touch(el.b);
    if (el.kind === 'vccs' || el.kind === 'vcvs') {
      touch(el.ctrlPlus);
      touch(el.ctrlMinus);
    }
  });

  return { elements, nodeNames, nodeIndex, groundNames, gmin, revision: 0 };
}

/**
 * Append an element.
 *
 * Note that this can introduce a node, which changes the matrix dimension — any
 * cached factorisation is invalidated by the `revision` bump, so a `CircuitSolver`
 * mid-transient refactorises on the next step rather than indexing off the end of a
 * stale `lu`.
 */
export function circuitAddElement(circuit: Circuit, el: CircuitElement): number {
  const at = `circuitAddElement: ${el.kind}${el.id ? ` "${el.id}"` : ''}`;
  if (el.id !== undefined) {
    for (const existing of circuit.elements) {
      if (existing.id === el.id) throw new Error(`${at}: duplicate id "${el.id}"`);
    }
  }
  elementValueChecks(el, at);
  circuit.elements.push({ ...el } as CircuitElement);

  const touch = (id: NodeId): void => {
    const name = String(id);
    if (circuit.nodeIndex.has(name)) return;
    circuit.nodeIndex.set(name, circuit.nodeNames.length);
    circuit.nodeNames.push(name);
  };
  touch(el.a);
  touch(el.b);
  if (el.kind === 'vccs' || el.kind === 'vcvs') {
    touch(el.ctrlPlus);
    touch(el.ctrlMinus);
  }

  circuit.revision++;
  return circuit.elements.length - 1;
}

/** Resolve an index or `id` to an element index. Throws when unmatched. */
export function circuitIndexOf(circuit: Circuit, ref: ElementRef): number {
  if (typeof ref === 'number') {
    if (!Number.isInteger(ref) || ref < 0 || ref >= circuit.elements.length) {
      throw new Error(`circuitIndexOf: no element at index ${ref}`);
    }
    return ref;
  }
  const n = circuit.elements.findIndex((el) => el.id === ref);
  if (n < 0) throw new Error(`circuitIndexOf: no element with id "${ref}"`);
  return n;
}

export function circuitElement(circuit: Circuit, ref: ElementRef): CircuitElement {
  return circuit.elements[circuitIndexOf(circuit, ref)];
}

/**
 * Set the primary value of an element — resistance, voltage, current, capacitance,
 * inductance, transconductance or gain, whichever that element has.
 *
 * One setter rather than eight because the caller is almost always a slider that
 * knows an element reference and a number and should not have to know the element's
 * kind to write to it.
 */
export function circuitSetValue(circuit: Circuit, ref: ElementRef, value: SourceValue): void {
  const n = circuitIndexOf(circuit, ref);
  const el = circuit.elements[n];
  const at = `circuitSetValue: element ${n} (${el.kind})`;
  const num = (): number => {
    if (typeof value !== 'number') throw new Error(`${at}: ${el.kind} needs a numeric value`);
    return value;
  };
  switch (el.kind) {
    case 'resistor':
      el.resistance = num();
      break;
    case 'vsource':
      el.voltage = value;
      break;
    case 'isource':
      el.current = value;
      break;
    case 'capacitor':
      el.capacitance = num();
      break;
    case 'inductor':
      el.inductance = num();
      break;
    case 'switch':
      el.closedResistance = num();
      break;
    case 'vccs':
      el.transconductance = num();
      break;
    case 'vcvs':
      el.gain = num();
      break;
  }
  elementValueChecks(el, at);
  circuit.revision++;
}

/** Open or close a switch. Throws on a non-switch — a silent no-op reads as a dead control. */
export function circuitSetSwitch(circuit: Circuit, ref: ElementRef, closed: boolean): void {
  const n = circuitIndexOf(circuit, ref);
  const el = circuit.elements[n];
  if (el.kind !== 'switch') {
    throw new Error(`circuitSetSwitch: element ${n} is a ${el.kind}, not a switch`);
  }
  el.closed = closed;
  circuit.revision++;
}

/** Number of non-ground nodes, i.e. the size of the `G` block. */
export function circuitNodeCount(circuit: Circuit): number {
  return circuit.nodeNames.length;
}

/** Evaluate a possibly time-varying source value at time `t`. */
export function sourceAt(value: SourceValue, t: number): number {
  return typeof value === 'number' ? value : value(t);
}

// ---------------------------------------------------------------------------
// Stamps
// ---------------------------------------------------------------------------

/**
 * How one element contributes to the system, after the analysis mode has decided
 * what that element *is* right now.
 *
 * Collapsing every element to one of six stamps is what keeps the assembler honest:
 * a capacitor in a transient step and a resistor are the same `'g'` case, a
 * DC-shorted inductor and a battery are the same `'v'` case, so there is one place
 * where a conductance is written into the matrix and one place where a constraint
 * row is written, rather than one per element kind.
 */
type Stamp =
  /** Contributes nothing — an open circuit. A capacitor at DC. */
  | { t: 'open' }
  /** `i_ab = g · v_ab − ieq`. Resistors, switches, and every reactive companion. */
  | { t: 'g'; g: number; ieq: number }
  /** `v_ab = value`. Needs an extra unknown, which *is* the branch current. */
  | { t: 'v'; value: number }
  /** `i_ab = value`, independent of the node voltages. */
  | { t: 'i'; value: number }
  | { t: 'vccs'; gm: number; cp: number; cm: number }
  | { t: 'vcvs'; gain: number; cp: number; cm: number };

interface Resolved {
  el: CircuitElement;
  /** Matrix rows of the two terminals, `-1` for ground. */
  a: number;
  b: number;
  stamp: Stamp;
  /** Row of this element's extra unknown, or `-1` when it has none. */
  extra: number;
}

/** What a capacitor and an inductor are, for a given analysis. */
export type AssemblyMode =
  /** Steady state: capacitors open, inductors shorted. */
  | { kind: 'dc' }
  /**
   * Initial conditions: capacitors are voltage sources at their initial voltage,
   * inductors current sources at their initial current.
   *
   * This is the solve that makes the trapezoidal rule correct on the first step. A
   * capacitor's companion needs `i_n` as well as `v_n`, and "the current that a
   * capacitor held at 0 V is carrying" is not zero — it is whatever the rest of the
   * circuit pushes through it. Guessing zero puts a first-order error at `t = 0`
   * that no amount of subsequent accuracy removes.
   */
  | { kind: 'ic'; v0: Float64Array; i0: Float64Array }
  /** A transient step of size `dt` from the given history. */
  | {
      kind: 'transient';
      dt: number;
      method: IntegrationMethod;
      vPrev: Float64Array;
      iPrev: Float64Array;
    };

export type IntegrationMethod = 'trapezoidal' | 'backward-euler';

/**
 * Companion conductance and history current for a capacitor.
 *
 * Backward Euler: `i⁺ = (C/h)(v⁺ − v)`.
 * Trapezoidal:    `i⁺ + i = (2C/h)(v⁺ − v)`.
 *
 * Both rearrange to `i⁺ = g_eq·v⁺ − I_eq`. The trapezoidal `I_eq` carries `i` as
 * well as `v`, which is the entire reason `iPrev` exists.
 */
function capacitorCompanion(
  C: number,
  h: number,
  vPrev: number,
  iPrev: number,
  method: IntegrationMethod,
): { g: number; ieq: number } {
  if (method === 'backward-euler') {
    const g = C / h;
    return { g, ieq: g * vPrev };
  }
  const g = (2 * C) / h;
  return { g, ieq: g * vPrev + iPrev };
}

/**
 * Companion conductance and history current for an inductor.
 *
 * Backward Euler: `v⁺ = (L/h)(i⁺ − i)`  →  `i⁺ = (h/L)v⁺ + i`.
 * Trapezoidal:    `v⁺ + v = (2L/h)(i⁺ − i)`  →  `i⁺ = (h/2L)(v⁺ + v) + i`.
 *
 * Note `g_eq ∝ h`, the reciprocal of the capacitor's: a short step makes an inductor
 * look open and a capacitor look shorted, which is the physics.
 */
function inductorCompanion(
  L: number,
  h: number,
  vPrev: number,
  iPrev: number,
  method: IntegrationMethod,
): { g: number; ieq: number } {
  if (method === 'backward-euler') {
    return { g: h / L, ieq: -iPrev };
  }
  const g = h / (2 * L);
  return { g, ieq: -(g * vPrev + iPrev) };
}

function switchResistance(el: Switch): number {
  return el.closed
    ? (el.closedResistance ?? DEFAULT_CLOSED_RESISTANCE)
    : (el.openResistance ?? DEFAULT_OPEN_RESISTANCE);
}

/**
 * Decide each element's stamp, then hand out the extra-unknown rows.
 *
 * Two passes over the element list rather than one, because the number of extra
 * unknowns is not known until every element has been classified — a `'dc'` inductor
 * needs a row and a `'transient'` one does not.
 */
function resolve(circuit: Circuit, mode: AssemblyMode, t: number): { rows: Resolved[]; extras: number } {
  const idx = (id: NodeId): number => circuit.nodeIndex.get(String(id)) ?? -1;
  const rows: Resolved[] = [];

  circuit.elements.forEach((el, n) => {
    let stamp: Stamp;
    switch (el.kind) {
      case 'resistor':
        stamp = { t: 'g', g: 1 / el.resistance, ieq: 0 };
        break;
      case 'switch':
        stamp = { t: 'g', g: 1 / switchResistance(el), ieq: 0 };
        break;
      case 'vsource':
        stamp = { t: 'v', value: sourceAt(el.voltage, t) };
        break;
      case 'isource':
        stamp = { t: 'i', value: sourceAt(el.current, t) };
        break;
      case 'vccs':
        stamp = {
          t: 'vccs',
          gm: el.transconductance,
          cp: idx(el.ctrlPlus),
          cm: idx(el.ctrlMinus),
        };
        break;
      case 'vcvs':
        stamp = { t: 'vcvs', gain: el.gain, cp: idx(el.ctrlPlus), cm: idx(el.ctrlMinus) };
        break;
      case 'capacitor':
        if (mode.kind === 'dc') stamp = { t: 'open' };
        else if (mode.kind === 'ic') stamp = { t: 'v', value: mode.v0[n] };
        else {
          const c = capacitorCompanion(
            el.capacitance,
            mode.dt,
            mode.vPrev[n],
            mode.iPrev[n],
            mode.method,
          );
          stamp = { t: 'g', g: c.g, ieq: c.ieq };
        }
        break;
      case 'inductor':
        if (mode.kind === 'dc') stamp = { t: 'v', value: 0 };
        else if (mode.kind === 'ic') stamp = { t: 'i', value: mode.i0[n] };
        else {
          const c = inductorCompanion(
            el.inductance,
            mode.dt,
            mode.vPrev[n],
            mode.iPrev[n],
            mode.method,
          );
          stamp = { t: 'g', g: c.g, ieq: c.ieq };
        }
        break;
    }
    rows.push({ el, a: idx(el.a), b: idx(el.b), stamp, extra: -1 });
  });

  let extras = 0;
  for (const r of rows) {
    if (r.stamp.t === 'v' || r.stamp.t === 'vcvs') r.extra = extras++;
  }
  return { rows, extras };
}

/** Assemble `A x = rhs`. `gmin` siemens are added from every node to ground. */
function assemble(
  circuit: Circuit,
  rows: Resolved[],
  extras: number,
  gmin: number,
): { A: Matrix; rhs: Vector; n: number; nodes: number } {
  const nodes = circuit.nodeNames.length;
  const n = nodes + extras;
  const A = zerosMatrix(n, n);
  const rhs = new Array<number>(n).fill(0);

  // A conductance between two rows, either of which may be ground.
  const g2 = (p: number, q: number, g: number): void => {
    if (p >= 0) A[p][p] += g;
    if (q >= 0) A[q][q] += g;
    if (p >= 0 && q >= 0) {
      A[p][q] -= g;
      A[q][p] -= g;
    }
  };
  const inject = (p: number, q: number, amps: number): void => {
    if (p >= 0) rhs[p] += amps;
    if (q >= 0) rhs[q] -= amps;
  };

  for (let i = 0; i < nodes; i++) A[i][i] += gmin;

  for (const r of rows) {
    const { a, b, stamp } = r;
    switch (stamp.t) {
      case 'open':
        break;
      case 'g':
        g2(a, b, stamp.g);
        // `i_ab = g·v_ab − ieq`, so `ieq` enters node `a` and leaves node `b`.
        if (stamp.ieq !== 0) inject(a, b, stamp.ieq);
        break;
      case 'i':
        // Current flows `a → b` through the element, so it leaves `a`.
        inject(a, b, -stamp.value);
        break;
      case 'v': {
        const m = nodes + r.extra;
        if (a >= 0) {
          A[a][m] += 1;
          A[m][a] += 1;
        }
        if (b >= 0) {
          A[b][m] -= 1;
          A[m][b] -= 1;
        }
        rhs[m] += stamp.value;
        break;
      }
      case 'vccs':
        if (a >= 0) {
          if (stamp.cp >= 0) A[a][stamp.cp] += stamp.gm;
          if (stamp.cm >= 0) A[a][stamp.cm] -= stamp.gm;
        }
        if (b >= 0) {
          if (stamp.cp >= 0) A[b][stamp.cp] -= stamp.gm;
          if (stamp.cm >= 0) A[b][stamp.cm] += stamp.gm;
        }
        break;
      case 'vcvs': {
        const m = nodes + r.extra;
        if (a >= 0) {
          A[a][m] += 1;
          A[m][a] += 1;
        }
        if (b >= 0) {
          A[b][m] -= 1;
          A[m][b] -= 1;
        }
        // `v_a − v_b − gain·(v_cp − v_cm) = 0`. Accumulated, not assigned: a
        // control terminal is allowed to be an output terminal, which is exactly
        // what a unity-gain buffer is.
        if (stamp.cp >= 0) A[m][stamp.cp] -= stamp.gain;
        if (stamp.cm >= 0) A[m][stamp.cm] += stamp.gain;
        break;
      }
    }
  }

  return { A, rhs, n, nodes };
}

// ---------------------------------------------------------------------------
// Solving
// ---------------------------------------------------------------------------

export interface ElementResult {
  index: number;
  id?: string;
  kind: ElementKind;
  /** `v_a − v_b`, volts. */
  voltage: number;
  /** Current `a → b` through the element, amperes. */
  current: number;
  /**
   * `voltage × current`, watts. Passive sign convention: positive means the element
   * absorbs power, negative means it delivers. A battery driving a load reads
   * negative, and `Σ power` over every element is zero by Tellegen's theorem —
   * which `diagnostics.powerBalance` reports, because a violation is the single
   * most sensitive indicator of a mis-signed stamp.
   */
  power: number;
}

export interface SolveDiagnostics {
  /** Total unknowns solved for. */
  unknowns: number;
  /** Non-ground nodes. */
  nodes: number;
  /** Extra branch-current unknowns. */
  extraUnknowns: number;
  /** True when the system had no unique solution even after the `gmin` retry. */
  singular: boolean;
  /** True when the first factorisation was singular and `gmin` rescued it. */
  gminApplied: boolean;
  /** `‖A x − rhs‖∞`, after refinement. */
  residual: number;
  /** `Σ v·i` over all elements, watts. Zero to round-off in a correct solution. */
  powerBalance: number;
}

export interface CircuitSolution {
  /** Node voltages by name, including ground at exactly 0. */
  voltages: Record<string, number>;
  /** Node voltages by matrix row, parallel to `circuit.nodeNames`. */
  nodeVoltages: Float64Array;
  /** One entry per element, in element order. */
  elements: ElementResult[];
  /** The same entries keyed by `id`, for elements that have one. */
  byId: Record<string, ElementResult>;
  /** Simulation time this solution is for, seconds. */
  t: number;
  diagnostics: SolveDiagnostics;
}

/**
 * One pass of iterative refinement against an existing factorisation.
 *
 * `linalg.refineSolution` does the same thing but re-factorises internally, which
 * the per-frame transient path cannot afford — the whole point of caching the LU is
 * that the matrix did not change. The residual is computed in the same precision as
 * everything else, so this recovers digits lost to a wide dynamic range (an op-amp
 * gain of 10⁶ beside a 10 kΩ feedback resistor) but not to genuine rank deficiency.
 */
function refineWith(d: LUDecomposition, A: Matrix, rhs: Vector, x: Vector): number {
  const n = x.length;
  const r = new Array<number>(n);
  let worst = 0;
  for (let i = 0; i < n; i++) {
    let s = rhs[i];
    const row = A[i];
    for (let j = 0; j < n; j++) s -= row[j] * x[j];
    r[i] = s;
    const m = Math.abs(s);
    if (m > worst) worst = m;
  }
  const dx = luSolve(d, r);
  let ok = true;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(dx[i])) {
      ok = false;
      break;
    }
  }
  if (!ok) return worst;
  for (let i = 0; i < n; i++) x[i] += dx[i];

  let after = 0;
  for (let i = 0; i < n; i++) {
    let s = rhs[i];
    const row = A[i];
    for (let j = 0; j < n; j++) s -= row[j] * x[j];
    const m = Math.abs(s);
    if (m > after) after = m;
  }
  return after;
}

/** Node voltage from the solution vector, with ground reading exactly 0. */
function vAt(x: Vector, row: number): number {
  return row < 0 ? 0 : x[row];
}

/** Build the per-element results and the Tellegen sum from a solved unknown vector. */
function report(
  circuit: Circuit,
  rows: Resolved[],
  x: Vector,
  nodes: number,
  t: number,
  diagnostics: SolveDiagnostics,
): CircuitSolution {
  const nodeVoltages = new Float64Array(nodes);
  for (let i = 0; i < nodes; i++) nodeVoltages[i] = x[i];

  const voltages: Record<string, number> = {};
  for (const name of circuit.groundNames) voltages[name] = 0;
  for (let i = 0; i < nodes; i++) voltages[circuit.nodeNames[i]] = x[i];

  const elements: ElementResult[] = [];
  const byId: Record<string, ElementResult> = {};
  let powerBalance = 0;

  rows.forEach((r, n) => {
    const voltage = vAt(x, r.a) - vAt(x, r.b);
    let current: number;
    switch (r.stamp.t) {
      case 'open':
        current = 0;
        break;
      case 'g':
        current = r.stamp.g * voltage - r.stamp.ieq;
        break;
      case 'i':
        current = r.stamp.value;
        break;
      case 'v':
      case 'vcvs':
        current = x[nodes + r.extra];
        break;
      case 'vccs':
        current = r.stamp.gm * (vAt(x, r.stamp.cp) - vAt(x, r.stamp.cm));
        break;
    }
    const power = voltage * current;
    powerBalance += power;
    const res: ElementResult = {
      index: n,
      id: r.el.id,
      kind: r.el.kind,
      voltage,
      current,
      power,
    };
    elements.push(res);
    if (r.el.id !== undefined) byId[r.el.id] = res;
  });

  diagnostics.powerBalance = powerBalance;
  return { voltages, nodeVoltages, elements, byId, t, diagnostics };
}

/** A factorisation plus everything needed to reuse and audit it. */
interface Factored {
  A: Matrix;
  rhs: Vector;
  lu: LUDecomposition;
  gminApplied: boolean;
  singular: boolean;
}

/**
 * Factorise, retrying with `gmin` if the bare matrix is singular.
 *
 * The retry is what makes a floating sub-circuit solvable instead of NaN. `gmin` is
 * off on the first attempt so that a well-posed circuit gets the exact answer rather
 * than one perturbed by 10⁻¹² S; it is only a fallback, and the caller is told when
 * it fired, because a circuit that needed it has a node with no DC path to ground
 * and that is usually a wiring mistake worth surfacing.
 */
function factor(circuit: Circuit, rows: Resolved[], extras: number): Factored {
  const bare = assemble(circuit, rows, extras, 0);
  if (bare.n === 0) {
    return { A: bare.A, rhs: bare.rhs, lu: luDecompose(bare.A), gminApplied: false, singular: false };
  }
  let lu = luDecompose(bare.A);
  if (!lu.singular) {
    return { A: bare.A, rhs: bare.rhs, lu, gminApplied: false, singular: false };
  }
  if (circuit.gmin > 0) {
    const patched = assemble(circuit, rows, extras, circuit.gmin);
    lu = luDecompose(patched.A);
    if (!lu.singular) {
      return { A: patched.A, rhs: patched.rhs, lu, gminApplied: true, singular: false };
    }
    return { A: patched.A, rhs: patched.rhs, lu, gminApplied: true, singular: true };
  }
  return { A: bare.A, rhs: bare.rhs, lu, gminApplied: false, singular: true };
}

function solveWith(
  circuit: Circuit,
  rows: Resolved[],
  extras: number,
  t: number,
  f?: Factored,
): { solution: CircuitSolution; factored: Factored } {
  const nodes = circuit.nodeNames.length;
  const factored = f ?? factor(circuit, rows, extras);
  const n = nodes + extras;

  const diagnostics: SolveDiagnostics = {
    unknowns: n,
    nodes,
    extraUnknowns: extras,
    singular: factored.singular,
    gminApplied: factored.gminApplied,
    residual: 0,
    powerBalance: 0,
  };

  let x: Vector;
  if (n === 0) {
    x = [];
  } else if (factored.singular) {
    x = new Array<number>(n).fill(NaN);
    diagnostics.residual = NaN;
  } else {
    x = luSolve(factored.lu, factored.rhs);
    diagnostics.residual = refineWith(factored.lu, factored.A, factored.rhs, x);
  }

  return { solution: report(circuit, rows, x, nodes, t, diagnostics), factored };
}

export interface DCOptions {
  /** Time at which to evaluate functional sources. Default 0. */
  t?: number;
}

/**
 * DC operating point: capacitors open, inductors shorted.
 *
 * Shorting an inductor as a 0 V source rather than as a tiny resistor is not a
 * stylistic choice — it makes the inductor's DC current a solved unknown, which is
 * exactly the initial condition a transient run needs, and it is exact instead of
 * being accurate to whatever resistance you picked.
 */
export function solveDC(circuit: Circuit, options: DCOptions = {}): CircuitSolution {
  const t = options.t ?? 0;
  const { rows, extras } = resolve(circuit, { kind: 'dc' }, t);
  return solveWith(circuit, rows, extras, t).solution;
}

/**
 * Solve with capacitors held at `v0` and inductors at `i0`.
 *
 * Exposed because it is the only way to ask "what current is flowing in this
 * capacitor at the instant it holds this voltage" — the question the trapezoidal
 * rule needs answered at `t = 0`, and a legitimate readout in its own right.
 */
export function solveWithInitialConditions(
  circuit: Circuit,
  v0: Float64Array,
  i0: Float64Array,
  t = 0,
): CircuitSolution {
  const { rows, extras } = resolve(circuit, { kind: 'ic', v0, i0 }, t);
  return solveWith(circuit, rows, extras, t).solution;
}

// ---------------------------------------------------------------------------
// Transient analysis
// ---------------------------------------------------------------------------

export interface TransientOptions {
  method?: IntegrationMethod;
  /** Start from the DC operating point. Default true. */
  startFromDC?: boolean;
  /** Start time in seconds. Default 0. */
  t0?: number;
}

export interface TransientState {
  readonly circuit: Circuit;
  t: number;
  /** Per element: `v_ab` at the last solved point. Only reactive entries are used. */
  readonly vPrev: Float64Array;
  /** Per element: `i_ab` at the last solved point. Only reactive entries are used. */
  readonly iPrev: Float64Array;
  method: IntegrationMethod;
  /** The most recent solution, or the operating point before any step. */
  solution: CircuitSolution;
  readonly options: Required<TransientOptions>;
}

/**
 * Initialise a transient run.
 *
 * Three stages, and the third is the one that is easy to skip and wrong to:
 *
 * 1. DC operating point — gives every capacitor a voltage and every inductor a
 *    current consistent with the sources at `t0`.
 * 2. Explicit `initialVoltage` / `initialCurrent` override those.
 * 3. Re-solve with the capacitors pinned as voltage sources and the inductors as
 *    current sources, to obtain the *complementary* variables: capacitor currents
 *    and inductor voltages.
 *
 * Stage 3 is redundant when nothing was overridden — a true DC point already has
 * zero capacitor current and zero inductor voltage — and it is the difference
 * between a correct and a first-order-wrong first step when something was. It costs
 * one factorisation of a matrix with a handful of rows, so it always runs, and the
 * "it was redundant" case is worth asserting rather than assuming.
 */
export function makeTransient(circuit: Circuit, options: TransientOptions = {}): TransientState {
  const resolved: Required<TransientOptions> = {
    method: options.method ?? 'trapezoidal',
    startFromDC: options.startFromDC ?? true,
    t0: options.t0 ?? 0,
  };
  if (!Number.isFinite(resolved.t0)) {
    throw new Error(`makeTransient: t0 must be finite, got ${resolved.t0}`);
  }

  const count = circuit.elements.length;
  const v0 = new Float64Array(count);
  const i0 = new Float64Array(count);

  if (resolved.startFromDC) {
    const dc = solveDC(circuit, { t: resolved.t0 });
    for (let n = 0; n < count; n++) {
      const el = circuit.elements[n];
      if (el.kind === 'capacitor') v0[n] = dc.elements[n].voltage;
      else if (el.kind === 'inductor') i0[n] = dc.elements[n].current;
    }
  }
  for (let n = 0; n < count; n++) {
    const el = circuit.elements[n];
    if (el.kind === 'capacitor' && el.initialVoltage !== undefined) v0[n] = el.initialVoltage;
    else if (el.kind === 'inductor' && el.initialCurrent !== undefined) i0[n] = el.initialCurrent;
  }

  const start = solveWithInitialConditions(circuit, v0, i0, resolved.t0);

  const vPrev = new Float64Array(count);
  const iPrev = new Float64Array(count);
  for (let n = 0; n < count; n++) {
    vPrev[n] = start.elements[n].voltage;
    iPrev[n] = start.elements[n].current;
  }

  return {
    circuit,
    t: resolved.t0,
    vPrev,
    iPrev,
    method: resolved.method,
    solution: start,
    options: resolved,
  };
}

/** Re-run `makeTransient`'s initialisation in place, discarding history. */
export function transientReset(state: TransientState): void {
  const fresh = makeTransient(state.circuit, state.options);
  state.t = fresh.t;
  state.vPrev.set(fresh.vPrev);
  state.iPrev.set(fresh.iPrev);
  state.solution = fresh.solution;
}

/**
 * Steps a circuit through time, caching the factorisation across steps.
 *
 * The matrix depends only on the topology, the element values, `dt` and the
 * integration method — never on the history, which enters through the right-hand
 * side alone. So a run at fixed `dt` factorises once and then costs one
 * forward/back substitution per step. `circuit.revision` is part of the cache key,
 * so moving a slider invalidates it without the caller having to remember to.
 */
export class CircuitSolver {
  /** Diagnostics of the most recent step. Overwritten each step, never reallocated. */
  readonly diagnostics: SolveDiagnostics = {
    unknowns: 0,
    nodes: 0,
    extraUnknowns: 0,
    singular: false,
    gminApplied: false,
    residual: 0,
    powerBalance: 0,
  };

  private cache: Factored | null = null;
  private key = '';

  /** Drop the cached factorisation. Rarely needed — `revision` handles the usual cases. */
  invalidate(): void {
    this.cache = null;
    this.key = '';
  }

  /**
   * Advance by `dt` and return the solution at the new time.
   *
   * A non-positive or non-finite `dt` throws: the companion conductances are
   * `∝ 1/dt` or `∝ dt`, so `dt = 0` is an infinity and `dt < 0` silently integrates
   * backwards. Both methods are A-stable, so there is no upper limit to enforce and
   * nothing to sub-cycle against — a too-large `dt` is inaccurate, which is the
   * caller's call to make, not this method's to conceal.
   */
  step(state: TransientState, dt: number): CircuitSolution {
    if (!Number.isFinite(dt) || dt <= 0) {
      throw new Error(`CircuitSolver.step: dt must be finite and positive, got ${dt}`);
    }
    const { circuit } = state;
    const tNext = state.t + dt;

    const { rows, extras } = resolve(
      circuit,
      {
        kind: 'transient',
        dt,
        method: state.method,
        vPrev: state.vPrev,
        iPrev: state.iPrev,
      },
      tNext,
    );

    // The matrix is reusable; the right-hand side is not, because it carries both
    // the history currents and the sources at `tNext`.
    const key = `${dt}|${circuit.revision}|${state.method}|${circuit.elements.length}`;
    let reuse: Factored | undefined;
    if (this.cache && this.key === key) {
      const fresh = assemble(circuit, rows, extras, this.cache.gminApplied ? circuit.gmin : 0);
      reuse = { ...this.cache, rhs: fresh.rhs };
    }

    const { solution, factored } = solveWith(circuit, rows, extras, tNext, reuse);
    this.cache = factored;
    this.key = key;

    const d = solution.diagnostics;
    this.diagnostics.unknowns = d.unknowns;
    this.diagnostics.nodes = d.nodes;
    this.diagnostics.extraUnknowns = d.extraUnknowns;
    this.diagnostics.singular = d.singular;
    this.diagnostics.gminApplied = d.gminApplied;
    this.diagnostics.residual = d.residual;
    this.diagnostics.powerBalance = d.powerBalance;

    state.t = tNext;
    for (let n = 0; n < rows.length; n++) {
      state.vPrev[n] = solution.elements[n].voltage;
      state.iPrev[n] = solution.elements[n].current;
    }
    state.solution = solution;
    return solution;
  }

  /** `steps` fixed steps of `dt`. Returns the final solution. */
  integrate(state: TransientState, dt: number, steps: number): CircuitSolution {
    if (!Number.isInteger(steps) || steps < 0) {
      throw new Error(`CircuitSolver.integrate: steps must be a non-negative integer, got ${steps}`);
    }
    for (let s = 0; s < steps; s++) this.step(state, dt);
    return state.solution;
  }
}

// ---------------------------------------------------------------------------
// AC analysis
// ---------------------------------------------------------------------------

export interface ACElementResult {
  index: number;
  id?: string;
  kind: ElementKind;
  /** Phasor `v_a − v_b`. */
  voltage: Complex;
  /** Phasor current `a → b`. */
  current: Complex;
  /** `|v| / |i|`, ohms. `Infinity` when the element carries no current. */
  impedance: number;
}

export interface ACSolution {
  omega: number;
  /** Node phasors by name, ground at 0. */
  voltages: Record<string, Complex>;
  elements: ACElementResult[];
  byId: Record<string, ACElementResult>;
  diagnostics: SolveDiagnostics;
}

/** Complex stamp, mirroring `Stamp` but with an admittance instead of a conductance. */
type ACStamp =
  | { t: 'open' }
  | { t: 'y'; y: Complex }
  | { t: 'v'; value: Complex }
  | { t: 'i'; value: Complex }
  | { t: 'vccs'; gm: number; cp: number; cm: number }
  | { t: 'vcvs'; gain: number; cp: number; cm: number };

interface ACResolved {
  el: CircuitElement;
  a: number;
  b: number;
  stamp: ACStamp;
  extra: number;
}

function acPhasor(el: VoltageSource | CurrentSource): Complex {
  const base = el.kind === 'vsource' ? el.voltage : el.current;
  const mag = el.acMagnitude ?? (typeof base === 'number' ? base : 1);
  const phase = el.acPhase ?? 0;
  return cx(mag * Math.cos(phase), mag * Math.sin(phase));
}

/**
 * Small-signal analysis at one angular frequency.
 *
 * `Y_C = jωC` and `Y_L = 1/(jωL)`, with `ω = 0` special-cased: an inductor's
 * admittance diverges there, so it becomes a 0 V source — the same short that
 * `solveDC` uses, which makes `solveAC(circuit, 0)` agree with `solveDC` on a
 * resistive-plus-reactive circuit instead of returning infinities.
 *
 * Source amplitudes come from `acMagnitude`/`acPhase` when present, otherwise from
 * the DC value; a functional source has no phasor, so it contributes unit amplitude
 * and the caller is expected to say what it meant.
 */
export function solveAC(circuit: Circuit, omega: number): ACSolution {
  if (!Number.isFinite(omega)) {
    throw new Error(`solveAC: omega must be finite, got ${omega}`);
  }
  const idx = (id: NodeId): number => circuit.nodeIndex.get(String(id)) ?? -1;
  const rows: ACResolved[] = [];

  circuit.elements.forEach((el) => {
    let stamp: ACStamp;
    switch (el.kind) {
      case 'resistor':
        stamp = { t: 'y', y: cx(1 / el.resistance, 0) };
        break;
      case 'switch':
        stamp = { t: 'y', y: cx(1 / switchResistance(el), 0) };
        break;
      case 'vsource':
        stamp = { t: 'v', value: acPhasor(el) };
        break;
      case 'isource':
        stamp = { t: 'i', value: acPhasor(el) };
        break;
      case 'capacitor':
        stamp = { t: 'y', y: cx(0, omega * el.capacitance) };
        break;
      case 'inductor':
        stamp =
          omega === 0
            ? { t: 'v', value: cx(0, 0) }
            : { t: 'y', y: cx(0, -1 / (omega * el.inductance)) };
        break;
      case 'vccs':
        stamp = { t: 'vccs', gm: el.transconductance, cp: idx(el.ctrlPlus), cm: idx(el.ctrlMinus) };
        break;
      case 'vcvs':
        stamp = { t: 'vcvs', gain: el.gain, cp: idx(el.ctrlPlus), cm: idx(el.ctrlMinus) };
        break;
    }
    rows.push({ el, a: idx(el.a), b: idx(el.b), stamp, extra: -1 });
  });

  let extras = 0;
  for (const r of rows) {
    if (r.stamp.t === 'v' || r.stamp.t === 'vcvs') r.extra = extras++;
  }

  const nodes = circuit.nodeNames.length;
  const n = nodes + extras;

  // Complex system, held as separate real and imaginary matrices.
  const build = (gmin: number): { Gr: Matrix; Gi: Matrix; br: Vector; bi: Vector } => {
    const Gr = zerosMatrix(n, n);
    const Gi = zerosMatrix(n, n);
    const br = new Array<number>(n).fill(0);
    const bi = new Array<number>(n).fill(0);

    const y2 = (p: number, q: number, y: Complex): void => {
      if (p >= 0) {
        Gr[p][p] += y.re;
        Gi[p][p] += y.im;
      }
      if (q >= 0) {
        Gr[q][q] += y.re;
        Gi[q][q] += y.im;
      }
      if (p >= 0 && q >= 0) {
        Gr[p][q] -= y.re;
        Gi[p][q] -= y.im;
        Gr[q][p] -= y.re;
        Gi[q][p] -= y.im;
      }
    };

    for (let i = 0; i < nodes; i++) Gr[i][i] += gmin;

    for (const r of rows) {
      const { a, b, stamp } = r;
      switch (stamp.t) {
        case 'open':
          break;
        case 'y':
          y2(a, b, stamp.y);
          break;
        case 'i':
          if (a >= 0) {
            br[a] -= stamp.value.re;
            bi[a] -= stamp.value.im;
          }
          if (b >= 0) {
            br[b] += stamp.value.re;
            bi[b] += stamp.value.im;
          }
          break;
        case 'v': {
          const m = nodes + r.extra;
          if (a >= 0) {
            Gr[a][m] += 1;
            Gr[m][a] += 1;
          }
          if (b >= 0) {
            Gr[b][m] -= 1;
            Gr[m][b] -= 1;
          }
          br[m] += stamp.value.re;
          bi[m] += stamp.value.im;
          break;
        }
        case 'vccs':
          if (a >= 0) {
            if (stamp.cp >= 0) Gr[a][stamp.cp] += stamp.gm;
            if (stamp.cm >= 0) Gr[a][stamp.cm] -= stamp.gm;
          }
          if (b >= 0) {
            if (stamp.cp >= 0) Gr[b][stamp.cp] -= stamp.gm;
            if (stamp.cm >= 0) Gr[b][stamp.cm] += stamp.gm;
          }
          break;
        case 'vcvs': {
          const m = nodes + r.extra;
          if (a >= 0) {
            Gr[a][m] += 1;
            Gr[m][a] += 1;
          }
          if (b >= 0) {
            Gr[b][m] -= 1;
            Gr[m][b] -= 1;
          }
          if (stamp.cp >= 0) Gr[m][stamp.cp] -= stamp.gain;
          if (stamp.cm >= 0) Gr[m][stamp.cm] += stamp.gain;
          break;
        }
      }
    }
    return { Gr, Gi, br, bi };
  };

  // `[[Gr, −Gi], [Gi, Gr]] [xr; xi] = [br; bi]` — the real form of the complex
  // system, so `luDecompose`'s pivoting is reused rather than reimplemented.
  const expand = (
    Gr: Matrix,
    Gi: Matrix,
    br: Vector,
    bi: Vector,
  ): { A: Matrix; rhs: Vector } => {
    const A = zerosMatrix(2 * n, 2 * n);
    const rhs = new Array<number>(2 * n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        A[i][j] = Gr[i][j];
        A[i][j + n] = -Gi[i][j];
        A[i + n][j] = Gi[i][j];
        A[i + n][j + n] = Gr[i][j];
      }
      rhs[i] = br[i];
      rhs[i + n] = bi[i];
    }
    return { A, rhs };
  };

  const diagnostics: SolveDiagnostics = {
    unknowns: n,
    nodes,
    extraUnknowns: extras,
    singular: false,
    gminApplied: false,
    residual: 0,
    powerBalance: 0,
  };

  let x: Vector = new Array<number>(2 * n).fill(0);
  if (n > 0) {
    let parts = build(0);
    let { A, rhs } = expand(parts.Gr, parts.Gi, parts.br, parts.bi);
    let lu = luDecompose(A);
    if (lu.singular && circuit.gmin > 0) {
      parts = build(circuit.gmin);
      const patched = expand(parts.Gr, parts.Gi, parts.br, parts.bi);
      A = patched.A;
      rhs = patched.rhs;
      lu = luDecompose(A);
      diagnostics.gminApplied = true;
    }
    if (lu.singular) {
      diagnostics.singular = true;
      diagnostics.residual = NaN;
      x = new Array<number>(2 * n).fill(NaN);
    } else {
      x = luSolve(lu, rhs);
      diagnostics.residual = refineWith(lu, A, rhs, x);
    }
  }

  const phasor = (row: number): Complex => (row < 0 ? cx(0, 0) : cx(x[row], x[row + n]));

  const voltages: Record<string, Complex> = {};
  for (const name of circuit.groundNames) voltages[name] = cx(0, 0);
  for (let i = 0; i < nodes; i++) voltages[circuit.nodeNames[i]] = phasor(i);

  const elements: ACElementResult[] = [];
  const byId: Record<string, ACElementResult> = {};
  rows.forEach((r, index) => {
    const voltage = cSub(phasor(r.a), phasor(r.b));
    let current: Complex;
    switch (r.stamp.t) {
      case 'open':
        current = cx(0, 0);
        break;
      case 'y':
        current = cMul(r.stamp.y, voltage);
        break;
      case 'i':
        current = r.stamp.value;
        break;
      case 'v':
      case 'vcvs':
        current = phasor(nodes + r.extra);
        break;
      case 'vccs':
        current = cMul(
          cx(r.stamp.gm, 0),
          cSub(phasor(r.stamp.cp), phasor(r.stamp.cm)),
        );
        break;
    }
    const im = cAbs(current);
    const res: ACElementResult = {
      index,
      id: r.el.id,
      kind: r.el.kind,
      voltage,
      current,
      impedance: im === 0 ? Infinity : cAbs(voltage) / im,
    };
    elements.push(res);
    if (r.el.id !== undefined) byId[r.el.id] = res;
  });

  return { omega, voltages, elements, byId, diagnostics };
}

/** `solveAC` at each frequency. */
export function acSweep(circuit: Circuit, omegas: ArrayLike<number>): ACSolution[] {
  const out: ACSolution[] = [];
  for (let n = 0; n < omegas.length; n++) out.push(solveAC(circuit, omegas[n]));
  return out;
}

/**
 * `count` geometrically spaced values from `from` to `to`, both inclusive.
 *
 * Geometric rather than linear because a frequency response is read on a log axis,
 * and a linear sweep spends most of its samples on the flat high-frequency tail
 * while stepping straight over a sharp resonance.
 */
export function acLogSpace(from: number, to: number, count: number): number[] {
  if (!(from > 0) || !(to > 0)) {
    throw new Error(`acLogSpace: bounds must be strictly positive, got ${from}..${to}`);
  }
  if (!Number.isInteger(count) || count < 2) {
    throw new Error(`acLogSpace: count must be an integer ≥ 2, got ${count}`);
  }
  const out = new Array<number>(count);
  const r = Math.log(to / from) / (count - 1);
  for (let n = 0; n < count; n++) out[n] = from * Math.exp(r * n);
  out[count - 1] = to;
  return out;
}

/**
 * The sweep entry maximising `metric`.
 *
 * Returns the sampled maximum, not an interpolated one: a resonance peak found
 * between two samples would need a model of the peak shape to locate, and reporting
 * a frequency that was never actually solved for invites the caller to trust it more
 * than the sweep resolution warrants. Refine the sweep instead.
 */
export function acFindPeak(
  sweep: ACSolution[],
  metric: (s: ACSolution) => number,
): { index: number; omega: number; value: number } {
  if (sweep.length === 0) throw new Error('acFindPeak: empty sweep');
  let index = 0;
  let value = -Infinity;
  for (let n = 0; n < sweep.length; n++) {
    const v = metric(sweep[n]);
    if (Number.isFinite(v) && v > value) {
      value = v;
      index = n;
    }
  }
  return { index, omega: sweep[index].omega, value };
}

/** Magnitude and phase of a phasor, for a Bode readout. */
export function acPolar(z: Complex): { magnitude: number; phase: number } {
  return { magnitude: cAbs(z), phase: cArg(z) };
}

/** Transfer function `out/in` between two node phasors. */
export function acTransfer(solution: ACSolution, outNode: NodeId, inNode: NodeId): Complex {
  const vo = solution.voltages[String(outNode)];
  const vi = solution.voltages[String(inNode)];
  if (!vo || !vi) {
    throw new Error(`acTransfer: unknown node "${String(vo ? inNode : outNode)}"`);
  }
  return cDiv(vo, vi);
}

// ---------------------------------------------------------------------------
// Analytic references and audits
// ---------------------------------------------------------------------------

/** Undamped resonant angular frequency `1/√(LC)`, rad/s. */
export function resonantAngularFrequency(L: number, C: number): number {
  return 1 / Math.sqrt(L * C);
}

/** Damping ratio of a series RLC, `ζ = (R/2)√(C/L)`. Under 1 is oscillatory. */
export function seriesDampingRatio(R: number, L: number, C: number): number {
  return (R / 2) * Math.sqrt(C / L);
}

/** Quality factor of a series RLC, `(1/R)√(L/C)`. */
export function seriesQualityFactor(R: number, L: number, C: number): number {
  return (1 / R) * Math.sqrt(L / C);
}

/** Time constants, for a caller that wants to pick a sensible `dt`. */
export function rcTimeConstant(R: number, C: number): number {
  return R * C;
}
export function rlTimeConstant(R: number, L: number): number {
  return L / R;
}

/**
 * Largest violation of KCL over the non-ground nodes, amperes.
 *
 * Independent of the residual: `‖A x − b‖` says the linear algebra was done right,
 * while this re-derives each element's current from the *reported* voltages and
 * currents and sums them per node. A stamp with the wrong sign can produce a
 * perfectly solved system whose reported currents do not balance, and only this
 * catches it.
 *
 * Only the two branch terminals contribute. A controlled source's *control*
 * terminals carry no current — they are voltage sensors — so they are correctly
 * absent here, which is worth stating because their absence looks like an omission.
 */
export function kclResidual(circuit: Circuit, solution: CircuitSolution): number {
  const nodes = circuit.nodeNames.length;
  const sum = new Float64Array(nodes);
  circuit.elements.forEach((el, n) => {
    const i = solution.elements[n].current;
    const a = circuit.nodeIndex.get(String(el.a)) ?? -1;
    const b = circuit.nodeIndex.get(String(el.b)) ?? -1;
    if (a >= 0) sum[a] += i;
    if (b >= 0) sum[b] -= i;
  });
  let worst = 0;
  for (let i = 0; i < nodes; i++) {
    const m = Math.abs(sum[i]);
    if (m > worst) worst = m;
  }
  return worst;
}

/** Total power absorbed by the elements matching `pick`, watts. */
export function totalPower(solution: CircuitSolution, pick?: (e: ElementResult) => boolean): number {
  let sum = 0;
  for (const e of solution.elements) {
    if (!pick || pick(e)) sum += e.power;
  }
  return sum;
}

/** Energy stored in every capacitor, `½Cv²`, joules. */
export function capacitiveEnergy(circuit: Circuit, solution: CircuitSolution): number {
  let sum = 0;
  circuit.elements.forEach((el, n) => {
    if (el.kind === 'capacitor') {
      const v = solution.elements[n].voltage;
      sum += 0.5 * el.capacitance * v * v;
    }
  });
  return sum;
}

/** Energy stored in every inductor, `½Li²`, joules. */
export function inductiveEnergy(circuit: Circuit, solution: CircuitSolution): number {
  let sum = 0;
  circuit.elements.forEach((el, n) => {
    if (el.kind === 'inductor') {
      const i = solution.elements[n].current;
      sum += 0.5 * el.inductance * i * i;
    }
  });
  return sum;
}

/** Total energy in the reactive elements, joules. */
export function storedEnergy(circuit: Circuit, solution: CircuitSolution): number {
  return capacitiveEnergy(circuit, solution) + inductiveEnergy(circuit, solution);
}

/** True when every node voltage and element current is finite. */
export function solutionIsFinite(solution: CircuitSolution): boolean {
  for (let i = 0; i < solution.nodeVoltages.length; i++) {
    if (!Number.isFinite(solution.nodeVoltages[i])) return false;
  }
  for (const e of solution.elements) {
    if (!Number.isFinite(e.voltage) || !Number.isFinite(e.current)) return false;
  }
  return true;
}
