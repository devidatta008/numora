/**
 * Numora — Units & Dimensional Analysis
 *
 * Seven SI base dimensions, a unit parser, SI physical constants, and
 * dimensional inference over an evaluator AST.
 *
 * A dimension is a 7-vector of exponents over the SI base quantities:
 *
 *   index 0 → length            (metre,    m)
 *   index 1 → mass              (kilogram, kg)
 *   index 2 → time              (second,   s)
 *   index 3 → electric current  (ampere,   A)
 *   index 4 → temperature       (kelvin,   K)
 *   index 5 → amount            (mole,     mol)
 *   index 6 → luminous intensity(candela,  cd)
 *
 * So velocity is [1, 0, -1, 0, 0, 0, 0] and energy is [2, 1, -2, 0, 0, 0, 0].
 *
 * Angles (rad, deg) are dimensionless by SI convention; `deg` carries the
 * π/180 conversion factor so `sin(theta deg)` is dimensionally sound.
 */

import type { ASTNode } from './solvers/symbolic/evaluator';

// ─── Dimension Algebra ───────────────────────────────────────────────────────

export type Dimension = readonly [number, number, number, number, number, number, number];

export const BASE_UNIT_SYMBOLS = ['m', 'kg', 's', 'A', 'K', 'mol', 'cd'] as const;
export const BASE_QUANTITY_NAMES = [
  'length', 'mass', 'time', 'current', 'temperature', 'amount', 'luminosity',
] as const;

export const DIMENSIONLESS: Dimension = [0, 0, 0, 0, 0, 0, 0];

/** Build a dimension from the exponents you care about. */
export function dim(parts: {
  m?: number; kg?: number; s?: number; A?: number; K?: number; mol?: number; cd?: number;
}): Dimension {
  return [parts.m ?? 0, parts.kg ?? 0, parts.s ?? 0, parts.A ?? 0, parts.K ?? 0, parts.mol ?? 0, parts.cd ?? 0];
}

export function dimMultiply(a: Dimension, b: Dimension): Dimension {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5], a[6] + b[6]];
}

export function dimDivide(a: Dimension, b: Dimension): Dimension {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4], a[5] - b[5], a[6] - b[6]];
}

export function dimPower(a: Dimension, n: number): Dimension {
  return [a[0] * n, a[1] * n, a[2] * n, a[3] * n, a[4] * n, a[5] * n, a[6] * n];
}

/** Exponents are compared with a tolerance so 1/3 powers survive round-tripping. */
export function dimEquals(a: Dimension, b: Dimension, tol = 1e-9): boolean {
  for (let i = 0; i < 7; i++) {
    if (Math.abs(a[i] - b[i]) > tol) return false;
  }
  return true;
}

export function isDimensionless(a: Dimension, tol = 1e-9): boolean {
  return dimEquals(a, DIMENSIONLESS, tol);
}

/** Human-readable SI form, e.g. `kg·m·s⁻²`. */
export function formatDimension(d: Dimension): string {
  const SUPER: Record<string, string> = {
    '-': '⁻', '.': '·', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
    '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
  };
  const sup = (n: number): string => (n === 1 ? '' : [...String(n)].map((c) => SUPER[c] ?? c).join(''));

  const parts: string[] = [];
  for (let i = 0; i < 7; i++) {
    if (Math.abs(d[i]) > 1e-9) parts.push(BASE_UNIT_SYMBOLS[i] + sup(d[i]));
  }
  return parts.length ? parts.join('·') : 'dimensionless';
}

/** The named physical quantity for a dimension, when there is a common one. */
export function describeDimension(d: Dimension): string {
  for (const [name, qd] of Object.entries(NAMED_DIMENSIONS)) {
    if (dimEquals(d, qd)) return name;
  }
  return formatDimension(d);
}

export const NAMED_DIMENSIONS: Record<string, Dimension> = {
  dimensionless: DIMENSIONLESS,
  length: dim({ m: 1 }),
  area: dim({ m: 2 }),
  volume: dim({ m: 3 }),
  mass: dim({ kg: 1 }),
  time: dim({ s: 1 }),
  frequency: dim({ s: -1 }),
  velocity: dim({ m: 1, s: -1 }),
  acceleration: dim({ m: 1, s: -2 }),
  momentum: dim({ kg: 1, m: 1, s: -1 }),
  force: dim({ kg: 1, m: 1, s: -2 }),
  energy: dim({ kg: 1, m: 2, s: -2 }),
  power: dim({ kg: 1, m: 2, s: -3 }),
  pressure: dim({ kg: 1, m: -1, s: -2 }),
  density: dim({ kg: 1, m: -3 }),
  charge: dim({ A: 1, s: 1 }),
  voltage: dim({ kg: 1, m: 2, s: -3, A: -1 }),
  current: dim({ A: 1 }),
  resistance: dim({ kg: 1, m: 2, s: -3, A: -2 }),
  capacitance: dim({ kg: -1, m: -2, s: 4, A: 2 }),
  inductance: dim({ kg: 1, m: 2, s: -2, A: -2 }),
  magnetic_field: dim({ kg: 1, s: -2, A: -1 }),
  temperature: dim({ K: 1 }),
  entropy: dim({ kg: 1, m: 2, s: -2, K: -1 }),
  amount: dim({ mol: 1 }),
  angular_velocity: dim({ s: -1 }),
  moment_of_inertia: dim({ kg: 1, m: 2 }),
  torque: dim({ kg: 1, m: 2, s: -2 }),
  spring_constant: dim({ kg: 1, s: -2 }),
  wavenumber: dim({ m: -1 }),
  action: dim({ kg: 1, m: 2, s: -1 }),
};

// ─── Unit Table ──────────────────────────────────────────────────────────────

interface UnitEntry {
  /** Multiply by this to reach SI base units. */
  factor: number;
  dim: Dimension;
  /** Additive offset applied before scaling (only °C and °F need it). */
  offset?: number;
}

const SI_PREFIXES: Record<string, number> = {
  Q: 1e30, R: 1e27, Y: 1e24, Z: 1e21, E: 1e18, P: 1e15, T: 1e12, G: 1e9,
  M: 1e6, k: 1e3, h: 1e2, da: 1e1,
  d: 1e-1, c: 1e-2, m: 1e-3, u: 1e-6, µ: 1e-6, μ: 1e-6, n: 1e-9,
  p: 1e-12, f: 1e-15, a: 1e-18, z: 1e-21, y: 1e-24, r: 1e-27, q: 1e-30,
};

const UNITS: Record<string, UnitEntry> = {
  // Base
  m: { factor: 1, dim: dim({ m: 1 }) },
  metre: { factor: 1, dim: dim({ m: 1 }) },
  meter: { factor: 1, dim: dim({ m: 1 }) },
  g: { factor: 1e-3, dim: dim({ kg: 1 }) },
  gram: { factor: 1e-3, dim: dim({ kg: 1 }) },
  kg: { factor: 1, dim: dim({ kg: 1 }) },
  s: { factor: 1, dim: dim({ s: 1 }) },
  sec: { factor: 1, dim: dim({ s: 1 }) },
  second: { factor: 1, dim: dim({ s: 1 }) },
  A: { factor: 1, dim: dim({ A: 1 }) },
  amp: { factor: 1, dim: dim({ A: 1 }) },
  ampere: { factor: 1, dim: dim({ A: 1 }) },
  K: { factor: 1, dim: dim({ K: 1 }) },
  kelvin: { factor: 1, dim: dim({ K: 1 }) },
  mol: { factor: 1, dim: dim({ mol: 1 }) },
  mole: { factor: 1, dim: dim({ mol: 1 }) },
  cd: { factor: 1, dim: dim({ cd: 1 }) },
  candela: { factor: 1, dim: dim({ cd: 1 }) },

  // Dimensionless / angle / count
  rad: { factor: 1, dim: DIMENSIONLESS },
  radian: { factor: 1, dim: DIMENSIONLESS },
  sr: { factor: 1, dim: DIMENSIONLESS },
  deg: { factor: Math.PI / 180, dim: DIMENSIONLESS },
  degree: { factor: Math.PI / 180, dim: DIMENSIONLESS },
  '°': { factor: Math.PI / 180, dim: DIMENSIONLESS },
  arcmin: { factor: Math.PI / 10800, dim: DIMENSIONLESS },
  arcsec: { factor: Math.PI / 648000, dim: DIMENSIONLESS },
  turn: { factor: 2 * Math.PI, dim: DIMENSIONLESS },
  rev: { factor: 2 * Math.PI, dim: DIMENSIONLESS },
  '%': { factor: 0.01, dim: DIMENSIONLESS },
  percent: { factor: 0.01, dim: DIMENSIONLESS },
  count: { factor: 1, dim: DIMENSIONLESS },
  unitless: { factor: 1, dim: DIMENSIONLESS },
  dimensionless: { factor: 1, dim: DIMENSIONLESS },

  // Derived SI
  N: { factor: 1, dim: NAMED_DIMENSIONS.force },
  newton: { factor: 1, dim: NAMED_DIMENSIONS.force },
  J: { factor: 1, dim: NAMED_DIMENSIONS.energy },
  joule: { factor: 1, dim: NAMED_DIMENSIONS.energy },
  W: { factor: 1, dim: NAMED_DIMENSIONS.power },
  watt: { factor: 1, dim: NAMED_DIMENSIONS.power },
  Pa: { factor: 1, dim: NAMED_DIMENSIONS.pressure },
  pascal: { factor: 1, dim: NAMED_DIMENSIONS.pressure },
  Hz: { factor: 1, dim: dim({ s: -1 }) },
  hertz: { factor: 1, dim: dim({ s: -1 }) },
  C: { factor: 1, dim: NAMED_DIMENSIONS.charge },
  coulomb: { factor: 1, dim: NAMED_DIMENSIONS.charge },
  V: { factor: 1, dim: NAMED_DIMENSIONS.voltage },
  volt: { factor: 1, dim: NAMED_DIMENSIONS.voltage },
  ohm: { factor: 1, dim: NAMED_DIMENSIONS.resistance },
  Ω: { factor: 1, dim: NAMED_DIMENSIONS.resistance },
  S: { factor: 1, dim: dimPower(NAMED_DIMENSIONS.resistance, -1) },
  siemens: { factor: 1, dim: dimPower(NAMED_DIMENSIONS.resistance, -1) },
  F: { factor: 1, dim: NAMED_DIMENSIONS.capacitance },
  farad: { factor: 1, dim: NAMED_DIMENSIONS.capacitance },
  H: { factor: 1, dim: NAMED_DIMENSIONS.inductance },
  henry: { factor: 1, dim: NAMED_DIMENSIONS.inductance },
  T: { factor: 1, dim: NAMED_DIMENSIONS.magnetic_field },
  tesla: { factor: 1, dim: NAMED_DIMENSIONS.magnetic_field },
  Wb: { factor: 1, dim: dim({ kg: 1, m: 2, s: -2, A: -1 }) },
  weber: { factor: 1, dim: dim({ kg: 1, m: 2, s: -2, A: -1 }) },
  lm: { factor: 1, dim: dim({ cd: 1 }) },
  lx: { factor: 1, dim: dim({ cd: 1, m: -2 }) },
  Bq: { factor: 1, dim: dim({ s: -1 }) },
  Gy: { factor: 1, dim: dim({ m: 2, s: -2 }) },
  Sv: { factor: 1, dim: dim({ m: 2, s: -2 }) },
  kat: { factor: 1, dim: dim({ mol: 1, s: -1 }) },

  // Common non-SI
  L: { factor: 1e-3, dim: dim({ m: 3 }) },
  litre: { factor: 1e-3, dim: dim({ m: 3 }) },
  liter: { factor: 1e-3, dim: dim({ m: 3 }) },
  min: { factor: 60, dim: dim({ s: 1 }) },
  minute: { factor: 60, dim: dim({ s: 1 }) },
  hr: { factor: 3600, dim: dim({ s: 1 }) },
  /**
   * Lowercase `h` is the hour; uppercase `H` is the henry. Both must be listed
   * exactly, because `resolveAtom`'s last resort is a case-insensitive sweep —
   * without this entry `h` falls through to `H` and `km/h` parses as "kilometre
   * per henry", which is dimensionally absurd and silently wrong.
   */
  h: { factor: 3600, dim: dim({ s: 1 }) },
  hour: { factor: 3600, dim: dim({ s: 1 }) },
  day: { factor: 86400, dim: dim({ s: 1 }) },
  yr: { factor: 3.15576e7, dim: dim({ s: 1 }) },
  year: { factor: 3.15576e7, dim: dim({ s: 1 }) },
  eV: { factor: 1.602176634e-19, dim: NAMED_DIMENSIONS.energy },
  cal: { factor: 4.184, dim: NAMED_DIMENSIONS.energy },
  kWh: { factor: 3.6e6, dim: NAMED_DIMENSIONS.energy },
  erg: { factor: 1e-7, dim: NAMED_DIMENSIONS.energy },
  dyn: { factor: 1e-5, dim: NAMED_DIMENSIONS.force },
  bar: { factor: 1e5, dim: NAMED_DIMENSIONS.pressure },
  atm: { factor: 101325, dim: NAMED_DIMENSIONS.pressure },
  torr: { factor: 101325 / 760, dim: NAMED_DIMENSIONS.pressure },
  mmHg: { factor: 133.322387415, dim: NAMED_DIMENSIONS.pressure },
  psi: { factor: 6894.757293168, dim: NAMED_DIMENSIONS.pressure },
  G_gauss: { factor: 1e-4, dim: NAMED_DIMENSIONS.magnetic_field },
  angstrom: { factor: 1e-10, dim: dim({ m: 1 }) },
  'Å': { factor: 1e-10, dim: dim({ m: 1 }) },
  AU: { factor: 1.495978707e11, dim: dim({ m: 1 }) },
  au: { factor: 1.495978707e11, dim: dim({ m: 1 }) },
  ly: { factor: 9.4607304725808e15, dim: dim({ m: 1 }) },
  pc: { factor: 3.0856775814913673e16, dim: dim({ m: 1 }) },
  in: { factor: 0.0254, dim: dim({ m: 1 }) },
  ft: { factor: 0.3048, dim: dim({ m: 1 }) },
  mi: { factor: 1609.344, dim: dim({ m: 1 }) },
  mile: { factor: 1609.344, dim: dim({ m: 1 }) },
  lb: { factor: 0.45359237, dim: dim({ kg: 1 }) },
  amu: { factor: 1.66053906660e-27, dim: dim({ kg: 1 }) },
  u_amu: { factor: 1.66053906660e-27, dim: dim({ kg: 1 }) },
  Da: { factor: 1.66053906660e-27, dim: dim({ kg: 1 }) },
  rpm: { factor: (2 * Math.PI) / 60, dim: dim({ s: -1 }) },
  hp: { factor: 745.6998715822702, dim: NAMED_DIMENSIONS.power },

  // Offset temperature scales
  degC: { factor: 1, offset: 273.15, dim: dim({ K: 1 }) },
  '°C': { factor: 1, offset: 273.15, dim: dim({ K: 1 }) },
  celsius: { factor: 1, offset: 273.15, dim: dim({ K: 1 }) },
  degF: { factor: 5 / 9, offset: 459.67, dim: dim({ K: 1 }) },
  '°F': { factor: 5 / 9, offset: 459.67, dim: dim({ K: 1 }) },
};

/** Units whose symbol must never be split into prefix + unit. */
const NO_PREFIX = new Set(['min', 'mol', 'mole', 'deg', 'degree', 'degC', 'degF', 'rad', 'radian', 'kg', 'day', 'in', 'mmHg', 'atm', 'amu', 'Da', 'au', 'AU']);

// ─── Unit Parser ─────────────────────────────────────────────────────────────

export interface ParsedUnit {
  /** Multiply a value in this unit by `factor` (after adding `offset`) for SI. */
  factor: number;
  offset: number;
  dim: Dimension;
  /** The input string, normalised. */
  source: string;
}

/** Resolve a single unit atom, trying an exact match before prefix splitting. */
function resolveAtom(sym: string): UnitEntry | null {
  const exact = UNITS[sym];
  if (exact) return exact;

  if (!NO_PREFIX.has(sym)) {
    // Longest prefix first so `da` beats `d`.
    for (const plen of [2, 1]) {
      if (sym.length <= plen) continue;
      const prefix = sym.slice(0, plen);
      const scale = SI_PREFIXES[prefix];
      if (scale === undefined) continue;
      const rest = sym.slice(plen);
      if (NO_PREFIX.has(rest) && rest !== 'kg' && rest !== 'mol') continue;
      const base = UNITS[rest];
      if (base && base.offset === undefined) {
        return { factor: base.factor * scale, dim: base.dim };
      }
    }
  }

  // Case-insensitive last resort (handles `HZ`, `newton` vs `Newton`)
  const lower = sym.toLowerCase();
  for (const key of Object.keys(UNITS)) {
    if (key.toLowerCase() === lower) return UNITS[key];
  }
  return null;
}

interface UnitToken {
  type: 'atom' | 'op' | 'num' | 'lparen' | 'rparen';
  value: string;
}

function tokenizeUnit(input: string): UnitToken[] | null {
  const tokens: UnitToken[] = [];
  let i = 0;
  const s = input;

  while (i < s.length) {
    const ch = s[i];

    if (/\s/.test(ch)) {
      // Whitespace between atoms means multiplication (`kg m/s^2`).
      const prev = tokens[tokens.length - 1];
      if (prev && (prev.type === 'atom' || prev.type === 'rparen' || prev.type === 'num')) {
        tokens.push({ type: 'op', value: '*' });
      }
      i++;
      continue;
    }

    if (ch === '*' || ch === '·' || ch === '⋅' || ch === '.') { tokens.push({ type: 'op', value: '*' }); i++; continue; }
    if (ch === '/') { tokens.push({ type: 'op', value: '/' }); i++; continue; }
    if (ch === '^') { tokens.push({ type: 'op', value: '^' }); i++; continue; }
    if (ch === '(') { tokens.push({ type: 'lparen', value: '(' }); i++; continue; }
    if (ch === ')') { tokens.push({ type: 'rparen', value: ')' }); i++; continue; }

    if (/[0-9]/.test(ch) || (ch === '-' && /[0-9]/.test(s[i + 1] ?? ''))) {
      let num = ch;
      i++;
      while (i < s.length && /[0-9.]/.test(s[i])) num += s[i++];
      tokens.push({ type: 'num', value: num });
      continue;
    }

    // Unicode superscript exponent, e.g. `s²`
    const SUPER_DIGITS: Record<string, string> = {
      '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
      '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
    };
    if (ch === '⁻' || SUPER_DIGITS[ch]) {
      let exp = ch === '⁻' ? '-' : SUPER_DIGITS[ch];
      i++;
      while (i < s.length && SUPER_DIGITS[s[i]]) exp += SUPER_DIGITS[s[i++]];
      tokens.push({ type: 'op', value: '^' });
      tokens.push({ type: 'num', value: exp });
      continue;
    }

    if (/[\p{L}%°Ω]/u.test(ch)) {
      let atom = '';
      while (i < s.length && /[\p{L}%°Ω_]/u.test(s[i])) atom += s[i++];
      const prev = tokens[tokens.length - 1];
      if (prev && (prev.type === 'atom' || prev.type === 'rparen' || prev.type === 'num')) {
        tokens.push({ type: 'op', value: '*' });
      }
      tokens.push({ type: 'atom', value: atom });
      continue;
    }

    return null; // unrecognised character
  }

  return tokens;
}

/**
 * Parse a unit string into an SI conversion factor and a dimension vector.
 * Returns `null` if any atom is unrecognised — callers should treat that as
 * "unknown unit", not as dimensionless.
 *
 * @example parseUnit("m/s^2")     // { factor: 1, dim: [1,0,-2,0,0,0,0] }
 * @example parseUnit("km/hr")     // { factor: 0.2777…, dim: [1,0,-1,0,0,0,0] }
 * @example parseUnit("kg·m²/s²")  // energy
 */
export function parseUnit(input: string): ParsedUnit | null {
  const src = (input ?? '').trim();
  if (src === '' || src === '1' || src === '-') {
    return { factor: 1, offset: 0, dim: DIMENSIONLESS, source: src };
  }

  const tokens = tokenizeUnit(src);
  if (!tokens || tokens.length === 0) return null;

  let pos = 0;
  let offset = 0;
  let failed = false;

  const peek = (): UnitToken | undefined => tokens[pos];

  // term := (atom | num | '(' expr ')') ('^' num)?
  const parseTerm = (): { factor: number; dim: Dimension } => {
    const tok = peek();
    let result: { factor: number; dim: Dimension };

    if (!tok) { failed = true; return { factor: 1, dim: DIMENSIONLESS }; }

    if (tok.type === 'lparen') {
      pos++;
      result = parseExpr();
      if (peek()?.type === 'rparen') pos++;
      else failed = true;
    } else if (tok.type === 'num') {
      pos++;
      result = { factor: parseFloat(tok.value), dim: DIMENSIONLESS };
    } else if (tok.type === 'atom') {
      pos++;
      const entry = resolveAtom(tok.value);
      if (!entry) { failed = true; return { factor: 1, dim: DIMENSIONLESS }; }
      if (entry.offset !== undefined) offset = entry.offset;
      result = { factor: entry.factor, dim: entry.dim };
    } else {
      failed = true;
      return { factor: 1, dim: DIMENSIONLESS };
    }

    const next = peek();
    if (next && next.type === 'op' && next.value === '^') {
      pos++;
      const expTok = peek();
      if (!expTok || expTok.type !== 'num') { failed = true; return result; }
      pos++;
      const e = parseFloat(expTok.value);
      return { factor: Math.pow(result.factor, e), dim: dimPower(result.dim, e) };
    }
    return result;
  };

  // expr := term (('*' | '/') term)*   — left-associative, so J/kg/K works
  const parseExpr = (): { factor: number; dim: Dimension } => {
    let acc = parseTerm();
    for (;;) {
      const tok = peek();
      if (!tok || tok.type !== 'op' || (tok.value !== '*' && tok.value !== '/')) return acc;
      pos++;
      const rhs = parseTerm();
      acc = tok.value === '*'
        ? { factor: acc.factor * rhs.factor, dim: dimMultiply(acc.dim, rhs.dim) }
        : { factor: acc.factor / rhs.factor, dim: dimDivide(acc.dim, rhs.dim) };
    }
  };

  const out = parseExpr();
  if (failed || pos !== tokens.length) return null;
  return { factor: out.factor, offset, dim: out.dim, source: src };
}

/** Convert a value between two unit strings. Returns NaN if incompatible. */
export function convert(value: number, from: string, to: string): number {
  const a = parseUnit(from);
  const b = parseUnit(to);
  if (!a || !b || !dimEquals(a.dim, b.dim)) return NaN;
  const si = (value + a.offset) * a.factor;
  return si / b.factor - b.offset;
}

/** The dimension of a unit string, or null when the unit is unrecognised. */
export function dimensionOfUnit(unit: string): Dimension | null {
  return parseUnit(unit)?.dim ?? null;
}

// ─── Physical Constants ──────────────────────────────────────────────────────

export interface PhysicalConstant {
  value: number;
  unit: string;
  dim: Dimension;
  label: string;
}

function pc(value: number, unit: string, label: string): PhysicalConstant {
  return { value, unit, dim: dimensionOfUnit(unit) ?? DIMENSIONLESS, label };
}

/**
 * SI physical constants, exposed to the formula evaluator as read-only symbols.
 *
 * Deliberately no single-letter keys: `c`, `e`, `h`, `G`, `k`, `R` and `T` are
 * all far more likely to be a spec's own variable (damping, restitution,
 * height, shear modulus, spring constant, resistance, period) than the
 * constant. Spec parameters always shadow these anyway, but a silently wrong
 * 3×10⁸ is worse than an explicit unresolved-symbol diagnostic.
 */
export const PHYSICAL_CONSTANTS: Record<string, PhysicalConstant> = {
  c_light: pc(299792458, 'm/s', 'Speed of light in vacuum'),
  speed_of_light: pc(299792458, 'm/s', 'Speed of light in vacuum'),

  h_planck: pc(6.62607015e-34, 'J*s', 'Planck constant'),
  planck: pc(6.62607015e-34, 'J*s', 'Planck constant'),
  hbar: pc(1.054571817e-34, 'J*s', 'Reduced Planck constant'),

  G_grav: pc(6.6743e-11, 'm^3/(kg*s^2)', 'Newtonian gravitational constant'),
  gravitational_constant: pc(6.6743e-11, 'm^3/(kg*s^2)', 'Newtonian gravitational constant'),
  g_earth: pc(9.80665, 'm/s^2', 'Standard gravity'),
  standard_gravity: pc(9.80665, 'm/s^2', 'Standard gravity'),

  k_B: pc(1.380649e-23, 'J/K', 'Boltzmann constant'),
  boltzmann: pc(1.380649e-23, 'J/K', 'Boltzmann constant'),
  R_gas: pc(8.314462618, 'J/(mol*K)', 'Molar gas constant'),
  gas_constant: pc(8.314462618, 'J/(mol*K)', 'Molar gas constant'),
  N_A: pc(6.02214076e23, '1/mol', 'Avogadro constant'),
  avogadro: pc(6.02214076e23, '1/mol', 'Avogadro constant'),
  sigma_SB: pc(5.670374419e-8, 'W/(m^2*K^4)', 'Stefan–Boltzmann constant'),
  stefan_boltzmann: pc(5.670374419e-8, 'W/(m^2*K^4)', 'Stefan–Boltzmann constant'),

  e_charge: pc(1.602176634e-19, 'C', 'Elementary charge'),
  elementary_charge: pc(1.602176634e-19, 'C', 'Elementary charge'),
  epsilon_0: pc(8.8541878128e-12, 'F/m', 'Vacuum electric permittivity'),
  vacuum_permittivity: pc(8.8541878128e-12, 'F/m', 'Vacuum electric permittivity'),
  mu_0: pc(1.25663706212e-6, 'H/m', 'Vacuum magnetic permeability'),
  vacuum_permeability: pc(1.25663706212e-6, 'H/m', 'Vacuum magnetic permeability'),
  k_coulomb: pc(8.9875517923e9, 'N*m^2/C^2', 'Coulomb constant'),
  coulomb_constant: pc(8.9875517923e9, 'N*m^2/C^2', 'Coulomb constant'),

  m_e: pc(9.1093837015e-31, 'kg', 'Electron mass'),
  electron_mass: pc(9.1093837015e-31, 'kg', 'Electron mass'),
  m_p: pc(1.67262192369e-27, 'kg', 'Proton mass'),
  proton_mass: pc(1.67262192369e-27, 'kg', 'Proton mass'),
  m_n: pc(1.67492749804e-27, 'kg', 'Neutron mass'),
  neutron_mass: pc(1.67492749804e-27, 'kg', 'Neutron mass'),
  amu_kg: pc(1.6605390666e-27, 'kg', 'Atomic mass unit'),

  a_0: pc(5.29177210903e-11, 'm', 'Bohr radius'),
  bohr_radius: pc(5.29177210903e-11, 'm', 'Bohr radius'),
  R_inf: pc(10973731.56816, '1/m', 'Rydberg constant'),
  rydberg: pc(10973731.56816, '1/m', 'Rydberg constant'),
  alpha_fs: pc(7.2973525693e-3, '', 'Fine-structure constant'),
  fine_structure: pc(7.2973525693e-3, '', 'Fine-structure constant'),

  eV_J: pc(1.602176634e-19, 'J', 'Electronvolt in joules'),
  atm_Pa: pc(101325, 'Pa', 'Standard atmosphere in pascals'),
};

// ─── Dimensional Analysis over an AST ────────────────────────────────────────

/** `dim: null` means "could not be determined", which is not an error. */
export interface DimensionResult {
  dim: Dimension | null;
  errors: string[];
}

const OK = (d: Dimension | null): DimensionResult => ({ dim: d, errors: [] });

/** Functions requiring a dimensionless argument and returning dimensionless. */
const TRANSCENDENTAL = new Set([
  'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sec', 'csc', 'cot',
  'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh', 'sinc',
  'exp', 'ln', 'log', 'log10', 'log2', 'erf', 'erfc', 'gamma', 'lngamma',
  'factorial', 'besselj0', 'besselj1', 'binomial', 'heaviside', 'step', 'rect',
  'degrees', 'radians',
]);

/** Functions that pass their argument's dimension straight through. */
const DIM_PRESERVING = new Set(['abs', 'min', 'max', 'clamp', 'lerp', 'hypot', 'norm', 'trunc', 'floor', 'ceil', 'round']);

/** Fold a numeric-only subtree to a constant — needed for `^` exponents. */
function constFold(node: ASTNode): number | null {
  switch (node.type) {
    case 'number':
      return node.value;
    case 'variable':
      if (node.name === 'PI') return Math.PI;
      if (node.name === 'TAU') return 2 * Math.PI;
      if (node.name === 'E') return Math.E;
      return null;
    case 'unary': {
      const v = constFold(node.operand);
      if (v === null) return null;
      return node.op === '-' ? -v : v;
    }
    case 'binary': {
      const l = constFold(node.left);
      const r = constFold(node.right);
      if (l === null || r === null) return null;
      switch (node.op) {
        case '+': return l + r;
        case '-': return l - r;
        case '*': return l * r;
        case '/': return r === 0 ? null : l / r;
        case '^': return Math.pow(l, r);
        default: return null;
      }
    }
    default:
      return null;
  }
}

/**
 * Zero is the additive identity in every dimension, so `t > 0` and `x - 0` are
 * dimensionally sound even though the literal itself is dimensionless.
 */
function isLiteralZero(node: ASTNode): boolean {
  return constFold(node) === 0;
}

/**
 * Infer the dimension of an expression tree.
 *
 * `varDims` maps variable names to dimensions; a name that is absent yields an
 * indeterminate result rather than an error, so a partially annotated spec
 * still gets checked wherever it *can* be checked.
 */
export function dimensionOfAST(
  node: ASTNode,
  varDims: Record<string, Dimension>,
  path = 'expression'
): DimensionResult {
  switch (node.type) {
    case 'number':
      return OK(DIMENSIONLESS);

    case 'variable': {
      const known = varDims[node.name];
      if (known) return OK(known);
      const constant = PHYSICAL_CONSTANTS[node.name];
      if (constant) return OK(constant.dim);
      if (node.name === 'PI' || node.name === 'TAU' || node.name === 'E' || node.name === 'DEG' || node.name === 'RAD') {
        return OK(DIMENSIONLESS);
      }
      return OK(null); // unknown → indeterminate, not an error
    }

    case 'unary': {
      const inner = dimensionOfAST(node.operand, varDims, path);
      if (node.op === '!') return { dim: DIMENSIONLESS, errors: inner.errors };
      return inner;
    }

    case 'ternary': {
      const c = dimensionOfAST(node.cond, varDims, path);
      const a = dimensionOfAST(node.then, varDims, path);
      const b = dimensionOfAST(node.else, varDims, path);
      const errors = [...c.errors, ...a.errors, ...b.errors];
      if (a.dim && b.dim && !dimEquals(a.dim, b.dim)) {
        errors.push(
          `${path}: the two branches of the conditional have different dimensions ` +
          `(${formatDimension(a.dim)} vs ${formatDimension(b.dim)})`
        );
      }
      return { dim: a.dim ?? b.dim, errors };
    }

    case 'binary': {
      const l = dimensionOfAST(node.left, varDims, path);
      const r = dimensionOfAST(node.right, varDims, path);
      const errors = [...l.errors, ...r.errors];
      const zeroOperand = isLiteralZero(node.left) || isLiteralZero(node.right);

      switch (node.op) {
        case '+':
        case '-': {
          if (l.dim && r.dim && !zeroOperand && !dimEquals(l.dim, r.dim)) {
            errors.push(
              `${path}: cannot ${node.op === '+' ? 'add' : 'subtract'} ` +
              `${describeDimension(l.dim)} and ${describeDimension(r.dim)}`
            );
          }
          if (zeroOperand) {
            const nonZero = isLiteralZero(node.left) ? r.dim : l.dim;
            return { dim: nonZero, errors };
          }
          return { dim: l.dim ?? r.dim, errors };
        }
        case '*':
          return { dim: l.dim && r.dim ? dimMultiply(l.dim, r.dim) : null, errors };
        case '/':
          return { dim: l.dim && r.dim ? dimDivide(l.dim, r.dim) : null, errors };
        case '%':
          return { dim: l.dim, errors };
        case '^': {
          if (r.dim && !isDimensionless(r.dim)) {
            errors.push(`${path}: exponent must be dimensionless, got ${describeDimension(r.dim)}`);
          }
          const e = constFold(node.right);
          if (e === null) {
            // Variable exponent: only valid on a dimensionless base.
            if (l.dim && !isDimensionless(l.dim)) {
              errors.push(
                `${path}: a non-constant exponent requires a dimensionless base, got ${describeDimension(l.dim)}`
              );
            }
            return { dim: DIMENSIONLESS, errors };
          }
          return { dim: l.dim ? dimPower(l.dim, e) : null, errors };
        }
        case '<': case '<=': case '>': case '>=': case '==': case '!=': {
          if (l.dim && r.dim && !zeroOperand && !dimEquals(l.dim, r.dim)) {
            errors.push(
              `${path}: cannot compare ${describeDimension(l.dim)} with ${describeDimension(r.dim)}`
            );
          }
          return { dim: DIMENSIONLESS, errors };
        }
        case '&&': case '||':
          return { dim: DIMENSIONLESS, errors };
        default:
          return { dim: null, errors };
      }
    }

    case 'call': {
      const name = node.name.toLowerCase();
      const argResults = node.args.map((a) => dimensionOfAST(a, varDims, path));
      const errors = argResults.flatMap((a) => a.errors);

      if (TRANSCENDENTAL.has(name)) {
        argResults.forEach((a, i) => {
          if (a.dim && !isDimensionless(a.dim)) {
            errors.push(
              `${path}: ${node.name}() needs a dimensionless argument, ` +
              `argument ${i + 1} is ${describeDimension(a.dim)}`
            );
          }
        });
        return { dim: DIMENSIONLESS, errors };
      }

      if (name === 'sqrt') {
        return { dim: argResults[0]?.dim ? dimPower(argResults[0].dim!, 0.5) : null, errors };
      }
      if (name === 'cbrt') {
        return { dim: argResults[0]?.dim ? dimPower(argResults[0].dim!, 1 / 3) : null, errors };
      }
      if (name === 'pow') {
        const e = node.args[1] ? constFold(node.args[1]) : null;
        const base = argResults[0]?.dim ?? null;
        if (e === null) return { dim: DIMENSIONLESS, errors };
        return { dim: base ? dimPower(base, e) : null, errors };
      }
      if (name === 'atan2') {
        const [a, b] = argResults;
        if (a?.dim && b?.dim && !dimEquals(a.dim, b.dim)) {
          errors.push(`${path}: atan2() arguments must share a dimension`);
        }
        return { dim: DIMENSIONLESS, errors };
      }
      if (name === 'sign' || name === 'sgn') {
        return { dim: DIMENSIONLESS, errors };
      }
      if (name === 'mod') {
        return { dim: argResults[0]?.dim ?? null, errors };
      }
      if (DIM_PRESERVING.has(name)) {
        // lerp's third argument is the dimensionless blend factor.
        const relevant = name === 'lerp' ? argResults.slice(0, 2) : argResults;
        const known = relevant.filter((a) => a.dim !== null);
        for (let i = 1; i < known.length; i++) {
          if (!dimEquals(known[0].dim!, known[i].dim!)) {
            errors.push(
              `${path}: ${node.name}() arguments must share a dimension ` +
              `(${describeDimension(known[0].dim!)} vs ${describeDimension(known[i].dim!)})`
            );
            break;
          }
        }
        return { dim: known[0]?.dim ?? null, errors };
      }
      if (name === 'if') {
        const [, a, b] = argResults;
        if (a?.dim && b?.dim && !dimEquals(a.dim, b.dim)) {
          errors.push(`${path}: if() branches have different dimensions`);
        }
        return { dim: a?.dim ?? b?.dim ?? null, errors };
      }
      if (name === 'sum' || name === 'prod' || name === 'product') {
        return { dim: null, errors };
      }
      if (name === 'dot') {
        return { dim: null, errors };
      }

      return { dim: null, errors };
    }

    default:
      return OK(null);
  }
}
