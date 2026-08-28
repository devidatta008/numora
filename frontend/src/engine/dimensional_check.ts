/**
 * Numora — spec-level dimensional and sanity checking.
 *
 * `units.ts` answers "what is the dimension of this expression?". This module
 * answers the question a spec author actually has: **is this spec's physics
 * self-consistent?** It walks a `ConceptSpec` and checks
 *
 *   - each `derived_quantities[i].formula` against that quantity's declared `unit`
 *   - each `validation.dimensional_checks` entry the schema already allows
 *   - each `validation.sanity_ranges` entry against the variable it names
 *   - each variable's `default`/`min`/`max` for internal consistency
 *   - the `model` block's derivatives: `d(state)/dt` must have the dimension of
 *     `state` divided by time, which is the check that catches a missing `/L` or
 *     a stray `g` in a hand-written equation of motion
 *
 * Three decisions shape everything here.
 *
 * **Unknown is not wrong.** A variable with no `unit`, or a unit string the
 * parser does not recognise (`"arbitrary units"`), makes every formula touching
 * it indeterminate. That is reported as `info` and counted in `skipped`, never as
 * an error. A checker that fails every real-world spec is a checker someone turns
 * off, and then it catches nothing at all.
 *
 * **Errors are claims about physics, not about style.** `level: 'error'` means a
 * formula is dimensionally impossible — adding a length to a mass, taking the
 * sine of a velocity, declaring an energy in metres. Those are always bugs.
 * Everything softer is a warning.
 *
 * **Findings name their target.** A report that says "dimension mismatch" is
 * useless; one that says `derived_quantities[2] "KE": declared J (energy) but
 * formula 0.5*m*v gives m·kg·s⁻¹ (momentum)` tells the author, or the LLM repair
 * loop in Phase 5, exactly what to change.
 */

import type { ConceptSpec, ModelSpec, Variable } from '../types/conceptSpec';
import { parseFormula } from './solvers/symbolic/evaluator';
import type { ASTNode } from './solvers/symbolic/evaluator';
import {
  type Dimension,
  dimensionOfUnit,
  dimensionOfAST,
  dimDivide,
  dimEquals,
  formatDimension,
  describeDimension,
  dim,
} from './units';

// ─── Report types ─────────────────────────────────────────────────────────────

export type FindingLevel = 'error' | 'warning' | 'info';

/** Where a finding came from, so a caller can route or filter it. */
export type FindingSource =
  | 'variable'
  | 'derived_quantity'
  | 'dimensional_check'
  | 'sanity_range'
  | 'model_derivative'
  | 'model_invariant'
  | 'conserved_quantity';

export interface DimensionalFinding {
  level: FindingLevel;
  source: FindingSource;
  /** Human-readable locator, e.g. `derived_quantities[2] "KE"`. */
  target: string;
  message: string;
  /** Formatted dimension that was declared, when the finding is a mismatch. */
  expected?: string;
  /** Formatted dimension the formula actually produced. */
  actual?: string;
}

export interface DimensionalReport {
  findings: DimensionalFinding[];
  /** Formulas whose dimension was fully determined and compared. */
  checked: number;
  /** Formulas that could not be checked — missing or unrecognised units. */
  skipped: number;
  /** True when nothing rose to `error`. Warnings and info do not fail a spec. */
  ok: boolean;
}

/** The dimension of every symbol the checker could resolve, for reuse. */
export interface SymbolDimensions {
  dims: Record<string, Dimension>;
  /** Symbols that exist but whose dimension is unknown. */
  unresolved: string[];
}

const TIME: Dimension = dim({ s: 1 });

// ─── Symbol table ─────────────────────────────────────────────────────────────

/**
 * Unit strings that mean "this quantity has no unit I can check".
 *
 * Distinguished from an unparseable unit because they are a deliberate authorial
 * statement, not a typo, and so should not be reported even as info.
 */
const EXPLICITLY_UNITLESS = new Set([
  '', '-', '—', 'n/a', 'na', 'none', 'arb', 'arb.', 'arbitrary', 'arbitrary units',
  'a.u.', 'au.', 'arb. units', 'unitless', 'dimensionless', 'count', 'counts', '#',
]);

function isExplicitlyUnitless(unit: string | undefined): boolean {
  return unit === undefined || EXPLICITLY_UNITLESS.has(unit.trim().toLowerCase());
}

/**
 * Build the symbol → dimension map that every formula is checked against.
 *
 * Both `variables` and `derived_quantities` contribute, because a derived
 * quantity is a legitimate input to a later one (`KE` in terms of `v`, `v` in
 * terms of `omega`), and dropping them would make half of a chained spec
 * unresolvable. `t` is seeded as a time unless the spec redefines it, since
 * essentially every time-dependent formula uses it and no spec declares it.
 */
export function collectSymbolDimensions(spec: ConceptSpec): SymbolDimensions {
  const dims: Record<string, Dimension> = { t: TIME, time: TIME };
  const unresolved: string[] = [];

  const add = (id: string | undefined, unit: string | undefined) => {
    if (!id) return;
    if (isExplicitlyUnitless(unit)) {
      // An unlabelled quantity is genuinely unknown, not dimensionless: assuming
      // dimensionless would turn every missing annotation into a false error.
      unresolved.push(id);
      return;
    }
    const d = dimensionOfUnit(unit!);
    if (d) dims[id] = d;
    else unresolved.push(id);
  };

  for (const v of spec.variables ?? []) {
    add(v.id, v.unit);
    if (v.symbol && v.symbol !== v.id && dims[v.id]) dims[v.symbol] = dims[v.id];
  }
  for (const q of spec.derived_quantities ?? []) {
    add(q.id, q.unit);
    if (q.symbol && q.symbol !== q.id && dims[q.id]) dims[q.symbol] = dims[q.id];
  }

  return { dims, unresolved };
}

// ─── Formula checking ─────────────────────────────────────────────────────────

interface FormulaVerdict {
  /** null when the dimension could not be determined. */
  dim: Dimension | null;
  /** Internal inconsistencies found while inferring, e.g. `m + v`. */
  errors: string[];
  /** True when the formula could not even be parsed. */
  unparseable: boolean;
  /**
   * True when the formula is a bare numeric expression with no symbols in it.
   *
   * This is how specs declare constants — `{id: 'G', formula: '6.674e-11',
   * unit: 'm^3/(kg*s^2)'}`. The number carries no dimensional information of its
   * own, so the declared unit is an *annotation* rather than a claim that could
   * contradict it. Without this distinction every physical constant in every spec
   * would be reported as "declared m³·kg⁻¹·s⁻² but evaluates to dimensionless",
   * which is both wrong and loud enough to drown the real findings.
   */
  literal: boolean;
}

/** True when a tree contains only numbers and operations on them. */
function isNumericLiteral(node: ASTNode): boolean {
  switch (node.type) {
    case 'number': return true;
    case 'variable': return false;
    case 'unary': return isNumericLiteral(node.operand);
    case 'binary': return isNumericLiteral(node.left) && isNumericLiteral(node.right);
    case 'ternary':
      return isNumericLiteral(node.cond) && isNumericLiteral(node.then) && isNumericLiteral(node.else);
    case 'call': return node.args.every(isNumericLiteral);
    default: return false;
  }
}

function inferDimension(formula: string, dims: Record<string, Dimension>): FormulaVerdict {
  let ast;
  try {
    ast = parseFormula(formula);
  } catch (e) {
    return {
      dim: null,
      errors: [e instanceof Error ? e.message : String(e)],
      unparseable: true,
      literal: false,
    };
  }
  const r = dimensionOfAST(ast, dims);
  return { dim: r.dim, errors: r.errors, unparseable: false, literal: isNumericLiteral(ast) };
}


/**
 * Compare an expression's inferred dimension against a declared unit.
 *
 * Returns the findings and whether the comparison actually happened, because the
 * report's `checked`/`skipped` counts are the honest measure of how much a spec
 * was verified — a report of "0 errors" over 12 skipped formulas means nothing,
 * and a caller needs to be able to tell the two apart.
 */
function compareToUnit(
  formula: string,
  declaredUnit: string | undefined,
  dims: Record<string, Dimension>,
  source: FindingSource,
  target: string,
): { findings: DimensionalFinding[]; compared: boolean } {
  const findings: DimensionalFinding[] = [];
  const verdict = inferDimension(formula, dims);

  if (verdict.unparseable) {
    findings.push({
      level: 'error', source, target,
      message: `formula "${formula}" does not parse: ${verdict.errors[0]}`,
    });
    return { findings, compared: false };
  }

  // Internal inconsistencies are errors regardless of the declared unit: adding
  // a length to a mass is wrong no matter what the result was supposed to be.
  for (const e of verdict.errors) {
    findings.push({
      level: 'error', source, target,
      message: e.replace(/^expression: /, ''),
    });
  }

  if (isExplicitlyUnitless(declaredUnit)) {
    return { findings, compared: false };
  }
  const declared = dimensionOfUnit(declaredUnit!);
  if (!declared) {
    findings.push({
      level: 'warning', source, target,
      message: `unit "${declaredUnit}" is not recognised, so its formula could not be checked`,
    });
    return { findings, compared: false };
  }
  if (verdict.dim === null) {
    findings.push({
      level: 'info', source, target,
      message: `formula "${formula}" has an indeterminate dimension (an input's unit is missing or unrecognised)`,
    });
    return { findings, compared: false };
  }

  // A bare number takes the unit it is given; there is nothing to compare.
  if (verdict.literal) {
    return { findings, compared: false };
  }

  if (!dimEquals(declared, verdict.dim)) {
    findings.push({
      level: 'error', source, target,
      expected: formatDimension(declared),
      actual: formatDimension(verdict.dim),
      message: `declared ${declaredUnit} (${describeDimension(declared)}) but "${formula}" `
        + `evaluates to ${formatDimension(verdict.dim)} (${describeDimension(verdict.dim)})`,
    });
  }
  return { findings, compared: true };
}

// ─── validation.dimensional_checks ────────────────────────────────────────────

/**
 * Normalise one `validation.dimensional_checks` entry.
 *
 * The schema declares this array as `items: {}` — anything goes — and specs in
 * the wild carry both `{expression, expected_unit}` objects and shorthand
 * strings. Three separators are accepted for the string form; anything else is
 * reported as unusable rather than guessed at, because a check the author
 * believes is running and is not is worse than no check.
 */
function parseDimensionalCheck(entry: unknown): { expression: string; unit: string } | null {
  if (entry && typeof entry === 'object') {
    const o = entry as Record<string, unknown>;
    const expression = o.expression ?? o.expr ?? o.formula;
    const unit = o.expected_unit ?? o.unit ?? o.expected;
    if (typeof expression === 'string' && typeof unit === 'string') {
      return { expression, unit };
    }
    return null;
  }
  if (typeof entry === 'string') {
    for (const sep of ['->', '=>', '==', '=', ':']) {
      const at = entry.indexOf(sep);
      if (at > 0) {
        const expression = entry.slice(0, at).trim();
        const unit = entry.slice(at + sep.length).trim();
        if (expression && unit) return { expression, unit };
      }
    }
    const bracket = entry.match(/^(.+?)\s*\[([^\]]+)\]\s*$/);
    if (bracket) return { expression: bracket[1].trim(), unit: bracket[2].trim() };
  }
  return null;
}

// ─── Sanity ranges ────────────────────────────────────────────────────────────

/**
 * `validation.sanity_ranges` in the wild: a `{var: [min, max]}` map, an array of
 * `{variable, min, max}` objects, or `[]`. All three normalise here.
 */
function parseSanityRanges(raw: unknown): { variable: string; min: number; max: number }[] {
  const out: { variable: string; min: number; max: number }[] = [];
  if (!raw) return out;

  if (Array.isArray(raw)) {
    for (const r of raw) {
      if (!r || typeof r !== 'object') continue;
      const o = r as Record<string, unknown>;
      const variable = o.variable ?? o.id ?? o.name;
      if (typeof variable === 'string' && typeof o.min === 'number' && typeof o.max === 'number') {
        out.push({ variable, min: o.min, max: o.max });
      }
    }
    return out;
  }
  if (typeof raw === 'object') {
    for (const [variable, pair] of Object.entries(raw as Record<string, unknown>)) {
      if (Array.isArray(pair) && pair.length === 2
        && typeof pair[0] === 'number' && typeof pair[1] === 'number') {
        out.push({ variable, min: pair[0], max: pair[1] });
      }
    }
  }
  return out;
}

function checkVariable(v: Variable, findings: DimensionalFinding[]): void {
  const target = `variables "${v.id}"`;
  const min = v.min;
  const max = v.max;
  const def = typeof v.default === 'number' ? v.default : Number(v.default);

  // An inverted range is reported alone: with min above max the default cannot
  // help but fall outside it, and three findings from one root cause make a
  // report harder to act on than one.
  const rangeInverted = min !== undefined && max !== undefined && min > max;
  if (rangeInverted) {
    findings.push({
      level: 'error', source: 'variable', target,
      message: `min (${min}) exceeds max (${max}), so the slider has no valid range`,
    });
  }
  if (!Number.isFinite(def)) {
    if (v.control !== 'dropdown' && v.control !== 'toggle') {
      findings.push({
        level: 'warning', source: 'variable', target,
        message: `default "${v.default}" is not numeric but the control is a ${v.control}`,
      });
    }
  } else if (!rangeInverted) {
    if (min !== undefined && def < min) {
      findings.push({
        level: 'error', source: 'variable', target,
        message: `default ${def} is below min ${min}; the control opens outside its own range`,
      });
    }
    if (max !== undefined && def > max) {
      findings.push({
        level: 'error', source: 'variable', target,
        message: `default ${def} is above max ${max}; the control opens outside its own range`,
      });
    }
  }
  if (v.step !== undefined && v.step <= 0) {
    findings.push({
      level: 'error', source: 'variable', target,
      message: `step ${v.step} must be positive`,
    });
  }
  if (v.unit !== undefined && !isExplicitlyUnitless(v.unit) && !dimensionOfUnit(v.unit)) {
    findings.push({
      level: 'warning', source: 'variable', target,
      message: `unit "${v.unit}" is not recognised; formulas using ${v.id} cannot be dimension-checked`,
    });
  }
}

// ─── Model block ──────────────────────────────────────────────────────────────

/**
 * Check a `model` block's equations of motion.
 *
 * The load-bearing rule is `[dx/dt] = [x]/[time]`: a pendulum whose `omega`
 * derivative is written `-g*sin(theta)` instead of `-(g/L)*sin(theta)` is off by
 * a length, and that is invisible in the rendered animation — it just swings at
 * the wrong rate, which looks like a parameter choice. Dimensions catch it.
 *
 * State dimensions come from the params (a state variable usually shares a name
 * with a declared variable) and, failing that, from the initial condition's own
 * dimension, which is what makes `theta`/`omega` pairs checkable in specs that
 * only declare `theta0`.
 */
function checkModel(
  model: ModelSpec,
  dims: Record<string, Dimension>,
  findings: DimensionalFinding[],
): { checked: number; skipped: number } {
  let checked = 0;
  let skipped = 0;

  const derivatives = model.derivatives ?? {};
  const stateNames = model.state ?? Object.keys(derivatives);
  const stateDims: Record<string, Dimension> = { ...dims };

  // A state variable's dimension: its own declaration if it has one, else
  // whatever its initial condition evaluates to.
  for (const name of stateNames) {
    if (stateDims[name]) continue;
    const init = model.initial?.[name];
    if (typeof init === 'string') {
      const v = inferDimension(init, dims);
      if (v.dim) stateDims[name] = v.dim;
    }
  }

  for (const [name, expr] of Object.entries(derivatives)) {
    const target = `model.derivatives["${name}"]`;
    if (typeof expr !== 'string') continue;

    const verdict = inferDimension(expr, stateDims);
    if (verdict.unparseable) {
      findings.push({
        level: 'error', source: 'model_derivative', target,
        message: `does not parse: ${verdict.errors[0]}`,
      });
      skipped++;
      continue;
    }
    for (const e of verdict.errors) {
      findings.push({
        level: 'error', source: 'model_derivative', target,
        message: e.replace(/^expression: /, ''),
      });
    }

    const own = stateDims[name];
    if (!own || !verdict.dim) { skipped++; continue; }

    const expectedRate = dimDivide(own, TIME);
    if (!dimEquals(expectedRate, verdict.dim)) {
      findings.push({
        level: 'error', source: 'model_derivative', target,
        expected: formatDimension(expectedRate),
        actual: formatDimension(verdict.dim),
        message: `d(${name})/dt must be ${formatDimension(expectedRate)} `
          + `(${describeDimension(own)} per time) but "${expr}" is ${formatDimension(verdict.dim)}`,
      });
    }
    checked++;
  }

  // Invariants only need internal consistency — a spec rarely declares the unit
  // of its own energy expression, and demanding one would be noise.
  for (const inv of model.invariants ?? []) {
    const target = `model.invariants["${inv.name}"]`;
    const verdict = inferDimension(inv.expr, stateDims);
    if (verdict.unparseable) {
      findings.push({
        level: 'error', source: 'model_invariant', target,
        message: `does not parse: ${verdict.errors[0]}`,
      });
      continue;
    }
    for (const e of verdict.errors) {
      findings.push({
        level: 'error', source: 'model_invariant', target,
        message: e.replace(/^expression: /, ''),
      });
    }
    if (verdict.dim) checked++; else skipped++;
  }

  return { checked, skipped };
}

// ─── Entry point ──────────────────────────────────────────────────────────────

/**
 * Check a whole spec. Never throws — a malformed spec produces findings, not an
 * exception, because the caller is a validator or a repair loop that needs the
 * diagnosis rather than a stack trace.
 */
export function checkSpecDimensions(spec: ConceptSpec): DimensionalReport {
  const findings: DimensionalFinding[] = [];
  let checked = 0;
  let skipped = 0;

  if (!spec || typeof spec !== 'object') {
    return {
      findings: [{
        level: 'error', source: 'variable', target: '<spec>',
        message: 'spec is not an object',
      }],
      checked: 0, skipped: 0, ok: false,
    };
  }

  const { dims } = collectSymbolDimensions(spec);

  for (const v of spec.variables ?? []) checkVariable(v, findings);

  // ── derived_quantities ──
  const quantities = spec.derived_quantities ?? [];
  for (let i = 0; i < quantities.length; i++) {
    const q = quantities[i];
    if (!q || typeof q.formula !== 'string') {
      findings.push({
        level: 'error', source: 'derived_quantity', target: `derived_quantities[${i}]`,
        message: 'missing a `formula`',
      });
      continue;
    }
    const target = `derived_quantities[${i}] "${q.id ?? q.symbol ?? '?'}"`;
    const r = compareToUnit(q.formula, q.unit, dims, 'derived_quantity', target);
    findings.push(...r.findings);
    if (r.compared) checked++; else skipped++;
  }

  // ── validation.dimensional_checks ──
  const raw = (spec.validation ?? {}) as Record<string, unknown>;
  const declaredChecks = Array.isArray(raw.dimensional_checks) ? raw.dimensional_checks : [];
  for (let i = 0; i < declaredChecks.length; i++) {
    const target = `validation.dimensional_checks[${i}]`;
    const parsed = parseDimensionalCheck(declaredChecks[i]);
    if (!parsed) {
      findings.push({
        level: 'warning', source: 'dimensional_check', target,
        message: 'unreadable; expected {expression, expected_unit} or "expr = unit"',
      });
      skipped++;
      continue;
    }
    const r = compareToUnit(parsed.expression, parsed.unit, dims, 'dimensional_check', target);
    findings.push(...r.findings);
    if (r.compared) checked++; else skipped++;
  }

  // ── validation.sanity_ranges ──
  const byId = new Map((spec.variables ?? []).map(v => [v.id, v]));
  for (const range of parseSanityRanges(raw.sanity_ranges)) {
    const target = `validation.sanity_ranges "${range.variable}"`;
    const v = byId.get(range.variable);
    if (!v) {
      // Not an error: a sanity range may name a derived quantity, whose value the
      // checker cannot know statically. It is only wrong if it names nothing.
      const isDerived = (spec.derived_quantities ?? []).some(q => q.id === range.variable);
      findings.push({
        level: isDerived ? 'info' : 'warning', source: 'sanity_range', target,
        message: isDerived
          ? 'names a derived quantity; only checkable at run time'
          : `names "${range.variable}", which is neither a variable nor a derived quantity`,
      });
      continue;
    }
    if (range.min > range.max) {
      findings.push({
        level: 'error', source: 'sanity_range', target,
        message: `min (${range.min}) exceeds max (${range.max})`,
      });
      continue;
    }
    const def = Number(v.default);
    if (Number.isFinite(def) && (def < range.min || def > range.max)) {
      findings.push({
        level: 'error', source: 'sanity_range', target,
        message: `default ${def} lies outside the sanity range [${range.min}, ${range.max}], `
          + 'so the spec is out of bounds before the user touches anything',
      });
    }
    // A control that can be dragged outside the sanity range is a trap: the user
    // reaches an invalid state through the UI the spec itself provides.
    if (v.min !== undefined && v.min < range.min) {
      findings.push({
        level: 'warning', source: 'sanity_range', target,
        message: `slider min ${v.min} is below the sanity minimum ${range.min}`,
      });
    }
    if (v.max !== undefined && v.max > range.max) {
      findings.push({
        level: 'warning', source: 'sanity_range', target,
        message: `slider max ${v.max} is above the sanity maximum ${range.max}`,
      });
    }
  }

  // ── conserved_quantities ──
  const conserved = Array.isArray(raw.conserved_quantities) ? raw.conserved_quantities : [];
  for (const name of conserved) {
    if (typeof name !== 'string') continue;
    const known = (spec.derived_quantities ?? []).some(q => q.id === name || q.symbol === name)
      || (spec.model?.invariants ?? []).some(inv => inv.name === name);
    if (!known) {
      findings.push({
        level: 'warning', source: 'conserved_quantity', target: `validation.conserved_quantities "${name}"`,
        message: `nothing defines "${name}", so its conservation cannot be tracked`,
      });
    }
  }

  // ── model block ──
  if (spec.model) {
    const r = checkModel(spec.model, dims, findings);
    checked += r.checked;
    skipped += r.skipped;
  }

  return {
    findings,
    checked,
    skipped,
    ok: !findings.some(f => f.level === 'error'),
  };
}

/** One-line-per-finding rendering, for a console or an LLM repair prompt. */
export function formatReport(report: DimensionalReport): string {
  if (report.findings.length === 0) {
    return `dimensional check: clean (${report.checked} checked, ${report.skipped} skipped)`;
  }
  const lines = report.findings.map(
    f => `[${f.level}] ${f.target}: ${f.message}`,
  );
  lines.push(
    `— ${report.checked} formula(s) checked, ${report.skipped} skipped, `
    + `${report.findings.filter(f => f.level === 'error').length} error(s)`,
  );
  return lines.join('\n');
}
