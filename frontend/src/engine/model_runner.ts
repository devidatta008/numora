/**
 * Numora — model runner: the declarative `model` block becomes real numerics.
 *
 * This is the hinge the whole engine turns on. Before it, an AI-generated concept
 * had to pre-solve its own physics into pixel formulas of `t` —
 * `"cy": "300 - 200*cos(1.5*t)"` — which is a closed-form answer smuggled into a
 * drawing instruction. It is wrong for anything nonlinear, it cannot bounce, and
 * it cannot conserve anything. After it, the spec declares the *system*:
 *
 *     "model": {
 *       "kind": "ode",
 *       "state": ["theta", "omega"],
 *       "derivatives": { "theta": "omega", "omega": "-(g/L)*sin(theta)" },
 *       "initial": { "theta": "theta0*PI/180", "omega": "0" },
 *       "invariants": [{ "name": "E", "expr": "0.5*m*L^2*omega^2 + m*g*L*(1-cos(theta))" }]
 *     }
 *
 * and a solver integrates it. Render elements then bind to solver state by name
 * (`"center": ["L*sin(theta)", "-L*cos(theta)"]`) because this module injects the
 * resolved state variables into the evaluator's parameter bag.
 *
 * Four decisions worth stating up front.
 *
 * **Integrate once, sample many.** A frame must be O(1). The trajectory is
 * computed to a horizon and cached against a hash of the model *and* the params;
 * each frame interpolates. Scrubbing backwards is free, and dragging a slider
 * recomputes exactly once. This generalizes the pattern that
 * `scenes/projectile_motion_scene.ts` hand-rolled for one scene.
 *
 * **The horizon doubles rather than clamps.** `interpolateState` clamps outside
 * the integrated span, so a scrubber past `t_max` would freeze. Asking for a
 * later time doubles the horizon and recomputes, so playback past the declared
 * end keeps moving at the cost of a logarithmic number of recomputes.
 *
 * **Analytic models are sampled exactly, not interpolated.** They still get a
 * grid — the conservation badge and any plot consumer want one — but
 * `sampleModel` evaluates the closed form at the requested `t`, because
 * interpolating an expression you can just evaluate throws away accuracy for
 * nothing.
 *
 * **Unwired kinds say so.** `kind` admits thirteen values; two are wired here.
 * The rest return `supported: false` with a warning naming the kind, and the
 * caller falls back to its previous behaviour. The blueprint's standing complaint
 * is phantom capability declarations, so an unwired kind must not silently
 * produce a plausible-looking frame of zeroes.
 */

import {
  type ASTNode,
  type CompiledFormula,
  compile,
  evaluateAST,
  parseFormula,
} from './solvers/symbolic/evaluator';
import {
  type DerivativeFunction,
  type OdeEvent,
  clampReflect,
  integrateOde,
  interpolateState,
  invariantDrift,
  invariantOverTrajectory,
  reflect,
  setComponent,
} from './solvers/ode';
import type {
  ModelEventAction,
  ModelEventSpec,
  ModelInvariantSpec,
  ModelKind,
  ModelSpec,
} from '../types/conceptSpec';

// The spec-facing shapes live in `types/conceptSpec.ts` alongside the rest of the
// contract the backend and the schema share; they are re-exported here so a
// consumer of the runner does not need two imports.
export type { ModelEventAction, ModelEventSpec, ModelInvariantSpec, ModelKind, ModelSpec };

// ---------------------------------------------------------------------------
// Run surface
// ---------------------------------------------------------------------------

/** Kinds this module integrates today. Anything else reports `supported: false`. */
export const SUPPORTED_MODEL_KINDS: readonly ModelKind[] = ['ode', 'analytic'];

export function isModelKindSupported(kind: string): boolean {
  return (SUPPORTED_MODEL_KINDS as readonly string[]).includes(kind);
}

export interface ModelEventRecord {
  name: string;
  t: number;
  /** False when the root-find could not refine the crossing time. */
  located: boolean;
}

export interface ModelRun {
  kind: ModelKind;
  /** False when `kind` has no wiring yet; `times`/`states` are then empty. */
  supported: boolean;
  /** Names in state-vector order. Column `i` of `states` is `stateNames[i]`. */
  stateNames: string[];
  /** Strictly increasing sample times. */
  times: number[];
  states: number[][];
  /** Invariant name -> value at every sample time. Feeds the conservation badge. */
  invariantValues: Record<string, number[]>;
  /** Invariant name -> `(max − min) / |first|` over the run. */
  drift: Record<string, number>;
  events: ModelEventRecord[];
  /** True only if integration reached the horizon. */
  completed: boolean;
  terminatedBy: string;
  /** Last integrated time. Sampling beyond this is what triggers a horizon bump. */
  tEnd: number;
  /** Horizon this run was integrated to — part of the cache key. */
  horizon: number;
  /**
   * Non-fatal problems: an uncompilable formula, a missing derivative, an unwired
   * kind. Empty on a clean run. Surfaced rather than thrown, because one bad
   * formula in an AI-generated spec should degrade one variable, not blank a scene.
   */
  warnings: string[];
}

/** One frame's worth of resolved model state, ready for the evaluator. */
export interface ModelFrame {
  /** The time actually sampled, clamped into `[0, tEnd]`. */
  t: number;
  state: Record<string, number>;
  invariants: Record<string, number>;
  /**
   * `params ∪ state ∪ invariants ∪ { t }`. This is the bag render elements bind
   * against, which is what makes `"center": ["L*sin(theta)", ...]` resolve.
   */
  params: Record<string, number>;
  /** Events that have fired at or before `t`. */
  events: ModelEventRecord[];
  run: ModelRun;
}

// ---------------------------------------------------------------------------
// Formula plumbing
// ---------------------------------------------------------------------------

const DEFAULT_HORIZON = 10;
/**
 * Minimum stored samples per run, enforced by capping the integrator's step.
 *
 * This is not a cosmetic knob. An error-controlled integrator optimises accuracy
 * *at* its nodes, and on an easy problem it earns enormous steps — rk45 covers
 * five seconds of free fall in nine samples, every one of them exact. But a frame
 * reads *between* nodes by linear interpolation, and linear interpolation of a
 * parabola across a 0.8 s step is off by `g·h²/8` ≈ 0.8 m: a ball visibly cutting
 * the corner of its own arc.
 *
 * Capping the step also keeps repeated events working. `ode.ts` blacks out a
 * guard for one interval after it fires, so a guard cannot re-trigger on the zero
 * it is still sitting on. With a grown step that blackout interval spanned the
 * ball's entire next flight, and the second bounce was never detected — one
 * bounce, then the ball fell through the floor forever.
 */
const DEFAULT_GRID_SAMPLES = 600;
/** Same bound the evaluator's own AST cache uses; a scene holds one or two models. */
const CACHE_CAPACITY = 32;

function safeCompile(formula: string, warnings: string[], what: string): CompiledFormula | null {
  try {
    return compile(formula);
  } catch (err) {
    warnings.push(`${what}: could not compile "${formula}" (${describe(err)})`);
    return null;
  }
}

function safeParse(formula: string, warnings: string[], what: string): ASTNode | null {
  try {
    return parseFormula(formula);
  } catch (err) {
    warnings.push(`${what}: could not parse "${formula}" (${describe(err)})`);
    return null;
  }
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/**
 * A spec field that may be a literal or a formula over params.
 *
 * Returns `fallback` rather than throwing on anything non-finite: a restitution
 * of `"e"` in a spec that forgot to declare `e` should mean "perfectly elastic",
 * not "no simulation".
 */
function resolveNumber(
  value: string | number | undefined,
  params: Record<string, number>,
  fallback: number,
  warnings: string[],
  what: string,
): number {
  if (value === undefined) return fallback;
  if (typeof value === 'number') return Number.isFinite(value) ? value : fallback;
  const fn = safeCompile(value, warnings, what);
  if (!fn) return fallback;
  const v = fn(params);
  if (!Number.isFinite(v)) {
    warnings.push(`${what}: "${value}" evaluated to ${v}; using ${fallback}`);
    return fallback;
  }
  return v;
}

/** Every bare identifier in an AST — used to guess which state variable a guard watches. */
function collectVariables(node: ASTNode, out: Set<string>): void {
  switch (node.type) {
    case 'variable':
      out.add(node.name);
      return;
    case 'unary':
      collectVariables(node.operand, out);
      return;
    case 'binary':
      collectVariables(node.left, out);
      collectVariables(node.right, out);
      return;
    case 'ternary':
      collectVariables(node.cond, out);
      collectVariables(node.then, out);
      collectVariables(node.else, out);
      return;
    case 'call':
      for (const a of node.args) collectVariables(a, out);
      return;
    default:
      return;
  }
}

const COMPARISON_OPS = new Set(['<', '>', '<=', '>=', '==', '!=']);

interface CompiledGuard {
  /** Signed distance to the condition. Zero exactly on the boundary. */
  eval: (scratch: Record<string, number>) => number;
  direction: 'up' | 'down' | 'any';
  /** Variables on the watched side, for inferring a reflect axis. */
  watched: Set<string>;
  /** Right-hand side when it is a bare number — the wall position. */
  wall: number | null;
}

/**
 * `"y < 0"` becomes a *signed* guard, never a boolean.
 *
 * `ode.ts` root-finds on the guard to place the crossing exactly, and a boolean
 * has no magnitude to root-find on — it would put every bounce at the end of
 * whichever step happened to contain it, which leaks energy visibly within a few
 * seconds. So the comparison is split: `left − right` is the guard, and the
 * operator picks the direction the crossing must go.
 */
function compileGuard(
  when: string,
  fallbackDirection: 'up' | 'down' | 'any',
  warnings: string[],
  what: string,
): CompiledGuard | null {
  const ast = safeParse(when, warnings, what);
  if (!ast) return null;

  if (ast.type === 'binary' && COMPARISON_OPS.has(ast.op)) {
    const { left, right, op } = ast;
    const watched = new Set<string>();
    collectVariables(left, watched);
    // `y < 0` fires as y falls through 0; `y > 0` as it rises. `<=`/`>=` are the
    // same crossing — the boundary itself is a measure-zero instant no integrator
    // lands on exactly, so distinguishing them would be theatre.
    let direction: 'up' | 'down' | 'any' = 'any';
    if (op === '<' || op === '<=') direction = 'down';
    else if (op === '>' || op === '>=') direction = 'up';
    return {
      eval: (scratch) => evaluateAST(left, scratch) - evaluateAST(right, scratch),
      direction,
      watched,
      wall: right.type === 'number' ? right.value : null,
    };
  }

  const watched = new Set<string>();
  collectVariables(ast, watched);
  return {
    eval: (scratch) => evaluateAST(ast, scratch),
    direction: fallbackDirection,
    watched,
    wall: null,
  };
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------

interface CacheEntry {
  run: ModelRun;
  /** State at an arbitrary `t` — interpolated for ODEs, exact for analytic. */
  sampleState: (t: number) => number[];
}

const runCache = new Map<string, CacheEntry>();

/**
 * Cache key over the whole model block, the params, and the horizon.
 *
 * Every param is included, not just the referenced ones. Over-invalidating costs
 * one recompute on an unrelated slider; under-invalidating shows stale physics,
 * which is the failure the cache exists to avoid being blamed for.
 */
export function modelParamHash(
  model: ModelSpec,
  params: Record<string, number>,
  horizon: number,
): string {
  const keys = Object.keys(params).sort();
  const p = keys.map((k) => `${k}=${params[k]}`).join(',');
  return `${stableStringify(model)}|${p}|h=${horizon}`;
}

/** `JSON.stringify` with sorted keys, so key order in a spec cannot bust the cache. */
function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`).join(',')}}`;
}

export function clearModelCache(): void {
  runCache.clear();
}

export function modelCacheSize(): number {
  return runCache.size;
}

function cacheGet(hash: string): CacheEntry | undefined {
  const hit = runCache.get(hash);
  if (hit) {
    // Re-insert so Map iteration order is least-recently-used first.
    runCache.delete(hash);
    runCache.set(hash, hit);
  }
  return hit;
}

function cachePut(hash: string, entry: CacheEntry): void {
  runCache.set(hash, entry);
  while (runCache.size > CACHE_CAPACITY) {
    const oldest = runCache.keys().next();
    if (oldest.done) break;
    runCache.delete(oldest.value);
  }
}

// ---------------------------------------------------------------------------
// Horizon
// ---------------------------------------------------------------------------

/** Declared integration horizon: `model.t_max`, then a param, then 10. */
export function resolveHorizon(model: ModelSpec, params: Record<string, number>): number {
  const warnings: string[] = [];
  const declared = model.t_max;
  if (declared !== undefined) {
    const v = resolveNumber(declared, params, NaN, warnings, 't_max');
    if (Number.isFinite(v) && v > 0) return v;
  }
  for (const key of ['t_max', 'duration', 'total_time']) {
    const v = params[key];
    if (Number.isFinite(v) && v > 0) return v;
  }
  return DEFAULT_HORIZON;
}

/**
 * Smallest doubling of the declared horizon that covers `t`.
 *
 * Doubling rather than "integrate to exactly `t`" keeps the cache key coarse: a
 * scrubber crossing the end triggers one recompute and then has twice the runway,
 * so a long playback pays a logarithmic number of recomputes, not one per frame.
 */
export function horizonFor(base: number, t: number): number {
  if (!Number.isFinite(base) || base <= 0) return DEFAULT_HORIZON;
  if (!Number.isFinite(t) || t <= base) return base;
  let h = base;
  // 40 doublings is 1e12× the base horizon; past that the caller has a bug, and
  // an unbounded loop here would hang the render thread rather than report it.
  for (let i = 0; i < 40 && h < t; i++) h *= 2;
  return h;
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

function unsupportedRun(model: ModelSpec, horizon: number, note: string): ModelRun {
  return {
    kind: model.kind,
    supported: false,
    stateNames: [],
    times: [],
    states: [],
    invariantValues: {},
    drift: {},
    events: [],
    completed: false,
    terminatedBy: 'unsupported_kind',
    tEnd: 0,
    horizon,
    warnings: [note],
  };
}

/**
 * Integrate a model to `horizon`, or return the cached trajectory.
 *
 * Prefer `sampleModel` in a render path; this is the seam for tests and for
 * consumers that want the whole trajectory (plots, drift badges, CSV export).
 */
export function runModel(
  model: ModelSpec,
  params: Record<string, number>,
  horizon?: number,
): ModelRun {
  return runModelEntry(model, params, horizon ?? resolveHorizon(model, params)).run;
}

function runModelEntry(
  model: ModelSpec,
  params: Record<string, number>,
  horizon: number,
): CacheEntry {
  const hash = modelParamHash(model, params, horizon);
  const hit = cacheGet(hash);
  if (hit) return hit;

  const entry =
    model.kind === 'ode'
      ? buildOdeEntry(model, params, horizon)
      : model.kind === 'analytic'
        ? buildAnalyticEntry(model, params, horizon)
        : {
            run: unsupportedRun(
              model,
              horizon,
              `model kind "${model.kind}" is declared in the spec vocabulary but not wired ` +
                `into the model runner yet; wired kinds are ${SUPPORTED_MODEL_KINDS.join(', ')}`,
            ),
            sampleState: () => [],
          };

  cachePut(hash, entry);
  return entry;
}

// ---------------------------------------------------------------------------
// kind: "ode"
// ---------------------------------------------------------------------------

function buildOdeEntry(
  model: ModelSpec,
  params: Record<string, number>,
  horizon: number,
): CacheEntry {
  const warnings: string[] = [];
  const derivatives = model.derivatives ?? {};
  const stateNames = (model.state ?? Object.keys(derivatives)).map((s) => s.trim());
  const n = stateNames.length;

  if (n === 0) {
    return {
      run: unsupportedRun(model, horizon, 'model.kind is "ode" but no state variables were declared'),
      sampleState: () => [],
    };
  }

  const indexOf = new Map<string, number>();
  stateNames.forEach((name, i) => indexOf.set(name, i));

  // Scratch bag, allocated once and mutated per derivative call. An ODE step calls
  // `f` six times; allocating a fresh params object each call is the difference
  // between a smooth scene and a GC sawtooth.
  const scratch: Record<string, number> = { ...params };

  const derivFns: (CompiledFormula | null)[] = stateNames.map((name) => {
    const formula = derivatives[name];
    if (formula === undefined) {
      warnings.push(`no derivative declared for state variable "${name}"; treating it as constant`);
      return null;
    }
    return safeCompile(formula, warnings, `derivatives.${name}`);
  });

  const initialState = stateNames.map((name) => {
    const spec = model.initial?.[name];
    if (spec === undefined) {
      warnings.push(`no initial value declared for "${name}"; starting from 0`);
      return 0;
    }
    return resolveNumber(spec, params, 0, warnings, `initial.${name}`);
  });

  const f: DerivativeFunction = (t, y) => {
    scratch.t = t;
    for (let i = 0; i < n; i++) scratch[stateNames[i]] = y[i];
    const out = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const fn = derivFns[i];
      // A missing derivative holds its variable constant. A *non-finite* one is
      // passed straight through so the integrator terminates with `non_finite`
      // instead of quietly substituting zero and drawing a frozen scene.
      out[i] = fn ? fn(scratch) : 0;
    }
    return out;
  };

  const events = (model.events ?? []).flatMap((spec, i) =>
    compileEvent(spec, i, stateNames, indexOf, derivatives, params, warnings),
  );

  const dt = model.dt === undefined ? undefined : resolveNumber(model.dt, params, 0, warnings, 'dt');
  const gridSamples = Math.max(2, Math.floor(model.samples ?? DEFAULT_GRID_SAMPLES));

  const trajectory = integrateOde(initialState, f, {
    t0: 0,
    t1: horizon,
    dt: dt !== undefined && dt > 0 ? dt : undefined,
    // See DEFAULT_GRID_SAMPLES: the cap is what makes interpolation between stored
    // samples faithful and what keeps a post-event guard blackout short.
    maxDt: horizon / gridSamples,
    integrator: model.integrator ?? 'rk45',
    events: events.length > 0 ? events : undefined,
  });

  const { invariantValues, drift } = evaluateInvariants(
    model,
    trajectory,
    stateNames,
    params,
    warnings,
  );

  const run: ModelRun = {
    kind: 'ode',
    supported: true,
    stateNames,
    times: trajectory.times,
    states: trajectory.states,
    invariantValues,
    drift,
    events: trajectory.events.map((e) => ({ name: e.name, t: e.t, located: e.located })),
    completed: trajectory.completed,
    terminatedBy: trajectory.terminatedBy,
    tEnd: trajectory.times[trajectory.times.length - 1] ?? 0,
    horizon,
    warnings,
  };

  return { run, sampleState: (t) => interpolateState(trajectory, t) };
}

function compileEvent(
  spec: ModelEventSpec,
  index: number,
  stateNames: string[],
  indexOf: Map<string, number>,
  derivatives: Record<string, string>,
  params: Record<string, number>,
  warnings: string[],
): OdeEvent[] {
  const name = spec.name ?? `event_${index}`;
  const what = `events[${index}]${spec.name ? ` (${spec.name})` : ''}`;
  const guard = compileGuard(spec.when, spec.direction ?? 'any', warnings, `${what}.when`);
  if (!guard) return [];

  // The guard is evaluated inside the root-find, so it gets its own scratch bag:
  // sharing the derivative function's would interleave two different state
  // vectors during a bracket search.
  const scratch: Record<string, number> = { ...params };
  const n = stateNames.length;
  const guardFn = (t: number, y: number[]): number => {
    scratch.t = t;
    for (let i = 0; i < n; i++) scratch[stateNames[i]] = y[i];
    return guard.eval(scratch);
  };

  const action: ModelEventAction = spec.action ?? 'observe';
  const direction = spec.direction ?? guard.direction;
  const base: OdeEvent = {
    name,
    guard: guardFn,
    direction,
    cooldown: spec.cooldown === undefined
      ? undefined
      : resolveNumber(spec.cooldown, params, 0, warnings, `${what}.cooldown`),
    maxCount: spec.max_count,
  };

  if (action === 'observe') return [base];
  if (action === 'stop') return [{ ...base, terminal: true }];

  if (action === 'set') {
    const target = spec.target?.trim();
    const idx = target === undefined ? undefined : indexOf.get(target);
    if (idx === undefined) {
      warnings.push(`${what}: action "set" needs a "target" naming a state variable; ignoring`);
      return [base];
    }
    const value = resolveNumber(spec.value, params, 0, warnings, `${what}.value`);
    return [{ ...base, apply: setComponent(idx, value) }];
  }

  // action === 'reflect'
  const positionName = spec.position?.trim() ?? firstStateIn(guard.watched, indexOf);
  const velocityName =
    spec.velocity?.trim() ??
    (positionName === undefined
      ? undefined
      : velocityDrivingPosition(positionName, derivatives, indexOf));

  const velocityIndex = velocityName === undefined ? undefined : indexOf.get(velocityName);
  if (velocityIndex === undefined) {
    warnings.push(
      `${what}: action "reflect" could not work out which state variable is the velocity ` +
        `(add "velocity": "<state name>"); recording the event without changing state`,
    );
    return [base];
  }

  const restitution = resolveNumber(spec.restitution, params, 1, warnings, `${what}.restitution`);
  const positionIndex = positionName === undefined ? undefined : indexOf.get(positionName);

  if (positionIndex === undefined) {
    return [{ ...base, apply: reflect(velocityIndex, restitution) }];
  }

  // Snapping the position back onto the wall costs nothing and removes the slow
  // sink that hundreds of root-find residuals accumulate into.
  const wall = resolveNumber(spec.wall, params, guard.wall ?? 0, warnings, `${what}.wall`);
  return [{ ...base, apply: clampReflect(positionIndex, velocityIndex, wall, restitution) }];
}

function firstStateIn(names: Set<string>, indexOf: Map<string, number>): string | undefined {
  for (const name of names) if (indexOf.has(name)) return name;
  return undefined;
}

/**
 * The state variable `v` such that `d(position)/dt = v`.
 *
 * This is why `"when": "y < 0"` with `"action": "reflect"` works without the spec
 * naming a velocity: in a second-order system written as a first-order pair, the
 * derivative of the guarded coordinate *is* the component to negate.
 */
function velocityDrivingPosition(
  position: string,
  derivatives: Record<string, string>,
  indexOf: Map<string, number>,
): string | undefined {
  const rhs = derivatives[position]?.trim();
  if (rhs && indexOf.has(rhs)) return rhs;
  // `"y": "-vy"` and `"y": "+vy"` are both legitimate sign conventions.
  const stripped = rhs?.replace(/^[+-]\s*/, '');
  if (stripped && indexOf.has(stripped)) return stripped;
  return undefined;
}

// ---------------------------------------------------------------------------
// kind: "analytic"
// ---------------------------------------------------------------------------

function buildAnalyticEntry(
  model: ModelSpec,
  params: Record<string, number>,
  horizon: number,
): CacheEntry {
  const warnings: string[] = [];
  const expressions = model.expressions ?? {};
  const stateNames = (model.state ?? Object.keys(expressions)).map((s) => s.trim());
  const n = stateNames.length;

  if (n === 0) {
    return {
      run: unsupportedRun(
        model,
        horizon,
        'model.kind is "analytic" but no expressions were declared',
      ),
      sampleState: () => [],
    };
  }

  const fns: (CompiledFormula | null)[] = stateNames.map((name) => {
    const formula = expressions[name];
    if (formula === undefined) {
      warnings.push(`no expression declared for "${name}"; treating it as 0`);
      return null;
    }
    return safeCompile(formula, warnings, `expressions.${name}`);
  });

  const scratch: Record<string, number> = { ...params };
  const at = (t: number): number[] => {
    scratch.t = t;
    const out = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const fn = fns[i];
      out[i] = fn ? fn(scratch) : 0;
    }
    return out;
  };

  // A grid is still stored: the drift badge and any plot consumer want samples,
  // even though frames are evaluated exactly.
  const samples = Math.max(2, Math.floor(model.samples ?? DEFAULT_GRID_SAMPLES));
  const times = new Array<number>(samples);
  const states = new Array<number[]>(samples);
  for (let i = 0; i < samples; i++) {
    const t = (horizon * i) / (samples - 1);
    times[i] = t;
    states[i] = at(t);
  }

  const trajectory = { times, states };
  const { invariantValues, drift } = evaluateInvariants(
    model,
    trajectory,
    stateNames,
    params,
    warnings,
  );

  const run: ModelRun = {
    kind: 'analytic',
    supported: true,
    stateNames,
    times,
    states,
    invariantValues,
    drift,
    events: [],
    completed: true,
    terminatedBy: 'reached_t1',
    tEnd: horizon,
    horizon,
    warnings,
  };

  return { run, sampleState: at };
}

// ---------------------------------------------------------------------------
// Invariants
// ---------------------------------------------------------------------------

function evaluateInvariants(
  model: ModelSpec,
  trajectory: { times: number[]; states: number[][] },
  stateNames: string[],
  params: Record<string, number>,
  warnings: string[],
): { invariantValues: Record<string, number[]>; drift: Record<string, number> } {
  const invariantValues: Record<string, number[]> = {};
  const drift: Record<string, number> = {};
  const specs = model.invariants ?? [];
  if (specs.length === 0) return { invariantValues, drift };

  const scratch: Record<string, number> = { ...params };
  const n = stateNames.length;

  for (let k = 0; k < specs.length; k++) {
    const spec = specs[k];
    const name = spec.name ?? `invariant_${k}`;
    const fn = safeCompile(spec.expr, warnings, `invariants.${name}`);
    if (!fn) continue;
    const values = invariantOverTrajectory(trajectory, (t, y) => {
      scratch.t = t;
      for (let i = 0; i < n; i++) scratch[stateNames[i]] = y[i];
      return fn(scratch);
    });
    invariantValues[name] = values;
    drift[name] = invariantDrift(values);
  }

  return { invariantValues, drift };
}

// ---------------------------------------------------------------------------
// Frame sampling — the render path
// ---------------------------------------------------------------------------

/**
 * Resolve a model at one instant, ready to hand to the evaluator.
 *
 * O(1) after the first call for a given (model, params): the trajectory is
 * cached, and this only interpolates. Asking for a `t` past the integrated
 * horizon doubles the horizon and recomputes once.
 */
export function sampleModel(
  model: ModelSpec,
  params: Record<string, number>,
  t: number,
): ModelFrame {
  const base = resolveHorizon(model, params);
  const entry = runModelEntry(model, params, horizonFor(base, t));
  const { run } = entry;

  const merged: Record<string, number> = { ...params };
  const state: Record<string, number> = {};
  const invariants: Record<string, number> = {};

  if (!run.supported) {
    // Nothing was integrated, so the caller gets its own params back untouched
    // and renders exactly as it did before this module existed.
    merged.t = t;
    return { t, state, invariants, params: merged, events: [], run };
  }

  const clamped = Number.isFinite(t) ? Math.max(0, Math.min(t, run.tEnd)) : 0;
  const y = entry.sampleState(clamped);
  for (let i = 0; i < run.stateNames.length; i++) {
    const v = y[i] ?? 0;
    state[run.stateNames[i]] = v;
    merged[run.stateNames[i]] = v;
  }

  // Invariants are re-derived from the sampled state rather than interpolated
  // between stored values: interpolating energy and interpolating the state it is
  // computed from disagree, and only the latter matches what is on screen.
  for (const spec of model.invariants ?? []) {
    const values = run.invariantValues[spec.name];
    if (!values) continue;
    const v = invariantAt(spec, merged);
    invariants[spec.name] = v;
    merged[spec.name] = v;
  }

  merged.t = clamped;

  return {
    t: clamped,
    state,
    invariants,
    params: merged,
    events: run.events.filter((e) => e.t <= clamped),
    run,
  };
}

function invariantAt(spec: ModelInvariantSpec, bag: Record<string, number>): number {
  // `compile` memoises its AST, so this is a cache hit after the first frame.
  try {
    return compile(spec.expr)(bag);
  } catch {
    return NaN;
  }
}

/**
 * Worst relative drift across a run's invariants, or `NaN` if it declared none.
 *
 * The single number Phase 5's conservation badge wants: a spec that conserves
 * energy to 1e-10 and momentum to 0.3 is not conserving.
 */
export function worstDrift(run: ModelRun): number {
  const values = Object.values(run.drift).filter(Number.isFinite);
  if (values.length === 0) return NaN;
  return values.reduce((a, b) => (b > a ? b : a), 0);
}
