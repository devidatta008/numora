/**
 * Numora — generic ODE driver with event detection.
 *
 * This is the numeric half of the blueprint's `"kind": "ode"` model. It takes a
 * derivative function and a list of events already compiled to closures; turning
 * `"omega": "-(g/L)*sin(theta)"` and `"when": "y < 0"` into those closures is the
 * model runner's job, so nothing here knows about formulas or specs.
 *
 * The reason a scene needs event detection rather than a plain integrator: a
 * bouncing ball's velocity reverses at an instant the step grid does not know
 * about. Detecting the sign change *after* the step and reflecting there puts the
 * bounce up to a whole step late and leaks energy, visibly, over a few seconds.
 * So a step that crosses a guard is discarded, the crossing time is found by
 * root-finding on the interpolated solution, and integration restarts exactly
 * there.
 *
 * Forward in time only (`t1 > t0`). Reverse-time integration has no events to
 * detect and no interpolation contract to keep, so it lives in
 * `integrators/rk45.ts::integrateAdaptive`, which handles either direction.
 */

import type { DerivativeFunction } from './integrators';
import { rk4Step, cashKarpStep, adaptiveStep } from './integrators';
import { brentRoot, findSegment } from './symbolic/calculus';

export type { DerivativeFunction };

export type IntegratorName = 'rk4' | 'rk45' | 'euler';

/**
 * The post-event sample is placed this many ulps after the crossing.
 *
 * The alternative — two samples at the same time — would make `times`
 * non-monotonic and hand `interpolateState` a zero-width segment to divide by.
 * Eight ulps is guaranteed to be a distinct double at any magnitude while staying
 * ~1e-15 relative, so no caller can observe the offset.
 */
const EVENT_GAP_ULPS = 8;

function justAfter(t: number): number {
  return t + Math.max(Math.abs(t), 1) * EVENT_GAP_ULPS * Number.EPSILON;
}

/** Forward Euler on the full state. Exported for the stability lesson only. */
export function forwardEulerStep(
  state: number[],
  t: number,
  dt: number,
  f: DerivativeFunction,
): number[] {
  const d = f(t, state);
  const out = new Array<number>(state.length);
  for (let i = 0; i < state.length; i++) out[i] = state[i] + dt * d[i];
  return out;
}

export interface OdeEvent {
  /** Label carried into the event record and into `terminatedBy`. */
  name?: string;
  /**
   * Guard `g(t, y)`. The event fires where this crosses zero, so a spec's
   * `"when": "y < 0"` compiles to `(_t, s) => s[yIndex]` with `direction: 'down'`
   * — not to a boolean. A boolean loses the magnitude the root-find needs.
   */
  guard: (t: number, y: number[]) => number;
  /** Which way the guard must cross. Default `'any'`. */
  direction?: 'up' | 'down' | 'any';
  /**
   * New state at the crossing, or `null`/absent for an observer event that only
   * wants to be told the time. A state-changing event restarts integration at
   * the crossing; an observer event does not interrupt the step.
   */
  apply?: (t: number, y: number[]) => number[] | null;
  /** Stop the integration once this has fired. */
  terminal?: boolean;
  /** Refuse to fire again within this much time. The Zeno brake. */
  cooldown?: number;
  /** Disable the event after this many firings. */
  maxCount?: number;
}

export interface OdeEventRecord {
  name: string;
  /** Index into the `events` array that was passed in. */
  event: number;
  t: number;
  stateBefore: number[];
  stateAfter: number[];
  /** False when the root-find could not refine the crossing time. */
  located: boolean;
}

export interface OdeOptions {
  t0?: number;
  t1: number;
  /** Fixed step for `rk4`/`euler`, initial step for `rk45`. Default span/1000. */
  dt?: number;
  integrator?: IntegratorName;
  /** `rk45` per-step error target. Default 1e-8. */
  tolerance?: number;
  minDt?: number;
  maxDt?: number;
  maxSteps?: number;
  events?: OdeEvent[];
  /**
   * Total firings allowed across all events. Default 10000. A ball with
   * restitution < 1 bounces infinitely often in finite time, so *some* cap is
   * mandatory; `cooldown` is the better-shaped tool, this is the backstop.
   */
  maxEvents?: number;
  /** Bracket width, as a fraction of the step, for locating a crossing. */
  eventTolerance?: number;
  /** Stop when this returns true, checked after each accepted step. */
  stop?: (t: number, y: number[]) => boolean;
}

export type OdeTermination =
  | 'reached_t1'
  | 'stop_condition'
  | 'max_steps'
  | 'min_dt'
  | 'max_events'
  | 'invalid_span'
  | 'non_finite'
  | `event:${string}`;

export interface OdeTrajectory {
  /** Strictly increasing sample times, starting at `t0`. */
  times: number[];
  states: number[][];
  events: OdeEventRecord[];
  accepted: number;
  rejected: number;
  /** True only when the integration ran all the way to `t1`. */
  completed: boolean;
  terminatedBy: OdeTermination;
}

/**
 * Integrate `dy/dt = f(t, y)` from `t0` to `t1`, honouring events.
 *
 * The returned samples are the integrator's own — uniform for `rk4`/`euler`,
 * adaptive for `rk45` — plus a pair straddling each state-changing event. Use
 * `interpolateState` to read the state at an arbitrary time.
 */
export function integrateOde(
  initialState: number[],
  f: DerivativeFunction,
  options: OdeOptions,
): OdeTrajectory {
  const t0 = options.t0 ?? 0;
  const t1 = options.t1;
  const span = t1 - t0;
  const integrator: IntegratorName = options.integrator ?? 'rk45';
  const tolerance = options.tolerance ?? 1e-8;
  const maxSteps = options.maxSteps ?? 100000;
  const maxEvents = options.maxEvents ?? 10000;
  const eventTolerance = options.eventTolerance ?? 1e-12;
  const events = options.events ?? [];

  const times: number[] = [t0];
  const states: number[][] = [[...initialState]];
  const records: OdeEventRecord[] = [];

  const base = {
    times,
    states,
    events: records,
    accepted: 0,
    rejected: 0,
  };

  if (!(span > 0) || !Number.isFinite(span)) {
    // A zero span is a legitimate "give me the initial state"; a negative one is
    // a caller error, and silently reversing would hide it.
    return {
      ...base,
      completed: span === 0,
      terminatedBy: span === 0 ? 'reached_t1' : 'invalid_span',
    };
  }

  const maxDt = Math.min(options.maxDt ?? span, span);
  const minDt = options.minDt ?? span * 1e-12;
  let dt = Math.min(Math.abs(options.dt ?? span / 1000), maxDt);
  if (!(dt > 0)) dt = maxDt;

  let t = t0;
  let y = [...initialState];
  let accepted = 0;
  let rejected = 0;
  let eventCount = 0;

  /**
   * Last guard value per event. `NaN` means "blacked out": the event has just
   * fired and its guard sits on zero, so the next interval only refreshes this
   * rather than testing for a crossing it would certainly find again.
   */
  const prevGuard = events.map((e) => safeGuard(e, t, y));
  const firedAt = events.map(() => -Infinity);
  const fireCount = events.map(() => 0);

  /** Enforces strict monotonicity so `findSegment` stays valid. */
  const pushSample = (time: number, state: number[]): number => {
    const last = times[times.length - 1];
    const at = time > last ? time : justAfter(last);
    times.push(at);
    states.push([...state]);
    return at;
  };

  const finish = (terminatedBy: OdeTermination): OdeTrajectory => ({
    times,
    states,
    events: records,
    accepted,
    rejected,
    completed: terminatedBy === 'reached_t1',
    terminatedBy,
  });

  while (t < t1) {
    if (accepted >= maxSteps) return finish('max_steps');

    const remaining = t1 - t;
    const attempt = Math.min(dt, remaining);
    const clipped = attempt === remaining;

    // One trial step. Nothing is committed until the event scan clears it.
    let tNext: number;
    let yNext: number[];
    let nextDt = dt;

    if (integrator === 'rk45') {
      const step = adaptiveStep(y, t, attempt, f, tolerance);
      if (!step.accepted) {
        rejected++;
        dt = Math.abs(step.nextDt);
        if (dt < minDt) return finish('min_dt');
        continue;
      }
      tNext = clipped ? t1 : step.t;
      yNext = step.state;
      nextDt = Math.min(Math.abs(step.nextDt), maxDt);
    } else {
      yNext = integrator === 'rk4' ? rk4Step(y, t, attempt, f) : forwardEulerStep(y, t, attempt, f);
      tNext = clipped ? t1 : t + attempt;
    }

    if (!yNext.every(Number.isFinite)) return finish('non_finite');

    // Re-solve the step to a fraction of its length, so a guard can be evaluated
    // anywhere inside it at the integrator's own order of accuracy. Cheaper and
    // far less error-prone than carrying dense-output coefficients per method.
    const stateAtFraction = (theta: number): number[] => {
      if (theta <= 0) return y;
      if (theta >= 1) return yNext;
      const sub = attempt * theta;
      if (integrator === 'rk45') return cashKarpStep(y, t, sub, f).state;
      return integrator === 'rk4' ? rk4Step(y, t, sub, f) : forwardEulerStep(y, t, sub, f);
    };

    // Every guard that changes sign across this step, earliest first. A single
    // step can hold several — two observers, or an observer just before a bounce —
    // and keeping only the earliest would silently drop the rest, because the
    // committed step moves `prevGuard` past them.
    const crossings: { index: number; theta: number; located: boolean }[] = [];

    for (let i = 0; i < events.length; i++) {
      const e = events[i];
      if (e.maxCount !== undefined && fireCount[i] >= e.maxCount) continue;

      const cur = safeGuard(e, tNext, yNext);
      const prev = prevGuard[i];

      if (Number.isNaN(prev)) {
        prevGuard[i] = cur; // blackout interval: refresh only
        continue;
      }
      if (Number.isNaN(cur)) continue;
      if (!crosses(prev, cur, e.direction ?? 'any')) continue;

      const root = brentRoot(
        (theta) => safeGuard(e, t + attempt * theta, stateAtFraction(theta)),
        0,
        1,
        eventTolerance,
      );
      // A non-convergent root-find still had a genuine sign change to work with,
      // so the event is real; take the step end as its location and record that
      // the time is unrefined rather than dropping the event.
      crossings.push({
        index: i,
        theta: root.converged ? root.root : 1,
        located: root.converged,
      });
    }
    crossings.sort((a, b) => a.theta - b.theta);

    let restarted = false;

    for (const c of crossings) {
      const e = events[c.index];
      const tEvent = Math.min(t + attempt * c.theta, t1);
      // Cooldown is tested against the located crossing time rather than the step
      // start, so a long step cannot smuggle a firing in early.
      if (tEvent - firedAt[c.index] < (e.cooldown ?? 0)) continue;

      const yEvent = stateAtFraction(c.theta);
      const applied = e.apply?.(tEvent, yEvent) ?? null;
      const name = e.name ?? `event_${c.index}`;

      eventCount++;
      fireCount[c.index]++;
      firedAt[c.index] = tEvent;
      records.push({
        name,
        event: c.index,
        t: tEvent,
        stateBefore: [...yEvent],
        stateAfter: [...(applied ?? yEvent)],
        located: c.located,
      });

      if (applied !== null && !applied.every(Number.isFinite)) return finish('non_finite');

      if (e.terminal) {
        // End the trajectory *at* the event, not at the end of the step that found
        // it. "Stop when the projectile hits the ground" must not leave a final
        // sample a step below ground.
        pushSample(tEvent, applied ?? yEvent);
        accepted++;
        return finish(`event:${name}`);
      }

      // Observer event: the solution is continuous through it, so the trial step
      // still stands and any later crossing inside it is still live.
      if (applied === null) continue;

      // State-changing: discard the remainder of the step and restart exactly at
      // the crossing. Straddle the discontinuity with the state an instant before
      // and an instant after, so a renderer interpolating across the pair sees the
      // jump instead of a ball gliding through the floor.
      pushSample(tEvent, yEvent);
      t = pushSample(justAfter(tEvent), applied);
      y = applied;
      accepted++;

      prevGuard[c.index] = NaN; // blackout: this guard is sitting on zero
      for (let i = 0; i < events.length; i++) {
        // The jump is not a crossing of the continuous solution, so every other
        // guard is re-baselined at the post-event state rather than compared to it.
        if (i !== c.index) prevGuard[i] = safeGuard(events[i], t, y);
      }

      // `dt` is deliberately left as it was before the trial step. The dynamics
      // after a bounce are as demanding as before it, so the pre-event step is the
      // right guess — and rk45's grown `nextDt` was earned by a step now discarded.
      restarted = true;
      break;
    }

    if (!restarted) {
      t = tNext;
      y = yNext;
      accepted++;
      pushSample(t, y);
      for (let i = 0; i < events.length; i++) prevGuard[i] = safeGuard(events[i], t, y);
      dt = nextDt;
    }

    if (options.stop?.(t, y)) return finish('stop_condition');
    if (eventCount >= maxEvents) return finish('max_events');
  }

  return finish('reached_t1');
}

function safeGuard(e: OdeEvent, t: number, y: number[]): number {
  const v = e.guard(t, y);
  return Number.isFinite(v) ? v : NaN;
}

function crosses(prev: number, cur: number, direction: 'up' | 'down' | 'any'): boolean {
  // A guard sitting exactly on zero is not a crossing. That is what lets a ball
  // released *on* the floor start without immediately firing its bounce event.
  if (direction === 'up') return prev < 0 && cur > 0;
  if (direction === 'down') return prev > 0 && cur < 0;
  // Written as two comparisons rather than `prev * cur < 0`: that product
  // underflows to -0 for guards of denormal magnitude, and `-0 < 0` is false.
  return (prev < 0 && cur > 0) || (prev > 0 && cur < 0);
}

/**
 * State at an arbitrary time, by linear interpolation between samples.
 *
 * Clamps outside `[t0, t_end]` rather than extrapolating: a trajectory says
 * nothing about times it was not integrated over, and a scrubber overshooting the
 * end by a frame should hold the last state, not invent a new one.
 */
export function interpolateState(
  trajectory: { times: number[]; states: number[][] },
  t: number,
): number[] {
  const { times, states } = trajectory;
  if (times.length === 0) return [];
  if (times.length === 1) return [...states[0]];

  const i = findSegment(times, t);
  const a = times[i];
  const b = times[i + 1];
  if (t <= a) return [...states[i]];
  if (t >= b) return [...states[i + 1]];

  const w = (t - a) / (b - a);
  const lo = states[i];
  const hi = states[i + 1];
  const out = new Array<number>(lo.length);
  for (let k = 0; k < lo.length; k++) out[k] = lo[k] + w * (hi[k] - lo[k]);
  return out;
}

/** Values of an invariant at every sample — the raw material of a drift badge. */
export function invariantOverTrajectory(
  trajectory: { times: number[]; states: number[][] },
  invariant: (t: number, y: number[]) => number,
): number[] {
  return trajectory.times.map((t, i) => invariant(t, trajectory.states[i]));
}

/**
 * Relative drift of an invariant: `(max − min) / |first|`.
 *
 * Range rather than end-minus-start, because a symplectic integrator's energy
 * oscillates — measuring only the endpoints of an oscillation can report zero
 * drift for a scheme that is visibly breathing.
 */
export function invariantDrift(values: number[]): number {
  if (values.length === 0) return NaN;
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return NaN;
  let lo = finite[0];
  let hi = finite[0];
  for (const v of finite) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const scale = Math.abs(finite[0]);
  // An invariant that is legitimately zero (net momentum, total charge) has no
  // relative scale, so report the absolute range instead of dividing by zero.
  return scale > 0 ? (hi - lo) / scale : hi - lo;
}

// ---------------------------------------------------------------------------
// Ready-made event actions
// ---------------------------------------------------------------------------

/** Reverse one velocity component, scaled by restitution. */
export function reflect(velocityIndex: number, restitution: number = 1) {
  return (_t: number, y: number[]): number[] => {
    const out = [...y];
    out[velocityIndex] = -restitution * out[velocityIndex];
    return out;
  };
}

/**
 * Reflect and snap the position back onto the wall.
 *
 * The root-find leaves the position a hair past the wall, and over hundreds of
 * bounces those hairs accumulate into a ball sunk through the floor. Snapping
 * costs nothing and removes the whole failure mode.
 */
export function clampReflect(
  positionIndex: number,
  velocityIndex: number,
  wall: number = 0,
  restitution: number = 1,
) {
  return (_t: number, y: number[]): number[] => {
    const out = [...y];
    out[positionIndex] = wall;
    out[velocityIndex] = -restitution * out[velocityIndex];
    return out;
  };
}

/** Overwrite one state component — teleporting wrap-around, resets, and the like. */
export function setComponent(index: number, value: number) {
  return (_t: number, y: number[]): number[] => {
    const out = [...y];
    out[index] = value;
    return out;
  };
}
