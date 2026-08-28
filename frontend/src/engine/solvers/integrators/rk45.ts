/**
 * Numora — Cash–Karp adaptive Runge–Kutta (RK45).
 *
 * Fixed-step RK4 has to be tuned per concept: a step small enough for a close
 * orbital periapsis wastes thousands of evaluations on the slow far arc, and a
 * step tuned for the far arc loses the periapsis entirely. Cash–Karp evaluates
 * the derivative six times and forms *two* estimates from the same evaluations —
 * one fifth-order, one fourth-order. Their difference is a free error estimate,
 * which drives the step size.
 *
 * Reuses `DerivativeFunction` from the existing RK4 module so every integrator
 * in the engine accepts the same `f(t, y)` shape.
 */

import type { DerivativeFunction } from '../particle/integrators/rk4';

export type { DerivativeFunction };

// Cash–Karp coefficients. `A` holds the stage times, `B` the stage weights,
// `C5` the fifth-order solution weights, and `DC` the difference between the
// fifth- and fourth-order weights — that difference *is* the error estimate.
const A = [0, 1 / 5, 3 / 10, 3 / 5, 1, 7 / 8];

const B: number[][] = [
  [],
  [1 / 5],
  [3 / 40, 9 / 40],
  [3 / 10, -9 / 10, 6 / 5],
  [-11 / 54, 5 / 2, -70 / 27, 35 / 27],
  [1631 / 55296, 175 / 512, 575 / 13824, 44275 / 110592, 253 / 4096],
];

const C5 = [37 / 378, 0, 250 / 621, 125 / 594, 0, 512 / 1771];

const DC = [
  37 / 378 - 2825 / 27648,
  0,
  250 / 621 - 18575 / 48384,
  125 / 594 - 13525 / 55296,
  -277 / 14336,
  512 / 1771 - 1 / 4,
];

/** Below this error ratio the step grows by the full factor of 5. */
const ERR_CONTROL = 1.89e-4;
/** Shrink/grow steps are damped so a step is not retried right at the limit. */
const SAFETY = 0.9;
const MAX_GROW = 5;
const MAX_SHRINK = 0.1;
/** Guards `yScale` against a state component that is exactly zero. */
const TINY = 1e-30;

export interface CashKarpStep {
  /** Fifth-order state estimate after `dt`. */
  state: number[];
  /** Per-component difference between the 5th- and 4th-order estimates. */
  errorEstimate: number[];
}

/**
 * One Cash–Karp step. Six derivative evaluations, two solutions.
 *
 * Does not adapt anything — `adaptiveStep` owns that policy, so this function
 * stays usable on its own when a caller wants a fixed step with an error read-out.
 */
export function cashKarpStep(
  state: number[],
  t: number,
  dt: number,
  f: DerivativeFunction,
): CashKarpStep {
  const n = state.length;
  const k: number[][] = new Array(6);

  for (let s = 0; s < 6; s++) {
    const y = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      let acc = state[i];
      const row = B[s];
      for (let j = 0; j < row.length; j++) acc += dt * row[j] * k[j][i];
      y[i] = acc;
    }
    k[s] = f(t + A[s] * dt, y);
  }

  const out = new Array<number>(n);
  const err = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    let errSum = 0;
    for (let s = 0; s < 6; s++) {
      if (C5[s] !== 0) sum += C5[s] * k[s][i];
      if (DC[s] !== 0) errSum += DC[s] * k[s][i];
    }
    out[i] = state[i] + dt * sum;
    err[i] = dt * errSum;
  }

  return { state: out, errorEstimate: err };
}

export interface AdaptiveStepResult {
  /** Time reached — unchanged from `t` when the step was rejected. */
  t: number;
  state: number[];
  /** Step actually taken (0 when rejected). */
  dt: number;
  /** Step to attempt next. */
  nextDt: number;
  /** Largest scaled error over the components; ≤ 1 means accepted. */
  error: number;
  accepted: boolean;
}

/**
 * One adaptive step with error control.
 *
 * The error is scaled per component by `|y| + |dy/dt · dt| + TINY`, which mixes
 * relative and absolute control: a component passing through zero is judged
 * against how fast it is moving rather than against its own vanishing magnitude,
 * so a pendulum crossing the origin does not force the step to collapse.
 *
 * The exponents are −1/5 to grow and −1/4 to shrink. Growing on the fifth-order
 * rate would repeatedly overshoot and force a retry, so shrinking uses the more
 * conservative fourth-order rate.
 */
export function adaptiveStep(
  state: number[],
  t: number,
  dt: number,
  f: DerivativeFunction,
  tolerance: number = 1e-8,
): AdaptiveStepResult {
  const derivative = f(t, state);
  const { state: candidate, errorEstimate } = cashKarpStep(state, t, dt, f);

  let error = 0;
  for (let i = 0; i < state.length; i++) {
    const scale = Math.abs(state[i]) + Math.abs(derivative[i] * dt) + TINY;
    const scaled = Math.abs(errorEstimate[i]) / scale;
    // Every comparison against NaN is false, so `scaled > error` would silently
    // leave a poisoned component at zero error and accept the step. Overflow to
    // Infinity is the common way in: an ODE with a finite-time singularity
    // reaches it, and without this guard the integrator reports success while
    // carrying Infinity forward.
    if (!Number.isFinite(scaled) || !Number.isFinite(candidate[i])) {
      error = Infinity;
      break;
    }
    if (scaled > error) error = scaled;
  }
  error /= tolerance;

  if (!Number.isFinite(error)) {
    // A NaN or Infinity anywhere in the state means this step is meaningless;
    // retry much smaller rather than propagating the poison forward.
    return { t, state, dt: 0, nextDt: dt * MAX_SHRINK, error: Infinity, accepted: false };
  }

  if (error > 1) {
    const shrink = Math.max(MAX_SHRINK, SAFETY * Math.pow(error, -0.25));
    return { t, state, dt: 0, nextDt: dt * shrink, error, accepted: false };
  }

  const grow = error > ERR_CONTROL ? SAFETY * Math.pow(error, -0.2) : MAX_GROW;
  return {
    t: t + dt,
    state: candidate,
    dt,
    nextDt: dt * Math.min(MAX_GROW, grow),
    error,
    accepted: true,
  };
}

export interface AdaptiveOptions {
  /** Per-step error target. Default 1e-8. */
  tolerance?: number;
  /** First step to attempt. Default `(t1 − t0) / 100`. */
  initialDt?: number;
  /** Refuse to shrink below this; prevents an infinite stall at a singularity. */
  minDt?: number;
  /** Never exceed this, so output stays dense enough to plot. */
  maxDt?: number;
  /** Hard cap on accepted steps. Default 100000. */
  maxSteps?: number;
}

export interface AdaptiveTrajectory {
  /** Accepted sample times, ascending, starting at `t0` and ending at `t1`. */
  times: number[];
  /** State at each sample time. */
  states: number[][];
  /** Steps accepted. */
  accepted: number;
  /** Steps rejected and retried smaller. */
  rejected: number;
  /** False when `maxSteps` or `minDt` cut the integration short. */
  completed: boolean;
  /** Set when the integration stopped because the step floor was reached. */
  stalledAt?: number;
}

/**
 * Integrate `dy/dt = f(t, y)` from `t0` to `t1` with adaptive steps.
 *
 * Returns the accepted samples rather than a uniform grid: the step size is the
 * information the integrator worked to discover, and resampling here would throw
 * it away. The model runner interpolates these for frame-rate playback.
 *
 * The last step is clipped so the final sample lands exactly on `t1`, which
 * matters when a caller reads the endpoint as a measured result.
 */
export function integrateAdaptive(
  initialState: number[],
  t0: number,
  t1: number,
  f: DerivativeFunction,
  options: AdaptiveOptions = {},
): AdaptiveTrajectory {
  const span = t1 - t0;
  const tolerance = options.tolerance ?? 1e-8;
  const maxSteps = options.maxSteps ?? 100000;
  const maxDt = options.maxDt ?? Math.abs(span);
  const minDt = options.minDt ?? Math.abs(span) * 1e-12;

  const times: number[] = [t0];
  const states: number[][] = [[...initialState]];
  if (span === 0) {
    return { times, states, accepted: 0, rejected: 0, completed: true };
  }

  const direction = Math.sign(span);
  let dt = Math.min(Math.abs(options.initialDt ?? span / 100), maxDt);
  let t = t0;
  let state = [...initialState];
  let accepted = 0;
  let rejected = 0;

  while (direction * (t1 - t) > 0 && accepted < maxSteps) {
    // Clip the final step so the trajectory ends exactly at t1.
    const remaining = Math.abs(t1 - t);
    const attempt = Math.min(dt, remaining);

    const step = adaptiveStep(state, t, direction * attempt, f, tolerance);
    if (step.accepted) {
      // Assign t1 rather than t + attempt on the clipped final step: the two
      // differ by a rounding error, and a caller reading the endpoint as a
      // measured result deserves the exact time it asked for.
      t = attempt === remaining ? t1 : step.t;
      state = step.state;
      times.push(t);
      states.push([...state]);
      accepted++;
      dt = Math.min(Math.abs(step.nextDt), maxDt);
    } else {
      rejected++;
      dt = Math.abs(step.nextDt);
      if (dt < minDt) {
        return { times, states, accepted, rejected, completed: false, stalledAt: t };
      }
    }
  }

  return {
    times,
    states,
    accepted,
    rejected,
    completed: direction * (t1 - t) <= 0,
  };
}
