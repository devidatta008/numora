/**
 * Numora — semi-implicit (symplectic) Euler.
 *
 * First-order and cheap: one force evaluation per step, no history, no tableau.
 * Its value is stability rather than accuracy. The trick is the order of the two
 * updates — velocity first, using the *old* position, then position using the
 * *new* velocity:
 *
 *     v ← v + a(x) · dt
 *     x ← x + v · dt        ← the already-updated v
 *
 * Swapping those two lines gives explicit (forward) Euler, which pumps energy
 * into an oscillator until it flies apart. Semi-implicit Euler is symplectic, so
 * a stiff spring at a large step size oscillates with a slightly wrong amplitude
 * instead of exploding. That makes it the right default for a real-time
 * interactive scene where the user can drag a stiffness slider to an absurd
 * value and must not be rewarded with NaN.
 */

import type { AccelerationFunction, GeneralAccelerationFunction } from './verlet';

export interface KinematicState {
  positions: number[];
  velocities: number[];
  t: number;
}

/**
 * One semi-implicit Euler step for a position-dependent force.
 *
 * Stable for a harmonic oscillator whenever `dt · ω < 2`, versus explicit Euler
 * which is unconditionally unstable for one.
 */
export function semiImplicitEulerStep(
  state: KinematicState,
  dt: number,
  accel: AccelerationFunction,
): KinematicState {
  const n = state.positions.length;
  const a = accel(state.positions, state.t);
  const velocities = new Array<number>(n);
  const positions = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    velocities[i] = state.velocities[i] + dt * a[i];
    positions[i] = state.positions[i] + dt * velocities[i];
  }
  return { positions, velocities, t: state.t + dt };
}

/** Semi-implicit Euler for a force that also depends on velocity (drag). */
export function semiImplicitEulerDampedStep(
  state: KinematicState,
  dt: number,
  accel: GeneralAccelerationFunction,
): KinematicState {
  const n = state.positions.length;
  const a = accel(state.positions, state.velocities, state.t);
  const velocities = new Array<number>(n);
  const positions = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    velocities[i] = state.velocities[i] + dt * a[i];
    positions[i] = state.positions[i] + dt * velocities[i];
  }
  return { positions, velocities, t: state.t + dt };
}

/**
 * Explicit (forward) Euler, provided **for contrast only**.
 *
 * A concept that teaches numerical stability needs to show the failure, and a
 * side-by-side comparison is the clearest way to do it. Never make this the
 * default integrator for a physical scene.
 */
export function explicitEulerStep(
  state: KinematicState,
  dt: number,
  accel: AccelerationFunction,
): KinematicState {
  const n = state.positions.length;
  const a = accel(state.positions, state.t);
  const positions = new Array<number>(n);
  const velocities = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    // Position advances on the OLD velocity — that lag is what injects energy.
    positions[i] = state.positions[i] + dt * state.velocities[i];
    velocities[i] = state.velocities[i] + dt * a[i];
  }
  return { positions, velocities, t: state.t + dt };
}

/**
 * Exponentially damped velocity update, exact for linear drag `a = −(b/m) v`.
 *
 * Applying `v ← v(1 − b·dt/m)` explicitly goes negative — the object reverses
 * direction — once `b·dt/m > 1`, which a user with a drag slider can reach
 * trivially. The closed-form `exp(−b·dt/m)` is unconditionally stable and
 * asymptotically correct, so it is worth the transcendental call.
 */
export function applyLinearDrag(velocities: number[], dampingRate: number, dt: number): number[] {
  const factor = Math.exp(-dampingRate * dt);
  return velocities.map((v) => v * factor);
}

/**
 * Fixed-step driver for either semi-implicit variant, recording every
 * `sampleEvery`-th step.
 */
export function integrateSemiImplicit(
  positions: number[],
  velocities: number[],
  dt: number,
  steps: number,
  accel: AccelerationFunction,
  sampleEvery: number = 1,
  t0: number = 0,
): { times: number[]; positions: number[][]; velocities: number[][] } {
  const stride = Math.max(1, Math.floor(sampleEvery));
  let state: KinematicState = { positions: [...positions], velocities: [...velocities], t: t0 };

  const times: number[] = [state.t];
  const posOut: number[][] = [[...state.positions]];
  const velOut: number[][] = [[...state.velocities]];

  for (let s = 0; s < steps; s++) {
    state = semiImplicitEulerStep(state, dt, accel);
    if ((s + 1) % stride === 0) {
      times.push(state.t);
      posOut.push([...state.positions]);
      velOut.push([...state.velocities]);
    }
  }

  return { times, positions: posOut, velocities: velOut };
}
