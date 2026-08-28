/**
 * Numora — velocity-Verlet and leapfrog symplectic integrators.
 *
 * RK4 is more accurate per step than Verlet, yet it is the wrong tool for an
 * orbit or a molecular system: its error is not structured, so energy drifts
 * monotonically and after a few thousand periods the orbit has visibly spiralled.
 * Verlet is only second-order, but it is *symplectic* — it exactly conserves a
 * slightly perturbed Hamiltonian, so energy oscillates within a bounded band
 * forever instead of drifting. For anything where the conservation badge is part
 * of the lesson, bounded oscillation beats a smaller one-step error.
 *
 * Both integrators here evaluate the force **once per step** by carrying the
 * end-of-step acceleration into the next step, which is what makes an N-body or
 * MD loop affordable at 60 fps.
 */

/** Acceleration from position and time only — the separable, symplectic case. */
export type AccelerationFunction = (positions: number[], t: number) => number[];

/**
 * Acceleration that also depends on velocity (drag, magnetic force).
 * Such a system is not Hamiltonian, so no integrator can be symplectic on it.
 */
export type GeneralAccelerationFunction = (
  positions: number[],
  velocities: number[],
  t: number,
) => number[];

export interface VerletState {
  positions: number[];
  velocities: number[];
  /** Acceleration at `positions`, cached so the next step needs one force call. */
  accelerations: number[];
  t: number;
}

/** Seed a Verlet state by evaluating the force once at the initial position. */
export function initVerlet(
  positions: number[],
  velocities: number[],
  t: number,
  accel: AccelerationFunction,
): VerletState {
  return {
    positions: [...positions],
    velocities: [...velocities],
    accelerations: accel(positions, t),
    t,
  };
}

/**
 * One velocity-Verlet (kick–drift–kick) step.
 *
 * Half-kick the velocity with the *old* acceleration, drift the position a full
 * step, then half-kick again with the *new* acceleration. The symmetry of the
 * two half-kicks is what makes the map time-reversible and hence symplectic.
 */
export function velocityVerletStep(
  state: VerletState,
  dt: number,
  accel: AccelerationFunction,
): VerletState {
  const n = state.positions.length;
  const half = 0.5 * dt;
  const vHalf = new Array<number>(n);
  const positions = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    vHalf[i] = state.velocities[i] + half * state.accelerations[i];
    positions[i] = state.positions[i] + dt * vHalf[i];
  }

  const t = state.t + dt;
  const accelerations = accel(positions, t);
  const velocities = new Array<number>(n);
  for (let i = 0; i < n; i++) velocities[i] = vHalf[i] + half * accelerations[i];

  return { positions, velocities, accelerations, t };
}

/**
 * One position-Verlet (drift–kick–drift) step, the staggered "leapfrog" form.
 *
 * Also symplectic and second-order; it differs from velocity-Verlet only in
 * where the half-step falls. Preferred when the force is cheapest to evaluate at
 * the midpoint, or when a caller already holds midpoint positions.
 *
 * Note that the returned `accelerations` is the value at the step's *midpoint*,
 * not at the returned positions: leapfrog never reads the cache, so filling it
 * correctly would cost a force evaluation nothing consumes. Do not interleave
 * `leapfrogStep` and `velocityVerletStep` on the same state — the latter does
 * read the cache and would half-kick with the wrong acceleration.
 */
export function leapfrogStep(
  state: VerletState,
  dt: number,
  accel: AccelerationFunction,
): VerletState {
  const n = state.positions.length;
  const half = 0.5 * dt;
  const mid = new Array<number>(n);
  for (let i = 0; i < n; i++) mid[i] = state.positions[i] + half * state.velocities[i];

  const aMid = accel(mid, state.t + half);
  const velocities = new Array<number>(n);
  const positions = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    velocities[i] = state.velocities[i] + dt * aMid[i];
    positions[i] = mid[i] + half * velocities[i];
  }

  const t = state.t + dt;
  return { positions, velocities, accelerations: aMid, t };
}

/**
 * Velocity-Verlet extended to a velocity-dependent force.
 *
 * The final half-kick needs `a(x_{n+1}, v_{n+1})`, but `v_{n+1}` is what we are
 * solving for, so it is found by fixed-point iteration from the half-step
 * velocity. The iteration contracts by `≈ (dt/2)·|∂a/∂v|`, so each pass gains one
 * power of `dt`:
 *
 *   - `iterations: 1` leaves `O(dt²)` local error in the velocity → **first**-order
 *     globally. Cheap, and fine when only the trajectory is drawn.
 *   - `iterations: 2` (the default) leaves `O(dt³)` → second-order globally, which
 *     is what a scene reading a velocity or a kinetic-energy read-out needs.
 *
 * Costs `iterations + 1` force evaluations. The extra one is not waste: it is the
 * evaluation that leaves the cached acceleration consistent with the returned
 * velocity, so the next step's half-kick is not one iteration stale.
 *
 * Symplecticity is lost here — correctly so, since a damped system has no
 * conserved energy to preserve.
 */
export function velocityVerletDampedStep(
  state: VerletState,
  dt: number,
  accel: GeneralAccelerationFunction,
  iterations: number = 2,
): VerletState {
  const n = state.positions.length;
  const half = 0.5 * dt;
  const vHalf = new Array<number>(n);
  const positions = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    vHalf[i] = state.velocities[i] + half * state.accelerations[i];
    positions[i] = state.positions[i] + dt * vHalf[i];
  }

  const t = state.t + dt;
  const passes = Math.max(1, Math.floor(iterations));
  let velocities = [...vHalf];
  let a = accel(positions, velocities, t);

  for (let k = 0; k < passes; k++) {
    const next = new Array<number>(n);
    for (let i = 0; i < n; i++) next[i] = vHalf[i] + half * a[i];
    velocities = next;
    // Doubles as the next iterate's evaluation and, on the last pass, as the
    // cached acceleration — so no evaluation is made twice.
    a = accel(positions, velocities, t);
  }

  return { positions, velocities, accelerations: a, t };
}

export interface VerletTrajectory {
  times: number[];
  positions: number[][];
  velocities: number[][];
}

/**
 * Integrate a separable system with a fixed Verlet step, recording every
 * `sampleEvery`-th step.
 *
 * A fixed step is deliberate: adapting the step size destroys the symplectic
 * property that motivated choosing Verlet in the first place.
 */
export function integrateVerlet(
  positions: number[],
  velocities: number[],
  dt: number,
  steps: number,
  accel: AccelerationFunction,
  sampleEvery: number = 1,
  t0: number = 0,
): VerletTrajectory {
  const stride = Math.max(1, Math.floor(sampleEvery));
  let state = initVerlet(positions, velocities, t0, accel);

  const times: number[] = [state.t];
  const posOut: number[][] = [[...state.positions]];
  const velOut: number[][] = [[...state.velocities]];

  for (let s = 0; s < steps; s++) {
    state = velocityVerletStep(state, dt, accel);
    if ((s + 1) % stride === 0) {
      times.push(state.t);
      posOut.push([...state.positions]);
      velOut.push([...state.velocities]);
    }
  }

  return { times, positions: posOut, velocities: velOut };
}
