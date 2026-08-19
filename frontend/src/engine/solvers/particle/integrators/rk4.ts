/**
 * Numora — Runge-Kutta 4th Order (RK4) Integrator
 *
 * A generic numerical integrator for Ordinary Differential Equations (ODEs).
 * Highly stable for physics simulations compared to Euler integration.
 */

/**
 * A function that calculates the derivatives of the state variables at a given time.
 * @param t - Current time
 * @param state - Current state vector
 * @returns The derivative of the state vector (same length as state)
 */
export type DerivativeFunction = (t: number, state: number[]) => number[];

/**
 * Performs one step of RK4 integration.
 * 
 * @param state - The initial state vector (e.g., [x, y, vx, vy])
 * @param t - The current time
 * @param dt - The time step size
 * @param computeDerivatives - Function returning the derivatives of the state
 * @returns The new state vector after time dt
 */
export function rk4Step(
  state: number[],
  t: number,
  dt: number,
  computeDerivatives: DerivativeFunction
): number[] {
  const n = state.length;
  
  // k1 = dt * f(t, y)
  const k1 = computeDerivatives(t, state).map((val) => val * dt);
  
  // k2 = dt * f(t + dt/2, y + k1/2)
  const stateK2 = state.map((val, i) => val + k1[i] / 2);
  const k2 = computeDerivatives(t + dt / 2, stateK2).map((val) => val * dt);
  
  // k3 = dt * f(t + dt/2, y + k2/2)
  const stateK3 = state.map((val, i) => val + k2[i] / 2);
  const k3 = computeDerivatives(t + dt / 2, stateK3).map((val) => val * dt);
  
  // k4 = dt * f(t + dt, y + k3)
  const stateK4 = state.map((val, i) => val + k3[i]);
  const k4 = computeDerivatives(t + dt, stateK4).map((val) => val * dt);
  
  // y_next = y + (k1 + 2*k2 + 2*k3 + k4) / 6
  const nextState = new Array(n);
  for (let i = 0; i < n; i++) {
    nextState[i] = state[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6;
  }
  
  return nextState;
}

/**
 * Integrates an ODE system from t=0 until a stopping condition is met,
 * returning the full trajectory.
 * 
 * @param initialState - The starting state
 * @param dt - The time step size for integration
 * @param computeDerivatives - The ODE system
 * @param stopCondition - A function that returns true when integration should stop
 * @param maxSteps - Safety limit to prevent infinite loops (default 10000)
 * @returns Array of { t, state } objects representing the trajectory
 */
export function integrateTrajectory(
  initialState: number[],
  dt: number,
  computeDerivatives: DerivativeFunction,
  stopCondition: (t: number, state: number[]) => boolean,
  maxSteps: number = 10000
): { t: number; state: number[] }[] {
  const trajectory = [];
  let t = 0;
  let state = [...initialState];
  
  trajectory.push({ t, state: [...state] });
  
  let stepCount = 0;
  while (!stopCondition(t, state) && stepCount < maxSteps) {
    state = rk4Step(state, t, dt, computeDerivatives);
    t += dt;
    trajectory.push({ t, state: [...state] });
    stepCount++;
  }
  
  return trajectory;
}
