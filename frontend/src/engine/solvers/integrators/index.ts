/**
 * Numora — integrator barrel.
 *
 * One import site for every time-stepping scheme in the engine, including the
 * pre-existing fixed-step RK4, which stays at its original
 * `solvers/particle/integrators/rk4` path because two scenes import it directly.
 *
 * Choosing between them:
 *
 * | Scheme                  | Order | Conserves energy | Use when                          |
 * |-------------------------|-------|------------------|-----------------------------------|
 * | `semiImplicitEulerStep` | 1     | bounded          | real-time, user-tunable stiffness |
 * | `velocityVerletStep`    | 2     | bounded band     | orbits, N-body, MD, long runs     |
 * | `rk4Step`               | 4     | drifts           | short runs where accuracy is all  |
 * | `integrateAdaptive`     | 5(4)  | drifts           | wildly varying timescales         |
 *
 * "Conserves energy" is about structure, not size: Verlet's error band at a
 * moderate step can be *larger* than RK4's drift over a few periods. The
 * difference is that the band never widens, while the drift never stops.
 */

export type { DerivativeFunction } from '../particle/integrators/rk4';
export { rk4Step, integrateTrajectory } from '../particle/integrators/rk4';

export type { CashKarpStep, AdaptiveStepResult, AdaptiveOptions, AdaptiveTrajectory } from './rk45';
export { cashKarpStep, adaptiveStep, integrateAdaptive } from './rk45';

export type {
  AccelerationFunction,
  GeneralAccelerationFunction,
  VerletState,
  VerletTrajectory,
} from './verlet';
export {
  initVerlet,
  velocityVerletStep,
  leapfrogStep,
  velocityVerletDampedStep,
  integrateVerlet,
} from './verlet';

export type { KinematicState } from './semi_implicit';
export {
  semiImplicitEulerStep,
  semiImplicitEulerDampedStep,
  explicitEulerStep,
  applyLinearDrag,
  integrateSemiImplicit,
} from './semi_implicit';
