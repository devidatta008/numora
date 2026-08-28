/**
 * Integrator correctness.
 *
 * Each test asserts the property that motivated choosing the scheme, against an
 * analytic solution rather than a golden number:
 *
 *  - RK45  → adapts its step to the local timescale and hits the endpoint exactly
 *  - Verlet → energy error stays in a *bounded band* while RK4's grows without limit
 *  - Semi-implicit Euler → stable at a step where explicit Euler explodes
 *
 * Imports through the barrel, so a broken re-export fails here too.
 */

import { describe, it, expect } from 'vitest';
import {
  cashKarpStep,
  adaptiveStep,
  integrateAdaptive,
  initVerlet,
  velocityVerletStep,
  leapfrogStep,
  velocityVerletDampedStep,
  integrateVerlet,
  semiImplicitEulerStep,
  semiImplicitEulerDampedStep,
  explicitEulerStep,
  applyLinearDrag,
  integrateSemiImplicit,
  rk4Step,
} from '../index';

/** Unit-mass harmonic oscillator energy. */
function shoEnergy(x: number, v: number, omega: number): number {
  return 0.5 * v * v + 0.5 * omega * omega * x * x;
}

/** dy/dt for a unit-mass oscillator, in the `f(t, y)` form RK4/RK45 want. */
function shoDerivative(omega: number) {
  return (_t: number, s: number[]): number[] => [s[1], -omega * omega * s[0]];
}

/** Acceleration for the same oscillator, in the form Verlet wants. */
function shoAccel(omega: number) {
  return (p: number[]): number[] => [-omega * omega * p[0]];
}

describe('Cash–Karp step', () => {
  it('is fifth-order: halving the step cuts the local error by ~64', () => {
    // y' = y, y(0) = 1. A fifth-order method reproduces the Taylor series
    // through dt⁵, so the one-step error is O(dt⁶) and the ratio is 2⁶ = 64.
    const f = (_t: number, y: number[]) => [y[0]];
    const errAt = (dt: number) =>
      Math.abs(cashKarpStep([1], 0, dt, f).state[0] - Math.exp(dt));

    const coarse = errAt(0.2);
    const fine = errAt(0.1);
    expect(coarse).toBeGreaterThan(0);
    expect(coarse / fine).toBeGreaterThan(30);
    expect(coarse / fine).toBeLessThan(140);
  });

  it('reports an error estimate of the same order as the true error', () => {
    const f = (_t: number, y: number[]) => [y[0]];
    const { state, errorEstimate } = cashKarpStep([1], 0, 0.2, f);
    const trueError = Math.abs(state[0] - Math.exp(0.2));
    // The embedded estimate is the 5th-minus-4th difference, so it tracks the
    // *fourth*-order error and must be larger than the fifth-order one it guards.
    expect(Math.abs(errorEstimate[0])).toBeGreaterThan(trueError);
    expect(Math.abs(errorEstimate[0])).toBeLessThan(1e-4);
  });

  it('accepts an easy step and grows it, rejects an over-large one', () => {
    const f = shoDerivative(1);
    const easy = adaptiveStep([1, 0], 0, 1e-4, f, 1e-8);
    expect(easy.accepted).toBe(true);
    expect(easy.error).toBeLessThan(1);
    expect(easy.nextDt).toBeGreaterThan(1e-4);
    expect(easy.t).toBe(1e-4);

    const tooBig = adaptiveStep([1, 0], 0, 2.5, f, 1e-12);
    expect(tooBig.accepted).toBe(false);
    expect(tooBig.dt).toBe(0);
    expect(tooBig.t).toBe(0);
    expect(tooBig.nextDt).toBeLessThan(2.5);
  });

  it('retries rather than propagating a non-finite state', () => {
    const poison = (_t: number, _y: number[]) => [NaN];
    const r = adaptiveStep([1], 0, 0.1, poison, 1e-8);
    expect(r.accepted).toBe(false);
    expect(r.error).toBe(Infinity);
    expect(r.nextDt).toBeCloseTo(0.01, 12);
    expect(r.state).toEqual([1]);
  });
});

describe('adaptive integration', () => {
  it('solves exponential decay to the requested accuracy', () => {
    const r = integrateAdaptive([1], 0, 3, (_t, y) => [-y[0]], { tolerance: 1e-12 });
    expect(r.completed).toBe(true);
    expect(r.states[r.states.length - 1][0]).toBeCloseTo(Math.exp(-3), 11);
    expect(r.times[0]).toBe(0);
  });

  it('lands the final sample exactly on t1', () => {
    // Not "to within a rounding error" — exactly, so a caller can read the
    // endpoint as the measured result at the time it asked for.
    for (const t1 of [3, 7.5, Math.PI]) {
      const r = integrateAdaptive([1], 0, t1, (_t, y) => [-y[0]]);
      expect(r.times[r.times.length - 1]).toBe(t1);
    }
  });

  it('tracks an oscillator over many periods', () => {
    const r = integrateAdaptive([1, 0], 0, 10, shoDerivative(1), { tolerance: 1e-12 });
    const [x, v] = r.states[r.states.length - 1];
    expect(x).toBeCloseTo(Math.cos(10), 8);
    expect(v).toBeCloseTo(-Math.sin(10), 8);
  });

  it('integrates backwards in time', () => {
    const r = integrateAdaptive([1], 3, 0, (_t, y) => [-y[0]], { tolerance: 1e-12 });
    expect(r.completed).toBe(true);
    expect(r.times[r.times.length - 1]).toBe(0);
    // Running y' = −y backwards from y(3) = 1 grows to e³.
    expect(r.states[r.states.length - 1][0]).toBeCloseTo(Math.exp(3), 8);
  });

  it('returns a single sample for a zero-length span', () => {
    const r = integrateAdaptive([1, 2], 5, 5, shoDerivative(1));
    expect(r.times).toEqual([5]);
    expect(r.states).toEqual([[1, 2]]);
    expect(r.accepted).toBe(0);
    expect(r.completed).toBe(true);
  });

  it('shrinks its step at periapsis and closes an eccentric orbit', () => {
    // GM = 1, semi-major axis 1, eccentricity 0.9 → r sweeps 0.1 … 1.9 and the
    // period is exactly 2π. This is the case fixed-step RK4 cannot serve: a step
    // that resolves periapsis wastes thousands of evaluations on the far arc.
    const e = 0.9;
    const rApo = 1 + e;
    const vApo = Math.sqrt((1 - e) / (1 + e));
    const period = 2 * Math.PI;

    const kepler = (_t: number, s: number[]): number[] => {
      const r3 = Math.pow(Math.hypot(s[0], s[1]), 3);
      return [s[2], s[3], -s[0] / r3, -s[1] / r3];
    };

    const r = integrateAdaptive([rApo, 0, 0, vApo], 0, period, kepler, { tolerance: 1e-12 });
    expect(r.completed).toBe(true);

    // One full period returns the body to where it started.
    const end = r.states[r.states.length - 1];
    expect(end[0]).toBeCloseTo(rApo, 5);
    expect(end[1]).toBeCloseTo(0, 5);

    // Specific orbital energy is −GM/2a = −0.5 throughout.
    const speed2 = end[2] * end[2] + end[3] * end[3];
    expect(0.5 * speed2 - 1 / Math.hypot(end[0], end[1])).toBeCloseTo(-0.5, 8);

    // The step size genuinely varies. Drop the last interval, which is clipped
    // to hit t1 and so is small for a reason unrelated to the dynamics.
    const dts: number[] = [];
    for (let i = 0; i < r.times.length - 2; i++) dts.push(r.times[i + 1] - r.times[i]);
    expect(Math.max(...dts) / Math.min(...dts)).toBeGreaterThan(5);

    // The controller settles instead of thrashing between accept and reject.
    expect(r.rejected).toBeLessThan(r.accepted);
  });

  it('reports a stall at a finite-time singularity instead of looping', () => {
    // y' = y², y(0) = 1 blows up at t = 1; asking for t = 2 is unanswerable.
    const r = integrateAdaptive([1], 0, 2, (_t, y) => [y[0] * y[0]], {
      tolerance: 1e-10,
      minDt: 1e-9,
    });
    expect(r.completed).toBe(false);
    expect(r.stalledAt).toBeDefined();
    expect(r.stalledAt as number).toBeGreaterThan(0.9);
    expect(r.stalledAt as number).toBeLessThan(1.01);
    // Everything it did emit before giving up is still usable.
    expect(r.states.every((s) => Number.isFinite(s[0]))).toBe(true);
  });
});

describe('symplectic integration', () => {
  it('solves an oscillator to second-order accuracy', () => {
    const omega = 2;
    const errAt = (dt: number) => {
      const steps = Math.round(2 / dt);
      const traj = integrateVerlet([1], [0], dt, steps, shoAccel(omega));
      const last = traj.positions[traj.positions.length - 1][0];
      return Math.abs(last - Math.cos(omega * 2));
    };

    const coarse = errAt(0.01);
    const fine = errAt(0.005);
    // Velocity-Verlet's numerical frequency is ω(1 + (ω·dt)²/24), so at t = 2 the
    // error is |sin(ωt)|·ωt·(ω·dt)²/24 = 1.26e-5. Asserting the size theory
    // predicts, not a round number.
    expect(fine).toBeLessThan(2e-5);
    expect(fine).toBeGreaterThan(5e-6);
    // Halving the step must quarter the error — that is what "second order" means.
    expect(coarse / fine).toBeGreaterThan(3.5);
    expect(coarse / fine).toBeLessThan(4.5);
  });

  it('is exactly time-reversible', () => {
    // Run forward, flip the velocity, run the same number of steps: the state
    // must come back. This reversibility is what makes the map symplectic.
    const dt = 0.05;
    const accel = shoAccel(1.7);
    let s = initVerlet([1], [0.3], 0, accel);
    for (let i = 0; i < 200; i++) s = velocityVerletStep(s, dt, accel);

    let back = initVerlet(s.positions, [-s.velocities[0]], 0, accel);
    for (let i = 0; i < 200; i++) back = velocityVerletStep(back, dt, accel);

    expect(back.positions[0]).toBeCloseTo(1, 11);
    expect(back.velocities[0]).toBeCloseTo(-0.3, 11);
  });

  it('keeps energy in a bounded band while RK4 drifts without limit', () => {
    // The claim in verlet.ts, tested directly. Same step, same system, 2000 time
    // units (~318 periods). Verlet's energy error oscillates in a band that never
    // widens; RK4's grows linearly with elapsed time and never stops growing.
    const omega = 1;
    const dt = 0.1;
    const steps = 20000;
    const e0 = shoEnergy(1, 0, omega);

    const traj = integrateVerlet([1], [0], dt, steps, shoAccel(omega));
    const verletDev = traj.times.map((_t, i) =>
      Math.abs(shoEnergy(traj.positions[i][0], traj.velocities[i][0], omega) - e0) / e0,
    );

    const f = shoDerivative(omega);
    let state = [1, 0];
    const rk4Dev: number[] = [0];
    const rk4Times: number[] = [0];
    for (let i = 0; i < steps; i++) {
      state = rk4Step(state, i * dt, dt, f);
      rk4Dev.push(Math.abs(shoEnergy(state[0], state[1], omega) - e0) / e0);
      rk4Times.push((i + 1) * dt);
    }

    const maxIn = (dev: number[], times: number[], lo: number, hi: number) => {
      let m = 0;
      for (let i = 0; i < dev.length; i++) {
        if (times[i] >= lo && times[i] <= hi && dev[i] > m) m = dev[i];
      }
      return m;
    };

    // Verlet: the band at the end of the run is the same width as at the start.
    const vFirst = maxIn(verletDev, traj.times, 0, 20);
    const vLast = maxIn(verletDev, traj.times, 1980, 2000);
    const vAll = Math.max(...verletDev);
    expect(vFirst).toBeGreaterThan(0);
    expect(vLast / vFirst).toBeGreaterThan(0.5);
    expect(vLast / vFirst).toBeLessThan(2);
    expect(vAll).toBeLessThan(vFirst * 1.5);
    // Predicted band for velocity-Verlet on an oscillator is (ω·dt)²/4.
    expect(vAll).toBeCloseTo((omega * dt) ** 2 / 4, 3);

    // RK4: monotonically worse, by two orders of magnitude over the same run.
    const rFirst = maxIn(rk4Dev, rk4Times, 0, 20);
    const rLast = maxIn(rk4Dev, rk4Times, 1980, 2000);
    expect(rLast / rFirst).toBeGreaterThan(20);
    let prev = 0;
    for (const t of [500, 1000, 1500, 2000]) {
      const d = maxIn(rk4Dev, rk4Times, t - 20, t);
      expect(d).toBeGreaterThan(prev);
      prev = d;
    }

    // Honest note: RK4's drift at t = 2000 is still *smaller* than Verlet's band
    // at this step size. The point is not magnitude — it is that the band is
    // closed and the drift is not.
    expect(rLast).toBeLessThan(vAll);
  });

  it('leapfrog matches velocity-Verlet to second order', () => {
    const omega = 1.3;
    const accel = shoAccel(omega);
    const errAt = (dt: number) => {
      const steps = Math.round(3 / dt);
      let s = initVerlet([1], [0], 0, accel);
      for (let i = 0; i < steps; i++) s = leapfrogStep(s, dt, accel);
      return Math.abs(s.positions[0] - Math.cos(omega * 3));
    };
    const coarse = errAt(0.01);
    const fine = errAt(0.005);
    expect(fine).toBeLessThan(1e-4);
    expect(coarse / fine).toBeGreaterThan(3.5);
    expect(coarse / fine).toBeLessThan(4.5);
  });

  it('caches the acceleration consistently with the returned position', () => {
    const accel = shoAccel(2);
    const s = velocityVerletStep(initVerlet([1], [0], 0, accel), 0.01, accel);
    expect(s.accelerations[0]).toBeCloseTo(-4 * s.positions[0], 12);
    expect(s.t).toBeCloseTo(0.01, 12);
  });

  it('handles a velocity-dependent force, one order per fixed-point pass', () => {
    // Damped oscillator ẍ = −ω²x − 2γẋ, underdamped, x(0) = 1, ẋ(0) = 0:
    //   x(t) = e^{−γt} [cos(ω_d t) + (γ/ω_d) sin(ω_d t)],  ω_d = √(ω² − γ²)
    const omega = 2;
    const gamma = 0.3;
    const wd = Math.sqrt(omega * omega - gamma * gamma);
    const exactAt = (t: number) =>
      Math.exp(-gamma * t) * (Math.cos(wd * t) + (gamma / wd) * Math.sin(wd * t));

    const damped = (p: number[], v: number[]): number[] => [
      -omega * omega * p[0] - 2 * gamma * v[0],
    ];

    const errAt = (dt: number, iterations: number) => {
      const steps = Math.round(2 / dt);
      let s = { positions: [1], velocities: [0], accelerations: damped([1], [0]), t: 0 };
      for (let i = 0; i < steps; i++) s = velocityVerletDampedStep(s, dt, damped, iterations);
      return Math.abs(s.positions[0] - exactAt(2));
    };

    // One pass: the half-kick uses a(x₁, v_half) and v_half − v₁ is O(dt), so the
    // local velocity error is O(dt²) and the scheme is only *first* order.
    const oneRatio = errAt(0.002, 1) / errAt(0.001, 1);
    expect(oneRatio).toBeGreaterThan(1.7);
    expect(oneRatio).toBeLessThan(2.3);

    // Two passes (the default): the fixed point contracts by ≈ (dt/2)·2γ, so the
    // velocity error drops to O(dt³) and second order is recovered.
    const twoRatio = errAt(0.002, 2) / errAt(0.001, 2);
    expect(twoRatio).toBeGreaterThan(3.5);
    expect(twoRatio).toBeLessThan(4.5);
    expect(errAt(0.001, 2)).toBeLessThan(errAt(0.001, 1) / 50);
    expect(errAt(0.001, 2)).toBeLessThan(1e-6);
  });

  it('samples on the requested stride', () => {
    const traj = integrateVerlet([1], [0], 0.01, 100, shoAccel(1), 10);
    expect(traj.times.length).toBe(11);
    expect(traj.times[0]).toBe(0);
    expect(traj.times[10]).toBeCloseTo(1, 12);
    expect(traj.positions.length).toBe(11);
    expect(traj.velocities.length).toBe(11);
    // A stride of 0 must not divide by zero or drop every sample.
    expect(integrateVerlet([1], [0], 0.01, 10, shoAccel(1), 0).times.length).toBe(11);
  });
});

describe('semi-implicit Euler', () => {
  it('conserves its modified energy exactly at a step where the naive form fails', () => {
    // Symplectic Euler on ẍ = −ω²x exactly conserves
    //   Q = ω²x² + v² − dt·ω²·x·v
    // which is a closed ellipse whenever ω·dt < 2. Here ω·dt = 1.5.
    const omega = 1;
    const dt = 1.5;
    const q = (x: number, v: number) =>
      omega * omega * x * x + v * v - dt * omega * omega * x * v;

    let s = { positions: [1], velocities: [0], t: 0 };
    const q0 = q(1, 0);
    let maxAbsX = 0;
    for (let i = 0; i < 10000; i++) {
      s = semiImplicitEulerStep(s, dt, shoAccel(omega));
      maxAbsX = Math.max(maxAbsX, Math.abs(s.positions[0]));
    }

    expect(q(s.positions[0], s.velocities[0]) / q0).toBeCloseTo(1, 9);
    // The invariant bounds the amplitude at √(4/1.75) ≈ 1.5119: the amplitude is
    // wrong by 51%, but it is bounded, which is the whole point.
    expect(maxAbsX).toBeGreaterThan(1.45);
    expect(maxAbsX).toBeLessThan(1.512);
  });

  it('explicit Euler explodes on the same problem', () => {
    // Amplification per step is √(1 + (ω·dt)²) = 1.803, so 300 steps is enough
    // to leave any plottable range. This is why the ordering of the two lines
    // in semiImplicitEulerStep is not a stylistic choice.
    let s = { positions: [1], velocities: [0], t: 0 };
    for (let i = 0; i < 300; i++) s = explicitEulerStep(s, 1.5, shoAccel(1));
    expect(Math.abs(s.positions[0])).toBeGreaterThan(1e30);
  });

  it('is first-order accurate', () => {
    const omega = 1;
    const errAt = (dt: number) => {
      const steps = Math.round(1 / dt);
      let s = { positions: [1], velocities: [0], t: 0 };
      for (let i = 0; i < steps; i++) s = semiImplicitEulerStep(s, dt, shoAccel(omega));
      return Math.abs(s.positions[0] - Math.cos(1));
    };
    // Halving the step halves the error — first order, not second.
    const ratio = errAt(0.002) / errAt(0.001);
    expect(ratio).toBeGreaterThan(1.7);
    expect(ratio).toBeLessThan(2.3);
  });

  it('handles a velocity-dependent force', () => {
    // Pure linear drag v̇ = −c·v, v(t) = v₀e^{−ct}.
    const c = 2;
    const drag = (_p: number[], v: number[]): number[] => [-c * v[0]];
    const errAt = (dt: number) => {
      const steps = Math.round(1 / dt);
      let s = { positions: [0], velocities: [5], t: 0 };
      for (let i = 0; i < steps; i++) s = semiImplicitEulerDampedStep(s, dt, drag);
      return Math.abs(s.velocities[0] - 5 * Math.exp(-c));
    };
    expect(errAt(0.001)).toBeLessThan(1e-2);
    const ratio = errAt(0.002) / errAt(0.001);
    expect(ratio).toBeGreaterThan(1.7);
    expect(ratio).toBeLessThan(2.3);
  });

  it('applies exponential drag exactly and never reverses the velocity', () => {
    expect(applyLinearDrag([5], 3, 0.4)[0]).toBeCloseTo(5 * Math.exp(-1.2), 12);
    expect(applyLinearDrag([2, -4], 0, 1)).toEqual([2, -4]);
    // b·dt/m = 100 would make the explicit form v·(1 − 100) hurl the object
    // backwards at 99× its speed. The exponential form stays in (0, v₀].
    const extreme = applyLinearDrag([7], 100, 1)[0];
    expect(extreme).toBeGreaterThan(0);
    expect(extreme).toBeLessThan(1e-40);
  });

  it('samples on the requested stride', () => {
    const traj = integrateSemiImplicit([1], [0], 0.01, 100, shoAccel(1), 25);
    expect(traj.times.length).toBe(5);
    expect(traj.times[0]).toBe(0);
    expect(traj.times[4]).toBeCloseTo(1, 12);
    expect(traj.positions.length).toBe(5);
    expect(traj.velocities.length).toBe(5);
  });
});
