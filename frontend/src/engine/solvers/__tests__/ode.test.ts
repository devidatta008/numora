/**
 * Generic ODE driver + event detection.
 *
 * Events are the reason this module exists on top of `integrators/`, so the bulk
 * of the suite is about them, and each assertion is against an analytic value
 * rather than a recorded number:
 *
 *  - a projectile's landing time is `2v₀/g`, so the located crossing is checked
 *    against that, not against whatever the root-finder happened to return
 *  - a perfectly elastic bounce conserves energy *exactly*, so the drift over
 *    eleven bounces is the honest test of whether the crossing is being located
 *    or merely noticed a step late
 *  - `sin t` has known zeros, so `direction` and `cooldown` are counted against
 *    π, 2π, 3π
 *
 * Two tests deliberately pin *limitations* rather than capabilities — a guard
 * that crosses twice inside one step is invisible, and a guard sitting exactly on
 * zero is not a crossing. Both are consequences of endpoint sign comparison, both
 * are load-bearing for callers, so both are written down as tests.
 */

import { describe, it, expect } from 'vitest';
import {
  integrateOde,
  interpolateState,
  invariantOverTrajectory,
  invariantDrift,
  forwardEulerStep,
  reflect,
  clampReflect,
  setComponent,
  type DerivativeFunction,
  type OdeEvent,
} from '../ode';

const G = 9.81;

/** y' = −y, y(0) = 1 ⟹ y(t) = e^(−t). */
const decay: DerivativeFunction = (_t, y) => [-y[0]];

/** y' = y², y(0) = 1 ⟹ y(t) = 1/(1−t): singular at t = 1. */
const blowUp: DerivativeFunction = (_t, y) => [y[0] * y[0]];

/** [y, v] under constant gravity. */
const gravity: DerivativeFunction = (_t, s) => [s[1], -G];

/** [x, v] for x'' = −ω²x. */
const sho =
  (omega: number): DerivativeFunction =>
  (_t, s) => [s[1], -omega * omega * s[0]];

/** y' = 1, y(0) = 0 ⟹ y(t) = t. Lets a guard be read directly as a time. */
const clock: DerivativeFunction = () => [1];

function last<T>(xs: T[]): T {
  return xs[xs.length - 1];
}
const finalState = (traj: { states: number[][] }): number[] => last(traj.states);

/** Total energy of the bouncing ball, per unit mass. */
const ballEnergy = (_t: number, s: number[]): number => 0.5 * s[1] * s[1] + G * s[0];

describe('integrateOde — basic integration', () => {
  it('matches the analytic solution of exponential decay with rk45', () => {
    const traj = integrateOde([1], decay, { t1: 1, tolerance: 1e-12 });
    expect(traj.completed).toBe(true);
    expect(traj.terminatedBy).toBe('reached_t1');
    expect(Math.abs(finalState(traj)[0] - Math.exp(-1))).toBeLessThan(1e-11);
  });

  it('lands exactly on t1 rather than a float hair short of it', () => {
    const traj = integrateOde([1], decay, { t1: 1, tolerance: 1e-10 });
    // Not `toBeCloseTo`: the driver clips its final step to `t1`, so this is an
    // exact-equality guarantee a scrubber can rely on for its right-hand end.
    expect(last(traj.times)).toBe(1);
  });

  it('takes exactly the requested number of fixed rk4 steps', () => {
    const dt = 1 / 1024; // a power of two, so `t` accumulates without drift
    const traj = integrateOde([1], decay, { t1: 1, integrator: 'rk4', dt });
    expect(traj.accepted).toBe(1024);
    expect(traj.rejected).toBe(0);
    expect(traj.times).toHaveLength(1025);
    expect(Math.abs(finalState(traj)[0] - Math.exp(-1))).toBeLessThan(1e-12);
  });

  it('is first-order accurate with the euler integrator', () => {
    const errorAt = (dt: number): number => {
      const traj = integrateOde([1], decay, { t1: 1, integrator: 'euler', dt });
      return Math.abs(finalState(traj)[0] - Math.exp(-1));
    };
    const coarse = errorAt(0.01);
    const fine = errorAt(0.005);
    // Halving the step halves the error: first order, as advertised.
    expect(coarse / fine).toBeGreaterThan(1.9);
    expect(coarse / fine).toBeLessThan(2.1);
  });

  it('holds the energy of a harmonic oscillator over ten periods', () => {
    const traj = integrateOde([1, 0], sho(1), { t1: 20 * Math.PI, tolerance: 1e-12 });
    const energy = invariantOverTrajectory(traj, (_t, s) => 0.5 * (s[1] * s[1] + s[0] * s[0]));
    expect(invariantDrift(energy)).toBeLessThan(1e-8);
  });

  it('reports sample times that strictly increase', () => {
    const traj = integrateOde([1, 0], gravity, {
      t1: 6,
      maxDt: 0.05,
      events: [{ name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1) }],
    });
    expect(traj.events.length).toBeGreaterThan(3);
    let monotonic = true;
    for (let i = 1; i < traj.times.length; i++) {
      if (!(traj.times[i] > traj.times[i - 1])) monotonic = false;
    }
    // The event straddle pushes two samples per bounce; `pushSample` is what keeps
    // them distinct, and `findSegment` is only valid while this holds.
    expect(monotonic).toBe(true);
    expect(traj.times).toHaveLength(traj.states.length);
  });
});

describe('integrateOde — span handling', () => {
  it('returns just the initial state for a zero span', () => {
    const traj = integrateOde([3, 4], gravity, { t1: 0 });
    expect(traj.completed).toBe(true);
    expect(traj.terminatedBy).toBe('reached_t1');
    expect(traj.times).toEqual([0]);
    expect(traj.states).toEqual([[3, 4]]);
    expect(traj.accepted).toBe(0);
  });

  it('refuses a negative span instead of silently reversing it', () => {
    const traj = integrateOde([1], decay, { t0: 1, t1: 0 });
    expect(traj.completed).toBe(false);
    expect(traj.terminatedBy).toBe('invalid_span');
    expect(traj.times).toEqual([1]);
  });

  it('refuses a non-finite span', () => {
    expect(integrateOde([1], decay, { t1: Infinity }).terminatedBy).toBe('invalid_span');
    expect(integrateOde([1], decay, { t1: NaN }).terminatedBy).toBe('invalid_span');
  });

  it('does not mutate the initial state array it was handed', () => {
    const y0 = [1, 0];
    integrateOde(y0, gravity, { t1: 1 });
    expect(y0).toEqual([1, 0]);
  });
});

describe('integrateOde — termination', () => {
  it('stops on the stop condition, at the first sample that satisfies it', () => {
    const dt = 1e-4;
    const traj = integrateOde([1], decay, {
      t1: 5,
      integrator: 'rk4',
      dt,
      stop: (_t, y) => y[0] < 0.5,
    });
    expect(traj.terminatedBy).toBe('stop_condition');
    expect(traj.completed).toBe(false);
    expect(finalState(traj)[0]).toBeLessThan(0.5);
    // e^(−t) = ½ at t = ln 2, and the stop is tested after each accepted step,
    // so the reported time overshoots by less than one step and never undershoots.
    const overshoot = last(traj.times) - Math.LN2;
    expect(overshoot).toBeGreaterThan(0);
    expect(overshoot).toBeLessThanOrEqual(dt * 1.01);
  });

  it('stops at maxSteps', () => {
    const traj = integrateOde([1], decay, { t1: 5, integrator: 'rk4', dt: 1e-3, maxSteps: 10 });
    expect(traj.terminatedBy).toBe('max_steps');
    expect(traj.accepted).toBe(10);
  });

  it('reports non_finite rather than carrying Infinity past a singularity', () => {
    const traj = integrateOde([1], blowUp, { t1: 2, integrator: 'rk4', dt: 0.01 });
    expect(traj.terminatedBy).toBe('non_finite');
    expect(traj.completed).toBe(false);
    // Every *retained* sample is still finite — the poisoned step is dropped.
    expect(traj.states.every((s) => s.every(Number.isFinite))).toBe(true);
  });

  it('reports min_dt when the step floor is reached', () => {
    const traj = integrateOde([1], blowUp, { t1: 2, dt: 1, minDt: 0.5, tolerance: 1e-14 });
    expect(traj.terminatedBy).toBe('min_dt');
    expect(traj.rejected).toBeGreaterThan(0);
  });
});

describe('integrateOde — event location', () => {
  it('locates a landing at the analytic time and stops there', () => {
    const v0 = 10;
    const landing = (2 * v0) / G;
    const traj = integrateOde([0, v0], gravity, {
      t1: 5,
      tolerance: 1e-12,
      maxDt: 0.25,
      events: [{ name: 'landing', guard: (_t, s) => s[0], direction: 'down', terminal: true }],
    });

    expect(traj.terminatedBy).toBe('event:landing');
    expect(traj.completed).toBe(false);
    expect(traj.events).toHaveLength(1);
    expect(traj.events[0].located).toBe(true);
    expect(Math.abs(traj.events[0].t - landing)).toBeLessThan(1e-9);
    // The trajectory must end *at* the event, not at the end of the step that
    // found it: "stops when it hits the ground" cannot leave a sample underground.
    expect(last(traj.times)).toBe(traj.events[0].t);
    expect(Math.abs(finalState(traj)[0])).toBeLessThan(1e-8);
  });

  it('does not fire for a guard that starts exactly on zero', () => {
    // The ball is released *on* the floor with the bounce guard already at zero.
    // Endpoint comparison treats zero as "not yet crossed", which is what lets
    // this scene start at all instead of bouncing at t = 0.
    const traj = integrateOde([0, 5], gravity, {
      t1: 2,
      maxDt: 0.1,
      events: [{ name: 'floor', guard: (_t, s) => s[0], direction: 'down', terminal: true }],
    });
    expect(traj.events).toHaveLength(1);
    expect(traj.events[0].t).toBeGreaterThan(1);
  });

  it('cannot see a guard that crosses twice inside one step', () => {
    // A limitation, pinned deliberately: crossings are found by comparing the
    // guard at the two ends of a step, so an even number of them is invisible.
    // This is why a scene with events must cap `maxDt`.
    const dip: OdeEvent = { name: 'dip', guard: (t) => (t - 0.4) * (t - 0.6) };
    const oneStep = integrateOde([0], clock, { t1: 1, integrator: 'rk4', dt: 1, events: [dip] });
    expect(oneStep.accepted).toBe(1);
    expect(oneStep.events).toHaveLength(0);

    // Halving the step brackets each root separately and both appear.
    const finer = integrateOde([0], clock, { t1: 1, integrator: 'rk4', dt: 0.5, events: [dip] });
    expect(finer.events).toHaveLength(2);
    expect(finer.events[0].t).toBeCloseTo(0.4, 9);
    expect(finer.events[1].t).toBeCloseTo(0.6, 9);
  });

  it('filters crossings by direction against the zeros of sin', () => {
    const t1 = 3 * Math.PI + 0.5;
    const count = (direction: 'up' | 'down' | 'any'): number[] =>
      integrateOde([0], clock, {
        t1,
        integrator: 'rk4',
        dt: 0.01,
        events: [{ name: 'zero', guard: (t) => Math.sin(t), direction }],
      }).events.map((e) => e.t);

    // sin leaves zero upward at t = 0 — but the guard *starts* there, so that one
    // is not a crossing. The crossings inside the span are π (down), 2π (up), 3π (down).
    const down = count('down');
    const up = count('up');
    const any = count('any');

    expect(down).toHaveLength(2);
    expect(down[0]).toBeCloseTo(Math.PI, 9);
    expect(down[1]).toBeCloseTo(3 * Math.PI, 9);

    expect(up).toHaveLength(1);
    expect(up[0]).toBeCloseTo(2 * Math.PI, 9);

    expect(any).toHaveLength(3);
    expect(any[2]).toBeCloseTo(3 * Math.PI, 9);
  });

  it('records every observer crossing inside a single step, in time order', () => {
    // The regression test for keeping only the earliest crossing: the committed
    // step moves each guard past its zero, so a dropped crossing is dropped for good.
    const traj = integrateOde([0], clock, {
      t1: 1,
      integrator: 'rk4',
      dt: 1, // one step spanning both crossings
      events: [
        { name: 'A', guard: (_t, y) => y[0] - 0.3, direction: 'up' },
        { name: 'B', guard: (_t, y) => y[0] - 0.6, direction: 'up' },
      ],
    });

    expect(traj.events.map((e) => e.name)).toEqual(['A', 'B']);
    expect(traj.events[0].t).toBeCloseTo(0.3, 9);
    expect(traj.events[1].t).toBeCloseTo(0.6, 9);
    // Observers are continuous, so the step itself still stands.
    expect(traj.accepted).toBe(1);
    expect(traj.completed).toBe(true);
  });

  it('honours an observer before restarting at a state-changing event in the same step', () => {
    // A ball thrown upward from y = 1 passes its apex and then hits the floor.
    // One step spans both: the apex is an observer, the impact restarts the step.
    const y0 = 1;
    const v0 = 2;
    const apex = v0 / G;
    const impact = (v0 + Math.sqrt(v0 * v0 + 2 * G * y0)) / G;
    const t1 = 0.75; // after the impact, before any second apex

    const traj = integrateOde([y0, v0], gravity, {
      t1,
      integrator: 'rk4',
      dt: t1, // deliberately one step over the whole span
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1) },
        { name: 'apex', guard: (_t, s) => s[1], direction: 'down' },
      ],
    });

    // Declared bounce-first, but reported in crossing order — the apex comes first
    // in time and an earlier observer must not be lost to a later restart.
    expect(traj.events.map((e) => e.name)).toEqual(['apex', 'bounce']);
    expect(Math.abs(traj.events[0].t - apex)).toBeLessThan(1e-9);
    expect(Math.abs(traj.events[1].t - impact)).toBeLessThan(1e-9);

    // The apex observed the real turning point: v = 0 and y at its maximum.
    expect(Math.abs(traj.events[0].stateBefore[1])).toBeLessThan(1e-8);
    expect(traj.events[0].stateBefore[0]).toBeCloseTo(y0 + (v0 * v0) / (2 * G), 8);

    // The impact reversed the velocity and integration resumed from the floor.
    expect(traj.events[1].stateAfter[1]).toBeCloseTo(Math.sqrt(v0 * v0 + 2 * G * y0), 8);
    expect(traj.completed).toBe(true);
    expect(finalState(traj)[0]).toBeGreaterThan(0);
    expect(finalState(traj)[1]).toBeGreaterThan(0);
  });

  it('re-arms a guard that a state jump moves back below its threshold', () => {
    // The jump is not a crossing of the continuous solution, so every other guard
    // is re-baselined at the post-event state. Here that re-arms the observer:
    // resetting y to 0 puts it below 0.3 again, so passing 0.3 a second time is a
    // genuinely new event rather than a duplicate of the first.
    const traj = integrateOde([0], clock, {
      t1: 1,
      integrator: 'rk4',
      dt: 1,
      events: [
        { name: 'watch', guard: (_t, y) => y[0] - 0.3, direction: 'up' },
        { name: 'reset', guard: (_t, y) => y[0] - 0.6, direction: 'up', apply: setComponent(0, 0) },
      ],
    });

    expect(traj.events.map((e) => e.name)).toEqual(['watch', 'reset', 'watch']);
    expect(traj.events[0].t).toBeCloseTo(0.3, 9);
    expect(traj.events[1].t).toBeCloseTo(0.6, 9);
    // y restarts from 0 at t ≈ 0.6, so it reaches 0.3 again at t ≈ 0.9.
    expect(traj.events[2].t).toBeCloseTo(0.9, 8);
    expect(traj.events[1].stateBefore[0]).toBeCloseTo(0.6, 9);
    expect(traj.events[1].stateAfter[0]).toBe(0);
    // `reset` itself does not re-arm: its guard is blacked out while it sits on
    // zero, and y only climbs back to 0.4 before t1, so it fires exactly once.
    expect(traj.completed).toBe(true);
    expect(finalState(traj)[0]).toBeCloseTo(0.4, 9);
  });

  it('leaves the state untouched for an observer event', () => {
    const withObserver = integrateOde([1], decay, {
      t1: 1,
      integrator: 'rk4',
      dt: 1 / 64,
      events: [{ name: 'half', guard: (_t, y) => y[0] - 0.5, direction: 'down' }],
    });
    const without = integrateOde([1], decay, { t1: 1, integrator: 'rk4', dt: 1 / 64 });

    expect(withObserver.events).toHaveLength(1);
    expect(withObserver.events[0].stateAfter).toEqual(withObserver.events[0].stateBefore);
    expect(withObserver.accepted).toBe(without.accepted);
    expect(finalState(withObserver)).toEqual(finalState(without));
  });

  it('ignores a guard that is not finite instead of throwing', () => {
    const traj = integrateOde([1], decay, {
      t1: 1,
      integrator: 'rk4',
      dt: 0.01,
      events: [
        { name: 'nan', guard: () => NaN },
        { name: 'inf', guard: () => Infinity },
      ],
    });
    expect(traj.events).toHaveLength(0);
    expect(traj.terminatedBy).toBe('reached_t1');
  });
});

describe('integrateOde — bouncing ball', () => {
  /** Fall from `h` takes √(2h/g); each elastic-scaled flight is twice that. */
  const firstImpact = (h: number): number => Math.sqrt((2 * h) / G);

  it('places successive bounces at their analytic times', () => {
    const h = 1;
    const r = 0.5;
    const first = firstImpact(h);
    const traj = integrateOde([h, 0], gravity, {
      t1: 1.3,
      tolerance: 1e-12,
      maxDt: 0.05,
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1, 0, r) },
      ],
    });

    // Each flight after impact n lasts 2·rⁿ·√(2h/g), so with r = ½ the impacts
    // land at √(2h/g) × {1, 2, 2.5, 2.75, …}.
    const expected = [first, first * 2, first * 2.5];
    expect(traj.events.length).toBeGreaterThanOrEqual(3);
    for (let i = 0; i < expected.length; i++) {
      expect(Math.abs(traj.events[i].t - expected[i])).toBeLessThan(1e-8);
    }
  });

  it('scales the rebound speed by the restitution at every bounce', () => {
    const r = 0.6;
    const traj = integrateOde([1, 0], gravity, {
      t1: 2,
      tolerance: 1e-12,
      maxDt: 0.05,
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1, 0, r) },
      ],
    });

    expect(traj.events.length).toBeGreaterThan(2);
    for (const e of traj.events) {
      expect(Math.abs(e.stateAfter[1] + r * e.stateBefore[1])).toBeLessThan(1e-9);
      // `clampReflect` snaps the position back onto the wall so hundreds of
      // bounces cannot accumulate the root-finder's residual into a sunken ball.
      expect(e.stateAfter[0]).toBe(0);
    }
  });

  it('conserves energy across eleven perfectly elastic bounces', () => {
    // The motivating case for the whole module. Reflecting at the end of the step
    // that noticed the crossing — rather than at the crossing — leaks energy
    // visibly within a few seconds; this is the assertion that catches that.
    const h = 1;
    const t1 = 10;
    const traj = integrateOde([h, 0], gravity, {
      t1,
      tolerance: 1e-12,
      // Capped so no step can straddle two bounces; see the twice-in-one-step test.
      maxDt: 0.05,
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1, 0, 1) },
      ],
    });

    const period = 2 * firstImpact(h);
    const expectedBounces = 1 + Math.floor((t1 - firstImpact(h)) / period);
    expect(traj.events).toHaveLength(expectedBounces);
    expect(traj.completed).toBe(true);
    expect(invariantDrift(invariantOverTrajectory(traj, ballEnergy))).toBeLessThan(1e-8);
  });

  it('disables an event after maxCount firings', () => {
    const traj = integrateOde([1, 0], gravity, {
      t1: 5,
      maxDt: 0.05,
      events: [
        {
          name: 'bounce',
          guard: (_t, s) => s[0],
          direction: 'down',
          apply: clampReflect(0, 1, 0, 1),
          maxCount: 2,
        },
      ],
    });
    expect(traj.events).toHaveLength(2);
    // With the guard retired the ball falls straight through the floor.
    expect(finalState(traj)[0]).toBeLessThan(0);
    expect(traj.terminatedBy).toBe('reached_t1');
  });

  it('applies a cooldown against the located crossing time', () => {
    const traj = integrateOde([0], clock, {
      t1: 3 * Math.PI + 0.5,
      integrator: 'rk4',
      dt: 0.01,
      events: [{ name: 'zero', guard: (t) => Math.sin(t), cooldown: 4 }],
    });
    // Crossings sit at π, 2π, 3π. 2π − π ≈ 3.14 is inside the cooldown and is
    // suppressed; 3π − π ≈ 6.28 is outside it and fires.
    expect(traj.events).toHaveLength(2);
    expect(traj.events[0].t).toBeCloseTo(Math.PI, 9);
    expect(traj.events[1].t).toBeCloseTo(3 * Math.PI, 9);
  });

  it('stops at maxEvents so an inelastic ball cannot spin forever', () => {
    const traj = integrateOde([1, 0], gravity, {
      t1: 100,
      maxDt: 0.05,
      maxEvents: 5,
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1, 0, 0.9) },
      ],
    });
    expect(traj.terminatedBy).toBe('max_events');
    expect(traj.events).toHaveLength(5);
    expect(traj.completed).toBe(false);
  });
});

describe('interpolateState', () => {
  const linear = integrateOde([0], clock, { t1: 1, integrator: 'rk4', dt: 0.25 });

  it('reproduces a sample exactly at its own time', () => {
    for (let i = 0; i < linear.times.length; i++) {
      expect(interpolateState(linear, linear.times[i])).toEqual(linear.states[i]);
    }
  });

  it('is exact between samples for a linear solution', () => {
    expect(interpolateState(linear, 0.55)[0]).toBeCloseTo(0.55, 12);
    expect(interpolateState(linear, 0.125)[0]).toBeCloseTo(0.125, 12);
  });

  it('clamps outside the integrated range instead of extrapolating', () => {
    expect(interpolateState(linear, -10)).toEqual([0]);
    expect(interpolateState(linear, 10)).toEqual(finalState(linear));
  });

  it('handles empty and single-sample trajectories', () => {
    expect(interpolateState({ times: [], states: [] }, 0)).toEqual([]);
    expect(interpolateState({ times: [2], states: [[7, 8]] }, 99)).toEqual([7, 8]);
  });

  it('shows the discontinuity at a bounce rather than gliding through it', () => {
    const traj = integrateOde([1, 0], gravity, {
      t1: 1,
      tolerance: 1e-12,
      maxDt: 0.05,
      events: [
        { name: 'bounce', guard: (_t, s) => s[0], direction: 'down', apply: clampReflect(0, 1) },
      ],
    });
    const tEvent = traj.events[0].t;
    const before = interpolateState(traj, tEvent - 1e-6);
    const after = interpolateState(traj, tEvent + 1e-6);
    // The straddling sample pair is what makes the velocity flip visible to a
    // renderer sampling either side of the impact.
    expect(before[1]).toBeLessThan(0);
    expect(after[1]).toBeGreaterThan(0);
  });
});

describe('invariants', () => {
  it('evaluates an invariant at every sample', () => {
    const traj = integrateOde([1, 0], gravity, { t1: 1, maxDt: 0.1 });
    expect(invariantOverTrajectory(traj, ballEnergy)).toHaveLength(traj.times.length);
  });

  it('measures the full range, not the endpoints', () => {
    // An oscillating invariant returns to where it started; endpoint-differencing
    // would call that zero drift for something visibly breathing.
    expect(invariantDrift([2, 3, 1, 2])).toBeCloseTo(1, 12);
  });

  it('falls back to the absolute range for an invariant that is legitimately zero', () => {
    expect(invariantDrift([0, 1, -1])).toBeCloseTo(2, 12);
  });

  it('ignores non-finite samples, and reports NaN when nothing is finite', () => {
    expect(invariantDrift([1, Infinity, 2])).toBeCloseTo(1, 12);
    expect(invariantDrift([])).toBeNaN();
    expect(invariantDrift([NaN, Infinity])).toBeNaN();
  });
});

describe('event actions', () => {
  it('reflect scales and reverses one component without mutating its input', () => {
    const y = [1, -4];
    expect(reflect(1, 0.5)(0, y)).toEqual([1, 2]);
    expect(y).toEqual([1, -4]);
    expect(reflect(1)(0, [1, -4])).toEqual([1, 4]);
  });

  it('clampReflect snaps the position onto the wall', () => {
    expect(clampReflect(0, 1, 2, 0.5)(0, [1.9999, -6])).toEqual([2, 3]);
    // Default wall is the origin and the default bounce is elastic.
    expect(clampReflect(0, 1)(0, [-1e-13, -6])).toEqual([0, 6]);
  });

  it('setComponent overwrites exactly one component', () => {
    const y = [1, 2, 3];
    expect(setComponent(2, 9)(0, y)).toEqual([1, 2, 9]);
    expect(y).toEqual([1, 2, 3]);
  });
});

describe('forwardEulerStep', () => {
  it('takes the textbook step', () => {
    expect(forwardEulerStep([1], 0, 0.1, decay)).toEqual([0.9]);
  });

  it('is the unstable contrast case the stability lesson needs', () => {
    // y' = −y with dt = 2.5 has |1 − dt| = 1.5 > 1, so the amplitude grows and
    // the sign alternates — the failure students are meant to see.
    let y = [1];
    for (let i = 0; i < 6; i++) y = forwardEulerStep(y, 0, 2.5, decay);
    expect(Math.abs(y[0])).toBeGreaterThan(1);
  });
});
