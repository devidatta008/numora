/**
 * Model runner tests.
 *
 * Six things carry the weight here, because they are what a spec author would
 * actually get wrong:
 *
 * 1. **A declared model beats a hand-written formula.** A pendulum integrated
 *    from `theta'' = -(g/L)sin(theta)` at small amplitude must match the
 *    closed-form `theta0*cos(sqrt(g/L)*t)` — that is the whole claim of Phase 3.
 * 2. **Nonlinearity is real.** At large amplitude the same pendulum must be
 *    measurably *slower* than the small-angle formula, which is exactly the
 *    physics a pre-solved `cos(w*t)` render formula cannot express.
 * 3. **Events fire where they should.** A ball dropped from `h` bounces at
 *    `sqrt(2h/g)` and rises to `e^2*h`. This tests the signed-guard compilation:
 *    a boolean guard would place the bounce late and lose energy.
 * 4. **Invariants are computed from state, not faked.** Energy drift over a
 *    hundred pendulum swings is small; a deliberately lossy integrator's is not.
 * 5. **The cache is a cache.** Same inputs → same object; changed param → new run.
 * 6. **Unwired kinds admit it.** `supported: false` and a warning naming the kind
 *    — no plausible-looking frame of zeroes.
 */

import { describe, it, expect } from 'vitest';
import {
  type ModelSpec,
  SUPPORTED_MODEL_KINDS,
  clearModelCache,
  horizonFor,
  isModelKindSupported,
  modelCacheSize,
  modelParamHash,
  resolveHorizon,
  runModel,
  sampleModel,
  worstDrift,
} from '../model_runner';

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const pendulum: ModelSpec = {
  kind: 'ode',
  state: ['theta', 'omega'],
  derivatives: {
    theta: 'omega',
    omega: '-(g/L)*sin(theta)',
  },
  initial: { theta: 'theta0', omega: '0' },
  integrator: 'rk45',
  invariants: [{ name: 'E', expr: '0.5*L^2*omega^2 + g*L*(1-cos(theta))' }],
  t_max: 10,
};

const bouncingBall: ModelSpec = {
  kind: 'ode',
  state: ['y', 'vy'],
  derivatives: { y: 'vy', vy: '-g' },
  initial: { y: 'h', vy: '0' },
  integrator: 'rk45',
  events: [
    {
      name: 'bounce',
      when: 'y < 0',
      action: 'reflect',
      restitution: 'e',
      cooldown: 1e-6,
    },
  ],
  t_max: 5,
};

const analyticSHM: ModelSpec = {
  kind: 'analytic',
  state: ['x', 'v'],
  expressions: {
    x: 'A*cos(w*t)',
    v: '-A*w*sin(w*t)',
  },
  t_max: 4,
  samples: 50,
};

// ---------------------------------------------------------------------------

describe('model runner — kind: ode, linear regime', () => {
  it('matches the small-angle closed form for a pendulum', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.02 };
    const w = Math.sqrt(params.g / params.L);

    for (const t of [0, 0.3, 1.1, 2.7, 5.0, 9.5]) {
      const frame = sampleModel(pendulum, params, t);
      const exact = params.theta0 * Math.cos(w * t);
      // 4 digits, not more, and the gap is physics rather than numerics: the real
      // pendulum's period is longer than the linear one by theta0^2/16 ≈ 2.5e-5
      // relative, which over 9.5 s of phase accumulates to ~2e-5 in theta. Demanding
      // 5 digits here would be demanding that the integrator reproduce an
      // approximation it is deliberately more accurate than.
      expect(frame.state.theta).toBeCloseTo(exact, 4);
    }
  });

  it('reports the velocity as the derivative of the position', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.02 };
    const w = Math.sqrt(params.g / params.L);
    const frame = sampleModel(pendulum, params, 1.3);
    expect(frame.state.omega).toBeCloseTo(-params.theta0 * w * Math.sin(w * 1.3), 4);
  });

  it('starts exactly at the declared initial condition', () => {
    clearModelCache();
    const frame = sampleModel(pendulum, { g: 9.81, L: 1, theta0: 0.35 }, 0);
    expect(frame.state.theta).toBeCloseTo(0.35, 12);
    expect(frame.state.omega).toBeCloseTo(0, 12);
  });

  it('resolves initial values through formulas, not just literals', () => {
    clearModelCache();
    const degrees: ModelSpec = {
      ...pendulum,
      initial: { theta: 'theta_deg*PI/180', omega: '0' },
    };
    const frame = sampleModel(degrees, { g: 9.81, L: 1, theta_deg: 30 }, 0);
    expect(frame.state.theta).toBeCloseTo(Math.PI / 6, 12);
  });
});

describe('model runner — explicit time dependence', () => {
  it('injects t into derivative formulas', () => {
    clearModelCache();
    // dx/dt = cos(t) with x(0) = 0 integrates to sin(t) exactly. If `t` were not
    // in the scratch bag this would be NaN, and if it were stale it would be a ramp.
    const driven: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: 'cos(t)' },
      initial: { x: '0' },
      t_max: 10,
    };
    // 4 digits, not more: the residual is linear interpolation between stored
    // samples, ~h²·|x''|/8 with h = 10/600, i.e. a few times 1e-5. The
    // integrator itself is far more accurate than that; the grid is the limit.
    for (const t of [0.5, 2.3, 5.0, 9.9]) {
      const frame = sampleModel(driven, {}, t);
      expect(frame.state.x).toBeCloseTo(Math.sin(t), 4);
    }
  });

  it('runs the blueprint’s driven, damped pendulum to a bounded steady state', () => {
    clearModelCache();
    // The blueprint's own flagship model block, verbatim in structure:
    //   omega' = -(g/L)*sin(theta) - b*omega + A*cos(wd*t)
    const driven: ModelSpec = {
      kind: 'ode',
      state: ['theta', 'omega'],
      derivatives: {
        theta: 'omega',
        omega: '-(g/L)*sin(theta) - b*omega + A*cos(wd*t)',
      },
      initial: { theta: 'theta0*PI/180', omega: '0' },
      integrator: 'rk45',
      invariants: [{ name: 'E', expr: '0.5*m*L^2*omega^2 + m*g*L*(1-cos(theta))' }],
      t_max: 40,
    };
    const params = { g: 9.81, L: 1, m: 1, b: 0.5, A: 1.2, wd: 2.0, theta0: 15 };
    const run = runModel(driven, params);

    expect(run.supported).toBe(true);
    expect(run.warnings).toEqual([]);
    expect(run.completed).toBe(true);
    expect(run.states.every((s) => s.every(Number.isFinite))).toBe(true);

    // Damping bounds the motion: the drive puts in as much as friction takes out,
    // so theta stays well short of going over the top.
    const iTheta = run.stateNames.indexOf('theta');
    let peak = 0;
    for (const s of run.states) peak = Math.max(peak, Math.abs(s[iTheta]));
    expect(peak).toBeLessThan(Math.PI);

    // Energy is NOT conserved here — drive and damping both act — so a real drift
    // number must say so. This is the control for the conservation badge: a
    // non-conservative system must not read as conserved.
    expect(run.drift.E).toBeGreaterThan(0.1);
  });

  it('decays to rest when damped and undriven', () => {
    clearModelCache();
    const damped: ModelSpec = {
      kind: 'ode',
      state: ['theta', 'omega'],
      derivatives: { theta: 'omega', omega: '-(g/L)*sin(theta) - b*omega' },
      initial: { theta: '0.5', omega: '0' },
      t_max: 60,
    };
    const frame = sampleModel(damped, { g: 9.81, L: 1, b: 1.5 }, 60);
    expect(Math.abs(frame.state.theta)).toBeLessThan(1e-4);
    expect(Math.abs(frame.state.omega)).toBeLessThan(1e-4);
  });
});

describe('model runner — kind: ode, nonlinear regime', () => {  it('runs slower than the small-angle formula at large amplitude', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 2.0 };
    const w = Math.sqrt(params.g / params.L);
    const smallAnglePeriod = (2 * Math.PI) / w;

    // Find the first zero crossing of theta by scanning the run. A quarter period
    // for a real pendulum at 2 rad is markedly longer than T/4.
    const run = runModel(pendulum, params);
    const iTheta = run.stateNames.indexOf('theta');
    let crossing = NaN;
    for (let i = 1; i < run.times.length; i++) {
      const a = run.states[i - 1][iTheta];
      const b = run.states[i][iTheta];
      if (a > 0 && b <= 0) {
        crossing = run.times[i - 1] + ((run.times[i] - run.times[i - 1]) * a) / (a - b);
        break;
      }
    }
    expect(Number.isFinite(crossing)).toBe(true);
    // Real quarter-period exceeds the linear one; the exact ratio at theta0 = 2 rad
    // is K(sin(1))/(pi/2) ≈ 1.36, so a 15% margin is a safe, non-trivial bound.
    expect(crossing).toBeGreaterThan(smallAnglePeriod / 4 * 1.15);
    expect(crossing).toBeLessThan(smallAnglePeriod / 4 * 1.8);
  });

  it('conserves energy over a long nonlinear run', () => {
    clearModelCache();
    const run = runModel(pendulum, { g: 9.81, L: 1, theta0: 2.0 }, 100);
    expect(run.invariantValues.E).toBeDefined();
    expect(run.invariantValues.E.length).toBe(run.times.length);
    expect(run.drift.E).toBeLessThan(1e-5);
    expect(worstDrift(run)).toBe(run.drift.E);
  });

  it('shows visible drift when forced onto forward Euler', () => {
    clearModelCache();
    const euler: ModelSpec = { ...pendulum, integrator: 'euler', dt: 0.01 };
    const run = runModel(euler, { g: 9.81, L: 1, theta0: 2.0 }, 100);
    // Explicit Euler pumps energy into an oscillator; this is the control that
    // proves the drift number is measuring something real.
    expect(run.drift.E).toBeGreaterThan(1e-2);
  });
});

describe('model runner — events', () => {
  it('bounces a dropped ball at the analytic impact time', () => {
    clearModelCache();
    const params = { g: 9.81, h: 5, e: 0.8 };
    const run = runModel(bouncingBall, params);
    const tImpact = Math.sqrt((2 * params.h) / params.g);

    expect(run.events.length).toBeGreaterThan(0);
    expect(run.events[0].name).toBe('bounce');
    expect(run.events[0].t).toBeCloseTo(tImpact, 5);
    expect(run.events[0].located).toBe(true);
  });

  it('rises to e^2 times the drop height after one bounce', () => {
    clearModelCache();
    const params = { g: 9.81, h: 5, e: 0.8 };
    const run = runModel(bouncingBall, params);
    const tImpact = run.events[0].t;
    const tApex = tImpact + (params.e * Math.sqrt(2 * params.g * params.h)) / params.g;

    const frame = sampleModel(bouncingBall, params, tApex);
    expect(frame.state.y).toBeCloseTo(params.e * params.e * params.h, 3);
    expect(Math.abs(frame.state.vy)).toBeLessThan(1e-3);
  });

  it('never lets the ball sink below the floor', () => {
    clearModelCache();
    const run = runModel(bouncingBall, { g: 9.81, h: 5, e: 0.8 });
    const iy = run.stateNames.indexOf('y');
    let lowest = Infinity;
    for (const s of run.states) if (s[iy] < lowest) lowest = s[iy];
    // The root-find leaves a residual; `clampReflect` snaps it back, so the only
    // excursion below zero is one interpolation tolerance, not a growing sink.
    expect(lowest).toBeGreaterThan(-1e-6);
  });

  it('packs more bounces into the window as restitution falls (Zeno)', () => {
    clearModelCache();
    const lossy = runModel(bouncingBall, { g: 9.81, h: 5, e: 0.3 });
    clearModelCache();
    const springy = runModel(bouncingBall, { g: 9.81, h: 5, e: 0.9 });
    // Counterintuitive but correct: a springy ball takes tall, slow arcs and fits
    // only a few into five seconds, while a lossy ball's flight times shrink
    // geometrically and pile up — the bounce interval is proportional to e, so
    // small e means many quick contacts before it settles.
    expect(lossy.events.length).toBeGreaterThan(springy.events.length);
  });

  it('stops the run at a terminal event', () => {
    clearModelCache();
    const ground: ModelSpec = {
      kind: 'ode',
      state: ['y', 'vy'],
      derivatives: { y: 'vy', vy: '-g' },
      initial: { y: 'h', vy: '0' },
      events: [{ name: 'landed', when: 'y < 0', action: 'stop' }],
      t_max: 100,
    };
    const run = runModel(ground, { g: 9.81, h: 5 });
    expect(run.terminatedBy).toBe('event:landed');
    expect(run.completed).toBe(false);
    expect(run.tEnd).toBeCloseTo(Math.sqrt(10 / 9.81), 5);
  });

  it('records an observer event without changing the state', () => {
    clearModelCache();
    const apex: ModelSpec = {
      kind: 'ode',
      state: ['y', 'vy'],
      derivatives: { y: 'vy', vy: '-g' },
      initial: { y: '0', vy: 'v0' },
      events: [{ name: 'apex', when: 'vy < 0' }],
      t_max: 5,
    };
    const run = runModel(apex, { g: 9.81, v0: 20 });
    expect(run.events.length).toBe(1);
    expect(run.events[0].t).toBeCloseTo(20 / 9.81, 4);
    // Nothing was applied, so the ballistic solution is untouched at the end.
    const frame = sampleModel(apex, { g: 9.81, v0: 20 }, 4);
    expect(frame.state.y).toBeCloseTo(20 * 4 - 0.5 * 9.81 * 16, 3);
  });

  it('overwrites a state variable with action "set"', () => {
    clearModelCache();
    const wrap: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: 'v' },
      initial: { x: '0' },
      events: [{ name: 'wrap', when: 'x > 10', action: 'set', target: 'x', value: '0' }],
      t_max: 6,
    };
    const run = runModel(wrap, { v: 4 });
    expect(run.events.length).toBe(2); // crosses 10 at t = 2.5, then again at t = 5
    expect(run.events[0].t).toBeCloseTo(2.5, 5);
    expect(run.events[1].t).toBeCloseTo(5, 5);
    const frame = sampleModel(wrap, { v: 4 }, 3);
    expect(frame.state.x).toBeCloseTo(2, 4);
  });

  it('honours max_count', () => {
    clearModelCache();
    const capped: ModelSpec = {
      ...bouncingBall,
      events: [{ ...bouncingBall.events![0], max_count: 2 }],
    };
    const run = runModel(capped, { g: 9.81, h: 5, e: 0.9 });
    expect(run.events.length).toBe(2);
  });

  it('warns instead of guessing when a reflect has no findable velocity', () => {
    clearModelCache();
    // `a`'s derivative is a literal, not a state variable, so there is nothing to
    // negate and no inference rule that could invent one.
    const odd: ModelSpec = {
      kind: 'ode',
      state: ['a', 'b'],
      derivatives: { a: '-1*b', b: '0' },
      initial: { a: '2', b: '1' },
      events: [{ name: 'x', when: 'a < 0', action: 'reflect' }],
      t_max: 5,
    };
    const run = runModel(odd, {});
    expect(run.warnings.some((w) => w.includes('could not work out'))).toBe(true);
    // The event still fires as an observer rather than being dropped.
    expect(run.events.length).toBe(1);
    expect(run.events[0].t).toBeCloseTo(2, 5);
  });
});

describe('model runner — signed guard compilation', () => {
  it('gives "<" a downward direction, so a rising crossing does not fire', () => {
    clearModelCache();
    const rising: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: '1' },
      initial: { x: '-5' },
      events: [{ name: 'down', when: 'x < 0' }],
      t_max: 10,
    };
    const run = runModel(rising, {});
    expect(run.events.length).toBe(0);
  });

  it('gives ">" an upward direction and locates the crossing exactly', () => {
    clearModelCache();
    const rising: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: '1' },
      initial: { x: '-5' },
      events: [{ name: 'up', when: 'x > 0' }],
      t_max: 10,
    };
    const run = runModel(rising, {});
    expect(run.events.length).toBe(1);
    expect(run.events[0].t).toBeCloseTo(5, 8);
  });

  it('handles a non-zero threshold on the right-hand side', () => {
    clearModelCache();
    const threshold: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: '2' },
      initial: { x: '0' },
      events: [{ name: 'hit', when: 'x > 7' }],
      t_max: 10,
    };
    const run = runModel(threshold, {});
    expect(run.events[0].t).toBeCloseTo(3.5, 8);
  });

  it('accepts a bare expression as a guard with an explicit direction', () => {
    clearModelCache();
    const bare: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: '-1' },
      initial: { x: '3' },
      events: [{ name: 'zero', when: 'x', direction: 'down' }],
      t_max: 10,
    };
    const run = runModel(bare, {});
    expect(run.events.length).toBe(1);
    expect(run.events[0].t).toBeCloseTo(3, 8);
  });

  it('compiles a compound guard over several state variables', () => {
    clearModelCache();
    const radial: ModelSpec = {
      kind: 'ode',
      state: ['x', 'y'],
      derivatives: { x: '1', y: '1' },
      initial: { x: '0', y: '0' },
      events: [{ name: 'escaped', when: 'sqrt(x^2 + y^2) > 5' }],
      t_max: 10,
    };
    const run = runModel(radial, {});
    // x = y = t, so r = t*sqrt(2) and r = 5 at t = 5/sqrt(2).
    expect(run.events[0].t).toBeCloseTo(5 / Math.SQRT2, 6);
  });
});

describe('model runner — kind: analytic', () => {
  it('evaluates the closed form exactly rather than interpolating', () => {
    clearModelCache();
    const params = { A: 3, w: 2 };
    // A time deliberately off the sample grid: 4/49 spacing means 1.234 is not a node.
    const frame = sampleModel(analyticSHM, params, 1.234);
    expect(frame.state.x).toBeCloseTo(3 * Math.cos(2 * 1.234), 12);
    expect(frame.state.v).toBeCloseTo(-3 * 2 * Math.sin(2 * 1.234), 12);
  });

  it('still stores a sample grid for plots and drift', () => {
    clearModelCache();
    const run = runModel(analyticSHM, { A: 3, w: 2 });
    expect(run.times.length).toBe(50);
    expect(run.states.length).toBe(50);
    expect(run.times[0]).toBe(0);
    expect(run.times[49]).toBeCloseTo(4, 12);
    expect(run.completed).toBe(true);
  });

  it('computes invariants from analytic state', () => {
    clearModelCache();
    const withEnergy: ModelSpec = {
      ...analyticSHM,
      invariants: [{ name: 'E', expr: '0.5*v^2 + 0.5*w^2*x^2' }],
    };
    const run = runModel(withEnergy, { A: 3, w: 2 });
    expect(run.drift.E).toBeLessThan(1e-12);
    const frame = sampleModel(withEnergy, { A: 3, w: 2 }, 0.7);
    expect(frame.invariants.E).toBeCloseTo(0.5 * 4 * 9, 10);
  });
});

describe('model runner — parameter injection', () => {
  it('merges state, invariants, params and t into one evaluator bag', () => {
    clearModelCache();
    const params = { g: 9.81, L: 2, theta0: 0.3 };
    const frame = sampleModel(pendulum, params, 1.5);

    expect(frame.params.g).toBe(9.81);
    expect(frame.params.L).toBe(2);
    expect(frame.params.t).toBeCloseTo(1.5, 12);
    expect(frame.params.theta).toBe(frame.state.theta);
    expect(frame.params.omega).toBe(frame.state.omega);
    expect(frame.params.E).toBe(frame.invariants.E);
  });

  it('lets a render formula bind to state by name', () => {
    clearModelCache();
    const params = { g: 9.81, L: 2, theta0: 0.3 };
    const frame = sampleModel(pendulum, params, 1.5);
    // This is the payoff: `"center": ["L*sin(theta)", "-L*cos(theta)"]` resolves.
    const cx = frame.params.L * Math.sin(frame.params.theta);
    const cy = -frame.params.L * Math.cos(frame.params.theta);
    expect(cx).toBeCloseTo(2 * Math.sin(frame.state.theta), 12);
    expect(cy).toBeCloseTo(-2 * Math.cos(frame.state.theta), 12);
  });

  it('does not mutate the caller’s params object', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.2 };
    sampleModel(pendulum, params, 2);
    expect(Object.keys(params).sort()).toEqual(['L', 'g', 'theta0']);
  });

  it('exposes only events that have already fired', () => {
    clearModelCache();
    const params = { g: 9.81, h: 5, e: 0.8 };
    const early = sampleModel(bouncingBall, params, 0.5);
    const late = sampleModel(bouncingBall, params, 4.9);
    expect(early.events.length).toBe(0);
    expect(late.events.length).toBeGreaterThan(0);
  });
});

describe('model runner — clamping and horizon', () => {
  it('clamps a negative time to the initial state', () => {
    clearModelCache();
    const frame = sampleModel(pendulum, { g: 9.81, L: 1, theta0: 0.4 }, -3);
    expect(frame.t).toBe(0);
    expect(frame.state.theta).toBeCloseTo(0.4, 12);
  });

  it('clamps a non-finite time rather than producing NaN state', () => {
    clearModelCache();
    const frame = sampleModel(pendulum, { g: 9.81, L: 1, theta0: 0.4 }, NaN);
    expect(frame.t).toBe(0);
    expect(Number.isFinite(frame.state.theta)).toBe(true);
  });

  it('extends the horizon by doubling instead of freezing', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.02 };
    const w = Math.sqrt(9.81);
    // t_max is 10; ask for 37 and the run must actually cover it.
    const frame = sampleModel(pendulum, params, 37);
    expect(frame.t).toBeCloseTo(37, 6);
    expect(frame.run.horizon).toBe(40);
    expect(frame.state.theta).toBeCloseTo(0.02 * Math.cos(w * 37), 4);
  });

  it('computes the doubling sequence without looping forever', () => {
    expect(horizonFor(10, 5)).toBe(10);
    expect(horizonFor(10, 10)).toBe(10);
    expect(horizonFor(10, 11)).toBe(20);
    expect(horizonFor(10, 37)).toBe(40);
    // A non-finite request is a caller bug, not a horizon of infinity: hold the
    // declared one and let `sampleModel` clamp, rather than doubling 40 times to
    // integrate a trajectory nobody can display.
    expect(horizonFor(10, Infinity)).toBe(10);
    expect(horizonFor(10, NaN)).toBe(10);
    expect(horizonFor(0, 5)).toBe(10);
  });

  it('reads the horizon from t_max, then params, then a default', () => {
    expect(resolveHorizon({ kind: 'ode', t_max: 7 }, {})).toBe(7);
    expect(resolveHorizon({ kind: 'ode', t_max: '2*T' }, { T: 3 })).toBe(6);
    expect(resolveHorizon({ kind: 'ode' }, { duration: 12 })).toBe(12);
    expect(resolveHorizon({ kind: 'ode' }, {})).toBe(10);
  });
});

describe('model runner — caching', () => {
  it('returns the identical run object for identical inputs', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.3 };
    const a = runModel(pendulum, params);
    const b = runModel(pendulum, params);
    expect(a === b).toBe(true);
    expect(modelCacheSize()).toBe(1);
  });

  it('recomputes when a parameter changes', () => {
    clearModelCache();
    const a = runModel(pendulum, { g: 9.81, L: 1, theta0: 0.3 });
    const b = runModel(pendulum, { g: 9.81, L: 1, theta0: 0.4 });
    expect(a === b).toBe(false);
    expect(modelCacheSize()).toBe(2);
  });

  it('recomputes when the model block changes', () => {
    clearModelCache();
    const a = runModel(pendulum, { g: 9.81, L: 1, theta0: 0.3 });
    const b = runModel({ ...pendulum, integrator: 'rk4', dt: 0.01 }, { g: 9.81, L: 1, theta0: 0.3 });
    expect(a === b).toBe(false);
  });

  it('is insensitive to key order in the model and the params', () => {
    const h1 = modelParamHash({ kind: 'ode', state: ['x'], t_max: 4 }, { a: 1, b: 2 }, 4);
    const h2 = modelParamHash({ t_max: 4, state: ['x'], kind: 'ode' }, { b: 2, a: 1 }, 4);
    expect(h1).toBe(h2);
  });

  it('separates runs that differ only by horizon', () => {
    const h1 = modelParamHash(pendulum, { g: 1 }, 10);
    const h2 = modelParamHash(pendulum, { g: 1 }, 20);
    expect(h1 === h2).toBe(false);
  });

  it('keeps repeated frame sampling to a single run', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.3 };
    for (let i = 0; i < 60; i++) sampleModel(pendulum, params, i / 10);
    expect(modelCacheSize()).toBe(1);
  });

  it('bounds the cache instead of growing without limit', () => {
    clearModelCache();
    for (let i = 0; i < 100; i++) runModel(pendulum, { g: 9.81, L: 1, theta0: i / 1000 });
    expect(modelCacheSize()).toBeLessThanOrEqual(32);
  });
});

describe('model runner — unwired kinds and malformed specs', () => {
  it('lists exactly the kinds that are wired', () => {
    expect(SUPPORTED_MODEL_KINDS.slice().sort()).toEqual(['analytic', 'ode']);
    expect(isModelKindSupported('ode')).toBe(true);
    expect(isModelKindSupported('nbody')).toBe(false);
    expect(isModelKindSupported('nonsense')).toBe(false);
  });

  it('reports an unwired kind rather than producing an empty scene silently', () => {
    clearModelCache();
    const run = runModel({ kind: 'wave2d' }, {});
    expect(run.supported).toBe(false);
    expect(run.times.length).toBe(0);
    expect(run.terminatedBy).toBe('unsupported_kind');
    expect(run.warnings[0]).toContain('wave2d');
    expect(run.warnings[0]).toContain('not wired');
  });

  it('passes params through untouched when the kind is unwired', () => {
    clearModelCache();
    const frame = sampleModel({ kind: 'md' }, { a: 1, b: 2 }, 3);
    expect(frame.params.a).toBe(1);
    expect(frame.params.b).toBe(2);
    expect(frame.params.t).toBe(3);
    expect(frame.run.supported).toBe(false);
  });

  it('refuses an ode with no state', () => {
    clearModelCache();
    const run = runModel({ kind: 'ode' }, {});
    expect(run.supported).toBe(false);
    expect(run.warnings[0]).toContain('no state variables');
  });

  it('refuses an analytic model with no expressions', () => {
    clearModelCache();
    const run = runModel({ kind: 'analytic' }, {});
    expect(run.supported).toBe(false);
    expect(run.warnings[0]).toContain('no expressions');
  });

  it('degrades one bad formula instead of blanking the model', () => {
    clearModelCache();
    const broken: ModelSpec = {
      kind: 'ode',
      state: ['x', 'y'],
      derivatives: { x: '1', y: 'this is not ( a formula' },
      initial: { x: '0', y: '0' },
      t_max: 2,
    };
    const run = runModel(broken, {});
    expect(run.supported).toBe(true);
    expect(run.warnings.length).toBeGreaterThan(0);
    const frame = sampleModel(broken, {}, 1);
    expect(frame.state.x).toBeCloseTo(1, 6);
  });

  it('defaults a missing derivative to constant and says so', () => {
    clearModelCache();
    const partial: ModelSpec = {
      kind: 'ode',
      state: ['x', 'c'],
      derivatives: { x: 'c' },
      initial: { x: '0', c: '3' },
      t_max: 2,
    };
    const run = runModel(partial, {});
    expect(run.warnings.some((w) => w.includes('no derivative declared'))).toBe(true);
    const frame = sampleModel(partial, {}, 2);
    expect(frame.state.c).toBeCloseTo(3, 10);
    expect(frame.state.x).toBeCloseTo(6, 6);
  });

  it('defaults a missing initial value to zero and says so', () => {
    clearModelCache();
    const partial: ModelSpec = {
      kind: 'ode',
      state: ['x'],
      derivatives: { x: '1' },
      t_max: 2,
    };
    const run = runModel(partial, {});
    expect(run.warnings.some((w) => w.includes('no initial value'))).toBe(true);
    expect(run.states[0][0]).toBe(0);
  });

  it('falls back to a default when a formula field resolves to a missing symbol', () => {
    clearModelCache();
    // `e` is undeclared here. Lowercase `e` is not one of the evaluator's constants
    // (`E` is Euler's number, `e_charge` is the elementary charge), so it resolves
    // to NaN — and restitution must fall back to 1, perfectly elastic, rather than
    // poisoning the whole trajectory with NaN.
    const run = runModel(bouncingBall, { g: 9.81, h: 5 });
    expect(run.supported).toBe(true);
    expect(run.warnings.some((w) => w.includes('restitution'))).toBe(true);
    // Elastic bounces recur for the whole run and always return to the drop height.
    expect(run.events.length).toBeGreaterThan(1);
    const frame = sampleModel(bouncingBall, { g: 9.81, h: 5 }, 4.9);
    expect(Number.isFinite(frame.state.y)).toBe(true);
    expect(frame.state.y).toBeGreaterThan(-1e-3);
    expect(frame.state.y).toBeLessThan(5.01);
  });

  it('defaults state names to the derivative keys', () => {
    clearModelCache();
    const run = runModel(
      { kind: 'ode', derivatives: { p: 'q', q: '-p' }, initial: { p: '1', q: '0' }, t_max: 1 },
      {},
    );
    expect(run.stateNames).toEqual(['p', 'q']);
  });

  it('returns NaN drift when no invariants are declared', () => {
    clearModelCache();
    const run = runModel({ ...pendulum, invariants: undefined }, { g: 9.81, L: 1, theta0: 0.2 });
    expect(run.invariantValues).toEqual({});
    expect(worstDrift(run)).toBeNaN();
  });
});
