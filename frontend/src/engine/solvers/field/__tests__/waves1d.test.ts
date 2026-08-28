/**
 * 1D wave equation — checked against d'Alembert and against the string's own
 * normal modes.
 *
 * The load-bearing tests are the two exact ones: at `courant = 1` a pulse must
 * translate node-for-node with no dispersion, and a normal mode must invert after
 * exactly half its period. Both fail loudly on a sign slip or an off-by-one in
 * the Laplacian, whereas a "does it look wavy" test passes on almost anything.
 */

import { describe, it, expect } from 'vitest';
import {
  makeWave1D,
  Wave1DSolver,
  wave1dX,
  wave1dEnergy,
  wave1dAmplitude,
  wave1dPeakIndex,
  wave1dCourant,
  wave1dCriticalDt,
  wave1dMaxStableDt,
  wave1dMaxSpeed,
  wave1dDensity,
  wave1dModeFrequency,
  wave1dSetShape,
  wave1dSetMode,
  wave1dSetTraveling,
  wave1dSetMediumStep,
  wave1dSetBarrier,
  wave1dIsFinite,
  wave1dPolyline,
  gaussianPulse,
} from '../waves1d';

describe('makeWave1D', () => {
  it('lays nodes out node-centred, endpoints on the bounds', () => {
    const s = makeWave1D({ nx: 5, xMin: -2, xMax: 2 });
    expect(s.dx).toBeCloseTo(1, 12);
    expect(wave1dX(s, 0)).toBe(-2);
    expect(wave1dX(s, 4)).toBeCloseTo(2, 12);
    expect(s.u.length).toBe(5);
    expect(s.t).toBe(0);
  });

  it('refuses a domain it cannot discretise', () => {
    expect(() => makeWave1D({ nx: 2 })).toThrow('at least 3 nodes');
    expect(() => makeWave1D({ nx: 10, xMin: 1, xMax: 1 })).toThrow('xMin < xMax');
    expect(() => makeWave1D({ nx: 10, speed: 0 })).toThrow('positive');
    expect(() => makeWave1D({ nx: 10, speed: NaN })).toThrow('positive');
  });

  it('derives density from speed and tension consistently', () => {
    const s = makeWave1D({ nx: 5, speed: 2, tension: 8 });
    expect(wave1dMaxSpeed(s)).toBe(2);
    expect(wave1dDensity(s, 0)).toBeCloseTo(2, 12); // ρ = T/c² = 8/4
  });
});

describe('CFL bookkeeping', () => {
  const s = makeWave1D({ nx: 11, xMin: 0, xMax: 1, speed: 2 });

  it('reports the Courant number and both limits', () => {
    expect(s.dx).toBeCloseTo(0.1, 12);
    expect(wave1dCriticalDt(s)).toBeCloseTo(0.05, 12);
    expect(wave1dMaxStableDt(s)).toBeCloseTo(0.0495, 12);
    expect(wave1dCourant(s, 0.05)).toBeCloseTo(1, 12);
    expect(wave1dCourant(s, 0.01)).toBeCloseTo(0.2, 12);
  });

  it('does not split a step that lands exactly on the limit', () => {
    const solver = new Wave1DSolver();
    const w = makeWave1D({ nx: 11, xMin: 0, xMax: 1, speed: 2 });
    solver.step(w, wave1dCriticalDt(w));
    expect(solver.diagnostics.substeps).toBe(1);
    expect(solver.diagnostics.courant).toBeCloseTo(1, 9);
    expect(solver.diagnostics.cflSatisfied).toBe(true);
  });

  it('sub-cycles an oversized step instead of going unstable', () => {
    const solver = new Wave1DSolver();
    const w = makeWave1D({ nx: 201, xMin: 0, xMax: 1, speed: 1 });
    wave1dSetShape(w, gaussianPulse(0.5, 0.05));
    // dt is 20× the stable step; a single update would blow up within a few frames.
    solver.step(w, 20 * wave1dCriticalDt(w));
    expect(solver.diagnostics.substeps).toBe(20);
    expect(solver.diagnostics.courant).toBeLessThanOrEqual(1 + 1e-9);
    expect(solver.diagnostics.cflSatisfied).toBe(true);
    expect(wave1dIsFinite(w)).toBe(true);
  });

  it('flags rather than hangs when even maxSubsteps is not enough', () => {
    const solver = new Wave1DSolver(4);
    const w = makeWave1D({ nx: 101, speed: 1 });
    solver.step(w, 1000 * wave1dCriticalDt(w));
    expect(solver.diagnostics.substeps).toBe(4);
    expect(solver.diagnostics.cflSatisfied).toBe(false);
  });

  it('treats dt = 0 as a no-op and a non-finite dt as programmer error', () => {
    const solver = new Wave1DSolver();
    const w = makeWave1D({ nx: 11 });
    wave1dSetShape(w, gaussianPulse(0.5, 0.1));
    const before = [...w.u];
    solver.step(w, 0);
    expect([...w.u]).toEqual(before);
    expect(solver.diagnostics.substeps).toBe(0);
    expect(() => solver.step(w, NaN)).toThrow('finite');
  });
});

describe('propagation at the magic time step', () => {
  it('translates a pulse node-for-node with no dispersion', () => {
    // At courant = 1 the update becomes u⁺ᵢ = uᵢ₊₁ + uᵢ₋₁ − u⁻ᵢ, which is exact
    // advection: after k steps the profile has moved k nodes and not changed shape.
    const nx = 401;
    const s = makeWave1D({ nx, xMin: 0, xMax: 4, speed: 1, left: 'absorbing', right: 'absorbing' });
    const dt = wave1dCriticalDt(s);
    const shape = gaussianPulse(1, 0.15);
    wave1dSetTraveling(s, shape, dt, 1);

    const solver = new Wave1DSolver();
    const steps = 100;
    solver.integrate(s, dt, steps);

    // Compare against the analytic solution shifted by c·t, away from the edges.
    const shift = 1 * steps * dt;
    let worst = 0;
    for (let i = 20; i < nx - 20; i++) {
      worst = Math.max(worst, Math.abs(s.u[i] - shape(wave1dX(s, i) - shift)));
    }
    expect(worst).toBeLessThan(1e-9);
    expect(s.t).toBeCloseTo(steps * dt, 9);
  });

  it('moves the peak at exactly the wave speed', () => {
    const s = makeWave1D({ nx: 401, xMin: 0, xMax: 4, speed: 1, left: 'absorbing', right: 'absorbing' });
    const dt = wave1dCriticalDt(s);
    wave1dSetTraveling(s, gaussianPulse(1, 0.15), dt, 1);
    const startIndex = wave1dPeakIndex(s);
    new Wave1DSolver().integrate(s, dt, 150);
    // dx = 0.01 and c·dt = dx, so 150 steps is exactly 150 nodes.
    expect(wave1dPeakIndex(s) - startIndex).toBe(150);
  });

  it('runs a pulse leftward when asked', () => {
    const s = makeWave1D({ nx: 401, xMin: 0, xMax: 4, speed: 1, left: 'absorbing', right: 'absorbing' });
    const dt = wave1dCriticalDt(s);
    wave1dSetTraveling(s, gaussianPulse(3, 0.15), dt, -1);
    const startIndex = wave1dPeakIndex(s);
    new Wave1DSolver().integrate(s, dt, 100);
    expect(wave1dPeakIndex(s) - startIndex).toBe(-100);
  });
});

describe('normal modes', () => {
  it('oscillates mode n at n·c/(2L) and inverts at half a period', () => {
    const L = 1;
    const c = 2;
    const s = makeWave1D({ nx: 401, xMin: 0, xMax: L, speed: c });
    wave1dSetMode(s, 3, 0.01);
    const f = wave1dModeFrequency(s, 3);
    expect(f).toBeCloseTo((3 * c) / (2 * L), 9);

    const solver = new Wave1DSolver();
    const halfPeriod = 1 / (2 * f);
    const dt = wave1dMaxStableDt(s) / 4;
    const steps = Math.round(halfPeriod / dt);
    const u0 = [...s.u];
    solver.integrate(s, halfPeriod / steps, steps);

    // The standing mode keeps its shape and flips sign.
    let worst = 0;
    for (let i = 0; i < s.nx; i++) worst = Math.max(worst, Math.abs(s.u[i] + u0[i]));
    expect(worst).toBeLessThan(2e-4);
  });

  it('returns to itself after a full period', () => {
    const s = makeWave1D({ nx: 201, xMin: 0, xMax: 1, speed: 1 });
    wave1dSetMode(s, 1, 0.05);
    const period = 1 / wave1dModeFrequency(s, 1);
    const u0 = [...s.u];
    const dt = period / 4000;
    new Wave1DSolver().integrate(s, dt, 4000);
    let worst = 0;
    for (let i = 0; i < s.nx; i++) worst = Math.max(worst, Math.abs(s.u[i] - u0[i]));
    expect(worst).toBeLessThan(1e-3);
  });

  it('keeps the nodes of a higher mode pinned', () => {
    // Mode 2 on [0,1] has a permanent node at x = 0.5.
    const s = makeWave1D({ nx: 201, xMin: 0, xMax: 1, speed: 1 });
    wave1dSetMode(s, 2, 0.1);
    const solver = new Wave1DSolver();
    const mid = 100;
    for (let k = 0; k < 200; k++) {
      solver.step(s, wave1dMaxStableDt(s) / 3);
      expect(Math.abs(s.u[mid])).toBeLessThan(1e-9);
    }
  });
});

describe('energy', () => {
  it('is conserved to rounding for an undamped fixed–fixed string', () => {
    const s = makeWave1D({ nx: 201, xMin: 0, xMax: 1, speed: 1.5, tension: 4 });
    wave1dSetShape(s, gaussianPulse(0.5, 0.08, 0.02));
    const solver = new Wave1DSolver();
    const dt = wave1dMaxStableDt(s) / 2;
    solver.step(s, dt); // establish a velocity between the two time levels
    const e0 = wave1dEnergy(s, dt);
    expect(e0).toBeGreaterThan(0);
    for (let k = 0; k < 2000; k++) {
      solver.step(s, dt);
      expect(Math.abs(wave1dEnergy(s, dt) - e0) / e0).toBeLessThan(1e-9);
    }
  });

  it('is conserved across an impedance step too', () => {
    // The cross-time potential term stays exact for variable c because the
    // kinetic term is weighted by ρ = T/c², which is what makes the operator
    // symmetric. A plain ½v² kinetic term would drift here.
    const s = makeWave1D({ nx: 301, xMin: 0, xMax: 3, speed: 1 });
    wave1dSetMediumStep(s, 1.5, 0.5);
    wave1dSetShape(s, gaussianPulse(0.7, 0.1, 0.05));
    const solver = new Wave1DSolver();
    const dt = wave1dMaxStableDt(s) / 2;
    solver.step(s, dt);
    const e0 = wave1dEnergy(s, dt);
    solver.integrate(s, dt, 1500);
    expect(Math.abs(wave1dEnergy(s, dt) - e0) / e0).toBeLessThan(1e-9);
  });

  it('decays under damping', () => {
    const s = makeWave1D({ nx: 201, xMin: 0, xMax: 1, speed: 1, damping: 5 });
    wave1dSetShape(s, gaussianPulse(0.5, 0.08, 0.02));
    const solver = new Wave1DSolver();
    const dt = wave1dMaxStableDt(s) / 2;
    solver.step(s, dt);
    const e0 = wave1dEnergy(s, dt);
    solver.integrate(s, dt, 2000);
    const e1 = wave1dEnergy(s, dt);
    expect(e1).toBeLessThan(e0 * 0.5);
    expect(e1).toBeGreaterThanOrEqual(0);
  });

  it('reports NaN rather than a wrong number for dt = 0', () => {
    const s = makeWave1D({ nx: 11 });
    expect(wave1dEnergy(s, 0)).toBeNaN();
    expect(wave1dEnergy(s, NaN)).toBeNaN();
  });
});

describe('boundaries', () => {
  const runToReflection = (
    left: 'fixed' | 'free' | 'absorbing',
  ): { before: number; after: number; sign: number } => {
    const s = makeWave1D({ nx: 401, xMin: 0, xMax: 4, speed: 1, left, right: 'absorbing' });
    const dt = wave1dCriticalDt(s);
    wave1dSetTraveling(s, gaussianPulse(1, 0.12), dt, -1);
    const solver = new Wave1DSolver();
    const before = wave1dAmplitude(s);
    // 100 steps reaches the wall at x = 0; 200 puts the reflection back at x = 1.
    solver.integrate(s, dt, 200);
    const after = wave1dAmplitude(s);
    const peak = wave1dPeakIndex(s);
    return { before, after, sign: Math.sign(s.u[peak]) };
  };

  it('inverts a pulse at a fixed end and preserves its size', () => {
    const { before, after, sign } = runToReflection('fixed');
    expect(after / before).toBeCloseTo(1, 2);
    expect(sign).toBe(-1);
  });

  it('reflects upright at a free end', () => {
    const { before, after, sign } = runToReflection('free');
    expect(after / before).toBeCloseTo(1, 2);
    expect(sign).toBe(1);
  });

  it('lets a pulse leave through an absorbing end', () => {
    const { before, after } = runToReflection('absorbing');
    // Mur is first-order, so a few parts per thousand come back — but not a wall.
    expect(after / before).toBeLessThan(0.02);
  });

  it('inverts on entering a slower medium and transmits the rest', () => {
    // c₁ = 1 → c₂ = 1/3 gives R = (c₂−c₁)/(c₂+c₁) = −0.5 and T = 1 + R = 0.5.
    const s = makeWave1D({ nx: 1201, xMin: 0, xMax: 12, speed: 1, left: 'absorbing', right: 'absorbing' });
    wave1dSetMediumStep(s, 6, 1 / 3);
    const dt = wave1dCriticalDt(s);
    wave1dSetTraveling(s, gaussianPulse(2, 0.25), dt, 1);
    const solver = new Wave1DSolver();
    solver.integrate(s, dt, 600); // pulse hits x = 6, splits, both parts travel on

    let reflected = 0;
    let transmitted = 0;
    for (let i = 0; i < s.nx; i++) {
      const x = wave1dX(s, i);
      if (x < 5.5) reflected = Math.min(reflected, s.u[i]);
      if (x > 6.5) transmitted = Math.max(transmitted, s.u[i]);
    }
    expect(reflected).toBeCloseTo(-0.5, 1);
    expect(transmitted).toBeCloseTo(0.5, 1);
  });

  it('holds a barrier node at zero and reflects off it', () => {
    const s = makeWave1D({ nx: 401, xMin: 0, xMax: 4, speed: 1, left: 'absorbing', right: 'absorbing' });
    wave1dSetBarrier(s, 2.99, 3.01);
    const dt = wave1dCriticalDt(s);
    wave1dSetTraveling(s, gaussianPulse(1, 0.12), dt, 1);
    const solver = new Wave1DSolver();
    for (let k = 0; k < 300; k++) {
      solver.step(s, dt);
      for (let i = 0; i < s.nx; i++) {
        if (s.barrier[i]) expect(s.u[i]).toBe(0);
      }
    }
    // Everything to the right of the wall stays quiet.
    let past = 0;
    for (let i = 0; i < s.nx; i++) if (wave1dX(s, i) > 3.1) past = Math.max(past, Math.abs(s.u[i]));
    expect(past).toBeLessThan(1e-3);
  });
});

describe('buffer rotation', () => {
  it('swaps u and uPrev, so a cached reference goes stale', () => {
    // Documented behaviour, asserted so nobody "tidies" it into a copy.
    const s = makeWave1D({ nx: 11 });
    wave1dSetShape(s, gaussianPulse(0.5, 0.1));
    const cached = s.u;
    new Wave1DSolver().step(s, wave1dMaxStableDt(s));
    expect(s.u).not.toBe(cached);
    expect(s.uPrev).toBe(cached);
  });

  it('emits a polyline of the current level', () => {
    const s = makeWave1D({ nx: 4, xMin: 0, xMax: 3 });
    s.u[1] = 5;
    const line = wave1dPolyline(s);
    expect(line.length).toBe(4);
    expect(line[1]).toEqual([1, 5]);
  });
});
