/**
 * 2D wave equation — membrane modes, circular propagation, and interference.
 *
 * The orientation suite is the reason this file is long. A transposed 2D field
 * ripples convincingly and conserves energy exactly, so the only defence is
 * asserting *world coordinates* of features rather than looking for symmetry:
 * every such test here uses `nx ≠ ny` and an asymmetric mode, because a square
 * grid with a symmetric initial condition is invariant under the very bug it is
 * supposed to catch.
 */

import { describe, it, expect } from 'vitest';
import { makeGrid, gridIndex, gridX, gridY } from '../grid';
import {
  makeWave2D,
  Wave2DSolver,
  Wave2DIntensity,
  wave2dSetShape,
  wave2dSetMode,
  wave2dSetAllBoundaries,
  wave2dModeFrequency,
  wave2dCourant,
  wave2dCriticalDt,
  wave2dMaxStableDt,
  wave2dMaxSpeed,
  wave2dDensity,
  wave2dEnergy,
  wave2dAmplitude,
  wave2dPeak,
  wave2dIsFinite,
  wave2dExtent,
  wave2dHeatmap,
  wave2dAddBarrierRect,
  wave2dAddSlitWall,
  wave2dAddSource,
  wave2dAddPlaneSource,
  gaussianBump2D,
} from '../waves2d';

describe('makeWave2D', () => {
  it('sizes its buffers from the grid', () => {
    const s = makeWave2D({ grid: makeGrid(7, 5, 0, 6, 0, 4), speed: 3, tension: 18 });
    expect(s.u.length).toBe(35);
    expect(s.uPrev.length).toBe(35);
    expect(s.barrier.length).toBe(35);
    expect(wave2dMaxSpeed(s)).toBe(3);
    expect(wave2dDensity(s, 0)).toBeCloseTo(2, 12); // ρ = T/c² = 18/9
    expect(s.boundaries).toEqual({ left: 'fixed', right: 'fixed', bottom: 'fixed', top: 'fixed' });
  });

  it('refuses a grid too small to hold an interior', () => {
    expect(() => makeWave2D({ grid: makeGrid(2, 9, 0, 1, 0, 1) })).toThrow('at least 3 nodes');
    expect(() => makeWave2D({ grid: makeGrid(9, 9, 0, 1, 0, 1), speed: -1 })).toThrow('positive');
  });
});

describe('CFL is the 2D condition, not the 1D one', () => {
  it('includes both axes in the Courant number', () => {
    // dx = dy = 0.1, c = 1 → the 1D bound would be dt = 0.1; the 2D bound is
    // 0.1/√2 ≈ 0.0707. Porting the 1D condition across loses exactly that √2.
    const s = makeWave2D({ grid: makeGrid(11, 11, 0, 1, 0, 1), speed: 1 });
    expect(wave2dCriticalDt(s)).toBeCloseTo(0.1 / Math.SQRT2, 12);
    expect(wave2dCourant(s, 0.1 / Math.SQRT2)).toBeCloseTo(1, 12);
    expect(wave2dMaxStableDt(s)).toBeCloseTo((0.95 * 0.1) / Math.SQRT2, 12);
  });

  it('accounts for anisotropic spacing', () => {
    const s = makeWave2D({ grid: makeGrid(11, 21, 0, 1, 0, 1), speed: 2 });
    // dx = 0.1, dy = 0.05.
    expect(wave2dCourant(s, 0.01)).toBeCloseTo(2 * 0.01 * Math.sqrt(100 + 400), 12);
  });

  it('sub-cycles rather than going unstable, and stays finite', () => {
    const solver = new Wave2DSolver();
    const s = makeWave2D({ grid: makeGrid(41, 41, 0, 1, 0, 1), speed: 1 });
    wave2dSetShape(s, gaussianBump2D(0.5, 0.5, 0.06));
    solver.step(s, 10 * wave2dCriticalDt(s));
    expect(solver.diagnostics.substeps).toBe(10);
    expect(solver.diagnostics.courant).toBeLessThanOrEqual(1 + 1e-9);
    expect(solver.diagnostics.cflSatisfied).toBe(true);
    expect(wave2dIsFinite(s)).toBe(true);
  });

  it('flags an impossible dt instead of grinding', () => {
    const solver = new Wave2DSolver(3);
    const s = makeWave2D({ grid: makeGrid(21, 21, 0, 1, 0, 1) });
    solver.step(s, 500 * wave2dCriticalDt(s));
    expect(solver.diagnostics.substeps).toBe(3);
    expect(solver.diagnostics.cflSatisfied).toBe(false);
    expect(() => solver.step(s, Infinity)).toThrow('finite');
  });
});

describe('orientation', () => {
  it('keeps a bump at the world position it was placed, on a non-square grid', () => {
    // nx ≠ ny and an off-centre, non-diagonal position: under a transposed index
    // the peak would land at the mirrored node instead.
    const grid = makeGrid(61, 41, 0, 6, 0, 4);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetAllBoundaries(s, 'absorbing');
    wave2dSetShape(s, gaussianBump2D(1.5, 3.0, 0.2));

    const [i0, j0] = wave2dPeak(s);
    expect(gridX(grid, i0)).toBeCloseTo(1.5, 6);
    expect(gridY(grid, j0)).toBeCloseTo(3.0, 6);

    // A few steps in, the disturbance is still centred there (it spreads, it
    // does not migrate).
    new Wave2DSolver().integrate(s, wave2dMaxStableDt(s), 8);
    const [i1, j1] = wave2dPeak(s);
    expect(Math.abs(gridX(grid, i1) - 1.5)).toBeLessThan(0.15);
    expect(Math.abs(gridY(grid, j1) - 3.0)).toBeLessThan(0.15);
  });

  it('distinguishes mode (2,1) from mode (1,2)', () => {
    const grid = makeGrid(41, 41, 0, 1, 0, 1);
    const a = makeWave2D({ grid, speed: 1 });
    const b = makeWave2D({ grid, speed: 1 });
    wave2dSetMode(a, 2, 1);
    wave2dSetMode(b, 1, 2);

    // (2,1) has a nodal line at x = 0.5; (1,2) has one at y = 0.5.
    const mid = 20;
    expect(Math.abs(a.u[gridIndex(grid, mid, 10)])).toBeLessThan(1e-12);
    expect(Math.abs(a.u[gridIndex(grid, 10, mid)])).toBeGreaterThan(0.5);
    expect(Math.abs(b.u[gridIndex(grid, 10, mid)])).toBeLessThan(1e-12);
    expect(Math.abs(b.u[gridIndex(grid, mid, 10)])).toBeGreaterThan(0.5);
  });

  it('emits heatmap rows as out[j][i]', () => {
    const grid = makeGrid(4, 3, 0, 3, 0, 2);
    const s = makeWave2D({ grid });
    s.u[gridIndex(grid, 2, 0)] = 7; // i = 2 (column), j = 0 (row)
    s.u[gridIndex(grid, 0, 2)] = 9;
    const rows = wave2dHeatmap(s);
    expect(rows.length).toBe(3);
    expect(rows[0].length).toBe(4);
    expect(rows[0][2]).toBe(7);
    expect(rows[2][0]).toBe(9);
  });
});

describe('membrane modes', () => {
  it('inverts mode (2,1) after half its period on a rectangular membrane', () => {
    const grid = makeGrid(81, 61, 0, 2, 0, 1.5);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetMode(s, 2, 1, 0.01);
    // f = (c/2)√((2/2)² + (1/1.5)²) = 0.5·√(1 + 0.4444) = 0.6009 Hz
    const f = wave2dModeFrequency(s, 2, 1);
    expect(f).toBeCloseTo(0.5 * Math.sqrt(1 + (1 / 1.5) ** 2), 9);

    const u0 = [...s.u];
    const half = 1 / (2 * f);
    const steps = 800;
    new Wave2DSolver().integrate(s, half / steps, steps);
    let worst = 0;
    for (let k = 0; k < s.u.length; k++) worst = Math.max(worst, Math.abs(s.u[k] + u0[k]));
    expect(worst).toBeLessThan(3e-4);
  });

  it('holds the nodal lines of mode (2,2) fixed', () => {
    const grid = makeGrid(61, 61, 0, 1, 0, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetMode(s, 2, 2, 0.1);
    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s) / 2;
    for (let n = 0; n < 100; n++) {
      solver.step(s, dt);
      expect(Math.abs(s.u[gridIndex(grid, 30, 15)])).toBeLessThan(1e-9);
      expect(Math.abs(s.u[gridIndex(grid, 15, 30)])).toBeLessThan(1e-9);
    }
  });
});

describe('propagation', () => {
  it('expands a circular wavefront at the wave speed', () => {
    const grid = makeGrid(201, 201, -1, 1, -1, 1);
    const c = 1;
    const s = makeWave2D({ grid, speed: c });
    wave2dSetAllBoundaries(s, 'absorbing');
    wave2dSetShape(s, gaussianBump2D(0, 0, 0.03));

    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s);
    const steps = 90;
    solver.integrate(s, dt, steps);
    const expected = c * s.t;
    expect(expected).toBeGreaterThan(0.2);

    // The leading crest along +x, and the same along +y — a wave that travelled
    // at different speeds along the two axes would show up here.
    const findRing = (along: 'x' | 'y'): number => {
      let best = 0;
      let bestV = -Infinity;
      for (let n = 101; n < 200; n++) {
        const k = along === 'x' ? gridIndex(grid, n, 100) : gridIndex(grid, 100, n);
        const a = Math.abs(s.u[k]);
        if (a > bestV) {
          bestV = a;
          best = n;
        }
      }
      return along === 'x' ? gridX(grid, best) : gridY(grid, best);
    };
    expect(findRing('x')).toBeCloseTo(expected, 1);
    expect(findRing('y')).toBeCloseTo(expected, 1);
  });

  it('lets a bump leave through absorbing edges', () => {
    const grid = makeGrid(121, 121, -1, 1, -1, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetAllBoundaries(s, 'absorbing');
    wave2dSetShape(s, gaussianBump2D(0, 0, 0.06));
    const before = wave2dAmplitude(s);
    new Wave2DSolver().integrate(s, wave2dMaxStableDt(s), 400);
    // First-order Mur on a curved wavefront is imperfect; an order of magnitude
    // is the honest claim, and it distinguishes "radiating" from "a box".
    expect(wave2dAmplitude(s) / before).toBeLessThan(0.05);
  });

  it('traps energy inside fixed edges', () => {
    const grid = makeGrid(121, 121, -1, 1, -1, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetShape(s, gaussianBump2D(0, 0, 0.06));
    const before = wave2dAmplitude(s);
    new Wave2DSolver().integrate(s, wave2dMaxStableDt(s), 400);
    expect(wave2dAmplitude(s)).toBeGreaterThan(before * 0.2);
  });
});

describe('energy', () => {
  it('is conserved to rounding on a closed undamped membrane', () => {
    const grid = makeGrid(81, 61, 0, 2, 0, 1.5);
    const s = makeWave2D({ grid, speed: 1.4, tension: 3 });
    wave2dSetShape(s, gaussianBump2D(0.8, 0.7, 0.1, 0.02));
    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s) / 2;
    solver.step(s, dt);
    const e0 = wave2dEnergy(s, dt);
    expect(e0).toBeGreaterThan(0);
    for (let n = 0; n < 400; n++) {
      solver.step(s, dt);
      expect(Math.abs(wave2dEnergy(s, dt) - e0) / e0).toBeLessThan(1e-9);
    }
  });

  it('decays under damping and reports NaN for dt = 0', () => {
    const grid = makeGrid(61, 61, 0, 1, 0, 1);
    const s = makeWave2D({ grid, speed: 1, damping: 8 });
    wave2dSetShape(s, gaussianBump2D(0.5, 0.5, 0.08, 0.02));
    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s) / 2;
    solver.step(s, dt);
    const e0 = wave2dEnergy(s, dt);
    solver.integrate(s, dt, 600);
    expect(wave2dEnergy(s, dt)).toBeLessThan(e0 * 0.5);
    expect(wave2dEnergy(s, 0)).toBeNaN();
  });
});

describe('barriers', () => {
  it('holds every barrier node at zero and casts a shadow', () => {
    const grid = makeGrid(121, 81, 0, 1.2, 0, 0.8);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetAllBoundaries(s, 'absorbing');
    wave2dAddBarrierRect(s, 0.58, 0.62, 0, 0.8); // solid wall, no slit
    wave2dSetShape(s, gaussianBump2D(0.3, 0.4, 0.04));

    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s);
    for (let n = 0; n < 200; n++) {
      solver.step(s, dt);
      for (let k = 0; k < s.barrier.length; k++) if (s.barrier[k]) expect(s.u[k]).toBe(0);
    }

    let beyond = 0;
    for (let j = 0; j < grid.ny; j++) {
      for (let i = 0; i < grid.nx; i++) {
        if (gridX(grid, i) > 0.7) beyond = Math.max(beyond, Math.abs(s.u[gridIndex(grid, i, j)]));
      }
    }
    expect(beyond).toBeLessThan(1e-6);
  });

  it('lets a wave through a slit and spreads it', () => {
    const grid = makeGrid(121, 81, 0, 1.2, 0, 0.8);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetAllBoundaries(s, 'absorbing');
    wave2dAddSlitWall(s, 0.6, { count: 1, slitWidth: 0.05 });
    wave2dSetShape(s, gaussianBump2D(0.3, 0.4, 0.04));
    new Wave2DSolver().integrate(s, wave2dMaxStableDt(s), 200);

    // Something got through, and it is not confined to the slit's own width —
    // that spreading is the diffraction.
    let onAxis = 0;
    let offAxis = 0;
    for (let i = 0; i < grid.nx; i++) {
      if (gridX(grid, i) < 0.7) continue;
      onAxis = Math.max(onAxis, Math.abs(s.u[gridIndex(grid, i, 40)]));
      offAxis = Math.max(offAxis, Math.abs(s.u[gridIndex(grid, i, 60)])); // y = 0.6, well off axis
    }
    expect(onAxis).toBeGreaterThan(1e-4);
    expect(offAxis).toBeGreaterThan(onAxis * 0.05);
  });
});

describe('two-slit interference', () => {
  /**
   * Runs a plane wave onto a slit wall and integrates ⟨u²⟩ on a screen line.
   *
   * The fringes only exist in the time-averaged intensity — a snapshot of `u` is
   * a wave, and reading fringe positions off one is how you get an answer that
   * shifts every frame.
   */
  const screenIntensity = (
    slitCount: number,
  ): { y: number[]; intensity: number[]; lambda: number; L: number; d: number } => {
    const lambda = 0.05;
    const d = 0.12;
    const grid = makeGrid(201, 201, 0, 1, -0.5, 0.5);
    const c = 1;
    const s = makeWave2D({ grid, speed: c });
    wave2dSetAllBoundaries(s, 'absorbing');
    const xWall = 0.25;
    wave2dAddSlitWall(s, xWall, {
      count: slitCount,
      slitWidth: 0.02,
      separation: d,
      yCentre: 0,
    });
    wave2dAddPlaneSource(s, 2, 1, c / lambda);

    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s);
    // Let the front cross the domain and settle before averaging.
    const settle = Math.ceil(1.6 / (c * dt));
    solver.integrate(s, dt, settle);
    const acc = new Wave2DIntensity(grid);
    const period = lambda / c;
    const perPeriod = Math.ceil(period / dt);
    for (let n = 0; n < 3 * perPeriod; n++) {
      solver.step(s, dt);
      acc.accumulate(s);
    }
    expect(wave2dIsFinite(s)).toBe(true);

    const mean = acc.mean();
    const xScreen = 0.85;
    let iScreen = 0;
    for (let i = 0; i < grid.nx; i++) {
      if (Math.abs(gridX(grid, i) - xScreen) < Math.abs(gridX(grid, iScreen) - xScreen)) iScreen = i;
    }
    const y: number[] = [];
    const intensity: number[] = [];
    for (let j = 0; j < grid.ny; j++) {
      y.push(gridY(grid, j));
      intensity.push(mean[gridIndex(grid, iScreen, j)]);
    }
    return { y, intensity, lambda, L: xScreen - xWall, d };
  };

  const sampleAt = (y: number[], intensity: number[], target: number): number => {
    let best = 0;
    for (let j = 0; j < y.length; j++) {
      if (Math.abs(y[j] - target) < Math.abs(y[best] - target)) best = j;
    }
    return intensity[best];
  };

  it('puts bright and dark fringes at the angles d·sinθ = mλ predicts', () => {
    const { y, intensity, lambda, L, d } = screenIntensity(2);
    // sinθ₁ = λ/d for the first maximum, λ/2d for the first minimum.
    const yAt = (sinTheta: number) => L * (sinTheta / Math.sqrt(1 - sinTheta * sinTheta));
    const yMax1 = yAt(lambda / d);
    const yMin1 = yAt(lambda / (2 * d));
    expect(yMax1).toBeLessThan(0.5);

    const centre = sampleAt(y, intensity, 0);
    const min1 = sampleAt(y, intensity, yMin1);
    const max1 = sampleAt(y, intensity, yMax1);

    // Central maximum, a genuine null between, then the first order back up.
    expect(centre).toBeGreaterThan(min1 * 3);
    expect(max1).toBeGreaterThan(min1 * 3);
    // Symmetric about the axis.
    expect(sampleAt(y, intensity, -yMax1)).toBeCloseTo(max1, 1);
  });

  it('shows no such fringe when one slit is closed', () => {
    // The control. A single slit diffracts into a smooth lobe, so the position
    // that was a two-slit null is not a null at all — this is what rules out
    // "the code makes fringes wherever you look for them".
    const two = screenIntensity(2);
    const one = screenIntensity(1);
    const yAt = (sinTheta: number) => two.L * (sinTheta / Math.sqrt(1 - sinTheta * sinTheta));
    const yMin1 = yAt(two.lambda / (2 * two.d));

    const twoContrast = sampleAt(two.y, two.intensity, 0) / sampleAt(two.y, two.intensity, yMin1);
    const oneContrast = sampleAt(one.y, one.intensity, 0) / sampleAt(one.y, one.intensity, yMin1);
    expect(twoContrast).toBeGreaterThan(oneContrast * 2);
  });
});

describe('sources', () => {
  it('drives a node at its own amplitude and frequency', () => {
    const grid = makeGrid(81, 81, -1, 1, -1, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dSetAllBoundaries(s, 'absorbing');
    const k = gridIndex(grid, 40, 40);
    wave2dAddSource(s, 40, 40, 0.5, 4);
    const solver = new Wave2DSolver();
    const dt = wave2dMaxStableDt(s);
    let peak = 0;
    for (let n = 0; n < 300; n++) {
      solver.step(s, dt);
      peak = Math.max(peak, Math.abs(s.u[k]));
      expect(Math.abs(s.u[k])).toBeLessThanOrEqual(0.5 + 1e-12);
    }
    expect(peak).toBeCloseTo(0.5, 1);
    expect(wave2dExtent(s).max).toBeGreaterThan(0);
  });

  it('stays silent until its start time', () => {
    const grid = makeGrid(41, 41, 0, 1, 0, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dAddSource(s, 20, 20, 1, 10, 0, 0.5);
    const solver = new Wave2DSolver();
    const dt = 0.01;
    solver.integrate(s, dt, 40); // t = 0.4 < 0.5
    expect(wave2dAmplitude(s)).toBe(0);
    solver.integrate(s, dt, 20); // past 0.5
    expect(wave2dAmplitude(s)).toBeGreaterThan(0);
  });

  it('adds one driver per row for a plane source', () => {
    const grid = makeGrid(21, 15, 0, 1, 0, 1);
    const s = makeWave2D({ grid, speed: 1 });
    wave2dAddPlaneSource(s, 3, 1, 5);
    expect(s.sources.length).toBe(15);
    expect(s.sources.every((src) => src.i === 3)).toBe(true);
  });
});

describe('Wave2DIntensity', () => {
  it('averages u² and resets cleanly', () => {
    const grid = makeGrid(5, 4, 0, 4, 0, 3);
    const s = makeWave2D({ grid });
    const acc = new Wave2DIntensity(grid);
    expect(acc.sampleCount).toBe(0);
    expect([...acc.mean()].every((v) => v === 0)).toBe(true);

    s.u[3] = 2;
    acc.accumulate(s);
    s.u[3] = 4;
    acc.accumulate(s);
    expect(acc.sampleCount).toBe(2);
    expect(acc.mean()[3]).toBeCloseTo((4 + 16) / 2, 12);

    acc.reset();
    expect(acc.sampleCount).toBe(0);
    expect(acc.mean()[3]).toBe(0);
  });
});

describe('buffer rotation', () => {
  it('swaps u and uPrev', () => {
    const s = makeWave2D({ grid: makeGrid(11, 11, 0, 1, 0, 1) });
    wave2dSetShape(s, gaussianBump2D(0.5, 0.5, 0.1));
    const cached = s.u;
    new Wave2DSolver().step(s, wave2dMaxStableDt(s));
    expect(s.u).not.toBe(cached);
    expect(s.uPrev).toBe(cached);
  });

  it('treats dt = 0 as a no-op', () => {
    const s = makeWave2D({ grid: makeGrid(11, 11, 0, 1, 0, 1) });
    wave2dSetShape(s, gaussianBump2D(0.5, 0.5, 0.1));
    const before = [...s.u];
    const solver = new Wave2DSolver();
    solver.step(s, 0);
    expect([...s.u]).toEqual(before);
    expect(solver.diagnostics.substeps).toBe(0);
  });
});
