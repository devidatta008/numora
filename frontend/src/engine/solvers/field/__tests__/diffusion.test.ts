/**
 * 2D diffusion — exact ADI eigenmodes, conservation, and steady-state profiles.
 *
 * The load-bearing test here is `exact amplification of a discrete eigenmode`.
 * Peaceman–Rachford applied to an eigenvector of both 1D operators has a
 * closed-form per-step factor `∏(1 − hλ)/(1 + hλ)`, and the eigenvalues
 * `λ = (4D/h²)sin²(kπh/2L)` come from theory rather than from the code — nothing
 * resembling that expression appears in `diffusion.ts`. So it is an independent
 * prediction the tridiagonal solve, the operator split, the face conductances and
 * the boundary pinning all have to satisfy simultaneously, to 1e-12.
 *
 * The other structural test is the two-slab steady state. A conservative
 * `∇·(D∇T)` discretisation puts the interface at `D₂/(D₁+D₂)`; the sloppy
 * `D∇²T` form puts it at the midpoint. With `D₂/D₁ = 3` those are 0.75 and 0.5,
 * which no tolerance can confuse.
 */

import { describe, it, expect } from 'vitest';
import { makeGrid, gridIndex, gridX, gridY } from '../grid';
import { solveTridiagonal } from '../../symbolic/linalg';
import {
  makeDiffusion2D,
  Diffusion2DSolver,
  diffusionSetField,
  diffusionSetBoundaries,
  diffusionSetSource,
  diffusionSetMaterialStep,
  diffusionPinRect,
  diffusionCriticalDt,
  diffusionMaxStableDt,
  diffusionStabilityNumber,
  diffusionHeatContent,
  diffusionModeDecayRate,
  diffusionExtent,
  diffusionIsFinite,
  diffusionHeatmap,
  tridiagonalSolveInPlace,
  type Diffusion2DState,
} from '../diffusion';

const DIRICHLET_ZERO = {
  left: { kind: 'dirichlet' as const, value: 0 },
  right: { kind: 'dirichlet' as const, value: 0 },
  bottom: { kind: 'dirichlet' as const, value: 0 },
  top: { kind: 'dirichlet' as const, value: 0 },
};

/** Discrete Dirichlet eigenvalue of the 1D operator: `(4D/h²)·sin²(kπ/2(n−1))`. */
const discreteEigenvalue = (D: number, h: number, k: number, n: number): number =>
  ((4 * D) / (h * h)) * Math.sin((k * Math.PI) / (2 * (n - 1))) ** 2;

const setEigenmode = (state: Diffusion2DState, m: number, n: number): void => {
  const { grid } = state;
  const Lx = grid.xMax - grid.xMin;
  const Ly = grid.yMax - grid.yMin;
  diffusionSetField(
    state,
    (x, y) =>
      Math.sin((m * Math.PI * (x - grid.xMin)) / Lx) *
      Math.sin((n * Math.PI * (y - grid.yMin)) / Ly),
  );
};

const maxAbs = (a: Float64Array): number => {
  let m = 0;
  for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k]));
  return m;
};

describe('makeDiffusion2D', () => {
  it('sizes its fields from the grid and defaults to insulated edges', () => {
    const s = makeDiffusion2D({ grid: makeGrid(7, 5, 0, 6, 0, 4), diffusivity: 2.5 });
    expect(s.T.length).toBe(35);
    expect(s.diffusivity.length).toBe(35);
    expect(s.fixedMask.length).toBe(35);
    expect([...s.diffusivity].every((d) => d === 2.5)).toBe(true);
    expect(s.boundaries.left).toEqual({ kind: 'neumann' });
    expect(s.scheme).toBe('crank-nicolson');
    expect(s.source).toBeNull();
    // Insulated everywhere means nothing is pinned.
    expect([...s.fixedMask].every((v) => v === 0)).toBe(true);
  });

  it('pins the ring for Dirichlet edges, and unpins it when they change', () => {
    const grid = makeGrid(6, 4, 0, 5, 0, 3);
    const s = makeDiffusion2D({ grid, boundaries: { left: { kind: 'dirichlet', value: 7 } } });
    for (let j = 0; j < 4; j++) {
      expect(s.fixedMask[gridIndex(grid, 0, j)]).toBe(1);
      expect(s.T[gridIndex(grid, 0, j)]).toBe(7);
      expect(s.fixedMask[gridIndex(grid, 3, j)]).toBe(0);
    }
    diffusionSetBoundaries(s, { left: { kind: 'neumann' } });
    for (let j = 0; j < 4; j++) expect(s.fixedMask[gridIndex(grid, 0, j)]).toBe(0);
  });

  it('leaves interior pins alone when boundaries change', () => {
    const grid = makeGrid(11, 11, 0, 1, 0, 1);
    const s = makeDiffusion2D({ grid });
    diffusionPinRect(s, 0.4, 0.6, 0.4, 0.6, 300);
    const k = gridIndex(grid, 5, 5);
    expect(s.fixedMask[k]).toBe(1);
    diffusionSetBoundaries(s, DIRICHLET_ZERO);
    expect(s.fixedMask[k]).toBe(1);
    expect(s.fixedValue[k]).toBe(300);
  });

  it('refuses a grid too small to hold an interior, or a non-positive D', () => {
    expect(() => makeDiffusion2D({ grid: makeGrid(2, 9, 0, 1, 0, 1) })).toThrow('at least 3 nodes');
    expect(() => makeDiffusion2D({ grid: makeGrid(9, 9, 0, 1, 0, 1), diffusivity: 0 })).toThrow(
      'positive',
    );
    expect(() =>
      diffusionSetMaterialStep(makeDiffusion2D({ grid: makeGrid(9, 9, 0, 1, 0, 1) }), 0.5, -1),
    ).toThrow('positive');
  });
});

describe('explicit stability bound', () => {
  it('reduces to 1/(2D(1/dx² + 1/dy²)) for a uniform medium', () => {
    // dx = 0.1, dy = 0.2, D = 0.5 → 1/(2·0.5·(100 + 25)) = 0.008.
    const s = makeDiffusion2D({ grid: makeGrid(11, 6, 0, 1, 0, 1), diffusivity: 0.5 });
    expect(diffusionCriticalDt(s)).toBeCloseTo(0.008, 12);
    expect(diffusionStabilityNumber(s, 0.008)).toBeCloseTo(1, 12);
    expect(diffusionMaxStableDt(s)).toBeCloseTo(0.0072, 12);
  });

  it('tightens by four when the grid is refined by two', () => {
    const coarse = makeDiffusion2D({ grid: makeGrid(11, 11, 0, 1, 0, 1), diffusivity: 1 });
    const fine = makeDiffusion2D({ grid: makeGrid(21, 21, 0, 1, 0, 1), diffusivity: 1 });
    expect(diffusionCriticalDt(coarse) / diffusionCriticalDt(fine)).toBeCloseTo(4, 9);
  });

  it('follows the fastest material, not the average', () => {
    const s = makeDiffusion2D({ grid: makeGrid(11, 11, 0, 1, 0, 1), diffusivity: 1 });
    const before = diffusionCriticalDt(s);
    diffusionSetMaterialStep(s, 0.5, 10);
    expect(diffusionCriticalDt(s)).toBeCloseTo(before / 10, 9);
  });

  it('is unbounded when every node is pinned', () => {
    // Pinning the whole extent, not just a Dirichlet ring — a 3×3 grid still has
    // an interior node at (1,1), so the ring alone never covers everything.
    const s = makeDiffusion2D({ grid: makeGrid(9, 7, 0, 1, 0, 1) });
    diffusionPinRect(s, 0, 1, 0, 1, 4);
    expect([...s.fixedMask].every((v) => v === 1)).toBe(true);
    expect(diffusionCriticalDt(s)).toBe(Infinity);
    // And relaxing does not divide by that Infinity.
    const r = new Diffusion2DSolver().relaxToSteadyState(s);
    expect(r.converged).toBe(true);
    expect(r.iterations).toBe(1);
    expect(diffusionIsFinite(s)).toBe(true);
    expect([...s.T].every((v) => v === 4)).toBe(true);
  });
});

describe('exact amplification of a discrete eigenmode', () => {
  it('matches ∏(1−hλ)/(1+hλ) to rounding, at a dt far past the explicit limit', () => {
    const D = 0.3;
    const nx = 41;
    const ny = 31;
    const grid = makeGrid(nx, ny, 0, 1, 0, 1.5);
    const s = makeDiffusion2D({ grid, diffusivity: D, boundaries: DIRICHLET_ZERO });
    setEigenmode(s, 2, 1);
    const T0 = Float64Array.from(s.T);

    const lambdaX = discreteEigenvalue(D, grid.dx, 2, nx);
    const lambdaY = discreteEigenvalue(D, grid.dy, 1, ny);

    const dt = 0.01;
    // dx = 0.025, dy = 0.05, D = 0.3 → explicit limit 1/1200, so this is ~12×
    // past it. Any explicit scheme handed this step diverges immediately.
    expect(dt / diffusionCriticalDt(s)).toBeGreaterThan(10);

    const h = dt / 2;
    const g =
      ((1 - h * lambdaX) * (1 - h * lambdaY)) / ((1 + h * lambdaX) * (1 + h * lambdaY));
    expect(g).toBeGreaterThan(0);
    expect(g).toBeLessThan(1);

    const solver = new Diffusion2DSolver();
    const steps = 10;
    solver.integrate(s, dt, steps);
    expect(solver.diagnostics.substeps).toBe(1); // CN never sub-cycles
    expect(solver.diagnostics.stable).toBe(true);

    const expectedFactor = g ** steps;
    let worstRelative = 0;
    for (let k = 0; k < T0.length; k++) {
      if (Math.abs(T0[k]) < 1e-3) continue; // near a nodal line the ratio is noise
      const expected = T0[k] * expectedFactor;
      worstRelative = Math.max(worstRelative, Math.abs(s.T[k] - expected) / Math.abs(expected));
    }
    expect(worstRelative).toBeLessThan(1e-12);
  });

  it('holds the Dirichlet ring at zero throughout', () => {
    const grid = makeGrid(21, 17, 0, 1, 0, 1);
    const s = makeDiffusion2D({ grid, diffusivity: 0.5, boundaries: DIRICHLET_ZERO });
    setEigenmode(s, 1, 1);
    const solver = new Diffusion2DSolver();
    for (let n = 0; n < 20; n++) {
      solver.step(s, 0.002);
      for (let i = 0; i < grid.nx; i++) {
        expect(s.T[gridIndex(grid, i, 0)]).toBe(0);
        expect(s.T[gridIndex(grid, i, grid.ny - 1)]).toBe(0);
      }
      for (let j = 0; j < grid.ny; j++) {
        expect(s.T[gridIndex(grid, 0, j)]).toBe(0);
        expect(s.T[gridIndex(grid, grid.nx - 1, j)]).toBe(0);
      }
    }
  });

  it('decays a mode at the continuum rate D·π²((m/Lx)² + (n/Ly)²)', () => {
    const D = 0.3;
    const grid = makeGrid(41, 31, 0, 1, 0, 1.5);
    const s = makeDiffusion2D({ grid, diffusivity: D, boundaries: DIRICHLET_ZERO });
    setEigenmode(s, 2, 1);
    const probe = gridIndex(grid, 10, 15);
    const before = s.T[probe];
    expect(Math.abs(before)).toBeGreaterThan(0.5);

    const t = 0.05;
    new Diffusion2DSolver().integrate(s, 0.001, 50);
    const measured = -Math.log(s.T[probe] / before) / t;
    // The discrete operator's eigenvalue sits ~0.2% below the continuum one at
    // this resolution, so half a percent is the honest tolerance.
    expect(measured / diffusionModeDecayRate(s, 2, 1)).toBeCloseTo(1, 2);
  });
});

describe('orientation', () => {
  it('decays mode (2,1) and mode (1,2) at their own distinct rates', () => {
    // Lx = 1, Ly = 1.5, so rate(2,1)/rate(1,2) = 4.444/2.778 = 1.6. A transposed
    // index would swap them, and both would still look like plausible diffusion.
    const D = 0.2;
    const grid = makeGrid(41, 31, 0, 1, 0, 1.5);
    const a = makeDiffusion2D({ grid, diffusivity: D, boundaries: DIRICHLET_ZERO });
    const b = makeDiffusion2D({ grid, diffusivity: D, boundaries: DIRICHLET_ZERO });
    setEigenmode(a, 2, 1);
    setEigenmode(b, 1, 2);

    const rate21 = diffusionModeDecayRate(a, 2, 1);
    const rate12 = diffusionModeDecayRate(a, 1, 2);
    expect(rate21 / rate12).toBeCloseTo(4.444444 / 2.777778, 6);

    const probeA = gridIndex(grid, 10, 15);
    const probeB = gridIndex(grid, 20, 8);
    const a0 = a.T[probeA];
    const b0 = b.T[probeB];
    expect(Math.abs(a0)).toBeGreaterThan(0.5);
    expect(Math.abs(b0)).toBeGreaterThan(0.5);

    const t = 0.1;
    const solver = new Diffusion2DSolver();
    solver.integrate(a, 0.002, 50);
    solver.integrate(b, 0.002, 50);

    const measuredA = -Math.log(a.T[probeA] / a0) / t;
    const measuredB = -Math.log(b.T[probeB] / b0) / t;
    expect(measuredA / rate21).toBeCloseTo(1, 2);
    expect(measuredB / rate12).toBeCloseTo(1, 2);
    expect(measuredA).toBeGreaterThan(measuredB * 1.5);
  });

  it('spreads a hot column across x and a hot row across y, not the other way', () => {
    const grid = makeGrid(41, 61, 0, 2, 0, 3);
    const s = makeDiffusion2D({ grid, diffusivity: 1 });
    // A single hot column at i = 10 (x = 0.5). It must smear along x.
    diffusionSetField(s, (x) => (Math.abs(x - 0.5) < 1e-9 ? 1 : 0));
    expect(diffusionHeatContent(s)).toBeGreaterThan(0);
    new Diffusion2DSolver().integrate(s, 0.0005, 20);

    // Along the column the field is still uniform in y; across it, a spread.
    const col = (i: number, j: number) => s.T[gridIndex(grid, i, j)];
    expect(col(10, 5)).toBeCloseTo(col(10, 50), 12);
    expect(col(11, 30)).toBeGreaterThan(1e-4);
    expect(col(11, 30)).toBeLessThan(col(10, 30));
  });

  it('emits heatmap rows as out[j][i]', () => {
    const grid = makeGrid(4, 3, 0, 3, 0, 2);
    const s = makeDiffusion2D({ grid });
    s.T[gridIndex(grid, 2, 0)] = 7;
    s.T[gridIndex(grid, 0, 2)] = 9;
    const rows = diffusionHeatmap(s);
    expect(rows.length).toBe(3);
    expect(rows[0].length).toBe(4);
    expect(rows[0][2]).toBe(7);
    expect(rows[2][0]).toBe(9);
    expect(diffusionExtent(s)).toEqual({ min: 0, max: 9 });
  });
});

describe('steady state', () => {
  it('relaxes to an exactly linear profile between two Dirichlet walls', () => {
    const grid = makeGrid(41, 21, 0, 1, 0, 0.5);
    const s = makeDiffusion2D({
      grid,
      diffusivity: 1,
      boundaries: {
        left: { kind: 'dirichlet', value: 0 },
        right: { kind: 'dirichlet', value: 1 },
        bottom: { kind: 'neumann' },
        top: { kind: 'neumann' },
      },
    });
    const result = new Diffusion2DSolver().relaxToSteadyState(s, { tolerance: 1e-13 });
    expect(result.converged).toBe(true);
    expect(result.iterations).toBeLessThan(20000);

    // T = x solves the discrete Laplacian exactly and satisfies zero flux at the
    // insulated edges, so this is not an approximation of the answer — it is the answer.
    let worst = 0;
    for (let j = 0; j < grid.ny; j++) {
      for (let i = 0; i < grid.nx; i++) {
        worst = Math.max(worst, Math.abs(s.T[gridIndex(grid, i, j)] - gridX(grid, i)));
      }
    }
    expect(worst).toBeLessThan(1e-8);
  });

  it('puts the two-slab interface at D₂/(D₁+D₂), not at the midpoint', () => {
    const grid = makeGrid(101, 11, 0, 1, 0, 0.2);
    const s = makeDiffusion2D({
      grid,
      diffusivity: 1,
      boundaries: {
        left: { kind: 'dirichlet', value: 0 },
        right: { kind: 'dirichlet', value: 1 },
        bottom: { kind: 'neumann' },
        top: { kind: 'neumann' },
      },
    });
    diffusionSetMaterialStep(s, 0.5, 3);
    const result = new Diffusion2DSolver().relaxToSteadyState(s, { tolerance: 1e-13 });
    expect(result.converged).toBe(true);

    const j = 5;
    const at = (x: number) => s.T[gridIndex(grid, Math.round(x * (grid.nx - 1)), j)];

    // Conservative form → 3/(1+3) = 0.75. Non-conservative `D∇²T` → 0.5.
    expect(at(0.5)).toBeCloseTo(0.75, 2);
    expect(at(0.5)).toBeGreaterThan(0.7);

    // Steady flux is continuous, so the gradients are inversely proportional to D:
    // three times steeper in the slow slab.
    const slopeLeft = (at(0.4) - at(0.2)) / 0.2;
    const slopeRight = (at(0.8) - at(0.6)) / 0.2;
    expect(slopeLeft / slopeRight).toBeCloseTo(3, 1);
  });

  it('reports a residual instead of pretending when it runs out of iterations', () => {
    const grid = makeGrid(41, 41, 0, 1, 0, 1);
    const s = makeDiffusion2D({
      grid,
      boundaries: { ...DIRICHLET_ZERO, right: { kind: 'dirichlet', value: 1 } },
    });
    const r = new Diffusion2DSolver().relaxToSteadyState(s, { maxIterations: 3 });
    expect(r.iterations).toBe(3);
    expect(r.converged).toBe(false);
    expect(r.residual).toBeGreaterThan(1e-10);
  });

  it('restores the callers scheme afterwards', () => {
    const s = makeDiffusion2D({
      grid: makeGrid(11, 11, 0, 1, 0, 1),
      scheme: 'explicit',
      boundaries: DIRICHLET_ZERO,
    });
    diffusionSetField(s, () => 1);
    new Diffusion2DSolver().relaxToSteadyState(s, { maxIterations: 5 });
    expect(s.scheme).toBe('explicit');
  });

  it('holds an interior heater and grades the field away from it', () => {
    const grid = makeGrid(51, 51, 0, 1, 0, 1);
    const s = makeDiffusion2D({ grid, diffusivity: 1, boundaries: DIRICHLET_ZERO });
    diffusionPinRect(s, 0.45, 0.55, 0.45, 0.55, 100);
    const solver = new Diffusion2DSolver();
    const r = solver.relaxToSteadyState(s, { tolerance: 1e-11 });
    expect(r.converged).toBe(true);

    const centre = gridIndex(grid, 25, 25);
    expect(s.T[centre]).toBe(100);
    expect(diffusionExtent(s).max).toBeCloseTo(100, 9);
    expect(diffusionExtent(s).min).toBe(0);

    // Monotone decrease along a ray from the heater to the cold wall.
    let prev = Infinity;
    for (let i = 25; i < grid.nx; i++) {
      const v = s.T[gridIndex(grid, i, 25)];
      expect(v).toBeLessThanOrEqual(prev + 1e-9);
      prev = v;
    }
    expect(s.T[gridIndex(grid, 35, 25)]).toBeGreaterThan(1);
  });
});

describe('conservation', () => {
  const conservationCase = (scheme: 'explicit' | 'crank-nicolson', variableD: boolean) => {
    const grid = makeGrid(41, 31, 0, 2, 0, 1.5);
    const s = makeDiffusion2D({ grid, diffusivity: 1, scheme });
    if (variableD) diffusionSetMaterialStep(s, 1, 4);
    diffusionSetField(s, (x, y) => Math.exp(-(((x - 0.6) ** 2 + (y - 0.7) ** 2) / 0.02)));
    const before = diffusionHeatContent(s);
    expect(before).toBeGreaterThan(0);
    new Diffusion2DSolver().integrate(s, 0.002, 200);
    return { before, after: diffusionHeatContent(s), state: s };
  };

  it('conserves total heat inside insulated walls, explicit scheme', () => {
    const { before, after } = conservationCase('explicit', false);
    expect(Math.abs(after - before) / before).toBeLessThan(1e-12);
  });

  it('conserves total heat inside insulated walls, Crank–Nicolson', () => {
    const { before, after } = conservationCase('crank-nicolson', false);
    expect(Math.abs(after - before) / before).toBeLessThan(1e-12);
  });

  it('still conserves it across a material interface', () => {
    // The discriminating case: `∇·(D∇T)` conserves, `D∇²T` does not.
    const explicitRun = conservationCase('explicit', true);
    expect(Math.abs(explicitRun.after - explicitRun.before) / explicitRun.before).toBeLessThan(
      1e-12,
    );
    const cnRun = conservationCase('crank-nicolson', true);
    expect(Math.abs(cnRun.after - cnRun.before) / cnRun.before).toBeLessThan(1e-12);
    // And the heat really did move — otherwise conservation is trivially true.
    expect(maxAbs(cnRun.state.T)).toBeLessThan(0.9);
  });

  it('obeys the maximum principle under explicit stepping', () => {
    const grid = makeGrid(41, 41, 0, 1, 0, 1);
    const s = makeDiffusion2D({ grid, diffusivity: 1, scheme: 'explicit' });
    diffusionSetField(s, (x, y) => Math.exp(-(((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.01)));
    const solver = new Diffusion2DSolver();
    for (let n = 0; n < 60; n++) {
      solver.step(s, 0.001);
      const { min, max } = diffusionExtent(s);
      expect(max).toBeLessThanOrEqual(1 + 1e-12);
      expect(min).toBeGreaterThanOrEqual(-1e-12);
    }
  });
});

describe('source term', () => {
  it('heats a closed insulated box at exactly S per second, both schemes', () => {
    for (const scheme of ['explicit', 'crank-nicolson'] as const) {
      const s = makeDiffusion2D({ grid: makeGrid(21, 15, 0, 1, 0, 1), scheme });
      diffusionSetSource(s, () => 2);
      new Diffusion2DSolver().integrate(s, 0.01, 50); // t = 0.5
      expect(s.t).toBeCloseTo(0.5, 12);
      // Uniform source in a closed box stays uniform, so this is exact for both.
      for (let k = 0; k < s.T.length; k++) expect(s.T[k]).toBeCloseTo(1, 12);
    }
  });

  it('builds a hot spot under a localised source', () => {
    const grid = makeGrid(41, 41, 0, 1, 0, 1);
    const s = makeDiffusion2D({ grid, diffusivity: 0.05, boundaries: DIRICHLET_ZERO });
    diffusionSetSource(s, (x, y) => (Math.hypot(x - 0.3, y - 0.7) < 0.08 ? 10 : 0));
    new Diffusion2DSolver().integrate(s, 0.005, 100);
    const hot = s.T[gridIndex(grid, 12, 28)];
    const cold = s.T[gridIndex(grid, 30, 10)];
    expect(hot).toBeGreaterThan(cold * 5);
    expect(hot).toBeGreaterThan(0.1);
  });
});

describe('Gaussian spreading', () => {
  it('grows the variance as σ² = σ₀² + 2Dt', () => {
    const D = 0.25;
    const sigma0 = 0.4;
    const grid = makeGrid(121, 121, -3, 3, -3, 3);
    const s = makeDiffusion2D({ grid, diffusivity: D, boundaries: DIRICHLET_ZERO });
    diffusionSetField(s, (x, y) => Math.exp(-(x * x + y * y) / (2 * sigma0 * sigma0)));

    const variance = (): [number, number] => {
      let w = 0;
      let sx = 0;
      let sy = 0;
      for (let j = 0; j < grid.ny; j++) {
        for (let i = 0; i < grid.nx; i++) {
          const v = s.T[gridIndex(grid, i, j)];
          w += v;
          sx += v * gridX(grid, i) ** 2;
          sy += v * gridY(grid, j) ** 2;
        }
      }
      return [sx / w, sy / w];
    };

    const [vx0, vy0] = variance();
    expect(vx0).toBeCloseTo(sigma0 * sigma0, 3);
    expect(vy0).toBeCloseTo(sigma0 * sigma0, 3);

    const t = 0.5;
    new Diffusion2DSolver().integrate(s, 0.005, 100);
    const [vx, vy] = variance();
    const expected = sigma0 * sigma0 + 2 * D * t;
    expect(vx / expected).toBeCloseTo(1, 1);
    expect(vy / expected).toBeCloseTo(1, 1);
    // Isotropic: the two axes must agree far more tightly than either matches theory.
    expect(vx / vy).toBeCloseTo(1, 6);
  });
});

describe('scheme selection', () => {
  it('sub-cycles the explicit scheme and reports what it did', () => {
    const s = makeDiffusion2D({
      grid: makeGrid(41, 41, 0, 1, 0, 1),
      diffusivity: 1,
      scheme: 'explicit',
      boundaries: DIRICHLET_ZERO,
    });
    diffusionSetField(s, (x, y) => Math.sin(Math.PI * x) * Math.sin(Math.PI * y));
    const solver = new Diffusion2DSolver();
    solver.step(s, 3.5 * diffusionMaxStableDt(s));
    expect(solver.diagnostics.substeps).toBe(4);
    expect(solver.diagnostics.scheme).toBe('explicit');
    expect(solver.diagnostics.stable).toBe(true);
    expect(solver.diagnostics.stabilityNumber).toBeLessThan(1);
    expect(diffusionIsFinite(s)).toBe(true);
  });

  it('flags an explicit dt it cannot reach instead of grinding', () => {
    const s = makeDiffusion2D({
      grid: makeGrid(41, 41, 0, 1, 0, 1),
      scheme: 'explicit',
      boundaries: DIRICHLET_ZERO,
    });
    const solver = new Diffusion2DSolver(2);
    solver.step(s, 500 * diffusionCriticalDt(s));
    expect(solver.diagnostics.substeps).toBe(2);
    expect(solver.diagnostics.stable).toBe(false);
    expect(solver.diagnostics.stabilityNumber).toBeGreaterThan(1);
  });

  it('never sub-cycles Crank–Nicolson, however large the step', () => {
    const s = makeDiffusion2D({
      grid: makeGrid(41, 41, 0, 1, 0, 1),
      boundaries: DIRICHLET_ZERO,
    });
    diffusionSetField(s, (x, y) => Math.sin(Math.PI * x) * Math.sin(Math.PI * y));
    const solver = new Diffusion2DSolver();
    solver.step(s, 5000 * diffusionCriticalDt(s));
    expect(solver.diagnostics.substeps).toBe(1);
    expect(solver.diagnostics.stable).toBe(true);
    expect(solver.diagnostics.scheme).toBe('crank-nicolson');
    expect(diffusionIsFinite(s)).toBe(true);
    // Enormously over the explicit limit and still not blowing up — that is the
    // entire reason the implicit path exists.
    expect(maxAbs(s.T)).toBeLessThan(1);
  });

  it('converges to the same answer as the step shrinks', () => {
    // The two schemes share one spatial operator and differ only in time
    // accuracy, so their disagreement must vanish with `dt` — quartering the step
    // should roughly quarter the gap (explicit is first-order in time and
    // dominates). A *fixed* offset that refused to shrink would mean the two
    // paths disagree about the operator itself, which is the bug worth catching;
    // a plain tolerance on a single `dt` cannot tell the two apart.
    const grid = makeGrid(31, 31, 0, 1, 0, 1);
    const init = (x: number, y: number) =>
      Math.exp(-(((x - 0.4) ** 2 + (y - 0.6) ** 2) / 0.01));

    const gapAt = (dt: number, steps: number): number => {
      const a = makeDiffusion2D({ grid, diffusivity: 1, scheme: 'explicit' });
      const b = makeDiffusion2D({ grid, diffusivity: 1, scheme: 'crank-nicolson' });
      diffusionSetField(a, init);
      diffusionSetField(b, init);
      new Diffusion2DSolver().integrate(a, dt, steps);
      new Diffusion2DSolver().integrate(b, dt, steps);
      expect(a.t).toBeCloseTo(b.t, 12);
      let worst = 0;
      for (let k = 0; k < a.T.length; k++) worst = Math.max(worst, Math.abs(a.T[k] - b.T[k]));
      return worst;
    };

    const critical = diffusionCriticalDt(
      makeDiffusion2D({ grid, diffusivity: 1, scheme: 'explicit' }),
    );
    const coarse = gapAt(0.4 * critical, 40);
    const fine = gapAt(0.1 * critical, 160);
    expect(coarse).toBeLessThan(0.02);
    expect(fine).toBeLessThan(coarse);
    expect(coarse / fine).toBeGreaterThan(2.5);
  });
});

describe('step contract', () => {
  it('treats dt = 0 as a no-op and rejects a non-finite dt', () => {
    const s = makeDiffusion2D({ grid: makeGrid(11, 11, 0, 1, 0, 1) });
    diffusionSetField(s, (x) => x);
    const before = [...s.T];
    const solver = new Diffusion2DSolver();
    solver.step(s, 0);
    expect([...s.T]).toEqual(before);
    expect(solver.diagnostics.substeps).toBe(0);
    expect(s.t).toBe(0);
    expect(() => solver.step(s, NaN)).toThrow('finite');
    expect(() => solver.step(s, Infinity)).toThrow('finite');
  });

  it('swaps the temperature buffer', () => {
    const s = makeDiffusion2D({ grid: makeGrid(11, 11, 0, 1, 0, 1) });
    diffusionSetField(s, (x, y) => x * y);
    const cached = s.T;
    new Diffusion2DSolver().step(s, 0.001);
    expect(s.T).not.toBe(cached);
    expect(s.T.length).toBe(cached.length);
  });

  it('advances t by exactly the requested dt', () => {
    const s = makeDiffusion2D({ grid: makeGrid(21, 21, 0, 1, 0, 1), scheme: 'explicit' });
    const solver = new Diffusion2DSolver();
    const dt = 7.3 * diffusionMaxStableDt(s);
    solver.step(s, dt);
    expect(solver.diagnostics.substeps).toBe(8);
    expect(s.t).toBeCloseTo(dt, 12);
  });

  it('reuses its scratch across differently sized states', () => {
    const solver = new Diffusion2DSolver();
    const small = makeDiffusion2D({ grid: makeGrid(11, 9, 0, 1, 0, 1) });
    const large = makeDiffusion2D({ grid: makeGrid(31, 41, 0, 1, 0, 1) });
    diffusionSetField(small, (x) => x);
    diffusionSetField(large, (x, y) => x + y);
    solver.step(small, 0.001);
    solver.step(large, 0.001);
    solver.step(small, 0.001);
    expect(diffusionIsFinite(small)).toBe(true);
    expect(diffusionIsFinite(large)).toBe(true);
  });
});

describe('tridiagonalSolveInPlace', () => {
  it('agrees with symbolic/linalg solveTridiagonal', () => {
    const n = 9;
    const sub = new Float64Array(n);
    const diag = new Float64Array(n);
    const sup = new Float64Array(n);
    const rhs = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      sub[i] = i === 0 ? 0 : -1 - 0.1 * i;
      sup[i] = i === n - 1 ? 0 : -1 + 0.05 * i;
      diag[i] = 4 + (i % 3);
      rhs[i] = Math.sin(i * 1.7) * 3;
    }
    const reference = solveTridiagonal([...sub], [...diag], [...sup], [...rhs]);
    const out = new Float64Array(n);
    tridiagonalSolveInPlace(sub, diag, sup, rhs, new Float64Array(n), out, n);
    for (let i = 0; i < n; i++) expect(out[i]).toBeCloseTo(reference[i], 12);
  });

  it('produces a solution that reproduces the right-hand side', () => {
    const n = 6;
    const sub = Float64Array.from([0, -1, -2, -1, -0.5, -1]);
    const diag = Float64Array.from([3, 5, 6, 4, 3, 2]);
    const sup = Float64Array.from([-1, -2, -1, -1, -0.5, 0]);
    const rhs = Float64Array.from([1, -2, 3, 0.5, -1, 2]);
    const out = new Float64Array(n);
    tridiagonalSolveInPlace(sub, diag, sup, rhs, new Float64Array(n), out, n);
    for (let i = 0; i < n; i++) {
      let v = diag[i] * out[i];
      if (i > 0) v += sub[i] * out[i - 1];
      if (i < n - 1) v += sup[i] * out[i + 1];
      expect(v).toBeCloseTo(rhs[i], 12);
    }
  });

  it('solves a single-equation system', () => {
    const out = new Float64Array(1);
    tridiagonalSolveInPlace(
      Float64Array.from([0]),
      Float64Array.from([4]),
      Float64Array.from([0]),
      Float64Array.from([8]),
      new Float64Array(1),
      out,
      1,
    );
    expect(out[0]).toBe(2);
  });
});
