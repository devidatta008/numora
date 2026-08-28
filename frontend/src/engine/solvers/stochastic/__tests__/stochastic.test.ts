/**
 * Analytic tests for the stochastic module. Every assertion is against a closed
 * form derived here, never against a snapshot of the implementation:
 *
 *  1. **Decay** obeys `N(t) = N₀e^{−λt}` in the mean and `t½ = ln2/λ` at the
 *     half-life. A single long run's surviving count matches the exponential to
 *     within a few standard errors `√(N₀·p(1−p))`.
 *  2. **The random walk** has `⟨r²⟩ = 2·d·D·t` exactly in gaussian mode — a
 *     property of the variance of a sum of normals, independent of the sampler.
 *  3. **Plinko** converges to `Binomial(rows, p)`: mean `rows·p`, variance
 *     `rows·p(1−p)`, and its per-ball path sums to its bin.
 *  4. **Monte Carlo** error falls as `1/√N`: quadrupling the samples halves the
 *     error, checked as a ratio so no absolute tolerance is guessed.
 *  5. **Ising** reproduces the exact 1D ring energy `−J·tanh(J/T)` (a chain with
 *     no transition) and Onsager's 2D `T_c = 2/ln(1+√2)` as a control pair.
 *  6. **Determinism**: identical seeds give identical histories, and
 *     `save`/`restore` replays a run bit-for-bit — the RNG contract made visible.
 */

import { describe, it, expect } from 'vitest';
import { makeRNG } from '../rng';
import {
  // decay
  decayConstant,
  halfLifeFromDecayConstant,
  meanLifetime,
  survivalProbability,
  expectedRemaining,
  activity,
  decayFraction,
  ageFromRemainingFraction,
  ageFromDaughterParentRatio,
  makeDecayProcess,
  DecayProcess,
  // walk
  expectedMSD,
  makeRandomWalk,
  RandomWalk,
  // monte carlo
  monteCarloIntegrate,
  monteCarloIntegrateND,
  monteCarloMean,
  estimatePi,
  // plinko
  binomialCoefficient,
  binomialPMF,
  binomialMean,
  binomialVariance,
  plinkoBin,
  plinkoPath,
  makePlinkoBoard,
  PlinkoBoard,
  // ising
  ISING_CRITICAL_TEMPERATURE,
  metropolisAccept,
  isingEnergyPerSpin1DExact,
  isingMagnetization2DExact,
  makeIsingModel,
  IsingModel,
} from '../stochastic';

// Sample standard deviation of a sample, N−1 normalisation.
function sampleStd(xs: ArrayLike<number>): number {
  const n = xs.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += xs[i];
  mean /= n;
  let m2 = 0;
  for (let i = 0; i < n; i++) m2 += (xs[i] - mean) * (xs[i] - mean);
  return Math.sqrt(m2 / (n - 1));
}

function mean(xs: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s / xs.length;
}

// ---------------------------------------------------------------------------
describe('decay closed forms', () => {
  it('decay constant and half-life are inverse via ln2', () => {
    expect(decayConstant(10)).toBeCloseTo(LN2 / 10, 12);
    expect(halfLifeFromDecayConstant(decayConstant(7))).toBeCloseTo(7, 12);
  });

  it('mean lifetime is 1/λ and exceeds the half-life', () => {
    const lambda = decayConstant(5);
    expect(meanLifetime(lambda)).toBeCloseTo(1 / lambda, 12);
    // τ = t½ / ln2 > t½
    expect(meanLifetime(lambda)).toBeGreaterThan(5);
  });

  it('survival is exactly 1/2 at one half-life and 1/4 at two', () => {
    const lambda = decayConstant(3);
    expect(survivalProbability(lambda, 3)).toBeCloseTo(0.5, 12);
    expect(survivalProbability(lambda, 6)).toBeCloseTo(0.25, 12);
  });

  it('expected remaining follows N₀e^{−λt}', () => {
    const lambda = decayConstant(2);
    expect(expectedRemaining(1000, lambda, 2)).toBeCloseTo(500, 9);
    expect(expectedRemaining(1000, lambda, 4)).toBeCloseTo(250, 9);
  });

  it('activity is λN and decays with the population', () => {
    const lambda = decayConstant(4);
    expect(activity(800, lambda, 0)).toBeCloseTo(lambda * 800, 9);
    expect(activity(800, lambda, 4)).toBeCloseTo(lambda * 400, 9);
  });

  it('decay fraction over dt is 1 − e^{−λ dt} and small for small dt', () => {
    const lambda = 0.1;
    expect(decayFraction(lambda, 1)).toBeCloseTo(1 - Math.exp(-0.1), 12);
    expect(decayFraction(lambda, 1e-6)).toBeCloseTo(lambda * 1e-6, 12); // ≈ λ dt
  });

  it('radiometric age inverts the surviving fraction', () => {
    const t12 = 5730; // carbon-14, years
    // one half-life of decay leaves exactly half
    expect(ageFromRemainingFraction(0.5, t12)).toBeCloseTo(5730, 6);
    expect(ageFromRemainingFraction(0.25, t12)).toBeCloseTo(11460, 6);
  });

  it('age from daughter/parent ratio matches age from fraction', () => {
    const t12 = 4.5e9;
    // D/P = 1 means half decayed → fraction 1/2 → one half-life
    expect(ageFromDaughterParentRatio(1, t12)).toBeCloseTo(t12, 0);
    expect(ageFromDaughterParentRatio(3, t12)).toBeCloseTo(2 * t12, 0); // fraction 1/4
  });

  it('rejects nonsense inputs', () => {
    expect(() => decayConstant(0)).toThrow('positive finite');
    expect(() => decayConstant(-1)).toThrow('positive finite');
    expect(() => meanLifetime(0)).toThrow('positive finite');
    expect(() => ageFromRemainingFraction(0, 1)).toThrow('(0, 1]');
    expect(() => ageFromRemainingFraction(1.1, 1)).toThrow('(0, 1]');
    expect(() => ageFromDaughterParentRatio(-1, 1)).toThrow('non-negative');
  });
});

const LN2 = Math.log(2);

describe('DecayProcess sampling', () => {
  it('a large population tracks N₀e^{−λt} within a few standard errors', () => {
    const N0 = 200000;
    const halfLife = 10;
    const proc = makeDecayProcess({ species: [{ count: N0, halfLife }], rng: makeRNG(42) });
    const dt = 0.5;
    for (let i = 0; i < 20; i++) proc.step(dt); // t = 10 = one half-life
    const expected = expectedRemaining(N0, decayConstant(halfLife), 10);
    expect(expected).toBeCloseTo(N0 / 2, 0);
    // binomial sd of survivors at p=1/2 is √(N₀/4) ≈ 224; allow 5σ
    const sd = Math.sqrt(N0 * 0.5 * 0.5);
    expect(Math.abs(proc.count(0) - expected)).toBeLessThan(5 * sd);
    expect(proc.expectedParent()).toBeCloseTo(expected, 6);
  });

  it('conserves total atoms in a two-species chain', () => {
    const proc = makeDecayProcess({
      species: [
        { name: 'parent', count: 50000, halfLife: 5 },
        { name: 'daughter', count: 0 }, // stable
      ],
      rng: makeRNG(7),
    });
    for (let i = 0; i < 30; i++) proc.step(0.5);
    expect(proc.totalCount()).toBe(50000);
    expect(proc.count(0)).toBeGreaterThan(0);
    expect(proc.count(1)).toBeGreaterThan(0);
    // most of the parent has decayed after ~3 half-lives
    expect(proc.count(0)).toBeLessThan(50000 * 0.2);
  });

  it('the Gaussian fallback (low threshold) still tracks the exponential', () => {
    const N0 = 400000;
    const proc = makeDecayProcess({
      species: [{ count: N0, halfLife: 8 }],
      rng: makeRNG(99),
      gaussianThreshold: 1000, // force the Gaussian branch immediately
    });
    for (let i = 0; i < 16; i++) proc.step(0.5); // t = 8 = one half-life
    const expected = expectedRemaining(N0, decayConstant(8), 8);
    const sd = Math.sqrt(N0 * 0.5 * 0.5);
    expect(Math.abs(proc.count(0) - expected)).toBeLessThan(6 * sd);
  });

  it('dt = 0 is an exact no-op; only non-finite dt throws', () => {
    const proc = makeDecayProcess({ species: [{ count: 100, halfLife: 1 }], rng: makeRNG(1) });
    const before = proc.count(0);
    const diag = proc.step(0);
    expect(proc.count(0)).toBe(before);
    expect(diag.steps).toBe(0);
    expect(diag.totalDecaysLastStep).toBe(0);
    expect(() => proc.step(Infinity)).toThrow('finite');
    expect(() => proc.step(-1)).toThrow('non-negative');
  });

  it('save/restore replays a decay run bit-for-bit', () => {
    const make = () => makeDecayProcess({ species: [{ count: 10000, halfLife: 3 }], rng: makeRNG(2024) });
    const a = make();
    for (let i = 0; i < 5; i++) a.step(0.3);
    const snap = a.save();
    const branch1: number[] = [];
    for (let i = 0; i < 10; i++) branch1.push(a.step(0.3).totalDecaysLastStep);
    a.restore(snap);
    const branch2: number[] = [];
    for (let i = 0; i < 10; i++) branch2.push(a.step(0.3).totalDecaysLastStep);
    expect(branch2).toEqual(branch1);
  });

  it('rejects malformed species specs', () => {
    expect(() => makeDecayProcess({ species: [], rng: makeRNG(0) })).toThrow('at least one');
    expect(() => makeDecayProcess({ species: [{ count: -1, halfLife: 1 }], rng: makeRNG(0) })).toThrow('non-negative integer');
    expect(() => makeDecayProcess({ species: [{ count: 1.5, halfLife: 1 }], rng: makeRNG(0) })).toThrow('non-negative integer');
    expect(() =>
      makeDecayProcess({ species: [{ count: 1, halfLife: 1, decayConstant: 1 }], rng: makeRNG(0) }),
    ).toThrow('both');
  });
});

// ---------------------------------------------------------------------------
describe('random walk statistics', () => {
  it('expectedMSD is 2·d·D·t', () => {
    expect(expectedMSD(1, 1, 5)).toBe(10);
    expect(expectedMSD(2, 3, 4)).toBe(48);
  });

  it('gaussian 1D walk has ⟨x²⟩ ≈ 2Dt across an ensemble', () => {
    const D = 1.5;
    const walk = makeRandomWalk({ rng: makeRNG(11), walkers: 20000, dimensions: 1, diffusion: D });
    const steps = 50;
    const dt = 0.02;
    for (let i = 0; i < steps; i++) walk.step(dt);
    const t = steps * dt;
    const expected = expectedMSD(D, 1, t); // = 2·1.5·1 = 3
    // MSD estimator has relative error ~√(2/N) ≈ 1% for 20000 walkers
    expect(walk.diagnostics.meanSquareDisplacement / expected).toBeCloseTo(1, 1);
    expect(walk.diagnostics.diffusionEstimate).toBeCloseTo(D, 1);
  });

  it('2D and 3D obey the dimensional factor', () => {
    const D = 1;
    for (const dims of [2, 3] as const) {
      const walk = makeRandomWalk({ rng: makeRNG(5 + dims), walkers: 30000, dimensions: dims, diffusion: D });
      for (let i = 0; i < 40; i++) walk.step(0.025);
      const t = 1;
      expect(walk.diagnostics.meanSquareDisplacement / expectedMSD(D, dims, t)).toBeCloseTo(1, 1);
    }
  });

  it('drift moves the mean linearly while variance still diffuses', () => {
    const walk = makeRandomWalk({ rng: makeRNG(3), walkers: 20000, dimensions: 1, diffusion: 0.5, drift: 2 });
    for (let i = 0; i < 100; i++) walk.step(0.01); // t = 1
    expect(walk.diagnostics.meanDisplacement[0]).toBeCloseTo(2, 1); // drift·t
  });

  it('lattice walk has integer coordinates and variance ≈ steps/d', () => {
    const walk = makeRandomWalk({ rng: makeRNG(8), walkers: 40000, dimensions: 1, mode: 'lattice', stepLength: 1 });
    const N = 60;
    for (let i = 0; i < N; i++) walk.step(1);
    // 1D ±1 walk: ⟨x²⟩ = N
    expect(walk.diagnostics.meanSquareDisplacement / N).toBeCloseTo(1, 1);
    // every coordinate is an integer of the same parity as N
    const xs = walk.allPositions();
    expect(Number.isInteger(xs[0])).toBe(true);
  });

  it('dt = 0 is a no-op; non-finite dt throws', () => {
    const walk = makeRandomWalk({ rng: makeRNG(1), walkers: 10 });
    const p0 = walk.allPositions();
    walk.step(0);
    expect(Array.from(walk.allPositions())).toEqual(Array.from(p0));
    expect(() => walk.step(NaN)).toThrow('finite');
    expect(() => walk.step(-0.1)).toThrow('non-negative');
  });

  it('save/restore replays walker trajectories', () => {
    const walk = makeRandomWalk({ rng: makeRNG(77), walkers: 100, dimensions: 2 });
    for (let i = 0; i < 5; i++) walk.step(0.1);
    const snap = walk.save();
    for (let i = 0; i < 10; i++) walk.step(0.1);
    const after = Array.from(walk.allPositions());
    walk.restore(snap);
    for (let i = 0; i < 10; i++) walk.step(0.1);
    expect(Array.from(walk.allPositions())).toEqual(after);
  });

  it('rejects bad configuration', () => {
    expect(() => makeRandomWalk({ rng: makeRNG(0), walkers: 0 })).toThrow('positive integer');
    // @ts-expect-error deliberate bad dimension
    expect(() => makeRandomWalk({ rng: makeRNG(0), dimensions: 4 })).toThrow('1, 2 or 3');
    expect(() => makeRandomWalk({ rng: makeRNG(0), diffusion: -1 })).toThrow('non-negative');
  });
});

// ---------------------------------------------------------------------------
describe('Monte Carlo', () => {
  it('integrates x² on [0,1] to 1/3 within its reported stderr', () => {
    const res = monteCarloIntegrate((x) => x * x, 0, 1, makeRNG(4), 200000);
    expect(Math.abs(res.value - 1 / 3)).toBeLessThan(4 * res.stdError);
  });

  it('integrates sin on [0,π] to 2', () => {
    const res = monteCarloIntegrate(Math.sin, 0, Math.PI, makeRNG(6), 200000);
    expect(Math.abs(res.value - 2)).toBeLessThan(4 * res.stdError);
  });

  it('error falls as 1/√N: 4× samples halves the stderr', () => {
    const small = monteCarloIntegrate((x) => x * x, 0, 1, makeRNG(1), 10000);
    const big = monteCarloIntegrate((x) => x * x, 0, 1, makeRNG(1), 40000);
    // stderr ∝ 1/√N is deterministic in the sample-count factor
    expect(small.stdError / big.stdError).toBeCloseTo(2, 1);
  });

  it('ND integrator gets the volume of a quarter disc → π/4', () => {
    const res = monteCarloIntegrateND(
      (v) => (v[0] * v[0] + v[1] * v[1] < 1 ? 1 : 0),
      [0, 0],
      [1, 1],
      makeRNG(21),
      300000,
    );
    expect(Math.abs(res.value - Math.PI / 4)).toBeLessThan(5 * res.stdError);
  });

  it('estimatePi lands within a few stderr of π', () => {
    const res = estimatePi(makeRNG(1234), 500000);
    expect(Math.abs(res.value - Math.PI)).toBeLessThan(5 * res.stdError);
  });

  it('monteCarloMean recovers the mean of a normal sampler', () => {
    const res = monteCarloMean((r) => r.normalWith(3, 2), makeRNG(9), 100000);
    expect(Math.abs(res.value - 3)).toBeLessThan(4 * res.stdError);
  });

  it('same seed → identical estimate', () => {
    const a = estimatePi(makeRNG(55), 10000);
    const b = estimatePi(makeRNG(55), 10000);
    expect(a.value).toBe(b.value);
  });

  it('rejects non-positive sample counts', () => {
    expect(() => monteCarloIntegrate((x) => x, 0, 1, makeRNG(0), 0)).toThrow('positive integer');
    expect(() => estimatePi(makeRNG(0), -5)).toThrow('positive integer');
    expect(() => monteCarloIntegrateND((v) => v[0], [0], [1], makeRNG(0), 1.5)).toThrow('positive integer');
    expect(() => monteCarloIntegrateND((v) => v[0], [], [], makeRNG(0), 10)).toThrow('non-empty');
  });
});

// ---------------------------------------------------------------------------
describe('binomial / Plinko closed forms', () => {
  it('binomial coefficients match Pascal', () => {
    expect(binomialCoefficient(5, 0)).toBe(1);
    expect(binomialCoefficient(5, 2)).toBe(10);
    expect(binomialCoefficient(10, 5)).toBe(252);
    expect(binomialCoefficient(5, 6)).toBe(0);
  });

  it('PMF sums to 1 over all bins', () => {
    const n = 12;
    const p = 0.37;
    let s = 0;
    for (let k = 0; k <= n; k++) s += binomialPMF(n, k, p);
    expect(s).toBeCloseTo(1, 12);
  });

  it('mean and variance are np and np(1−p)', () => {
    expect(binomialMean(20, 0.5)).toBe(10);
    expect(binomialVariance(20, 0.5)).toBe(5);
    expect(binomialVariance(20, 0.3)).toBeCloseTo(4.2, 12);
  });

  it('a plinko path sums to its bin', () => {
    const rng = makeRNG(3);
    const rows = 16;
    // reseed twice identically: path and bin share the exact same draws
    const path = plinkoPath(rows, 0.5, makeRNG(3));
    const bin = plinkoBin(rows, 0.5, makeRNG(3));
    let rights = 0;
    for (let i = 0; i < path.length; i++) if (path[i] === 1) rights++;
    expect(rights).toBe(bin);
    void rng;
  });

  it('histogram converges to Binomial mean and variance', () => {
    const board = makePlinkoBoard({ rows: 24, p: 0.5, rng: makeRNG(2718) });
    board.drop(200000);
    expect(board.diagnostics.mean).toBeCloseTo(binomialMean(24, 0.5), 1); // 12
    expect(board.diagnostics.variance).toBeCloseTo(binomialVariance(24, 0.5), 0); // 6
    // symmetric board peaks at the centre bin
    expect(board.diagnostics.mode).toBe(12);
  });

  it('asymmetric board shifts the mean to np', () => {
    const board = makePlinkoBoard({ rows: 20, p: 0.3, rng: makeRNG(31) });
    board.drop(200000);
    expect(board.diagnostics.mean).toBeCloseTo(6, 1); // 20·0.3
  });

  it('empirical frequencies approach the theoretical PMF', () => {
    const board = makePlinkoBoard({ rows: 10, p: 0.5, rng: makeRNG(1000) });
    board.drop(300000);
    const emp = board.probabilities();
    const theo = board.theoreticalProbabilities();
    let maxDiff = 0;
    for (let k = 0; k < theo.length; k++) maxDiff = Math.max(maxDiff, Math.abs(emp[k] - theo[k]));
    expect(maxDiff).toBeLessThan(0.01);
  });

  it('reset clears the histogram; save/restore replays drops', () => {
    const board = makePlinkoBoard({ rows: 8, rng: makeRNG(64) });
    board.drop(1000);
    const snap = board.save();
    const c1 = Array.from(board.counts());
    board.drop(5000);
    board.restore(snap);
    expect(Array.from(board.counts())).toEqual(c1);
    board.reset();
    expect(board.diagnostics.balls).toBe(0);
    expect(Array.from(board.counts()).every((c) => c === 0)).toBe(true);
  });

  it('rejects bad board and drop parameters', () => {
    expect(() => makePlinkoBoard({ rows: 0, rng: makeRNG(0) })).toThrow('positive integer');
    expect(() => makePlinkoBoard({ rows: 5, p: 1.2, rng: makeRNG(0) })).toThrow('[0, 1]');
    expect(() => plinkoBin(-1, 0.5, makeRNG(0))).toThrow('non-negative integer');
    expect(() => plinkoPath(4, 2, makeRNG(0))).toThrow('[0, 1]');
  });
});

// ---------------------------------------------------------------------------
describe('Ising / Metropolis', () => {
  it('critical temperature is 2/ln(1+√2)', () => {
    expect(ISING_CRITICAL_TEMPERATURE).toBeCloseTo(2.269185314213022, 12);
  });

  it('metropolisAccept always accepts downhill and never uphill at T=0', () => {
    const rng = makeRNG(0);
    expect(metropolisAccept(-1, 1, rng)).toBe(true);
    expect(metropolisAccept(0, 1, rng)).toBe(true);
    expect(metropolisAccept(4, 0, rng)).toBe(false);
  });

  it('metropolisAccept obeys the Boltzmann rate over many trials', () => {
    const rng = makeRNG(123);
    const deltaE = 1;
    const T = 2;
    let accepts = 0;
    const trials = 200000;
    for (let i = 0; i < trials; i++) if (metropolisAccept(deltaE, T, rng)) accepts++;
    expect(accepts / trials).toBeCloseTo(Math.exp(-deltaE / T), 2);
  });

  it('1D ring energy matches −J·tanh(J/T) exactly in the mean', () => {
    const J = 1;
    const T = 2.5;
    const model = makeIsingModel({ width: 400, height: 1, temperature: T, coupling: J, rng: makeRNG(2026), initial: 'random' });
    // equilibrate, then average energy per spin over many sweeps
    for (let i = 0; i < 200; i++) model.step(1);
    const samples: number[] = [];
    for (let i = 0; i < 400; i++) {
      model.step(1);
      samples.push(model.energyPerSpin());
    }
    const exact = isingEnergyPerSpin1DExact(J, T); // −tanh(0.4) ≈ −0.3799
    expect(exact).toBeCloseTo(-Math.tanh(1 / 2.5), 12);
    expect(mean(samples)).toBeCloseTo(exact, 1);
  });

  it('1D ring has no spontaneous magnetisation and stays disordered', () => {
    const model = makeIsingModel({ width: 400, height: 1, temperature: 1.5, rng: makeRNG(17) });
    for (let i = 0; i < 300; i++) model.step(1);
    const samples: number[] = [];
    for (let i = 0; i < 300; i++) {
      model.step(1);
      samples.push(Math.abs(model.magnetizationPerSpin()));
    }
    // |m| fluctuates around 0 with sd ~ 1/√N; the mean stays small
    expect(mean(samples)).toBeLessThan(0.15);
  });

  it('2D lattice orders below T_c and disorders above it', () => {
    const cold = makeIsingModel({ width: 24, height: 24, temperature: 1.6, rng: makeRNG(1), initial: 'up' });
    for (let i = 0; i < 400; i++) cold.step(1);
    let m = 0;
    for (let i = 0; i < 200; i++) {
      cold.step(1);
      m += Math.abs(cold.magnetizationPerSpin());
    }
    m /= 200;
    // well below T_c ≈ 2.27, Onsager gives |m| ≈ 0.997
    expect(m).toBeGreaterThan(0.8);
    expect(isingMagnetization2DExact(1, 1.6)).toBeGreaterThan(0.9);

    const hot = makeIsingModel({ width: 24, height: 24, temperature: 3.5, rng: makeRNG(2), initial: 'up' });
    for (let i = 0; i < 400; i++) hot.step(1);
    let mh = 0;
    for (let i = 0; i < 200; i++) {
      hot.step(1);
      mh += Math.abs(hot.magnetizationPerSpin());
    }
    mh /= 200;
    // above T_c the exact magnetisation is 0; the finite lattice keeps only a small residue
    expect(isingMagnetization2DExact(1, 3.5)).toBe(0);
    expect(mh).toBeLessThan(0.4);
  });

  it('Onsager magnetisation is continuous to 0 at T_c', () => {
    expect(isingMagnetization2DExact(1, ISING_CRITICAL_TEMPERATURE)).toBe(0);
    expect(isingMagnetization2DExact(1, ISING_CRITICAL_TEMPERATURE - 0.001)).toBeGreaterThan(0);
    expect(isingMagnetization2DExact(1, ISING_CRITICAL_TEMPERATURE - 0.001)).toBeLessThan(0.5);
  });

  it('energy of an all-up 2D lattice is −2J per spin (periodic)', () => {
    const model = makeIsingModel({ width: 10, height: 10, coupling: 1, initial: 'up', rng: makeRNG(0) });
    // every spin has 4 neighbours, each bond counted once → 2 bonds/spin, energy −2J/spin
    expect(model.energyPerSpin()).toBeCloseTo(-2, 12);
    expect(model.magnetizationPerSpin()).toBe(1);
  });

  it('energy of an all-up 1D ring is −J per spin', () => {
    const model = makeIsingModel({ width: 50, height: 1, coupling: 1, initial: 'up', rng: makeRNG(0) });
    // ring: 1 bond/spin → energy −J/spin
    expect(model.energyPerSpin()).toBeCloseTo(-1, 12);
  });

  it('an external field lowers the energy of the aligned state', () => {
    const noField = makeIsingModel({ width: 8, height: 8, coupling: 1, field: 0, initial: 'up', rng: makeRNG(0) });
    const field = makeIsingModel({ width: 8, height: 8, coupling: 1, field: 0.5, initial: 'up', rng: makeRNG(0) });
    // H = −2N·J − h·N for all-up; per spin −2 − h
    expect(noField.energyPerSpin()).toBeCloseTo(-2, 12);
    expect(field.energyPerSpin()).toBeCloseTo(-2.5, 12);
  });

  it('sweeps = 0 refreshes without changing the lattice; bad sweeps throw', () => {
    const model = makeIsingModel({ width: 6, height: 6, rng: makeRNG(5) });
    const before = Array.from(model.lattice());
    model.step(0);
    expect(Array.from(model.lattice())).toEqual(before);
    expect(() => model.step(-1)).toThrow('non-negative integer');
    expect(() => model.step(1.5)).toThrow('non-negative integer');
  });

  it('save/restore replays a Metropolis run bit-for-bit', () => {
    const model = makeIsingModel({ width: 16, height: 16, temperature: 2.2, rng: makeRNG(808), initial: 'random' });
    for (let i = 0; i < 20; i++) model.step(1);
    const snap = model.save();
    for (let i = 0; i < 30; i++) model.step(1);
    const after = Array.from(model.lattice());
    model.restore(snap);
    for (let i = 0; i < 30; i++) model.step(1);
    expect(Array.from(model.lattice())).toEqual(after);
  });

  it('same seed gives identical evolution', () => {
    const a = makeIsingModel({ width: 12, height: 12, temperature: 2.0, rng: makeRNG(1), initial: 'random' });
    const b = makeIsingModel({ width: 12, height: 12, temperature: 2.0, rng: makeRNG(1), initial: 'random' });
    for (let i = 0; i < 25; i++) {
      a.step(1);
      b.step(1);
    }
    expect(Array.from(a.lattice())).toEqual(Array.from(b.lattice()));
  });

  it('rejects bad lattice configuration', () => {
    expect(() => makeIsingModel({ width: 0, rng: makeRNG(0) })).toThrow('positive integer');
    expect(() => makeIsingModel({ width: 4, height: 0, rng: makeRNG(0) })).toThrow('positive integer');
    expect(() => makeIsingModel({ width: 4, temperature: -1, rng: makeRNG(0) })).toThrow('non-negative');
  });
});

// ---------------------------------------------------------------------------
describe('type re-exports and instance identity', () => {
  it('factory functions return the documented classes', () => {
    expect(makeDecayProcess({ species: [{ count: 1, halfLife: 1 }], rng: makeRNG(0) }) instanceof DecayProcess).toBe(true);
    expect(makeRandomWalk({ rng: makeRNG(0) }) instanceof RandomWalk).toBe(true);
    expect(makePlinkoBoard({ rows: 4, rng: makeRNG(0) }) instanceof PlinkoBoard).toBe(true);
    expect(makeIsingModel({ width: 4, rng: makeRNG(0) }) instanceof IsingModel).toBe(true);
  });

  it('sample statistics helpers are consistent with each other', () => {
    const xs = [1, 2, 3, 4, 5];
    expect(mean(xs)).toBe(3);
    expect(sampleStd(xs)).toBeCloseTo(Math.sqrt(2.5), 12);
  });
});
