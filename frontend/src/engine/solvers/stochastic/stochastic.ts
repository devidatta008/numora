/**
 * Numora — stochastic processes: radioactive decay, random walks, Monte Carlo
 * estimation, the binomial/Plinko board, and the Metropolis/Ising model.
 *
 * Layer L1. The only import is `./rng` (L0). Every process here takes an `RNG`
 * as an explicit field and never constructs one internally, never reads a
 * global, and never calls `Math.random()`. That is what makes each run a
 * function of its seed alone: two identical `makeX({..., rng: makeRNG(7)})`
 * calls driven by the same step sequence produce byte-identical histories, and
 * a scene can be rewound by restoring the RNG state alongside the process state.
 *
 * Four decisions worth stating before reading:
 *
 * **Closed forms live next to the samplers.** Every stochastic quantity here has
 * an analytic expectation — `N₀e^{−λt}` for decay, `2Dt` for the walk, `np` and
 * `np(1−p)` for Plinko, `−J·tanh(J/T)` for the 1D Ising chain — and each is
 * exported as its own pure function. The samplers are tested *against* these, so
 * the functions are not conveniences; they are the specification the Monte Carlo
 * is allowed to converge to.
 *
 * **The Metropolis lattice is genuinely 1D when `height === 1`.** A 1×L periodic
 * lattice with the vertical neighbours suppressed is a ring, and a ring has the
 * exact solution `⟨E⟩/N = −J·tanh(J/T)` with no critical point. Keeping that
 * case honest — rather than double-counting a site's single row-neighbour as
 * two bonds — is what lets the 2D critical temperature be checked against a 1D
 * control that provably has none.
 *
 * **Large populations fall back to the Gaussian.** `RNG.binomial` is O(n) exact,
 * which is right for a Plinko ball dropped through 20 rows and wrong for 10⁸
 * nuclei decaying each frame. Above a threshold the decay sampler draws a
 * rounded normal with the matching mean and variance; the switch is a documented
 * approximation, not a silent one, and the threshold is set where the two
 * distributions are indistinguishable to the eye.
 *
 * **Every stateful process serialises.** `save()` captures the RNG state *and*
 * the process state (lattice, walker positions, surviving counts, histogram);
 * `restore()` puts both back. A decay curve that froze at t = 4000 is
 * reproducible from its snapshot, not just describable.
 */

import { RNG } from './rng';
import type { RNGState } from './rng';

/** Re-exported so a call site can name the generator type without a second import. */
export type { RNG, RNGState } from './rng';

const LN2 = Math.log(2);

// ---------------------------------------------------------------------------
// Radioactive decay — PhET "Radioactive Dating Game"
// ---------------------------------------------------------------------------

/** Decay constant λ from a half-life: `λ = ln2 / t½`. */
export function decayConstant(halfLife: number): number {
  if (!(halfLife > 0) || !Number.isFinite(halfLife)) {
    throw new Error(`decayConstant: half-life must be a positive finite number, got ${halfLife}`);
  }
  return LN2 / halfLife;
}

/** Half-life from a decay constant: `t½ = ln2 / λ`. Inverse of {@link decayConstant}. */
export function halfLifeFromDecayConstant(lambda: number): number {
  if (!(lambda > 0) || !Number.isFinite(lambda)) {
    throw new Error(`halfLifeFromDecayConstant: λ must be a positive finite number, got ${lambda}`);
  }
  return LN2 / lambda;
}

/** Mean lifetime τ = 1/λ, the expectation of a single nucleus's decay time. */
export function meanLifetime(lambda: number): number {
  if (!(lambda > 0) || !Number.isFinite(lambda)) {
    throw new Error(`meanLifetime: λ must be a positive finite number, got ${lambda}`);
  }
  return 1 / lambda;
}

/** Probability a single nucleus is still intact at time `t`: `e^{−λt}`. */
export function survivalProbability(lambda: number, t: number): number {
  return Math.exp(-lambda * t);
}

/** Expected surviving count of an `N₀`-atom population at time `t`: `N₀e^{−λt}`. */
export function expectedRemaining(N0: number, lambda: number, t: number): number {
  return N0 * Math.exp(-lambda * t);
}

/** Activity (decays per unit time) at time `t`: `A = λN₀e^{−λt}`. */
export function activity(N0: number, lambda: number, t: number): number {
  return lambda * N0 * Math.exp(-lambda * t);
}

/** Per-nucleus probability of decaying in an interval `dt`: `1 − e^{−λ·dt}`. */
export function decayFraction(lambda: number, dt: number): number {
  return -Math.expm1(-lambda * dt);
}

/**
 * Radiometric age from the surviving fraction `f = N/N₀`, given the half-life:
 * `t = t½ · log₂(1/f)`. The forward map for carbon dating with only parent left.
 */
export function ageFromRemainingFraction(fraction: number, halfLife: number): number {
  if (!(fraction > 0 && fraction <= 1)) {
    throw new Error(`ageFromRemainingFraction: fraction must lie in (0, 1], got ${fraction}`);
  }
  return halfLife * (Math.log(1 / fraction) / LN2);
}

/**
 * Radiometric age from the daughter-to-parent atom ratio `D/P`:
 * `t = t½ · log₂(1 + D/P)`. The map isochron dating actually uses, since the
 * total `N₀ = P + D` is not measured — only the two present-day populations are.
 */
export function ageFromDaughterParentRatio(ratio: number, halfLife: number): number {
  if (!(ratio >= 0) || !Number.isFinite(ratio)) {
    throw new Error(`ageFromDaughterParentRatio: ratio must be a non-negative finite number, got ${ratio}`);
  }
  return halfLife * (Math.log(1 + ratio) / LN2);
}

/** One nuclide in a decay chain. Provide exactly one of `halfLife` / `decayConstant`. */
export interface DecaySpeciesSpec {
  /** Optional label carried through to snapshots and diagnostics. */
  name?: string;
  /** Initial atom count. Must be a non-negative integer. */
  count: number;
  /** Half-life; mutually exclusive with `decayConstant`. Omit (or 0) for a stable nuclide. */
  halfLife?: number;
  /** Decay constant λ; mutually exclusive with `halfLife`. Omit (or 0) for a stable nuclide. */
  decayConstant?: number;
}

export interface DecayProcessConfig {
  /** The chain, parent first. The final species is treated as stable if its λ is 0. */
  species: readonly DecaySpeciesSpec[];
  rng: RNG;
  /** Above this population the binomial draw is replaced by a matched Gaussian. */
  gaussianThreshold?: number;
}

export interface DecayDiagnostics {
  steps: number;
  /** Elapsed process time in the same units as the half-lives. */
  time: number;
  /** Live count of every species after the last step, parent first. */
  counts: number[];
  /** Decays out of each species during the last step. `counts[i]` fell by this, `counts[i+1]` rose by it. */
  decaysLastStep: number[];
  /** Total decays across all species in the last step. */
  totalDecaysLastStep: number;
  /** Empirical activity: `totalDecaysLastStep / dt`, or 0 for a zero-length step. */
  activity: number;
}

export interface DecaySnapshot {
  rng: RNGState;
  counts: number[];
  steps: number;
  time: number;
}

/**
 * Sample the number of decays out of `count` nuclei each with per-step
 * probability `p`. Exact binomial up to `threshold`, matched Gaussian above it.
 */
function sampleDecays(count: number, p: number, rng: RNG, threshold: number): number {
  if (count <= 0 || p <= 0) return 0;
  if (p >= 1) return count;
  if (count <= threshold) return rng.binomial(count, p);
  const mean = count * p;
  const sd = Math.sqrt(count * p * (1 - p));
  let d = Math.round(rng.normalWith(mean, sd));
  if (d < 0) d = 0;
  if (d > count) d = count;
  return d;
}

/**
 * A radioactive decay chain integrated by direct binomial sampling — the
 * stochastic counterpart of the deterministic `N₀e^{−λt}`. Each `step(dt)` moves
 * a binomially-distributed number of atoms from every unstable species to its
 * daughter, so a run reproduces both the mean curve and its shot noise.
 */
export class DecayProcess {
  readonly lambdas: readonly number[];
  readonly names: readonly (string | undefined)[];
  private readonly rng: RNG;
  private readonly threshold: number;
  private counts: Float64Array;
  private readonly initial: Float64Array;

  readonly diagnostics: DecayDiagnostics;

  constructor(config: DecayProcessConfig) {
    if (!config.species || config.species.length === 0) {
      throw new Error('DecayProcess: at least one species is required');
    }
    if (!config.rng) throw new Error('DecayProcess: an RNG is required');
    const lambdas: number[] = [];
    const names: (string | undefined)[] = [];
    const counts = new Float64Array(config.species.length);
    config.species.forEach((s, i) => {
      if (!Number.isInteger(s.count) || s.count < 0) {
        throw new Error(`DecayProcess: species[${i}].count must be a non-negative integer, got ${s.count}`);
      }
      let lambda: number;
      if (s.decayConstant !== undefined && s.halfLife !== undefined) {
        throw new Error(`DecayProcess: species[${i}] sets both halfLife and decayConstant`);
      } else if (s.decayConstant !== undefined) {
        if (!(s.decayConstant >= 0) || !Number.isFinite(s.decayConstant)) {
          throw new Error(`DecayProcess: species[${i}].decayConstant must be non-negative and finite`);
        }
        lambda = s.decayConstant;
      } else if (s.halfLife !== undefined) {
        lambda = s.halfLife > 0 ? decayConstant(s.halfLife) : 0;
      } else {
        lambda = 0; // stable
      }
      lambdas.push(lambda);
      names.push(s.name);
      counts[i] = s.count;
    });
    this.lambdas = lambdas;
    this.names = names;
    this.rng = config.rng;
    this.threshold = config.gaussianThreshold ?? 100000;
    this.counts = counts;
    this.initial = counts.slice();
    this.diagnostics = {
      steps: 0,
      time: 0,
      counts: Array.from(counts),
      decaysLastStep: new Array(counts.length).fill(0),
      totalDecaysLastStep: 0,
      activity: 0,
    };
  }

  /** Live count of species `i`. */
  count(i: number): number {
    return this.counts[i];
  }

  /** All live counts, parent first. */
  allCounts(): number[] {
    return Array.from(this.counts);
  }

  /** Total atoms across the chain — conserved exactly for a closed chain. */
  totalCount(): number {
    let s = 0;
    for (let i = 0; i < this.counts.length; i++) s += this.counts[i];
    return s;
  }

  /**
   * Advance by `dt`. Only a non-finite `dt` throws; `dt === 0` is an exact
   * no-op that still refreshes the diagnostics snapshot. Decays are drawn top of
   * chain to bottom so a fresh daughter cannot decay again within the same step.
   */
  step(dt: number): DecayDiagnostics {
    if (!Number.isFinite(dt)) throw new Error(`DecayProcess.step: dt must be finite, got ${dt}`);
    if (dt < 0) throw new Error(`DecayProcess.step: dt must be non-negative, got ${dt}`);
    const decays = this.diagnostics.decaysLastStep;
    decays.fill(0);
    let total = 0;
    if (dt > 0) {
      for (let i = 0; i < this.counts.length; i++) {
        const lambda = this.lambdas[i];
        if (lambda <= 0) continue;
        const p = decayFraction(lambda, dt);
        const d = sampleDecays(this.counts[i], p, this.rng, this.threshold);
        if (d > 0) {
          this.counts[i] -= d;
          if (i + 1 < this.counts.length) this.counts[i + 1] += d;
          decays[i] = d;
          total += d;
        }
      }
      this.diagnostics.time += dt;
      this.diagnostics.steps += 1;
    }
    for (let i = 0; i < this.counts.length; i++) this.diagnostics.counts[i] = this.counts[i];
    this.diagnostics.totalDecaysLastStep = total;
    this.diagnostics.activity = dt > 0 ? total / dt : 0;
    return this.diagnostics;
  }

  /** Expected surviving count of species 0 under pure exponential decay at the current time. */
  expectedParent(): number {
    return expectedRemaining(this.initial[0], this.lambdas[0], this.diagnostics.time);
  }

  save(): DecaySnapshot {
    return {
      rng: this.rng.save(),
      counts: Array.from(this.counts),
      steps: this.diagnostics.steps,
      time: this.diagnostics.time,
    };
  }

  restore(snap: DecaySnapshot): void {
    this.rng.restore(snap.rng);
    this.counts = Float64Array.from(snap.counts);
    this.diagnostics.steps = snap.steps;
    this.diagnostics.time = snap.time;
    for (let i = 0; i < this.counts.length; i++) this.diagnostics.counts[i] = this.counts[i];
    this.diagnostics.decaysLastStep.fill(0);
    this.diagnostics.totalDecaysLastStep = 0;
    this.diagnostics.activity = 0;
  }
}

export function makeDecayProcess(config: DecayProcessConfig): DecayProcess {
  return new DecayProcess(config);
}

// ---------------------------------------------------------------------------
// Random walk / Brownian motion — ⟨r²⟩ = 2·d·D·t
// ---------------------------------------------------------------------------

export type RandomWalkMode = 'gaussian' | 'lattice';

export interface RandomWalkConfig {
  rng: RNG;
  /** Number of independent walkers whose statistics are tracked. Default 1. */
  walkers?: number;
  /** 1, 2 or 3. Default 1. */
  dimensions?: 1 | 2 | 3;
  /**
   * `'gaussian'` (default): each axis takes a normal displacement with variance
   * `2·D·dt`, giving the exact `⟨r²⟩ = 2·d·D·t`. `'lattice'`: each step is a
   * single ±`stepLength` hop along one random axis, `dt` only advancing time.
   */
  mode?: RandomWalkMode;
  /** Diffusion coefficient D for gaussian mode. Default 1. */
  diffusion?: number;
  /** Deterministic drift velocity per axis, added as `drift·dt`. Scalar or per-axis. */
  drift?: number | readonly number[];
  /** Hop length for lattice mode. Default 1. */
  stepLength?: number;
}

export interface RandomWalkDiagnostics {
  steps: number;
  time: number;
  /** Mean over walkers of `Σ_axes x²`, i.e. the empirical mean-square displacement. */
  meanSquareDisplacement: number;
  /** Mean displacement per axis — tends to `drift·t`. */
  meanDisplacement: number[];
  /** `MSD / (2·d·t)`, the empirical diffusion coefficient. NaN at `t = 0`. */
  diffusionEstimate: number;
}

export interface RandomWalkSnapshot {
  rng: RNGState;
  positions: number[];
  steps: number;
  time: number;
}

/** Analytic mean-square displacement of a drift-free walk: `⟨r²⟩ = 2·d·D·t`. */
export function expectedMSD(diffusion: number, dimensions: number, t: number): number {
  return 2 * dimensions * diffusion * t;
}

/**
 * An ensemble of independent random walkers, all starting at the origin. The
 * gaussian mode is exact Brownian motion (`⟨r²⟩ = 2·d·D·t`); the lattice mode is
 * the classic ±1 walk whose variance grows one unit per hop.
 */
export class RandomWalk {
  readonly walkers: number;
  readonly dimensions: 1 | 2 | 3;
  readonly mode: RandomWalkMode;
  readonly diffusion: number;
  readonly stepLength: number;
  private readonly drift: Float64Array;
  private readonly rng: RNG;
  private positions: Float64Array;

  readonly diagnostics: RandomWalkDiagnostics;

  constructor(config: RandomWalkConfig) {
    if (!config.rng) throw new Error('RandomWalk: an RNG is required');
    const walkers = config.walkers ?? 1;
    const dimensions = config.dimensions ?? 1;
    if (!Number.isInteger(walkers) || walkers < 1) {
      throw new Error(`RandomWalk: walkers must be a positive integer, got ${walkers}`);
    }
    if (dimensions !== 1 && dimensions !== 2 && dimensions !== 3) {
      throw new Error(`RandomWalk: dimensions must be 1, 2 or 3, got ${dimensions}`);
    }
    const diffusion = config.diffusion ?? 1;
    if (!(diffusion >= 0) || !Number.isFinite(diffusion)) {
      throw new Error(`RandomWalk: diffusion must be non-negative and finite, got ${diffusion}`);
    }
    const stepLength = config.stepLength ?? 1;
    if (!(stepLength > 0) || !Number.isFinite(stepLength)) {
      throw new Error(`RandomWalk: stepLength must be a positive finite number, got ${stepLength}`);
    }
    this.walkers = walkers;
    this.dimensions = dimensions;
    this.mode = config.mode ?? 'gaussian';
    this.diffusion = diffusion;
    this.stepLength = stepLength;
    this.rng = config.rng;
    this.drift = new Float64Array(dimensions);
    if (Array.isArray(config.drift)) {
      for (let a = 0; a < dimensions; a++) this.drift[a] = config.drift[a] ?? 0;
    } else if (typeof config.drift === 'number') {
      this.drift.fill(config.drift);
    }
    this.positions = new Float64Array(walkers * dimensions);
    this.diagnostics = {
      steps: 0,
      time: 0,
      meanSquareDisplacement: 0,
      meanDisplacement: new Array(dimensions).fill(0),
      diffusionEstimate: NaN,
    };
  }

  /** Position of walker `w` along axis `a`. */
  position(w: number, a: number): number {
    return this.positions[w * this.dimensions + a];
  }

  /** Copy of the full position buffer, laid out `[w0a0, w0a1, …, w1a0, …]`. */
  allPositions(): Float64Array {
    return this.positions.slice();
  }

  /**
   * Advance every walker by `dt`. Only a non-finite `dt` throws; `dt === 0` is a
   * no-op. In lattice mode `dt` advances the clock but the hop is one unit
   * regardless of its size — that mode's step *is* the hop.
   */
  step(dt: number): RandomWalkDiagnostics {
    if (!Number.isFinite(dt)) throw new Error(`RandomWalk.step: dt must be finite, got ${dt}`);
    if (dt < 0) throw new Error(`RandomWalk.step: dt must be non-negative, got ${dt}`);
    if (dt === 0) return this.refresh();
    const d = this.dimensions;
    if (this.mode === 'gaussian') {
      const sigma = Math.sqrt(2 * this.diffusion * dt);
      for (let w = 0; w < this.walkers; w++) {
        for (let a = 0; a < d; a++) {
          this.positions[w * d + a] += this.drift[a] * dt + sigma * this.rng.normal();
        }
      }
    } else {
      for (let w = 0; w < this.walkers; w++) {
        const axis = this.rng.int(d);
        this.positions[w * d + axis] += this.rng.bool() ? this.stepLength : -this.stepLength;
        // Drift is deterministic advection in both modes, so it applies on every
        // axis regardless of which one the hop landed on.
        for (let a = 0; a < d; a++) this.positions[w * d + a] += this.drift[a] * dt;
      }
    }
    this.diagnostics.time += dt;
    this.diagnostics.steps += 1;
    return this.refresh();
  }

  private refresh(): RandomWalkDiagnostics {
    const d = this.dimensions;
    const mean = this.diagnostics.meanDisplacement;
    for (let a = 0; a < d; a++) mean[a] = 0;
    let msd = 0;
    for (let w = 0; w < this.walkers; w++) {
      for (let a = 0; a < d; a++) {
        const x = this.positions[w * d + a];
        mean[a] += x;
        msd += x * x;
      }
    }
    for (let a = 0; a < d; a++) mean[a] /= this.walkers;
    this.diagnostics.meanSquareDisplacement = msd / this.walkers;
    const t = this.diagnostics.time;
    this.diagnostics.diffusionEstimate = t > 0 ? this.diagnostics.meanSquareDisplacement / (2 * d * t) : NaN;
    return this.diagnostics;
  }

  save(): RandomWalkSnapshot {
    return {
      rng: this.rng.save(),
      positions: Array.from(this.positions),
      steps: this.diagnostics.steps,
      time: this.diagnostics.time,
    };
  }

  restore(snap: RandomWalkSnapshot): void {
    this.rng.restore(snap.rng);
    this.positions = Float64Array.from(snap.positions);
    this.diagnostics.steps = snap.steps;
    this.diagnostics.time = snap.time;
    this.refresh();
  }
}

export function makeRandomWalk(config: RandomWalkConfig): RandomWalk {
  return new RandomWalk(config);
}

// ---------------------------------------------------------------------------
// Monte Carlo estimation — error falls as 1/√N
// ---------------------------------------------------------------------------

export interface MonteCarloResult {
  /** The estimate. */
  value: number;
  /** Standard error of the estimate — the `1/√N` uncertainty. */
  stdError: number;
  /** Number of samples drawn. */
  samples: number;
}

/**
 * Estimate `∫ₐᵇ f dx` by uniform sampling: `(b−a)·⟨f⟩`. The standard error is
 * the sample-standard-deviation form `(b−a)·s/√N`, which is the honest way to
 * report a Monte Carlo integral — it shrinks as `1/√N` and is checkable.
 */
export function monteCarloIntegrate(
  f: (x: number) => number,
  a: number,
  b: number,
  rng: RNG,
  samples: number,
): MonteCarloResult {
  if (!Number.isInteger(samples) || samples < 1) {
    throw new Error(`monteCarloIntegrate: samples must be a positive integer, got ${samples}`);
  }
  const width = b - a;
  let mean = 0;
  let m2 = 0; // Welford accumulator for a stable variance
  for (let i = 0; i < samples; i++) {
    const x = a + width * rng.uniform();
    const y = f(x);
    const delta = y - mean;
    mean += delta / (i + 1);
    m2 += delta * (y - mean);
  }
  const variance = samples > 1 ? m2 / (samples - 1) : 0;
  return {
    value: width * mean,
    stdError: Math.abs(width) * Math.sqrt(variance / samples),
    samples,
  };
}

/**
 * Estimate a multidimensional integral over the box `[lows, highs]` by uniform
 * sampling. `f` receives a reused scratch vector — do not retain it.
 */
export function monteCarloIntegrateND(
  f: (x: Float64Array) => number,
  lows: readonly number[],
  highs: readonly number[],
  rng: RNG,
  samples: number,
): MonteCarloResult {
  if (lows.length !== highs.length || lows.length === 0) {
    throw new Error('monteCarloIntegrateND: lows and highs must be non-empty and equal length');
  }
  if (!Number.isInteger(samples) || samples < 1) {
    throw new Error(`monteCarloIntegrateND: samples must be a positive integer, got ${samples}`);
  }
  const d = lows.length;
  let volume = 1;
  for (let a = 0; a < d; a++) volume *= highs[a] - lows[a];
  const x = new Float64Array(d);
  let mean = 0;
  let m2 = 0;
  for (let i = 0; i < samples; i++) {
    for (let a = 0; a < d; a++) x[a] = lows[a] + (highs[a] - lows[a]) * rng.uniform();
    const y = f(x);
    const delta = y - mean;
    mean += delta / (i + 1);
    m2 += delta * (y - mean);
  }
  const variance = samples > 1 ? m2 / (samples - 1) : 0;
  return {
    value: volume * mean,
    stdError: Math.abs(volume) * Math.sqrt(variance / samples),
    samples,
  };
}

/**
 * Estimate the mean of a sampler by averaging `samples` draws. The stderr is the
 * `1/√N` sampling error of the mean.
 */
export function monteCarloMean(
  sampler: (rng: RNG) => number,
  rng: RNG,
  samples: number,
): MonteCarloResult {
  if (!Number.isInteger(samples) || samples < 1) {
    throw new Error(`monteCarloMean: samples must be a positive integer, got ${samples}`);
  }
  let mean = 0;
  let m2 = 0;
  for (let i = 0; i < samples; i++) {
    const y = sampler(rng);
    const delta = y - mean;
    mean += delta / (i + 1);
    m2 += delta * (y - mean);
  }
  const variance = samples > 1 ? m2 / (samples - 1) : 0;
  return { value: mean, stdError: Math.sqrt(variance / samples), samples };
}

/**
 * Estimate π by the quarter-circle dart throw: the fraction of points in the
 * unit square that fall inside the unit circle is `π/4`. The textbook Monte
 * Carlo, and a clean `1/√N` convergence demonstrator.
 */
export function estimatePi(rng: RNG, samples: number): MonteCarloResult {
  if (!Number.isInteger(samples) || samples < 1) {
    throw new Error(`estimatePi: samples must be a positive integer, got ${samples}`);
  }
  let inside = 0;
  for (let i = 0; i < samples; i++) {
    const x = rng.uniform();
    const y = rng.uniform();
    if (x * x + y * y < 1) inside++;
  }
  const fraction = inside / samples;
  return {
    value: 4 * fraction,
    // stderr of 4·p̂ where p̂ ~ Binomial(N, π/4): 4·√(p(1−p)/N)
    stdError: 4 * Math.sqrt((fraction * (1 - fraction)) / samples),
    samples,
  };
}

// ---------------------------------------------------------------------------
// Binomial / Plinko — PhET "Plinko Probability"
// ---------------------------------------------------------------------------

/** `C(n, k)`, computed multiplicatively to avoid overflowing a factorial. */
export function binomialCoefficient(n: number, k: number): number {
  if (!Number.isInteger(n) || !Number.isInteger(k) || k < 0 || k > n) return 0;
  const kk = Math.min(k, n - k);
  let c = 1;
  for (let i = 0; i < kk; i++) c = (c * (n - i)) / (i + 1);
  return c;
}

/** Binomial probability mass `P(K = k) = C(n,k) pᵏ (1−p)^{n−k}`. */
export function binomialPMF(n: number, k: number, p: number): number {
  if (!Number.isInteger(n) || n < 0) return NaN;
  if (!(p >= 0 && p <= 1)) return NaN;
  if (k < 0 || k > n) return 0;
  return binomialCoefficient(n, k) * Math.pow(p, k) * Math.pow(1 - p, n - k);
}

/** Mean of `Binomial(n, p)`: `np`. */
export function binomialMean(n: number, p: number): number {
  return n * p;
}

/** Variance of `Binomial(n, p)`: `np(1−p)`. */
export function binomialVariance(n: number, p: number): number {
  return n * p * (1 - p);
}

/**
 * Drop one ball through a `rows`-row Plinko board and return its final bin —
 * the count of rightward bounces, distributed `Binomial(rows, p)`. Summed
 * Bernoulli rather than a single `binomial` call so {@link plinkoPath} can share
 * the exact same draws.
 */
export function plinkoBin(rows: number, p: number, rng: RNG): number {
  if (!Number.isInteger(rows) || rows < 0) {
    throw new Error(`plinkoBin: rows must be a non-negative integer, got ${rows}`);
  }
  if (!(p >= 0 && p <= 1)) throw new Error(`plinkoBin: p must lie in [0, 1], got ${p}`);
  let bin = 0;
  for (let r = 0; r < rows; r++) if (rng.uniform() < p) bin++;
  return bin;
}

/**
 * The per-peg left/right decisions of a single ball, as a `+1`/`−1` array of
 * length `rows`. Its sum of `+1`s is the bin; the running partial sums are the
 * pegs a renderer draws the ball bouncing across.
 */
export function plinkoPath(rows: number, p: number, rng: RNG): Int8Array {
  if (!Number.isInteger(rows) || rows < 0) {
    throw new Error(`plinkoPath: rows must be a non-negative integer, got ${rows}`);
  }
  if (!(p >= 0 && p <= 1)) throw new Error(`plinkoPath: p must lie in [0, 1], got ${p}`);
  const path = new Int8Array(rows);
  for (let r = 0; r < rows; r++) path[r] = rng.uniform() < p ? 1 : -1;
  return path;
}

export interface PlinkoDiagnostics {
  /** Total balls dropped since construction or the last `reset`. */
  balls: number;
  /** Empirical mean bin — converges to `rows·p`. */
  mean: number;
  /** Empirical bin variance — converges to `rows·p(1−p)`. */
  variance: number;
  /** Bin with the most balls so far. */
  mode: number;
}

export interface PlinkoSnapshot {
  rng: RNGState;
  bins: number[];
  balls: number;
}

/**
 * A Plinko board accumulating a histogram over many dropped balls. The bin
 * histogram converges to `Binomial(rows, p)`: mean `rows·p`, variance
 * `rows·p(1−p)`, and the Gaussian bell in the `p = ½` symmetric case.
 */
export class PlinkoBoard {
  readonly rows: number;
  readonly p: number;
  private readonly rng: RNG;
  private bins: Int32Array;
  private total: number;

  readonly diagnostics: PlinkoDiagnostics;

  constructor(config: { rows: number; p?: number; rng: RNG }) {
    const rows = config.rows;
    const p = config.p ?? 0.5;
    if (!Number.isInteger(rows) || rows < 1) {
      throw new Error(`PlinkoBoard: rows must be a positive integer, got ${rows}`);
    }
    if (!(p >= 0 && p <= 1)) throw new Error(`PlinkoBoard: p must lie in [0, 1], got ${p}`);
    if (!config.rng) throw new Error('PlinkoBoard: an RNG is required');
    this.rows = rows;
    this.p = p;
    this.rng = config.rng;
    this.bins = new Int32Array(rows + 1);
    this.total = 0;
    this.diagnostics = { balls: 0, mean: NaN, variance: NaN, mode: 0 };
  }

  /** Drop `count` balls (default 1) and refresh the histogram statistics. */
  drop(count = 1): PlinkoDiagnostics {
    if (!Number.isInteger(count) || count < 0) {
      throw new Error(`PlinkoBoard.drop: count must be a non-negative integer, got ${count}`);
    }
    for (let i = 0; i < count; i++) this.bins[plinkoBin(this.rows, this.p, this.rng)]++;
    this.total += count;
    return this.refresh();
  }

  /** The raw bin counts, index 0..rows. */
  counts(): Int32Array {
    return this.bins.slice();
  }

  /** Normalised bin frequencies. Empty (all zero) before the first drop. */
  probabilities(): Float64Array {
    const out = new Float64Array(this.bins.length);
    if (this.total === 0) return out;
    for (let i = 0; i < this.bins.length; i++) out[i] = this.bins[i] / this.total;
    return out;
  }

  /** The exact `Binomial(rows, p)` mass the histogram is converging to. */
  theoreticalProbabilities(): Float64Array {
    const out = new Float64Array(this.rows + 1);
    for (let k = 0; k <= this.rows; k++) out[k] = binomialPMF(this.rows, k, this.p);
    return out;
  }

  private refresh(): PlinkoDiagnostics {
    this.diagnostics.balls = this.total;
    if (this.total === 0) {
      this.diagnostics.mean = NaN;
      this.diagnostics.variance = NaN;
      this.diagnostics.mode = 0;
      return this.diagnostics;
    }
    let mean = 0;
    let modeBin = 0;
    let modeCount = -1;
    for (let k = 0; k <= this.rows; k++) {
      mean += k * this.bins[k];
      if (this.bins[k] > modeCount) {
        modeCount = this.bins[k];
        modeBin = k;
      }
    }
    mean /= this.total;
    let variance = 0;
    for (let k = 0; k <= this.rows; k++) variance += this.bins[k] * (k - mean) * (k - mean);
    variance /= this.total;
    this.diagnostics.mean = mean;
    this.diagnostics.variance = variance;
    this.diagnostics.mode = modeBin;
    return this.diagnostics;
  }

  reset(): void {
    this.bins.fill(0);
    this.total = 0;
    this.refresh();
  }

  save(): PlinkoSnapshot {
    return { rng: this.rng.save(), bins: Array.from(this.bins), balls: this.total };
  }

  restore(snap: PlinkoSnapshot): void {
    this.rng.restore(snap.rng);
    this.bins = Int32Array.from(snap.bins);
    this.total = snap.balls;
    this.refresh();
  }
}

export function makePlinkoBoard(config: { rows: number; p?: number; rng: RNG }): PlinkoBoard {
  return new PlinkoBoard(config);
}

// ---------------------------------------------------------------------------
// Metropolis / Ising — PhET capability spot-check (blueprint line 194)
// ---------------------------------------------------------------------------

/** 2D square-lattice Ising critical temperature (J = 1, zero field): `2/ln(1+√2) ≈ 2.269`. */
export const ISING_CRITICAL_TEMPERATURE = 2 / Math.log(1 + Math.SQRT2);

/**
 * The Metropolis accept test for a proposed move with energy change `deltaE` at
 * temperature `T`: always accept a downhill move, accept an uphill one with
 * probability `e^{−ΔE/T}`. Detailed balance in one line, and the primitive every
 * Metropolis sampler is built from.
 */
export function metropolisAccept(deltaE: number, temperature: number, rng: RNG): boolean {
  if (deltaE <= 0) return true;
  if (!(temperature > 0)) return false; // T = 0: no uphill moves
  return rng.uniform() < Math.exp(-deltaE / temperature);
}

/**
 * Exact energy per spin of the 1D Ising ring in the thermodynamic limit, zero
 * field: `⟨E⟩/N = −J·tanh(J/T)`. The control case — a 1D chain has no phase
 * transition, so this is what a `height === 1` lattice must reproduce.
 */
export function isingEnergyPerSpin1DExact(coupling: number, temperature: number): number {
  return -coupling * Math.tanh(coupling / temperature);
}

/**
 * Onsager's spontaneous magnetisation per spin for the 2D square lattice, zero
 * field: `(1 − sinh(2J/T)⁻⁴)^{1/8}` below `T_c`, and 0 at or above it.
 */
export function isingMagnetization2DExact(coupling: number, temperature: number): number {
  const tc = coupling * ISING_CRITICAL_TEMPERATURE;
  if (temperature >= tc) return 0;
  const s = Math.sinh((2 * coupling) / temperature);
  const inner = 1 - Math.pow(s, -4);
  return inner <= 0 ? 0 : Math.pow(inner, 1 / 8);
}

export type IsingInitial = 'up' | 'down' | 'random';

export interface IsingConfig {
  width: number;
  /** Height. `1` makes a genuine 1D ring (vertical neighbours suppressed). Default `width`. */
  height?: number;
  rng: RNG;
  /** Temperature in units of `J/k_B`. Default the 2D critical temperature. */
  temperature?: number;
  /** Exchange coupling J. Positive is ferromagnetic. Default 1. */
  coupling?: number;
  /** External field h. Default 0. */
  field?: number;
  /** Initial configuration. Default `'random'`. */
  initial?: IsingInitial;
  /** Periodic boundaries. Default true. */
  periodic?: boolean;
}

export interface IsingDiagnostics {
  sweeps: number;
  /** Flip attempts in the last `step`. */
  attempts: number;
  /** Accepted flips in the last `step`. */
  accepted: number;
  /** `accepted / attempts` for the last `step`. */
  acceptanceRatio: number;
  energyPerSpin: number;
  magnetizationPerSpin: number;
  temperature: number;
}

export interface IsingSnapshot {
  rng: RNGState;
  spins: number[];
  sweeps: number;
}

/**
 * A 2D (or, at `height === 1`, 1D) Ising model driven by single-spin Metropolis
 * updates. Spins are ±1 in an `Int8Array`; observables are energy and
 * magnetisation per spin. The 1D ring reproduces `−J·tanh(J/T)` exactly in the
 * mean, and the 2D lattice shows the Onsager transition near
 * {@link ISING_CRITICAL_TEMPERATURE}.
 */
export class IsingModel {
  readonly width: number;
  readonly height: number;
  readonly size: number;
  readonly coupling: number;
  readonly field: number;
  readonly periodic: boolean;
  temperature: number;
  private readonly rng: RNG;
  private spins: Int8Array;
  /** 1D when there is no second row to couple to. */
  private readonly oneDimensional: boolean;

  readonly diagnostics: IsingDiagnostics;

  constructor(config: IsingConfig) {
    const width = config.width;
    const height = config.height ?? width;
    if (!Number.isInteger(width) || width < 1) {
      throw new Error(`IsingModel: width must be a positive integer, got ${width}`);
    }
    if (!Number.isInteger(height) || height < 1) {
      throw new Error(`IsingModel: height must be a positive integer, got ${height}`);
    }
    if (!config.rng) throw new Error('IsingModel: an RNG is required');
    const temperature = config.temperature ?? ISING_CRITICAL_TEMPERATURE;
    if (!(temperature >= 0) || !Number.isFinite(temperature)) {
      throw new Error(`IsingModel: temperature must be non-negative and finite, got ${temperature}`);
    }
    this.width = width;
    this.height = height;
    this.size = width * height;
    this.coupling = config.coupling ?? 1;
    this.field = config.field ?? 0;
    this.periodic = config.periodic ?? true;
    this.temperature = temperature;
    this.rng = config.rng;
    this.oneDimensional = height === 1;
    this.spins = new Int8Array(this.size);
    const initial = config.initial ?? 'random';
    for (let i = 0; i < this.size; i++) {
      if (initial === 'up') this.spins[i] = 1;
      else if (initial === 'down') this.spins[i] = -1;
      else this.spins[i] = this.rng.bool() ? 1 : -1;
    }
    this.diagnostics = {
      sweeps: 0,
      attempts: 0,
      accepted: 0,
      acceptanceRatio: NaN,
      energyPerSpin: 0,
      magnetizationPerSpin: 0,
      temperature,
    };
    this.refresh(0, 0);
  }

  /** Sum of the (2 or 4) nearest-neighbour spins of site `(x, y)`. */
  private neighbourSum(x: number, y: number): number {
    const w = this.width;
    const h = this.height;
    const s = this.spins;
    let sum = 0;
    // horizontal neighbours
    if (this.periodic) {
      sum += s[y * w + ((x + 1) % w)];
      sum += s[y * w + ((x - 1 + w) % w)];
    } else {
      if (x + 1 < w) sum += s[y * w + x + 1];
      if (x - 1 >= 0) sum += s[y * w + x - 1];
    }
    if (!this.oneDimensional) {
      if (this.periodic) {
        sum += s[((y + 1) % h) * w + x];
        sum += s[((y - 1 + h) % h) * w + x];
      } else {
        if (y + 1 < h) sum += s[(y + 1) * w + x];
        if (y - 1 >= 0) sum += s[(y - 1) * w + x];
      }
    }
    return sum;
  }

  /** Spin at `(x, y)`, ±1. */
  spin(x: number, y: number): number {
    return this.spins[y * this.width + x];
  }

  /** Read-only view of the spin lattice. */
  lattice(): Int8Array {
    return this.spins.slice();
  }

  /** Total energy `−J Σ_⟨ij⟩ sᵢsⱼ − h Σ sᵢ`, each bond counted once. */
  energy(): number {
    const w = this.width;
    const h = this.height;
    const s = this.spins;
    let bonds = 0;
    let mag = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const si = s[y * w + x];
        mag += si;
        // count each bond once: only the +x and +y neighbours
        if (this.periodic || x + 1 < w) bonds += si * s[y * w + ((x + 1) % w)];
        if (!this.oneDimensional && (this.periodic || y + 1 < h)) {
          bonds += si * s[((y + 1) % h) * w + x];
        }
      }
    }
    return -this.coupling * bonds - this.field * mag;
  }

  /** Energy per spin. */
  energyPerSpin(): number {
    return this.energy() / this.size;
  }

  /** Net magnetisation `Σ sᵢ`. */
  magnetization(): number {
    let m = 0;
    for (let i = 0; i < this.size; i++) m += this.spins[i];
    return m;
  }

  /** Magnetisation per spin, in `[−1, 1]`. */
  magnetizationPerSpin(): number {
    return this.magnetization() / this.size;
  }

  /**
   * Run `sweeps` Monte Carlo sweeps, each `size` single-spin flip attempts at
   * randomly chosen sites. Only a non-integer or negative `sweeps` throws;
   * `sweeps === 0` refreshes observables without touching the lattice.
   */
  step(sweeps = 1): IsingDiagnostics {
    if (!Number.isInteger(sweeps) || sweeps < 0) {
      throw new Error(`IsingModel.step: sweeps must be a non-negative integer, got ${sweeps}`);
    }
    let attempts = 0;
    let accepted = 0;
    const w = this.width;
    const T = this.temperature;
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let n = 0; n < this.size; n++) {
        const site = this.rng.int(this.size);
        const x = site % w;
        const y = (site - x) / w;
        const si = this.spins[site];
        // Flipping s: ΔE = 2·s·(J·Σneighbours + h)
        const deltaE = 2 * si * (this.coupling * this.neighbourSum(x, y) + this.field);
        attempts++;
        if (deltaE <= 0 || (T > 0 && this.rng.uniform() < Math.exp(-deltaE / T))) {
          this.spins[site] = (-si) as -1 | 1;
          accepted++;
        }
      }
    }
    if (sweeps > 0) this.diagnostics.sweeps += sweeps;
    this.refresh(attempts, accepted);
    return this.diagnostics;
  }

  private refresh(attempts: number, accepted: number): void {
    this.diagnostics.attempts = attempts;
    this.diagnostics.accepted = accepted;
    this.diagnostics.acceptanceRatio = attempts > 0 ? accepted / attempts : NaN;
    this.diagnostics.energyPerSpin = this.energyPerSpin();
    this.diagnostics.magnetizationPerSpin = this.magnetizationPerSpin();
    this.diagnostics.temperature = this.temperature;
  }

  save(): IsingSnapshot {
    return { rng: this.rng.save(), spins: Array.from(this.spins), sweeps: this.diagnostics.sweeps };
  }

  restore(snap: IsingSnapshot): void {
    this.rng.restore(snap.rng);
    this.spins = Int8Array.from(snap.spins);
    this.diagnostics.sweeps = snap.sweeps;
    this.refresh(0, 0);
  }
}

export function makeIsingModel(config: IsingConfig): IsingModel {
  return new IsingModel(config);
}
