/**
 * Numora — the engine's only random source.
 *
 * Layer L0: imports nothing, not even `units.ts`. Every stochastic solver takes
 * an `RNG` as an explicit constructor parameter; none builds its own and none
 * reads a global. `Math.random()` does not appear anywhere in the engine.
 *
 * Three decisions worth knowing before reading:
 *
 * **The state is four uint32 words and it is serializable.** `save()` returns a
 * plain object, `restore()` puts the generator back exactly where it was — spare
 * Gaussian included. That is what makes a failing test reproducible from its
 * seed alone, and what lets a scene rewind without re-running the whole history.
 * A generator whose state you cannot capture turns "the Ising lattice froze at
 * sweep 4000" into an unfalsifiable report.
 *
 * **`split(streamId)` is derived from the seed, not from the live state.** Two
 * solvers sharing one generator interleave their draws, so the sequence either
 * sees depends on how often the other one was called — the run stops being
 * reproducible the moment you reorder two `step()` calls. `split` hands each
 * consumer an independent stream from the same seed lineage, and because it
 * hashes the *seed* rather than the current words, `rng.split(1)` returns the
 * same stream whether you call it before or after a million draws.
 *
 * **`int()` rejection-samples; it does not take a modulo.** `next() % 6` biases
 * the low faces of a die by about one part in 10⁹ — invisible in a dice roll,
 * and a real, measurable shift in Metropolis acceptance once you have made 10⁸
 * of them. The rejection loop costs an occasional extra draw and removes the
 * bias exactly.
 *
 * Generator: xoshiro128** (Blackman & Vigna). 2³²·4 period, passes BigCrush,
 * four words of state, and every operation is a uint32 shift or `Math.imul` — no
 * BigInt, so it runs at full speed in a 60 fps loop.
 */

/**
 * The complete generator state. Plain data: JSON-round-trips, structured-clones,
 * and can be stored in a spec.
 *
 * `spare` carries the second value from the Gaussian pair. It has to be part of
 * the state — Marsaglia's polar method produces two normals per iteration and
 * caches one, so a `save()` that omitted it would replay `normal()` off by one
 * draw while replaying `uniform()` perfectly. `seedTag` is the split lineage.
 */
export interface RNGState {
  s0: number;
  s1: number;
  s2: number;
  s3: number;
  /** Cached second Gaussian from the polar method, or `null` if none is held. */
  spare?: number | null;
  /** Seed lineage for `split()`. Preserved across save/restore. */
  seedTag?: number;
}

/** uint32 rotate-left. */
function rotl(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}

/**
 * SplitMix32 — the recommended way to expand a single small seed into
 * xoshiro's four words.
 *
 * Seeding all four words with the same value, or with a small integer like 1,
 * leaves xoshiro in a low-entropy region it takes hundreds of draws to escape;
 * the first few "random" numbers are visibly not. SplitMix32 avalanches a
 * counter so seed 1 and seed 2 produce immediately-decorrelated streams.
 */
function splitmix32(x: number): number {
  x = (x + 0x9e3779b9) | 0;
  let z = x;
  z = Math.imul(z ^ (z >>> 16), 0x21f0aaad);
  z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
  return (z ^ (z >>> 15)) >>> 0;
}

/** `ln(n!)`, exact from a table below 21 and Stirling's series above it.
 *
 * Local rather than imported from `evaluator.ts`'s `lnGamma` because this module
 * is L0 and importing the expression core would invert the layering. It is used
 * only in Poisson's rejection branch, where 1e-10 accuracy is far more than the
 * acceptance test needs.
 */
function lnFactorial(n: number): number {
  if (n < 0) return NaN;
  if (n < LN_FACT_TABLE.length) return LN_FACT_TABLE[n];
  // Stirling with the first three Bernoulli correction terms.
  const x = n + 1;
  const inv = 1 / x;
  const inv2 = inv * inv;
  return (
    (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI) +
    inv * (1 / 12 - inv2 * (1 / 360 - inv2 / 1260))
  );
}

const LN_FACT_TABLE: number[] = (() => {
  const t = new Array<number>(21);
  let acc = 0;
  t[0] = 0;
  for (let n = 1; n <= 20; n++) {
    acc += Math.log(n);
    t[n] = acc;
  }
  return t;
})();

/** 2⁻³², so `next() * INV_2_32` lands in [0, 1). */
const INV_2_32 = 2.3283064365386963e-10;

export class RNG {
  private s0 = 0;
  private s1 = 0;
  private s2 = 0;
  private s3 = 0;
  private spare: number | null = null;
  private seedTag = 0;

  /**
   * @param seed A finite number (any magnitude; it is hashed) or a previously
   *   saved `RNGState`. A non-finite seed is programmer error and throws —
   *   silently substituting a default would make an accidental `NaN` seed look
   *   like a working simulation that cannot be reproduced.
   */
  constructor(seed: number | RNGState = 0) {
    if (typeof seed === 'number') {
      if (!Number.isFinite(seed)) {
        throw new Error(`RNG: seed must be finite, got ${seed}`);
      }
      this.seedFrom(seed);
    } else {
      this.restore(seed);
    }
  }

  private seedFrom(seed: number): void {
    // `| 0` first so fractional and out-of-range seeds still hash deterministically.
    const tag = Math.imul(seed | 0, 1) | 0;
    this.seedTag = tag;
    let x = tag;
    this.s0 = x = splitmix32(x);
    this.s1 = x = splitmix32(x);
    this.s2 = x = splitmix32(x);
    this.s3 = splitmix32(x);
    // Probability ~2⁻¹²⁸, but an all-zero state is an absorbing fixed point:
    // xoshiro would return 0 forever. Cheap to exclude, impossible to debug.
    if ((this.s0 | this.s1 | this.s2 | this.s3) === 0) this.s0 = 0x9e3779b9;
    this.spare = null;
  }

  /** Raw uint32 draw. The core recurrence; everything else is built on it. */
  private next(): number {
    const result = Math.imul(rotl(Math.imul(this.s1, 5) >>> 0, 7), 9) >>> 0;
    const t = (this.s1 << 9) >>> 0;
    this.s2 ^= this.s0;
    this.s3 ^= this.s1;
    this.s1 ^= this.s2;
    this.s0 ^= this.s3;
    this.s2 = (this.s2 ^ t) >>> 0;
    this.s3 = rotl(this.s3, 11);
    this.s0 >>>= 0;
    this.s1 >>>= 0;
    return result;
  }

  /** Uniform on [0, 1). 32-bit resolution. */
  uniform(): number {
    return this.next() * INV_2_32;
  }

  /** Uniform on [min, max). */
  range(min: number, max: number): number {
    return min + (max - min) * this.uniform();
  }

  /**
   * Standard normal, Marsaglia polar method.
   *
   * Produces two independent normals per accepted pair and caches the second,
   * so the amortised cost is roughly one `sqrt` and one `log` per two draws.
   * Box–Muller would need a `sin` and a `cos` per pair instead.
   */
  normal(): number {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = 2 * this.uniform() - 1;
      v = 2 * this.uniform() - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    this.spare = v * mul;
    return u * mul;
  }

  /** Normal with the given mean and standard deviation. */
  normalWith(mean: number, stdDev: number): number {
    return mean + stdDev * this.normal();
  }

  /**
   * Exponential with the given rate λ, mean `1/λ`. The waiting time between
   * Poisson events — radioactive decay, collision-free flight, queue arrivals.
   */
  exponential(rate: number): number {
    if (!(rate > 0)) return NaN;
    // `1 - uniform()` moves the draw to (0, 1], so log(0) = -Infinity is
    // unreachable. uniform() can legitimately return exactly 0.
    return -Math.log(1 - this.uniform()) / rate;
  }

  /**
   * Uniform integer on [0, maxExclusive).
   *
   * Rejection-sampled: draws are discarded above the largest multiple of
   * `maxExclusive` that fits in 32 bits, so every outcome is exactly equally
   * likely. `next() % max` would over-represent the first `2³² mod max` values.
   */
  int(maxExclusive: number): number {
    if (!Number.isInteger(maxExclusive) || maxExclusive <= 0) {
      throw new Error(`RNG.int: maxExclusive must be a positive integer, got ${maxExclusive}`);
    }
    if (maxExclusive === 1) return 0;
    const limit = 4294967296 - (4294967296 % maxExclusive);
    let r = this.next();
    while (r >= limit) r = this.next();
    return r % maxExclusive;
  }

  /** Uniform integer on [min, max] inclusive. */
  intRange(min: number, max: number): number {
    return min + this.int(max - min + 1);
  }

  /** `true` with probability `p`. */
  bool(p = 0.5): boolean {
    return this.uniform() < p;
  }

  /** Uniformly chosen element, or `undefined` for an empty array. */
  pick<T>(arr: readonly T[]): T | undefined {
    return arr.length === 0 ? undefined : arr[this.int(arr.length)];
  }

  /** Fisher–Yates, in place. Unbiased because it uses `int`, not `floor(uniform*n)`. */
  shuffle<T>(arr: T[]): void {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  }

  /** Uniform point on the unit circle, written into `out` as `[x, y]`. */
  onUnitCircle(out: number[] | Float64Array = new Float64Array(2)): typeof out {
    const a = 2 * Math.PI * this.uniform();
    out[0] = Math.cos(a);
    out[1] = Math.sin(a);
    return out;
  }

  /**
   * Uniform point on the unit sphere, written into `out` as `[x, y, z]`.
   *
   * Marsaglia's method. Sampling `theta` and `phi` independently and uniformly
   * would cluster points at the poles — the classic sphere-sampling bug, and one
   * that looks fine until you render the distribution.
   */
  onUnitSphere(out: number[] | Float64Array = new Float64Array(3)): typeof out {
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = 2 * this.uniform() - 1;
      v = 2 * this.uniform() - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const f = 2 * Math.sqrt(1 - s);
    out[0] = u * f;
    out[1] = v * f;
    out[2] = 1 - 2 * s;
    return out;
  }

  /**
   * Poisson count with mean λ — the number of decays in one interval, photons
   * in one bin, hits in one cell.
   *
   * Knuth's product method below λ = 30 (exact, O(λ) draws) and Hörmann's
   * transformed rejection above it (O(1) draws, so a λ of 10⁶ costs the same as
   * a λ of 40).
   */
  poisson(lambda: number): number {
    if (!(lambda >= 0) || !Number.isFinite(lambda)) return NaN;
    if (lambda === 0) return 0;
    if (lambda < 30) {
      const limit = Math.exp(-lambda);
      let k = 0;
      let p = 1;
      // Guard the loop: at λ<30 the expected count is λ, but a pathological
      // stream should not hang a render thread.
      while (p > limit && k < 1000) {
        p *= this.uniform();
        k++;
      }
      return k - 1;
    }
    // Hörmann (1993), "The transformed rejection method for generating Poisson
    // random variables".
    const b = 0.931 + 2.53 * Math.sqrt(lambda);
    const a = -0.059 + 0.02483 * b;
    const invAlpha = 1.1239 + 1.1328 / (b - 3.4);
    const vr = 0.9277 - 3.6224 / (b - 2);
    const lnLambda = Math.log(lambda);
    for (;;) {
      const u = this.uniform() - 0.5;
      const v = this.uniform();
      const us = 0.5 - Math.abs(u);
      const k = Math.floor(((2 * a) / us + b) * u + lambda + 0.43);
      if (us >= 0.07 && v <= vr) return k;
      if (k < 0 || (us < 0.013 && v > us)) continue;
      if (
        Math.log(v * invAlpha / (a / (us * us) + b)) <=
        k * lnLambda - lambda - lnFactorial(k)
      ) {
        return k;
      }
    }
  }

  /**
   * Binomial count: successes in `n` independent trials of probability `p`.
   *
   * Summed Bernoulli trials, O(n). Deliberately not a rejection scheme: the
   * consumers are Plinko (n = rows, 10–30) and small ensembles, where the direct
   * sum is both faster and exactly right. Costs one draw per trial, so a caller
   * with n in the millions should reach for `normalWith(n*p, sqrt(n*p*(1-p)))`
   * and accept the approximation knowingly.
   */
  binomial(n: number, p: number): number {
    if (!Number.isInteger(n) || n < 0) return NaN;
    if (!(p >= 0 && p <= 1)) return NaN;
    let k = 0;
    for (let i = 0; i < n; i++) if (this.uniform() < p) k++;
    return k;
  }

  /** Deep copy of the full state, spare Gaussian and seed lineage included. */
  save(): RNGState {
    return {
      s0: this.s0,
      s1: this.s1,
      s2: this.s2,
      s3: this.s3,
      spare: this.spare,
      seedTag: this.seedTag,
    };
  }

  /** Put the generator back exactly where a `save()` left it. */
  restore(s: RNGState): void {
    this.s0 = s.s0 >>> 0;
    this.s1 = s.s1 >>> 0;
    this.s2 = s.s2 >>> 0;
    this.s3 = s.s3 >>> 0;
    if ((this.s0 | this.s1 | this.s2 | this.s3) === 0) {
      throw new Error('RNG.restore: all-zero state is an absorbing fixed point');
    }
    this.spare = s.spare ?? null;
    this.seedTag = s.seedTag ?? 0;
  }

  /**
   * An independent stream from the same seed lineage.
   *
   * Derived by hashing `seedTag` with `streamId`, so it does not depend on how
   * many draws this generator has already made — `rng.split(3)` is the same
   * stream at the start of a run and 10⁶ draws in. Give each solver its own
   * split rather than passing one `RNG` to two of them.
   */
  split(streamId: number): RNG {
    const mixed = splitmix32(Math.imul(this.seedTag ^ (streamId | 0), 0x2545f491) | 0);
    const child = new RNG(mixed | 0);
    return child;
  }

  /** The seed lineage this generator and its splits descend from. */
  get lineage(): number {
    return this.seedTag;
  }
}

/** Convenience for call sites that want a generator without importing the class. */
export function makeRNG(seed: number | RNGState = 0): RNG {
  return new RNG(seed);
}
