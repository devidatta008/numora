/**
 * Seeded RNG — determinism first, then distribution shape.
 *
 * The determinism tests matter more than the statistical ones: a generator with
 * a slightly wrong Gaussian is a small systematic error, while a generator that
 * cannot replay makes every other failure in the engine unreproducible.
 */

import { describe, it, expect } from 'vitest';
import { RNG, makeRNG, type RNGState } from '../rng';

/** Sample mean and variance, for the distribution assertions. */
function moments(draws: number[]): { mean: number; variance: number } {
  const n = draws.length;
  let mean = 0;
  for (const v of draws) mean += v;
  mean /= n;
  let acc = 0;
  for (const v of draws) acc += (v - mean) * (v - mean);
  return { mean, variance: acc / (n - 1) };
}

describe('RNG determinism', () => {
  it('replays bit-identically from the same seed', () => {
    const a = new RNG(12345);
    const b = new RNG(12345);
    for (let i = 0; i < 1000; i++) {
      expect(b.uniform()).toBe(a.uniform());
    }
  });

  it('produces decorrelated streams for adjacent seeds', () => {
    // Seeding four words with a raw counter leaves xoshiro in a low-entropy
    // region; SplitMix32 avalanching is what prevents seeds 1 and 2 from
    // agreeing on their first several draws.
    const a = new RNG(1);
    const b = new RNG(2);
    let agree = 0;
    for (let i = 0; i < 32; i++) {
      if (Math.abs(a.uniform() - b.uniform()) < 1e-3) agree++;
    }
    expect(agree).toBeLessThan(3);
  });

  it('restores mid-stream so the continuation matches', () => {
    const r = new RNG(7);
    for (let i = 0; i < 50; i++) r.uniform();
    const snapshot: RNGState = r.save();
    const expected = [r.uniform(), r.uniform(), r.uniform()];
    r.restore(snapshot);
    expect([r.uniform(), r.uniform(), r.uniform()]).toEqual(expected);
  });

  it('carries the spare Gaussian through save/restore', () => {
    // normal() caches the second value of each polar pair. A state that omitted
    // it would replay uniform() perfectly and normal() off by one draw.
    const r = new RNG(99);
    r.normal(); // leaves a spare cached
    const s = r.save();
    const expected = [r.normal(), r.normal(), r.normal()];
    r.restore(s);
    expect([r.normal(), r.normal(), r.normal()]).toEqual(expected);
  });

  it('round-trips its state through JSON', () => {
    const r = new RNG(2024);
    for (let i = 0; i < 10; i++) r.normal();
    const revived = new RNG(JSON.parse(JSON.stringify(r.save())) as RNGState);
    expect(revived.uniform()).toBe(new RNG(r.save()).uniform());
  });

  it('rejects a non-finite seed instead of substituting a default', () => {
    expect(() => new RNG(NaN)).toThrow('finite');
    expect(() => new RNG(Infinity)).toThrow('finite');
  });

  it('refuses to restore the all-zero absorbing state', () => {
    expect(() => new RNG({ s0: 0, s1: 0, s2: 0, s3: 0 })).toThrow('absorbing');
  });
});

describe('RNG.split', () => {
  it('does not depend on how many draws the parent has made', () => {
    const r = new RNG(42);
    const before = r.split(1).uniform();
    for (let i = 0; i < 5000; i++) r.uniform();
    const after = r.split(1).uniform();
    expect(after).toBe(before);
  });

  it('gives different streams for different stream ids', () => {
    const r = new RNG(42);
    expect(r.split(1).uniform()).not.toBe(r.split(2).uniform());
  });

  it('is reproducible from the parent seed alone', () => {
    expect(new RNG(5).split(3).uniform()).toBe(new RNG(5).split(3).uniform());
  });
});

describe('RNG distributions', () => {
  it('keeps uniform() inside [0, 1)', () => {
    const r = new RNG(1);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < 200_000; i++) {
      const u = r.uniform();
      if (u < min) min = u;
      if (u > max) max = u;
    }
    expect(min).toBeGreaterThanOrEqual(0);
    expect(max).toBeLessThan(1);
    // A generator stuck in a corner of its state space would fail this even
    // though every individual draw is in range.
    expect(min).toBeLessThan(0.001);
    expect(max).toBeGreaterThan(0.999);
  });

  it('gives standard normals with the right first two moments', () => {
    const N = 1_000_000;
    const r = new RNG(1234);
    const draws = new Array<number>(N);
    for (let i = 0; i < N; i++) draws[i] = r.normal();
    const { mean, variance } = moments(draws);
    expect(Math.abs(mean)).toBeLessThan(4 / Math.sqrt(N));
    expect(Math.abs(variance - 1)).toBeLessThan(0.01);
  });

  it('gives exponentials with mean 1/rate', () => {
    const r = new RNG(77);
    const N = 200_000;
    const draws = new Array<number>(N);
    for (let i = 0; i < N; i++) draws[i] = r.exponential(2.5);
    const { mean, variance } = moments(draws);
    expect(mean).toBeCloseTo(0.4, 2);
    // Var = 1/λ² = 0.16 for an exponential; a uniform in disguise would give 0.0133.
    expect(variance).toBeCloseTo(0.16, 2);
    expect(r.exponential(0)).toBeNaN();
    expect(r.exponential(-1)).toBeNaN();
  });

  it('draws integers without modulo bias', () => {
    const r = new RNG(31337);
    const counts = [0, 0, 0];
    const N = 300_000;
    for (let i = 0; i < N; i++) counts[r.int(3)]++;
    for (const c of counts) {
      expect(Math.abs(c - N / 3)).toBeLessThan(N / 3 * 0.02);
    }
  });

  it('rejects a non-positive int() bound as programmer error', () => {
    const r = new RNG(0);
    expect(() => r.int(0)).toThrow('positive integer');
    expect(() => r.int(-4)).toThrow('positive integer');
    expect(() => r.int(2.5)).toThrow('positive integer');
    expect(r.int(1)).toBe(0);
  });

  it('shuffles into a permutation, not a resampling', () => {
    const r = new RNG(8);
    const arr = Array.from({ length: 500 }, (_, i) => i);
    r.shuffle(arr);
    expect(arr.length).toBe(500);
    expect([...arr].sort((a, b) => a - b)).toEqual(Array.from({ length: 500 }, (_, i) => i));
    // And it actually moved things.
    let fixed = 0;
    for (let i = 0; i < arr.length; i++) if (arr[i] === i) fixed++;
    expect(fixed).toBeLessThan(20);
  });

  it('samples the unit sphere without clustering at the poles', () => {
    const r = new RNG(555);
    const out = new Float64Array(3);
    const N = 100_000;
    let zSum = 0;
    let zAbsSum = 0;
    let radiusMaxError = 0;
    for (let i = 0; i < N; i++) {
      r.onUnitSphere(out);
      radiusMaxError = Math.max(radiusMaxError, Math.abs(Math.hypot(out[0], out[1], out[2]) - 1));
      zSum += out[2];
      zAbsSum += Math.abs(out[2]);
    }
    expect(radiusMaxError).toBeLessThan(1e-12);
    expect(Math.abs(zSum / N)).toBeLessThan(0.01);
    // For a uniform sphere z is uniform on [-1,1], so E|z| = 1/2. Independent
    // theta/phi sampling would push this toward 0.64.
    expect(zAbsSum / N).toBeCloseTo(0.5, 2);
  });

  it('gives Poisson counts with mean = variance = lambda on both branches', () => {
    for (const lambda of [3, 12, 250]) {
      const r = new RNG(1000 + lambda);
      const N = 200_000;
      const draws = new Array<number>(N);
      for (let i = 0; i < N; i++) draws[i] = r.poisson(lambda);
      const { mean, variance } = moments(draws);
      expect(Math.abs(mean - lambda) / lambda).toBeLessThan(0.02);
      expect(Math.abs(variance - lambda) / lambda).toBeLessThan(0.05);
      expect(draws.every((k) => Number.isInteger(k) && k >= 0)).toBe(true);
    }
    expect(new RNG(0).poisson(0)).toBe(0);
    expect(new RNG(0).poisson(-1)).toBeNaN();
  });

  it('gives binomial counts with mean np and variance np(1-p)', () => {
    const r = new RNG(4242);
    const n = 20;
    const p = 0.35;
    const N = 200_000;
    const draws = new Array<number>(N);
    for (let i = 0; i < N; i++) draws[i] = r.binomial(n, p);
    const { mean, variance } = moments(draws);
    expect(mean).toBeCloseTo(n * p, 1);
    expect(variance).toBeCloseTo(n * p * (1 - p), 1);
    expect(draws.every((k) => k >= 0 && k <= n)).toBe(true);
    expect(r.binomial(-1, 0.5)).toBeNaN();
    expect(r.binomial(5, 1.5)).toBeNaN();
  });

  it('exposes the same generator through makeRNG', () => {
    expect(makeRNG(17).uniform()).toBe(new RNG(17).uniform());
  });
});
