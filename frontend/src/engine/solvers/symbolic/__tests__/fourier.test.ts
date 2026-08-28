/**
 * Fourier analysis, synthesis and Fraunhofer diffraction.
 *
 * Two assertions carry the weight here. `dft` vs `fft` checks the fast transform
 * against a direct evaluation of the defining sum, which is the only way to catch
 * a flipped twiddle sign — a transform verified against its own inverse agrees
 * with itself about the wrong convention. And the diffraction tests hold the DFT
 * of an aperture against `sinc²` and `mλ/d`, which is what pins the
 * frequency-axis scaling: get it wrong and the pattern has the right shape at the
 * wrong fringe spacing.
 */

import { describe, it, expect } from 'vitest';
import {
  dft,
  dftReal,
  window,
  applyWindow,
  spectrum,
  dominantFrequency,
  meanSquare,
  analyzeSeries,
  seriesFromFunction,
  synthesizeSeries,
  synthesizeSeriesOverRange,
  harmonicAmplitudes,
  squareWaveSeries,
  sawtoothSeries,
  triangleSeries,
  pulseTrainSeries,
  fraunhoferPattern,
  multiSlitAperture,
  singleSlitIntensity,
  doubleSlitIntensity,
  fft,
  ifft,
  fftReal,
} from '../fourier';

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

describe('dft as the reference transform', () => {
  it('agrees with fft at a power-of-two length', () => {
    const n = 64;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      re[i] = Math.sin(0.3 * i) + 0.5 * Math.cos(1.7 * i);
      im[i] = Math.cos(0.11 * i);
    }
    const ref = dft(re, im);
    fft(re, im);
    expect(maxDiff(re, ref.re)).toBeLessThan(1e-11);
    expect(maxDiff(im, ref.im)).toBeLessThan(1e-11);
  });

  it('agrees with fft at a non-power-of-two length (Bluestein path)', () => {
    const n = 48;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) re[i] = i % 7;
    const ref = dft(re, im);
    fft(re, im);
    expect(maxDiff(re, ref.re)).toBeLessThan(1e-10);
    expect(maxDiff(im, ref.im)).toBeLessThan(1e-10);
  });

  it('uses the negative forward sign, so bin 1 of a cosine has zero phase', () => {
    // x[j] = cos(2πj/n) → X[1] = n/2 with no imaginary part under e^{-2πi jk/n}.
    const n = 16;
    const re = new Float64Array(n);
    for (let j = 0; j < n; j++) re[j] = Math.cos((2 * Math.PI * j) / n);
    const X = dftReal(re);
    expect(X.re[1]).toBeCloseTo(n / 2, 9);
    expect(X.im[1]).toBeCloseTo(0, 9);
    // And a sine sits on the negative imaginary axis, which is what fixes the sign.
    const s = new Float64Array(n);
    for (let j = 0; j < n; j++) s[j] = Math.sin((2 * Math.PI * j) / n);
    const S = dftReal(s);
    expect(S.im[1]).toBeCloseTo(-n / 2, 9);
  });

  it('round-trips through its own inverse', () => {
    const n = 20;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      re[i] = Math.sin(i);
      im[i] = Math.cos(2 * i);
    }
    const fwd = dft(re, im);
    const back = dft(fwd.re, fwd.im, true);
    expect(maxDiff(back.re, re)).toBeLessThan(1e-12);
    expect(maxDiff(back.im, im)).toBeLessThan(1e-12);
  });

  it('re-exports fft/ifft so a caller needs one import', () => {
    const a = fftReal([1, 2, 3, 4]);
    ifft(a.re, a.im);
    expect(maxDiff(a.re, [1, 2, 3, 4])).toBeLessThan(1e-12);
  });
});

describe('windows', () => {
  it('tapers to zero at both ends for hann and blackman', () => {
    for (const name of ['hann', 'blackman'] as const) {
      const w = window(name, 64);
      expect(w[0]).toBeCloseTo(0, 9);
      expect(w[63]).toBeCloseTo(0, 9);
      expect(w[32]).toBeGreaterThan(0.9);
    }
  });

  it('leaves a rectangular window flat', () => {
    const w = window('rectangular', 8);
    expect([...w]).toEqual([1, 1, 1, 1, 1, 1, 1, 1]);
  });

  it('multiplies element-wise', () => {
    expect([...applyWindow([1, 2, 3], [2, 0.5, 0])]).toEqual([2, 1, 0]);
  });

  it('handles the degenerate lengths', () => {
    expect(window('hann', 0).length).toBe(0);
    expect([...window('hann', 1)]).toEqual([1]);
  });
});

describe('spectrum', () => {
  it('reads the amplitude of a bin-centred cosine directly off the chart', () => {
    const fs = 256;
    const n = 256;
    const f0 = 8;
    const A = 3.5;
    const sig = new Float64Array(n);
    for (let i = 0; i < n; i++) sig[i] = A * Math.cos((2 * Math.PI * f0 * i) / fs);
    const s = spectrum(sig, fs);
    expect(s.resolution).toBeCloseTo(1, 12);
    expect(s.freq[f0]).toBeCloseTo(f0, 12);
    expect(s.magnitude[f0]).toBeCloseTo(A, 6);
    // Everything else is numerically zero.
    let leak = 0;
    for (let k = 0; k < s.magnitude.length; k++) if (k !== f0) leak = Math.max(leak, s.magnitude[k]);
    expect(leak).toBeLessThan(1e-10);
  });

  it('reports the same amplitude through a Hann window', () => {
    // Coherent-gain normalisation is what makes the reported amplitude
    // window-independent; without it a Hann spectrum reads half as tall.
    const fs = 512;
    const n = 512;
    const sig = new Float64Array(n);
    for (let i = 0; i < n; i++) sig[i] = 2 * Math.cos((2 * Math.PI * 16 * i) / fs);
    expect(spectrum(sig, fs, 'hann').magnitude[16]).toBeCloseTo(2, 1);
  });

  it('keeps DC unscaled', () => {
    const sig = new Float64Array(32);
    sig.fill(4);
    const s = spectrum(sig, 32);
    expect(s.magnitude[0]).toBeCloseTo(4, 9);
  });

  it('satisfies Parseval against the time-domain mean square', () => {
    const fs = 128;
    const n = 128;
    const sig = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / fs;
      sig[i] = 1 + 2 * Math.cos(2 * Math.PI * 5 * t) + 0.5 * Math.sin(2 * Math.PI * 20 * t);
    }
    const s = spectrum(sig, fs);
    // ⟨x²⟩ = a₀² + Σ Aₖ²/2 over the one-sided bins.
    let acc = s.magnitude[0] * s.magnitude[0];
    for (let k = 1; k < s.magnitude.length - 1; k++) acc += s.power[k] / 2;
    const last = s.magnitude.length - 1;
    acc += n % 2 === 0 ? s.power[last] : s.power[last] / 2;
    expect(acc).toBeCloseTo(meanSquare(sig), 9);
  });

  it('refines an off-bin peak by parabolic interpolation', () => {
    const fs = 1000;
    const n = 1024;
    const f0 = 60.4; // deliberately between bins
    const sig = new Float64Array(n);
    for (let i = 0; i < n; i++) sig[i] = Math.cos((2 * Math.PI * f0 * i) / fs);
    const s = spectrum(sig, fs, 'hann');
    // Bin width is ~0.977 Hz, so the nearest bin alone could be off by 0.49.
    expect(Math.abs(dominantFrequency(s) - f0)).toBeLessThan(0.15);
  });

  it('handles an empty signal without throwing', () => {
    const s = spectrum(new Float64Array(0), 1);
    expect(s.magnitude.length).toBe(0);
    expect(s.resolution).toBeNaN();
    expect(meanSquare(new Float64Array(0))).toBeNaN();
  });
});

describe('Fourier series', () => {
  it('recovers the coefficients of a known finite sum', () => {
    // f(t) = 3 + 2cos(2πt) − 5sin(4πt), period 1.
    const c = seriesFromFunction((t) => 3 + 2 * Math.cos(2 * Math.PI * t) - 5 * Math.sin(4 * Math.PI * t), 1, 4);
    expect(c.a0).toBeCloseTo(3, 9);
    expect(c.a[0]).toBeCloseTo(2, 9);
    expect(c.b[0]).toBeCloseTo(0, 9);
    expect(c.a[1]).toBeCloseTo(0, 9);
    expect(c.b[1]).toBeCloseTo(-5, 9);
    expect(c.a[2]).toBeCloseTo(0, 9);
    expect(c.b[2]).toBeCloseTo(0, 9);
    const amps = harmonicAmplitudes(c);
    expect(amps[0]).toBeCloseTo(2, 9);
    expect(amps[1]).toBeCloseTo(5, 9);
  });

  it('treats a0 as the plain mean, not twice it', () => {
    const samples = new Float64Array(64);
    samples.fill(7);
    expect(analyzeSeries(samples, 1, 3).a0).toBeCloseTo(7, 12);
  });

  it('round-trips analysis through synthesis', () => {
    const f = (t: number) => 1 + Math.cos(2 * Math.PI * t) + 0.3 * Math.sin(6 * Math.PI * t);
    const c = seriesFromFunction(f, 1, 8);
    for (const t of [0, 0.13, 0.37, 0.62, 0.99]) {
      expect(synthesizeSeries(c, t)).toBeCloseTo(f(t), 9);
    }
  });

  it('reproduces the square wave plateau and its Gibbs overshoot', () => {
    const c = squareWaveSeries(51, 1, 1);
    // Mid-plateau the partial sum converges to ±1 as 1/N.
    expect(synthesizeSeries(c, 0.25)).toBeCloseTo(1, 1);
    expect(synthesizeSeries(c, 0.75)).toBeCloseTo(-1, 1);
    expect(synthesizeSeries(c, 0)).toBeCloseTo(0, 9);
    // Near the jump it overshoots by ~9% and no more.
    const { y } = synthesizeSeriesOverRange(c, 0, 0.05, 400);
    const peak = Math.max(...y);
    expect(peak).toBeGreaterThan(1.05);
    expect(peak).toBeLessThan(1.2);
  });

  it('gives the square wave only odd harmonics', () => {
    const c = squareWaveSeries(6, 1, 1);
    expect(c.b[0]).toBeCloseTo(4 / Math.PI, 12);
    expect(c.b[1]).toBe(0);
    expect(c.b[2]).toBeCloseTo(4 / (3 * Math.PI), 12);
    expect(c.b[3]).toBe(0);
  });

  it('falls off as 1/k² for a triangle and 1/k for a sawtooth', () => {
    const tri = harmonicAmplitudes(triangleSeries(9, 1, 1));
    const saw = harmonicAmplitudes(sawtoothSeries(9, 1, 1));
    expect(tri[2] / tri[0]).toBeCloseTo(1 / 9, 6); // 3rd harmonic of a triangle
    expect(saw[2] / saw[0]).toBeCloseTo(1 / 3, 6); // 3rd harmonic of a sawtooth
  });

  it('gives a pulse train the duty cycle as its DC term', () => {
    const c = pulseTrainSeries(20, 0.25, 1);
    expect(c.a0).toBeCloseTo(0.25, 12);
    // A 25% duty pulse has every 4th harmonic missing.
    expect(c.a[3]).toBeCloseTo(0, 12);
  });

  it('matches an analytically-derived series against a numerically-derived one', () => {
    // Sawtooth on [0,1) ramping −1 → 1, sampled and analysed, should reproduce
    // the closed-form coefficients. This is the check that `analyzeSeries`'
    // endpoint convention is right — a duplicated endpoint biases every term.
    const analytic = sawtoothSeries(6, 1, 1);
    const numeric = seriesFromFunction((t) => {
      const u = t - Math.floor(t);
      return u < 0.5 ? 2 * u : 2 * u - 2;
    }, 1, 6, 4096);
    for (let k = 0; k < 6; k++) {
      expect(numeric.b[k]).toBeCloseTo(analytic.b[k], 3);
      expect(numeric.a[k]).toBeCloseTo(0, 3);
    }
  });
});

describe('Fraunhofer diffraction', () => {
  const LAMBDA = 500e-9;

  it('reproduces sinc² for a single slit', () => {
    const a = 20e-6;
    const W = 400e-6;
    const n = 4096;
    const mask = multiSlitAperture(n, W, 1, a, 0);
    const p = fraunhoferPattern(mask, W, LAMBDA);

    expect(p.resolution).toBeCloseTo(1 / W, 6);
    let worst = 0;
    for (let k = 0; k < p.sinTheta.length; k++) {
      const s = p.sinTheta[k];
      if (Math.abs(s) > 0.06) continue;
      worst = Math.max(worst, Math.abs(p.intensity[k] - singleSlitIntensity(s, a, LAMBDA)));
    }
    expect(worst).toBeLessThan(5e-3);
  });

  it('puts the first single-slit minimum at sinθ = λ/a', () => {
    const a = 20e-6;
    const W = 400e-6;
    const mask = multiSlitAperture(4096, W, 1, a, 0);
    const p = fraunhoferPattern(mask, W, LAMBDA);

    // Lowest intensity among the positive-angle samples inside the central lobe's
    // neighbourhood is the m = 1 zero.
    let best = -1;
    let bestI = Infinity;
    for (let k = 0; k < p.sinTheta.length; k++) {
      const s = p.sinTheta[k];
      if (s <= 0 || s > 0.04) continue;
      if (p.intensity[k] < bestI) {
        bestI = p.intensity[k];
        best = k;
      }
    }
    expect(p.sinTheta[best]).toBeCloseTo(LAMBDA / a, 3);
    expect(bestI).toBeLessThan(1e-4);
  });

  it('puts double-slit maxima at sinθ = mλ/d and suppresses the missing order', () => {
    const a = 10e-6;
    const d = 50e-6; // d/a = 5, so order 5 lands on the envelope zero
    const W = 800e-6;
    const mask = multiSlitAperture(8192, W, 2, a, d);
    const p = fraunhoferPattern(mask, W, LAMBDA);

    const at = (target: number): number => {
      let best = 0;
      let bestErr = Infinity;
      for (let k = 0; k < p.sinTheta.length; k++) {
        const e = Math.abs(p.sinTheta[k] - target);
        if (e < bestErr) {
          bestErr = e;
          best = k;
        }
      }
      return p.intensity[best];
    };

    // Orders 1 and 2 are bright; the odd half-orders between them are dark.
    expect(at(LAMBDA / d)).toBeGreaterThan(0.8);
    expect(at((2 * LAMBDA) / d)).toBeGreaterThan(0.5);
    expect(at((0.5 * LAMBDA) / d)).toBeLessThan(1e-3);
    expect(at((1.5 * LAMBDA) / d)).toBeLessThan(1e-3);
    // Missing order: the 5th interference maximum coincides with the envelope's
    // first zero, so it must be absent.
    expect(at((5 * LAMBDA) / d)).toBeLessThan(1e-3);
    expect(at((4 * LAMBDA) / d)).toBeGreaterThan(1e-2);
  });

  it('agrees with the closed-form double-slit intensity across the pattern', () => {
    const a = 8e-6;
    const d = 40e-6;
    const W = 800e-6;
    const mask = multiSlitAperture(8192, W, 2, a, d);
    const p = fraunhoferPattern(mask, W, LAMBDA);
    let worst = 0;
    for (let k = 0; k < p.sinTheta.length; k++) {
      const s = p.sinTheta[k];
      if (Math.abs(s) > 0.08) continue;
      worst = Math.max(worst, Math.abs(p.intensity[k] - doubleSlitIntensity(s, a, d, LAMBDA)));
    }
    expect(worst).toBeLessThan(1e-2);
  });

  it('sharpens the maxima as slits are added, without moving them', () => {
    // A grating's orders sit where a double slit's do; they just get narrower.
    const d = 40e-6;
    const a = 6e-6;
    const W = 1600e-6;
    const widthAtHalfMax = (count: number): number => {
      const p = fraunhoferPattern(multiSlitAperture(16384, W, count, a, d), W, LAMBDA);
      let n = 0;
      for (let k = 0; k < p.sinTheta.length; k++) {
        const s = p.sinTheta[k];
        if (s > 0 && s < (1.5 * LAMBDA) / d && p.intensity[k] > 0.5) n++;
      }
      return n;
    };
    expect(widthAtHalfMax(8)).toBeLessThan(widthAtHalfMax(2));
  });

  it('drops evanescent bins unless asked to keep them', () => {
    // A very short wavelength relative to the sample spacing pushes high bins
    // past |sinθ| = 1; those are not dark fringes.
    const W = 10e-6;
    const mask = multiSlitAperture(256, W, 1, 2e-6, 0);
    const kept = fraunhoferPattern(mask, W, 4e-6, true);
    const all = fraunhoferPattern(mask, W, 4e-6, false);
    expect(kept.sinTheta.length).toBeLessThan(all.sinTheta.length);
    for (let k = 0; k < kept.sinTheta.length; k++) {
      expect(Math.abs(kept.sinTheta[k])).toBeLessThanOrEqual(1);
      expect(Number.isFinite(kept.theta[k])).toBe(true);
    }
  });

  it('returns sinθ ascending so a renderer can stroke one polyline', () => {
    const W = 200e-6;
    const p = fraunhoferPattern(multiSlitAperture(512, W, 1, 20e-6, 0), W, LAMBDA);
    for (let k = 1; k < p.sinTheta.length; k++) {
      expect(p.sinTheta[k]).toBeGreaterThan(p.sinTheta[k - 1]);
    }
  });

  it('normalises the peak to 1 and degrades gracefully on bad input', () => {
    const W = 200e-6;
    const p = fraunhoferPattern(multiSlitAperture(512, W, 1, 20e-6, 0), W, LAMBDA);
    expect(Math.max(...p.intensity)).toBeCloseTo(1, 12);
    expect(fraunhoferPattern(new Float64Array(0), W, LAMBDA).intensity.length).toBe(0);
    expect(fraunhoferPattern(new Float64Array(8), 0, LAMBDA).intensity.length).toBe(0);
    expect(fraunhoferPattern(new Float64Array(8), W, 0).intensity.length).toBe(0);
  });
});

describe('multiSlitAperture', () => {
  it('opens the right total area', () => {
    const W = 100e-6;
    const mask = multiSlitAperture(2000, W, 3, 5e-6, 20e-6);
    let sum = 0;
    for (const v of mask) sum += v;
    // 3 slits × 5 µm, sampled at 50 nm per cell → 300 open cells.
    expect(sum).toBeCloseTo(300, 6);
  });

  it('keeps a sub-sample slit visible instead of rounding it away', () => {
    // 8 samples over 100 µm is 12.5 µm per cell; a 1 µm slit is a tenth of one
    // cell and must survive as a fractional value.
    const mask = multiSlitAperture(8, 100e-6, 1, 1e-6, 0);
    let sum = 0;
    for (const v of mask) sum += v;
    expect(sum).toBeGreaterThan(0);
    expect(sum).toBeCloseTo(0.08, 6);
  });

  it('is symmetric about the centre for an odd slit count', () => {
    const mask = multiSlitAperture(1024, 200e-6, 3, 10e-6, 40e-6);
    for (let i = 0; i < 512; i++) {
      expect(mask[i]).toBeCloseTo(mask[1023 - i], 12);
    }
  });
});
