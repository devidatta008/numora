/**
 * Numora — Fourier analysis, synthesis and Fraunhofer diffraction.
 *
 * Layer L1. The transform *machinery* lives in `symbolic/complex.ts` (radix-2
 * Cooley–Tukey, Bluestein for arbitrary lengths, `fft2`, `fftFreq`). This module
 * is the physics layer on top of it: series decomposition, one-sided spectra in
 * real frequency units, and the far-field diffraction pattern of an aperture.
 *
 * Three decisions worth knowing before reading:
 *
 * **`dft` exists as an O(n²) reference, not as a fallback.** `fft` already
 * handles non-power-of-two lengths via Bluestein, so nothing needs a slow path.
 * `dft` is here so the test suite can check the fast transform against a direct
 * evaluation of the defining sum — a transform verified only against its own
 * inverse will happily agree with itself about the wrong twiddle sign.
 *
 * **Diffraction is the DFT of the aperture, and the frequency axis carries the
 * physics.** This is PhET Wave Interference's method. The subtlety is the mapping
 * out: FFT bin `k` is spatial frequency `k / W` for an aperture of physical width
 * `W`, and `sinθ = λ · f`. Getting that scale wrong produces a pattern with
 * correct *shape* and wrong *fringe spacing* — which passes a visual check and
 * fails `λD/d`.
 *
 * **Series coefficients are `a₀ + Σ aₙcos + Σ bₙsin`, with `a₀` the plain mean.**
 * Not `a₀/2`. The two conventions differ by a factor of two on the DC term only,
 * so mixing them gives a synthesised wave that is right in shape and offset
 * vertically by half its own average — the kind of error that looks like a
 * rendering bug.
 */

import {
  fftReal,
  fftFreq,
  magnitudeSquared,
  type ComplexArray,
} from './complex';

export {
  fft,
  ifft,
  fftArray,
  ifftArray,
  fft2,
  fftReal,
  fftFreq,
  fftAngularFreq,
  fftShift,
  powerSpectrum,
  convolveReal,
  nextPowerOfTwo,
  isPowerOfTwo,
} from './complex';

// ---------------------------------------------------------------------------
// Direct transform — the reference the fast one is checked against
// ---------------------------------------------------------------------------

/**
 * Direct DFT by summation: `X[k] = Σⱼ x[j]·exp(∓2πi·jk/n)`, forward sign
 * negative. O(n²), fresh buffers, input untouched.
 *
 * The inverse divides by `n`, matching `ifft`. Use it for n up to a few thousand
 * in tests and for reasoning about sign conventions; use `fft` everywhere else.
 */
export function dft(re: ArrayLike<number>, im: ArrayLike<number>, inverse = false): ComplexArray {
  const n = re.length;
  if (im.length !== n) {
    throw new Error(`dft: buffer length mismatch (${n} vs ${im.length})`);
  }
  const outRe = new Float64Array(n);
  const outIm = new Float64Array(n);
  const sign = inverse ? 1 : -1;
  for (let k = 0; k < n; k++) {
    let sr = 0;
    let si = 0;
    for (let j = 0; j < n; j++) {
      const angle = (sign * 2 * Math.PI * j * k) / n;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      sr += re[j] * c - im[j] * s;
      si += re[j] * s + im[j] * c;
    }
    if (inverse) {
      outRe[k] = sr / n;
      outIm[k] = si / n;
    } else {
      outRe[k] = sr;
      outIm[k] = si;
    }
  }
  return { re: outRe, im: outIm, length: n };
}

/** Direct DFT of a real signal. */
export function dftReal(signal: ArrayLike<number>): ComplexArray {
  return dft(signal, new Float64Array(signal.length));
}

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

export type WindowName = 'rectangular' | 'hann' | 'hamming' | 'blackman';

/**
 * Window coefficients of length `n`.
 *
 * A finite record of a sine that does not contain a whole number of periods has
 * a discontinuity at the wrap point, and the transform of a discontinuity is
 * broadband — the single expected peak smears across every bin. Tapering the ends
 * to zero (Hann and friends) trades a slightly wider main lobe for sidelobes
 * 30–60 dB down, which is what makes a spectral peak locatable at all.
 *
 * `rectangular` (no taper) is correct when the record *is* a whole number of
 * periods, which is the usual case for a synthetic signal in a simulation.
 */
export function window(name: WindowName, n: number): Float64Array {
  const w = new Float64Array(n);
  if (n === 0) return w;
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  const den = n - 1;
  for (let i = 0; i < n; i++) {
    const x = (2 * Math.PI * i) / den;
    switch (name) {
      case 'rectangular':
        w[i] = 1;
        break;
      case 'hann':
        w[i] = 0.5 * (1 - Math.cos(x));
        break;
      case 'hamming':
        w[i] = 0.54 - 0.46 * Math.cos(x);
        break;
      case 'blackman':
        w[i] = 0.42 - 0.5 * Math.cos(x) + 0.08 * Math.cos(2 * x);
        break;
    }
  }
  return w;
}

/** Element-wise product of a signal with a window, into a fresh buffer. */
export function applyWindow(signal: ArrayLike<number>, w: ArrayLike<number>): Float64Array {
  const n = Math.min(signal.length, w.length);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = signal[i] * w[i];
  return out;
}

// ---------------------------------------------------------------------------
// Spectra in physical units
// ---------------------------------------------------------------------------

export interface Spectrum {
  /** Frequency of each bin, Hz, ascending, `0 … fs/2`. */
  freq: Float64Array;
  /** Amplitude of the cosine at that frequency, in the signal's own units. */
  magnitude: Float64Array;
  /** Phase, radians, in `(−π, π]`. */
  phase: Float64Array;
  /** `magnitude²` — proportional to energy per bin. */
  power: Float64Array;
  /** Bin width, `fs / n`. The spectrum cannot resolve two tones closer than this. */
  resolution: number;
}

/**
 * One-sided amplitude spectrum of a real signal.
 *
 * Scaled so a pure `A·cos(2πf₀t)` whose frequency lands exactly on a bin gives
 * `magnitude[bin] === A`. That means dividing by `n` and then doubling every bin
 * except DC and Nyquist, whose negative-frequency partners are themselves. The
 * unscaled `|X[k]|` most FFT wrappers return is off by `n/2`, which is invisible
 * until you try to read an amplitude off the chart.
 *
 * @param sampleRate Samples per second. Pass 1 to read bins as cycles/sample.
 */
export function spectrum(
  signal: ArrayLike<number>,
  sampleRate = 1,
  windowName: WindowName = 'rectangular',
): Spectrum {
  const n = signal.length;
  // An empty signal has no bins at all. `floor(0/2) + 1` would hand back a
  // single DC bin holding zero, which a chart renderer would happily plot as a
  // real measurement of nothing.
  const halfCount = n === 0 ? 0 : Math.floor(n / 2) + 1;
  const freq = new Float64Array(halfCount);
  const magnitude = new Float64Array(halfCount);
  const phase = new Float64Array(halfCount);
  const power = new Float64Array(halfCount);
  const resolution = n > 0 ? sampleRate / n : NaN;
  if (n === 0) return { freq, magnitude, phase, power, resolution };

  const w = window(windowName, n);
  // Coherent gain: a taper removes signal energy, so an unwindowed and a Hann
  // spectrum of the same tone would report different amplitudes. Normalising by
  // the window mean makes the reported amplitude window-independent.
  let wSum = 0;
  for (let i = 0; i < n; i++) wSum += w[i];
  const gain = wSum / n;

  const spec = fftReal(applyWindow(signal, w));
  for (let k = 0; k < halfCount; k++) {
    const re = spec.re[k];
    const im = spec.im[k];
    const isEdge = k === 0 || (n % 2 === 0 && k === n / 2);
    const scale = (isEdge ? 1 : 2) / (n * gain);
    const mag = Math.hypot(re, im) * scale;
    freq[k] = (k * sampleRate) / n;
    magnitude[k] = mag;
    phase[k] = Math.atan2(im, re);
    power[k] = mag * mag;
  }
  return { freq, magnitude, phase, power, resolution };
}

/**
 * Frequency of the largest non-DC bin, refined by parabolic interpolation.
 *
 * The true peak almost never sits on a bin centre; without interpolation the
 * best you can report is the nearest bin, an error of up to half the resolution.
 * Fitting a parabola through the peak and its two neighbours recovers the
 * offset to a few percent of a bin.
 */
export function dominantFrequency(s: Spectrum): number {
  let best = -1;
  let bestMag = -Infinity;
  for (let k = 1; k < s.magnitude.length; k++) {
    if (s.magnitude[k] > bestMag) {
      bestMag = s.magnitude[k];
      best = k;
    }
  }
  if (best < 0) return NaN;
  if (best <= 0 || best >= s.magnitude.length - 1) return s.freq[best];
  const ym = s.magnitude[best - 1];
  const y0 = s.magnitude[best];
  const yp = s.magnitude[best + 1];
  const den = ym - 2 * y0 + yp;
  const delta = den === 0 ? 0 : (0.5 * (ym - yp)) / den;
  return (best + delta) * s.resolution;
}

/** Mean square of a signal — the time-domain side of Parseval's theorem. */
export function meanSquare(signal: ArrayLike<number>): number {
  let acc = 0;
  for (let i = 0; i < signal.length; i++) acc += signal[i] * signal[i];
  return signal.length === 0 ? NaN : acc / signal.length;
}

// ---------------------------------------------------------------------------
// Fourier series
// ---------------------------------------------------------------------------

/**
 * `f(t) ≈ a0 + Σₙ aₙ·cos(2πnt/T) + Σₙ bₙ·sin(2πnt/T)`.
 *
 * `a0` is the plain mean of the signal, not twice it — see the module header.
 * `a[k]`/`b[k]` are harmonic `k+1`, so `a[0]` is the fundamental's cosine
 * amplitude.
 */
export interface SeriesCoefficients {
  a0: number;
  a: Float64Array;
  b: Float64Array;
  period: number;
}

/**
 * Coefficients from uniformly-spaced samples covering exactly one period.
 *
 * `samples[i]` is `f(i·T/N)`; the endpoint `f(T)` must **not** be repeated. A
 * duplicated endpoint weights that one instant twice and biases every
 * coefficient by `O(1/N)` — small, systematic, and hard to spot because the
 * synthesised wave still looks right.
 */
export function analyzeSeries(
  samples: ArrayLike<number>,
  period: number,
  nHarmonics: number,
): SeriesCoefficients {
  const n = samples.length;
  const a = new Float64Array(nHarmonics);
  const b = new Float64Array(nHarmonics);
  if (n === 0 || nHarmonics < 0) return { a0: NaN, a, b, period };

  let mean = 0;
  for (let i = 0; i < n; i++) mean += samples[i];
  mean /= n;

  // The Riemann sum over a full period is exact for every harmonic below
  // Nyquist, so this is the DFT with a real-cosine/real-sine basis rather than
  // an approximation to an integral.
  for (let k = 1; k <= nHarmonics; k++) {
    let ac = 0;
    let bs = 0;
    for (let i = 0; i < n; i++) {
      const angle = (2 * Math.PI * k * i) / n;
      ac += samples[i] * Math.cos(angle);
      bs += samples[i] * Math.sin(angle);
    }
    a[k - 1] = (2 * ac) / n;
    b[k - 1] = (2 * bs) / n;
  }
  return { a0: mean, a, b, period };
}

/**
 * Coefficients of a function sampled over one period.
 *
 * `samplesPerPeriod` defaults to 16 samples per requested harmonic, comfortably
 * above the Nyquist limit of 2 — a series taken right at Nyquist aliases the
 * highest harmonics into the lowest, which shows up as a fundamental with the
 * wrong amplitude.
 */
export function seriesFromFunction(
  f: (t: number) => number,
  period: number,
  nHarmonics: number,
  samplesPerPeriod = Math.max(64, 16 * nHarmonics),
): SeriesCoefficients {
  const samples = new Float64Array(samplesPerPeriod);
  for (let i = 0; i < samplesPerPeriod; i++) {
    samples[i] = f((i * period) / samplesPerPeriod);
  }
  return analyzeSeries(samples, period, nHarmonics);
}

/** Partial sum of the series at one instant. */
export function synthesizeSeries(c: SeriesCoefficients, t: number, nTerms = c.a.length): number {
  const limit = Math.min(nTerms, c.a.length, c.b.length);
  const w = (2 * Math.PI) / c.period;
  let sum = c.a0;
  for (let k = 1; k <= limit; k++) {
    const angle = k * w * t;
    sum += c.a[k - 1] * Math.cos(angle) + c.b[k - 1] * Math.sin(angle);
  }
  return sum;
}

/** Partial sum sampled over `[tMin, tMax]`, inclusive at both ends. */
export function synthesizeSeriesOverRange(
  c: SeriesCoefficients,
  tMin: number,
  tMax: number,
  numPoints: number,
  nTerms = c.a.length,
): { t: Float64Array; y: Float64Array } {
  const tArr = new Float64Array(numPoints);
  const y = new Float64Array(numPoints);
  const step = numPoints > 1 ? (tMax - tMin) / (numPoints - 1) : 0;
  for (let i = 0; i < numPoints; i++) {
    const t = tMin + i * step;
    tArr[i] = t;
    y[i] = synthesizeSeries(c, t, nTerms);
  }
  return { t: tArr, y };
}

/** Amplitude of harmonic `k` (1-based): `√(aₖ² + bₖ²)`. */
export function harmonicAmplitudes(c: SeriesCoefficients): Float64Array {
  const out = new Float64Array(c.a.length);
  for (let k = 0; k < c.a.length; k++) out[k] = Math.hypot(c.a[k], c.b[k]);
  return out;
}

/**
 * Odd square wave of amplitude `A`: `(4A/π)·Σ sin((2m+1)ωt)/(2m+1)`.
 *
 * Analytic, so the classic Gibbs demonstration compares a truncated series
 * against exact coefficients rather than against numerically-estimated ones.
 */
export function squareWaveSeries(nHarmonics: number, amplitude = 1, period = 1): SeriesCoefficients {
  const a = new Float64Array(nHarmonics);
  const b = new Float64Array(nHarmonics);
  for (let k = 1; k <= nHarmonics; k++) {
    b[k - 1] = k % 2 === 1 ? (4 * amplitude) / (Math.PI * k) : 0;
  }
  return { a0: 0, a, b, period };
}

/** Sawtooth ramping `−A → A`: `(2A/π)·Σ (−1)^{k+1} sin(kωt)/k`. */
export function sawtoothSeries(nHarmonics: number, amplitude = 1, period = 1): SeriesCoefficients {
  const a = new Float64Array(nHarmonics);
  const b = new Float64Array(nHarmonics);
  for (let k = 1; k <= nHarmonics; k++) {
    b[k - 1] = ((k % 2 === 1 ? 1 : -1) * 2 * amplitude) / (Math.PI * k);
  }
  return { a0: 0, a, b, period };
}

/**
 * Triangle wave: `(8A/π²)·Σ (−1)^m sin((2m+1)ωt)/(2m+1)²`.
 *
 * The `1/k²` falloff against the square wave's `1/k` is why a triangle sounds
 * dull and a square sounds bright, and why the triangle's partial sums converge
 * without visible Gibbs overshoot.
 */
export function triangleSeries(nHarmonics: number, amplitude = 1, period = 1): SeriesCoefficients {
  const a = new Float64Array(nHarmonics);
  const b = new Float64Array(nHarmonics);
  for (let k = 1; k <= nHarmonics; k++) {
    if (k % 2 === 0) continue;
    const m = (k - 1) / 2;
    b[k - 1] = ((m % 2 === 0 ? 1 : -1) * 8 * amplitude) / (Math.PI * Math.PI * k * k);
  }
  return { a0: 0, a, b, period };
}

/** Unit-amplitude pulse train with the given duty cycle in `(0, 1)`. */
export function pulseTrainSeries(nHarmonics: number, duty = 0.5, period = 1): SeriesCoefficients {
  const a = new Float64Array(nHarmonics);
  const b = new Float64Array(nHarmonics);
  for (let k = 1; k <= nHarmonics; k++) {
    a[k - 1] = (2 * Math.sin(Math.PI * k * duty)) / (Math.PI * k);
  }
  return { a0: duty, a, b, period };
}

// ---------------------------------------------------------------------------
// Fraunhofer diffraction — the transform used as optics
// ---------------------------------------------------------------------------

export interface DiffractionPattern {
  /** `sinθ` for each screen sample, ascending. */
  sinTheta: Float64Array;
  /** Diffraction angle, radians, ascending. `NaN` where `|sinθ| > 1`. */
  theta: Float64Array;
  /** Intensity, normalised so the maximum is 1. */
  intensity: Float64Array;
  /** Spatial-frequency bin width of the transform, cycles per metre. */
  resolution: number;
}

/**
 * Far-field intensity pattern of a 1D aperture — PhET Wave Interference's method.
 *
 * The Fraunhofer amplitude is the Fourier transform of the aperture's complex
 * transmission, so the whole calculation is one DFT plus a change of variable.
 * That change of variable is the part with physics in it:
 *
 *     bin k  →  spatial frequency  f = k / apertureWidth
 *            →  sinθ = λ f
 *
 * so the fringe spacing comes out of `apertureWidth` and `wavelength` alone. A
 * two-slit mask of separation `d` therefore puts its maxima at `sinθ = mλ/d`, and
 * a single slit of width `a` its minima at `sinθ = mλ/a`, without either formula
 * appearing anywhere in the code.
 *
 * @param aperture   Transmission sampled uniformly across `apertureWidth`.
 *                   Real: 1 open, 0 blocked, fractional for a grey mask. A phase
 *                   plate needs the complex path, not this function.
 * @param apertureWidth Physical extent of the sampled region, metres. This is the
 *                   window the mask sits in, **not** the slit width — pad it well
 *                   beyond the openings or the transform sees a wrapped aperture.
 * @param wavelength Metres.
 * @param propagatingOnly Drop bins with `|sinθ| > 1`. Those are evanescent, not
 *                   dark fringes; keeping them draws a pattern past the horizon.
 */
export function fraunhoferPattern(
  aperture: ArrayLike<number>,
  apertureWidth: number,
  wavelength: number,
  propagatingOnly = true,
): DiffractionPattern {
  const n = aperture.length;
  if (n === 0 || !(apertureWidth > 0) || !(wavelength > 0)) {
    return {
      sinTheta: new Float64Array(0),
      theta: new Float64Array(0),
      intensity: new Float64Array(0),
      resolution: NaN,
    };
  }
  const dx = apertureWidth / n;
  const spec = fftReal(aperture);
  const power = magnitudeSquared(spec);
  const freq = fftFreq(n, dx);

  // fftFreq returns 0, +f, then −f; sort into ascending sinθ so a renderer can
  // stroke the pattern as a single polyline instead of a shape with a seam.
  const order = new Int32Array(n);
  for (let k = 0; k < n; k++) order[k] = k;
  const sorted = Array.from(order).sort((p, q) => freq[p] - freq[q]);

  const keep: number[] = [];
  for (const k of sorted) {
    const s = wavelength * freq[k];
    if (propagatingOnly && Math.abs(s) > 1) continue;
    keep.push(k);
  }

  let peak = 0;
  for (const k of keep) if (power[k] > peak) peak = power[k];
  const inv = peak > 0 ? 1 / peak : 1;

  const sinTheta = new Float64Array(keep.length);
  const theta = new Float64Array(keep.length);
  const intensity = new Float64Array(keep.length);
  for (let idx = 0; idx < keep.length; idx++) {
    const k = keep[idx];
    const s = wavelength * freq[k];
    sinTheta[idx] = s;
    theta[idx] = Math.abs(s) <= 1 ? Math.asin(s) : NaN;
    intensity[idx] = power[k] * inv;
  }
  return { sinTheta, theta, intensity, resolution: 1 / apertureWidth };
}

/**
 * Aperture mask for `count` slits of width `slitWidth`, centre-to-centre
 * separation `separation`, sampled over `[-width/2, +width/2]`.
 *
 * Built by testing each sample against each slit rather than by index
 * arithmetic, so a slit that falls between two samples still contributes a
 * partial value instead of vanishing — a narrow slit silently rounding to zero
 * open samples is a blank screen with no error anywhere.
 */
export function multiSlitAperture(
  n: number,
  width: number,
  count: number,
  slitWidth: number,
  separation: number,
): Float64Array {
  const mask = new Float64Array(n);
  const dx = width / n;
  const centres: number[] = [];
  for (let s = 0; s < count; s++) {
    centres.push((s - (count - 1) / 2) * separation);
  }
  const half = slitWidth / 2;
  for (let i = 0; i < n; i++) {
    // Sample centres, so the mask is symmetric about x = 0 for odd `count`.
    const x = -width / 2 + (i + 0.5) * dx;
    let open = 0;
    for (const c of centres) {
      const lo = Math.max(x - dx / 2, c - half);
      const hi = Math.min(x + dx / 2, c + half);
      if (hi > lo) open += (hi - lo) / dx;
    }
    mask[i] = open > 1 ? 1 : open;
  }
  return mask;
}

/**
 * Single-slit intensity in closed form: `I = I₀·sinc²(πa·sinθ/λ)`.
 *
 * Kept alongside the transform so the analytic suite can hold one against the
 * other. If `fraunhoferPattern` of a top-hat and this function disagree, the
 * frequency-axis scaling is wrong, which is the failure the module header warns
 * about.
 */
export function singleSlitIntensity(sinTheta: number, slitWidth: number, wavelength: number): number {
  const beta = (Math.PI * slitWidth * sinTheta) / wavelength;
  if (beta === 0) return 1;
  const s = Math.sin(beta) / beta;
  return s * s;
}

/** Two-slit intensity: single-slit envelope times the `cos²` interference term. */
export function doubleSlitIntensity(
  sinTheta: number,
  slitWidth: number,
  separation: number,
  wavelength: number,
): number {
  const envelope = singleSlitIntensity(sinTheta, slitWidth, wavelength);
  const delta = (Math.PI * separation * sinTheta) / wavelength;
  const c = Math.cos(delta);
  return envelope * c * c;
}
