/**
 * Complex arithmetic and FFT correctness.
 *
 * The FFT tests deliberately cover both a power-of-two length (radix-2) and a
 * non-power-of-two length (Bluestein), because a generated spec is as likely to
 * ask for `grid_size: 100` as for 128.
 */

import { describe, it, expect } from 'vitest';
import {
  cx,
  fromPolar,
  cAdd,
  cSub,
  cMul,
  cDiv,
  cScale,
  cNeg,
  cConj,
  cAbs,
  cAbs2,
  cArg,
  cExp,
  cLog,
  cSqrt,
  cPow,
  cSin,
  cCos,
  cPhase,
  cEquals,
  cIsFinite,
  cToString,
  makeComplexArray,
  copyComplexArray,
  magnitudeSquared,
  totalProbability,
  normalizeWavefunction,
  applyPhase,
  multiplyInPlace,
  isPowerOfTwo,
  nextPowerOfTwo,
  fft,
  ifft,
  fftArray,
  ifftArray,
  fft2,
  fftReal,
  fftAngularFreq,
  fftFreq,
  fftShift,
  powerSpectrum,
  convolveReal,
} from '../complex';

/** Naive O(n²) DFT, used as the reference the FFT must reproduce. */
function referenceDFT(re: number[], im: number[]): { re: number[]; im: number[] } {
  const n = re.length;
  const outRe = new Array<number>(n).fill(0);
  const outIm = new Array<number>(n).fill(0);
  for (let k = 0; k < n; k++) {
    for (let j = 0; j < n; j++) {
      const angle = (-2 * Math.PI * j * k) / n;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      outRe[k] += re[j] * c - im[j] * s;
      outIm[k] += re[j] * s + im[j] * c;
    }
  }
  return { re: outRe, im: outIm };
}

describe('scalar complex arithmetic', () => {
  it('adds, subtracts, scales and negates', () => {
    expect(cAdd(cx(1, 2), cx(3, 4))).toEqual(cx(4, 6));
    expect(cSub(cx(1, 2), cx(3, 4))).toEqual(cx(-2, -2));
    expect(cScale(cx(1, 2), 3)).toEqual(cx(3, 6));
    expect(cNeg(cx(1, -2))).toEqual(cx(-1, 2));
    expect(cConj(cx(1, -2))).toEqual(cx(1, 2));
  });

  it('multiplies', () => {
    // (1+2i)(3+4i) = 3 + 4i + 6i + 8i² = -5 + 10i
    expect(cMul(cx(1, 2), cx(3, 4))).toEqual(cx(-5, 10));
    expect(cMul(cx(0, 1), cx(0, 1))).toEqual(cx(-1, 0));
  });

  it('divides, including when the imaginary part dominates', () => {
    const q = cDiv(cx(-5, 10), cx(1, 2));
    expect(q.re).toBeCloseTo(3, 12);
    expect(q.im).toBeCloseTo(4, 12);

    const r = cDiv(cx(1, 0), cx(0, 1));
    expect(r.re).toBeCloseTo(0, 12);
    expect(r.im).toBeCloseTo(-1, 12);

    const bad = cDiv(cx(1, 1), cx(0, 0));
    expect(bad.re).toBeNaN();
  });

  it('computes magnitude and argument', () => {
    expect(cAbs(cx(3, 4))).toBe(5);
    expect(cAbs2(cx(3, 4))).toBe(25);
    expect(cArg(cx(0, 1))).toBeCloseTo(Math.PI / 2, 12);
    expect(cArg(cx(-1, 0))).toBeCloseTo(Math.PI, 12);
  });

  it('satisfies Euler: exp(iπ) = −1', () => {
    const z = cExp(cx(0, Math.PI));
    expect(z.re).toBeCloseTo(-1, 12);
    expect(z.im).toBeCloseTo(0, 12);
    expect(cEquals(cPhase(0), cx(1, 0))).toBe(true);
  });

  it('round-trips exp and log', () => {
    const z = cx(1.3, -0.7);
    expect(cEquals(cExp(cLog(z)), z, 1e-12)).toBe(true);
  });

  it('takes square roots that square back', () => {
    for (const z of [cx(-1, 0), cx(3, 4), cx(0.5, -2), cx(0, 0)]) {
      const r = cSqrt(z);
      expect(cEquals(cMul(r, r), z, 1e-12)).toBe(true);
    }
  });

  it('raises to complex and real powers', () => {
    expect(cEquals(cPow(cx(2, 0), 10), cx(1024, 0), 1e-9)).toBe(true);
    // i^i = exp(-π/2), real
    const ii = cPow(cx(0, 1), cx(0, 1));
    expect(ii.re).toBeCloseTo(Math.exp(-Math.PI / 2), 12);
    expect(ii.im).toBeCloseTo(0, 12);
    expect(cEquals(cPow(cx(0, 0), 2), cx(0, 0))).toBe(true);
  });

  it('satisfies sin² + cos² = 1 for complex arguments', () => {
    const z = cx(0.4, 0.9);
    const sum = cAdd(cMul(cSin(z), cSin(z)), cMul(cCos(z), cCos(z)));
    expect(cEquals(sum, cx(1, 0), 1e-12)).toBe(true);
  });

  it('builds from polar form', () => {
    const z = fromPolar(2, Math.PI / 3);
    expect(cAbs(z)).toBeCloseTo(2, 12);
    expect(cArg(z)).toBeCloseTo(Math.PI / 3, 12);
  });

  it('detects non-finite values and formats readably', () => {
    expect(cIsFinite(cx(1, 2))).toBe(true);
    expect(cIsFinite(cx(NaN, 2))).toBe(false);
    expect(cToString(cx(1, -2), 2)).toBe('1.00 − 2.00i');
    expect(cToString(cx(1, 2), 1)).toBe('1.0 + 2.0i');
  });
});

describe('split-array helpers', () => {
  it('allocates and copies', () => {
    const a = makeComplexArray(4);
    a.re[0] = 1;
    const b = copyComplexArray(a);
    b.re[0] = 9;
    expect(a.re[0]).toBe(1);
    expect(b.length).toBe(4);
  });

  it('computes |ψ|² and the total probability', () => {
    const a = makeComplexArray(2);
    a.re[0] = 3; a.im[0] = 4;
    a.re[1] = 0; a.im[1] = 1;
    expect([...magnitudeSquared(a)]).toEqual([25, 1]);
    expect(totalProbability(a)).toBe(26);
    expect(totalProbability(a, 0.5)).toBe(13);
  });

  it('normalises a wavefunction to unit probability', () => {
    const a = makeComplexArray(3);
    a.re.set([1, 2, 2]);
    const dx = 0.25;
    normalizeWavefunction(a, dx);
    expect(totalProbability(a, dx)).toBeCloseTo(1, 12);
  });

  it('returns 0 from normalise for an all-zero state', () => {
    const a = makeComplexArray(3);
    expect(normalizeWavefunction(a, 1)).toBe(0);
  });

  it('applies a phase kick without changing the magnitude', () => {
    const a = makeComplexArray(2);
    a.re.set([1, 2]);
    const before = [...magnitudeSquared(a)];
    applyPhase(a, new Float64Array([Math.PI / 2, Math.PI]));
    expect([...magnitudeSquared(a)].map((v) => Math.round(v * 1e10) / 1e10)).toEqual(before);
    expect(a.re[0]).toBeCloseTo(0, 12);
    expect(a.im[0]).toBeCloseTo(1, 12);
    expect(a.re[1]).toBeCloseTo(-2, 12);
  });

  it('multiplies pointwise in place', () => {
    const a = makeComplexArray(1);
    const b = makeComplexArray(1);
    a.re[0] = 1; a.im[0] = 2;
    b.re[0] = 3; b.im[0] = 4;
    multiplyInPlace(a, b);
    expect(a.re[0]).toBe(-5);
    expect(a.im[0]).toBe(10);
  });
});

describe('fft', () => {
  it('identifies and rounds up powers of two', () => {
    expect(isPowerOfTwo(1)).toBe(true);
    expect(isPowerOfTwo(64)).toBe(true);
    expect(isPowerOfTwo(100)).toBe(false);
    expect(nextPowerOfTwo(1)).toBe(1);
    expect(nextPowerOfTwo(100)).toBe(128);
    expect(nextPowerOfTwo(128)).toBe(128);
  });

  it('transforms a delta into a flat spectrum', () => {
    const re = new Float64Array(8);
    const im = new Float64Array(8);
    re[0] = 1;
    fft(re, im);
    for (let i = 0; i < 8; i++) {
      expect(re[i]).toBeCloseTo(1, 12);
      expect(im[i]).toBeCloseTo(0, 12);
    }
  });

  it('puts a pure cosine in exactly two bins', () => {
    const n = 16;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) re[i] = Math.cos((2 * Math.PI * 3 * i) / n);
    fft(re, im);
    const mag = Array.from({ length: n }, (_, i) => Math.hypot(re[i], im[i]));
    expect(mag[3]).toBeCloseTo(n / 2, 9);
    expect(mag[n - 3]).toBeCloseTo(n / 2, 9);
    expect(mag[5]).toBeCloseTo(0, 9);
  });

  it('matches a naive DFT for a power-of-two length (radix-2)', () => {
    const n = 32;
    const srcRe = Array.from({ length: n }, (_, i) => Math.sin(i * 0.7) + i * 0.01);
    const srcIm = Array.from({ length: n }, (_, i) => Math.cos(i * 1.3));
    const ref = referenceDFT(srcRe, srcIm);

    const re = new Float64Array(srcRe);
    const im = new Float64Array(srcIm);
    fft(re, im);
    for (let k = 0; k < n; k++) {
      expect(re[k]).toBeCloseTo(ref.re[k], 8);
      expect(im[k]).toBeCloseTo(ref.im[k], 8);
    }
  });

  it('matches a naive DFT for a non-power-of-two length (Bluestein)', () => {
    for (const n of [3, 5, 12, 100]) {
      const srcRe = Array.from({ length: n }, (_, i) => Math.sin(i * 0.37) + 1);
      const srcIm = Array.from({ length: n }, (_, i) => Math.cos(i * 0.11));
      const ref = referenceDFT(srcRe, srcIm);

      const re = new Float64Array(srcRe);
      const im = new Float64Array(srcIm);
      fft(re, im);
      for (let k = 0; k < n; k++) {
        expect(re[k]).toBeCloseTo(ref.re[k], 7);
        expect(im[k]).toBeCloseTo(ref.im[k], 7);
      }
    }
  });

  it('round-trips fft → ifft for both algorithms', () => {
    for (const n of [1, 2, 8, 7, 100]) {
      const srcRe = Array.from({ length: n }, (_, i) => Math.sin(i * 0.9) * 3);
      const srcIm = Array.from({ length: n }, (_, i) => Math.cos(i * 0.4) - 0.5);
      const re = new Float64Array(srcRe);
      const im = new Float64Array(srcIm);
      fft(re, im);
      ifft(re, im);
      for (let i = 0; i < n; i++) {
        expect(re[i]).toBeCloseTo(srcRe[i], 9);
        expect(im[i]).toBeCloseTo(srcIm[i], 9);
      }
    }
  });

  it('conserves Σ|z|² up to Parseval’s factor of n', () => {
    const n = 64;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      re[i] = Math.exp(-((i - 32) ** 2) / 50);
      im[i] = 0;
    }
    let before = 0;
    for (let i = 0; i < n; i++) before += re[i] ** 2 + im[i] ** 2;
    fft(re, im);
    let after = 0;
    for (let i = 0; i < n; i++) after += re[i] ** 2 + im[i] ** 2;
    expect(after / n).toBeCloseTo(before, 9);
  });

  it('rejects mismatched buffers', () => {
    expect(() => fft(new Float64Array(4), new Float64Array(8))).toThrow('length mismatch');
    expect(() => ifft(new Float64Array(4), new Float64Array(8))).toThrow('length mismatch');
  });

  it('operates on a ComplexArray', () => {
    const a = makeComplexArray(8);
    a.re[0] = 1;
    fftArray(a);
    expect(a.re[3]).toBeCloseTo(1, 12);
    ifftArray(a);
    expect(a.re[0]).toBeCloseTo(1, 12);
    expect(a.re[3]).toBeCloseTo(0, 12);
  });
});

describe('fft utilities', () => {
  it('generates frequency bins in transform order', () => {
    expect([...fftFreq(4, 1)]).toEqual([0, 0.25, -0.5, -0.25]);
    expect([...fftFreq(5, 1)].map((v) => Math.round(v * 100) / 100)).toEqual([0, 0.2, 0.4, -0.4, -0.2]);
    const w = fftAngularFreq(4, 1);
    expect(w[1]).toBeCloseTo(2 * Math.PI * 0.25, 12);
  });

  it('shifts zero frequency to the centre', () => {
    expect([...fftShift(new Float64Array([0, 1, 2, 3]))]).toEqual([2, 3, 0, 1]);
    expect([...fftShift(new Float64Array([0, 1, 2, 3, 4]))]).toEqual([3, 4, 0, 1, 2]);
  });

  it('transforms a real signal and returns its power spectrum', () => {
    const sig = Array.from({ length: 16 }, (_, i) => Math.cos((2 * Math.PI * 2 * i) / 16));
    const spec = fftReal(sig);
    expect(spec.length).toBe(16);
    const power = powerSpectrum(sig);
    expect(power[2]).toBeCloseTo(64, 8);
    expect(power[7]).toBeCloseTo(0, 8);
  });

  it('convolves two real sequences', () => {
    // (1 + 2x + 3x²)(4 + 5x) = 4 + 13x + 22x² + 15x³
    const c = convolveReal([1, 2, 3], [4, 5]);
    expect(c.length).toBe(4);
    expect([...c].map((v) => Math.round(v * 1e9) / 1e9)).toEqual([4, 13, 22, 15]);
  });

  it('transforms a 2D grid and inverts it', () => {
    const rows = 4;
    const cols = 8;
    const srcRe = Array.from({ length: rows * cols }, (_, i) => Math.sin(i * 0.3));
    const re = new Float64Array(srcRe);
    const im = new Float64Array(rows * cols);

    fft2(re, im, rows, cols);
    // A 2D transform of a real grid keeps DC equal to the sum of all samples.
    expect(re[0]).toBeCloseTo(srcRe.reduce((a, b) => a + b, 0), 9);

    fft2(re, im, rows, cols, true);
    for (let i = 0; i < rows * cols; i++) {
      expect(re[i]).toBeCloseTo(srcRe[i], 9);
      expect(im[i]).toBeCloseTo(0, 9);
    }
  });

  it('rejects a 2D grid whose length does not match rows × cols', () => {
    expect(() => fft2(new Float64Array(7), new Float64Array(7), 2, 4)).toThrow('expected 8');
  });
});
