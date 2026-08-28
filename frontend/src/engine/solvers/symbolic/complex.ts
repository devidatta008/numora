/**
 * Numora — Complex Arithmetic & Fast Fourier Transform
 *
 * Required by the quantum (split-step Fourier), AC-circuit (phasor), and
 * spectral wave solvers. Two representations coexist deliberately:
 *
 *   - {@link Complex} objects for readable scalar algebra
 *   - split Float64Array (re, im) buffers for the transforms, because a
 *     100×100 grid stepped at 60fps cannot afford per-element allocation
 *
 * The FFT handles any length: radix-2 Cooley–Tukey when n is a power of two,
 * Bluestein's chirp-z algorithm otherwise. That matters because a generated
 * spec may well ask for `grid_size: 100`.
 */

// ─── Scalar Complex Arithmetic ───────────────────────────────────────────────

export interface Complex {
  re: number;
  im: number;
}

export const C_ZERO: Complex = { re: 0, im: 0 };
export const C_ONE: Complex = { re: 1, im: 0 };
export const C_I: Complex = { re: 0, im: 1 };

export function cx(re: number, im = 0): Complex {
  return { re, im };
}

export function fromPolar(magnitude: number, phase: number): Complex {
  return { re: magnitude * Math.cos(phase), im: magnitude * Math.sin(phase) };
}

export function cAdd(a: Complex, b: Complex): Complex {
  return { re: a.re + b.re, im: a.im + b.im };
}

export function cSub(a: Complex, b: Complex): Complex {
  return { re: a.re - b.re, im: a.im - b.im };
}

export function cMul(a: Complex, b: Complex): Complex {
  return { re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re };
}

export function cDiv(a: Complex, b: Complex): Complex {
  // Smith's algorithm — scales by the larger component to avoid overflow.
  if (Math.abs(b.re) >= Math.abs(b.im)) {
    if (b.re === 0 && b.im === 0) return { re: NaN, im: NaN };
    const r = b.im / b.re;
    const d = b.re + b.im * r;
    return { re: (a.re + a.im * r) / d, im: (a.im - a.re * r) / d };
  }
  const r = b.re / b.im;
  const d = b.re * r + b.im;
  return { re: (a.re * r + a.im) / d, im: (a.im * r - a.re) / d };
}

export function cScale(a: Complex, k: number): Complex {
  return { re: a.re * k, im: a.im * k };
}

export function cNeg(a: Complex): Complex {
  return { re: -a.re, im: -a.im };
}

export function cConj(a: Complex): Complex {
  return { re: a.re, im: -a.im };
}

/** |z| */
export function cAbs(a: Complex): number {
  return Math.hypot(a.re, a.im);
}

/** |z|², cheaper than cAbs when you only need a probability density. */
export function cAbs2(a: Complex): number {
  return a.re * a.re + a.im * a.im;
}

/** arg(z) in (−π, π]. */
export function cArg(a: Complex): number {
  return Math.atan2(a.im, a.re);
}

export function cExp(a: Complex): Complex {
  const r = Math.exp(a.re);
  return { re: r * Math.cos(a.im), im: r * Math.sin(a.im) };
}

/** Principal branch of log. */
export function cLog(a: Complex): Complex {
  return { re: Math.log(cAbs(a)), im: cArg(a) };
}

export function cSqrt(a: Complex): Complex {
  if (a.re === 0 && a.im === 0) return { re: 0, im: 0 };
  const m = cAbs(a);
  const re = Math.sqrt((m + a.re) / 2);
  const im = Math.sign(a.im || 1) * Math.sqrt((m - a.re) / 2);
  return { re, im };
}

export function cPow(a: Complex, b: Complex | number): Complex {
  const e = typeof b === 'number' ? { re: b, im: 0 } : b;
  if (a.re === 0 && a.im === 0) {
    return e.re === 0 && e.im === 0 ? { re: 1, im: 0 } : { re: 0, im: 0 };
  }
  return cExp(cMul(e, cLog(a)));
}

export function cSin(a: Complex): Complex {
  return { re: Math.sin(a.re) * Math.cosh(a.im), im: Math.cos(a.re) * Math.sinh(a.im) };
}

export function cCos(a: Complex): Complex {
  return { re: Math.cos(a.re) * Math.cosh(a.im), im: -Math.sin(a.re) * Math.sinh(a.im) };
}

export function cTan(a: Complex): Complex {
  return cDiv(cSin(a), cCos(a));
}

export function cSinh(a: Complex): Complex {
  return { re: Math.sinh(a.re) * Math.cos(a.im), im: Math.cosh(a.re) * Math.sin(a.im) };
}

export function cCosh(a: Complex): Complex {
  return { re: Math.cosh(a.re) * Math.cos(a.im), im: Math.sinh(a.re) * Math.sin(a.im) };
}

export function cTanh(a: Complex): Complex {
  return cDiv(cSinh(a), cCosh(a));
}

/** exp(iθ), the phase factor that shows up in every wave and phasor formula. */
export function cPhase(theta: number): Complex {
  return { re: Math.cos(theta), im: Math.sin(theta) };
}

export function cEquals(a: Complex, b: Complex, tol = 1e-12): boolean {
  return Math.abs(a.re - b.re) <= tol && Math.abs(a.im - b.im) <= tol;
}

export function cIsFinite(a: Complex): boolean {
  return Number.isFinite(a.re) && Number.isFinite(a.im);
}

export function cToString(a: Complex, digits = 4): string {
  const im = a.im;
  const sign = im < 0 ? '−' : '+';
  return `${a.re.toFixed(digits)} ${sign} ${Math.abs(im).toFixed(digits)}i`;
}

// ─── Split-Array Helpers ─────────────────────────────────────────────────────

export interface ComplexArray {
  re: Float64Array;
  im: Float64Array;
  readonly length: number;
}

export function makeComplexArray(n: number): ComplexArray {
  return { re: new Float64Array(n), im: new Float64Array(n), length: n };
}

export function copyComplexArray(a: ComplexArray): ComplexArray {
  return { re: a.re.slice(), im: a.im.slice(), length: a.length };
}

/** Pointwise |z|² over a split array — the quantum probability density. */
export function magnitudeSquared(a: ComplexArray, out?: Float64Array): Float64Array {
  const dst = out && out.length === a.length ? out : new Float64Array(a.length);
  for (let i = 0; i < a.length; i++) {
    dst[i] = a.re[i] * a.re[i] + a.im[i] * a.im[i];
  }
  return dst;
}

/** Σ|z|²·dx — used to normalise a wavefunction. */
export function totalProbability(a: ComplexArray, dx = 1): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a.re[i] * a.re[i] + a.im[i] * a.im[i];
  }
  return sum * dx;
}

/** Scale in place so Σ|ψ|²dx = 1. Returns the norm that was divided out. */
export function normalizeWavefunction(a: ComplexArray, dx = 1): number {
  const total = totalProbability(a, dx);
  if (!(total > 0) || !Number.isFinite(total)) return 0;
  const k = 1 / Math.sqrt(total);
  for (let i = 0; i < a.length; i++) {
    a.re[i] *= k;
    a.im[i] *= k;
  }
  return Math.sqrt(total);
}

/** Multiply a[i] by exp(i·phase[i]) in place — the split-step phase kick. */
export function applyPhase(a: ComplexArray, phase: Float64Array): void {
  for (let i = 0; i < a.length; i++) {
    const c = Math.cos(phase[i]);
    const s = Math.sin(phase[i]);
    const re = a.re[i];
    const im = a.im[i];
    a.re[i] = re * c - im * s;
    a.im[i] = re * s + im * c;
  }
}

/** Pointwise complex multiply: a ← a · b. */
export function multiplyInPlace(a: ComplexArray, b: ComplexArray): void {
  for (let i = 0; i < a.length; i++) {
    const ar = a.re[i];
    const ai = a.im[i];
    a.re[i] = ar * b.re[i] - ai * b.im[i];
    a.im[i] = ar * b.im[i] + ai * b.re[i];
  }
}

// ─── Fast Fourier Transform ──────────────────────────────────────────────────

export function isPowerOfTwo(n: number): boolean {
  return n > 0 && (n & (n - 1)) === 0;
}

export function nextPowerOfTwo(n: number): number {
  if (n <= 1) return 1;
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

/** Twiddle-factor tables, cached per transform size. */
const twiddleCache = new Map<number, { cos: Float64Array; sin: Float64Array }>();

function getTwiddles(n: number): { cos: Float64Array; sin: Float64Array } {
  const hit = twiddleCache.get(n);
  if (hit) return hit;
  const half = n >>> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  for (let i = 0; i < half; i++) {
    const angle = (-2 * Math.PI * i) / n;
    cos[i] = Math.cos(angle);
    sin[i] = Math.sin(angle);
  }
  const entry = { cos, sin };
  if (twiddleCache.size > 32) twiddleCache.clear();
  twiddleCache.set(n, entry);
  return entry;
}

/** In-place forward DFT for power-of-two n (iterative radix-2 Cooley–Tukey). */
function fftRadix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >>> 1;
    for (; j & bit; bit >>>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }

  const { cos, sin } = getTwiddles(n);

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >>> 1;
    const stride = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const tw = k * stride;
        const wr = cos[tw];
        const wi = sin[tw];
        const a = i + k;
        const b = a + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

/** In-place forward DFT for arbitrary n via Bluestein's chirp-z algorithm. */
function fftBluestein(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  const m = nextPowerOfTwo(2 * n - 1);

  // Chirp: exp(-iπk²/n), computed with k² mod 2n to keep the angle small.
  const chirpRe = new Float64Array(n);
  const chirpIm = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const j = (k * k) % (2 * n);
    const angle = (-Math.PI * j) / n;
    chirpRe[k] = Math.cos(angle);
    chirpIm[k] = Math.sin(angle);
  }

  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    ar[k] = re[k] * chirpRe[k] - im[k] * chirpIm[k];
    ai[k] = re[k] * chirpIm[k] + im[k] * chirpRe[k];
  }

  // b is the conjugate chirp, extended symmetrically for the cyclic convolution.
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  br[0] = chirpRe[0];
  bi[0] = -chirpIm[0];
  for (let k = 1; k < n; k++) {
    br[k] = br[m - k] = chirpRe[k];
    bi[k] = bi[m - k] = -chirpIm[k];
  }

  fftRadix2(ar, ai);
  fftRadix2(br, bi);
  for (let k = 0; k < m; k++) {
    const r = ar[k] * br[k] - ai[k] * bi[k];
    const i2 = ar[k] * bi[k] + ai[k] * br[k];
    ar[k] = r;
    ai[k] = i2;
  }
  // Inverse transform of the product (conjugate trick), then de-chirp.
  fftRadix2(ai, ar);
  for (let k = 0; k < n; k++) {
    const cr = ar[k] / m;
    const ci = ai[k] / m;
    re[k] = cr * chirpRe[k] - ci * chirpIm[k];
    im[k] = cr * chirpIm[k] + ci * chirpRe[k];
  }
}

/**
 * In-place forward DFT: X[k] = Σⱼ x[j]·exp(−2πi·jk/n). Any length n.
 * @throws if the two buffers have different lengths.
 */
export function fft(re: Float64Array, im: Float64Array): void {
  if (re.length !== im.length) {
    throw new Error(`fft: buffer length mismatch (${re.length} vs ${im.length})`);
  }
  if (re.length <= 1) return;
  if (isPowerOfTwo(re.length)) fftRadix2(re, im);
  else fftBluestein(re, im);
}

/**
 * In-place inverse DFT, normalised by 1/n.
 *
 * Uses the swap identity ifft(z) = swap(fft(swap(z)))/n, which is why the
 * arguments are passed to `fft` in the opposite order.
 */
export function ifft(re: Float64Array, im: Float64Array): void {
  if (re.length !== im.length) {
    throw new Error(`ifft: buffer length mismatch (${re.length} vs ${im.length})`);
  }
  const n = re.length;
  if (n <= 1) return;
  if (isPowerOfTwo(n)) fftRadix2(im, re);
  else fftBluestein(im, re);
  for (let i = 0; i < n; i++) {
    re[i] /= n;
    im[i] /= n;
  }
}

export function fftArray(a: ComplexArray): void {
  fft(a.re, a.im);
}

export function ifftArray(a: ComplexArray): void {
  ifft(a.re, a.im);
}

/**
 * Angular frequencies for an fft of length n with sample spacing d, in the
 * same bin order the transform produces (0, positive, then negative).
 * This is `2π · numpy.fft.fftfreq(n, d)`.
 */
export function fftAngularFreq(n: number, d = 1): Float64Array {
  const k = new Float64Array(n);
  const scale = (2 * Math.PI) / (n * d);
  const half = Math.floor((n - 1) / 2) + 1;
  for (let i = 0; i < half; i++) k[i] = i * scale;
  for (let i = half; i < n; i++) k[i] = (i - n) * scale;
  return k;
}

/** Ordinary (non-angular) fft frequencies — `numpy.fft.fftfreq`. */
export function fftFreq(n: number, d = 1): Float64Array {
  const f = fftAngularFreq(n, d);
  for (let i = 0; i < n; i++) f[i] /= 2 * Math.PI;
  return f;
}

/** Rotate zero-frequency to the centre, in place — `numpy.fft.fftshift`. */
export function fftShift(a: Float64Array): Float64Array {
  const n = a.length;
  const half = Math.ceil(n / 2);
  const shifted = new Float64Array(n);
  for (let i = 0; i < n; i++) shifted[i] = a[(i + half) % n];
  a.set(shifted);
  return a;
}

/**
 * In-place 2D FFT over a row-major (rows × cols) split array.
 * Transforms every row, then every column.
 */
export function fft2(re: Float64Array, im: Float64Array, rows: number, cols: number, inverse = false): void {
  if (re.length !== rows * cols || im.length !== rows * cols) {
    throw new Error(`fft2: expected ${rows * cols} elements, got ${re.length}`);
  }
  const op = inverse ? ifft : fft;

  const rowRe = new Float64Array(cols);
  const rowIm = new Float64Array(cols);
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    rowRe.set(re.subarray(off, off + cols));
    rowIm.set(im.subarray(off, off + cols));
    op(rowRe, rowIm);
    re.set(rowRe, off);
    im.set(rowIm, off);
  }

  const colRe = new Float64Array(rows);
  const colIm = new Float64Array(rows);
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      colRe[r] = re[r * cols + c];
      colIm[r] = im[r * cols + c];
    }
    op(colRe, colIm);
    for (let r = 0; r < rows; r++) {
      re[r * cols + c] = colRe[r];
      im[r * cols + c] = colIm[r];
    }
  }
}

/** Real-input forward transform, returning fresh buffers. */
export function fftReal(signal: ArrayLike<number>): ComplexArray {
  const n = signal.length;
  const re = new Float64Array(n);
  for (let i = 0; i < n; i++) re[i] = signal[i];
  const im = new Float64Array(n);
  fft(re, im);
  return { re, im, length: n };
}

/** Power spectrum |X[k]|² of a real signal. */
export function powerSpectrum(signal: ArrayLike<number>): Float64Array {
  const spec = fftReal(signal);
  return magnitudeSquared(spec);
}

/** Linear convolution of two real sequences, via zero-padded FFT. */
export function convolveReal(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const outLen = a.length + b.length - 1;
  const m = nextPowerOfTwo(outLen);

  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  for (let i = 0; i < a.length; i++) ar[i] = a[i];
  for (let i = 0; i < b.length; i++) br[i] = b[i];

  fft(ar, ai);
  fft(br, bi);
  for (let i = 0; i < m; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    const im2 = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
    ai[i] = im2;
  }
  ifft(ar, ai);

  return ar.slice(0, outLen);
}
