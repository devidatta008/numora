/**
 * Numora — dense and tridiagonal linear algebra.
 *
 * Everything here is allocation-light and dependency-free: the circuit solver
 * (Modified Nodal Analysis), the Crank–Nicolson diffusion step, the
 * finite-difference Schrödinger eigensolver and the normal-mode solver all
 * route through these routines, so they run inside the animation loop.
 *
 * Conventions
 * -----------
 * - A `Matrix` is a row-major array of rows. Callers own their arrays; nothing
 *   here mutates an input unless the name says `InPlace`.
 * - Singular systems return `NaN`-filled vectors rather than throwing, so a
 *   generated spec with a degenerate circuit degrades to a blank readout
 *   instead of killing the frame loop.
 * - Symmetric eigenproblems return eigenvalues in ascending order, with
 *   `vectors[i]` the unit eigenvector for `values[i]` (row-major, i.e. vectors
 *   are rows, not columns — that is what render code wants).
 */

export type Matrix = number[][];
export type Vector = number[];

/** Machine epsilon for f64, used as the relative pivot-degeneracy threshold. */
const EPS = 2.220446049250313e-16;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

export function zerosMatrix(rows: number, cols: number = rows): Matrix {
  const m: Matrix = new Array(rows);
  for (let i = 0; i < rows; i++) m[i] = new Array<number>(cols).fill(0);
  return m;
}

export function identityMatrix(n: number): Matrix {
  const m = zerosMatrix(n, n);
  for (let i = 0; i < n; i++) m[i][i] = 1;
  return m;
}

export function cloneMatrix(a: Matrix): Matrix {
  return a.map((row) => [...row]);
}

export function transpose(a: Matrix): Matrix {
  const rows = a.length;
  const cols = rows === 0 ? 0 : a[0].length;
  const t = zerosMatrix(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) t[j][i] = a[i][j];
  }
  return t;
}

export function matVec(a: Matrix, x: Vector): Vector {
  const rows = a.length;
  const out = new Array<number>(rows).fill(0);
  for (let i = 0; i < rows; i++) {
    const row = a[i];
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}

export function matMul(a: Matrix, b: Matrix): Matrix {
  const rows = a.length;
  const inner = b.length;
  const cols = inner === 0 ? 0 : b[0].length;
  const out = zerosMatrix(rows, cols);
  for (let i = 0; i < rows; i++) {
    const ai = a[i];
    const oi = out[i];
    for (let k = 0; k < inner; k++) {
      const aik = ai[k];
      if (aik === 0) continue;
      const bk = b[k];
      for (let j = 0; j < cols; j++) oi[j] += aik * bk[j];
    }
  }
  return out;
}

export function dotVec(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm2(a: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

/** Largest absolute entry — the scale a residual should be compared against. */
export function maxAbs(a: Vector): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]);
    if (v > m) m = v;
  }
  return m;
}

// ---------------------------------------------------------------------------
// LU decomposition with partial pivoting
// ---------------------------------------------------------------------------

export interface LUDecomposition {
  /** Combined factors: strictly-lower holds L (unit diagonal implied), rest U. */
  lu: Matrix;
  /** Row permutation: row `i` of `lu` came from row `piv[i]` of the input. */
  piv: number[];
  /** Determinant sign contributed by the row swaps (+1 or −1). */
  sign: number;
  singular: boolean;
  n: number;
}

/**
 * Doolittle LU with partial pivoting. O(n³/3).
 *
 * A pivot is treated as zero when it is negligible against the largest entry
 * of the whole matrix, not against 0 — an absolute test would call a correctly
 * scaled but tiny system singular.
 */
export function luDecompose(a: Matrix): LUDecomposition {
  const n = a.length;
  const lu = cloneMatrix(a);
  const piv = Array.from({ length: n }, (_, i) => i);
  let sign = 1;
  let singular = false;

  let scale = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = Math.abs(lu[i][j]);
      if (v > scale) scale = v;
    }
  }
  const tol = scale * n * EPS;

  for (let k = 0; k < n; k++) {
    let p = k;
    let best = Math.abs(lu[k][k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(lu[i][k]);
      if (v > best) {
        best = v;
        p = i;
      }
    }
    if (best <= tol) {
      singular = true;
      continue;
    }
    if (p !== k) {
      const tmpRow = lu[p];
      lu[p] = lu[k];
      lu[k] = tmpRow;
      const tmpIdx = piv[p];
      piv[p] = piv[k];
      piv[k] = tmpIdx;
      sign = -sign;
    }
    const pivot = lu[k][k];
    for (let i = k + 1; i < n; i++) {
      const f = lu[i][k] / pivot;
      lu[i][k] = f;
      if (f === 0) continue;
      for (let j = k + 1; j < n; j++) lu[i][j] -= f * lu[k][j];
    }
  }

  return { lu, piv, sign, singular, n };
}

/** Back/forward substitution against a previously computed factorisation. */
export function luSolve(d: LUDecomposition, b: Vector): Vector {
  const { lu, piv, n, singular } = d;
  if (singular) return new Array<number>(n).fill(NaN);

  const x = new Array<number>(n);
  for (let i = 0; i < n; i++) x[i] = b[piv[i]];
  for (let i = 1; i < n; i++) {
    let s = x[i];
    const row = lu[i];
    for (let j = 0; j < i; j++) s -= row[j] * x[j];
    x[i] = s;
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    const row = lu[i];
    for (let j = i + 1; j < n; j++) s -= row[j] * x[j];
    x[i] = s / row[i];
  }
  return x;
}

/** Solve `A x = b`. Returns a NaN vector when `A` is singular. */
export function solveLinearSystem(a: Matrix, b: Vector): Vector {
  return luSolve(luDecompose(a), b);
}

export function determinant(a: Matrix): number {
  const d = luDecompose(a);
  if (d.singular) return 0;
  let det = d.sign;
  for (let i = 0; i < d.n; i++) det *= d.lu[i][i];
  return det;
}

/** Matrix inverse via n back-substitutions. Returns null when singular. */
export function inverse(a: Matrix): Matrix | null {
  const d = luDecompose(a);
  if (d.singular) return null;
  const n = d.n;
  const inv = zerosMatrix(n, n);
  const e = new Array<number>(n).fill(0);
  for (let col = 0; col < n; col++) {
    e.fill(0);
    e[col] = 1;
    const x = luSolve(d, e);
    for (let i = 0; i < n; i++) inv[i][col] = x[i];
  }
  return inv;
}

/**
 * Iteratively refine an LU solution. One pass typically recovers the digits
 * lost to a poorly conditioned matrix, which the MNA solver needs when a
 * circuit mixes megaohms with milliohms.
 */
export function refineSolution(a: Matrix, b: Vector, x: Vector, passes: number = 1): Vector {
  const d = luDecompose(a);
  if (d.singular) return x;
  const cur = [...x];
  for (let p = 0; p < passes; p++) {
    const ax = matVec(a, cur);
    const residual = b.map((bi, i) => bi - ax[i]);
    const delta = luSolve(d, residual);
    for (let i = 0; i < cur.length; i++) cur[i] += delta[i];
  }
  return cur;
}

// ---------------------------------------------------------------------------
// Tridiagonal systems (Thomas algorithm)
// ---------------------------------------------------------------------------

/**
 * Solve a tridiagonal system in O(n).
 *
 * All four arrays have length n; `sub[0]` and `sup[n-1]` are ignored, which
 * lets a caller build them straight from a finite-difference stencil without
 * off-by-one slicing.
 *
 * No pivoting — valid for the diagonally dominant systems that arise from
 * Crank–Nicolson and from `(T − λI)` inverse iteration. A zero pivot yields a
 * NaN vector rather than an exception.
 */
export function solveTridiagonal(sub: Vector, diag: Vector, sup: Vector, rhs: Vector): Vector {
  const n = diag.length;
  if (n === 0) return [];
  if (n === 1) return [diag[0] === 0 ? NaN : rhs[0] / diag[0]];

  const c = new Array<number>(n).fill(0);
  const d = new Array<number>(n).fill(0);

  let denom = diag[0];
  if (denom === 0) return new Array<number>(n).fill(NaN);
  c[0] = sup[0] / denom;
  d[0] = rhs[0] / denom;

  for (let i = 1; i < n; i++) {
    denom = diag[i] - sub[i] * c[i - 1];
    if (denom === 0) return new Array<number>(n).fill(NaN);
    if (i < n - 1) c[i] = sup[i] / denom;
    d[i] = (rhs[i] - sub[i] * d[i - 1]) / denom;
  }

  const x = new Array<number>(n);
  x[n - 1] = d[n - 1];
  for (let i = n - 2; i >= 0; i--) x[i] = d[i] - c[i] * x[i + 1];
  return x;
}

/**
 * Solve a cyclic (periodic) tridiagonal system via the Sherman–Morrison
 * correction — the periodic-boundary counterpart of the Thomas algorithm.
 *
 * `corner` is the value at both A[0][n-1] and A[n-1][0].
 */
export function solveCyclicTridiagonal(
  sub: Vector,
  diag: Vector,
  sup: Vector,
  rhs: Vector,
  corner: number,
): Vector {
  const n = diag.length;
  if (n < 3) return solveTridiagonal(sub, diag, sup, rhs);

  const alpha = corner;
  const beta = corner;
  const gamma = -diag[0] || 1;

  const modDiag = [...diag];
  modDiag[0] = diag[0] - gamma;
  modDiag[n - 1] = diag[n - 1] - (alpha * beta) / gamma;

  const y = solveTridiagonal(sub, modDiag, sup, rhs);
  const u = new Array<number>(n).fill(0);
  u[0] = gamma;
  u[n - 1] = alpha;
  const z = solveTridiagonal(sub, modDiag, sup, u);

  const denom = 1 + z[0] + (beta * z[n - 1]) / gamma;
  if (denom === 0) return new Array<number>(n).fill(NaN);
  const fact = (y[0] + (beta * y[n - 1]) / gamma) / denom;
  return y.map((yi, i) => yi - fact * z[i]);
}

// ---------------------------------------------------------------------------
// Symmetric eigenproblems — dense (Jacobi)
// ---------------------------------------------------------------------------

export interface EigenResult {
  /** Ascending eigenvalues. */
  values: Vector;
  /** `vectors[i]` is the unit eigenvector belonging to `values[i]`. */
  vectors: Matrix;
  /** True when the sweeps converged below tolerance. */
  converged: boolean;
  sweeps: number;
}

/**
 * Cyclic Jacobi rotations for a real symmetric matrix. Quadratically
 * convergent and accurate for the small dense matrices normal-mode analysis
 * produces; O(n³) per sweep, so prefer `tridiagonalEigen` above ~100×100.
 *
 * Only the upper triangle of `a` is read, so a caller may pass a matrix whose
 * lower half is unfilled.
 */
export function jacobiEigen(a: Matrix, maxSweeps: number = 100): EigenResult {
  const n = a.length;
  if (n === 0) return { values: [], vectors: [], converged: true, sweeps: 0 };

  // Work on a full symmetric copy taken from the upper triangle.
  const m = zerosMatrix(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      m[i][j] = a[i][j];
      m[j][i] = a[i][j];
    }
  }
  const v = identityMatrix(n);

  let scale = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) scale = Math.max(scale, Math.abs(m[i][j]));
  }
  const tol = (scale === 0 ? 1 : scale) * EPS * 16;

  let sweeps = 0;
  let converged = n === 1;
  for (; sweeps < maxSweeps && !converged; sweeps++) {
    let off = 0;
    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 1; j < n; j++) off += Math.abs(m[i][j]);
    }
    if (off <= tol) {
      converged = true;
      break;
    }

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = m[p][q];
        if (Math.abs(apq) <= tol * 1e-2) continue;

        // Choose the rotation that zeroes m[p][q]; `t` is tan(theta), computed
        // in the numerically stable branch to avoid cancellation.
        const theta = (m[q][q] - m[p][p]) / (2 * apq);
        const t =
          theta >= 0
            ? 1 / (theta + Math.sqrt(1 + theta * theta))
            : 1 / (theta - Math.sqrt(1 + theta * theta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        const tau = s / (1 + c);

        const app = m[p][p];
        const aqq = m[q][q];
        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0;
        m[q][p] = 0;

        for (let i = 0; i < n; i++) {
          if (i === p || i === q) continue;
          const aip = m[i][p];
          const aiq = m[i][q];
          m[i][p] = aip - s * (aiq + tau * aip);
          m[p][i] = m[i][p];
          m[i][q] = aiq + s * (aip - tau * aiq);
          m[q][i] = m[i][q];
        }
        for (let i = 0; i < n; i++) {
          const vip = v[i][p];
          const viq = v[i][q];
          v[i][p] = vip - s * (viq + tau * vip);
          v[i][q] = viq + s * (vip - tau * viq);
        }
      }
    }
  }

  const values = Array.from({ length: n }, (_, i) => m[i][i]);
  const order = Array.from({ length: n }, (_, i) => i).sort((x, y) => values[x] - values[y]);
  const sortedValues = order.map((i) => values[i]);
  // v holds eigenvectors as columns; emit them as rows and fix the sign so the
  // largest-magnitude component is positive (otherwise plots flip arbitrarily).
  const vectors = order.map((col) => {
    const vec = Array.from({ length: n }, (_, row) => v[row][col]);
    let peak = 0;
    for (const x of vec) {
      if (Math.abs(x) > Math.abs(peak)) peak = x;
    }
    return peak < 0 ? vec.map((x) => -x) : vec;
  });

  return { values: sortedValues, vectors, converged, sweeps };
}

/**
 * Generalised symmetric eigenproblem `K x = λ M x` for a diagonal, positive
 * mass matrix — the normal-mode form of a coupled-oscillator system.
 *
 * Solved by the mass-weighted substitution `y = M^{1/2} x`, which keeps the
 * transformed problem symmetric (unlike inverting M outright).
 */
export function generalizedSymmetricEigen(k: Matrix, massDiagonal: Vector): EigenResult {
  const n = k.length;
  const invSqrt = massDiagonal.map((m) => (m > 0 ? 1 / Math.sqrt(m) : NaN));
  const scaled = zerosMatrix(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) scaled[i][j] = k[i][j] * invSqrt[i] * invSqrt[j];
  }
  const res = jacobiEigen(scaled);
  // Undo the substitution and renormalise in the physical coordinates.
  const vectors = res.vectors.map((y) => {
    const x = y.map((yi, i) => yi * invSqrt[i]);
    const nrm = norm2(x);
    return nrm > 0 ? x.map((xi) => xi / nrm) : x;
  });
  return { ...res, vectors };
}

// ---------------------------------------------------------------------------
// Symmetric tridiagonal eigenproblems — Sturm bisection + inverse iteration
// ---------------------------------------------------------------------------

/**
 * Number of eigenvalues of the symmetric tridiagonal `(diag, offDiag)` that are
 * strictly less than `lambda`, via the Sturm sequence of leading-minor ratios.
 *
 * `offDiag` has length n with `offDiag[0]` ignored, matching
 * `solveTridiagonal`'s `sub`.
 */
export function sturmCount(diag: Vector, offDiag: Vector, lambda: number): number {
  const n = diag.length;
  let count = 0;
  let d = diag[0] - lambda;
  if (d < 0) count++;
  for (let i = 1; i < n; i++) {
    // A vanishing ratio is replaced by a tiny value of the same sign; this is
    // the standard regularisation and preserves the sign count.
    if (d === 0) d = EPS * (Math.abs(offDiag[i]) + 1);
    d = diag[i] - lambda - (offDiag[i] * offDiag[i]) / d;
    if (d < 0) count++;
  }
  return count;
}

/** Gershgorin interval containing the whole spectrum. */
function gershgorinBounds(diag: Vector, offDiag: Vector): [number, number] {
  const n = diag.length;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const left = i > 0 ? Math.abs(offDiag[i]) : 0;
    const right = i < n - 1 ? Math.abs(offDiag[i + 1]) : 0;
    const radius = left + right;
    lo = Math.min(lo, diag[i] - radius);
    hi = Math.max(hi, diag[i] + radius);
  }
  // Widen slightly so a bisection bracket never sits exactly on an eigenvalue.
  const pad = (hi - lo) * 1e-9 + EPS;
  return [lo - pad, hi + pad];
}

/**
 * The `index`-th eigenvalue (0-based, ascending) of a symmetric tridiagonal
 * matrix, by bisection on the Sturm count. O(n) per bisection step.
 */
export function tridiagonalEigenvalue(diag: Vector, offDiag: Vector, index: number): number {
  const n = diag.length;
  if (index < 0 || index >= n) return NaN;
  let [lo, hi] = gershgorinBounds(diag, offDiag);
  const tol = (Math.abs(lo) + Math.abs(hi)) * EPS * 4 + Number.MIN_VALUE;

  for (let iter = 0; iter < 200 && hi - lo > tol; iter++) {
    const mid = 0.5 * (lo + hi);
    if (mid === lo || mid === hi) break;
    // Sturm count > index means the target eigenvalue lies below mid.
    if (sturmCount(diag, offDiag, mid) > index) hi = mid;
    else lo = mid;
  }
  return 0.5 * (lo + hi);
}

/**
 * Unit eigenvector for an eigenvalue of a symmetric tridiagonal matrix, by
 * inverse iteration on `(T − λI)`.
 *
 * λ is deliberately perturbed off the exact eigenvalue: an exact shift makes
 * `T − λI` singular and the Thomas solve would divide by zero, while a shift
 * this close still converges in one or two iterations.
 */
export function tridiagonalEigenvector(diag: Vector, offDiag: Vector, lambda: number): Vector {
  const n = diag.length;
  if (n === 0) return [];
  if (n === 1) return [1];

  let scale = 0;
  for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(diag[i]), Math.abs(offDiag[i]));
  const shift = lambda + (scale === 0 ? EPS : scale * EPS * 64);

  const sub = offDiag.map((v, i) => (i === 0 ? 0 : v));
  const d = diag.map((v) => v - shift);
  const sup = offDiag.map((_, i) => (i === n - 1 ? 0 : offDiag[i + 1]));

  // Start from a deterministic non-symmetric seed: a constant vector is
  // orthogonal to every odd-parity eigenvector of a symmetric well.
  let x = Array.from({ length: n }, (_, i) => Math.sin((Math.PI * (i + 1)) / (n + 1)) + 0.5);

  for (let iter = 0; iter < 8; iter++) {
    const y = solveTridiagonal(sub, d, sup, x);
    const nrm = norm2(y);
    if (!Number.isFinite(nrm) || nrm === 0) break;
    const next = y.map((v) => v / nrm);
    // Converged when the direction stops changing (sign-insensitive).
    let dot = 0;
    for (let i = 0; i < n; i++) dot += next[i] * x[i];
    x = next;
    if (Math.abs(Math.abs(dot) - 1) < 1e-12) break;
  }

  const nrm = norm2(x);
  if (nrm > 0) x = x.map((v) => v / nrm);
  let peak = 0;
  for (const v of x) {
    if (Math.abs(v) > Math.abs(peak)) peak = v;
  }
  return peak < 0 ? x.map((v) => -v) : x;
}

/**
 * Lowest `count` eigenpairs of a symmetric tridiagonal matrix.
 *
 * This is the workhorse behind finite-difference bound states: for a grid of a
 * few hundred points it costs O(count · n) rather than the O(n³) a dense
 * eigensolver would spend to produce eigenpairs nobody plots.
 */
export function tridiagonalEigen(diag: Vector, offDiag: Vector, count: number): EigenResult {
  const n = diag.length;
  const k = Math.max(0, Math.min(count, n));
  const values: Vector = new Array(k);
  const vectors: Matrix = new Array(k);
  for (let i = 0; i < k; i++) {
    values[i] = tridiagonalEigenvalue(diag, offDiag, i);
    vectors[i] = tridiagonalEigenvector(diag, offDiag, values[i]);
  }
  return { values, vectors, converged: true, sweeps: 0 };
}
