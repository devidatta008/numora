/**
 * Linear algebra correctness.
 *
 * Every eigen result is checked against the defining property `A x = λ x`
 * rather than against hard-coded numbers, so the tests stay meaningful if an
 * algorithm is swapped out. Analytic spectra are used where one exists.
 */

import { describe, it, expect } from 'vitest';
import {
  zerosMatrix,
  identityMatrix,
  transpose,
  matVec,
  matMul,
  dotVec,
  norm2,
  maxAbs,
  luDecompose,
  luSolve,
  solveLinearSystem,
  determinant,
  inverse,
  refineSolution,
  solveTridiagonal,
  solveCyclicTridiagonal,
  jacobiEigen,
  generalizedSymmetricEigen,
  sturmCount,
  tridiagonalEigenvalue,
  tridiagonalEigenvector,
  tridiagonalEigen,
} from '../linalg';
import type { Matrix, Vector } from '../linalg';

/** Largest |Ax − λx| over a claimed eigenpair. */
function eigenResidual(a: Matrix, lambda: number, x: Vector): number {
  const ax = matVec(a, x);
  return maxAbs(ax.map((v, i) => v - lambda * x[i]));
}

/** Dense matrix for the symmetric tridiagonal (diag, offDiag) convention. */
function denseFromTridiagonal(diag: Vector, offDiag: Vector): Matrix {
  const n = diag.length;
  const a = zerosMatrix(n, n);
  for (let i = 0; i < n; i++) {
    a[i][i] = diag[i];
    if (i > 0) {
      a[i][i - 1] = offDiag[i];
      a[i - 1][i] = offDiag[i];
    }
  }
  return a;
}

describe('matrix helpers', () => {
  it('builds, transposes and multiplies', () => {
    expect(identityMatrix(2)).toEqual([[1, 0], [0, 1]]);
    expect(transpose([[1, 2, 3], [4, 5, 6]])).toEqual([[1, 4], [2, 5], [3, 6]]);
    expect(matMul([[1, 2], [3, 4]], identityMatrix(2))).toEqual([[1, 2], [3, 4]]);
    expect(matMul([[1, 2], [3, 4]], [[0, 1], [1, 0]])).toEqual([[2, 1], [4, 3]]);
    expect(matVec([[1, 2], [3, 4]], [1, 1])).toEqual([3, 7]);
    expect(dotVec([1, 2], [3, 4])).toBe(11);
    expect(norm2([3, 4])).toBe(5);
    expect(maxAbs([1, -7, 3])).toBe(7);
  });
});

describe('LU decomposition', () => {
  it('solves a well-conditioned system exactly enough', () => {
    const a: Matrix = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]];
    const x = solveLinearSystem(a, [8, -11, -3]);
    expect(x[0]).toBeCloseTo(2, 10);
    expect(x[1]).toBeCloseTo(3, 10);
    expect(x[2]).toBeCloseTo(-1, 10);
  });

  it('reproduces PA = LU', () => {
    const a: Matrix = [[0, 5, 22 / 3], [4, 2, 1], [2, 7, 9]];
    const d = luDecompose(a);
    const n = 3;
    // Rebuild L and U from the packed factors and multiply them back.
    const l = identityMatrix(n);
    const u = zerosMatrix(n, n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (j < i) l[i][j] = d.lu[i][j];
        else u[i][j] = d.lu[i][j];
      }
    }
    const lu = matMul(l, u);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) expect(lu[i][j]).toBeCloseTo(a[d.piv[i]][j], 10);
    }
  });

  it('pivots so a zero leading entry is not fatal', () => {
    const x = solveLinearSystem([[0, 1], [1, 0]], [2, 3]);
    expect(x).toEqual([3, 2]);
  });

  it('flags a singular matrix instead of returning garbage', () => {
    const d = luDecompose([[1, 2], [2, 4]]);
    expect(d.singular).toBe(true);
    expect(luSolve(d, [1, 2])[0]).toBeNaN();
    expect(determinant([[1, 2], [2, 4]])).toBe(0);
    expect(inverse([[1, 2], [2, 4]])).toBeNull();
  });

  it('computes determinants with the right sign', () => {
    expect(determinant([[1, 2], [3, 4]])).toBeCloseTo(-2, 12);
    expect(determinant(identityMatrix(4))).toBeCloseTo(1, 12);
    // One row swap must flip the sign.
    expect(determinant([[3, 4], [1, 2]])).toBeCloseTo(2, 12);
  });

  it('inverts so that A A⁻¹ = I', () => {
    const a: Matrix = [[4, 7, 2], [3, 6, 1], [2, 5, 3]];
    const inv = inverse(a)!;
    const p = matMul(a, inv);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) expect(p[i][j]).toBeCloseTo(i === j ? 1 : 0, 10);
    }
  });

  it('refines a deliberately perturbed solution back onto the true one', () => {
    const a: Matrix = [[10, 7, 8, 7], [7, 5, 6, 5], [8, 6, 10, 9], [7, 5, 9, 10]];
    const b = matVec(a, [1, 1, 1, 1]);
    const perturbed = [1.01, 0.98, 1.03, 0.97];
    const refined = refineSolution(a, b, perturbed, 2);
    for (const v of refined) expect(v).toBeCloseTo(1, 8);
  });
});

describe('tridiagonal solve', () => {
  it('agrees with the dense solver', () => {
    const diag = [4, 4, 4, 4, 4];
    const off = [0, -1, -1, -1, -1];
    const rhs = [1, 2, 3, 4, 5];
    const sub = off;
    const sup = [-1, -1, -1, -1, 0];
    const fast = solveTridiagonal(sub, diag, sup, rhs);
    const dense = solveLinearSystem(denseFromTridiagonal(diag, off), rhs);
    for (let i = 0; i < 5; i++) expect(fast[i]).toBeCloseTo(dense[i], 10);
  });

  it('handles the degenerate sizes', () => {
    expect(solveTridiagonal([], [], [], [])).toEqual([]);
    expect(solveTridiagonal([0], [2], [0], [6])).toEqual([3]);
    expect(solveTridiagonal([0], [0], [0], [6])[0]).toBeNaN();
  });

  it('returns NaN for a zero pivot rather than throwing', () => {
    const x = solveTridiagonal([0, 1, 1], [0, 1, 1], [1, 1, 0], [1, 1, 1]);
    expect(x[0]).toBeNaN();
  });

  it('solves a periodic system', () => {
    const n = 6;
    const diag = new Array(n).fill(4);
    const off = new Array(n).fill(-1);
    const corner = -1;
    const sub = off.map((v, i) => (i === 0 ? 0 : v));
    const sup = off.map((v, i) => (i === n - 1 ? 0 : v));
    const rhs = [1, 0, 2, 0, 3, 0];

    const x = solveCyclicTridiagonal(sub, diag, sup, rhs, corner);
    // Verify against the dense cyclic matrix.
    const dense = denseFromTridiagonal(diag, off.map((v, i) => (i === 0 ? 0 : v)));
    dense[0][n - 1] = corner;
    dense[n - 1][0] = corner;
    const ax = matVec(dense, x);
    for (let i = 0; i < n; i++) expect(ax[i]).toBeCloseTo(rhs[i], 9);
  });
});

describe('dense symmetric eigensolver', () => {
  it('diagonalises a 2×2 with a known spectrum', () => {
    const a: Matrix = [[2, 1], [1, 2]];
    const { values, vectors, converged } = jacobiEigen(a);
    expect(converged).toBe(true);
    expect(values[0]).toBeCloseTo(1, 12);
    expect(values[1]).toBeCloseTo(3, 12);
    expect(eigenResidual(a, values[0], vectors[0])).toBeLessThan(1e-12);
    expect(eigenResidual(a, values[1], vectors[1])).toBeLessThan(1e-12);
  });

  it('returns an already-diagonal matrix untouched and in order', () => {
    const { values } = jacobiEigen([[3, 0, 0], [0, 1, 0], [0, 0, 2]]);
    expect(values.map((v) => Math.round(v))).toEqual([1, 2, 3]);
  });

  it('produces an orthonormal eigenbasis', () => {
    const a: Matrix = [[4, 1, -2, 2], [1, 2, 0, 1], [-2, 0, 3, -2], [2, 1, -2, -1]];
    const { values, vectors } = jacobiEigen(a);
    for (let i = 0; i < 4; i++) {
      expect(norm2(vectors[i])).toBeCloseTo(1, 10);
      expect(eigenResidual(a, values[i], vectors[i])).toBeLessThan(1e-9);
      for (let j = i + 1; j < 4; j++) expect(dotVec(vectors[i], vectors[j])).toBeCloseTo(0, 9);
    }
    // The trace is invariant under an orthogonal similarity transform.
    expect(values.reduce((s, v) => s + v, 0)).toBeCloseTo(4 + 2 + 3 - 1, 9);
  });

  it('matches the analytic spectrum of a uniform spring chain', () => {
    // Free-free chain of n equal masses and springs: λ_k = 2k(1 − cos(πk/n)).
    const n = 5;
    const k = zerosMatrix(n, n);
    for (let i = 0; i < n; i++) {
      k[i][i] = i === 0 || i === n - 1 ? 1 : 2;
      if (i > 0) {
        k[i][i - 1] = -1;
        k[i - 1][i] = -1;
      }
    }
    const { values } = jacobiEigen(k);
    // A free chain has one zero mode: uniform translation costs no energy.
    expect(values[0]).toBeCloseTo(0, 12);
    const expected = Array.from({ length: n }, (_, j) => 2 * (1 - Math.cos((Math.PI * j) / n)));
    for (let j = 0; j < n; j++) expect(values[j]).toBeCloseTo(expected[j], 9);
  });

  it('handles the 1×1 and empty cases', () => {
    expect(jacobiEigen([[7]]).values).toEqual([7]);
    expect(jacobiEigen([]).values).toEqual([]);
  });

  it('solves the generalized problem K x = λ M x for unequal masses', () => {
    // Two masses joined by one spring, m1 = 1, m2 = 3, k = 1.
    // Modes: λ = 0 (translation) and λ = k(1/m1 + 1/m2) = 4/3.
    const k: Matrix = [[1, -1], [-1, 1]];
    const { values, vectors } = generalizedSymmetricEigen(k, [1, 3]);
    expect(values[0]).toBeCloseTo(0, 12);
    expect(values[1]).toBeCloseTo(4 / 3, 12);
    // The nonzero mode conserves momentum: m1 x1 + m2 x2 = 0.
    const [x1, x2] = vectors[1];
    expect(1 * x1 + 3 * x2).toBeCloseTo(0, 10);
    // The zero mode is pure translation.
    expect(Math.abs(vectors[0][0])).toBeCloseTo(Math.abs(vectors[0][1]), 10);
  });
});

describe('tridiagonal eigensolver', () => {
  // 1D Laplacian with Dirichlet ends: eigenvalues 2 − 2cos(πk/(n+1)).
  const n = 40;
  const diag = new Array(n).fill(2);
  const off = new Array(n).fill(-1);
  off[0] = 0;
  const analytic = Array.from(
    { length: n },
    (_, k) => 2 - 2 * Math.cos((Math.PI * (k + 1)) / (n + 1)),
  );

  it('counts eigenvalues below a threshold via the Sturm sequence', () => {
    expect(sturmCount(diag, off, -1)).toBe(0);
    expect(sturmCount(diag, off, 5)).toBe(n);
    // Exactly 3 analytic eigenvalues lie below the midpoint of λ₃ and λ₄.
    const cut = 0.5 * (analytic[2] + analytic[3]);
    expect(sturmCount(diag, off, cut)).toBe(3);
  });

  it('finds individual eigenvalues to full precision', () => {
    for (const k of [0, 1, 7, n - 1]) {
      expect(tridiagonalEigenvalue(diag, off, k)).toBeCloseTo(analytic[k], 10);
    }
    expect(tridiagonalEigenvalue(diag, off, -1)).toBeNaN();
    expect(tridiagonalEigenvalue(diag, off, n)).toBeNaN();
  });

  it('finds eigenvectors satisfying T x = λ x', () => {
    const dense = denseFromTridiagonal(diag, off);
    for (const k of [0, 1, 2, 5]) {
      const lambda = analytic[k];
      const v = tridiagonalEigenvector(diag, off, lambda);
      expect(norm2(v)).toBeCloseTo(1, 10);
      expect(eigenResidual(dense, lambda, v)).toBeLessThan(1e-7);
    }
  });

  it('recovers the sine-mode shape of the ground state', () => {
    const v = tridiagonalEigenvector(diag, off, analytic[0]);
    // Ground state of a box is a half sine: single-signed, peaked in the middle.
    const expected = Array.from({ length: n }, (_, i) => Math.sin((Math.PI * (i + 1)) / (n + 1)));
    const scale = norm2(expected);
    for (let i = 0; i < n; i++) expect(v[i]).toBeCloseTo(expected[i] / scale, 6);
  });

  it('returns the lowest k eigenpairs together, ascending and orthogonal', () => {
    const { values, vectors } = tridiagonalEigen(diag, off, 4);
    expect(values.length).toBe(4);
    for (let i = 0; i < 4; i++) {
      expect(values[i]).toBeCloseTo(analytic[i], 10);
      expect(norm2(vectors[i])).toBeCloseTo(1, 10);
      for (let j = i + 1; j < 4; j++) expect(dotVec(vectors[i], vectors[j])).toBeCloseTo(0, 6);
    }
  });

  it('clamps a request for more eigenpairs than the matrix has', () => {
    expect(tridiagonalEigen([1, 2], [0, 0], 10).values.length).toBe(2);
    expect(tridiagonalEigen([], [], 3).values).toEqual([]);
    expect(tridiagonalEigenvector([5], [0], 5)).toEqual([1]);
  });
});
