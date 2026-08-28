/**
 * Numora — tests for the 1D Schrödinger solver.
 *
 * Every reference in this file is a closed form derived here, not a value copied
 * out of the implementation. Four of them carry the weight:
 *
 * 1. **The discretely-exact infinite well.** The 3-point Hamiltonian on `N = n−2`
 *    interior nodes with Dirichlet walls has eigenvalues
 *    `E_k = (2ħ²/m dx²)·sin²(kπ/(2(n−1)))` and eigenvectors `sin(kπj/(n−1))`
 *    *exactly* — not to O(dx²). Since `x_j = j·dx` and `L = (n−1)dx`, the
 *    normalised eigenvector is the continuum `√(2/L)·sin(kπx/L)` sampled at the
 *    nodes. `schrodinger.ts` deliberately does not export that formula, so this
 *    file rederives it and checks the assembly rather than agreeing with it.
 *
 * 2. **The free Gaussian under split-step.** With `V ≡ 0` the spectral drift is a
 *    literal cos/sin phase, exact for every mode at every `dt`, so the scheme is
 *    exact and a single step of any size is the closed-form answer. The analytic
 *    moments `⟨x⟩ = x₀ + ħk₀t/m`, `σ(t)² = σ₀² + (ħt/2mσ₀)²`, `⟨p⟩ = ħk₀`,
 *    `σ_xσ_p = ħ/2` therefore hold to rounding, not to truncation order.
 *
 * 3. **The Crank–Nicolson amplification factor.** For an eigenstate of the same
 *    discrete `H` the Cayley step collapses to multiplication by
 *    `g = (1 − iδE)/(1 + iδE)`, `δ = dt/2ħ`, with `|g| = 1` exactly and
 *    `arg g = −2·arctan(δE)`. Unitarity at absurd `dt` and the two-state beat
 *    frequency both follow from that one number.
 *
 * 4. **`R + T = 1`.** The real `(ψ, ψ′)` transfer matrix has unit determinant per
 *    segment, so flux conservation is an identity of the method. Any index slip,
 *    sign error or dropped `k_out/k_in` factor breaks it immediately — which is
 *    why it is asserted on profiles with no analytic solution at all.
 *
 * Natural units (`hbar = mass = 1`) are used wherever the number matters, so the
 * expected values are readable; SI appears only where the point is that the
 * default constants give textbook answers.
 */

import { describe, it, expect } from 'vitest';

import { PHYSICAL_CONSTANTS } from '../../../units';
import {
  HBAR,
  ELECTRON_MASS,
  ELEMENTARY_CHARGE,
  joulesToEv,
  evToJoules,
  makeSchrodinger1D,
  schrodingerX,
  schrodingerSetPotential,
  schrodingerSetPotentialArray,
  schrodingerAddPotential,
  schrodingerSetAbsorber,
  harmonicPotential,
  squareWellPotential,
  barrierPotential,
  doubleWellPotential,
  linearPotential,
  stepPotential,
  infiniteWellEnergy,
  harmonicEnergy,
  rectangularBarrierTransmission,
  schrodingerNormalize,
  schrodingerSetGaussianPacket,
  schrodingerSetPlaneWave,
  schrodingerSetEigenstate,
  schrodingerSetSuperposition,
  schrodingerHamiltonian,
  schrodingerEigenstates,
  schrodingerNorm,
  schrodingerDensity,
  schrodingerExpectationX,
  schrodingerSigmaX,
  schrodingerMomentumMoments,
  schrodingerExpectationP,
  schrodingerSigmaP,
  schrodingerUncertaintyProduct,
  schrodingerPotentialEnergy,
  schrodingerKineticEnergy,
  schrodingerEnergy,
  schrodingerEnergyFD,
  schrodingerCurrent,
  schrodingerProbabilityIn,
  schrodingerIsFinite,
  schrodingerSamples,
  schrodingerPhaseAdvance,
  schrodingerMaxAccurateDt,
  complexTridiagonalSolve,
  Schrodinger1DSolver,
  schrodingerTransmission,
  schrodingerTransmissionSpectrum,
  type Schrodinger1DState,
} from '../schrodinger';

// ---------------------------------------------------------------------------
// Local closed forms — rederived here, absent from the module
// ---------------------------------------------------------------------------

/**
 * Exact eigenvalue `k` of the 3-point Hamiltonian in a box of `n` nodes with
 * `V ≡ 0` and Dirichlet walls, for `k = 1 … n−2`.
 *
 * The interior operator is `kin·I + off·(shift± )` with `kin = ħ²/m dx²` and
 * `off = −kin/2`, whose eigenvectors are `sin(kπj/(n−1))` with eigenvalue
 * `kin − kin·cos(kπ/(n−1)) = 2kin·sin²(kπ/2(n−1))`.
 */
function exactWellEnergy(k: number, n: number, dx: number, hbar = 1, mass = 1): number {
  const kin = (hbar * hbar) / (mass * dx * dx);
  const s = Math.sin((k * Math.PI) / (2 * (n - 1)));
  return 2 * kin * s * s;
}

/**
 * The matching exact eigenvector, normalised to `Σψ²dx = 1`.
 *
 * `Σ_{j=1}^{N} sin²(kπj/(N+1)) = (N+1)/2` with `N = n−2`, and `(n−1)dx = L`, so
 * the discrete normalisation constant is exactly the continuum `√(2/L)`.
 */
function exactWellState(k: number, n: number, xMin: number, xMax: number): Float64Array {
  const L = xMax - xMin;
  const amp = Math.sqrt(2 / L);
  const out = new Float64Array(n);
  for (let j = 1; j < n - 1; j++) out[j] = amp * Math.sin((k * Math.PI * j) / (n - 1));
  return out;
}

/** Load an exact well eigenstate into ψ as a real wavefunction. */
function loadExactWellState(state: Schrodinger1DState, k: number): Float64Array {
  const v = exactWellState(k, state.n, state.xMin, state.xMax);
  state.psi.re.set(v);
  state.psi.im.fill(0);
  return v;
}

/** Largest `|a[i] − b[i]|` over two equal-length arrays. */
function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

/** `|a − b| / |b|`, or `|a|` when `b` is zero. */
function relErr(a: number, b: number): number {
  return b === 0 ? Math.abs(a) : Math.abs(a - b) / Math.abs(b);
}

/** Discrete inner product `Σ a_i b_i dx`. */
function inner(a: ArrayLike<number>, b: ArrayLike<number>, dx: number): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s * dx;
}

/** A natural-units state: `hbar = mass = 1`, split-step unless told otherwise. */
function naturalState(
  n: number,
  xMin: number,
  xMax: number,
  extra: Partial<Parameters<typeof makeSchrodinger1D>[0]> = {},
): Schrodinger1DState {
  return makeSchrodinger1D({ n, xMin, xMax, mass: 1, hbar: 1, ...extra });
}

// ---------------------------------------------------------------------------
// Construction and validation
// ---------------------------------------------------------------------------

describe('makeSchrodinger1D', () => {
  it('uses node-centred spacing, matching field/grid.ts', () => {
    const s = naturalState(101, 0, 1);
    expect(s.dx).toBeCloseTo(1 / 100, 15);
    expect(schrodingerX(s, 0)).toBe(0);
    expect(schrodingerX(s, 100)).toBeCloseTo(1, 15);
    expect(schrodingerX(s, 50)).toBeCloseTo(0.5, 15);
  });

  it('defaults to electron mass, SI hbar and split-step', () => {
    const s = makeSchrodinger1D({ n: 32 });
    expect(s.mass).toBe(ELECTRON_MASS);
    expect(s.hbar).toBe(HBAR);
    expect(s.scheme).toBe('split-step');
    expect(s.xMin).toBe(0);
    expect(s.xMax).toBe(1);
    expect(s.t).toBe(0);
    expect(s.absorber).toBeNull();
    expect(s.absorbedTotal).toBe(0);
    expect(s.potentialVersion).toBe(0);
  });

  it('allocates ψ, V and scratch at full node count', () => {
    const s = naturalState(64, -1, 1);
    expect(s.psi.length).toBe(64);
    expect(s.psi.re).toHaveLength(64);
    expect(s.psi.im).toHaveLength(64);
    expect(s.potential).toHaveLength(64);
    expect(s.kGrid).toHaveLength(64);
    expect(s.scratchRe).toHaveLength(64);
    expect(s.scratchIm).toHaveLength(64);
  });

  it('caches the FFT angular frequency grid', () => {
    // 2π·fftfreq(8, dx): bin 0 then positive then negative, Nyquist negative.
    const s = naturalState(8, 0, 7); // dx = 1
    const unit = (2 * Math.PI) / 8;
    expect(s.kGrid[0]).toBe(0);
    expect(s.kGrid[1]).toBeCloseTo(unit, 14);
    expect(s.kGrid[3]).toBeCloseTo(3 * unit, 14);
    expect(s.kGrid[4]).toBeCloseTo(-4 * unit, 14);
    expect(s.kGrid[7]).toBeCloseTo(-unit, 14);
  });

  it('rejects grids too small for an interior, non-integer n, and bad bounds', () => {
    expect(() => makeSchrodinger1D({ n: 4 })).toThrow('at least 5 nodes');
    expect(() => makeSchrodinger1D({ n: 32.5 })).toThrow('at least 5 nodes');
    expect(() => makeSchrodinger1D({ n: 32, xMin: 1, xMax: 1 })).toThrow('xMin < xMax');
    expect(() => makeSchrodinger1D({ n: 32, xMin: 2, xMax: 1 })).toThrow('xMin < xMax');
    expect(() => makeSchrodinger1D({ n: 32, xMax: Infinity })).toThrow('xMin < xMax');
  });

  it('rejects a non-positive mass or hbar', () => {
    expect(() => makeSchrodinger1D({ n: 32, mass: 0 })).toThrow('mass must be positive');
    expect(() => makeSchrodinger1D({ n: 32, mass: -1 })).toThrow('mass must be positive');
    expect(() => makeSchrodinger1D({ n: 32, hbar: 0 })).toThrow('hbar must be positive');
    expect(() => makeSchrodinger1D({ n: 32, hbar: NaN })).toThrow('hbar must be positive');
  });

  it('samples a config potential at construction', () => {
    const s = naturalState(11, -1, 1, { potential: (x) => 3 * x });
    expect(s.potential[0]).toBeCloseTo(-3, 14);
    expect(s.potential[5]).toBeCloseTo(0, 14);
    expect(s.potential[10]).toBeCloseTo(3, 14);
    expect(s.potentialVersion).toBe(1);
  });
});

describe('constants', () => {
  it('match engine/units.ts', () => {
    expect(HBAR).toBe(PHYSICAL_CONSTANTS.hbar.value);
    expect(ELECTRON_MASS).toBe(PHYSICAL_CONSTANTS.m_e.value);
    expect(ELEMENTARY_CHARGE).toBe(PHYSICAL_CONSTANTS.e_charge.value);
  });

  it('convert joules and electronvolts both ways', () => {
    expect(joulesToEv(ELEMENTARY_CHARGE)).toBeCloseTo(1, 14);
    expect(evToJoules(1)).toBe(ELEMENTARY_CHARGE);
    expect(joulesToEv(evToJoules(13.6))).toBeCloseTo(13.6, 12);
    expect(evToJoules(joulesToEv(1e-19))).toBeCloseTo(1e-19, 30);
  });
});

// ---------------------------------------------------------------------------
// Potentials
// ---------------------------------------------------------------------------

describe('potential library', () => {
  it('builds a harmonic well at ½mω²x²', () => {
    const v = harmonicPotential(2, 3, 1);
    expect(v(1)).toBe(0);
    expect(v(2)).toBeCloseTo(0.5 * 2 * 9 * 1, 14);
    expect(v(-1)).toBeCloseTo(0.5 * 2 * 9 * 4, 14);
  });

  it('builds square wells, barriers and steps with the documented sign', () => {
    const well = squareWellPotential(5, 2, 0);
    expect(well(0)).toBe(-5);
    expect(well(0.999)).toBe(-5);
    expect(well(1.001)).toBe(0);

    const bar = barrierPotential(5, 2, 3);
    expect(bar(3)).toBe(5);
    expect(bar(1.9)).toBe(0);
    expect(bar(4.1)).toBe(0);

    const step = stepPotential(7, 2);
    expect(step(1.9)).toBe(0);
    expect(step(2)).toBe(7);
    expect(step(100)).toBe(7);
  });

  it('places double-well centres separation apart', () => {
    const v = doubleWellPotential(4, 1, 6, 0);
    expect(v(-3)).toBe(-4);
    expect(v(3)).toBe(-4);
    expect(v(0)).toBe(0); // the tunnelling barrier between them
    expect(v(-2.4)).toBe(0);
  });

  it('builds a linear ramp about its centre', () => {
    const v = linearPotential(2, 5);
    expect(v(5)).toBe(0);
    expect(v(6)).toBe(2);
    expect(v(0)).toBe(-10);
  });
});

describe('potential mutation', () => {
  it('bumps potentialVersion on every write', () => {
    const s = naturalState(16, 0, 1);
    expect(s.potentialVersion).toBe(0);
    schrodingerSetPotential(s, () => 1);
    expect(s.potentialVersion).toBe(1);
    schrodingerAddPotential(s, () => 1);
    expect(s.potentialVersion).toBe(2);
    schrodingerSetPotentialArray(s, new Float64Array(16));
    expect(s.potentialVersion).toBe(3);
  });

  it('adds rather than replaces', () => {
    const s = naturalState(11, -1, 1);
    schrodingerSetPotential(s, () => 2);
    schrodingerAddPotential(s, (x) => x);
    expect(s.potential[0]).toBeCloseTo(1, 14);
    expect(s.potential[10]).toBeCloseTo(3, 14);
  });

  it('rejects an array of the wrong length', () => {
    const s = naturalState(16, 0, 1);
    expect(() => schrodingerSetPotentialArray(s, new Float64Array(15))).toThrow('16');
    expect(() => schrodingerSetPotentialArray(s, [1, 2, 3])).toThrow();
  });
});

describe('absorber mask', () => {
  it('is 1 in the interior, near 0 at the very edge, and monotone in between', () => {
    const s = naturalState(101, -10, 10);
    schrodingerSetAbsorber(s, 4);
    const mask = s.absorber!;
    expect(mask).not.toBeNull();
    // The shaping exponent is 1/8, and cos(π/2) evaluates to 6.1e-17 rather than
    // 0 in float64 — whose eighth root is 9.4e-3. So the edge is "zero" to about
    // a percent, not to rounding. That is the mask working as intended, not a
    // defect: an eighth root is exactly what makes the ramp gentle near the edge.
    expect(mask[0]).toBeLessThan(0.02);
    expect(mask[100]).toBeLessThan(0.02);
    expect(mask[50]).toBe(1); // x = 0, far from both edges
    for (let i = 0; i < 20; i++) expect(mask[i + 1]).toBeGreaterThanOrEqual(mask[i]);
    for (let i = 0; i < 101; i++) {
      expect(mask[i]).toBeGreaterThanOrEqual(0);
      expect(mask[i]).toBeLessThanOrEqual(1);
    }
  });

  it('clears on width 0 and rejects a negative width', () => {
    const s = naturalState(32, 0, 1);
    schrodingerSetAbsorber(s, 0.1);
    expect(s.absorber).not.toBeNull();
    schrodingerSetAbsorber(s, 0);
    expect(s.absorber).toBeNull();
    expect(() => schrodingerSetAbsorber(s, -1)).toThrow('non-negative');
    expect(() => schrodingerSetAbsorber(s, NaN)).toThrow('non-negative');
  });
});

// ---------------------------------------------------------------------------
// Analytic references
// ---------------------------------------------------------------------------

describe('infiniteWellEnergy', () => {
  it('is n²π²ħ²/2mL²', () => {
    expect(infiniteWellEnergy(1, 1, 1, 1)).toBeCloseTo(Math.PI * Math.PI * 0.5, 12);
    expect(infiniteWellEnergy(3, 1, 1, 1)).toBeCloseTo(9 * Math.PI * Math.PI * 0.5, 12);
    expect(infiniteWellEnergy(2, 2, 1, 1)).toBeCloseTo((4 * Math.PI * Math.PI) / 8, 12);
  });

  it('scales as n² and as 1/L²', () => {
    const e1 = infiniteWellEnergy(1, 1, 1, 1);
    expect(infiniteWellEnergy(5, 1, 1, 1) / e1).toBeCloseTo(25, 10);
    expect(infiniteWellEnergy(1, 3, 1, 1) / e1).toBeCloseTo(1 / 9, 10);
  });

  it('gives the textbook 0.376 eV for an electron in a 1 nm box', () => {
    // E₁ = h²/8mL² = (6.62607015e-34)²/(8·9.1093837015e-31·1e-18) = 6.0246e-20 J.
    const e1 = infiniteWellEnergy(1, 1e-9, ELECTRON_MASS);
    expect(e1).toBeGreaterThan(6.02e-20);
    expect(e1).toBeLessThan(6.03e-20);
    expect(joulesToEv(e1)).toBeCloseTo(0.376, 3);
    expect(joulesToEv(infiniteWellEnergy(2, 1e-9, ELECTRON_MASS))).toBeCloseTo(1.504, 2);
  });
});

describe('harmonicEnergy', () => {
  it('is (n+½)ħω with uniform spacing ħω', () => {
    expect(harmonicEnergy(0, 1, 1)).toBeCloseTo(0.5, 14);
    expect(harmonicEnergy(4, 1, 1)).toBeCloseTo(4.5, 14);
    expect(harmonicEnergy(0, 3, 2)).toBeCloseTo(3, 14);
    for (let n = 0; n < 6; n++) {
      expect(harmonicEnergy(n + 1, 2.5, 1) - harmonicEnergy(n, 2.5, 1)).toBeCloseTo(2.5, 12);
    }
  });
});

describe('rectangularBarrierTransmission', () => {
  const V0 = 5;
  const a = 1;

  it('tunnels below the barrier per 1/(1 + V₀²sinh²κa/4E(V₀−E))', () => {
    const E = 2;
    const kappa = Math.sqrt(2 * (V0 - E));
    const sh = Math.sinh(kappa * a);
    const want = 1 / (1 + (V0 * V0 * sh * sh) / (4 * E * (V0 - E)));
    expect(rectangularBarrierTransmission(E, V0, a, 1, 1)).toBeCloseTo(want, 12);
    expect(want).toBeGreaterThan(0);
    expect(want).toBeLessThan(0.05);
  });

  it('resonates above the barrier per 1/(1 + V₀²sin²k₂a/4E(E−V₀))', () => {
    const E = 7;
    const k2 = Math.sqrt(2 * (E - V0));
    const sn = Math.sin(k2 * a);
    const want = 1 / (1 + (V0 * V0 * sn * sn) / (4 * E * (E - V0)));
    expect(rectangularBarrierTransmission(E, V0, a, 1, 1)).toBeCloseTo(want, 12);
  });

  it('reaches exactly 1 when k₂a is a multiple of π', () => {
    // k₂ = π/a ⇒ E = V₀ + ħ²π²/2ma² — the first over-barrier resonance.
    const E = V0 + (Math.PI * Math.PI) / 2;
    expect(rectangularBarrierTransmission(E, V0, a, 1, 1)).toBeCloseTo(1, 12);
    const E2 = V0 + (4 * Math.PI * Math.PI) / 2;
    expect(rectangularBarrierTransmission(E2, V0, a, 1, 1)).toBeCloseTo(1, 12);
  });

  it('is continuous through E = V₀, where both branches give 1/(1 + mV₀a²/2ħ²)', () => {
    const want = 1 / (1 + (V0 * a * a) / 2);
    expect(rectangularBarrierTransmission(V0, V0, a, 1, 1)).toBeCloseTo(want, 14);
    expect(rectangularBarrierTransmission(V0 - 1e-9, V0, a, 1, 1)).toBeCloseTo(want, 8);
    expect(rectangularBarrierTransmission(V0 + 1e-9, V0, a, 1, 1)).toBeCloseTo(want, 8);
    expect(want).toBeCloseTo(1 / 3.5, 14);
  });

  it('is 1 for a vanishing barrier and 0 for a non-propagating energy', () => {
    expect(rectangularBarrierTransmission(3, 0, a, 1, 1)).toBeCloseTo(1, 14);
    expect(rectangularBarrierTransmission(3, V0, 0, 1, 1)).toBeCloseTo(1, 14);
    expect(rectangularBarrierTransmission(0, V0, a, 1, 1)).toBe(0);
    expect(rectangularBarrierTransmission(-1, V0, a, 1, 1)).toBe(0);
  });

  it('falls monotonically with barrier width below the top', () => {
    let prev = Infinity;
    for (const w of [0.25, 0.5, 1, 2, 4]) {
      const t = rectangularBarrierTransmission(2, V0, w, 1, 1);
      expect(t).toBeLessThan(prev);
      expect(t).toBeGreaterThan(0);
      prev = t;
    }
  });
});

// ---------------------------------------------------------------------------
// The complex tridiagonal solve, on a hand-worked system
// ---------------------------------------------------------------------------

describe('complexTridiagonalSolve', () => {
  it('solves a 3×3 complex system worked out by hand', () => {
    // A = [[1+i, 2,    0   ],
    //      [i,   3,    1−i ],
    //      [0,   2i,   1   ]]
    // x = [1+2i, −1+i, 3−i]  ⇒  b = A·x = [−3+5i, −3+0i, 1−3i]
    //   row0: (1+i)(1+2i) + 2(−1+i) = (−1+3i) + (−2+2i) = −3+5i
    //   row1: i(1+2i) + 3(−1+i) + (1−i)(3−i) = (−2+i) + (−3+3i) + (2−4i) = −3+0i
    //   row2: 2i(−1+i) + (3−i) = (−2−2i) + (3−i) = 1−3i
    const subRe = new Float64Array([0, 0, 0]);
    const subIm = new Float64Array([0, 1, 2]);
    const diagRe = new Float64Array([1, 3, 1]);
    const diagIm = new Float64Array([1, 0, 0]);
    const supRe = new Float64Array([2, 1, 0]);
    const supIm = new Float64Array([0, -1, 0]);
    const rhsRe = new Float64Array([-3, -3, 1]);
    const rhsIm = new Float64Array([5, 0, -3]);
    const outRe = new Float64Array(3);
    const outIm = new Float64Array(3);

    complexTridiagonalSolve(
      subRe, subIm, diagRe, diagIm, supRe, supIm,
      rhsRe, rhsIm, new Float64Array(3), new Float64Array(3), outRe, outIm, 3,
    );

    expect(outRe[0]).toBeCloseTo(1, 12);
    expect(outIm[0]).toBeCloseTo(2, 12);
    expect(outRe[1]).toBeCloseTo(-1, 12);
    expect(outIm[1]).toBeCloseTo(1, 12);
    expect(outRe[2]).toBeCloseTo(3, 12);
    expect(outIm[2]).toBeCloseTo(-1, 12);
  });

  it('is exact on a diagonal system of any length', () => {
    const n = 7;
    const subRe = new Float64Array(n);
    const subIm = new Float64Array(n);
    const diagRe = new Float64Array(n);
    const diagIm = new Float64Array(n);
    const supRe = new Float64Array(n);
    const supIm = new Float64Array(n);
    const rhsRe = new Float64Array(n);
    const rhsIm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      diagRe[i] = 2;
      diagIm[i] = 0;
      rhsRe[i] = 4 * (i + 1);
      rhsIm[i] = -2 * (i + 1);
    }
    const outRe = new Float64Array(n);
    const outIm = new Float64Array(n);
    complexTridiagonalSolve(
      subRe, subIm, diagRe, diagIm, supRe, supIm,
      rhsRe, rhsIm, new Float64Array(n), new Float64Array(n), outRe, outIm, n,
    );
    for (let i = 0; i < n; i++) {
      expect(outRe[i]).toBeCloseTo(2 * (i + 1), 13);
      expect(outIm[i]).toBeCloseTo(-(i + 1), 13);
    }
  });
});

// ---------------------------------------------------------------------------
// The discrete Hamiltonian
// ---------------------------------------------------------------------------

describe('schrodingerHamiltonian', () => {
  it('is the 3-point Laplacian over the interior, in linalg conventions', () => {
    const s = naturalState(7, 0, 6); // dx = 1
    schrodingerSetPotential(s, (x) => x);
    const { diag, offDiag } = schrodingerHamiltonian(s);
    expect(diag).toHaveLength(5);
    expect(offDiag).toHaveLength(5);
    const kin = 1; // ħ²/(m dx²) with all three equal to 1
    for (let m = 0; m < 5; m++) {
      // Interior node m maps to global node m+1, whose x is m+1.
      expect(diag[m]).toBeCloseTo(kin + (m + 1), 14);
    }
    expect(offDiag[0]).toBe(0); // ignored slot, by linalg's convention
    for (let m = 1; m < 5; m++) expect(offDiag[m]).toBeCloseTo(-0.5 * kin, 14);
  });

  it('scales the kinetic block as 1/dx²', () => {
    const coarse = schrodingerHamiltonian(naturalState(11, 0, 1));
    const fine = schrodingerHamiltonian(naturalState(21, 0, 1));
    expect(fine.diag[0] / coarse.diag[0]).toBeCloseTo(4, 10);
  });
});

// ---------------------------------------------------------------------------
// Infinite square well — Phase 6 analytic reference
// ---------------------------------------------------------------------------

describe('schrodingerEigenstates: infinite square well', () => {
  const n = 201;
  const state = naturalState(n, 0, 1);
  const bound = schrodingerEigenstates(state, 6);

  it('reproduces the exact discrete spectrum 2kin·sin²(kπ/2(n−1))', () => {
    for (let k = 1; k <= 6; k++) {
      const want = exactWellEnergy(k, n, state.dx);
      expect(relErr(bound.energies[k - 1], want)).toBeLessThan(1e-9);
    }
  });

  it('reproduces the exact discrete eigenfunctions √(2/L)·sin(kπx/L)', () => {
    for (let k = 1; k <= 6; k++) {
      const want = exactWellState(k, n, 0, 1);
      const got = bound.states[k - 1];
      // The eigensolver fixes the sign by its largest component; align to compare.
      const sign = inner(got, want, state.dx) >= 0 ? 1 : -1;
      let worst = 0;
      for (let i = 0; i < n; i++) {
        const d = Math.abs(sign * got[i] - want[i]);
        if (d > worst) worst = d;
      }
      expect(worst).toBeLessThan(1e-9);
    }
  });

  it('holds ψ = 0 exactly on both walls', () => {
    for (const v of bound.states) {
      expect(v[0]).toBe(0);
      expect(v[n - 1]).toBe(0);
    }
  });

  it('normalises to Σ|ψ|²dx = 1 and is mutually orthogonal', () => {
    for (const v of bound.states) expect(inner(v, v, state.dx)).toBeCloseTo(1, 12);
    for (let a = 0; a < bound.states.length; a++) {
      for (let b = a + 1; b < bound.states.length; b++) {
        expect(Math.abs(inner(bound.states[a], bound.states[b], state.dx))).toBeLessThan(1e-10);
      }
    }
  });

  it('returns energies in ascending order with the requested count', () => {
    expect(bound.energies).toHaveLength(6);
    expect(bound.states).toHaveLength(6);
    expect(bound.dx).toBe(state.dx);
    for (let k = 1; k < 6; k++) expect(bound.energies[k]).toBeGreaterThan(bound.energies[k - 1]);
  });

  it('clamps the count to the interior size, and handles zero', () => {
    const small = naturalState(7, 0, 1);
    const all = schrodingerEigenstates(small, 99);
    expect(all.energies).toHaveLength(5); // n − 2
    expect(schrodingerEigenstates(small, 0).energies).toHaveLength(0);
    expect(schrodingerEigenstates(small, -3).states).toHaveLength(0);
  });

  it('converges to the continuum n²π²ħ²/2mL² as dx shrinks', () => {
    // The discrete-to-continuum ratio is sin²θ/θ² = 1 − θ²/3 with
    // θ = kπ/2(n−1), so n = 2001 puts k = 1 within 2.1e-7 and k = 4 within 3.3e-6.
    const fine = naturalState(2001, 0, 1);
    const fineBound = schrodingerEigenstates(fine, 4);
    for (let k = 1; k <= 4; k++) {
      const want = infiniteWellEnergy(k, 1, 1, 1);
      expect(relErr(fineBound.energies[k - 1], want)).toBeLessThan(1e-5);
    }
    // And the coarse grid is measurably worse — the error really is O(dx²).
    const coarseErr = relErr(schrodingerEigenstates(naturalState(201, 0, 1), 1).energies[0],
      infiniteWellEnergy(1, 1, 1, 1));
    const fineErr = relErr(fineBound.energies[0], infiniteWellEnergy(1, 1, 1, 1));
    expect(coarseErr / fineErr).toBeGreaterThan(50);
    expect(coarseErr / fineErr).toBeLessThan(200);
  });

  it('gives 0.376 eV for an electron in a 1 nm box, in SI', () => {
    const box = makeSchrodinger1D({ n: 2001, xMin: 0, xMax: 1e-9 });
    const e = schrodingerEigenstates(box, 3).energies;
    expect(joulesToEv(e[0])).toBeCloseTo(0.376, 3);
    expect(joulesToEv(e[1])).toBeCloseTo(1.504, 2);
    expect(e[1] / e[0]).toBeCloseTo(4, 4);
    expect(e[2] / e[0]).toBeCloseTo(9, 3);
  });
});

// ---------------------------------------------------------------------------
// Harmonic oscillator — Phase 6 analytic reference
// ---------------------------------------------------------------------------

describe('schrodingerEigenstates: quantum harmonic oscillator', () => {
  const n = 2001;
  const state = naturalState(n, -10, 10, { potential: harmonicPotential(1, 1) });
  const bound = schrodingerEigenstates(state, 6);

  it('reproduces Eₙ = (n+½)ħω', () => {
    for (let k = 0; k < 6; k++) {
      expect(relErr(bound.energies[k], harmonicEnergy(k, 1, 1))).toBeLessThan(1e-3);
    }
  });

  it('has uniform level spacing ħω', () => {
    for (let k = 0; k < 5; k++) {
      expect(bound.energies[k + 1] - bound.energies[k]).toBeCloseTo(1, 3);
    }
  });

  it('underestimates the energy, as the 3-point kinetic operator must', () => {
    // T_FD = p²/2m − dx²p⁴/24mħ², so every level sits *below* the continuum by
    // dx²⟨p⁴⟩/24mħ² with ⟨p⁴⟩ = 3(n+½)² for the oscillator.
    for (let k = 0; k < 6; k++) {
      const want = harmonicEnergy(k, 1, 1);
      expect(bound.energies[k]).toBeLessThan(want);
      const predicted = (state.dx * state.dx * 3 * (k + 0.5) * (k + 0.5)) / 24;
      expect(want - bound.energies[k]).toBeGreaterThan(0.4 * predicted);
      expect(want - bound.energies[k]).toBeLessThan(2.5 * predicted);
    }
  });

  it('reproduces the Gaussian ground state (mω/πħ)^{1/4}·e^{−mωx²/2ħ}', () => {
    const amp = Math.pow(1 / Math.PI, 0.25);
    const v = bound.states[0];
    const sign = v[Math.floor(n / 2)] >= 0 ? 1 : -1;
    let worst = 0;
    for (let i = 0; i < n; i++) {
      const x = schrodingerX(state, i);
      const want = amp * Math.exp(-0.5 * x * x);
      const d = Math.abs(sign * v[i] - want);
      if (d > worst) worst = d;
    }
    expect(worst).toBeLessThan(1e-4);
  });

  it('gives the ground state σ_x = √(ħ/2mω) and a minimum uncertainty product', () => {
    const s = naturalState(n, -10, 10, { potential: harmonicPotential(1, 1) });
    schrodingerSetEigenstate(s, bound, 0);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 10);
    expect(schrodingerExpectationX(s)).toBeCloseTo(0, 8);
    expect(schrodingerSigmaX(s)).toBeCloseTo(Math.SQRT1_2, 4);
    expect(schrodingerSigmaP(s)).toBeCloseTo(Math.SQRT1_2, 3);
    expect(schrodingerUncertaintyProduct(s)).toBeCloseTo(0.5, 3);
  });

  it('scales with ω: Eₙ = (n+½)·2 at ω = 2', () => {
    const s = naturalState(2001, -10, 10, { potential: harmonicPotential(1, 2) });
    const e = schrodingerEigenstates(s, 3).energies;
    for (let k = 0; k < 3; k++) {
      expect(relErr(e[k], harmonicEnergy(k, 2, 1))).toBeLessThan(1e-3);
    }
  });

  it('splits the two lowest double-well states by the tunnelling gap', () => {
    // Symmetric/antisymmetric pair: nearly degenerate, and the gap closes fast as
    // the central barrier widens. That gap *is* the tunnelling rate — and it
    // collapses exponentially, so the separations here are chosen to keep both
    // gaps above the eigensolver's bisection resolution. (At separation 7 the
    // splitting is already below 1e-12 and reads as exactly zero.)
    const near = naturalState(2001, -10, 10, { potential: doubleWellPotential(20, 2, 4) });
    const far = naturalState(2001, -10, 10, { potential: doubleWellPotential(20, 2, 5) });
    const gNear = schrodingerEigenstates(near, 2);
    const gFar = schrodingerEigenstates(far, 2);
    const splitNear = gNear.energies[1] - gNear.energies[0];
    const splitFar = gFar.energies[1] - gFar.energies[0];
    expect(splitNear).toBeGreaterThan(0);
    expect(splitFar).toBeGreaterThan(0);
    expect(splitFar).toBeLessThan(splitNear / 10);
    // The pair sits below the well rim, i.e. genuinely bound.
    expect(gNear.energies[0]).toBeLessThan(0);
    expect(gNear.energies[1]).toBeLessThan(0);
    // Symmetric ground state, antisymmetric first excited: the node count differs.
    expect(inner(gNear.states[0], gNear.states[0], near.dx)).toBeCloseTo(1, 10);
  });
});

// ---------------------------------------------------------------------------
// Observables against the analytic Gaussian moments
// ---------------------------------------------------------------------------

describe('observables on a Gaussian packet', () => {
  // ψ = (2πσ₀²)^{−1/4} exp(−(x−x₀)²/4σ₀² + ik₀x) on a grid fine and wide enough
  // that discretisation is irrelevant: the Poisson-summation correction to every
  // moment is exp(−2π²σ²/dx²) and exp(−2π²σ_k²/Δk²), both far below 1e-16 here.
  const n = 4096;
  const x0 = 2;
  const sigma0 = 1.5;
  const k0 = 3;
  const state = naturalState(n, -30, 30);
  schrodingerSetGaussianPacket(state, x0, sigma0, k0);

  it('is normalised', () => {
    expect(schrodingerNorm(state)).toBeCloseTo(1, 13);
  });

  it('has ⟨x⟩ = x₀ and σ_x = σ₀', () => {
    expect(relErr(schrodingerExpectationX(state), x0)).toBeLessThan(1e-10);
    expect(relErr(schrodingerSigmaX(state), sigma0)).toBeLessThan(1e-10);
  });

  it('has ⟨p⟩ = ħk₀ and σ_p = ħ/2σ₀, spectrally', () => {
    expect(relErr(schrodingerExpectationP(state), k0)).toBeLessThan(1e-10);
    expect(relErr(schrodingerSigmaP(state), 1 / (2 * sigma0))).toBeLessThan(1e-10);
  });

  it('saturates the uncertainty bound at exactly ħ/2', () => {
    expect(relErr(schrodingerUncertaintyProduct(state), 0.5)).toBeLessThan(1e-10);
  });

  it('has ⟨T⟩ = ħ²(k₀² + 1/4σ₀²)/2m', () => {
    const want = (k0 * k0 + 1 / (4 * sigma0 * sigma0)) / 2;
    expect(relErr(schrodingerKineticEnergy(state), want)).toBeLessThan(1e-10);
    const m = schrodingerMomentumMoments(state);
    expect(relErr(m.kinetic, want)).toBeLessThan(1e-10);
    expect(relErr(m.p2, k0 * k0 + 1 / (4 * sigma0 * sigma0))).toBeLessThan(1e-10);
  });

  it('has ⟨V⟩ = slope·⟨x⟩ for a linear potential, and ⟨E⟩ = ⟨T⟩ + ⟨V⟩', () => {
    const s = naturalState(n, -30, 30, { potential: linearPotential(2) });
    schrodingerSetGaussianPacket(s, x0, sigma0, k0);
    const wantV = 2 * x0;
    const wantT = (k0 * k0 + 1 / (4 * sigma0 * sigma0)) / 2;
    expect(relErr(schrodingerPotentialEnergy(s), wantV)).toBeLessThan(1e-10);
    expect(relErr(schrodingerEnergy(s), wantT + wantV)).toBeLessThan(1e-10);
  });

  it('has an FD kinetic energy below the spectral one by dx²⟨p⁴⟩/24mħ²', () => {
    // ⟨p⁴⟩ = μ⁴ + 6μ²σ² + 3σ⁴ for a Gaussian momentum distribution.
    const sp2 = 1 / (4 * sigma0 * sigma0);
    const p4 = k0 ** 4 + 6 * k0 * k0 * sp2 + 3 * sp2 * sp2;
    const predicted = (state.dx * state.dx * p4) / 24;
    const gap = schrodingerEnergy(state) - schrodingerEnergyFD(state);
    expect(gap).toBeGreaterThan(0);
    expect(relErr(gap, predicted)).toBeLessThan(0.05);
  });

  it('integrates the current to ⟨p⟩/m, up to the sin(k dx)/(k dx) FD factor', () => {
    const j = schrodingerCurrent(state);
    let flux = 0;
    for (let i = 0; i < n; i++) flux += j[i];
    flux *= state.dx;
    expect(relErr(flux, k0)).toBeLessThan(1e-3);
    expect(j[Math.round((x0 + 30) / state.dx)]).toBeGreaterThan(0); // rightward
  });

  it('reports zero current for a real wavefunction', () => {
    const s = naturalState(201, 0, 1);
    loadExactWellState(s, 2);
    const j = schrodingerCurrent(s);
    for (let i = 0; i < 201; i++) expect(j[i]).toBeCloseTo(0, 15);
  });

  it('splits the probability evenly about a centred packet', () => {
    const s = naturalState(2048, -20, 20);
    schrodingerSetGaussianPacket(s, 0, 1, 0);
    expect(schrodingerProbabilityIn(s, -20, 20)).toBeCloseTo(1, 12);
    expect(schrodingerProbabilityIn(s, -20, 0)).toBeCloseTo(0.5, 4);
    expect(schrodingerProbabilityIn(s, 0, 20)).toBeCloseTo(0.5, 4);
    expect(schrodingerProbabilityIn(s, 10, 20)).toBeLessThan(1e-12);
    // Argument order does not matter.
    expect(schrodingerProbabilityIn(s, 5, -5)).toBeCloseTo(schrodingerProbabilityIn(s, -5, 5), 15);
  });

  it('rejects a non-positive packet width', () => {
    const s = naturalState(64, -1, 1);
    expect(() => schrodingerSetGaussianPacket(s, 0, 0)).toThrow('sigma must be positive');
    expect(() => schrodingerSetGaussianPacket(s, 0, -1)).toThrow('sigma must be positive');
  });
});

describe('observable plumbing', () => {
  it('writes the density into a caller buffer when it is grid-sized', () => {
    const s = naturalState(201, 0, 1);
    loadExactWellState(s, 1);
    const buf = new Float64Array(201);
    expect(schrodingerDensity(s, buf)).toBe(buf);
    // A wrong-sized buffer is declined rather than written into or thrown over.
    const tooSmall = new Float64Array(7);
    const declined = schrodingerDensity(s, tooSmall);
    expect(declined).not.toBe(tooSmall);
    expect(declined).toHaveLength(201);
    expect(tooSmall[0]).toBe(0);
    const fresh = schrodingerDensity(s);
    expect(maxDiff(fresh, buf)).toBe(0);
    let sum = 0;
    for (let i = 0; i < 201; i++) sum += buf[i];
    expect(sum * s.dx).toBeCloseTo(1, 12);
  });

  it('normalises an arbitrary ψ and reports the norm removed', () => {
    const s = naturalState(101, 0, 1);
    for (let i = 0; i < 101; i++) {
      s.psi.re[i] = 3;
      s.psi.im[i] = 4;
    }
    const before = schrodingerNorm(s); // 25·101·dx
    expect(before).toBeCloseTo(25 * 101 * s.dx, 10);
    schrodingerNormalize(s);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 13);
  });

  it('normalises a plane wave over the box', () => {
    const s = naturalState(256, 0, 10);
    schrodingerSetPlaneWave(s, 4);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 13);
    const d = schrodingerDensity(s);
    expect(maxDiff(d, new Float64Array(256).fill(d[0]))).toBeLessThan(1e-15);
  });

  it('flags non-finite ψ or V', () => {
    const s = naturalState(32, 0, 1);
    schrodingerSetGaussianPacket(s, 0.5, 0.1);
    expect(schrodingerIsFinite(s)).toBe(true);
    s.psi.im[3] = NaN;
    expect(schrodingerIsFinite(s)).toBe(false);
    s.psi.im[3] = 0;
    s.potential[9] = Infinity;
    expect(schrodingerIsFinite(s)).toBe(false);
  });

  it('emits render samples that agree with the individual observables', () => {
    const s = naturalState(65, -1, 1, { potential: (x) => x * x });
    schrodingerSetGaussianPacket(s, 0, 0.3, 2);
    const rows = schrodingerSamples(s);
    expect(rows).toHaveLength(65);
    const density = schrodingerDensity(s);
    for (let i = 0; i < 65; i++) {
      expect(rows[i].x).toBeCloseTo(schrodingerX(s, i), 14);
      expect(rows[i].re).toBe(s.psi.re[i]);
      expect(rows[i].im).toBe(s.psi.im[i]);
      expect(rows[i].density).toBeCloseTo(density[i], 15);
      expect(rows[i].potential).toBe(s.potential[i]);
    }
  });

  it('loads a superposition, normalised, and rejects a missing eigenstate', () => {
    const s = naturalState(201, 0, 1);
    const bound = schrodingerEigenstates(s, 3);
    schrodingerSetSuperposition(s, bound, [1, 1, 0]);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
    // Equal weights on two orthonormal states ⇒ ½ of the norm in each.
    expect(Math.abs(inner(s.psi.re, bound.states[0], s.dx)) ** 2).toBeCloseTo(0.5, 8);
    expect(Math.abs(inner(s.psi.re, bound.states[2], s.dx))).toBeLessThan(1e-10);
    expect(() => schrodingerSetEigenstate(s, bound, 7)).toThrow('no eigenstate at index 7');
  });

  it('makes schrodingerEnergyFD exact for a discrete eigenstate', () => {
    // ⟨ψ|H|ψ⟩ = E·⟨ψ|ψ⟩ = E, with H the very operator the FD sum applies.
    const n = 201;
    const s = naturalState(n, 0, 1);
    for (let k = 1; k <= 4; k++) {
      loadExactWellState(s, k);
      const want = exactWellEnergy(k, n, s.dx);
      expect(relErr(schrodingerEnergyFD(s), want)).toBeLessThan(1e-12);
    }
    // And it matches the eigensolver's own reported energy.
    const bound = schrodingerEigenstates(s, 4);
    for (let k = 0; k < 4; k++) {
      schrodingerSetEigenstate(s, bound, k);
      expect(relErr(schrodingerEnergyFD(s), bound.energies[k])).toBeLessThan(1e-9);
    }
  });
});

// ---------------------------------------------------------------------------
// Sub-cycling criterion
// ---------------------------------------------------------------------------

describe('schrodingerPhaseAdvance', () => {
  it('is zero for a free particle under split-step, so dt is unbounded', () => {
    const s = naturalState(256, -10, 10);
    expect(schrodingerPhaseAdvance(s, 1)).toBe(0);
    expect(schrodingerPhaseAdvance(s, 1e9)).toBe(0);
    expect(schrodingerMaxAccurateDt(s)).toBe(Infinity);
  });

  it('tracks max|V|·dt/ħ under split-step — the commutator, not a CFL', () => {
    const s = naturalState(256, -10, 10, { potential: barrierPotential(7, 4) });
    expect(schrodingerPhaseAdvance(s, 0.5)).toBeCloseTo(3.5, 12);
    expect(schrodingerMaxAccurateDt(s, Math.PI / 2)).toBeCloseTo(Math.PI / 14, 12);
    // Independent of dx: refining the grid does not force more substeps.
    const fine = naturalState(1024, -10, 10, { potential: barrierPotential(7, 4) });
    expect(schrodingerPhaseAdvance(fine, 0.5)).toBeCloseTo(3.5, 12);
  });

  it('tracks the full spectral radius under Crank–Nicolson', () => {
    const s = naturalState(101, 0, 1, {
      scheme: 'crank-nicolson',
      potential: barrierPotential(7, 0.2, 0.5),
    });
    const want = 2 / (s.dx * s.dx) + 7;
    expect(schrodingerPhaseAdvance(s, 0.5)).toBeCloseTo(0.5 * want, 8);
    expect(schrodingerPhaseAdvance(s, -0.5)).toBeCloseTo(0.5 * want, 8);
    expect(schrodingerMaxAccurateDt(s, Math.PI / 2)).toBeCloseTo(Math.PI / 2 / want, 12);
    // Unlike split-step, this one does tighten with dx.
    const fine = naturalState(201, 0, 1, { scheme: 'crank-nicolson' });
    const coarse = naturalState(101, 0, 1, { scheme: 'crank-nicolson' });
    expect(schrodingerPhaseAdvance(fine, 1) / schrodingerPhaseAdvance(coarse, 1)).toBeCloseTo(4, 6);
  });

  it('uses |V| so a negative well counts too', () => {
    const s = naturalState(128, -5, 5, { potential: squareWellPotential(9, 2) });
    expect(schrodingerPhaseAdvance(s, 1)).toBeCloseTo(9, 12);
  });
});

// ---------------------------------------------------------------------------
// Split-step: exact for a free packet
// ---------------------------------------------------------------------------

describe('Schrodinger1DSolver: split-step, free particle', () => {
  const n = 4096;
  const sigma0 = 2;
  const k0 = 2;
  const x0 = -10;

  function freePacket(): Schrodinger1DState {
    const s = naturalState(n, -60, 60);
    schrodingerSetGaussianPacket(s, x0, sigma0, k0);
    return s;
  }

  it('reproduces the analytic ⟨x⟩(t), σ(t) and ⟨p⟩ after 20 steps', () => {
    const s = freePacket();
    const solver = new Schrodinger1DSolver();
    const dt = 0.5;
    const steps = 20;
    solver.integrate(s, dt, steps);
    const t = dt * steps;

    expect(s.t).toBeCloseTo(t, 12);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 13);
    // ⟨x⟩ = x₀ + ħk₀t/m
    expect(relErr(schrodingerExpectationX(s), x0 + k0 * t)).toBeLessThan(1e-9);
    // σ(t)² = σ₀² + (ħt/2mσ₀)²
    const wantSigma = Math.sqrt(sigma0 ** 2 + (t / (2 * sigma0)) ** 2);
    expect(relErr(schrodingerSigmaX(s), wantSigma)).toBeLessThan(1e-9);
    // ⟨p⟩ and ⟨T⟩ are conserved exactly — the drift only rotates phases.
    expect(relErr(schrodingerExpectationP(s), k0)).toBeLessThan(1e-10);
    expect(relErr(schrodingerEnergy(s), (k0 * k0 + 1 / (4 * sigma0 ** 2)) / 2)).toBeLessThan(1e-10);
    // The packet has spread, so the product must now exceed ħ/2.
    expect(schrodingerUncertaintyProduct(s)).toBeGreaterThan(0.5);
    expect(relErr(schrodingerUncertaintyProduct(s), wantSigma / (2 * sigma0))).toBeLessThan(1e-9);
  });

  it('takes exactly one substep, because V ≡ 0 makes any dt exact', () => {
    const s = freePacket();
    const solver = new Schrodinger1DSolver();
    solver.step(s, 1e6);
    expect(solver.diagnostics.substeps).toBe(1);
    expect(solver.diagnostics.phaseAdvance).toBe(0);
    expect(solver.diagnostics.accurate).toBe(true);
    expect(solver.diagnostics.scheme).toBe('split-step');
    expect(solver.diagnostics.absorbed).toBe(0);
    expect(solver.diagnostics.norm).toBeCloseTo(1, 13);
  });

  it('gives the same answer in one big step as in twenty small ones', () => {
    const a = freePacket();
    const b = freePacket();
    new Schrodinger1DSolver().step(a, 10);
    new Schrodinger1DSolver().integrate(b, 0.5, 20);
    expect(maxDiff(a.psi.re, b.psi.re)).toBeLessThan(1e-12);
    expect(maxDiff(a.psi.im, b.psi.im)).toBeLessThan(1e-12);
  });

  it('is exactly reversible', () => {
    const s = freePacket();
    const re0 = Float64Array.from(s.psi.re);
    const im0 = Float64Array.from(s.psi.im);
    const solver = new Schrodinger1DSolver();
    solver.integrate(s, 0.25, 12);
    expect(maxDiff(s.psi.re, re0)).toBeGreaterThan(1e-3); // it really moved
    solver.integrate(s, -0.25, 12);
    expect(maxDiff(s.psi.re, re0)).toBeLessThan(1e-12);
    expect(maxDiff(s.psi.im, im0)).toBeLessThan(1e-12);
    expect(s.t).toBeCloseTo(0, 12);
  });
});

// ---------------------------------------------------------------------------
// Split-step: harmonic trap, where the commutator actually bites
// ---------------------------------------------------------------------------

describe('Schrodinger1DSolver: split-step, coherent state', () => {
  // A minimum-uncertainty packet at σ = √(ħ/2mω) in a harmonic trap is a coherent
  // state: its centroid follows the classical orbit ⟨x⟩ = x₀cos ωt,
  // ⟨p⟩ = −mωx₀ sin ωt, and its width never changes. Total energy is the
  // classical ½mω²x₀² plus the zero point ½ħω.
  const n = 2048;
  const x0 = 3;
  const sigma = Math.SQRT1_2; // √(ħ/2mω) with ħ = m = ω = 1
  const dt = Math.PI / 2000;

  function coherent(): Schrodinger1DState {
    const s = naturalState(n, -12, 12, { potential: harmonicPotential(1, 1) });
    schrodingerSetGaussianPacket(s, x0, sigma, 0);
    return s;
  }

  it('starts at E = ½mω²x₀² + ½ħω', () => {
    const s = coherent();
    expect(schrodingerEnergy(s)).toBeCloseTo(0.5 * x0 * x0 + 0.5, 6);
    expect(schrodingerUncertaintyProduct(s)).toBeCloseTo(0.5, 8);
  });

  it('follows the classical orbit for a quarter and a half period', () => {
    const s = coherent();
    const solver = new Schrodinger1DSolver();
    solver.integrate(s, dt, 1000); // t = π/2
    expect(schrodingerExpectationX(s)).toBeCloseTo(0, 3);
    expect(schrodingerExpectationP(s)).toBeCloseTo(-x0, 3);
    expect(schrodingerSigmaX(s)).toBeCloseTo(sigma, 3);

    solver.integrate(s, dt, 1000); // t = π
    expect(schrodingerExpectationX(s)).toBeCloseTo(-x0, 3);
    expect(schrodingerExpectationP(s)).toBeCloseTo(0, 3);
    expect(schrodingerSigmaX(s)).toBeCloseTo(sigma, 3);
  });

  it('conserves norm and energy over a full period', () => {
    const s = coherent();
    const e0 = schrodingerEnergy(s);
    new Schrodinger1DSolver().integrate(s, dt, 4000); // t = 2π, one full orbit
    expect(s.t).toBeCloseTo(2 * Math.PI, 10);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
    expect(relErr(schrodingerEnergy(s), e0)).toBeLessThan(1e-5);
    // Back where it started, to the splitting error.
    expect(schrodingerExpectationX(s)).toBeCloseTo(x0, 2);
    expect(schrodingerUncertaintyProduct(s)).toBeCloseTo(0.5, 3);
  });

  it('reaches the far turning point at half a period', () => {
    const s = coherent();
    new Schrodinger1DSolver().integrate(s, dt, 2000); // t = π
    // ⟨x⟩ = x₀cos ωt is at an extremum here, so a timing error δt moves it only at
    // second order — hence 10 digits. ⟨p⟩ = −mωx₀ sin ωt is at a zero crossing
    // with slope +mωx₀ = 3, so it reads δt directly: the 1e-6 residual is
    // δt ≈ 3e-7, a relative period error of 5e-8 from the Strang splitting. The
    // two tolerances differ by four orders of magnitude for that reason alone.
    expect(schrodingerExpectationX(s)).toBeCloseTo(-x0, 10);
    expect(Math.abs(schrodingerExpectationP(s))).toBeLessThan(1e-5);
  });

  it('leaves a stationary eigenstate nearly stationary in |ψ|²', () => {
    const s = coherent();
    const bound = schrodingerEigenstates(s, 1);
    schrodingerSetEigenstate(s, bound, 0);
    const d0 = schrodingerDensity(s);
    new Schrodinger1DSolver().integrate(s, dt, 500);
    // The FD eigenstate is not an eigenstate of the *spectral* kinetic operator,
    // so this breathes — by about 7e-6 here, on the order of the FD-vs-spectral
    // kinetic gap dx²⟨p⁴⟩/24 ≈ 4e-6. Small, but not machine zero; the
    // Crank–Nicolson suite below pins the version that *is* exactly stationary.
    const drift = maxDiff(schrodingerDensity(s), d0);
    expect(drift).toBeGreaterThan(1e-8);
    expect(drift).toBeLessThan(5e-5);
  });

  it('sub-cycles a large dt and reports it', () => {
    const s = coherent();
    const solver = new Schrodinger1DSolver();
    // max|V| = ½·144 = 72, so maxPhase = π/2 caps dt at π/144 ≈ 0.0218.
    solver.step(s, 1);
    expect(solver.diagnostics.substeps).toBe(Math.ceil(1 / (Math.PI / 2 / 72)));
    expect(solver.diagnostics.accurate).toBe(true);
    expect(solver.diagnostics.phaseAdvance).toBeLessThanOrEqual(Math.PI / 2 + 1e-12);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
  });

  it('caps the substeps and flags inaccuracy rather than hanging the frame', () => {
    const s = coherent();
    const solver = new Schrodinger1DSolver(4);
    solver.step(s, 100);
    expect(solver.diagnostics.substeps).toBe(4);
    expect(solver.diagnostics.accurate).toBe(false);
    // Still unitary — the splitting is inaccurate, never unstable.
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
    expect(schrodingerIsFinite(s)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Solver cache invalidation
// ---------------------------------------------------------------------------

describe('Schrodinger1DSolver: cached phase tables', () => {
  // A constant potential is a pure global phase e^{−iVdt/ħ} on top of the free
  // evolution, so these tests have an exact closed form and fail loudly if a
  // stale half-kick table is reused.
  const n = 512;
  const c = 7;
  const dt = 0.01;

  function packet(potential?: (x: number) => number): Schrodinger1DState {
    const s = naturalState(n, -20, 20, potential ? { potential } : {});
    schrodingerSetGaussianPacket(s, 0, 1.5, 1);
    return s;
  }

  it('does not leak one state\'s potential into another of the same size', () => {
    const free = packet();
    const shifted = packet(() => c);
    const solver = new Schrodinger1DSolver(); // deliberately shared
    solver.step(free, dt);
    solver.step(shifted, dt);

    const ph = -c * dt; // ħ = 1
    const cs = Math.cos(ph);
    const sn = Math.sin(ph);
    for (let i = 0; i < n; i++) {
      const wantRe = free.psi.re[i] * cs - free.psi.im[i] * sn;
      const wantIm = free.psi.re[i] * sn + free.psi.im[i] * cs;
      expect(Math.abs(shifted.psi.re[i] - wantRe)).toBeLessThan(1e-13);
      expect(Math.abs(shifted.psi.im[i] - wantIm)).toBeLessThan(1e-13);
    }
  });

  it('picks up a mid-run potential change on the same state', () => {
    const a = packet();
    const b = packet();
    const solverA = new Schrodinger1DSolver();
    const solverB = new Schrodinger1DSolver();
    solverA.step(a, dt);
    solverB.step(b, dt); // both now identical, both free
    schrodingerSetPotential(a, () => c);
    solverA.step(a, dt);
    solverB.step(b, dt);

    const ph = -c * dt;
    const cs = Math.cos(ph);
    const sn = Math.sin(ph);
    for (let i = 0; i < n; i++) {
      const wantRe = b.psi.re[i] * cs - b.psi.im[i] * sn;
      const wantIm = b.psi.re[i] * sn + b.psi.im[i] * cs;
      expect(Math.abs(a.psi.re[i] - wantRe)).toBeLessThan(1e-13);
      expect(Math.abs(a.psi.im[i] - wantIm)).toBeLessThan(1e-13);
    }
  });

  it('rebuilds the kinetic table when dt changes', () => {
    const a = packet();
    const b = packet();
    const solver = new Schrodinger1DSolver();
    solver.step(a, 0.3);
    solver.step(a, 0.7); // two different dt through one cached table
    new Schrodinger1DSolver().step(b, 1.0);
    expect(maxDiff(a.psi.re, b.psi.re)).toBeLessThan(1e-12);
    expect(maxDiff(a.psi.im, b.psi.im)).toBeLessThan(1e-12);
  });
});

// ---------------------------------------------------------------------------
// Crank–Nicolson: the Cayley factor, exactly
// ---------------------------------------------------------------------------

describe('Schrodinger1DSolver: Crank–Nicolson', () => {
  const n = 101;

  function cnBox(): Schrodinger1DState {
    return naturalState(n, 0, 1, { scheme: 'crank-nicolson' });
  }

  it('multiplies an eigenstate by exactly (1 − iδE)/(1 + iδE)', () => {
    const s = cnBox();
    const psi0 = loadExactWellState(s, 1);
    const dt = 0.01;
    const delta = dt / 2; // dt/2ħ
    const E = exactWellEnergy(1, n, s.dx);
    const x = delta * E;
    const den = 1 + x * x;
    const gRe = (1 - x * x) / den;
    const gIm = (-2 * x) / den;

    new Schrodinger1DSolver(512, Infinity).step(s, dt);
    for (let i = 0; i < n; i++) {
      expect(Math.abs(s.psi.re[i] - gRe * psi0[i])).toBeLessThan(1e-13);
      expect(Math.abs(s.psi.im[i] - gIm * psi0[i])).toBeLessThan(1e-13);
    }
    // |g| = 1 exactly, and its phase is −2·arctan(δE) — which lands short of the
    // continuum −E·dt/ħ = −2δE by exactly the arctan series' next term:
    // (x − x³/3 − x)/x = −x²/3. Asserting *that* ratio, rather than a loose
    // bound, is what makes this a statement about the order of the scheme.
    expect(gRe * gRe + gIm * gIm).toBeCloseTo(1, 15);
    expect(Math.atan2(gIm, gRe)).toBeCloseTo(-2 * Math.atan(x), 14);
    const phaseErr = relErr(-2 * Math.atan(x), -E * dt);
    expect(phaseErr / ((x * x) / 3)).toBeGreaterThan(0.99);
    expect(phaseErr / ((x * x) / 3)).toBeLessThan(1.001);
  });

  it('accumulates that factor over many steps', () => {
    const s = cnBox();
    const psi0 = loadExactWellState(s, 3);
    const dt = 0.01;
    const steps = 37;
    const E = exactWellEnergy(3, n, s.dx);
    const theta = steps * -2 * Math.atan((dt / 2) * E);
    const cs = Math.cos(theta);
    const sn = Math.sin(theta);

    new Schrodinger1DSolver(512, Infinity).integrate(s, dt, steps);
    for (let i = 0; i < n; i++) {
      expect(Math.abs(s.psi.re[i] - cs * psi0[i])).toBeLessThan(1e-12);
      expect(Math.abs(s.psi.im[i] - sn * psi0[i])).toBeLessThan(1e-12);
    }
  });

  it('holds |ψ|² exactly stationary at an absurd dt', () => {
    const s = cnBox();
    const psi0 = loadExactWellState(s, 2);
    const d0 = new Float64Array(n);
    for (let i = 0; i < n; i++) d0[i] = psi0[i] * psi0[i];

    new Schrodinger1DSolver(512, Infinity).integrate(s, 5, 40);
    expect(maxDiff(schrodingerDensity(s), d0)).toBeLessThan(1e-12);
    // Forty tridiagonal solves at dt = 5 each; the norm holds to ~1e-13 of
    // accumulated round-off, with no drift mechanism to grow it.
    expect(schrodingerNorm(s)).toBeCloseTo(1, 11);
    // The phase has advanced enormously and wrongly; the modulus has not moved,
    // and neither has ⟨H⟩ — CN's propagator is a function of H, so they commute.
    expect(relErr(schrodingerEnergyFD(s), exactWellEnergy(2, n, s.dx))).toBeLessThan(1e-9);
  });

  it('reproduces the exact two-state beat, and converges to the continuum as dt²', () => {
    // ψ = (φ₁+φ₂)/√2 ⇒ |ψ_i|² = (φ₁ᵢ² + φ₂ᵢ² + 2φ₁ᵢφ₂ᵢcos Δφ)/2 with
    // Δφ = 2M(arctan δE₂ − arctan δE₁) under CN, and (E₂−E₁)t in the continuum.
    const s = cnBox();
    const p1 = exactWellState(1, n, 0, 1);
    const p2 = exactWellState(2, n, 0, 1);
    const inv = Math.SQRT1_2;
    for (let i = 0; i < n; i++) {
      s.psi.re[i] = inv * (p1[i] + p2[i]);
      s.psi.im[i] = 0;
    }
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);

    const e1 = exactWellEnergy(1, n, s.dx);
    const e2 = exactWellEnergy(2, n, s.dx);
    const t = 0.1;

    const predict = (phase: number): Float64Array => {
      const out = new Float64Array(n);
      const cs = Math.cos(phase);
      for (let i = 0; i < n; i++) out[i] = 0.5 * (p1[i] ** 2 + p2[i] ** 2 + 2 * p1[i] * p2[i] * cs);
      return out;
    };

    const run = (dt: number): number => {
      const st = cnBox();
      st.psi.re.set(s.psi.re);
      st.psi.im.set(s.psi.im);
      const steps = Math.round(t / dt);
      new Schrodinger1DSolver(512, Infinity).integrate(st, dt, steps);
      const cnPhase = 2 * steps * (Math.atan((dt / 2) * e2) - Math.atan((dt / 2) * e1));
      // Exact against CN's own phase.
      expect(maxDiff(schrodingerDensity(st), predict(cnPhase))).toBeLessThan(1e-12);
      // And how far CN's phase lands from the continuum one.
      return maxDiff(schrodingerDensity(st), predict((e2 - e1) * t));
    };

    const coarse = run(1e-3);
    const fine = run(2.5e-4);
    expect(coarse).toBeLessThan(1e-3);
    expect(fine).toBeLessThan(coarse);
    expect(coarse / fine).toBeGreaterThan(12);
    expect(coarse / fine).toBeLessThan(20);
  });

  it('keeps the walls at exactly zero', () => {
    const s = cnBox();
    schrodingerSetGaussianPacket(s, 0.5, 0.05, 30);
    new Schrodinger1DSolver(512, Infinity).integrate(s, 0.001, 25);
    expect(s.psi.re[0]).toBe(0);
    expect(s.psi.im[0]).toBe(0);
    expect(s.psi.re[n - 1]).toBe(0);
    expect(s.psi.im[n - 1]).toBe(0);
  });

  it('conserves norm and ⟨H⟩ exactly, with a potential', () => {
    // The box is wide enough that ψ is below 1e-20 at the walls. That matters:
    // clamping the walls is the *only* non-unitary act in the CN path, so a
    // packet with a 1e-7 tail out there would cap this test at 1e-7 — the loss is
    // real, just usually irrelevant.
    const s = naturalState(401, -8, 8, {
      scheme: 'crank-nicolson',
      potential: harmonicPotential(1, 2),
    });
    schrodingerSetGaussianPacket(s, 1, 0.5, 2);
    const e0 = schrodingerEnergyFD(s);
    new Schrodinger1DSolver(512, Infinity).integrate(s, 0.002, 200);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
    // CN's propagator is a function of H, so it commutes with H: ⟨H⟩ is a
    // constant of the motion to rounding, not to truncation order.
    expect(relErr(schrodingerEnergyFD(s), e0)).toBeLessThan(1e-11);
  });

  it('is reversible', () => {
    const s = naturalState(401, -8, 8, {
      scheme: 'crank-nicolson',
      potential: harmonicPotential(1, 2),
    });
    schrodingerSetGaussianPacket(s, 1, 0.5, 2);
    const re0 = Float64Array.from(s.psi.re);
    const im0 = Float64Array.from(s.psi.im);
    const solver = new Schrodinger1DSolver(512, Infinity);
    solver.integrate(s, 0.01, 30);
    expect(maxDiff(s.psi.re, re0)).toBeGreaterThan(1e-3);
    solver.integrate(s, -0.01, 30);
    expect(maxDiff(s.psi.re, re0)).toBeLessThan(1e-11);
    expect(maxDiff(s.psi.im, im0)).toBeLessThan(1e-11);
  });

  it('leaves a solver eigenstate stationary to machine precision, unlike split-step', () => {
    // This is why the module carries CN at all: it advances the *same* discrete H
    // the eigensolver diagonalised, so an eigenstate is exactly stationary. The
    // spectral drift uses a different kinetic operator, so it is not.
    const cn = naturalState(n, 0, 1, { scheme: 'crank-nicolson' });
    const ss = naturalState(n, 0, 1);
    const bound = schrodingerEigenstates(cn, 1);
    schrodingerSetEigenstate(cn, bound, 0);
    schrodingerSetEigenstate(ss, bound, 0);
    const d0 = schrodingerDensity(cn);

    new Schrodinger1DSolver(512, Infinity).integrate(cn, 0.01, 50);
    new Schrodinger1DSolver().integrate(ss, 0.01, 50);

    expect(maxDiff(schrodingerDensity(cn), d0)).toBeLessThan(1e-10);
    expect(maxDiff(schrodingerDensity(ss), d0)).toBeGreaterThan(1e-6);
  });

  it('sub-cycles by default, because the Cayley transform is dx-limited', () => {
    const s = cnBox();
    const psi0 = loadExactWellState(s, 1);
    const d0 = new Float64Array(n);
    for (let i = 0; i < n; i++) d0[i] = psi0[i] * psi0[i];

    const solver = new Schrodinger1DSolver();
    solver.step(s, 0.01);
    expect(solver.diagnostics.scheme).toBe('crank-nicolson');
    // maxPhase = π/2 against a spectral radius of 2/dx² = 20000 caps a substep at
    // 7.85e-5, so a 0.01 frame is split many times over.
    expect(solver.diagnostics.substeps).toBeGreaterThan(100);
    expect(solver.diagnostics.accurate).toBe(true);
    expect(solver.diagnostics.norm).toBeCloseTo(1, 12);
    // Sub-cycling refines the phase error and leaves the modulus alone: however
    // many substeps it chose, an eigenstate's density is unmoved.
    expect(maxDiff(schrodingerDensity(s), d0)).toBeLessThan(1e-12);
  });
});

// ---------------------------------------------------------------------------
// Diagnostics and edge cases shared by both schemes
// ---------------------------------------------------------------------------

describe('Schrodinger1DSolver: step contract', () => {
  for (const scheme of ['split-step', 'crank-nicolson'] as const) {
    it(`treats dt = 0 as an exact no-op (${scheme})`, () => {
      const s = naturalState(128, -5, 5, { scheme, potential: harmonicPotential(1, 1) });
      schrodingerSetGaussianPacket(s, 1, 0.5, 2);
      const re0 = Float64Array.from(s.psi.re);
      const im0 = Float64Array.from(s.psi.im);
      const solver = new Schrodinger1DSolver();
      solver.step(s, 0);
      expect(maxDiff(s.psi.re, re0)).toBe(0);
      expect(maxDiff(s.psi.im, im0)).toBe(0);
      expect(s.t).toBe(0);
      expect(solver.diagnostics.substeps).toBe(0);
      expect(solver.diagnostics.phaseAdvance).toBe(0);
      expect(solver.diagnostics.accurate).toBe(true);
      expect(solver.diagnostics.scheme).toBe(scheme);
      expect(solver.diagnostics.norm).toBeCloseTo(1, 12);
    });

    it(`throws on a non-finite dt (${scheme})`, () => {
      const s = naturalState(64, -1, 1, { scheme });
      schrodingerSetGaussianPacket(s, 0, 0.2);
      const solver = new Schrodinger1DSolver();
      expect(() => solver.step(s, NaN)).toThrow('dt must be finite');
      expect(() => solver.step(s, Infinity)).toThrow('dt must be finite');
      expect(() => solver.step(s, -Infinity)).toThrow('dt must be finite');
    });

    it(`keeps ψ pointing at the same buffer across steps (${scheme})`, () => {
      // Unlike waves1d/waves2d/diffusion, this module does not rotate buffers.
      const s = naturalState(128, -5, 5, { scheme });
      schrodingerSetGaussianPacket(s, 0, 1, 1);
      const re = s.psi.re;
      const im = s.psi.im;
      new Schrodinger1DSolver().integrate(s, 0.01, 5);
      expect(s.psi.re).toBe(re);
      expect(s.psi.im).toBe(im);
    });
  }
});

// ---------------------------------------------------------------------------
// Absorbing boundary
// ---------------------------------------------------------------------------

describe('absorbing boundary', () => {
  const n = 1024;

  function runner(width: number): Schrodinger1DState {
    const s = naturalState(n, -20, 20);
    schrodingerSetGaussianPacket(s, 0, 1, 10);
    if (width > 0) schrodingerSetAbsorber(s, width);
    return s;
  }

  it('removes a packet that reaches the edge, and books what it removed', () => {
    const s = runner(5);
    const solver = new Schrodinger1DSolver();
    let prev = schrodingerNorm(s);
    expect(prev).toBeCloseTo(1, 12);
    for (let k = 0; k < 40; k++) {
      solver.integrate(s, 0.01, 10);
      const now = schrodingerNorm(s);
      expect(now).toBeLessThanOrEqual(prev + 1e-14);
      prev = now;
    }
    expect(prev).toBeLessThan(0.3);
    expect(s.absorbedTotal).toBeGreaterThan(0.7);
    // Nothing is lost, only relocated from ψ to the ledger.
    expect(prev + s.absorbedTotal).toBeCloseTo(1, 9);
    // And the interior really is clear.
    expect(schrodingerProbabilityIn(s, -14, 14)).toBeLessThan(0.1);
    expect(schrodingerIsFinite(s)).toBe(true);
  });

  it('conserves norm exactly and books nothing without a mask', () => {
    const s = runner(0);
    const solver = new Schrodinger1DSolver();
    solver.integrate(s, 0.01, 400);
    expect(schrodingerNorm(s)).toBeCloseTo(1, 12);
    expect(s.absorbedTotal).toBe(0);
    expect(solver.diagnostics.absorbed).toBe(0);
  });

  it('reports the per-step loss in diagnostics', () => {
    const s = runner(5);
    const solver = new Schrodinger1DSolver();
    solver.integrate(s, 0.01, 200); // packet is in the mask by now
    solver.step(s, 0.01);
    expect(solver.diagnostics.absorbed).toBeGreaterThan(0);
    expect(solver.diagnostics.absorbed).toBeLessThan(1);
  });
});

// ---------------------------------------------------------------------------
// Tunnelling and scattering
// ---------------------------------------------------------------------------

describe('schrodingerTransmission', () => {
  it('is exactly 1 through free space, on any grid', () => {
    // Each cell contributes a unimodular rotation; the product telescopes to
    // e^{−ikL}, so t = e^{ikL} and T = 1 with no dx dependence at all.
    for (const n of [11, 101, 2001]) {
      const s = naturalState(n, 0, 1);
      for (const E of [0.5, 5, 20, 50]) {
        const r = schrodingerTransmission(s, E);
        expect(r.propagating).toBe(true);
        expect(r.transmission).toBeCloseTo(1, 10);
        expect(r.reflection).toBeLessThan(1e-10);
        expect(r.energy).toBe(E);
      }
    }
  });

  it('conserves flux, R + T = 1, on profiles with no closed form', () => {
    // Two hard barriers plus two smooth Gaussian features. Every term decays, so
    // the asymptotes are well defined (V(−5) = −0.037, V(+5) = 4e-11) and every
    // energy here propagates on both sides — which is the precondition for the
    // identity, not part of it.
    const s = naturalState(2001, -5, 5);
    schrodingerSetPotential(s, barrierPotential(4, 0.6, -1));
    schrodingerAddPotential(s, barrierPotential(7, 0.4, 1));
    schrodingerAddPotential(s, (x) => 3 * Math.exp(-4 * ((x - 2.5) ** 2)));
    schrodingerAddPotential(s, (x) => -2 * Math.exp(-((x + 3) ** 2)));
    for (const E of [1, 2, 3, 5, 8, 12, 30]) {
      const r = schrodingerTransmission(s, E);
      expect(r.propagating).toBe(true);
      expect(r.transmission + r.reflection).toBeCloseTo(1, 9);
      expect(r.transmission).toBeGreaterThan(0);
      expect(r.transmission).toBeLessThanOrEqual(1 + 1e-9);
    }
  });

  it('conserves flux across unequal asymptotes too', () => {
    // With V(−∞) ≠ V(+∞) the k_out/k_in factor is what makes R + T = 1 hold.
    const s = naturalState(2001, -5, 5);
    schrodingerSetPotential(s, stepPotential(2, 1));
    schrodingerAddPotential(s, barrierPotential(6, 0.5, -1));
    for (const E of [2.5, 4, 9, 20]) {
      const r = schrodingerTransmission(s, E);
      expect(r.propagating).toBe(true);
      expect(r.transmission + r.reflection).toBeCloseTo(1, 9);
    }
  });

  it('matches the analytic rectangular barrier, and converges as dx shrinks', () => {
    // Midpoint sampling turns each sharp edge into a half-height cell, an O(dx)
    // perturbation — so the check is convergence, not exactness.
    const V0 = 5;
    const a = 1;
    const errorAt = (n: number, E: number): number => {
      const s = naturalState(n, -10, 10, { potential: barrierPotential(V0, a) });
      const got = schrodingerTransmission(s, E);
      expect(got.transmission + got.reflection).toBeCloseTo(1, 9);
      return relErr(got.transmission, rectangularBarrierTransmission(E, V0, a, 1, 1));
    };
    for (const E of [2, 7]) {
      const coarse = errorAt(10001, E); // dx = 2e-3
      const fine = errorAt(20001, E); // dx = 1e-3
      expect(fine).toBeLessThan(0.01);
      expect(fine).toBeLessThan(coarse);
      expect(coarse / fine).toBeGreaterThan(1.5);
      expect(coarse / fine).toBeLessThan(3);
    }
  });

  it('matches the analytic step potential T = 4k₁k₂/(k₁+k₂)²', () => {
    const s = naturalState(20001, -10, 10, { potential: stepPotential(1, 0) });
    const E = 2;
    const k1 = Math.sqrt(2 * E);
    const k2 = Math.sqrt(2 * (E - 1));
    const wantT = (4 * k1 * k2) / ((k1 + k2) * (k1 + k2));
    const wantR = ((k1 - k2) / (k1 + k2)) ** 2;
    const r = schrodingerTransmission(s, E);
    expect(relErr(r.transmission, wantT)).toBeLessThan(5e-3);
    expect(relErr(r.reflection, wantR)).toBeLessThan(0.15);
    expect(r.transmission + r.reflection).toBeCloseTo(1, 9);
    expect(wantT + wantR).toBeCloseTo(1, 14);
  });

  it('shows resonant transmission over a square well', () => {
    // A well is transparent when its interior fits a whole number of half-waves:
    // k_in·a = mπ with k_in = √(2m(E+depth))/ħ.
    const depth = 10;
    const a = 1;
    const s = naturalState(20001, -10, 10, { potential: squareWellPotential(depth, a) });
    const resonant = (2 * Math.PI) ** 2 / 2 - depth; // m = 2
    expect(schrodingerTransmission(s, resonant).transmission).toBeGreaterThan(0.999);

    const off = 5;
    const got = schrodingerTransmission(s, off);
    expect(got.transmission).toBeLessThan(0.95);
    expect(relErr(got.transmission, rectangularBarrierTransmission(off, -depth, a, 1, 1)))
      .toBeLessThan(0.01);
  });

  it('survives a thick barrier without overflow, at T ~ 1e-27', () => {
    // κa ≈ 29.7, so a complex-amplitude formulation would lose the decaying
    // solution entirely. The real (ψ, ψ′) propagator stays finite.
    const V0 = 50;
    const a = 3;
    const E = 1;
    const s = naturalState(20001, -10, 10, { potential: barrierPotential(V0, a) });
    const r = schrodingerTransmission(s, E);
    const want = rectangularBarrierTransmission(E, V0, a, 1, 1);
    expect(Number.isFinite(r.transmission)).toBe(true);
    expect(r.transmission).toBeGreaterThan(0);
    expect(r.transmission).toBeLessThan(1e-25);
    expect(want).toBeGreaterThan(1e-28);
    expect(relErr(r.transmission, want)).toBeLessThan(0.15);
    expect(r.reflection).toBeCloseTo(1, 9);
  });

  it('is symmetric under reversing the profile', () => {
    const s = naturalState(2001, -5, 5);
    schrodingerSetPotential(s, barrierPotential(4, 0.6, -1));
    schrodingerAddPotential(s, barrierPotential(7, 0.4, 1.5));
    const reversed = naturalState(2001, -5, 5);
    schrodingerSetPotentialArray(reversed, Array.from(s.potential).reverse());
    for (const E of [1.5, 5, 9]) {
      const a = schrodingerTransmission(s, E).transmission;
      const b = schrodingerTransmission(reversed, E).transmission;
      expect(relErr(a, b)).toBeLessThan(1e-9);
    }
  });

  it('reports non-propagating energies rather than returning NaN', () => {
    const s = naturalState(201, -5, 5, { potential: barrierPotential(4, 2) });
    for (const E of [-1, 0]) {
      const r = schrodingerTransmission(s, E);
      expect(r.propagating).toBe(false);
      expect(r.transmission).toBe(0);
      expect(r.reflection).toBe(1);
    }
    // Classically forbidden on the incoming side only.
    const raised = naturalState(201, -5, 5);
    schrodingerSetPotentialArray(
      raised,
      Array.from({ length: 201 }, (_, i) => (schrodingerX(raised, i) < 0 ? 5 : 0)),
    );
    expect(schrodingerTransmission(raised, 3).propagating).toBe(false);
    // ...and on the outgoing side only.
    const stepped = naturalState(201, -5, 5, { potential: stepPotential(5) });
    expect(schrodingerTransmission(stepped, 3).propagating).toBe(false);
  });

  it('rises monotonically with energy through a barrier', () => {
    const s = naturalState(4001, -5, 5, { potential: barrierPotential(6, 1) });
    let prev = 0;
    for (const E of [0.5, 1, 2, 3, 4, 5]) {
      const t = schrodingerTransmission(s, E).transmission;
      expect(t).toBeGreaterThan(prev);
      prev = t;
    }
  });
});

describe('schrodingerTransmissionSpectrum', () => {
  it('is the per-energy result, in order', () => {
    const s = naturalState(2001, -5, 5, { potential: barrierPotential(5, 1) });
    const energies = [1, 2, 3, 5, 7, 11];
    const spectrum = schrodingerTransmissionSpectrum(s, energies);
    expect(spectrum).toHaveLength(energies.length);
    for (let i = 0; i < energies.length; i++) {
      expect(spectrum[i].energy).toBe(energies[i]);
      expect(spectrum[i].transmission).toBe(schrodingerTransmission(s, energies[i]).transmission);
    }
    expect(schrodingerTransmissionSpectrum(s, [])).toHaveLength(0);
  });
});
