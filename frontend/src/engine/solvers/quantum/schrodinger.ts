/**
 * Numora — the 1D Schrödinger equation: bound states, time evolution, tunneling.
 *
 * `iħ ∂ψ/∂t = −(ħ²/2m) ∂²ψ/∂x² + V(x)ψ` on a node-centred grid, plus the
 * stationary problem `Hψ = Eψ` and the stationary *scattering* problem that gives
 * a transmission coefficient. This is the solver behind Quantum Bound States,
 * Quantum Tunneling and Double Wells.
 *
 * **Two time schemes, and the choice is physical rather than a matter of taste.**
 *
 * - `'split-step'` — Strang splitting with a spectral kinetic operator: half a
 *   potential kick, a full drift in k-space, half a kick. The kinetic term is
 *   exact for any band-limited ψ, so a *free* packet is propagated to roundoff
 *   with no dispersion error at all. The FFT makes the box **periodic**: a packet
 *   that reaches an edge reappears at the other one. Right for wave packets and
 *   scattering (with an absorber); wrong for a state pressed against a wall.
 * - `'crank-nicolson'` — the Cayley transform `(I + iHδ)ψ⁺ = (I − iHδ)ψ` with
 *   `δ = dt/2ħ`, solved as one complex tridiagonal system per step. Hard walls
 *   (ψ = 0 at both end nodes) and, crucially, *the same* discrete `H` the
 *   eigensolver diagonalises — so an eigenstate returned by
 *   `schrodingerEigenstates` is stationary under this propagator to machine
 *   precision. Under split-step it is not: the spectral kinetic operator and the
 *   3-point one have different eigenvectors, and a "stationary" state visibly
 *   breathes. That is the reason both schemes exist.
 *
 * **Unitarity is exact in both, and that is the invariant to lean on.** The
 * split-step propagator is a product of pointwise phases and unitary transforms;
 * the Cayley transform of a Hermitian `H` is unitary for any `dt`. Neither
 * conserves norm merely "well" — they conserve it to roundoff, so any norm drift
 * beyond ~1e-13 means a real bug, not accumulated error. The one exception is a
 * deliberate absorber, whose losses are reported separately as `absorbed`.
 *
 * **Sub-cycling is about accuracy, not stability.** Both schemes are
 * unconditionally stable, so nothing forces a step size — but a step that
 * advances some phase by more than π aliases it, and the picture then evolves
 * confidently in the wrong direction. `step` splits `dt` until the worst phase
 * advance is under `maxPhase` and reports what it did. Only a non-finite `dt`
 * throws, matching every other solver here.
 *
 * **Eigenvectors come back padded to full grid length.** `H` acts on the `n − 2`
 * interior nodes (ψ = 0 on the walls), but every array this module hands out has
 * length `n`, with the zeros written in. The interior↔full index shift lives in
 * exactly one place; letting it out into caller code is how a plot ends up
 * shifted by one cell against its own potential.
 *
 * **`state.psi` is stable across steps.** A deliberate divergence from
 * `waves1d`/`waves2d`/`diffusion`, which rotate buffers and hand you a different
 * `Float64Array` every step: here the update is written back in place, so a
 * cached reference stays valid. Copying `n` complex numbers per step is far
 * cheaper than the class of bug the rotation convention causes when a scheme —
 * like CN — cannot write its output into its input anyway.
 *
 * **SI throughout.** ħ ≈ 1.05e-34 and mₑ ≈ 9.1e-31 are nowhere near float64's
 * limits, so the usual argument for atomic units does not apply; and every other
 * solver in the engine is SI, so a scene mixing a QM readout with a classical one
 * needs no conversion. `hbar` and `mass` are nevertheless config fields, so
 * `hbar = mass = 1` gives natural units for a demonstration or a test.
 */

import {
  type ComplexArray,
  makeComplexArray,
  totalProbability,
  normalizeWavefunction,
  fft,
  fftAngularFreq,
} from '../symbolic/complex';
import { tridiagonalEigen } from '../symbolic/linalg';

/**
 * Reduced Planck constant in J·s, electron rest mass in kg, elementary charge in
 * C (the J↔eV bridge).
 *
 * Same values as `units.ts`'s `PHYSICAL_CONSTANTS`, restated rather than
 * imported: this module sits below `units.ts` in the layering, as every solver
 * here does. The tests check the two tables against each other, which is where a
 * drift between them would surface.
 */
export const HBAR = 1.054571817e-34;
export const ELECTRON_MASS = 9.1093837015e-31;
export const ELEMENTARY_CHARGE = 1.602176634e-19;

/** Joules to electron-volts, and back. QM energies are quoted in eV everywhere. */
export function joulesToEv(joules: number): number {
  return joules / ELEMENTARY_CHARGE;
}
export function evToJoules(ev: number): number {
  return ev * ELEMENTARY_CHARGE;
}

/** Which propagator `Schrodinger1DSolver.step` uses. See the module note. */
export type SchrodingerScheme = 'split-step' | 'crank-nicolson';

export interface Schrodinger1DConfig {
  /** Node count, ≥ 5. Four nodes leaves two interior unknowns, which is not a spectrum. */
  n: number;
  xMin?: number;
  xMax?: number;
  /** Particle mass in kg. Default the electron mass. */
  mass?: number;
  /** Override ħ — set `hbar = mass = 1` for natural units. */
  hbar?: number;
  /** Sampled at every node to fill `V`. Default the free particle, `V ≡ 0`. */
  potential?: (x: number) => number;
  scheme?: SchrodingerScheme;
}

export interface Schrodinger1DState {
  readonly n: number;
  readonly xMin: number;
  readonly xMax: number;
  /** `(xMax − xMin) / (n − 1)`. Node-centred, matching `field/grid.ts` and `waves1d.ts`. */
  readonly dx: number;
  readonly mass: number;
  readonly hbar: number;
  /**
   * The wavefunction, in place across steps — see the module note. Not
   * normalised by construction; `schrodingerNormalize` is called by every
   * initial-state helper here.
   */
  readonly psi: ComplexArray;
  /** Potential energy per node, in joules. */
  readonly potential: Float64Array;
  /**
   * Bumped by every potential mutation. `Schrodinger1DSolver` caches its phase
   * tables against this, so a potential edited mid-run cannot leave a stale kick
   * in place — the failure that looks like the barrier moving one frame late.
   */
  potentialVersion: number;
  /**
   * Per-node survival factor applied after each substep, or null. 1 everywhere
   * except inside an absorber. See `schrodingerSetAbsorber`.
   */
  absorber: Float64Array | null;
  scheme: SchrodingerScheme;
  /** Simulated time in seconds. */
  t: number;
  /** Cumulative probability removed by the absorber since `t = 0`. */
  absorbedTotal: number;
  /**
   * FFT angular frequencies for this grid, `2π·fftfreq(n, dx)` in the bin order
   * `fft` produces. Cached because both the spectral observables and the
   * split-step drift need it every frame and it depends on nothing mutable.
   */
  readonly kGrid: Float64Array;
  /** Internal FFT scratch, owned by the state so the per-frame path allocates nothing. */
  readonly scratchRe: Float64Array;
  readonly scratchIm: Float64Array;
}

/** What the last `step` actually did. */
export interface SchrodingerDiagnostics {
  scheme: SchrodingerScheme;
  /** How many substeps the requested `dt` was split into. */
  substeps: number;
  /** Worst phase advance in radians over one substep — the accuracy measure. */
  phaseAdvance: number;
  /** False when even `maxSubsteps` could not get `phaseAdvance` under `maxPhase`. */
  accurate: boolean;
  /** `∫|ψ|²dx` after the step. Unitary schemes hold this at 1 to roundoff. */
  norm: number;
  /** Probability removed by the absorber during this call, 0 without one. */
  absorbed: number;
}

/** Lowest eigenpairs of the discrete Hamiltonian. */
export interface BoundStates {
  /** Ascending energies in joules. Index 0 is the ground state, i.e. `n = 1`. */
  energies: number[];
  /**
   * `states[i]` is the real eigenfunction for `energies[i]`, length `n`, zero at
   * both end nodes, normalised so `Σ|ψ|²dx = 1` — the physics convention, not
   * the `Σψ² = 1` a bare eigensolver returns.
   */
  states: Float64Array[];
  /** Grid spacing the normalisation was taken with respect to. */
  dx: number;
}

/** One energy's worth of stationary scattering off the potential. */
export interface ScatteringResult {
  energy: number;
  /** `T = (k_out/k_in)|t|²`. Zero when the energy is below either asymptote. */
  transmission: number;
  /** `R = |r|²`. `R + T = 1` whenever both asymptotes are propagating. */
  reflection: number;
  /** True when there is a propagating wave on both sides, so T and R mean something. */
  propagating: boolean;
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/** World x of node `i`. */
export function schrodingerX(state: Schrodinger1DState, i: number): number {
  return state.xMin + i * state.dx;
}

export function makeSchrodinger1D(config: Schrodinger1DConfig): Schrodinger1DState {
  const { n } = config;
  if (!Number.isInteger(n) || n < 5) {
    throw new Error(`makeSchrodinger1D: need at least 5 nodes, got ${n}`);
  }
  const xMin = config.xMin ?? 0;
  const xMax = config.xMax ?? 1;
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || xMax <= xMin) {
    throw new Error(`makeSchrodinger1D: need xMin < xMax, got [${xMin}, ${xMax}]`);
  }
  const mass = config.mass ?? ELECTRON_MASS;
  const hbar = config.hbar ?? HBAR;
  if (!Number.isFinite(mass) || mass <= 0) {
    throw new Error(`makeSchrodinger1D: mass must be positive and finite, got ${mass}`);
  }
  if (!Number.isFinite(hbar) || hbar <= 0) {
    throw new Error(`makeSchrodinger1D: hbar must be positive and finite, got ${hbar}`);
  }

  const dx = (xMax - xMin) / (n - 1);
  const state: Schrodinger1DState = {
    n,
    xMin,
    xMax,
    dx,
    mass,
    hbar,
    psi: makeComplexArray(n),
    potential: new Float64Array(n),
    potentialVersion: 0,
    absorber: null,
    scheme: config.scheme ?? 'split-step',
    t: 0,
    absorbedTotal: 0,
    kGrid: fftAngularFreq(n, dx),
    scratchRe: new Float64Array(n),
    scratchIm: new Float64Array(n),
  };
  if (config.potential) schrodingerSetPotential(state, config.potential);
  return state;
}

/** Sample `v(x)` at every node. Bumps `potentialVersion`. */
export function schrodingerSetPotential(
  state: Schrodinger1DState,
  v: (x: number) => number,
): void {
  const { n, potential } = state;
  for (let i = 0; i < n; i++) potential[i] = v(schrodingerX(state, i));
  state.potentialVersion++;
}

/** Copy a prebuilt potential array in. Length must match the grid. */
export function schrodingerSetPotentialArray(
  state: Schrodinger1DState,
  v: ArrayLike<number>,
): void {
  if (v.length !== state.n) {
    throw new Error(
      `schrodingerSetPotentialArray: expected ${state.n} entries, got ${v.length}`,
    );
  }
  for (let i = 0; i < state.n; i++) state.potential[i] = v[i];
  state.potentialVersion++;
}

/** Add `v(x)` on top of the existing potential — a bias field over a well, say. */
export function schrodingerAddPotential(
  state: Schrodinger1DState,
  v: (x: number) => number,
): void {
  const { n, potential } = state;
  for (let i = 0; i < n; i++) potential[i] += v(schrodingerX(state, i));
  state.potentialVersion++;
}

/**
 * A cosine taper in the outer `width` metres of each edge, applied after every
 * substep so an outgoing packet leaves instead of wrapping around.
 *
 * Deliberately non-unitary: the removed probability is reported as `absorbed` and
 * accumulated in `state.absorbedTotal`, so the norm drift a correctness gate
 * watches stays a clean signal rather than being swamped by intended loss. Only
 * meaningful for `'split-step'`, whose periodicity is what makes a packet come
 * back; CN's hard walls reflect instead, which no mask can fix.
 *
 * `width = 0` removes the absorber.
 */
export function schrodingerSetAbsorber(state: Schrodinger1DState, width: number): void {
  if (!Number.isFinite(width) || width < 0) {
    throw new Error(`schrodingerSetAbsorber: width must be finite and non-negative, got ${width}`);
  }
  if (width === 0) {
    state.absorber = null;
    return;
  }
  const { n } = state;
  const mask = new Float64Array(n);
  mask.fill(1);
  for (let i = 0; i < n; i++) {
    const x = schrodingerX(state, i);
    const dLeft = x - state.xMin;
    const dRight = state.xMax - x;
    const d = Math.min(dLeft, dRight);
    if (d < width) {
      // cos^{1/8} is the standard soft taper: gentle enough that the mask itself
      // does not reflect, which a hard cutoff very much does.
      mask[i] = Math.pow(Math.cos((Math.PI * (width - d)) / (2 * width)), 0.125);
    }
  }
  state.absorber = mask;
}

// ---------------------------------------------------------------------------
// Potential library — the Quantum Bound States catalogue
// ---------------------------------------------------------------------------

/**
 * `V = ½mω²(x − x₀)²`. Takes the mass so the caller cannot pair a potential with
 * a different mass than the state it is sampled into — the slip that turns
 * `E = (n+½)ħω` into a number nothing matches.
 */
export function harmonicPotential(
  mass: number,
  omega: number,
  center = 0,
): (x: number) => number {
  const half = 0.5 * mass * omega * omega;
  return (x) => {
    const d = x - center;
    return half * d * d;
  };
}

/** `−depth` inside a well of the given width, 0 outside. `depth > 0`. */
export function squareWellPotential(
  depth: number,
  width: number,
  center = 0,
): (x: number) => number {
  const half = 0.5 * width;
  return (x) => (Math.abs(x - center) <= half ? -depth : 0);
}

/** `+height` inside a barrier of the given width, 0 outside. */
export function barrierPotential(
  height: number,
  width: number,
  center = 0,
): (x: number) => number {
  const half = 0.5 * width;
  return (x) => (Math.abs(x - center) <= half ? height : 0);
}

/**
 * Two square wells of `wellWidth`, their centres `separation` apart.
 *
 * The tunnel-split double well: the two lowest states come out as a symmetric /
 * antisymmetric pair whose energy gap is the tunneling rate through the middle
 * barrier, which is the entire point of the sim.
 */
export function doubleWellPotential(
  depth: number,
  wellWidth: number,
  separation: number,
  center = 0,
): (x: number) => number {
  const half = 0.5 * wellWidth;
  const a = center - 0.5 * separation;
  const b = center + 0.5 * separation;
  return (x) => (Math.abs(x - a) <= half || Math.abs(x - b) <= half ? -depth : 0);
}

/** `V = slope·(x − x₀)` — a uniform force `−slope`, i.e. a biased well. */
export function linearPotential(slope: number, center = 0): (x: number) => number {
  return (x) => slope * (x - center);
}

/** 0 to the left of `at`, `height` to the right. The step-scattering case. */
export function stepPotential(height: number, at = 0): (x: number) => number {
  return (x) => (x < at ? 0 : height);
}

// ---------------------------------------------------------------------------
// Analytic references — what a readout displays, and what the tests compare to
// ---------------------------------------------------------------------------

/**
 * Infinite square well: `Eₙ = n²π²ħ²/(2mL²)`, `n ≥ 1`.
 *
 * The continuum answer. A finite grid sits *above* it by O((L/n_nodes)²) — see
 * `schrodingerEigenstates`, whose discrete spectrum this is the limit of.
 */
export function infiniteWellEnergy(n: number, length: number, mass: number, hbar = HBAR): number {
  const t = (n * Math.PI * hbar) / length;
  return (t * t) / (2 * mass);
}

/** Harmonic oscillator: `Eₙ = (n + ½)ħω`, `n ≥ 0`. */
export function harmonicEnergy(n: number, omega: number, hbar = HBAR): number {
  return (n + 0.5) * hbar * omega;
}

/**
 * Rectangular barrier transmission, exactly.
 *
 * `E < V₀`:  `T = [1 + V₀²sinh²(κa) / (4E(V₀−E))]⁻¹`, `κ = √(2m(V₀−E))/ħ`
 * `E > V₀`:  `T = [1 + V₀²sin²(k₂a) / (4E(E−V₀))]⁻¹`, `k₂ = √(2m(E−V₀))/ħ`
 * `E = V₀`:  `T = [1 + mV₀a²/(2ħ²)]⁻¹`, the removable singularity between them.
 *
 * The `E > V₀` branch is the interesting one: `T = 1` exactly whenever
 * `k₂a = mπ`, so a barrier can be perfectly transparent to a particle with
 * *more* than enough energy to cross it and opaque to a slightly faster one.
 * Both branches are the same analytic function of `E`; the split is only to keep
 * real arithmetic.
 */
export function rectangularBarrierTransmission(
  energy: number,
  barrierHeight: number,
  barrierWidth: number,
  mass: number,
  hbar = HBAR,
): number {
  const E = energy;
  const V0 = barrierHeight;
  const a = barrierWidth;
  if (!(E > 0)) return 0;
  if (a <= 0 || V0 === 0) return 1;

  // A well rather than a barrier is the E > V0 branch with V0 < 0; the formula
  // carries through unchanged, which is why the sign is not special-cased.
  if (E === V0) {
    return 1 / (1 + (mass * V0 * a * a) / (2 * hbar * hbar));
  }
  if (E < V0) {
    const kappa = Math.sqrt(2 * mass * (V0 - E)) / hbar;
    const s = Math.sinh(kappa * a);
    return 1 / (1 + ((V0 * V0) * s * s) / (4 * E * (V0 - E)));
  }
  const k2 = Math.sqrt(2 * mass * (E - V0)) / hbar;
  const s = Math.sin(k2 * a);
  return 1 / (1 + ((V0 * V0) * s * s) / (4 * E * (E - V0)));
}

// ---------------------------------------------------------------------------
// Initial states
// ---------------------------------------------------------------------------

/** Rescale so `∫|ψ|²dx = 1`. Returns the norm divided out. */
export function schrodingerNormalize(state: Schrodinger1DState): number {
  return normalizeWavefunction(state.psi, state.dx);
}

/**
 * Minimum-uncertainty Gaussian packet:
 * `ψ = (2πσ²)^{−1/4} exp(−(x−x₀)²/4σ²) e^{ik₀x}`.
 *
 * So `⟨x⟩ = x₀`, `σ_x = σ`, `⟨p⟩ = ħk₀`, `σ_p = ħ/2σ` and `σ_xσ_p = ħ/2`
 * exactly. Free evolution then spreads it as `σ(t)² = σ² + (ħt/2mσ)²` while the
 * centroid moves at the group velocity `ħk₀/m` — the pair of closed forms this
 * module's time evolution is checked against.
 *
 * Normalised numerically afterwards, so truncation at the box edges cannot leave
 * the discrete norm slightly off 1 and quietly bias every expectation value.
 */
export function schrodingerSetGaussianPacket(
  state: Schrodinger1DState,
  x0: number,
  sigma: number,
  k0 = 0,
): void {
  if (!Number.isFinite(sigma) || sigma <= 0) {
    throw new Error(`schrodingerSetGaussianPacket: sigma must be positive and finite, got ${sigma}`);
  }
  const { n, psi } = state;
  const amp = Math.pow(2 * Math.PI * sigma * sigma, -0.25);
  const inv4s2 = 1 / (4 * sigma * sigma);
  for (let i = 0; i < n; i++) {
    const x = schrodingerX(state, i);
    const d = x - x0;
    const env = amp * Math.exp(-d * d * inv4s2);
    const phase = k0 * x;
    psi.re[i] = env * Math.cos(phase);
    psi.im[i] = env * Math.sin(phase);
  }
  schrodingerNormalize(state);
}

/** `ψ = e^{ikx}`, normalised over the box. Only sensible with periodic split-step. */
export function schrodingerSetPlaneWave(state: Schrodinger1DState, k: number): void {
  const { n, psi } = state;
  for (let i = 0; i < n; i++) {
    const phase = k * schrodingerX(state, i);
    psi.re[i] = Math.cos(phase);
    psi.im[i] = Math.sin(phase);
  }
  schrodingerNormalize(state);
}

/** Load eigenstate `index` from a `BoundStates` as a real ψ. */
export function schrodingerSetEigenstate(
  state: Schrodinger1DState,
  bound: BoundStates,
  index: number,
): void {
  const v = bound.states[index];
  if (!v) throw new Error(`schrodingerSetEigenstate: no eigenstate at index ${index}`);
  const { n, psi } = state;
  for (let i = 0; i < n; i++) {
    psi.re[i] = v[i];
    psi.im[i] = 0;
  }
}

/**
 * `ψ = Σ cₙ φₙ`, then normalised.
 *
 * Real coefficients only — a relative *phase* between eigenstates is what makes
 * a superposition slosh, and it is cleaner to get it by evolving in time than by
 * hand-setting complex weights that then disagree with `t = 0`.
 */
export function schrodingerSetSuperposition(
  state: Schrodinger1DState,
  bound: BoundStates,
  coefficients: number[],
): void {
  const { n, psi } = state;
  psi.re.fill(0);
  psi.im.fill(0);
  for (let m = 0; m < coefficients.length; m++) {
    const c = coefficients[m];
    const v = bound.states[m];
    if (!v || c === 0) continue;
    for (let i = 0; i < n; i++) psi.re[i] += c * v[i];
  }
  schrodingerNormalize(state);
}

// ---------------------------------------------------------------------------
// The discrete Hamiltonian and its spectrum
// ---------------------------------------------------------------------------

/**
 * Symmetric tridiagonal `H` over the `n − 2` interior nodes, in the
 * `(diag, offDiag)` form `linalg`'s Sturm routines take (`offDiag[0]` ignored).
 *
 * `H_ii = ħ²/(m dx²) + Vᵢ`, `H_{i,i±1} = −ħ²/(2m dx²)` — the 3-point Laplacian
 * with ψ = 0 on both walls. Exported because the *discrete* spectrum, not the
 * continuum one, is what the CN propagator actually advances, so a caller
 * checking one against the other needs the matrix itself.
 */
export function schrodingerHamiltonian(state: Schrodinger1DState): {
  diag: number[];
  offDiag: number[];
} {
  const { n, dx, mass, hbar, potential } = state;
  const interior = n - 2;
  const kin = (hbar * hbar) / (mass * dx * dx);
  const off = -0.5 * kin;
  const diag = new Array<number>(interior);
  const offDiag = new Array<number>(interior);
  for (let i = 0; i < interior; i++) {
    diag[i] = kin + potential[i + 1];
    offDiag[i] = i === 0 ? 0 : off;
  }
  return { diag, offDiag };
}

/**
 * Lowest `count` eigenpairs by Sturm bisection plus inverse iteration — O(count·n),
 * not the O(n³) a dense eigensolver would spend producing states nobody plots.
 *
 * Energies are the *discrete* ones and sit above the continuum values by
 * O(dx²): for the infinite well the exact discrete answer is
 * `(2ħ²/m dx²)sin²(kπdx/2L)`, whose small-argument limit is
 * `k²π²ħ²/2mL²`. That closed form is deliberately not exported — the tests
 * rederive it, so they check the assembly rather than agreeing with it.
 *
 * Eigenvectors are rescaled from the eigensolver's `Σv² = 1` to the physics
 * convention `Σ|ψ|²dx = 1` and padded with the wall zeros to full length `n`.
 */
export function schrodingerEigenstates(state: Schrodinger1DState, count: number): BoundStates {
  const { n, dx } = state;
  const interior = n - 2;
  const k = Math.max(0, Math.min(count, interior));
  const { diag, offDiag } = schrodingerHamiltonian(state);
  const { values, vectors } = tridiagonalEigen(diag, offDiag, k);

  const states: Float64Array[] = new Array(k);
  const scale = 1 / Math.sqrt(dx);
  for (let m = 0; m < k; m++) {
    const full = new Float64Array(n);
    const v = vectors[m];
    for (let i = 0; i < interior; i++) full[i + 1] = v[i] * scale;
    states[m] = full;
  }
  return { energies: values.slice(0, k), states, dx };
}

// ---------------------------------------------------------------------------
// Observables
// ---------------------------------------------------------------------------

/** `∫|ψ|²dx`. 1 for a normalised state, to roundoff, forever. */
export function schrodingerNorm(state: Schrodinger1DState): number {
  return totalProbability(state.psi, state.dx);
}

/** `|ψ|²` per node, written into `out` if grid-sized. The renderer's density curve. */
export function schrodingerDensity(state: Schrodinger1DState, out?: Float64Array): Float64Array {
  const { n, psi } = state;
  const dst = out && out.length === n ? out : new Float64Array(n);
  for (let i = 0; i < n; i++) dst[i] = psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i];
  return dst;
}

/** `⟨x⟩ = ∫x|ψ|²dx`. */
export function schrodingerExpectationX(state: Schrodinger1DState): number {
  const { n, dx, psi } = state;
  let s = 0;
  for (let i = 0; i < n; i++) {
    s += schrodingerX(state, i) * (psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i]);
  }
  return s * dx;
}

/** `σ_x = √(⟨x²⟩ − ⟨x⟩²)`. */
export function schrodingerSigmaX(state: Schrodinger1DState): number {
  const { n, dx, psi } = state;
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i++) {
    const x = schrodingerX(state, i);
    const p = psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i];
    s1 += x * p;
    s2 += x * x * p;
  }
  const mean = s1 * dx;
  const var2 = s2 * dx - mean * mean;
  return var2 > 0 ? Math.sqrt(var2) : 0;
}

/**
 * `⟨p⟩`, `⟨p²⟩` and `⟨T⟩` from the spectrum of ψ, in one transform.
 *
 * Spectral rather than finite-difference on purpose. The 3-point derivative
 * reports `ħ·sin(k dx)/dx` for a plane wave instead of `ħk`, so a resolved packet
 * would come back with a momentum that disagrees with the group velocity you can
 * watch on screen — a discrepancy that reads as a physics error rather than a
 * discretisation one. Exact for any band-limited ψ.
 *
 * `⟨f⟩ = (dx/n)Σ_k f(k)|ψ̂_k|²` is Parseval for this FFT convention
 * (`Σ_k|ψ̂_k|² = nΣ_j|ψ_j|²`); with `f ≡ 1` it returns the norm, which is the
 * cheap check that the normalisation is right.
 */
export function schrodingerMomentumMoments(state: Schrodinger1DState): {
  p: number;
  p2: number;
  kinetic: number;
} {
  const { n, dx, hbar, mass, psi, kGrid, scratchRe, scratchIm } = state;
  scratchRe.set(psi.re);
  scratchIm.set(psi.im);
  fft(scratchRe, scratchIm);
  let p = 0;
  let p2 = 0;
  for (let i = 0; i < n; i++) {
    const w = scratchRe[i] * scratchRe[i] + scratchIm[i] * scratchIm[i];
    const k = kGrid[i];
    p += hbar * k * w;
    p2 += hbar * hbar * k * k * w;
  }
  const norm = dx / n;
  p *= norm;
  p2 *= norm;
  return { p, p2, kinetic: p2 / (2 * mass) };
}

/** `⟨p⟩` in kg·m/s. */
export function schrodingerExpectationP(state: Schrodinger1DState): number {
  return schrodingerMomentumMoments(state).p;
}

/** `σ_p = √(⟨p²⟩ − ⟨p⟩²)`. */
export function schrodingerSigmaP(state: Schrodinger1DState): number {
  const { p, p2 } = schrodingerMomentumMoments(state);
  const var2 = p2 - p * p;
  return var2 > 0 ? Math.sqrt(var2) : 0;
}

/** `σ_xσ_p`, which Heisenberg bounds below by `ħ/2` — with equality for a Gaussian. */
export function schrodingerUncertaintyProduct(state: Schrodinger1DState): number {
  return schrodingerSigmaX(state) * schrodingerSigmaP(state);
}

/** `⟨V⟩ = ∫V|ψ|²dx` in joules. */
export function schrodingerPotentialEnergy(state: Schrodinger1DState): number {
  const { n, dx, psi, potential } = state;
  let s = 0;
  for (let i = 0; i < n; i++) {
    s += potential[i] * (psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i]);
  }
  return s * dx;
}

/** `⟨T⟩` from the spectral kinetic operator. */
export function schrodingerKineticEnergy(state: Schrodinger1DState): number {
  return schrodingerMomentumMoments(state).kinetic;
}

/**
 * `⟨H⟩ = ⟨T⟩ + ⟨V⟩` in joules — conserved by both propagators for a static `V`,
 * which is the second invariant a correctness gate should watch after the norm.
 */
export function schrodingerEnergy(state: Schrodinger1DState): number {
  return schrodingerKineticEnergy(state) + schrodingerPotentialEnergy(state);
}

/**
 * `⟨H⟩` using the *3-point* kinetic operator instead of the spectral one.
 *
 * The right readout for a Crank–Nicolson run, and the one that ties the two
 * halves of this module together: for an eigenstate from
 * `schrodingerEigenstates` this returns that state's energy exactly, because it
 * is the same matrix. `schrodingerEnergy` returns something O(dx²) away, since
 * the spectral kinetic operator has different eigenvectors — the same difference
 * that makes an eigenstate stationary under CN and slowly breathing under
 * split-step.
 */
export function schrodingerEnergyFD(state: Schrodinger1DState): number {
  const { n, dx, mass, hbar, potential, psi } = state;
  const kin = (hbar * hbar) / (mass * dx * dx);
  const off = -0.5 * kin;
  let s = 0;
  for (let i = 1; i < n - 1; i++) {
    const d = kin + potential[i];
    const hRe = d * psi.re[i] + off * (psi.re[i - 1] + psi.re[i + 1]);
    const hIm = d * psi.im[i] + off * (psi.im[i - 1] + psi.im[i + 1]);
    // Re(ψ*·Hψ); the imaginary part cancels in the sum because H is symmetric.
    s += psi.re[i] * hRe + psi.im[i] * hIm;
  }
  return s * dx;
}

/**
 * Probability current `j = (ħ/m)·Im(ψ*∂ψ/∂x)` per node, central differences,
 * one-sided at the ends.
 *
 * Finite-difference here, unlike the momentum moments: `j(x)` is a *local*
 * quantity and a spectral derivative would smear a localised feature across the
 * whole box. The price is the same `sin(k dx)/(k dx)` factor on a plane wave,
 * which is a resolution question rather than a wrong sign.
 */
export function schrodingerCurrent(state: Schrodinger1DState, out?: Float64Array): Float64Array {
  const { n, dx, hbar, mass, psi } = state;
  const dst = out && out.length === n ? out : new Float64Array(n);
  const s = hbar / mass;
  for (let i = 0; i < n; i++) {
    let dre: number;
    let dim: number;
    if (i === 0) {
      dre = (psi.re[1] - psi.re[0]) / dx;
      dim = (psi.im[1] - psi.im[0]) / dx;
    } else if (i === n - 1) {
      dre = (psi.re[n - 1] - psi.re[n - 2]) / dx;
      dim = (psi.im[n - 1] - psi.im[n - 2]) / dx;
    } else {
      dre = (psi.re[i + 1] - psi.re[i - 1]) / (2 * dx);
      dim = (psi.im[i + 1] - psi.im[i - 1]) / (2 * dx);
    }
    // Im(ψ*ψ') = re·dim − im·dre
    dst[i] = s * (psi.re[i] * dim - psi.im[i] * dre);
  }
  return dst;
}

/** `∫_a^b |ψ|²dx` — the probability of finding the particle in a region. */
export function schrodingerProbabilityIn(
  state: Schrodinger1DState,
  a: number,
  b: number,
): number {
  const { n, dx, psi } = state;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const x = schrodingerX(state, i);
    if (x < lo || x > hi) continue;
    s += psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i];
  }
  return s * dx;
}

/** True when every entry of ψ and `V` is finite — the guard before rendering. */
export function schrodingerIsFinite(state: Schrodinger1DState): boolean {
  const { n, psi, potential } = state;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(psi.re[i]) || !Number.isFinite(psi.im[i])) return false;
    if (!Number.isFinite(potential[i])) return false;
  }
  return true;
}

/** Per-node samples for a renderer: position, amplitude parts, density, potential. */
export function schrodingerSamples(state: Schrodinger1DState): {
  x: number;
  re: number;
  im: number;
  density: number;
  potential: number;
}[] {
  const { n, psi, potential } = state;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      x: schrodingerX(state, i),
      re: psi.re[i],
      im: psi.im[i],
      density: psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i],
      potential: potential[i],
    };
  }
  return out;
}

// ---------------------------------------------------------------------------
// Accuracy limits
// ---------------------------------------------------------------------------

/** Largest `|V|` on the grid. */
function maxAbsPotential(state: Schrodinger1DState): number {
  let vMax = 0;
  for (let i = 0; i < state.n; i++) {
    const a = Math.abs(state.potential[i]);
    if (a > vMax) vMax = a;
  }
  return vMax;
}

/**
 * Phase advance in radians that `dt` would produce, in the sense that limits
 * *this* scheme's accuracy. Scheme-dependent, because the two schemes are
 * inexact in completely different places.
 *
 * **Split-step: `max|V|·dt/ħ`, and nothing from the kinetic term.** The drift
 * applies `e^{−iħk²dt/2m}` as a literal `cos`/`sin` pair, so it is exact for
 * every mode at every `dt` — a phase of 1000π is applied as correctly as one of
 * 0.001, because a phase only ever means something mod 2π. There is no kinetic
 * aliasing to guard against, and a Nyquist-based bound would be nonsense here: it
 * would sub-cycle a *free* particle, where Strang splitting is exact and one step
 * of any size is the closed-form answer. The whole error is the `[T, V]`
 * commutator, and `max|V|dt/ħ` is what controls it.
 *
 * **Crank–Nicolson: `dt·(2ħ²/m dx² + max|V|)/ħ`.** Here the opposite is true —
 * the Cayley transform is a rational *approximation* to the exponential, so every
 * mode's phase is wrong by `O((δE)³)`, and the worst offender is the top of the
 * discrete spectrum. The bound is deliberately conservative: it keeps every
 * representable mode phase-accurate, which is the only guarantee available
 * without inspecting how much high-k content ψ actually carries. A caller whose
 * state is known smooth should raise `maxPhase` rather than accept the substeps.
 *
 * Note what this is *not*: a stability limit. Both schemes are unitary for any
 * `dt`, so nothing here prevents a blow-up — there is nothing to prevent.
 */
export function schrodingerPhaseAdvance(state: Schrodinger1DState, dt: number): number {
  const { dx, hbar, mass } = state;
  const vMax = maxAbsPotential(state);
  if (state.scheme === 'crank-nicolson') {
    const spectralRadius = (2 * hbar * hbar) / (mass * dx * dx) + vMax;
    return (Math.abs(dt) * spectralRadius) / hbar;
  }
  return (Math.abs(dt) * vMax) / hbar;
}

/**
 * Largest `dt` whose phase advance stays under `maxPhase`.
 *
 * `Infinity` for a free particle under split-step — not a fallback, the correct
 * answer: with `V ≡ 0` the operators commute and one step of any size is exact.
 */
export function schrodingerMaxAccurateDt(
  state: Schrodinger1DState,
  maxPhase = Math.PI / 2,
): number {
  const per = schrodingerPhaseAdvance(state, 1);
  return per > 0 ? maxPhase / per : Infinity;
}

// ---------------------------------------------------------------------------
// Tridiagonal solve, complex, in place
// ---------------------------------------------------------------------------

/**
 * Thomas recurrence for a complex tridiagonal system, on split re/im arrays.
 *
 * Duplicated from `linalg.solveTridiagonal` rather than reused for two reasons
 * that both matter on the per-frame path: that one is real-only, and it takes and
 * returns `number[]`, which would mean four allocations per step. The complex
 * arithmetic is inlined for the same reason — a `Complex` object per node per
 * step is thousands of short-lived allocations a second.
 *
 * No pivoting. The Cayley matrix `I + iδH` has a real part of exactly 1 on the
 * diagonal and a purely imaginary off-diagonal, so a pivot can only vanish if
 * `1 + iδH_ii` does, which it cannot. This is a property of *this* matrix, not of
 * complex tridiagonal systems in general.
 */
export function complexTridiagonalSolve(
  subRe: Float64Array,
  subIm: Float64Array,
  diagRe: Float64Array,
  diagIm: Float64Array,
  supRe: Float64Array,
  supIm: Float64Array,
  rhsRe: Float64Array,
  rhsIm: Float64Array,
  cpRe: Float64Array,
  cpIm: Float64Array,
  outRe: Float64Array,
  outIm: Float64Array,
  n: number,
): void {
  let denRe = diagRe[0];
  let denIm = diagIm[0];
  let inv = 1 / (denRe * denRe + denIm * denIm);
  cpRe[0] = (supRe[0] * denRe + supIm[0] * denIm) * inv;
  cpIm[0] = (supIm[0] * denRe - supRe[0] * denIm) * inv;
  outRe[0] = (rhsRe[0] * denRe + rhsIm[0] * denIm) * inv;
  outIm[0] = (rhsIm[0] * denRe - rhsRe[0] * denIm) * inv;

  for (let i = 1; i < n; i++) {
    // den = diag[i] − sub[i]·cp[i−1]
    const mRe = subRe[i] * cpRe[i - 1] - subIm[i] * cpIm[i - 1];
    const mIm = subRe[i] * cpIm[i - 1] + subIm[i] * cpRe[i - 1];
    denRe = diagRe[i] - mRe;
    denIm = diagIm[i] - mIm;
    inv = 1 / (denRe * denRe + denIm * denIm);

    cpRe[i] = (supRe[i] * denRe + supIm[i] * denIm) * inv;
    cpIm[i] = (supIm[i] * denRe - supRe[i] * denIm) * inv;

    // rhs[i] − sub[i]·out[i−1]
    const rRe = rhsRe[i] - (subRe[i] * outRe[i - 1] - subIm[i] * outIm[i - 1]);
    const rIm = rhsIm[i] - (subRe[i] * outIm[i - 1] + subIm[i] * outRe[i - 1]);
    outRe[i] = (rRe * denRe + rIm * denIm) * inv;
    outIm[i] = (rIm * denRe - rRe * denIm) * inv;
  }

  for (let i = n - 2; i >= 0; i--) {
    outRe[i] -= cpRe[i] * outRe[i + 1] - cpIm[i] * outIm[i + 1];
    outIm[i] -= cpRe[i] * outIm[i + 1] + cpIm[i] * outRe[i + 1];
  }
}

// ---------------------------------------------------------------------------
// Time evolution
// ---------------------------------------------------------------------------

/**
 * Propagates ψ with either scheme, sub-cycling for accuracy and reporting what
 * it did.
 *
 * Owns every scratch buffer, keyed on grid size, so a solver can be reused
 * across states. The split-step phase tables additionally key on
 * `(dt, potentialVersion)`: a potential edited between frames must not leave the
 * previous kick in place, which is the bug that looks like the barrier lagging
 * the slider by a frame.
 */
export class Schrodinger1DSolver {
  readonly maxSubsteps: number;
  readonly maxPhase: number;
  readonly diagnostics: SchrodingerDiagnostics = {
    scheme: 'split-step',
    substeps: 0,
    phaseAdvance: 0,
    accurate: true,
    norm: 0,
    absorbed: 0,
  };

  private n = 0;
  /** Which state the cached tables were built for. See `ensureScratch`. */
  private owner: Schrodinger1DState | null = null;
  // Split-step tables.
  private kinPhase: Float64Array | null = null;
  private halfKick: Float64Array | null = null;
  private tableDt = NaN;
  private tableVersion = -1;
  private tableKineticDt = NaN;
  // CN scratch, over the n−2 interior nodes.
  private subRe: Float64Array | null = null;
  private subIm: Float64Array | null = null;
  private diagRe: Float64Array | null = null;
  private diagIm: Float64Array | null = null;
  private supRe: Float64Array | null = null;
  private supIm: Float64Array | null = null;
  private rhsRe: Float64Array | null = null;
  private rhsIm: Float64Array | null = null;
  private cpRe: Float64Array | null = null;
  private cpIm: Float64Array | null = null;
  private solRe: Float64Array | null = null;
  private solIm: Float64Array | null = null;
  private cnDt = NaN;
  private cnVersion = -1;

  constructor(maxSubsteps = 512, maxPhase = Math.PI / 2) {
    this.maxSubsteps = Math.max(1, Math.floor(maxSubsteps));
    this.maxPhase = maxPhase > 0 ? maxPhase : Math.PI / 2;
  }

  /**
   * Advance by `dt`, split into as many substeps as accuracy needs.
   *
   * `dt = 0` is an exact no-op with `substeps: 0`, so a paused frame neither
   * advances `t` nor perturbs ψ. A non-finite `dt` throws: there is no
   * interpretation of NaN time, and absorbing it would corrupt every buffer.
   */
  step(state: Schrodinger1DState, dt: number): Schrodinger1DState {
    if (!Number.isFinite(dt)) {
      throw new Error(`Schrodinger1DSolver.step: dt must be finite, got ${dt}`);
    }
    const d = this.diagnostics;
    d.scheme = state.scheme;
    d.absorbed = 0;
    if (dt === 0) {
      d.substeps = 0;
      d.phaseAdvance = 0;
      d.accurate = true;
      d.norm = schrodingerNorm(state);
      return state;
    }

    const dtMax = schrodingerMaxAccurateDt(state, this.maxPhase);
    let substeps = Number.isFinite(dtMax) ? Math.ceil(Math.abs(dt) / dtMax) : 1;
    if (!Number.isFinite(substeps) || substeps < 1) substeps = 1;
    let accurate = substeps <= this.maxSubsteps;
    if (!accurate) substeps = this.maxSubsteps;

    const sub = dt / substeps;
    this.ensureScratch(state);
    for (let s = 0; s < substeps; s++) {
      if (state.scheme === 'crank-nicolson') this.crankNicolsonStep(state, sub);
      else this.splitStep(state, sub);
      if (state.absorber) this.applyAbsorber(state);
    }
    state.t += dt;

    d.substeps = substeps;
    d.phaseAdvance = schrodingerPhaseAdvance(state, sub);
    d.accurate = accurate;
    d.norm = schrodingerNorm(state);
    return state;
  }

  /** `steps` calls of `step(state, dt)`. */
  integrate(state: Schrodinger1DState, dt: number, steps: number): Schrodinger1DState {
    for (let s = 0; s < steps; s++) this.step(state, dt);
    return state;
  }

  /**
   * Strang split-step: half a potential kick, a full spectral drift, half a kick.
   *
   * The two half-kicks are what makes the scheme second order and, more
   * importantly, symmetric — an asymmetric single-kick split is still unitary and
   * still stable, so its O(dt) phase error shows up only as a wave packet
   * arriving somewhere slightly wrong.
   */
  private splitStep(state: Schrodinger1DState, dt: number): void {
    const { n, psi } = state;
    this.ensureSplitTables(state, dt);
    const halfKick = this.halfKick!;
    const kinPhase = this.kinPhase!;

    applyPhaseArray(psi, halfKick, n);

    // Drift: ψ ← ifft(e^{−iħk²dt/2m} · fft(ψ)). `ifft` is spelled out as a
    // conjugated forward transform so the whole step needs no second table.
    fft(psi.re, psi.im);
    applyPhaseArray(psi, kinPhase, n);
    inverseFftInPlace(psi.re, psi.im, n);

    applyPhaseArray(psi, halfKick, n);
  }

  /**
   * One Cayley step: `(I + iδH)ψ⁺ = (I − iδH)ψ`, `δ = dt/2ħ`.
   *
   * Unitary for every `dt` because `H` is Hermitian — the transform is a Möbius
   * map of the real spectrum onto the unit circle, so each eigencomponent picks
   * up a phase of modulus exactly 1. For an eigenstate of `H` with energy `E` the
   * whole step collapses to multiplication by `(1 − iδE)/(1 + iδE)`, which is the
   * closed form the tests pin it against.
   *
   * ψ is zero on the two end nodes throughout, matching the eigensolver.
   */
  private crankNicolsonStep(state: Schrodinger1DState, dt: number): void {
    const { n, dx, mass, hbar, potential, psi } = state;
    const interior = n - 2;
    const delta = dt / (2 * hbar);
    const kin = (hbar * hbar) / (mass * dx * dx);
    const off = -0.5 * kin;

    this.ensureCnTables(state, dt);
    const subRe = this.subRe!;
    const subIm = this.subIm!;
    const diagRe = this.diagRe!;
    const diagIm = this.diagIm!;
    const supRe = this.supRe!;
    const supIm = this.supIm!;
    const rhsRe = this.rhsRe!;
    const rhsIm = this.rhsIm!;
    const solRe = this.solRe!;
    const solIm = this.solIm!;

    // rhs = ψ − iδHψ, over the interior with wall zeros implied.
    for (let m = 0; m < interior; m++) {
      const i = m + 1;
      const left = m === 0 ? 0 : psi.re[i - 1];
      const leftIm = m === 0 ? 0 : psi.im[i - 1];
      const right = m === interior - 1 ? 0 : psi.re[i + 1];
      const rightIm = m === interior - 1 ? 0 : psi.im[i + 1];
      const hRe = (kin + potential[i]) * psi.re[i] + off * (left + right);
      const hIm = (kin + potential[i]) * psi.im[i] + off * (leftIm + rightIm);
      // −iδ(hRe + i·hIm) = δ·hIm − iδ·hRe
      rhsRe[m] = psi.re[i] + delta * hIm;
      rhsIm[m] = psi.im[i] - delta * hRe;
    }

    complexTridiagonalSolve(
      subRe, subIm, diagRe, diagIm, supRe, supIm,
      rhsRe, rhsIm, this.cpRe!, this.cpIm!, solRe, solIm, interior,
    );

    psi.re[0] = 0;
    psi.im[0] = 0;
    psi.re[n - 1] = 0;
    psi.im[n - 1] = 0;
    for (let m = 0; m < interior; m++) {
      psi.re[m + 1] = solRe[m];
      psi.im[m + 1] = solIm[m];
    }
  }

  /** Multiply by the survival mask, accumulating what was removed. */
  private applyAbsorber(state: Schrodinger1DState): void {
    const { n, dx, psi } = state;
    const mask = state.absorber!;
    let lost = 0;
    for (let i = 0; i < n; i++) {
      const before = psi.re[i] * psi.re[i] + psi.im[i] * psi.im[i];
      const m = mask[i];
      psi.re[i] *= m;
      psi.im[i] *= m;
      lost += before * (1 - m * m);
    }
    lost *= dx;
    state.absorbedTotal += lost;
    this.diagnostics.absorbed += lost;
  }

  /** Kinetic and half-kick phase tables, rebuilt when `dt` or the potential changes. */
  private ensureSplitTables(state: Schrodinger1DState, dt: number): void {
    const { n, hbar, mass, potential, kGrid } = state;
    if (this.kinPhase === null || this.kinPhase.length !== n || this.tableKineticDt !== dt) {
      const table = new Float64Array(n);
      const s = -(hbar * dt) / (2 * mass);
      for (let i = 0; i < n; i++) table[i] = s * kGrid[i] * kGrid[i];
      this.kinPhase = table;
      this.tableKineticDt = dt;
    }
    if (
      this.halfKick === null ||
      this.halfKick.length !== n ||
      this.tableDt !== dt ||
      this.tableVersion !== state.potentialVersion
    ) {
      const table = this.halfKick && this.halfKick.length === n ? this.halfKick : new Float64Array(n);
      const s = -dt / (2 * hbar);
      for (let i = 0; i < n; i++) table[i] = s * potential[i];
      this.halfKick = table;
      this.tableDt = dt;
      this.tableVersion = state.potentialVersion;
    }
  }

  /**
   * The Cayley LHS `I + iδH`, rebuilt when `dt` or the potential changes.
   *
   * The off-diagonals are `iδ·off` — constant and purely imaginary — but are
   * stored in full rather than special-cased, so `complexTridiagonalSolve` stays
   * a general routine that can be tested on its own.
   */
  private ensureCnTables(state: Schrodinger1DState, dt: number): void {
    const { n, dx, mass, hbar, potential } = state;
    const interior = n - 2;
    if (this.cnDt === dt && this.cnVersion === state.potentialVersion && this.diagRe?.length === interior) {
      return;
    }
    const delta = dt / (2 * hbar);
    const kin = (hbar * hbar) / (mass * dx * dx);
    const off = -0.5 * kin;
    for (let m = 0; m < interior; m++) {
      const i = m + 1;
      this.diagRe![m] = 1;
      this.diagIm![m] = delta * (kin + potential[i]);
      this.subRe![m] = 0;
      this.subIm![m] = m === 0 ? 0 : delta * off;
      this.supRe![m] = 0;
      this.supIm![m] = m === interior - 1 ? 0 : delta * off;
    }
    this.cnDt = dt;
    this.cnVersion = state.potentialVersion;
  }

  /** Allocate every buffer for this grid size, and drop tables built for another state. */
  private ensureScratch(state: Schrodinger1DState): void {
    const { n } = state;
    if (this.n !== n || this.diagRe === null) {
      this.n = n;
      const interior = n - 2;
      this.subRe = new Float64Array(interior);
      this.subIm = new Float64Array(interior);
      this.diagRe = new Float64Array(interior);
      this.diagIm = new Float64Array(interior);
      this.supRe = new Float64Array(interior);
      this.supIm = new Float64Array(interior);
      this.rhsRe = new Float64Array(interior);
      this.rhsIm = new Float64Array(interior);
      this.cpRe = new Float64Array(interior);
      this.cpIm = new Float64Array(interior);
      this.solRe = new Float64Array(interior);
      this.solIm = new Float64Array(interior);
      this.kinPhase = null;
      this.halfKick = null;
      this.invalidateTables();
    }
    // Two states of equal size are indistinguishable to the size check above, and
    // `potentialVersion` counts from 0 in both — so without the identity check a
    // solver reused across two same-sized states would apply the first one's
    // potential to the second. The buffers survive; only the tables are dropped.
    if (this.owner !== state) {
      this.owner = state;
      this.invalidateTables();
    }
  }

  private invalidateTables(): void {
    this.tableDt = NaN;
    this.tableKineticDt = NaN;
    this.tableVersion = -1;
    this.cnDt = NaN;
    this.cnVersion = -1;
  }
}

/** `ψᵢ ← ψᵢ·e^{iφᵢ}`, inlined so the hot path allocates nothing. */
function applyPhaseArray(psi: ComplexArray, phase: Float64Array, n: number): void {
  for (let i = 0; i < n; i++) {
    const c = Math.cos(phase[i]);
    const s = Math.sin(phase[i]);
    const re = psi.re[i];
    const im = psi.im[i];
    psi.re[i] = re * c - im * s;
    psi.im[i] = re * s + im * c;
  }
}

/**
 * In-place inverse FFT via the conjugation identity
 * `ifft(z) = conj(fft(conj(z)))/n`.
 *
 * `complex.ts` exports `ifft`, which does the same job by swapping the two
 * buffers. Spelled out here because the split step already holds `psi.re`/`psi.im`
 * as separate arrays and swapping them would mean either aliasing the state's
 * `ComplexArray` fields or copying — this way the transform is genuinely in place.
 */
function inverseFftInPlace(re: Float64Array, im: Float64Array, n: number): void {
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fft(re, im);
  const inv = 1 / n;
  for (let i = 0; i < n; i++) {
    re[i] *= inv;
    im[i] = -im[i] * inv;
  }
}

// ---------------------------------------------------------------------------
// Stationary scattering — transmission through an arbitrary potential
// ---------------------------------------------------------------------------

/**
 * Transmission and reflection at one energy, by real transfer matrices in
 * `(ψ, ψ')`.
 *
 * The potential is treated as piecewise constant over the `n − 1` cells, each
 * cell taking its midpoint value, with `V[0]` and `V[n−1]` as the asymptotes.
 * Per cell the propagator is real and unit-determinant:
 *
 * `E > V`:  `[[cos kw, sin(kw)/k], [−k sin kw, cos kw]]`
 * `E < V`:  `[[cosh κw, sinh(κw)/κ], [κ sinh κw, cosh κw]]`
 * `E = V`:  `[[1, w], [0, 1]]`
 *
 * Real `(ψ, ψ')` propagation rather than a complex `(A, B)` amplitude basis on
 * purpose: the amplitude form needs `e^{±κw}` per cell, and under a thick barrier
 * the growing exponential swamps the decaying one until the transmitted
 * amplitude is pure roundoff. `cosh` overflows eventually too, but only at
 * `κw ≈ 710` per cell rather than losing precision gradually and silently.
 *
 * Matching to plane waves at the two ends gives
 * `t = 2/(A − iB/k_in)` with `A = m₂₂ − ik_out·m₁₂`, `B = −m₂₁ + ik_out·m₁₁`,
 * then `T = (k_out/k_in)|t|²` and `r = tA − 1`. With equal asymptotes `R + T = 1`
 * identically, which is the check that the whole chain is right.
 */
export function schrodingerTransmission(
  state: Schrodinger1DState,
  energy: number,
): ScatteringResult {
  const { n, dx, mass, hbar, potential } = state;
  const vLeft = potential[0];
  const vRight = potential[n - 1];
  const s = (2 * mass) / (hbar * hbar);
  const kIn2 = s * (energy - vLeft);
  const kOut2 = s * (energy - vRight);
  if (!(kIn2 > 0) || !(kOut2 > 0)) {
    return { energy, transmission: 0, reflection: 1, propagating: false };
  }
  const kIn = Math.sqrt(kIn2);
  const kOut = Math.sqrt(kOut2);

  // Real 2×2 propagator across the whole profile, cell by cell.
  let m11 = 1;
  let m12 = 0;
  let m21 = 0;
  let m22 = 1;
  for (let i = 0; i < n - 1; i++) {
    const vMid = 0.5 * (potential[i] + potential[i + 1]);
    const q2 = s * (energy - vMid);
    let a: number;
    let b: number;
    let c: number;
    if (q2 > 0) {
      const q = Math.sqrt(q2);
      const th = q * dx;
      a = Math.cos(th);
      b = Math.sin(th) / q;
      c = -q * Math.sin(th);
    } else if (q2 < 0) {
      const q = Math.sqrt(-q2);
      const th = q * dx;
      a = Math.cosh(th);
      b = Math.sinh(th) / q;
      c = q * Math.sinh(th);
    } else {
      a = 1;
      b = dx;
      c = 0;
    }
    // [[a, b], [c, a]] · [[m11, m12], [m21, m22]]
    const n11 = a * m11 + b * m21;
    const n12 = a * m12 + b * m22;
    const n21 = c * m11 + a * m21;
    const n22 = c * m12 + a * m22;
    m11 = n11;
    m12 = n12;
    m21 = n21;
    m22 = n22;
  }

  // A = m22 − i·kOut·m12, B = −m21 + i·kOut·m11, t = 2/(A − iB/kIn)
  const aRe = m22;
  const aIm = -kOut * m12;
  const bRe = -m21;
  const bIm = kOut * m11;
  // −iB/kIn = (−i)(bRe + i·bIm)/kIn = (bIm − i·bRe)/kIn
  const dRe = aRe + bIm / kIn;
  const dIm = aIm - bRe / kIn;
  const d2 = dRe * dRe + dIm * dIm;
  if (!(d2 > 0) || !Number.isFinite(d2)) {
    return { energy, transmission: 0, reflection: 1, propagating: true };
  }
  const tRe = (2 * dRe) / d2;
  const tIm = (-2 * dIm) / d2;
  const transmission = (kOut / kIn) * (tRe * tRe + tIm * tIm);
  // r = t·A − 1
  const rRe = tRe * aRe - tIm * aIm - 1;
  const rIm = tRe * aIm + tIm * aRe;
  return {
    energy,
    transmission,
    reflection: rRe * rRe + rIm * rIm,
    propagating: true,
  };
}

/** `schrodingerTransmission` over a list of energies — a transmission spectrum. */
export function schrodingerTransmissionSpectrum(
  state: Schrodinger1DState,
  energies: number[],
): ScatteringResult[] {
  return energies.map((e) => schrodingerTransmission(state, e));
}
