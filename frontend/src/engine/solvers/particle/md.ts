/**
 * Numora — molecular dynamics: Lennard-Jones with a velocity-rescale thermostat.
 *
 * The third particle module. `nbody.ts` is what particles do at a distance,
 * `collisions.ts` is what they do on contact, and this is the case in between: a
 * soft potential that is repulsive close in, attractive further out, and
 * negligible past a cutoff. It is what makes a gas condense, a liquid have a
 * surface, and a solid have a lattice — none of which a hard sphere can do.
 *
 * Six decisions, each of which prevents a specific silent failure:
 *
 * **Internal units are picometres, atomic mass units and picoseconds, and the
 * boundary converts explicitly.** The honest reason is legibility, not floating
 * point: double precision handles SI molecular dynamics perfectly well. What it
 * does not handle is a human. Every Lennard-Jones table ever printed quotes `σ` in
 * ångström or picometres and the well depth as `ε/k_B` in kelvin — argon is
 * σ = 340.5 pm, ε/k_B = 119.8 K — so a scene author working in SI must perform two
 * conversions before typing anything, and a factor of ten in either produces a
 * simulation that runs, looks like a gas, and is wrong. In these units a thermal
 * argon atom moves at 433 (and `1 pm/ps` is exactly `1 m/s`, so that number is
 * also its speed in SI), a sane timestep is 0.005, and a bond length is 380. A
 * number that is wrong by a thousand is *visible*. The one place the choice does
 * buy headroom is `r⁻¹²` for two atoms that have been driven almost on top of each
 * other: in metres that expression reaches infinity around `r = 1e-30`, and
 * `Infinity × 0` fills the whole velocity buffer with NaN. Evaluating it as the
 * dimensionless `(σ/r)²` cubed, as below, removes even that — which is deliberate.
 * The unit system's job here is to make boundary errors loud, and it is stated
 * plainly rather than dressed up as a precision crisis.
 *
 * **The potential is truncated *and shifted*.** Past 2.5σ the well is 1.6% of its
 * depth, so ignoring it is cheap and standard. Ignoring it without shifting is
 * not: `U(2.5σ) = −0.0163ε`, so every pair that drifts across the cutoff takes a
 * step of that size in the total energy. The *dynamics* never sees it — the force
 * is what integrates — so the trajectory stays plausible while the reported energy
 * ratchets in whichever direction pairs happen to be crossing. The conservation
 * badge, the one instrument for judging the run, climbs steadily in a simulation
 * that is otherwise fine. Subtracting `U(rc)` makes the potential continuous and
 * the badge trustworthy. The *force* is still discontinuous at the cutoff, which
 * is a real but bounded second-order error, and it is not fixable by a shift.
 *
 * **The thermostat reports the energy it moved.** A velocity rescale is not
 * dynamics; it is a boundary condition that reaches in and edits the state. With
 * it on, total energy is *supposed* to change, so a conservation check on `E`
 * alone reports a violation the integrator did not commit — and, worse, hides a
 * real one. `diagnostics.thermostatWork` accumulates exactly what was injected, so
 * the conserved quantity is `E − thermostatWork` and the badge can distinguish
 * "the thermostat is working" from "the integrator is drifting". The rescale is
 * applied to the velocities *relative to the centre of mass*, so it changes the
 * heat without touching the momentum. Rescaling also clamps the temperature dead,
 * which is wrong: a canonical ensemble fluctuates by `√(2/dof)`. A coupling time
 * `tau` makes the rescale gentle (Berendsen); it still does not sample the
 * canonical ensemble, so do not read a heat capacity off it.
 *
 * **Momentum drift is removed, and the temperature is measured in the centre-of-mass
 * frame with `dN − d` degrees of freedom.** Drawing velocities from a Maxwell
 * distribution leaves a net drift. That drift is centre-of-mass translation: it
 * carries kinetic energy but no temperature. Counting it inflates `T`, and then the
 * thermostat cools the *thermal* motion to compensate, so a gas asked for 300 K
 * settles below it — by about `1/N`, which is why the bug survives testing at
 * N = 1000 and ruins a scene at N = 20. Left to run, that feedback ends in the
 * flying ice cube: all the energy in one rigid translation and a crystal at
 * absolute zero sailing across the box. So `mdTemperature` subtracts `½Mv_com²`
 * rather than assuming somebody removed it, which makes temperature and pressure
 * Galilean-invariant instead of true in one frame. Subtracting `d` degrees of
 * freedom is the matching half. It also means the finite-system ideal-gas law is
 * `P = (N−1)kT/V`, not `NkT/V`; `idealGasPressure` says so rather than leaving a
 * scene to blame the solver for a 5% gap. Total energy, by contrast, keeps the
 * drift: it is still energy, and hiding it would hide a momentum leak.
 *
 * **Neighbours come from a Verlet list with a half-skin rebuild trigger.** The
 * list holds every pair inside `rc + skin`, and is rebuilt only once some atom has
 * moved more than `skin/2` since the last build. That bound is not a heuristic: two
 * atoms can each move `skin/2` toward each other, so a pair that was outside
 * `rc + skin` at build time provably cannot reach `rc` before the trigger fires.
 * Get the factor wrong — trigger on `skin` rather than `skin/2` — and pairs
 * silently drop out of the force sum for a few steps at a time, which reads as a
 * gas that is slightly too ideal. The build itself is `O(N²)`; amortised over the
 * ~20 steps between rebuilds that is affordable to a few thousand atoms, and
 * `diagnostics.rebuilds` makes the amortisation visible. A cell list is the `O(N)`
 * upgrade, and under periodic boundaries it has to wrap cell indices, which is
 * exactly the kind of thing this module should not get wrong first.
 *
 * **Periodic boundaries validate `rc + skin ≤ L/2` instead of assuming it.**
 * Minimum image picks the *nearest* of a neighbour's infinitely many images, which
 * is the whole interaction only while at most one image is in range. Past `L/2` a
 * second image — and eventually an atom's own image — is also inside the cutoff,
 * and minimum image structurally cannot represent it, so those contributions are
 * dropped in silence. The result is a system that is missing part of its own
 * attraction: too little cohesion, a pressure that reads high, and a trajectory
 * that still looks exactly like a liquid. The config rejects the box rather than
 * the run.
 *
 * `ParticleState`, `kineticEnergy` and `removeMomentumDrift` come from `nbody.ts`
 * so that a scene can hand an MD state to anything that consumes particles, and so
 * that the conservation helpers here are the ones the N-body tests already
 * validated rather than a second implementation that could be wrong in a matching
 * way.
 */

import {
  type ParticleState,
  kineticEnergy,
  removeMomentumDrift,
  totalMomentum,
} from './nbody';
import type { RNG } from '../stochastic/rng';

export type { ParticleState };
export { removeMomentumDrift } from './nbody';

// ---------------------------------------------------------------------------
// The unit system
// ---------------------------------------------------------------------------

/**
 * Atomic mass constant, kg (CODATA 2022). The internal mass unit.
 *
 * Also, because the internal velocity unit `pm/ps` is exactly `1 m/s`, this is the
 * internal *energy* unit in joules: `1 u·pm²/ps² = 1 u·(m/s)² = 1.6605e-27 J`.
 */
export const AMU_KG = 1.66053906892e-27;

/** Internal length unit in metres. */
export const PICOMETRE_M = 1e-12;
/** Internal time unit in seconds. */
export const PICOSECOND_S = 1e-12;

/**
 * Internal energy unit in joules, `1 u·pm²·ps⁻²`.
 *
 * Equal to `AMU_KG` — see above. Named separately because the two are the same
 * number for a reason a reader should not have to rediscover.
 */
export const MD_ENERGY_J = AMU_KG;

/**
 * Internal velocity unit in m/s. Exactly 1: `pm/ps = 1e-12 m / 1e-12 s`.
 *
 * This is the single most useful property of the pm/ps pair, because it means a
 * velocity read out of the buffer needs no conversion at all to be compared
 * against a textbook `√(3kT/m)`.
 */
export const MD_VELOCITY_MS = PICOMETRE_M / PICOSECOND_S;

/** Internal force unit in newtons, `1 u·pm·ps⁻²`. */
export const MD_FORCE_N = MD_ENERGY_J / PICOMETRE_M;

/** Boltzmann constant, J/K. Restated rather than imported: this module is L2. */
export const BOLTZMANN_SI = 1.380649e-23;
/** Avogadro constant, per mole. */
export const AVOGADRO = 6.02214076e23;

/**
 * Boltzmann constant in internal units, `u·pm²·ps⁻²·K⁻¹` ≈ 8314.46.
 *
 * Recognisable as the molar gas constant in `J·kmol⁻¹·K⁻¹`, and for the same
 * reason: one atomic mass unit is very nearly one gram per mole. Derived rather
 * than hardcoded so it cannot drift away from the two constants above.
 */
export const MD_BOLTZMANN = BOLTZMANN_SI / AMU_KG;

/** Internal energy → joules. */
export function mdEnergyToJoules(energy: number): number {
  return energy * MD_ENERGY_J;
}

export function joulesToMdEnergy(joules: number): number {
  return joules / MD_ENERGY_J;
}

/**
 * Internal energy → kJ/mol, the unit chemistry quotes well depths in.
 *
 * The factor is almost exactly 1e-6, so argon's `ε = 996 072` internal reads as
 * 0.996 kJ/mol — which is the number in the table.
 */
export function mdEnergyToKJPerMol(energy: number): number {
  return (energy * MD_ENERGY_J * AVOGADRO) / 1000;
}

export function kJPerMolToMdEnergy(kJPerMol: number): number {
  return (kJPerMol * 1000) / (MD_ENERGY_J * AVOGADRO);
}

/**
 * `ε/k_B` in kelvin → `ε` in internal energy units.
 *
 * The conversion every Lennard-Jones table needs, and the one this module exists
 * to stop a scene doing by hand.
 */
export function kelvinToMdEnergy(kelvin: number): number {
  return kelvin * MD_BOLTZMANN;
}

export function mdEnergyToKelvin(energy: number): number {
  return energy / MD_BOLTZMANN;
}

export function angstromsToMdLength(angstroms: number): number {
  return angstroms * 100;
}

export function mdLengthToAngstroms(pm: number): number {
  return pm / 100;
}

export function nanometresToMdLength(nm: number): number {
  return nm * 1000;
}

export function metresToMdLength(m: number): number {
  return m / PICOMETRE_M;
}

export function mdLengthToMetres(pm: number): number {
  return pm * PICOMETRE_M;
}

/**
 * Internal pressure → SI. In 3D that is pascals (`≈1.66 GPa` per internal unit);
 * in 2D a pressure is a force per unit length, so it is N/m.
 *
 * The dimensionality is a required argument rather than a default because the two
 * answers differ by twelve orders of magnitude, and a wrong one looks like a
 * plausible pressure for the other kind of world.
 */
export function mdPressureToSI(pressure: number, dimensions: 2 | 3): number {
  const volumeUnit = dimensions === 3 ? PICOMETRE_M ** 3 : PICOMETRE_M ** 2;
  return (pressure * MD_ENERGY_J) / volumeUnit;
}

export function siPressureToMd(pressure: number, dimensions: 2 | 3): number {
  const volumeUnit = dimensions === 3 ? PICOMETRE_M ** 3 : PICOMETRE_M ** 2;
  return (pressure * volumeUnit) / MD_ENERGY_J;
}

// ---------------------------------------------------------------------------
// Lennard-Jones
// ---------------------------------------------------------------------------

/** `2^(1/6)`: the separation of the potential minimum, in units of σ. */
export const LJ_MINIMUM_FACTOR = Math.pow(2, 1 / 6);

/** The conventional cutoff, in units of σ. `U(2.5σ) = −0.0163ε`. */
export const LJ_DEFAULT_CUTOFF_FACTOR = 2.5;

/**
 * One species' Lennard-Jones parameters, in the units they are tabulated in.
 *
 * `epsilonOverK` rather than `epsilon` on purpose: it is what the literature
 * prints, and it keeps the well depth a recognisable temperature (argon's 119.8 K
 * is why argon boils at 87 K) instead of an opaque 996072.
 */
export interface LennardJonesSpecies {
  name: string;
  /** Atomic or united-atom mass, u. */
  mass: number;
  /** Separation at which the potential crosses zero, pm. */
  sigma: number;
  /** Well depth as `ε/k_B`, kelvin. */
  epsilonOverK: number;
}

/**
 * Standard Lennard-Jones parameters (Hirschfelder et al.; the united-atom values
 * for N₂ and methane). σ converted from the tabulated ångström.
 */
export const LJ_SPECIES: Record<string, LennardJonesSpecies> = {
  helium: { name: 'helium', mass: 4.002602, sigma: 255.1, epsilonOverK: 10.22 },
  neon: { name: 'neon', mass: 20.1797, sigma: 274.9, epsilonOverK: 35.6 },
  argon: { name: 'argon', mass: 39.948, sigma: 340.5, epsilonOverK: 119.8 },
  krypton: { name: 'krypton', mass: 83.798, sigma: 360.0, epsilonOverK: 171.0 },
  xenon: { name: 'xenon', mass: 131.293, sigma: 410.0, epsilonOverK: 221.0 },
  nitrogen: { name: 'nitrogen', mass: 28.0134, sigma: 366.7, epsilonOverK: 99.8 },
  methane: { name: 'methane', mass: 16.043, sigma: 373.0, epsilonOverK: 148.0 },
};

/** `ε` in internal energy units for a tabulated species. */
export function speciesEpsilon(species: LennardJonesSpecies): number {
  return kelvinToMdEnergy(species.epsilonOverK);
}

/**
 * `U(r) = 4ε[(σ/r)¹² − (σ/r)⁶]`.
 *
 * Evaluated from `(σ/r)²` cubed rather than from `σ¹²/r¹²`, so no intermediate
 * leaves order unity unless the atoms genuinely overlap.
 */
export function lennardJonesPotential(r: number, sigma: number, epsilon: number): number {
  const s2 = (sigma * sigma) / (r * r);
  const s6 = s2 * s2 * s2;
  return 4 * epsilon * (s6 * s6 - s6);
}

/**
 * `F(r) = −dU/dr = (24ε/r)[2(σ/r)¹² − (σ/r)⁶]`. Positive is repulsive.
 *
 * Sign convention matters: this is the magnitude along the outward direction from
 * the other atom, so a positive value pushes the pair apart. Flip it and a gas
 * collapses into a point on the first step, which at least fails loudly.
 */
export function lennardJonesForce(r: number, sigma: number, epsilon: number): number {
  const s2 = (sigma * sigma) / (r * r);
  const s6 = s2 * s2 * s2;
  return ((24 * epsilon) / r) * (2 * s6 * s6 - s6);
}

/** `r·F(r)`, the term each pair contributes to the virial. */
export function lennardJonesVirial(r: number, sigma: number, epsilon: number): number {
  const s2 = (sigma * sigma) / (r * r);
  const s6 = s2 * s2 * s2;
  return 24 * epsilon * (2 * s6 * s6 - s6);
}

/** Separation of the potential minimum, `2^(1/6)σ`, where `U = −ε` and `F = 0`. */
export function lennardJonesMinimum(sigma: number): number {
  return LJ_MINIMUM_FACTOR * sigma;
}

/**
 * Curvature at the bottom of the well, `U''(r_min) = 72ε/r_min²`.
 *
 * The effective spring constant of a bonded pair, and the thing that sets the
 * shortest timescale in the system — which is what a timestep has to resolve.
 */
export function lennardJonesWellCurvature(sigma: number, epsilon: number): number {
  const rMin = lennardJonesMinimum(sigma);
  return (72 * epsilon) / (rMin * rMin);
}

/**
 * Small-oscillation period of two atoms of mass `mass` sitting in each other's
 * well: `2π√(μ/k)` with reduced mass `μ = m/2`.
 *
 * Exported because it is the only closed-form timescale the module has, so it is
 * both the honest guide for choosing `dt` (a fiftieth of this, or smaller) and the
 * analytic reference the integrator is tested against.
 */
export function lennardJonesPairPeriod(mass: number, sigma: number, epsilon: number): number {
  const k = lennardJonesWellCurvature(sigma, epsilon);
  return 2 * Math.PI * Math.sqrt(mass / 2 / k);
}

/**
 * The constant subtracted from every pair energy so the truncated potential
 * reaches zero continuously at the cutoff: `U(rc)`.
 */
export function lennardJonesShift(cutoff: number, sigma: number, epsilon: number): number {
  return lennardJonesPotential(cutoff, sigma, epsilon);
}

/**
 * Lorentz–Berthelot mixing: `σᵢⱼ = (σᵢ+σⱼ)/2`, `εᵢⱼ = √(εᵢεⱼ)`.
 *
 * Arithmetic in σ, geometric in ε. For a single species both reduce to the species
 * value exactly, so a one-component run exercises the same code path a mixture
 * does — there is no separate fast path that could disagree.
 */
export function mixSigma(sigmaA: number, sigmaB: number): number {
  return 0.5 * (sigmaA + sigmaB);
}

export function mixEpsilon(epsilonA: number, epsilonB: number): number {
  return Math.sqrt(epsilonA * epsilonB);
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/**
 * A `ParticleState` plus per-atom Lennard-Jones parameters and periodic wrap
 * counts.
 *
 * `images` records how many box lengths each atom has been wrapped by, per axis at
 * stride 3. Positions stay inside the box so the renderer can draw them, and the
 * counters recover the unwrapped trajectory — without which a mean-square
 * displacement measured under periodic boundaries saturates at `L²/6` and reports
 * a diffusion coefficient that falls to zero as the run gets longer.
 */
export interface MDState extends ParticleState {
  /** LJ σ per atom, pm. */
  sigmas: Float64Array;
  /** LJ ε per atom, internal energy units. */
  epsilons: Float64Array;
  /** Periodic wrap counts, stride 3. */
  images: Int32Array;
}

export interface AtomSpec {
  /** A key of `LJ_SPECIES`, or omit and give `mass`/`sigma`/`epsilonOverK`. */
  species?: string;
  mass?: number;
  /** pm. */
  sigma?: number;
  /** kelvin. */
  epsilonOverK?: number;
  /** Internal energy units; overrides `epsilonOverK` when both are given. */
  epsilon?: number;
  /** `[x, y]` or `[x, y, z]`, pm. */
  position: readonly number[];
  /** pm/ps, which is also m/s. */
  velocity?: readonly number[];
}

export interface MDBox {
  /** Box edge lengths, pm. `lz` is ignored in two dimensions. */
  lx: number;
  ly: number;
  lz: number;
}

export function makeMDBox(lx: number, ly: number, lz: number = lx): MDBox {
  return { lx, ly, lz };
}

/** Box volume in 3D, area in 2D. */
export function mdVolume(box: MDBox, dimensions: 2 | 3 = 3): number {
  return dimensions === 3 ? box.lx * box.ly * box.lz : box.lx * box.ly;
}

export function makeMDState(atoms: readonly AtomSpec[]): MDState {
  const count = atoms.length;
  const positions = new Float64Array(count * 3);
  const velocities = new Float64Array(count * 3);
  const masses = new Float64Array(count);
  const sigmas = new Float64Array(count);
  const epsilons = new Float64Array(count);
  const images = new Int32Array(count * 3);

  for (let i = 0; i < count; i++) {
    const a = atoms[i];
    const table = a.species === undefined ? undefined : LJ_SPECIES[a.species];
    if (a.species !== undefined && table === undefined) {
      throw new Error(`md: unknown species "${a.species}"`);
    }
    const mass = a.mass ?? table?.mass;
    const sigma = a.sigma ?? table?.sigma;
    const epsilon =
      a.epsilon ??
      (a.epsilonOverK !== undefined
        ? kelvinToMdEnergy(a.epsilonOverK)
        : table !== undefined
          ? speciesEpsilon(table)
          : undefined);

    if (mass === undefined || !(mass > 0) || !Number.isFinite(mass)) {
      throw new Error(`md: atom ${i} needs a positive finite mass, got ${mass}`);
    }
    if (sigma === undefined || !(sigma > 0) || !Number.isFinite(sigma)) {
      throw new Error(`md: atom ${i} needs a positive finite sigma, got ${sigma}`);
    }
    // ε = 0 is legal and useful: it turns the atom into an ideal-gas particle,
    // which is how the pressure and diffusion tests get an exact reference.
    if (epsilon === undefined || !(epsilon >= 0) || !Number.isFinite(epsilon)) {
      throw new Error(`md: atom ${i} needs a non-negative finite epsilon, got ${epsilon}`);
    }

    masses[i] = mass;
    sigmas[i] = sigma;
    epsilons[i] = epsilon;
    positions[i * 3] = a.position[0] ?? 0;
    positions[i * 3 + 1] = a.position[1] ?? 0;
    positions[i * 3 + 2] = a.position[2] ?? 0;
    velocities[i * 3] = a.velocity?.[0] ?? 0;
    velocities[i * 3 + 1] = a.velocity?.[1] ?? 0;
    velocities[i * 3 + 2] = a.velocity?.[2] ?? 0;
  }
  return { positions, velocities, masses, sigmas, epsilons, images, count };
}

export function cloneMDState(state: MDState): MDState {
  return {
    positions: state.positions.slice(),
    velocities: state.velocities.slice(),
    masses: state.masses.slice(),
    sigmas: state.sigmas.slice(),
    epsilons: state.epsilons.slice(),
    images: state.images.slice(),
    count: state.count,
  };
}

/** True when every z position and velocity is zero — a 2D run's precondition. */
export function mdStateIsPlanar(state: MDState): boolean {
  for (let i = 0; i < state.count; i++) {
    if (state.positions[i * 3 + 2] !== 0) return false;
    if (state.velocities[i * 3 + 2] !== 0) return false;
  }
  return true;
}

export function mdStateIsFinite(state: MDState): boolean {
  for (let i = 0; i < state.count * 3; i++) {
    if (!Number.isFinite(state.positions[i])) return false;
    if (!Number.isFinite(state.velocities[i])) return false;
  }
  return true;
}

/** Largest σ in the state — what the default cutoff is measured against. */
export function maxSigma(state: MDState): number {
  let s = 0;
  for (let i = 0; i < state.count; i++) s = Math.max(s, state.sigmas[i]);
  return s;
}

export function minSigma(state: MDState): number {
  let s = Infinity;
  for (let i = 0; i < state.count; i++) s = Math.min(s, state.sigmas[i]);
  return s;
}

// ---------------------------------------------------------------------------
// Periodic geometry
// ---------------------------------------------------------------------------

/**
 * Nearest-image displacement along one axis of length `L`.
 *
 * `Math.round` rather than a while-loop: the loop is unbounded for an atom that
 * has escaped far outside the box, which is exactly the situation a blown-up run
 * produces, so it would hang instead of reporting.
 */
export function minimumImage(d: number, length: number): number {
  return d - length * Math.round(d / length);
}

/**
 * Wrap every atom into `[0, L)` per active axis, counting the wraps in
 * `state.images` so the unwrapped trajectory stays recoverable.
 */
export function mdWrapIntoBox(state: MDState, box: MDBox, dimensions: 2 | 3 = 3): void {
  const lengths = [box.lx, box.ly, box.lz];
  const axes = dimensions === 3 ? 3 : 2;
  for (let i = 0; i < state.count; i++) {
    for (let a = 0; a < axes; a++) {
      const L = lengths[a];
      const k = i * 3 + a;
      const wraps = Math.floor(state.positions[k] / L);
      if (wraps !== 0) {
        state.positions[k] -= wraps * L;
        state.images[k] += wraps;
      }
    }
  }
}

/**
 * Positions with the wrap counts added back, so a displacement measured against an
 * earlier snapshot is the real one rather than one truncated by the box.
 */
export function mdUnwrappedPositions(
  state: MDState,
  box: MDBox,
  dimensions: 2 | 3 = 3,
): Float64Array {
  const lengths = [box.lx, box.ly, box.lz];
  const out = state.positions.slice();
  const axes = dimensions === 3 ? 3 : 2;
  for (let i = 0; i < state.count; i++) {
    for (let a = 0; a < axes; a++) {
      const k = i * 3 + a;
      out[k] += state.images[k] * lengths[a];
    }
  }
  return out;
}

/**
 * Mean-square displacement against a snapshot of unwrapped positions.
 *
 * Ballistic at short times (`⟨v²⟩t²`) and diffusive at long ones (`2dDt`); the
 * crossover is roughly one collision time, and the Einstein relation is only valid
 * past it.
 */
export function meanSquareDisplacement(
  state: MDState,
  box: MDBox,
  reference: Float64Array,
  dimensions: 2 | 3 = 3,
): number {
  const now = mdUnwrappedPositions(state, box, dimensions);
  const axes = dimensions === 3 ? 3 : 2;
  let sum = 0;
  for (let i = 0; i < state.count; i++) {
    for (let a = 0; a < axes; a++) {
      const d = now[i * 3 + a] - reference[i * 3 + a];
      sum += d * d;
    }
  }
  return sum / state.count;
}

/** `D = MSD/(2d·t)` — the Einstein relation, valid only in the diffusive regime. */
export function diffusionFromMSD(msd: number, elapsed: number, dimensions: 2 | 3 = 3): number {
  if (!(elapsed > 0)) throw new Error('md: elapsed time must be positive');
  return msd / (2 * dimensions * elapsed);
}

// ---------------------------------------------------------------------------
// Forces — the brute-force reference implementation
// ---------------------------------------------------------------------------

export interface MDInteractionConfig {
  dimensions?: 2 | 3;
  box?: MDBox | null;
  /** Minimum-image wrapping. Requires `box`. Default false. */
  periodic?: boolean;
  /** pm. Default `2.5 × max σ`. */
  cutoff?: number;
  /** Subtract `U(rc)` so the truncated potential is continuous. Default true. */
  shift?: boolean;
}

export interface MDForceResult {
  /** Σ over pairs inside the cutoff of the shifted pair potential. */
  potential: number;
  /** Σ over pairs of `r·F`, the virial. */
  virial: number;
  pairsWithinCutoff: number;
  /** Largest force magnitude on any single atom. */
  maxForce: number;
  /** Closest approach found. Below ~0.8σ the timestep is already too large. */
  minSeparation: number;
}

function resolveCutoff(state: MDState, config: MDInteractionConfig): number {
  return config.cutoff ?? LJ_DEFAULT_CUTOFF_FACTOR * maxSigma(state);
}

/**
 * Accumulate the pair interaction between `i` and `j` into `out`, returning its
 * contributions. Shared by the brute-force sum and the solver's neighbour-list
 * sum, so the two can only ever disagree about *which* pairs to visit — which is
 * the half that can actually be wrong.
 */
function pairInteraction(
  state: MDState,
  out: Float64Array,
  i: number,
  j: number,
  cutoff2: number,
  shift: boolean,
  periodic: boolean,
  lx: number,
  ly: number,
  lz: number,
  axes: number,
  acc: MDForceResult,
): void {
  let dx = state.positions[i * 3] - state.positions[j * 3];
  let dy = state.positions[i * 3 + 1] - state.positions[j * 3 + 1];
  let dz = axes === 3 ? state.positions[i * 3 + 2] - state.positions[j * 3 + 2] : 0;
  if (periodic) {
    dx = minimumImage(dx, lx);
    dy = minimumImage(dy, ly);
    if (axes === 3) dz = minimumImage(dz, lz);
  }
  const r2 = dx * dx + dy * dy + dz * dz;
  if (r2 >= cutoff2 || r2 === 0) return;

  const sigma = mixSigma(state.sigmas[i], state.sigmas[j]);
  const epsilon = mixEpsilon(state.epsilons[i], state.epsilons[j]);
  const sigma2 = sigma * sigma;
  const s2 = sigma2 / r2;
  const s6 = s2 * s2 * s2;
  const s12 = s6 * s6;

  let u = 4 * epsilon * (s12 - s6);
  if (shift) {
    const sc2 = sigma2 / cutoff2;
    const sc6 = sc2 * sc2 * sc2;
    u -= 4 * epsilon * (sc6 * sc6 - sc6);
  }
  // `virial` is r·F, and since F = fOverR·r_vec that is exactly fOverR·r².
  const virial = 24 * epsilon * (2 * s12 - s6);
  const fOverR = virial / r2;

  out[i * 3] += fOverR * dx;
  out[i * 3 + 1] += fOverR * dy;
  out[j * 3] -= fOverR * dx;
  out[j * 3 + 1] -= fOverR * dy;
  if (axes === 3) {
    out[i * 3 + 2] += fOverR * dz;
    out[j * 3 + 2] -= fOverR * dz;
  }

  acc.potential += u;
  acc.virial += virial;
  acc.pairsWithinCutoff++;
  const r = Math.sqrt(r2);
  if (r < acc.minSeparation) acc.minSeparation = r;
}

function finishForceResult(state: MDState, out: Float64Array, acc: MDForceResult): MDForceResult {
  let maxF = 0;
  for (let i = 0; i < state.count; i++) {
    const f = Math.hypot(out[i * 3], out[i * 3 + 1], out[i * 3 + 2]);
    if (f > maxF) maxF = f;
  }
  acc.maxForce = maxF;
  return acc;
}

/**
 * Every pair, `O(N²)`, no neighbour list. The reference the solver's incremental
 * path is checked against — and the right choice for a one-shot energy read-out,
 * where building a list costs more than the sum it saves.
 */
export function mdForcesInto(
  state: MDState,
  out: Float64Array,
  config: MDInteractionConfig = {},
): MDForceResult {
  const dims = config.dimensions ?? 3;
  const axes = dims === 3 ? 3 : 2;
  const periodic = config.periodic ?? false;
  const box = config.box ?? null;
  if (periodic && box === null) throw new Error('md: periodic boundaries need a box');
  const cutoff = resolveCutoff(state, config);
  if (!(cutoff > 0)) throw new Error(`md: cutoff must be positive, got ${cutoff}`);
  const shift = config.shift ?? true;

  out.fill(0);
  const acc: MDForceResult = {
    potential: 0,
    virial: 0,
    pairsWithinCutoff: 0,
    maxForce: 0,
    minSeparation: Infinity,
  };
  const cutoff2 = cutoff * cutoff;
  const lx = box?.lx ?? 0;
  const ly = box?.ly ?? 0;
  const lz = box?.lz ?? 0;

  for (let i = 0; i < state.count; i++) {
    for (let j = i + 1; j < state.count; j++) {
      pairInteraction(state, out, i, j, cutoff2, shift, periodic, lx, ly, lz, axes, acc);
    }
  }
  return finishForceResult(state, out, acc);
}

export function mdForces(state: MDState, config: MDInteractionConfig = {}): Float64Array {
  const out = new Float64Array(state.count * 3);
  mdForcesInto(state, out, config);
  return out;
}

/** Total potential energy of the truncated (and by default shifted) potential. */
export function mdPotentialEnergy(state: MDState, config: MDInteractionConfig = {}): number {
  return mdForcesInto(state, new Float64Array(state.count * 3), config).potential;
}

/** `Σ r·F` over pairs inside the cutoff. */
export function mdVirial(state: MDState, config: MDInteractionConfig = {}): number {
  return mdForcesInto(state, new Float64Array(state.count * 3), config).virial;
}

/**
 * `KE + PE`. The conserved quantity — but only with the thermostat off. With one
 * on, watch `mdTotalEnergy − diagnostics.thermostatWork` instead.
 *
 * Uses the *total* kinetic energy, unlike temperature and pressure: a drift is
 * still energy, and subtracting it here would hide an integrator that had started
 * leaking momentum.
 */
export function mdTotalEnergy(state: MDState, config: MDInteractionConfig = {}): number {
  return mdKineticEnergy(state) + mdPotentialEnergy(state, config);
}

// ---------------------------------------------------------------------------
// Observables
// ---------------------------------------------------------------------------

/** `Σ ½mv²`, delegated to the already-verified N-body sum. */
export function mdKineticEnergy(state: MDState): number {
  return kineticEnergy(state);
}

/** Total mass of the system. */
export function mdTotalMass(state: MDState): number {
  let m = 0;
  for (let i = 0; i < state.count; i++) m += state.masses[i];
  return m;
}

/** `½Mv_com²` — the kinetic energy of the box as a whole. */
export function mdCenterOfMassKineticEnergy(state: MDState): number {
  const m = mdTotalMass(state);
  if (!(m > 0)) return 0;
  const [px, py, pz] = totalMomentum(state);
  return (px * px + py * py + pz * pz) / (2 * m);
}

/**
 * Kinetic energy of the motion *relative* to the centre of mass.
 *
 * The quantity temperature and pressure are actually about. Subtracting the
 * centre-of-mass part rather than assuming it is zero is what makes both
 * Galilean-invariant: a box drifting past the camera at 1000 pm/ps is not hot,
 * and a formula that says otherwise will have the thermostat cool the real
 * thermal motion to compensate — the flying-ice-cube artifact, where a system
 * ends up with all its energy in one rigid translation and nothing left over.
 */
export function mdThermalKineticEnergy(state: MDState): number {
  return kineticEnergy(state) - mdCenterOfMassKineticEnergy(state);
}

/**
 * Degrees of freedom: `d·N`, less `d` when the centre-of-mass motion has been
 * removed.
 *
 * Zero for a single atom with the drift taken out — correctly, since one atom in
 * its own rest frame has no thermal motion at all.
 */
export function mdDegreesOfFreedom(
  count: number,
  dimensions: 2 | 3 = 3,
  comRemoved = true,
): number {
  return dimensions * count - (comRemoved ? dimensions : 0);
}

/**
 * Instantaneous temperature in kelvin from equipartition, `T = 2·KE/(dof·k)`.
 *
 * In 3D with `comRemoved` this is the blueprint's `T = (2/3)KE/k` per atom, using
 * the centre-of-mass-relative kinetic energy and `3N − 3` degrees of freedom. Pass
 * `comRemoved: false` for the raw `3N` reading, which is what a textbook means when
 * it ignores the distinction and what a lab frame measures for a gas at rest.
 */
export function mdTemperature(
  state: MDState,
  dimensions: 2 | 3 = 3,
  comRemoved = true,
): number {
  const dof = mdDegreesOfFreedom(state.count, dimensions, comRemoved);
  if (dof <= 0) return 0;
  const ke = comRemoved ? mdThermalKineticEnergy(state) : mdKineticEnergy(state);
  return (2 * ke) / (dof * MD_BOLTZMANN);
}

/** The kinetic energy a system of `count` atoms has at temperature `T`. */
export function mdKineticEnergyAtTemperature(
  temperature: number,
  count: number,
  dimensions: 2 | 3 = 3,
  comRemoved = true,
): number {
  return 0.5 * mdDegreesOfFreedom(count, dimensions, comRemoved) * MD_BOLTZMANN * temperature;
}

/**
 * Virial pressure: `P = (2·KE + Σr·F) / (d·V)`.
 *
 * Stated in terms of the measured kinetic energy rather than of a temperature, so
 * it carries no assumption about how many degrees of freedom were counted. The
 * ideal-gas limit falls out of it rather than being imposed on it.
 */
export function mdPressureFrom(
  kinetic: number,
  virial: number,
  volume: number,
  dimensions: 2 | 3 = 3,
): number {
  if (!(volume > 0)) throw new Error('md: volume must be positive');
  return (2 * kinetic + virial) / (dimensions * volume);
}

export function mdPressure(state: MDState, config: MDInteractionConfig = {}): number {
  const box = config.box;
  if (!box) throw new Error('md: pressure needs a box to divide by');
  const dims = config.dimensions ?? 3;
  // Thermal, not total: a box drifting past the camera does not push harder on
  // its own walls, and using the total would make the ideal-gas identity below
  // hold only in the one frame where the drift happens to vanish.
  return mdPressureFrom(
    mdThermalKineticEnergy(state),
    mdVirial(state, config),
    mdVolume(box, dims),
    dims,
  );
}

/**
 * `P = (N − 1)kT/V` for a drift-removed finite system, `NkT/V` otherwise.
 *
 * The `N − 1` is not a fudge: removing the centre-of-mass motion genuinely removes
 * one atom's worth of translational freedom, so a 20-atom box sits 5% below the
 * textbook line and a scene that compares against `NkT/V` will blame the solver.
 */
export function idealGasPressure(
  count: number,
  temperature: number,
  volume: number,
  dimensions: 2 | 3 = 3,
  comRemoved = true,
): number {
  if (!(volume > 0)) throw new Error('md: volume must be positive');
  const dof = mdDegreesOfFreedom(count, dimensions, comRemoved);
  return ((dof / dimensions) * MD_BOLTZMANN * temperature) / volume;
}

/** Atoms per unit volume (3D) or area (2D). */
export function mdNumberDensity(state: MDState, box: MDBox, dimensions: 2 | 3 = 3): number {
  return state.count / mdVolume(box, dimensions);
}

/**
 * Reduced density `ρ* = ρσ³` (3D) or `ρσ²` (2D) — the axis every Lennard-Jones
 * phase diagram is plotted against, so it is how a scene knows whether it has
 * built a gas, a liquid or a solid.
 */
export function reducedDensity(state: MDState, box: MDBox, dimensions: 2 | 3 = 3): number {
  const sigma = maxSigma(state);
  return mdNumberDensity(state, box, dimensions) * Math.pow(sigma, dimensions);
}

/** Reduced temperature `T* = k_B T/ε`. Argon liquefies around `T* ≈ 0.7`. */
export function reducedTemperature(temperature: number, epsilon: number): number {
  return (MD_BOLTZMANN * temperature) / epsilon;
}

export interface RadialDistribution {
  /** Bin centres, pm. */
  r: Float64Array;
  /** `g(r)`, normalised so an ideal gas gives 1. */
  g: Float64Array;
  /** Raw pair counts per bin. */
  counts: Int32Array;
  binWidth: number;
}

/**
 * Radial distribution function: the ratio of the observed pair density at `r` to
 * the density an ideal gas of the same mean density would have.
 *
 * A single configuration is noisy — `g(r)` is an ensemble average — so this is a
 * per-frame observable to be accumulated by the caller, not a converged answer.
 * `rMax` defaults to half the smallest box edge, past which periodic images make
 * the shell volume wrong.
 */
export function radialDistribution(
  state: MDState,
  box: MDBox,
  options: { bins?: number; rMax?: number; dimensions?: 2 | 3; periodic?: boolean } = {},
): RadialDistribution {
  const dims = options.dimensions ?? 3;
  const axes = dims === 3 ? 3 : 2;
  const periodic = options.periodic ?? true;
  const bins = options.bins ?? 50;
  if (!(bins >= 1)) throw new Error('md: need at least one bin');
  const shortest = dims === 3 ? Math.min(box.lx, box.ly, box.lz) : Math.min(box.lx, box.ly);
  const rMax = options.rMax ?? shortest / 2;
  if (!(rMax > 0)) throw new Error('md: rMax must be positive');

  const counts = new Int32Array(bins);
  const binWidth = rMax / bins;
  for (let i = 0; i < state.count; i++) {
    for (let j = i + 1; j < state.count; j++) {
      let dx = state.positions[i * 3] - state.positions[j * 3];
      let dy = state.positions[i * 3 + 1] - state.positions[j * 3 + 1];
      let dz = axes === 3 ? state.positions[i * 3 + 2] - state.positions[j * 3 + 2] : 0;
      if (periodic) {
        dx = minimumImage(dx, box.lx);
        dy = minimumImage(dy, box.ly);
        if (axes === 3) dz = minimumImage(dz, box.lz);
      }
      const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (r >= rMax) continue;
      counts[Math.floor(r / binWidth)]++;
    }
  }

  const density = mdNumberDensity(state, box, dims);
  const r = new Float64Array(bins);
  const g = new Float64Array(bins);
  for (let b = 0; b < bins; b++) {
    const inner = b * binWidth;
    const outer = inner + binWidth;
    r[b] = inner + 0.5 * binWidth;
    const shell =
      dims === 3
        ? (4 / 3) * Math.PI * (outer ** 3 - inner ** 3)
        : Math.PI * (outer ** 2 - inner ** 2);
    // Expected pair count in the shell for an ideal gas: (N/2)·ρ·V_shell.
    const ideal = 0.5 * state.count * density * shell;
    g[b] = ideal > 0 ? counts[b] / ideal : 0;
  }
  return { r, g, counts, binWidth };
}

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------

/**
 * Draw each velocity component from `N(0, √(kT/m))` — the Maxwell–Boltzmann
 * distribution — then remove the drift and rescale so the measured temperature is
 * exactly `temperature`.
 *
 * The RNG is injected, never constructed here, so a run replays bit-for-bit. The
 * rescale is deliberate: with `N = 100` the drawn temperature scatters by about
 * 8%, and a scene that says 300 K should start at 300 K. It does mean `t = 0` is
 * not a canonical sample, which matters for an equilibrium average and not at all
 * for a demonstration.
 */
export function maxwellBoltzmannVelocities(
  state: MDState,
  temperature: number,
  rng: RNG,
  dimensions: 2 | 3 = 3,
): void {
  if (!(temperature >= 0)) throw new Error(`md: temperature must be non-negative, got ${temperature}`);
  const axes = dimensions === 3 ? 3 : 2;
  for (let i = 0; i < state.count; i++) {
    const sd = Math.sqrt((MD_BOLTZMANN * temperature) / state.masses[i]);
    for (let a = 0; a < 3; a++) {
      state.velocities[i * 3 + a] = a < axes ? rng.normal() * sd : 0;
    }
  }
  removeMomentumDrift(state);
  if (temperature === 0) return;
  const current = mdTemperature(state, dimensions, true);
  if (current > 0) {
    const scale = Math.sqrt(temperature / current);
    for (let k = 0; k < state.count * 3; k++) state.velocities[k] *= scale;
  }
}

/**
 * A simple cubic (3D) or square (2D) lattice of one species, filling a box whose
 * edges are `perSide × spacing`.
 *
 * Simple cubic is *not* the Lennard-Jones ground state — that is face-centred
 * cubic — so a cold run started here will reorganise, releasing latent heat and
 * raising the temperature. That is physics, not a bug, but a scene that wants a
 * stable crystal should place an FCC lattice instead.
 */
export function mdLattice(options: {
  species: LennardJonesSpecies;
  perSide: number;
  dimensions?: 2 | 3;
  /** Nearest-neighbour spacing, pm. Default `1.15 × 2^(1/6)σ`, a loose solid. */
  spacing?: number;
  /** Kelvin. Requires `rng`. Omit for a state at rest. */
  temperature?: number;
  rng?: RNG;
}): { state: MDState; box: MDBox } {
  const { species, perSide } = options;
  const dims = options.dimensions ?? 3;
  if (!(perSide >= 1) || !Number.isInteger(perSide)) {
    throw new Error(`md: perSide must be a positive integer, got ${perSide}`);
  }
  const spacing = options.spacing ?? 1.15 * lennardJonesMinimum(species.sigma);
  if (!(spacing > 0)) throw new Error('md: spacing must be positive');

  const atoms: AtomSpec[] = [];
  const layers = dims === 3 ? perSide : 1;
  for (let a = 0; a < perSide; a++) {
    for (let b = 0; b < perSide; b++) {
      for (let c = 0; c < layers; c++) {
        atoms.push({
          mass: species.mass,
          sigma: species.sigma,
          epsilon: speciesEpsilon(species),
          // Half-spacing offsets so the lattice is periodic-compatible: the gap
          // across the boundary equals the gap inside it.
          position: [(a + 0.5) * spacing, (b + 0.5) * spacing, (c + 0.5) * spacing],
        });
      }
    }
  }
  const L = perSide * spacing;
  const box = makeMDBox(L, L, dims === 3 ? L : L);
  const state = makeMDState(atoms);
  if (dims === 2) for (let i = 0; i < state.count; i++) state.positions[i * 3 + 2] = 0;

  if (options.temperature !== undefined) {
    if (!options.rng) throw new Error('md: a temperature needs an rng — determinism is not optional');
    maxwellBoltzmannVelocities(state, options.temperature, options.rng, dims);
  }
  return { state, box };
}

// ---------------------------------------------------------------------------
// Thermostat
// ---------------------------------------------------------------------------

/**
 * Berendsen velocity-rescale factor,
 * `λ = √(1 + (dt/τ)(T₀/T − 1))`.
 *
 * `τ = 0` (or `τ ≤ dt`) collapses to the instantaneous rescale `λ = √(T₀/T)`.
 * The square root is clamped at zero rather than allowed to go imaginary: a very
 * large `dt/τ` with `T ≫ T₀` asks for a negative kinetic energy, and returning
 * NaN there would poison every velocity instead of just freezing the system for
 * one step.
 */
export function velocityRescaleFactor(
  current: number,
  target: number,
  dt: number,
  tau: number,
): number {
  if (!(current > 0)) return 1;
  if (!(tau > 0) || tau <= dt) return Math.sqrt(target / current);
  const inner = 1 + (dt / tau) * (target / current - 1);
  return Math.sqrt(Math.max(0, inner));
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export type MDThermostat = 'none' | 'rescale' | 'berendsen';

export interface MDConfig extends MDInteractionConfig {
  /** Width of the neighbour-list skin, pm. Default `0.25 × cutoff`. */
  skin?: number;
  thermostat?: MDThermostat;
  /** Target temperature, kelvin. Required for a thermostat. */
  temperature?: number;
  /** Berendsen coupling time, ps. Default 0.1. */
  tau?: number;
  /**
   * Re-remove centre-of-mass drift every step. Default false: velocity Verlet
   * conserves momentum to rounding, so the drift cannot grow, and removing it
   * every step would mask an integrator that had started leaking it.
   */
  removeDrift?: boolean;
  /**
   * Reflecting walls at the box faces when not periodic. Default false, which is
   * an unbounded world that atoms may leave.
   */
  reflecting?: boolean;
  /** Cap on sub-cycles per `step`. Default 8. */
  maxSubsteps?: number;
  /**
   * Largest distance any atom may travel in one sub-step, pm. Default `0.02 × min
   * σ`, which for argon at 300 K is not reached by a sane `dt` — so sub-cycling
   * is a signal that the timestep is wrong, not a licence to use a big one.
   */
  maxTravel?: number;
}

export interface MDDiagnostics {
  steps: number;
  substeps: number;
  /** Elapsed internal time, ps. */
  time: number;
  potentialEnergy: number;
  kineticEnergy: number;
  /** Kinetic energy relative to the centre of mass — what `temperature` is from. */
  thermalKineticEnergy: number;
  /** `KE + PE`. Conserved only with the thermostat off — see `thermostatWork`. */
  totalEnergy: number;
  /** Kelvin, drift-corrected. */
  temperature: number;
  virial: number;
  /** Pressure, or NaN when there is no box to divide by. */
  pressure: number;
  /** Pairs inside the cutoff at the end of the last step. */
  pairsWithinCutoff: number;
  /** Pairs held in the neighbour list, i.e. inside `rc + skin`. */
  neighbourPairs: number;
  /** Neighbour-list rebuilds since `reset`. Far below `steps` if the skin is sane. */
  rebuilds: number;
  /**
   * Cumulative energy the thermostat injected (negative when it removed some).
   * `totalEnergy − thermostatWork` is the quantity that should be conserved.
   */
  thermostatWork: number;
  /** Last rescale factor applied. 1 when the thermostat is off. */
  thermostatScale: number;
  maxForce: number;
  /** Closest pair seen in the last step. Below ~0.8σ the timestep is too large. */
  minSeparation: number;
  /** Steps in which some pair came inside `0.8σ`. A too-large `dt`'s fingerprint. */
  closeApproaches: number;
  wallHits: number;
}

export class MDSolver {
  readonly dimensions: 2 | 3;
  readonly box: MDBox | null;
  readonly periodic: boolean;
  readonly cutoff: number | undefined;
  readonly shift: boolean;
  readonly skin: number | undefined;
  readonly thermostat: MDThermostat;
  readonly temperature: number;
  readonly tau: number;
  readonly removeDrift: boolean;
  readonly reflecting: boolean;
  readonly maxSubsteps: number;
  readonly maxTravel: number | undefined;

  readonly diagnostics: MDDiagnostics = {
    steps: 0,
    substeps: 0,
    time: 0,
    potentialEnergy: 0,
    kineticEnergy: 0,
    thermalKineticEnergy: 0,
    totalEnergy: 0,
    temperature: 0,
    virial: 0,
    pressure: NaN,
    pairsWithinCutoff: 0,
    neighbourPairs: 0,
    rebuilds: 0,
    thermostatWork: 0,
    thermostatScale: 1,
    maxForce: 0,
    minSeparation: Infinity,
    closeApproaches: 0,
    wallHits: 0,
  };

  private forces: Float64Array = new Float64Array(0);
  private neighbourI: Int32Array = new Int32Array(0);
  private neighbourJ: Int32Array = new Int32Array(0);
  private neighbourCount = 0;
  private listReference: Float64Array = new Float64Array(0);
  private hasForces = false;
  private resolvedCutoff = 0;
  private resolvedSkin = 0;
  private lastResult: MDForceResult = {
    potential: 0,
    virial: 0,
    pairsWithinCutoff: 0,
    maxForce: 0,
    minSeparation: Infinity,
  };

  constructor(config: MDConfig = {}) {
    this.dimensions = config.dimensions ?? 3;
    if (this.dimensions !== 2 && this.dimensions !== 3) {
      throw new Error(`md: dimensions must be 2 or 3, got ${this.dimensions}`);
    }
    this.box = config.box ?? null;
    this.periodic = config.periodic ?? false;
    this.cutoff = config.cutoff;
    this.shift = config.shift ?? true;
    this.skin = config.skin;
    this.thermostat = config.thermostat ?? 'none';
    this.temperature = config.temperature ?? 0;
    this.tau = config.tau ?? 0.1;
    this.removeDrift = config.removeDrift ?? false;
    this.reflecting = config.reflecting ?? false;
    this.maxSubsteps = config.maxSubsteps ?? 8;
    this.maxTravel = config.maxTravel;

    if (this.periodic && this.box === null) {
      throw new Error('md: periodic boundaries need a box');
    }
    if (this.reflecting && this.box === null) {
      throw new Error('md: reflecting walls need a box');
    }
    if (this.periodic && this.reflecting) {
      throw new Error('md: a boundary is either periodic or reflecting, not both');
    }
    if (this.cutoff !== undefined && !(this.cutoff > 0)) {
      throw new Error(`md: cutoff must be positive, got ${this.cutoff}`);
    }
    if (this.skin !== undefined && !(this.skin >= 0)) {
      throw new Error(`md: skin must be non-negative, got ${this.skin}`);
    }
    if (this.thermostat !== 'none' && !(this.temperature > 0)) {
      throw new Error('md: a thermostat needs a positive target temperature');
    }
    if (this.thermostat === 'berendsen' && !(this.tau > 0)) {
      throw new Error('md: berendsen coupling needs a positive tau');
    }
    if (!(this.maxSubsteps >= 1)) throw new Error('md: maxSubsteps must be at least 1');
  }

  reset(): void {
    const d = this.diagnostics;
    d.steps = 0;
    d.substeps = 0;
    d.time = 0;
    d.rebuilds = 0;
    d.thermostatWork = 0;
    d.thermostatScale = 1;
    d.closeApproaches = 0;
    d.wallHits = 0;
    this.hasForces = false;
  }

  private ensureScratch(state: MDState): void {
    const n = state.count * 3;
    if (this.forces.length !== n) {
      this.forces = new Float64Array(n);
      this.listReference = new Float64Array(n);
      this.hasForces = false;
    }
    if (this.resolvedCutoff === 0) {
      // Resolved into locals and validated *before* being cached: an unusable
      // geometry has to fail on every step, not only on the first one. Caching
      // first would let a caller that swallowed the error keep stepping, with the
      // guard now satisfied by its own leftovers.
      const cutoff = this.cutoff ?? LJ_DEFAULT_CUTOFF_FACTOR * maxSigma(state);
      const skin = this.skin ?? 0.25 * cutoff;
      if (this.periodic && this.box) {
        const shortest =
          this.dimensions === 3
            ? Math.min(this.box.lx, this.box.ly, this.box.lz)
            : Math.min(this.box.lx, this.box.ly);
        // Past half the box a neighbour has a second image inside the cutoff, and
        // minimum image can only ever return the nearest one — so the rest of the
        // interaction is dropped without a trace.
        if (cutoff + skin > 0.5 * shortest) {
          throw new Error(
            `md: cutoff + skin (${(cutoff + skin).toFixed(1)} pm) ` +
              `exceeds half the shortest box edge (${(0.5 * shortest).toFixed(1)} pm); ` +
              'minimum image cannot represent the further images this would need',
          );
        }
      }
      this.resolvedCutoff = cutoff;
      this.resolvedSkin = skin;
    }
    if (this.dimensions === 2 && !mdStateIsPlanar(state)) {
      throw new Error('md: a two-dimensional run needs every z position and velocity at zero');
    }
  }

  /** Cutoff actually in use, after defaulting against the state's largest σ. */
  effectiveCutoff(state: MDState): number {
    this.ensureScratch(state);
    return this.resolvedCutoff;
  }

  effectiveSkin(state: MDState): number {
    this.ensureScratch(state);
    return this.resolvedSkin;
  }

  private buildNeighbourList(state: MDState): void {
    const n = state.count;
    const axes = this.dimensions === 3 ? 3 : 2;
    const radius = this.resolvedCutoff + this.resolvedSkin;
    const radius2 = radius * radius;
    const lx = this.box?.lx ?? 0;
    const ly = this.box?.ly ?? 0;
    const lz = this.box?.lz ?? 0;

    let capacity = this.neighbourI.length;
    if (capacity === 0) {
      capacity = Math.max(64, n * 8);
      this.neighbourI = new Int32Array(capacity);
      this.neighbourJ = new Int32Array(capacity);
    }
    let k = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = state.positions[i * 3] - state.positions[j * 3];
        let dy = state.positions[i * 3 + 1] - state.positions[j * 3 + 1];
        let dz = axes === 3 ? state.positions[i * 3 + 2] - state.positions[j * 3 + 2] : 0;
        if (this.periodic) {
          dx = minimumImage(dx, lx);
          dy = minimumImage(dy, ly);
          if (axes === 3) dz = minimumImage(dz, lz);
        }
        if (dx * dx + dy * dy + dz * dz >= radius2) continue;
        if (k === capacity) {
          capacity *= 2;
          const gi = new Int32Array(capacity);
          const gj = new Int32Array(capacity);
          gi.set(this.neighbourI);
          gj.set(this.neighbourJ);
          this.neighbourI = gi;
          this.neighbourJ = gj;
        }
        this.neighbourI[k] = i;
        this.neighbourJ[k] = j;
        k++;
      }
    }
    this.neighbourCount = k;
    this.listReference.set(state.positions);
    this.diagnostics.rebuilds++;
    this.diagnostics.neighbourPairs = k;
  }

  /**
   * True once some atom has moved more than half the skin since the list was
   * built. Half, not the whole skin: two atoms can each move that far *toward*
   * each other, so this is the largest displacement for which a pair outside
   * `rc + skin` at build time provably cannot have reached `rc`.
   */
  private listIsStale(state: MDState): boolean {
    const half = 0.5 * this.resolvedSkin;
    if (half <= 0) return true;
    const half2 = half * half;
    const axes = this.dimensions === 3 ? 3 : 2;
    const lx = this.box?.lx ?? 0;
    const ly = this.box?.ly ?? 0;
    const lz = this.box?.lz ?? 0;
    for (let i = 0; i < state.count; i++) {
      let dx = state.positions[i * 3] - this.listReference[i * 3];
      let dy = state.positions[i * 3 + 1] - this.listReference[i * 3 + 1];
      let dz = axes === 3 ? state.positions[i * 3 + 2] - this.listReference[i * 3 + 2] : 0;
      // Minimum image here too, or an atom crossing the boundary looks like it
      // teleported a whole box length and forces a rebuild every wrap.
      if (this.periodic) {
        dx = minimumImage(dx, lx);
        dy = minimumImage(dy, ly);
        if (axes === 3) dz = minimumImage(dz, lz);
      }
      if (dx * dx + dy * dy + dz * dz > half2) return true;
    }
    return false;
  }

  private computeForces(state: MDState): void {
    if (this.listIsStale(state)) this.buildNeighbourList(state);

    const out = this.forces;
    out.fill(0);
    const acc: MDForceResult = {
      potential: 0,
      virial: 0,
      pairsWithinCutoff: 0,
      maxForce: 0,
      minSeparation: Infinity,
    };
    const cutoff2 = this.resolvedCutoff * this.resolvedCutoff;
    const axes = this.dimensions === 3 ? 3 : 2;
    const lx = this.box?.lx ?? 0;
    const ly = this.box?.ly ?? 0;
    const lz = this.box?.lz ?? 0;
    for (let k = 0; k < this.neighbourCount; k++) {
      pairInteraction(
        state,
        out,
        this.neighbourI[k],
        this.neighbourJ[k],
        cutoff2,
        this.shift,
        this.periodic,
        lx,
        ly,
        lz,
        axes,
        acc,
      );
    }
    this.lastResult = finishForceResult(state, out, acc);
    this.hasForces = true;
  }

  /**
   * Advance by `dt` (ps), sub-cycling if any atom would travel further than
   * `maxTravel` in one go.
   *
   * Sub-cycles rather than throwing, for the same reason the collision solver
   * does: a scene that hands over a step three times too large should get softer
   * dynamics and a diagnostic, not an exception. A non-finite `dt` is different —
   * there is no smaller step to fall back to and letting it through fills the
   * buffers with NaN.
   */
  step(state: MDState, dt: number): void {
    if (!Number.isFinite(dt)) throw new Error(`md: dt must be finite, got ${dt}`);
    if (dt === 0) return;
    this.ensureScratch(state);
    if (!this.hasForces) this.computeForces(state);

    const travelLimit = this.maxTravel ?? 0.02 * minSigma(state);
    let maxSpeed = 0;
    for (let i = 0; i < state.count; i++) {
      const s = Math.hypot(
        state.velocities[i * 3],
        state.velocities[i * 3 + 1],
        state.velocities[i * 3 + 2],
      );
      if (s > maxSpeed) maxSpeed = s;
    }
    let substeps = 1;
    if (travelLimit > 0 && maxSpeed > 0) {
      substeps = Math.min(
        this.maxSubsteps,
        Math.max(1, Math.ceil((maxSpeed * Math.abs(dt)) / travelLimit)),
      );
    }
    this.diagnostics.substeps = substeps;

    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) this.verletStep(state, h);

    // Once per `step`, not once per sub-cycle: `tau` is a physical coupling time
    // and pinning it to the sub-step would make the coupling strength depend on
    // how close an atom happened to come to another one this frame.
    this.applyThermostat(state, dt);
    if (this.removeDrift) removeMomentumDrift(state);

    const d = this.diagnostics;
    d.steps++;
    d.time += dt;
    d.potentialEnergy = this.lastResult.potential;
    d.kineticEnergy = mdKineticEnergy(state);
    d.thermalKineticEnergy = mdThermalKineticEnergy(state);
    d.totalEnergy = d.kineticEnergy + d.potentialEnergy;
    d.temperature = mdTemperature(state, this.dimensions, true);
    d.virial = this.lastResult.virial;
    d.pairsWithinCutoff = this.lastResult.pairsWithinCutoff;
    d.maxForce = this.lastResult.maxForce;
    d.minSeparation = this.lastResult.minSeparation;
    d.pressure = this.box
      ? mdPressureFrom(
          d.thermalKineticEnergy,
          d.virial,
          mdVolume(this.box, this.dimensions),
          this.dimensions,
        )
      : NaN;
    if (this.lastResult.minSeparation < 0.8 * minSigma(state)) d.closeApproaches++;
  }

  /** One velocity-Verlet step: half-kick, drift, re-force, half-kick. */
  private verletStep(state: MDState, h: number): void {
    const n = state.count;
    const axes = this.dimensions === 3 ? 3 : 2;
    const half = 0.5 * h;

    for (let i = 0; i < n; i++) {
      const invM = half / state.masses[i];
      for (let a = 0; a < axes; a++) state.velocities[i * 3 + a] += this.forces[i * 3 + a] * invM;
    }
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < axes; a++) state.positions[i * 3 + a] += state.velocities[i * 3 + a] * h;
    }
    if (this.periodic && this.box) mdWrapIntoBox(state, this.box, this.dimensions);
    else if (this.reflecting && this.box) this.reflectWalls(state);

    this.computeForces(state);

    for (let i = 0; i < n; i++) {
      const invM = half / state.masses[i];
      for (let a = 0; a < axes; a++) state.velocities[i * 3 + a] += this.forces[i * 3 + a] * invM;
    }
  }

  /**
   * Specular reflection at the box faces: negate the normal velocity and mirror
   * the position back inside.
   *
   * Atoms are points here, not the discs of `collisions.ts` — a Lennard-Jones atom
   * has no radius, only a σ — so the wall is at the face itself.
   */
  private reflectWalls(state: MDState): void {
    const box = this.box;
    if (!box) return;
    const lengths = [box.lx, box.ly, box.lz];
    const axes = this.dimensions === 3 ? 3 : 2;
    for (let i = 0; i < state.count; i++) {
      for (let a = 0; a < axes; a++) {
        const k = i * 3 + a;
        const L = lengths[a];
        if (state.positions[k] < 0) {
          state.positions[k] = -state.positions[k];
          state.velocities[k] = -state.velocities[k];
          this.diagnostics.wallHits++;
        } else if (state.positions[k] > L) {
          state.positions[k] = 2 * L - state.positions[k];
          state.velocities[k] = -state.velocities[k];
          this.diagnostics.wallHits++;
        }
      }
    }
  }

  private applyThermostat(state: MDState, dt: number): void {
    if (this.thermostat === 'none') {
      this.diagnostics.thermostatScale = 1;
      return;
    }
    const before = mdKineticEnergy(state);
    const current = mdTemperature(state, this.dimensions, true);
    const tau = this.thermostat === 'rescale' ? 0 : this.tau;
    const scale = velocityRescaleFactor(current, this.temperature, Math.abs(dt), tau);
    if (scale !== 1) {
      // Rescale the peculiar velocities *about* the centre of mass, not the raw
      // velocities. Scaling everything would drag the drift along with the heat,
      // so a thermostat cooling a moving box would also slow it down — momentum
      // quietly leaking out through a device that has no business touching it.
      // With zero drift the two are identical, which is the usual case; this is
      // the version that is also right when the drift is not zero.
      const m = mdTotalMass(state);
      const [px, py, pz] = totalMomentum(state);
      const cx = m > 0 ? px / m : 0;
      const cy = m > 0 ? py / m : 0;
      const cz = m > 0 ? pz / m : 0;
      for (let i = 0; i < state.count; i++) {
        const ix = i * 3;
        state.velocities[ix] = cx + scale * (state.velocities[ix] - cx);
        state.velocities[ix + 1] = cy + scale * (state.velocities[ix + 1] - cy);
        state.velocities[ix + 2] = cz + scale * (state.velocities[ix + 2] - cz);
      }
    }
    // Signed, and accumulated: `totalEnergy − thermostatWork` is the quantity a
    // conservation badge should be watching once the thermostat is on.
    this.diagnostics.thermostatWork += mdKineticEnergy(state) - before;
    this.diagnostics.thermostatScale = scale;
  }
}

/** One-shot convenience: build a solver, run `steps` of `dt`, return diagnostics. */
export function simulateMD(
  state: MDState,
  config: MDConfig,
  dt: number,
  steps: number,
): MDDiagnostics {
  const solver = new MDSolver(config);
  for (let s = 0; s < steps; s++) solver.step(state, dt);
  return solver.diagnostics;
}

/**
 * Net momentum magnitude, the invariant velocity Verlet should hold to rounding.
 *
 * Exported because it is the cheapest possible check that the force loop is
 * writing equal and opposite pairs: a sign error on one side of `pairInteraction`
 * leaves the trajectory looking almost right while momentum ramps linearly.
 */
export function mdMomentumMagnitude(state: MDState): number {
  const [px, py, pz] = totalMomentum(state);
  return Math.hypot(px, py, pz);
}
