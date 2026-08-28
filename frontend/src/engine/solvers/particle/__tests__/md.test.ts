/**
 * Molecular dynamics correctness.
 *
 * Four things are worth testing here, and they need different instruments.
 *
 * **The potential has closed-form landmarks.** `U(σ) = 0`, `U(2^(1/6)σ) = −ε`,
 * `F(r_min) = 0`, `U''(r_min) = 72ε/r_min²`. Every one is exact, so the algebra is
 * checked against arithmetic rather than against a stored number — and the force is
 * separately checked against a finite difference of the potential, which catches
 * the sign and factor-of-two errors that landmarks alone would let through.
 *
 * **The integrator is tested by its symmetries, not by its trajectory.** There is
 * no closed form for eight interacting atoms, so instead: velocity Verlet is
 * time-reversible (run it backwards and the state comes back), it conserves
 * momentum exactly, it conserves angular momentum for an isolated central-force
 * pair, and its energy error is second order — halving `dt` must quarter the drift.
 * That last one is the load-bearing test, because a first-order integrator
 * mislabelled as Verlet still produces a plausible-looking gas.
 *
 * **The optimisations are tested against the thing they optimise.** The neighbour
 * list visits a subsequence of the same pairs, in the same order, as the O(N²) sum,
 * so the two must agree *bit for bit* — not to a tolerance. A tolerance would let a
 * stale list, which drops a handful of pairs for a few steps at a time, hide inside
 * the rounding. This is the only test that can see that bug at all: a run with a
 * broken list looks like a slightly more ideal gas.
 *
 * **Thermodynamics is tested where it is exact before where it is statistical.**
 * With `ε = 0` the atoms are an ideal gas, and then three separate identities become
 * exact rather than approximate: the pressure is `(N−1)kT/V` to the last digit, the
 * mean-square displacement is `⟨v²⟩t²` to the last digit, and the Berendsen
 * thermostat obeys the closed recurrence `T ← T + (dt/τ)(T₀ − T)` because nothing
 * else can move energy. Each is checked to twelve digits. The statistical claims —
 * `g(r)` shell structure, equipartition — are then checked on a lattice where the
 * answer is a known integer count.
 */

import { describe, it, expect } from 'vitest';
import { makeRNG } from '../../stochastic/rng';
import {
  AMU_KG,
  AVOGADRO,
  BOLTZMANN_SI,
  LJ_DEFAULT_CUTOFF_FACTOR,
  LJ_MINIMUM_FACTOR,
  LJ_SPECIES,
  MDSolver,
  MD_BOLTZMANN,
  MD_ENERGY_J,
  MD_FORCE_N,
  MD_VELOCITY_MS,
  PICOMETRE_M,
  angstromsToMdLength,
  cloneMDState,
  diffusionFromMSD,
  idealGasPressure,
  joulesToMdEnergy,
  kJPerMolToMdEnergy,
  kelvinToMdEnergy,
  lennardJonesForce,
  lennardJonesMinimum,
  lennardJonesPairPeriod,
  lennardJonesPotential,
  lennardJonesShift,
  lennardJonesVirial,
  lennardJonesWellCurvature,
  makeMDBox,
  makeMDState,
  maxSigma,
  maxwellBoltzmannVelocities,
  mdCenterOfMassKineticEnergy,
  mdDegreesOfFreedom,
  mdEnergyToJoules,
  mdEnergyToKJPerMol,
  mdEnergyToKelvin,
  mdForces,
  mdForcesInto,
  mdKineticEnergy,
  mdKineticEnergyAtTemperature,
  mdLattice,
  mdLengthToAngstroms,
  mdLengthToMetres,
  mdMomentumMagnitude,
  mdNumberDensity,
  mdPotentialEnergy,
  mdPressure,
  mdPressureFrom,
  mdPressureToSI,
  mdStateIsFinite,
  mdStateIsPlanar,
  mdTemperature,
  mdThermalKineticEnergy,
  mdTotalEnergy,
  mdTotalMass,
  mdUnwrappedPositions,
  mdVirial,
  mdVolume,
  mdWrapIntoBox,
  meanSquareDisplacement,
  metresToMdLength,
  minSigma,
  minimumImage,
  mixEpsilon,
  mixSigma,
  nanometresToMdLength,
  radialDistribution,
  reducedDensity,
  reducedTemperature,
  removeMomentumDrift,
  simulateMD,
  speciesEpsilon,
  velocityRescaleFactor,
  type MDState,
} from '../md';

const ARGON = LJ_SPECIES.argon;
const EPS = speciesEpsilon(ARGON);
const SIG = ARGON.sigma;
const MASS = ARGON.mass;
const RMIN = lennardJonesMinimum(SIG);

/** Relative comparison, for quantities too large for the shim's absolute tolerance. */
function ratio(actual: number, expected: number): number {
  return actual / expected;
}

function pos(state: MDState, i: number): [number, number, number] {
  return [state.positions[i * 3], state.positions[i * 3 + 1], state.positions[i * 3 + 2]];
}

function vel(state: MDState, i: number): [number, number, number] {
  return [state.velocities[i * 3], state.velocities[i * 3 + 1], state.velocities[i * 3 + 2]];
}

/** Two argon atoms on the x axis, `r` apart, at rest unless given velocities. */
function argonPair(r: number, vi: readonly number[] = [], vj: readonly number[] = []): MDState {
  return makeMDState([
    { species: 'argon', position: [0, 0, 0], velocity: vi },
    { species: 'argon', position: [r, 0, 0], velocity: vj },
  ]);
}

/** Separation of atoms `i` and `j`, ignoring periodicity. */
function separation(state: MDState, i: number, j: number): number {
  return Math.hypot(
    state.positions[i * 3] - state.positions[j * 3],
    state.positions[i * 3 + 1] - state.positions[j * 3 + 1],
    state.positions[i * 3 + 2] - state.positions[j * 3 + 2],
  );
}

/** `Σ m(x v_y − y v_x)`, the only out-of-plane component a 2D run has. */
function angularMomentumZ(state: MDState): number {
  let l = 0;
  for (let i = 0; i < state.count; i++) {
    l +=
      state.masses[i] *
      (state.positions[i * 3] * state.velocities[i * 3 + 1] -
        state.positions[i * 3 + 1] * state.velocities[i * 3]);
  }
  return l;
}

/**
 * A 2×2×2 argon cube just outside its own minimum, with a deterministic
 * zero-momentum velocity pattern. Bound (|PE| is ninety times KE) so it oscillates
 * about the lattice for the length of a test rather than evaporating.
 */
const CLUSTER_KICK = [
  [3, -1, 2],
  [-2, 4, -1],
  [1, 1, -3],
  [-1, -2, 1],
  [2, -3, -1],
  [-3, 2, 2],
  [1, 3, 1],
  [-1, -4, -1],
];

function argonCluster(scale = 8): MDState {
  const spacing = 1.05 * RMIN;
  const atoms = [];
  let q = 0;
  for (let a = 0; a < 2; a++) {
    for (let b = 0; b < 2; b++) {
      for (let c = 0; c < 2; c++) {
        atoms.push({
          species: 'argon',
          position: [a * spacing, b * spacing, c * spacing],
          velocity: CLUSTER_KICK[q].map((k) => k * scale),
        });
        q++;
      }
    }
  }
  return makeMDState(atoms);
}

/** `count` ideal (`ε = 0`) atoms on a jittered grid inside `box`. */
function idealGas(count: number, box: { lx: number; ly: number; lz: number }, sigma = 100): MDState {
  // A Lehmer LCG: the product stays under 2^53, so every step is exact in double
  // and the layout is identical on every machine.
  let s = 20260824;
  const next = () => {
    s = (s * 48271) % 2147483647;
    return s / 2147483647;
  };
  const atoms = [];
  for (let i = 0; i < count; i++) {
    atoms.push({
      mass: MASS,
      sigma,
      epsilon: 0,
      position: [next() * box.lx, next() * box.ly, next() * box.lz],
    });
  }
  return makeMDState(atoms);
}

describe('the unit system', () => {
  it('makes the velocity unit exactly one metre per second', () => {
    // pm/ps = 1e-12 m / 1e-12 s. The single most useful property of the pair: a
    // velocity read out of the buffer needs no conversion to check against √(3kT/m).
    expect(MD_VELOCITY_MS).toBe(1);
    // And so the energy unit is the mass unit, in joules.
    expect(MD_ENERGY_J).toBe(AMU_KG);
    expect(ratio(MD_FORCE_N, 1.66053906892e-15)).toBeCloseTo(1, 12);
  });

  it('puts Boltzmann at 8314.46, which is the gas constant per kilomole', () => {
    // Because one atomic mass unit is very nearly one gram per mole.
    expect(MD_BOLTZMANN).toBeCloseTo(8314.4626, 3);
    expect(ratio(MD_BOLTZMANN, BOLTZMANN_SI / AMU_KG)).toBe(1);
    // Derived, not hardcoded, so it cannot drift from the two constants it is from.
    expect(ratio(MD_BOLTZMANN * AMU_KG, BOLTZMANN_SI)).toBeCloseTo(1, 14);
  });

  it('round-trips every converter', () => {
    expect(ratio(mdEnergyToJoules(joulesToMdEnergy(7e-21)), 7e-21)).toBeCloseTo(1, 14);
    expect(ratio(kJPerMolToMdEnergy(mdEnergyToKJPerMol(1234)), 1234)).toBeCloseTo(1, 12);
    expect(ratio(kelvinToMdEnergy(mdEnergyToKelvin(5e5)), 5e5)).toBeCloseTo(1, 14);
    expect(angstromsToMdLength(1)).toBe(100);
    expect(mdLengthToAngstroms(340.5)).toBeCloseTo(3.405, 10);
    expect(nanometresToMdLength(0.3405)).toBeCloseTo(340.5, 8);
    expect(ratio(mdLengthToMetres(1), PICOMETRE_M)).toBe(1);
    expect(ratio(metresToMdLength(3.405e-10), 340.5)).toBeCloseTo(1, 12);
  });

  it('converts a pressure differently in two and three dimensions', () => {
    // 12 orders of magnitude apart, which is why the dimensionality is required
    // rather than defaulted: a wrong answer looks plausible for the other world.
    expect(ratio(mdPressureToSI(1, 3), 1.66053906892e9)).toBeCloseTo(1, 12);
    expect(ratio(mdPressureToSI(1, 2), 1.66053906892e-3)).toBeCloseTo(1, 12);
    expect(ratio(mdPressureToSI(1, 3) / mdPressureToSI(1, 2), 1e12)).toBeCloseTo(1, 10);
  });

  it('reproduces argon from its tabulated numbers', () => {
    // The table says ε/k_B = 119.8 K, σ = 3.405 Å. Both must survive the round trip.
    expect(mdEnergyToKelvin(EPS)).toBeCloseTo(119.8, 10);
    expect(mdLengthToAngstroms(SIG)).toBeCloseTo(3.405, 10);
    // 0.996 kJ/mol is the value chemistry quotes for the argon well depth.
    expect(mdEnergyToKJPerMol(EPS)).toBeCloseTo(0.9960726, 6);
    expect(ratio(EPS, 119.8 * BOLTZMANN_SI * AVOGADRO * 0.001 * 1000 / (AMU_KG * AVOGADRO)))
      .toBeCloseTo(1, 10);
  });

  it('gives argon a legible thermal speed, bond length and timestep', () => {
    // Every number here is order 1e2–1e3, which is the entire point of the unit
    // choice: a value wrong by a thousand is visible at a glance.
    expect(Math.sqrt((3 * MD_BOLTZMANN * 300) / MASS)).toBeCloseTo(432.8, 1);
    expect(RMIN).toBeCloseTo(382.198, 3);
    expect(lennardJonesPairPeriod(MASS, SIG, EPS)).toBeCloseTo(1.26733, 4);
  });
});

describe('the Lennard-Jones potential', () => {
  it('crosses zero at sigma and bottoms out at 2^(1/6) sigma', () => {
    // U(σ) = 4ε(1 − 1) = 0, exactly — σ²/σ² is 1 with no rounding at all.
    expect(lennardJonesPotential(SIG, SIG, EPS)).toBe(0);
    expect(LJ_MINIMUM_FACTOR).toBeCloseTo(1.122462048, 9);
    // U(r_min) = 4ε(¼ − ½) = −ε.
    expect(lennardJonesPotential(1, 1, 1)).toBe(0);
    expect(lennardJonesPotential(LJ_MINIMUM_FACTOR, 1, 1)).toBeCloseTo(-1, 14);
    expect(ratio(lennardJonesPotential(RMIN, SIG, EPS), -EPS)).toBeCloseTo(1, 13);
    // And the force vanishes there, which is what makes it the minimum.
    expect(lennardJonesForce(LJ_MINIMUM_FACTOR, 1, 1)).toBeCloseTo(0, 14);
    expect(lennardJonesForce(RMIN, SIG, EPS)).toBeCloseTo(0, 6);
  });

  it('is repulsive inside the minimum and attractive outside it', () => {
    // Sign convention: positive pushes the pair apart. Flip it and a gas collapses
    // to a point on the first step.
    expect(lennardJonesForce(0.9 * RMIN, SIG, EPS)).toBeGreaterThan(0);
    expect(lennardJonesForce(1.1 * RMIN, SIG, EPS)).toBeLessThan(0);
    expect(lennardJonesForce(0.5 * SIG, SIG, EPS)).toBeGreaterThan(
      lennardJonesForce(0.9 * SIG, SIG, EPS),
    );
    // The attraction dies off, so a far pair is nearly free.
    expect(Math.abs(lennardJonesForce(5 * SIG, SIG, EPS))).toBeLessThan(
      Math.abs(lennardJonesForce(2 * SIG, SIG, EPS)) / 10,
    );
  });

  it('has the force the potential says it should, by finite difference', () => {
    // F = −dU/dr. The landmarks above pass for a force that is off by a factor of
    // two or has the wrong sign convention on one side; this does not. r_min is
    // excluded: U is flat to 2e-8 there against a magnitude of 1e6, so the central
    // difference is entirely rounding and the ratio is meaningless. The force at
    // r_min is pinned by the landmark test instead.
    const h = 1e-5;
    for (const r of [0.85 * SIG, SIG, 1.4 * SIG, 2.2 * SIG]) {
      const numeric =
        -(lennardJonesPotential(r + h, SIG, EPS) - lennardJonesPotential(r - h, SIG, EPS)) /
        (2 * h);
      expect(ratio(lennardJonesForce(r, SIG, EPS), numeric)).toBeCloseTo(1, 7);
    }
  });

  it('reports the virial as r·F', () => {
    for (const r of [0.9 * SIG, RMIN, 2 * SIG]) {
      expect(ratio(lennardJonesVirial(r, SIG, EPS), r * lennardJonesForce(r, SIG, EPS)))
        .toBeCloseTo(1, 13);
    }
    // Zero at the minimum, positive inside, negative outside — the sign that makes
    // a dense liquid's pressure fall below the ideal-gas line.
    expect(lennardJonesVirial(RMIN, SIG, EPS)).toBeCloseTo(0, 6);
    expect(lennardJonesVirial(2 * SIG, SIG, EPS)).toBeLessThan(0);
  });

  it('has curvature 72ε/r_min² at the bottom of the well', () => {
    // The effective spring constant, and the thing that sets the shortest timescale
    // in the system — which is what the timestep has to resolve.
    const k = lennardJonesWellCurvature(SIG, EPS);
    expect(ratio(k, (72 * EPS) / (RMIN * RMIN))).toBeCloseTo(1, 13);
    expect(k).toBeCloseTo(490.9598, 4);
    // Confirmed against a second difference of U, independent of the algebra.
    const h = 0.01;
    const numeric =
      (lennardJonesPotential(RMIN + h, SIG, EPS) -
        2 * lennardJonesPotential(RMIN, SIG, EPS) +
        lennardJonesPotential(RMIN - h, SIG, EPS)) /
      (h * h);
    expect(ratio(k, numeric)).toBeCloseTo(1, 5);
    // 2π√(μ/k) with μ = m/2.
    expect(ratio(lennardJonesPairPeriod(MASS, SIG, EPS), 2 * Math.PI * Math.sqrt(MASS / 2 / k)))
      .toBeCloseTo(1, 14);
  });

  it('measures the step the truncation would leave behind', () => {
    // U(2.5σ) = −0.0163169ε. Small, which is why truncating there is standard, and
    // not zero, which is why it has to be shifted away.
    expect(LJ_DEFAULT_CUTOFF_FACTOR).toBe(2.5);
    expect(lennardJonesShift(2.5, 1, 1)).toBeCloseTo(-0.0163168911, 9);
    expect(ratio(lennardJonesShift(2.5 * SIG, SIG, EPS), -0.016316891136 * EPS))
      .toBeCloseTo(1, 12);
  });

  it('mixes by Lorentz-Berthelot, reducing exactly for one species', () => {
    // Arithmetic in σ, geometric in ε. One species must reduce to the species
    // value, so a single-component run exercises the same path a mixture does.
    expect(mixSigma(SIG, SIG)).toBe(SIG);
    expect(ratio(mixEpsilon(EPS, EPS), EPS)).toBeCloseTo(1, 15);
    expect(mixSigma(255.1, 410)).toBeCloseTo(332.55, 10);
    expect(mixEpsilon(4, 9)).toBeCloseTo(6, 12);
    // ε = 0 mixed with anything is zero: an ideal-gas tracer stays ideal.
    expect(mixEpsilon(0, EPS)).toBe(0);
  });

  it('carries a species table whose entries are all physical', () => {
    const names = Object.keys(LJ_SPECIES);
    expect(names).toContain('argon');
    expect(names.length).toBeGreaterThanOrEqual(7);
    // Heavier noble gases are bigger and stickier, monotonically down the group.
    const noble = ['helium', 'neon', 'argon', 'krypton', 'xenon'];
    for (let i = 1; i < noble.length; i++) {
      expect(LJ_SPECIES[noble[i]].sigma).toBeGreaterThan(LJ_SPECIES[noble[i - 1]].sigma);
      expect(LJ_SPECIES[noble[i]].epsilonOverK).toBeGreaterThan(
        LJ_SPECIES[noble[i - 1]].epsilonOverK,
      );
      expect(LJ_SPECIES[noble[i]].mass).toBeGreaterThan(LJ_SPECIES[noble[i - 1]].mass);
    }
    for (const name of names) {
      const s = LJ_SPECIES[name];
      expect(s.name).toBe(name);
      // Every σ is a few hundred picometres and every well a few tens of kelvin —
      // the range that says the table is in the units it claims.
      expect(s.sigma).toBeGreaterThan(200);
      expect(s.sigma).toBeLessThan(500);
      expect(s.epsilonOverK).toBeGreaterThan(1);
      expect(s.epsilonOverK).toBeLessThan(500);
    }
  });
});

describe('state construction', () => {
  it('builds from the species table or from raw parameters', () => {
    const state = makeMDState([
      { species: 'argon', position: [1, 2, 3], velocity: [4, 5, 6] },
      { mass: 20, sigma: 300, epsilonOverK: 50, position: [7, 8] },
    ]);
    expect(state.count).toBe(2);
    expect(state.masses[0]).toBe(MASS);
    expect(state.sigmas[0]).toBe(SIG);
    expect(ratio(state.epsilons[0], EPS)).toBe(1);
    expect(pos(state, 0)).toEqual([1, 2, 3]);
    expect(vel(state, 0)).toEqual([4, 5, 6]);
    // A missing third component is zero, not undefined.
    expect(pos(state, 1)).toEqual([7, 8, 0]);
    expect(vel(state, 1)).toEqual([0, 0, 0]);
    expect(ratio(state.epsilons[1], kelvinToMdEnergy(50))).toBe(1);
    expect(state.images.length).toBe(6);
    expect(state.images[0]).toBe(0);
  });

  it('lets an explicit epsilon override the kelvin form', () => {
    const state = makeMDState([
      { mass: 1, sigma: 1, epsilonOverK: 100, epsilon: 7, position: [0, 0, 0] },
    ]);
    expect(state.epsilons[0]).toBe(7);
  });

  it('accepts a zero epsilon, because an ideal gas is a legitimate request', () => {
    // And the reference every exact thermodynamic test below is built on.
    const state = makeMDState([{ mass: 1, sigma: 1, epsilon: 0, position: [0, 0, 0] }]);
    expect(state.epsilons[0]).toBe(0);
  });

  it('refuses a state it cannot integrate rather than producing NaN later', () => {
    expect(() => makeMDState([{ species: 'unobtainium', position: [0, 0, 0] }])).toThrow(
      'unknown species',
    );
    expect(() => makeMDState([{ sigma: 1, epsilon: 1, position: [0, 0, 0] }])).toThrow('mass');
    expect(() => makeMDState([{ mass: 0, sigma: 1, epsilon: 1, position: [0, 0, 0] }])).toThrow(
      'mass',
    );
    expect(() => makeMDState([{ mass: 1, epsilon: 1, position: [0, 0, 0] }])).toThrow('sigma');
    expect(() => makeMDState([{ mass: 1, sigma: -1, epsilon: 1, position: [0, 0, 0] }])).toThrow(
      'sigma',
    );
    expect(() => makeMDState([{ mass: 1, sigma: 1, position: [0, 0, 0] }])).toThrow('epsilon');
    expect(() =>
      makeMDState([{ mass: 1, sigma: 1, epsilon: -1, position: [0, 0, 0] }]),
    ).toThrow('epsilon');
    expect(() =>
      makeMDState([{ mass: NaN, sigma: 1, epsilon: 1, position: [0, 0, 0] }]),
    ).toThrow('mass');
  });

  it('clones independently and inspects itself', () => {
    const state = argonPair(RMIN, [1, 0, 0]);
    const copy = cloneMDState(state);
    copy.positions[0] = 999;
    copy.epsilons[0] = 0;
    expect(state.positions[0]).toBe(0);
    expect(ratio(state.epsilons[0], EPS)).toBe(1);
    expect(copy.count).toBe(2);

    expect(mdStateIsPlanar(state)).toBe(true);
    state.velocities[2] = 1;
    expect(mdStateIsPlanar(state)).toBe(false);
    expect(mdStateIsFinite(state)).toBe(true);
    state.positions[1] = NaN;
    expect(mdStateIsFinite(state)).toBe(false);

    expect(maxSigma(state)).toBe(SIG);
    expect(minSigma(state)).toBe(SIG);
    const mixed = makeMDState([
      { species: 'helium', position: [0, 0, 0] },
      { species: 'xenon', position: [1, 0, 0] },
    ]);
    expect(maxSigma(mixed)).toBe(410);
    expect(minSigma(mixed)).toBe(255.1);
    expect(ratio(mdTotalMass(mixed), 4.002602 + 131.293)).toBeCloseTo(1, 14);
  });
});

describe('periodic geometry', () => {
  it('picks the nearest image, including across the halfway point', () => {
    expect(minimumImage(4, 10)).toBe(4);
    expect(minimumImage(6, 10)).toBe(-4);
    expect(minimumImage(-6, 10)).toBe(4);
    expect(minimumImage(0, 10)).toBe(0);
    // Far outside the box: a while-loop would take fifteen thousand iterations
    // here, and would not terminate at all for a blown-up run.
    expect(minimumImage(150003, 10)).toBe(3);
    expect(Math.abs(minimumImage(1e30, 10))).toBeLessThanOrEqual(5);
  });

  it('wraps into the box while keeping the trajectory recoverable', () => {
    const box = makeMDBox(10, 10, 10);
    const state = makeMDState([
      { mass: 1, sigma: 1, epsilon: 0, position: [25, -3, 7] },
      { mass: 1, sigma: 1, epsilon: 0, position: [5, 5, 5] },
    ]);
    mdWrapIntoBox(state, box, 3);
    expect(pos(state, 0)).toEqual([5, 7, 7]);
    expect([state.images[0], state.images[1], state.images[2]]).toEqual([2, -1, 0]);
    // An atom already inside is untouched, wrap counters included.
    expect(pos(state, 1)).toEqual([5, 5, 5]);
    expect([state.images[3], state.images[4], state.images[5]]).toEqual([0, 0, 0]);

    // Without the counters a displacement measured under periodic boundaries
    // saturates at the box size and reports a diffusion coefficient falling to
    // zero as the run gets longer.
    const un = mdUnwrappedPositions(state, box, 3);
    expect([un[0], un[1], un[2]]).toEqual([25, -3, 7]);
  });

  it('leaves the third axis alone in two dimensions', () => {
    const box = makeMDBox(10, 10, 10);
    const state = makeMDState([{ mass: 1, sigma: 1, epsilon: 0, position: [25, 25, 25] }]);
    mdWrapIntoBox(state, box, 2);
    expect(pos(state, 0)).toEqual([5, 5, 25]);
    expect(state.images[2]).toBe(0);
  });

  it('refuses a zero elapsed time for a diffusion coefficient', () => {
    expect(diffusionFromMSD(60, 5, 3)).toBeCloseTo(2, 12);
    expect(diffusionFromMSD(40, 5, 2)).toBeCloseTo(2, 12);
    expect(() => diffusionFromMSD(1, 0)).toThrow('positive');
  });
});

describe('the force sum', () => {
  const cfg = { dimensions: 3 as const, cutoff: 2.5 * SIG };

  it('writes equal and opposite forces, so momentum cannot leak', () => {
    // The cheapest possible check that the pair loop is symmetric: a sign error on
    // one side leaves the trajectory looking almost right while momentum ramps.
    // Atom 1 sits to the right of atom 0 and they are inside the minimum, so the
    // repulsion pushes atom 0 to −x and atom 1 to +x.
    const state = argonPair(0.95 * RMIN);
    const f = mdForces(state, cfg);
    expect(f[0]).toBeLessThan(0);
    expect(f[3]).toBeGreaterThan(0);
    expect(f[0] + f[3]).toBe(0);
    expect(f[1]).toBe(0);
    expect(f[2]).toBe(0);

    // Outside the minimum the pair pulls together instead, which flips both.
    const far = mdForces(argonPair(1.3 * RMIN), cfg);
    expect(far[0]).toBeGreaterThan(0);
    expect(far[0] + far[3]).toBe(0);
  });

  it('shifts the potential so the truncation leaves no step behind', () => {
    // Just inside the cutoff the shifted potential is essentially zero…
    const inside = argonPair(2.5 * SIG - 1e-6);
    expect(Math.abs(mdPotentialEnergy(inside, cfg))).toBeLessThan(1e-3);
    // …and just outside it is exactly zero. Continuity, which is the point.
    const outside = argonPair(2.5 * SIG + 1e-6);
    expect(mdPotentialEnergy(outside, cfg)).toBe(0);

    // Unshifted, the same pair reports −0.0163ε — a 16 000-unit step that every
    // pair drifting across the cutoff adds to the total. The dynamics never sees
    // it, so the trajectory stays plausible while the conservation badge ratchets.
    const raw = mdPotentialEnergy(inside, { ...cfg, shift: false });
    expect(ratio(raw, -0.016316891136 * EPS)).toBeCloseTo(1, 6);
    expect(Math.abs(raw)).toBeGreaterThan(16000);
  });

  it('reports the well depth, the virial and the closest approach', () => {
    const state = argonPair(RMIN);
    const out = new Float64Array(6);
    const r = mdForcesInto(state, out, cfg);
    expect(r.pairsWithinCutoff).toBe(1);
    // At the minimum: U = −ε, less the shift; F = 0; virial = 0.
    expect(ratio(r.potential, -EPS - lennardJonesShift(2.5 * SIG, SIG, EPS))).toBeCloseTo(1, 12);
    expect(r.virial).toBeCloseTo(0, 6);
    expect(r.maxForce).toBeCloseTo(0, 6);
    expect(ratio(r.minSeparation, RMIN)).toBeCloseTo(1, 14);
  });

  it('ignores a pair beyond the cutoff entirely', () => {
    const state = argonPair(3 * SIG);
    const out = new Float64Array(6);
    const r = mdForcesInto(state, out, cfg);
    expect(r.pairsWithinCutoff).toBe(0);
    expect(r.potential).toBe(0);
    expect(r.virial).toBe(0);
    expect(r.minSeparation).toBe(Infinity);
    for (let i = 0; i < 6; i++) expect(out[i]).toBe(0);
  });

  it('interacts through a periodic wall, and not otherwise', () => {
    // Atoms at x = 50 and x = 950 in a 1000 pm box are 900 apart the long way and
    // 100 apart the short way. A cutoff of 400 sees one and not the other.
    const box = makeMDBox(1000, 1000, 1000);
    const state = makeMDState([
      { mass: MASS, sigma: 100, epsilonOverK: 100, position: [50, 500, 500] },
      { mass: MASS, sigma: 100, epsilonOverK: 100, position: [950, 500, 500] },
    ]);
    const open = mdForcesInto(state, new Float64Array(6), { cutoff: 400, box, periodic: false });
    expect(open.pairsWithinCutoff).toBe(0);

    const wrapped = new Float64Array(6);
    const closed = mdForcesInto(state, wrapped, { cutoff: 400, box, periodic: true });
    expect(closed.pairsWithinCutoff).toBe(1);
    expect(ratio(closed.minSeparation, 100)).toBeCloseTo(1, 12);
    // Still equal and opposite, and acting the short way round: atom 0's nearest
    // neighbour is the image at x = −50, and 100 pm is inside σ's minimum, so the
    // repulsion from that image drives atom 0 to +x — away from the wall it is
    // interacting through, which is the whole signature of a periodic force.
    expect(wrapped[0]).toBeGreaterThan(0);
    expect(wrapped[0] + wrapped[3]).toBe(0);
    // The open-boundary run at the same positions produces no force at all, so the
    // sign above cannot have come from the direct 900 pm separation.
    expect(open.maxForce).toBe(0);
  });

  it('flattens to the plane in two dimensions', () => {
    // A z separation must be invisible, or a 2D scene silently has 3D forces.
    const state = makeMDState([
      { species: 'argon', position: [0, 0, 0] },
      { species: 'argon', position: [RMIN, 0, 0] },
    ]);
    const flat = mdForcesInto(state, new Float64Array(6), { ...cfg, dimensions: 2 });
    state.positions[5] = 10_000;
    const raised = mdForcesInto(state, new Float64Array(6), { ...cfg, dimensions: 2 });
    expect(raised.potential).toBe(flat.potential);
    expect(raised.pairsWithinCutoff).toBe(1);
  });

  it('rejects an impossible interaction request', () => {
    const state = argonPair(RMIN);
    expect(() => mdForcesInto(state, new Float64Array(6), { periodic: true })).toThrow('box');
    expect(() => mdForcesInto(state, new Float64Array(6), { cutoff: 0 })).toThrow('cutoff');
    expect(() => mdForcesInto(state, new Float64Array(6), { cutoff: -1 })).toThrow('cutoff');
  });

  it('defaults the cutoff to 2.5 times the largest sigma', () => {
    const state = makeMDState([
      { species: 'helium', position: [0, 0, 0] },
      { species: 'xenon', position: [2.4 * 410, 0, 0] },
    ]);
    // 984 pm is inside 2.5 × 410 but well outside 2.5 × 255.
    expect(mdForcesInto(state, new Float64Array(6), {}).pairsWithinCutoff).toBe(1);
    expect(
      mdForcesInto(state, new Float64Array(6), { cutoff: 2.5 * 255.1 }).pairsWithinCutoff,
    ).toBe(0);
  });
});

describe('temperature and pressure', () => {
  it('counts dN − d degrees of freedom once the drift is out', () => {
    expect(mdDegreesOfFreedom(100, 3, true)).toBe(297);
    expect(mdDegreesOfFreedom(100, 3, false)).toBe(300);
    expect(mdDegreesOfFreedom(100, 2, true)).toBe(198);
    // One atom in its own rest frame has no thermal motion at all, which is right.
    expect(mdDegreesOfFreedom(1, 3, true)).toBe(0);
    const lone = makeMDState([{ mass: 1, sigma: 1, epsilon: 0, position: [0, 0, 0], velocity: [5, 0, 0] }]);
    expect(mdTemperature(lone, 3, true)).toBe(0);
    expect(mdTemperature(lone, 3, false)).toBeGreaterThan(0);
  });

  it('separates the drift from the heat', () => {
    // Two atoms both moving at +100: all translation, no relative motion at all.
    const drifting = argonPair(RMIN, [100, 0, 0], [100, 0, 0]);
    expect(ratio(mdCenterOfMassKineticEnergy(drifting), mdKineticEnergy(drifting)))
      .toBeCloseTo(1, 14);
    expect(mdThermalKineticEnergy(drifting)).toBeCloseTo(0, 6);
    expect(mdTemperature(drifting, 3, true)).toBeCloseTo(0, 6);

    // Equal and opposite: all heat, no translation.
    const hot = argonPair(RMIN, [100, 0, 0], [-100, 0, 0]);
    expect(mdCenterOfMassKineticEnergy(hot)).toBe(0);
    expect(ratio(mdThermalKineticEnergy(hot), MASS * 100 * 100)).toBeCloseTo(1, 14);
  });

  it('measures the same temperature in every frame', () => {
    // Galilean invariance. Without it the thermostat reads a moving box as hot and
    // cools the real thermal motion to compensate — the flying ice cube, which
    // ends with all the energy in one rigid translation and a crystal at absolute
    // zero sailing across the screen.
    const box = makeMDBox(3000, 3000, 3000);
    const state = idealGas(30, box);
    maxwellBoltzmannVelocities(state, 300, makeRNG(11), 3);
    const rest = mdTemperature(state, 3, true);
    expect(ratio(rest, 300)).toBeCloseTo(1, 12);

    for (let i = 0; i < state.count; i++) state.velocities[i * 3] += 5000;
    expect(ratio(mdTemperature(state, 3, true), 300)).toBeCloseTo(1, 8);
    // The raw 3N reading is 138 times too high, which is the size of the bug.
    expect(mdTemperature(state, 3, false) / 300).toBeGreaterThan(100);
  });

  it('inverts equipartition', () => {
    const ke = mdKineticEnergyAtTemperature(300, 50, 3, true);
    expect(ratio(ke, 0.5 * 147 * MD_BOLTZMANN * 300)).toBeCloseTo(1, 14);
    const state = idealGas(50, makeMDBox(4000, 4000, 4000));
    maxwellBoltzmannVelocities(state, 300, makeRNG(3), 3);
    expect(ratio(mdThermalKineticEnergy(state), ke)).toBeCloseTo(1, 11);
  });

  it('states the virial pressure without reference to a temperature', () => {
    // P = (2·KE + Σr·F)/(d·V), exactly as written, so it carries no assumption
    // about how many degrees of freedom somebody counted.
    expect(mdPressureFrom(300, 60, 4, 3)).toBeCloseTo((2 * 300 + 60) / 12, 10);
    expect(mdPressureFrom(300, 60, 4, 2)).toBeCloseTo((2 * 300 + 60) / 8, 10);
    expect(() => mdPressureFrom(1, 1, 0, 3)).toThrow('volume');
  });

  it('gives an ideal gas exactly (N−1)kT/V, not NkT/V', () => {
    // With ε = 0 the virial is identically zero, so the pressure is pure kinetic
    // and the identity is exact to the last digit rather than approximate.
    const box = makeMDBox(3000, 3000, 3000);
    const V = mdVolume(box, 3);
    const state = idealGas(30, box);
    maxwellBoltzmannVelocities(state, 300, makeRNG(7), 3);

    expect(mdVirial(state, { box, periodic: true, cutoff: 400 })).toBe(0);
    const P = mdPressure(state, { box, periodic: true, cutoff: 400, dimensions: 3 });
    expect(ratio(P, idealGasPressure(30, 300, V, 3, true))).toBeCloseTo(1, 12);
    expect(ratio(idealGasPressure(30, 300, V, 3, true), (29 * MD_BOLTZMANN * 300) / V))
      .toBeCloseTo(1, 13);

    // The textbook NkT/V is 3.4% high at N = 30 — small enough to look like solver
    // error and large enough for a viewer to notice, which is why it is named.
    expect(ratio(idealGasPressure(30, 300, V, 3, false), idealGasPressure(30, 300, V, 3, true)))
      .toBeCloseTo(30 / 29, 10);
    expect(() => idealGasPressure(10, 300, 0)).toThrow('volume');
  });

  it('reports density in the reduced units a phase diagram is drawn in', () => {
    const box = makeMDBox(1000, 1000, 1000);
    const state = idealGas(10, box, SIG);
    expect(ratio(mdNumberDensity(state, box, 3), 1e-8)).toBeCloseTo(1, 12);
    expect(ratio(reducedDensity(state, box, 3), 1e-8 * SIG ** 3)).toBeCloseTo(1, 12);
    expect(reducedDensity(state, box, 3)).toBeCloseTo(0.3948, 4);
    // Argon liquefies near T* ≈ 0.7, which its 87 K boiling point sits just under.
    expect(reducedTemperature(119.8, EPS)).toBeCloseTo(1, 12);
    expect(reducedTemperature(87, EPS)).toBeCloseTo(0.7262, 4);
  });

  it('adds up total energy including the drift', () => {
    // Unlike temperature and pressure: a drift is still energy, and hiding it here
    // would hide a momentum leak.
    const state = argonPair(RMIN, [100, 0, 0], [100, 0, 0]);
    const cfg = { cutoff: 2.5 * SIG };
    expect(ratio(mdTotalEnergy(state, cfg), mdKineticEnergy(state) + mdPotentialEnergy(state, cfg)))
      .toBe(1);
    expect(mdKineticEnergy(state)).toBeGreaterThan(0);
    expect(mdThermalKineticEnergy(state)).toBeLessThan(mdKineticEnergy(state) / 1e10);
  });
});

describe('initialisation', () => {
  it('hits the requested temperature exactly and leaves no drift', () => {
    // With N = 100 the drawn temperature scatters by ~8%; a scene that says 300 K
    // should start at 300 K, so the draw is rescaled.
    const state = idealGas(100, makeMDBox(5000, 5000, 5000));
    maxwellBoltzmannVelocities(state, 300, makeRNG(1234), 3);
    expect(ratio(mdTemperature(state, 3, true), 300)).toBeCloseTo(1, 12);
    // The drift is gone, measured against the scale of the individual velocities.
    let speedSum = 0;
    for (let i = 0; i < state.count; i++) speedSum += MASS * Math.hypot(...vel(state, i));
    expect(mdMomentumMagnitude(state) / speedSum).toBeLessThan
      (1e-14);
  });

  it('replays bit for bit from the same seed, and differs from another', () => {
    // The RNG is injected, never constructed here, precisely so this holds.
    const a = idealGas(20, makeMDBox(2000, 2000, 2000));
    const b = idealGas(20, makeMDBox(2000, 2000, 2000));
    maxwellBoltzmannVelocities(a, 250, makeRNG(99), 3);
    maxwellBoltzmannVelocities(b, 250, makeRNG(99), 3);
    for (let i = 0; i < a.count * 3; i++) expect(b.velocities[i]).toBe(a.velocities[i]);

    const c = idealGas(20, makeMDBox(2000, 2000, 2000));
    maxwellBoltzmannVelocities(c, 250, makeRNG(100), 3);
    let differs = 0;
    for (let i = 0; i < a.count * 3; i++) if (c.velocities[i] !== a.velocities[i]) differs++;
    expect(differs).toBeGreaterThan(50);
  });

  it('spreads speeds over a Maxwell distribution, not a single value', () => {
    // A common bug is to give every atom the same speed in a random direction,
    // which reproduces the temperature exactly and gets the distribution wrong.
    const state = idealGas(2000, makeMDBox(20000, 20000, 20000));
    maxwellBoltzmannVelocities(state, 300, makeRNG(2026), 3);
    const speeds = [];
    for (let i = 0; i < state.count; i++) speeds.push(Math.hypot(...vel(state, i)));
    const mean = speeds.reduce((s, v) => s + v, 0) / speeds.length;
    const rms = Math.sqrt(speeds.reduce((s, v) => s + v * v, 0) / speeds.length);
    // Maxwell has ⟨v⟩/v_rms = √(8/3π) = 0.9213, a fixed ratio no fixed-speed
    // distribution can produce (it would give 1).
    expect(ratio(mean / rms, Math.sqrt(8 / (3 * Math.PI)))).toBeCloseTo(1, 2);
    expect(ratio(rms, Math.sqrt((3 * MD_BOLTZMANN * 300) / MASS))).toBeCloseTo(1, 2);
    expect(Math.min(...speeds)).toBeLessThan(mean / 2);
    expect(Math.max(...speeds)).toBeGreaterThan(2 * mean);
  });

  it('keeps a two-dimensional draw in the plane', () => {
    const state = idealGas(40, makeMDBox(3000, 3000, 3000));
    for (let i = 0; i < state.count; i++) state.positions[i * 3 + 2] = 0;
    maxwellBoltzmannVelocities(state, 200, makeRNG(5), 2);
    for (let i = 0; i < state.count; i++) expect(state.velocities[i * 3 + 2]).toBe(0);
    expect(mdStateIsPlanar(state)).toBe(true);
    expect(ratio(mdTemperature(state, 2, true), 200)).toBeCloseTo(1, 12);
  });

  it('handles absolute zero and refuses a negative temperature', () => {
    const state = idealGas(10, makeMDBox(1000, 1000, 1000));
    maxwellBoltzmannVelocities(state, 0, makeRNG(1), 3);
    // `Math.abs` because scaling a negative draw by zero gives −0, which is a
    // perfectly frozen atom and not a defect worth encoding a sign for.
    for (let i = 0; i < state.count * 3; i++) expect(Math.abs(state.velocities[i])).toBe(0);
    expect(mdKineticEnergy(state)).toBe(0);
    expect(mdTemperature(state, 3, true)).toBe(0);
    expect(() => maxwellBoltzmannVelocities(state, -1, makeRNG(1), 3)).toThrow('temperature');
  });

  it('builds a lattice whose spacing and box agree', () => {
    const { state, box } = mdLattice({ species: ARGON, perSide: 3 });
    expect(state.count).toBe(27);
    const spacing = 1.15 * RMIN;
    expect(ratio(box.lx, 3 * spacing)).toBeCloseTo(1, 12);
    // Half-spacing offsets, so the gap across the periodic boundary equals the gap
    // inside it — otherwise the first row is jammed against the last.
    expect(pos(state, 0)[0]).toBeCloseTo(0.5 * spacing, 8);
    for (let i = 0; i < state.count; i++) {
      for (const x of pos(state, i)) {
        expect(x).toBeGreaterThan(0);
        expect(x).toBeLessThan(box.lx);
      }
    }
    // Nearest-neighbour separation is exactly the spacing.
    expect(ratio(separation(state, 0, 1), spacing)).toBeCloseTo(1, 10);
  });

  it('flattens a two-dimensional lattice and thermalises on request', () => {
    const flat = mdLattice({ species: ARGON, perSide: 4, dimensions: 2, spacing: 400 });
    expect(flat.state.count).toBe(16);
    expect(mdStateIsPlanar(flat.state)).toBe(true);
    expect(mdVolume(flat.box, 2)).toBeCloseTo(1600 * 1600, 6);

    const warm = mdLattice({
      species: ARGON,
      perSide: 3,
      spacing: 420,
      temperature: 150,
      rng: makeRNG(8),
    });
    expect(ratio(mdTemperature(warm.state, 3, true), 150)).toBeCloseTo(1, 12);

    expect(() => mdLattice({ species: ARGON, perSide: 2.5 })).toThrow('perSide');
    expect(() => mdLattice({ species: ARGON, perSide: 0 })).toThrow('perSide');
    expect(() => mdLattice({ species: ARGON, perSide: 2, spacing: 0 })).toThrow('spacing');
    // A temperature with no RNG would be a run that cannot be replayed.
    expect(() => mdLattice({ species: ARGON, perSide: 2, temperature: 100 })).toThrow('rng');
  });
});

describe('the radial distribution function', () => {
  it('finds the exact shell counts of a simple cubic lattice', () => {
    // 64 atoms, periodic. Each has 6 neighbours at the spacing, 12 at √2 and 8 at
    // √3 — so 192, 384 and 256 pairs. Integers, so this is a count, not a fit.
    const spacing = 439.5;
    const { state, box } = mdLattice({ species: ARGON, perSide: 4, spacing });
    const rMax = 1.9 * spacing;
    const g = radialDistribution(state, box, { bins: 380, rMax, periodic: true });

    let total = 0;
    for (const c of g.counts) total += c;
    expect(total).toBe(832);
    expect(g.binWidth).toBeCloseTo(rMax / 380, 8);

    const shell = (factor: number) => g.counts[Math.floor((factor * spacing) / g.binWidth)];
    expect(shell(1)).toBe(192);
    expect(shell(Math.SQRT2)).toBe(384);
    expect(shell(Math.sqrt(3))).toBe(256);

    // And nothing at all closer than the spacing: g(r) = 0 inside the first shell
    // is the signature of a structure rather than a gas.
    const firstShellBin = Math.floor(spacing / g.binWidth);
    for (let b = 0; b < firstShellBin; b++) {
      expect(g.counts[b]).toBe(0);
      expect(g.g[b]).toBe(0);
    }
    expect(g.g[firstShellBin]).toBeGreaterThan(20);
    expect(g.r[0]).toBeCloseTo(0.5 * g.binWidth, 8);
  });

  it('normalises to one for a uniform gas', () => {
    // The definition: the ratio of the observed pair density to an ideal gas of the
    // same mean density. A single frame is noisy — g(r) is an ensemble average —
    // so this checks the normalisation, not convergence.
    const box = makeMDBox(4000, 4000, 4000);
    const state = idealGas(400, box, 100);
    const g = radialDistribution(state, box, { bins: 20, rMax: 2000, periodic: true });
    let weighted = 0;
    let count = 0;
    // Skip the innermost bins, where a few hundred atoms give single-digit counts.
    for (let b = 8; b < 20; b++) {
      weighted += g.g[b];
      count++;
    }
    expect(weighted / count).toBeCloseTo(1, 1);
  });

  it('counts the same pairs a brute-force sweep does', () => {
    const box = makeMDBox(2000, 2000, 2000);
    const state = idealGas(60, box, 100);
    const rMax = 700;
    const g = radialDistribution(state, box, { bins: 35, rMax, periodic: true });
    let brute = 0;
    for (let i = 0; i < state.count; i++) {
      for (let j = i + 1; j < state.count; j++) {
        const dx = minimumImage(state.positions[i * 3] - state.positions[j * 3], box.lx);
        const dy = minimumImage(state.positions[i * 3 + 1] - state.positions[j * 3 + 1], box.ly);
        const dz = minimumImage(state.positions[i * 3 + 2] - state.positions[j * 3 + 2], box.lz);
        if (Math.hypot(dx, dy, dz) < rMax) brute++;
      }
    }
    let total = 0;
    for (const c of g.counts) total += c;
    expect(total).toBe(brute);
    expect(brute).toBeGreaterThan(20);
  });

  it('defaults rMax to half the box and refuses a degenerate request', () => {
    const box = makeMDBox(1000, 800, 1200);
    const state = idealGas(20, box, 100);
    const g = radialDistribution(state, box, { bins: 10 });
    // Half the *smallest* edge: past that the shell volume is wrong.
    expect(g.binWidth * 10).toBeCloseTo(400, 8);
    expect(() => radialDistribution(state, box, { bins: 0 })).toThrow('bin');
    expect(() => radialDistribution(state, box, { rMax: 0 })).toThrow('rMax');
  });
});

describe('the solver', () => {
  const openCfg = { dimensions: 3 as const, cutoff: 2.5 * SIG, maxTravel: 1e9 };

  it('agrees with the brute-force sum bit for bit, at every step', () => {
    // The neighbour list visits a subsequence of the same pairs in the same order,
    // so the accumulations are identical — not close, identical. A tolerance here
    // would let a stale list hide inside the rounding, and a stale list is
    // invisible in a picture: it looks like a slightly more ideal gas.
    const spacing = 439.53;
    const { state, box } = mdLattice({
      species: ARGON,
      perSide: 3,
      spacing,
      temperature: 200,
      rng: makeRNG(42),
    });
    const cfg = {
      dimensions: 3 as const,
      box,
      periodic: true,
      cutoff: 500,
      skin: 120,
      maxTravel: 1e9,
    };
    const solver = new MDSolver(cfg);
    for (let s = 0; s < 60; s++) {
      solver.step(state, 0.002);
      const brute = mdForcesInto(state, new Float64Array(state.count * 3), cfg);
      expect(solver.diagnostics.potentialEnergy).toBe(brute.potential);
      expect(solver.diagnostics.virial).toBe(brute.virial);
      expect(solver.diagnostics.pairsWithinCutoff).toBe(brute.pairsWithinCutoff);
      expect(solver.diagnostics.maxForce).toBe(brute.maxForce);
    }
    // The list is genuinely being reused: a rebuild every step would pass the test
    // above while throwing the optimisation away.
    expect(solver.diagnostics.rebuilds).toBeGreaterThan(0);
    expect(solver.diagnostics.rebuilds).toBeLessThan(20);
    expect(solver.diagnostics.neighbourPairs).toBeGreaterThan(
      solver.diagnostics.pairsWithinCutoff,
    );
  });

  it('runs backwards to exactly where it started', () => {
    // Velocity Verlet is time-reversible, and there is no closed form for eight
    // interacting atoms — so this symmetry is the trajectory test. An integrator
    // with a hidden damping term, or a half-kick applied twice, fails it while
    // still producing a plausible-looking cluster.
    const state = argonCluster();
    const start = state.positions.slice();
    const startV = state.velocities.slice();
    const solver = new MDSolver(openCfg);
    for (let s = 0; s < 50; s++) solver.step(state, 0.002);
    expect(separation(state, 0, 7)).toBeGreaterThan(0);
    for (let s = 0; s < 50; s++) solver.step(state, -0.002);

    for (let i = 0; i < state.count * 3; i++) {
      expect(Math.abs(state.positions[i] - start[i])).toBeLessThan(1e-7);
      expect(Math.abs(state.velocities[i] - startV[i])).toBeLessThan(1e-7);
    }
    expect(solver.diagnostics.time).toBeCloseTo(0, 9);
    expect(solver.diagnostics.steps).toBe(100);
  });

  it('has second-order energy error: halving dt quarters the drift', () => {
    // The load-bearing integrator test. A first-order scheme mislabelled as Verlet
    // conserves energy well enough to look right at one timestep; what it cannot
    // do is improve quadratically when the step shrinks.
    const measure = (dt: number, steps: number) => {
      const state = argonCluster();
      const e0 = mdTotalEnergy(state, openCfg);
      const solver = new MDSolver(openCfg);
      let worst = 0;
      for (let s = 0; s < steps; s++) {
        solver.step(state, dt);
        worst = Math.max(worst, Math.abs(solver.diagnostics.totalEnergy - e0));
      }
      return { worst, rel: worst / Math.abs(e0), diagnostics: solver.diagnostics };
    };

    const coarse = measure(0.002, 1000);
    const fine = measure(0.001, 1000);
    expect(coarse.rel).toBeLessThan(1e-5);
    expect(fine.rel).toBeLessThan(2e-6);
    // Second order in dt, so a factor of two in the step is a factor of four here.
    expect(coarse.worst / fine.worst).toBeGreaterThan(3);
    expect(coarse.worst / fine.worst).toBeLessThan(6);
    // The energy oscillates about the true value rather than walking away — a
    // symplectic integrator's signature, and what makes long runs trustworthy.
    expect(coarse.diagnostics.closeApproaches).toBe(0);
    expect(coarse.diagnostics.minSeparation).toBeGreaterThan(0.8 * SIG);
    // One sub-cycle throughout: the travel limit was not the thing holding it
    // together, so the numbers above are the integrator's own.
    expect(coarse.diagnostics.substeps).toBe(1);
  });

  it('conserves momentum, and angular momentum for an isolated pair', () => {
    const cluster = argonCluster();
    expect(mdMomentumMagnitude(cluster)).toBeCloseTo(0, 10);
    const solver = new MDSolver(openCfg);
    for (let s = 0; s < 300; s++) solver.step(cluster, 0.002);
    // Equal and opposite forces make this exact to rounding, not to a tolerance
    // that grows with the run: a leak would ramp linearly and be obvious.
    let scale = 0;
    for (let i = 0; i < cluster.count; i++) scale += MASS * Math.hypot(...vel(cluster, i));
    expect(mdMomentumMagnitude(cluster) / scale).toBeLessThan(1e-13);

    // A central force exerts no torque, so an isolated pair keeps its L exactly —
    // the one instrument that can see a force pointing anywhere but along r.
    const pair = argonPair(1.4 * SIG, [0, 40, 0], [0, -40, 0]);
    const l0 = angularMomentumZ(pair);
    expect(l0).not.toBe(0);
    const pairSolver = new MDSolver(openCfg);
    for (let s = 0; s < 400; s++) pairSolver.step(pair, 0.002);
    expect(ratio(angularMomentumZ(pair), l0)).toBeCloseTo(1, 10);
  });

  it('reproduces the two-atom oscillation period from 72ε/r_min²', () => {
    // The only closed-form timescale the module has: 2π√(μ/k) with μ = m/2 and
    // k = U''(r_min). Measured by interpolating the zero crossings of r − r_min.
    const theory = lennardJonesPairPeriod(MASS, SIG, EPS);
    const periodFor = (amplitude: number) => {
      const state = argonPair(RMIN + amplitude);
      const solver = new MDSolver(openCfg);
      const crossings: number[] = [];
      let prev = separation(state, 0, 1) - RMIN;
      let t = 0;
      const dt = 0.0005;
      for (let s = 0; s < 4200; s++) {
        solver.step(state, dt);
        t += dt;
        const cur = separation(state, 0, 1) - RMIN;
        if ((prev > 0 && cur <= 0) || (prev < 0 && cur >= 0)) {
          crossings.push(t - (dt * cur) / (cur - prev));
        }
        prev = cur;
      }
      expect(crossings.length).toBeGreaterThanOrEqual(3);
      return crossings[2] - crossings[0];
    };

    // At 1 pm amplitude — a quarter of a percent of r_min — the well is harmonic
    // to within 2 parts in 10 000.
    expect(ratio(periodFor(1), theory)).toBeCloseTo(1, 3);
    expect(theory).toBeCloseTo(1.26733, 4);
    // Anharmonicity is real and has a direction: the outer wall is softer than the
    // inner one, so a wider swing takes longer. Getting this backwards would mean
    // the r⁻⁶ and r⁻¹² terms had been transposed.
    expect(periodFor(5)).toBeGreaterThan(periodFor(2));
    expect(periodFor(2)).toBeGreaterThan(periodFor(1));
    expect(ratio(periodFor(5), theory)).toBeLessThan(1.02);
  });

  it('flies an ideal gas ballistically across many periodic images', () => {
    // With ε = 0 there are no forces, so MSD = ⟨v²⟩t² exactly. That makes this a
    // test of the wrap counters rather than of the dynamics: without them the
    // displacement saturates at the box size and the diffusion coefficient falls
    // to zero as the run gets longer.
    const box = makeMDBox(1000, 1000, 1000);
    const state = idealGas(12, box, 100);
    maxwellBoltzmannVelocities(state, 300, makeRNG(77), 3);
    const reference = mdUnwrappedPositions(state, box, 3);
    let v2 = 0;
    for (let i = 0; i < state.count; i++) {
      const [vx, vy, vz] = vel(state, i);
      v2 += vx * vx + vy * vy + vz * vz;
    }
    v2 /= state.count;

    const dt = 1 / 64; // exactly representable, so t is exact too
    const steps = 400;
    const solver = new MDSolver({
      dimensions: 3,
      box,
      periodic: true,
      cutoff: 300,
      skin: 100,
      maxTravel: 1e9,
    });
    for (let s = 0; s < steps; s++) solver.step(state, dt);
    const t = steps * dt;
    expect(t).toBe(6.25);

    const msd = meanSquareDisplacement(state, box, reference, 3);
    expect(ratio(msd, v2 * t * t)).toBeCloseTo(1, 9);
    // Several box lengths travelled, so the counters have really been exercised.
    expect(Math.sqrt(msd) / box.lx).toBeGreaterThan(2);
    let maxWrap = 0;
    for (let i = 0; i < state.count * 3; i++) maxWrap = Math.max(maxWrap, Math.abs(state.images[i]));
    expect(maxWrap).toBeGreaterThanOrEqual(2);
    // And every atom is still drawable, i.e. inside the box.
    for (let i = 0; i < state.count; i++) {
      for (const x of pos(state, i)) {
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThan(1000);
      }
    }
    // Free flight cannot change the temperature.
    expect(ratio(solver.diagnostics.temperature, 300)).toBeCloseTo(1, 10);
    expect(solver.diagnostics.potentialEnergy).toBe(0);
    expect(solver.diagnostics.virial).toBe(0);
  });

  it('bounces off reflecting walls without changing speed', () => {
    const box = makeMDBox(1000, 1000, 1000);
    const state = makeMDState([
      { mass: MASS, sigma: 100, epsilon: 0, position: [500, 500, 500], velocity: [130, -70, 0] },
    ]);
    const energy = mdKineticEnergy(state);
    const solver = new MDSolver({
      dimensions: 3,
      box,
      reflecting: true,
      cutoff: 300,
      maxTravel: 1e9,
    });
    for (let s = 0; s < 60; s++) solver.step(state, 0.5);
    expect(solver.diagnostics.wallHits).toBeGreaterThan(2);
    // Negating one component is bit-exact in floating point, so a reflecting wall
    // has no excuse for losing energy.
    expect(mdKineticEnergy(state)).toBe(energy);
    for (const x of pos(state, 0)) {
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThanOrEqual(1000);
    }
  });

  it('sub-cycles a step that is too large instead of throwing', () => {
    // A scene handing over a step three times too big should get softer dynamics
    // and a diagnostic, not an exception.
    const state = makeMDState([
      { mass: MASS, sigma: 100, epsilon: 0, position: [0, 0, 0], velocity: [100, 0, 0] },
    ]);
    const solver = new MDSolver({ maxTravel: 1, maxSubsteps: 20 });
    solver.step(state, 0.1); // travel 10 pm at a 1 pm limit
    expect(solver.diagnostics.substeps).toBe(10);
    expect(pos(state, 0)[0]).toBeCloseTo(10, 10);

    // The cap is a cap: past it the step is simply taken too coarsely, which is
    // why it is reported rather than silently applied.
    const capped = new MDSolver({ maxTravel: 1, maxSubsteps: 4 });
    capped.step(state, 0.1);
    expect(capped.diagnostics.substeps).toBe(4);

    // A slow atom needs no sub-cycling at all.
    const calm = new MDSolver({ maxTravel: 1 });
    calm.step(state, 0.001);
    expect(calm.diagnostics.substeps).toBe(1);
  });

  it('treats dt = 0 as nothing and a non-finite dt as an error', () => {
    const state = argonPair(RMIN, [3, 0, 0]);
    const solver = new MDSolver(openCfg);
    solver.step(state, 0);
    expect(solver.diagnostics.steps).toBe(0);
    expect(pos(state, 0)[0]).toBe(0);
    // There is no smaller step to fall back to, and letting it through fills every
    // buffer with NaN one step later.
    expect(() => solver.step(state, NaN)).toThrow('finite');
    expect(() => solver.step(state, Infinity)).toThrow('finite');
  });

  it('resets its counters without forgetting how to run', () => {
    const state = argonCluster();
    const solver = new MDSolver(openCfg);
    for (let s = 0; s < 10; s++) solver.step(state, 0.001);
    expect(solver.diagnostics.steps).toBe(10);
    solver.reset();
    expect(solver.diagnostics.steps).toBe(0);
    expect(solver.diagnostics.time).toBe(0);
    expect(solver.diagnostics.rebuilds).toBe(0);
    solver.step(state, 0.001);
    expect(solver.diagnostics.steps).toBe(1);
    expect(Number.isFinite(solver.diagnostics.totalEnergy)).toBe(true);
  });

  it('reports the cutoff and skin it settled on', () => {
    const state = argonCluster();
    const defaults = new MDSolver({});
    expect(defaults.effectiveCutoff(state)).toBeCloseTo(2.5 * SIG, 8);
    expect(defaults.effectiveSkin(state)).toBeCloseTo(0.25 * 2.5 * SIG, 8);
    const explicit = new MDSolver({ cutoff: 600, skin: 50 });
    expect(explicit.effectiveCutoff(state)).toBe(600);
    expect(explicit.effectiveSkin(state)).toBe(50);
  });

  it('rejects a box too small for its own cutoff', () => {
    // Past L/2 a neighbour has a second image inside the cutoff and minimum image
    // can only ever return the nearest — so the rest of the interaction is dropped
    // in silence, leaving a system missing part of its own attraction.
    const box = makeMDBox(1000, 1000, 1000);
    const state = idealGas(4, box, 100);
    const bad = new MDSolver({ box, periodic: true, cutoff: 400, skin: 200 });
    expect(() => bad.step(state, 0.001)).toThrow('minimum image');
    expect(() => bad.step(state, 0.001)).toThrow('half the shortest box edge');
    // Exactly at the limit is allowed.
    const ok = new MDSolver({ box, periodic: true, cutoff: 400, skin: 100, maxTravel: 1e9 });
    ok.step(state, 0.001);
    expect(ok.diagnostics.steps).toBe(1);
    // The shortest edge is what counts, not the longest.
    const slab = makeMDBox(4000, 300, 4000);
    const flat = new MDSolver({ box: slab, periodic: true, cutoff: 400, skin: 0 });
    expect(() => flat.step(idealGas(4, slab, 100), 0.001)).toThrow('minimum image');
  });

  it('refuses a configuration that cannot mean anything', () => {
    expect(() => new MDSolver({ periodic: true })).toThrow('box');
    expect(() => new MDSolver({ reflecting: true })).toThrow('box');
    const box = makeMDBox(1000, 1000, 1000);
    expect(() => new MDSolver({ box, periodic: true, reflecting: true })).toThrow(
      'periodic or reflecting',
    );
    expect(() => new MDSolver({ cutoff: 0 })).toThrow('cutoff');
    expect(() => new MDSolver({ skin: -1 })).toThrow('skin');
    expect(() => new MDSolver({ thermostat: 'rescale' })).toThrow('temperature');
    expect(() => new MDSolver({ thermostat: 'berendsen', temperature: 300, tau: 0 })).toThrow(
      'tau',
    );
    expect(() => new MDSolver({ maxSubsteps: 0 })).toThrow('maxSubsteps');
    // A 2D run with a z component would silently be a 3D run.
    const raised = argonPair(RMIN);
    raised.positions[2] = 5;
    expect(() => new MDSolver({ dimensions: 2 }).step(raised, 0.001)).toThrow('two-dimensional');
  });

  it('runs a whole simulation in one call', () => {
    const state = argonCluster();
    const d = simulateMD(state, openCfg, 0.001, 50);
    expect(d.steps).toBe(50);
    expect(d.time).toBeCloseTo(0.05, 10);
    expect(d.pressure).toBeNaN(); // no box to divide by
    expect(d.potentialEnergy).toBeLessThan(0);
    expect(d.thermostatWork).toBe(0);
    expect(d.thermostatScale).toBe(1);
    expect(mdStateIsFinite(state)).toBe(true);
  });
});

describe('the thermostat', () => {
  it('gives the rescale factor the two forms it should have', () => {
    // No coupling time, or one shorter than the step: instantaneous.
    expect(velocityRescaleFactor(100, 400, 0.01, 0)).toBeCloseTo(2, 12);
    expect(velocityRescaleFactor(100, 400, 0.01, 0.005)).toBeCloseTo(2, 12);
    // Berendsen: λ² = 1 + (dt/τ)(T₀/T − 1).
    expect(velocityRescaleFactor(100, 300, 0.002, 0.1)).toBeCloseTo(Math.sqrt(1.04), 12);
    expect(velocityRescaleFactor(300, 300, 0.002, 0.1)).toBe(1);
    // A zero current temperature has no factor that would help: there is nothing to
    // scale, and dividing by it would return Infinity.
    expect(velocityRescaleFactor(0, 300, 0.01, 0)).toBe(1);
    // Aggressive cooling stays real. λ² = 1 + (dt/τ)(T₀/T − 1) can only go negative
    // for dt/τ > 1/(1 − T₀/T) > 1, and dt ≥ τ has already been routed to the
    // instantaneous branch above — so the clamp inside is unreachable defence, and
    // the strongest legal request is a factor just above zero rather than below it.
    const hard = velocityRescaleFactor(1000, 1, 0.999, 1);
    expect(hard).toBeGreaterThan(0);
    expect(hard).toBeLessThan(0.05);
    // Just over the boundary the Berendsen form is continuous with the outright
    // rescale it becomes at dt = τ.
    expect(velocityRescaleFactor(400, 100, 1, 1.0000001)).toBeCloseTo(0.5, 6);
  });

  it('follows the closed Berendsen recurrence exactly for an ideal gas', () => {
    // With ε = 0 nothing but the thermostat can move energy, so
    // T ← T + (dt/τ)(T₀ − T) holds to the last digit. Twelve digits of agreement
    // over a hundred steps pins the coupling strength, the sign, and the fact that
    // it is applied once per step rather than once per sub-cycle.
    const box = makeMDBox(4000, 4000, 4000);
    const state = idealGas(50, box);
    maxwellBoltzmannVelocities(state, 100, makeRNG(21), 3);
    const dt = 0.002;
    const tau = 0.05;
    const solver = new MDSolver({
      dimensions: 3,
      box,
      periodic: true,
      cutoff: 500,
      skin: 100,
      thermostat: 'berendsen',
      temperature: 300,
      tau,
      maxTravel: 1e9,
    });
    const e0 = mdKineticEnergy(state);
    let predicted = 100;
    for (let s = 0; s < 100; s++) {
      solver.step(state, dt);
      predicted += (dt / tau) * (300 - predicted);
    }
    expect(predicted).toBeCloseTo(296.626, 3);
    expect(ratio(solver.diagnostics.temperature, predicted)).toBeCloseTo(1, 10);
    expect(solver.diagnostics.temperature).toBeGreaterThan(100);
    expect(solver.diagnostics.temperature).toBeLessThan(300);

    // Every joule it injected is accounted for, so `E − thermostatWork` is the
    // quantity a conservation badge should watch once the thermostat is on.
    expect(solver.diagnostics.thermostatWork).toBeGreaterThan(0);
    expect(ratio(solver.diagnostics.totalEnergy - solver.diagnostics.thermostatWork, e0))
      .toBeCloseTo(1, 10);
  });

  it('lands on the target in one step when told to rescale outright', () => {
    const box = makeMDBox(4000, 4000, 4000);
    const state = idealGas(40, box);
    maxwellBoltzmannVelocities(state, 500, makeRNG(31), 3);
    const solver = new MDSolver({
      dimensions: 3,
      box,
      periodic: true,
      cutoff: 500,
      skin: 100,
      thermostat: 'rescale',
      temperature: 250,
      maxTravel: 1e9,
    });
    solver.step(state, 0.002);
    expect(ratio(solver.diagnostics.temperature, 250)).toBeCloseTo(1, 12);
    expect(solver.diagnostics.thermostatScale).toBeCloseTo(Math.sqrt(0.5), 10);
    // It removed heat, so the work is negative.
    expect(solver.diagnostics.thermostatWork).toBeLessThan(0);
  });

  it('changes the heat without touching the momentum', () => {
    // A thermostat has no business editing the momentum, so it rescales about the
    // centre-of-mass velocity. Scaling the raw velocities instead would drag the
    // drift along with the heat: a cooled box would also slow down.
    const box = makeMDBox(4000, 4000, 4000);
    const state = idealGas(40, box);
    maxwellBoltzmannVelocities(state, 600, makeRNG(41), 3);
    for (let i = 0; i < state.count; i++) state.velocities[i * 3] += 5000;
    const p0 = mdMomentumMagnitude(state);
    expect(p0).toBeGreaterThan(0);

    const solver = new MDSolver({
      dimensions: 3,
      box,
      periodic: true,
      cutoff: 500,
      skin: 100,
      thermostat: 'rescale',
      temperature: 300,
      maxTravel: 1e9,
    });
    for (let s = 0; s < 20; s++) solver.step(state, 0.002);
    // The heat halved, twice over…
    expect(ratio(solver.diagnostics.temperature, 300)).toBeCloseTo(1, 10);
    // …and the drift did not move. Scaling raw velocities would have cut it by 30%.
    expect(ratio(mdMomentumMagnitude(state), p0)).toBeCloseTo(1, 10);
  });

  it('leaves everything alone when it is switched off', () => {
    const state = argonCluster();
    const solver = new MDSolver({ cutoff: 2.5 * SIG, maxTravel: 1e9 });
    for (let s = 0; s < 20; s++) solver.step(state, 0.001);
    expect(solver.diagnostics.thermostatWork).toBe(0);
    expect(solver.diagnostics.thermostatScale).toBe(1);
  });

  it('cools a hot lattice toward its target', () => {
    // The realistic case, with a real potential: the thermostat has to fight the
    // energy sloshing between kinetic and potential, and still get there.
    const { state, box } = mdLattice({
      species: ARGON,
      perSide: 3,
      spacing: 439.53,
      temperature: 400,
      rng: makeRNG(55),
    });
    const solver = new MDSolver({
      dimensions: 3,
      box,
      periodic: true,
      cutoff: 500,
      skin: 120,
      thermostat: 'berendsen',
      temperature: 120,
      tau: 0.02,
      maxTravel: 1e9,
    });
    for (let s = 0; s < 400; s++) solver.step(state, 0.002);
    // Within a few percent, and not clamped dead: a canonical ensemble fluctuates
    // by √(2/dof) = 15% at this size, so demanding more would be demanding a bug.
    expect(solver.diagnostics.temperature).toBeGreaterThan(100);
    expect(solver.diagnostics.temperature).toBeLessThan(145);
    expect(solver.diagnostics.thermostatWork).toBeLessThan(0);
    expect(mdStateIsFinite(state)).toBe(true);
    // Still bound, and still a solid: g(r) has a gap before the first shell.
    const g = radialDistribution(state, box, { bins: 40, rMax: 600, periodic: true });
    expect(g.counts[0]).toBe(0);
    expect(solver.diagnostics.closeApproaches).toBe(0);
  });
});

describe('drift removal', () => {
  it('is re-exported so a scene need not reach into nbody', () => {
    const state = argonPair(RMIN, [10, 0, 0], [30, 0, 0]);
    expect(mdMomentumMagnitude(state)).toBeCloseTo(MASS * 40, 8);
    const returned = removeMomentumDrift(state);
    // Mutates in place and hands the same object back.
    expect(returned).toBe(state);
    expect(mdMomentumMagnitude(state)).toBeCloseTo(0, 8);
    // Relative motion untouched: the drift was 20, so ±10 remains.
    expect(vel(state, 0)[0]).toBeCloseTo(-10, 10);
    expect(vel(state, 1)[0]).toBeCloseTo(10, 10);
  });

  it('is optional per step, and off by default for a reason', () => {
    // Velocity Verlet conserves momentum to rounding, so the drift cannot grow.
    // Removing it every step would mask an integrator that had started leaking it.
    const state = argonCluster();
    for (let i = 0; i < state.count; i++) state.velocities[i * 3] += 25;
    const keep = new MDSolver({ cutoff: 2.5 * SIG, maxTravel: 1e9 });
    keep.step(cloneMDState(state), 0.001);

    const drop = new MDSolver({ cutoff: 2.5 * SIG, maxTravel: 1e9, removeDrift: true });
    const scrubbed = cloneMDState(state);
    drop.step(scrubbed, 0.001);
    expect(mdMomentumMagnitude(scrubbed)).toBeCloseTo(0, 8);

    const kept = cloneMDState(state);
    new MDSolver({ cutoff: 2.5 * SIG, maxTravel: 1e9 }).step(kept, 0.001);
    expect(mdMomentumMagnitude(kept)).toBeGreaterThan(1000);
  });
});
