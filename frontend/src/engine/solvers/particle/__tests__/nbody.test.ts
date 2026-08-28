/**
 * N-body gravitation.
 *
 * The assertions are analytic wherever an analytic answer exists — √(GM/r) for a
 * circular speed, 2π√(a³/GM) for its period, μ√(GMa) for its angular momentum —
 * and structural where it does not. Two of them are worth calling out because
 * they test claims the module's doc comments make and that are easy to get
 * silently wrong:
 *
 *  - the softened potential is checked against the softened *force* by numerical
 *    differentiation, so `potentialEnergy` cannot drift out of agreement with
 *    `accelerationsInto` and turn the energy diagnostic into a liar
 *  - the typed-array KDK stepper is checked step-for-step against the already
 *    verified `velocityVerletStep`, so re-expressing the recurrence on
 *    `Float64Array` stays pinned to the implementation the integrator suite tests
 *
 * The symplectic-versus-accurate comparison is the one that matters for the
 * engine: leapfrog's energy error is compared over 20 orbits and 200, and the
 * ratio — not the magnitude — is what distinguishes a bounded band from a drift.
 */

import { describe, it, expect } from 'vitest';
import {
  NBodySolver,
  DEFAULT_G,
  makeParticleState,
  cloneParticleState,
  snapshotPositions,
  accelerations,
  accelerationsInto,
  kineticEnergy,
  potentialEnergy,
  totalEnergy,
  totalMomentum,
  angularMomentum,
  totalMass,
  centerOfMass,
  centerOfMassVelocity,
  removeMomentumDrift,
  recenterOnCenterOfMass,
  circularOrbitSpeed,
  keplerPeriod,
  twoBodyCircular,
  type ParticleState,
  type NBodyIntegrator,
} from '../nbody';
import { initVerlet, velocityVerletStep } from '../../integrators/verlet';

/** Separation between two bodies. */
function separation(state: ParticleState, i = 0, j = 1): number {
  const dx = state.positions[j * 3] - state.positions[i * 3];
  const dy = state.positions[j * 3 + 1] - state.positions[i * 3 + 1];
  const dz = state.positions[j * 3 + 2] - state.positions[i * 3 + 2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function norm(v: readonly number[]): number {
  return Math.hypot(v[0], v[1], v[2]);
}

/** A deliberately asymmetric three-body configuration, for the symmetry-free tests. */
function threeBody(): ParticleState {
  return makeParticleState([
    { mass: 2, position: [0, 0, 0], velocity: [0.1, -0.2, 0.05] },
    { mass: 3, position: [1.5, 0.4, -0.3], velocity: [-0.2, 0.3, 0] },
    { mass: 0.5, position: [-0.7, 1.1, 0.9], velocity: [0.05, 0, -0.1] },
  ]);
}

describe('nbody — force kernel', () => {
  it('reproduces Gm/d² for a pair, directed along the separation', () => {
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [2, 0, 0] },
    ]);
    const a = accelerations(s, 1, 0);
    // |a| = G·m_other/d² = 1/4, each pulled toward the other.
    expect(a[0]).toBeCloseTo(0.25, 12);
    expect(a[3]).toBeCloseTo(-0.25, 12);
    for (const k of [1, 2, 4, 5]) expect(a[k]).toBe(0);
  });

  it('scales the pull by the attracting mass, not the attracted one', () => {
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 7, position: [1, 0, 0] },
    ]);
    const a = accelerations(s, 1, 0);
    // The light body accelerates 7× harder: a_i depends on m_j.
    expect(a[0]).toBeCloseTo(7, 12);
    expect(a[3]).toBeCloseTo(-1, 12);
  });

  it("obeys Newton's third law: Σ mᵢaᵢ = 0", () => {
    const s = threeBody();
    const a = accelerations(s, 1, 0);
    let px = 0;
    let py = 0;
    let pz = 0;
    for (let i = 0; i < s.count; i++) {
      px += s.masses[i] * a[i * 3];
      py += s.masses[i] * a[i * 3 + 1];
      pz += s.masses[i] * a[i * 3 + 2];
    }
    // Applied at the pair rather than recovered from a double loop, so this is
    // exact up to summation rounding.
    expect(norm([px, py, pz])).toBeLessThan(1e-15);
  });

  it('applies Plummer softening at the scale of ε', () => {
    const eps = 0.5;
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [eps, 0, 0] },
    ]);
    const a = accelerations(s, 1, eps);
    // a = G·m·d/(d² + ε²)^{3/2}, so at d = ε it is G·m/(2^{3/2}·ε²).
    expect(a[0]).toBeCloseTo(1 / (2 ** 1.5 * eps * eps), 12);
  });

  it('softening weakens the force and never strengthens it', () => {
    const s = threeBody();
    const bare = accelerations(s, 1, 0);
    const soft = accelerations(s, 1, 0.5);
    for (let i = 0; i < s.count; i++) {
      const b = norm([bare[i * 3], bare[i * 3 + 1], bare[i * 3 + 2]]);
      const f = norm([soft[i * 3], soft[i * 3 + 1], soft[i * 3 + 2]]);
      expect(f).toBeLessThan(b);
    }
  });

  it('returns finite zeros for coincident unsoftened particles instead of NaN', () => {
    // Infinity × 0 in the pair term would poison every particle on the next step.
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [3, 0, 0] },
    ]);
    const a = accelerations(s, 1, 0);
    expect(Array.from(a).every(Number.isFinite)).toBe(true);
    // The coincident pair contributes nothing, but the distant body still pulls:
    // both coincident bodies feel +G·1/9 toward it.
    expect(a[0]).toBeCloseTo(1 / 9, 12);
    expect(a[3]).toBeCloseTo(1 / 9, 12);
    expect(a[6]).toBeCloseTo(-2 / 9, 12);
  });

  it('gives a lone particle and an empty system zero acceleration', () => {
    expect(Array.from(accelerations(makeParticleState([{ mass: 5, position: [1, 2, 3] }]), 1, 0)))
      .toEqual([0, 0, 0]);
    expect(accelerations(makeParticleState([]), 1, 0)).toHaveLength(0);
  });

  it('fully overwrites its output buffer', () => {
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [2, 0, 0] },
    ]);
    const out = [9, 9, 9, 9, 9, 9];
    accelerationsInto(s.positions, s.masses, s.count, 1, 0, out);
    expect(out[1]).toBe(0);
    expect(out[0]).toBeCloseTo(0.25, 12);
  });

  it('reads plain arrays as happily as typed arrays', () => {
    const positions = [0, 0, 0, 2, 0, 0];
    const masses = [1, 1];
    const out = new Float64Array(6);
    accelerationsInto(positions, masses, 2, 1, 0, out);
    // This is the contract the RK4 stages rely on to avoid copying.
    expect(out[0]).toBeCloseTo(0.25, 12);
    expect(out[3]).toBeCloseTo(-0.25, 12);
  });
});

describe('nbody — conserved quantities', () => {
  it('sums kinetic energy over the bodies', () => {
    const s = makeParticleState([
      { mass: 2, position: [0, 0, 0], velocity: [3, 4, 0] }, // ½·2·25 = 25
      { mass: 1, position: [1, 0, 0], velocity: [0, 0, 2] }, // ½·1·4  =  2
    ]);
    expect(kineticEnergy(s)).toBeCloseTo(27, 12);
  });

  it('sums pairwise potential energy', () => {
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [2, 0, 0] },
    ]);
    expect(potentialEnergy(s, 1, 0)).toBeCloseTo(-0.5, 12);
    expect(totalEnergy(s, 1, 0)).toBeCloseTo(-0.5, 12);
  });

  it('softens the potential consistently with the force', () => {
    // The claim under test: −Gm₁m₂/√(d²+ε²) is the potential whose gradient is
    // the softened acceleration. Checked by central differences, because pairing a
    // softened force with a bare potential is a silent, plausible-looking bug that
    // would corrupt every energy-drift reading in the engine.
    const G = 1;
    const eps = 0.3;
    const base = threeBody();
    const a = accelerations(base, G, eps);
    const h = 1e-6;

    for (let i = 0; i < base.count; i++) {
      for (let k = 0; k < 3; k++) {
        const probe = cloneParticleState(base);
        const original = base.positions[i * 3 + k];

        probe.positions[i * 3 + k] = original + h;
        const up = potentialEnergy(probe, G, eps);
        probe.positions[i * 3 + k] = original - h;
        const down = potentialEnergy(probe, G, eps);

        // F = −∇U, and a = F/m.
        const numerical = -(up - down) / (2 * h) / base.masses[i];
        const analytic = a[i * 3 + k];
        expect(Math.abs(numerical - analytic)).toBeLessThan(1e-7 * Math.max(1, Math.abs(analytic)));
      }
    }
  });

  it('reports zero net momentum and a still centre of mass for a binary', () => {
    const s = twoBodyCircular(1000, 1, 10, 1);
    expect(norm(totalMomentum(s))).toBeLessThan(1e-12);
    expect(norm(centerOfMass(s))).toBeLessThan(1e-12);
    expect(norm(centerOfMassVelocity(s))).toBeLessThan(1e-15);
  });

  it("matches the two-body angular momentum μ√(GMa)", () => {
    const G = 1;
    const m1 = 1000;
    const m2 = 1;
    const d = 10;
    const s = twoBodyCircular(m1, m2, d, G);
    const mu = (m1 * m2) / (m1 + m2);
    expect(norm(angularMomentum(s))).toBeCloseTo(mu * Math.sqrt(G * (m1 + m2) * d), 9);
  });

  it('sums total mass and locates the centre of mass', () => {
    const s = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 3, position: [4, 0, 0] },
    ]);
    expect(totalMass(s)).toBe(4);
    expect(centerOfMass(s)[0]).toBeCloseTo(3, 12);
  });

  it('returns the origin rather than NaN for a massless system', () => {
    const s = makeParticleState([{ mass: 0, position: [5, 5, 5], velocity: [1, 1, 1] }]);
    expect(centerOfMass(s)).toEqual([0, 0, 0]);
    expect(centerOfMassVelocity(s)).toEqual([0, 0, 0]);
  });

  it('removes momentum drift without touching relative velocities', () => {
    const s = threeBody();
    const relBefore = s.velocities[3] - s.velocities[0];
    removeMomentumDrift(s);
    expect(norm(totalMomentum(s))).toBeLessThan(1e-15);
    // A change of inertial frame alters no relative motion.
    expect(s.velocities[3] - s.velocities[0]).toBeCloseTo(relBefore, 12);
  });

  it('recentres on the centre of mass without touching relative positions', () => {
    const s = threeBody();
    const relBefore = s.positions[3] - s.positions[0];
    recenterOnCenterOfMass(s);
    expect(norm(centerOfMass(s))).toBeLessThan(1e-15);
    expect(s.positions[3] - s.positions[0]).toBeCloseTo(relBefore, 12);
  });
});

describe('nbody — analytic set-up helpers', () => {
  it('gives the circular speed √(GM/r)', () => {
    expect(circularOrbitSpeed(1000, 10, 1)).toBeCloseTo(10, 12);
    expect(circularOrbitSpeed(4, 1, 1)).toBeCloseTo(2, 12);
  });

  it("gives Kepler's third law, T ∝ a^{3/2}", () => {
    const T1 = keplerPeriod(1, 1, 1);
    const T4 = keplerPeriod(1, 4, 1);
    expect(T1).toBeCloseTo(2 * Math.PI, 12);
    expect(T4 / T1).toBeCloseTo(8, 10);
  });

  it('builds a binary whose separation and period are the ones requested', () => {
    const s = twoBodyCircular(1000, 1, 10, 1);
    expect(separation(s)).toBeCloseTo(10, 12);
    // Both bodies orbit: the heavier sits nearer the barycentre by the mass ratio.
    expect(Math.abs(s.positions[0])).toBeCloseTo(10 / 1001, 12);
    expect(Math.abs(s.positions[3])).toBeCloseTo((10 * 1000) / 1001, 12);
  });

  it('defaults missing position and velocity components to zero', () => {
    const s = makeParticleState([{ mass: 1, position: [7, 8] }]);
    expect(Array.from(s.positions)).toEqual([7, 8, 0]);
    expect(Array.from(s.velocities)).toEqual([0, 0, 0]);
  });
});

describe('nbody — orbital integration', () => {
  const G = 1;
  const M1 = 1000;
  const M2 = 1;
  const D = 10;
  const PERIOD = keplerPeriod(M1 + M2, D, G);

  /** Position error after one full period, i.e. the closure error of the orbit. */
  function closureError(integrator: NBodyIntegrator, stepsPerOrbit: number): number {
    const state = twoBodyCircular(M1, M2, D, G);
    const start = snapshotPositions(state);
    new NBodySolver({ G, integrator }).integrate(state, PERIOD / stepsPerOrbit, stepsPerOrbit);
    const end = snapshotPositions(state);
    let worst = 0;
    for (let i = 0; i < start.length; i++) {
      worst = Math.max(worst, Math.hypot(end[i][0] - start[i][0], end[i][1] - start[i][1], end[i][2] - start[i][2]));
    }
    return worst;
  }

  /**
   * The exact solution. A mutually circular binary is uniform circular motion
   * about the barycentre, so there is a closed form to compare against at *any*
   * time — much sharper than only asking whether the orbit closes.
   */
  const OMEGA = (2 * Math.PI) / PERIOD;
  const R1 = (D * M2) / (M1 + M2);
  const R2 = (D * M1) / (M1 + M2);

  function exactPositions(t: number): number[] {
    const c = Math.cos(OMEGA * t);
    const s = Math.sin(OMEGA * t);
    // Body 1 starts at (−R1, 0) moving toward −y; body 2 at (+R2, 0) toward +y.
    return [-R1 * c, -R1 * s, 0, R2 * c, R2 * s, 0];
  }

  /** Worst per-coordinate error against the exact solution after `fraction` of an orbit. */
  function errorAgainstExact(
    integrator: NBodyIntegrator,
    stepsPerOrbit: number,
    fraction: number,
  ): number {
    const state = twoBodyCircular(M1, M2, D, G);
    const dt = PERIOD / stepsPerOrbit;
    const steps = Math.round(stepsPerOrbit * fraction);
    new NBodySolver({ G, integrator }).integrate(state, dt, steps);
    const exact = exactPositions(dt * steps);
    let worst = 0;
    for (let i = 0; i < 6; i++) worst = Math.max(worst, Math.abs(state.positions[i] - exact[i]));
    return worst;
  }

  /**
   * Relative energy error sampled at *every* step, bucketed per orbit.
   *
   * Sampling once per orbit is a trap: the numerical period is not exactly
   * `PERIOD`, so a fixed-phase sample precesses slowly against the intra-orbit
   * oscillation and the first few orbits can see only part of its range. That
   * reads as growth where there is none. Sampling every step sees the whole band
   * immediately.
   */
  function energyProfile(
    integrator: NBodyIntegrator,
    orbits: number,
    stepsPerOrbit: number,
  ): { lo: number; hi: number; mean: number }[] {
    const state = twoBodyCircular(M1, M2, D, G);
    const solver = new NBodySolver({ G, integrator });
    const dt = PERIOD / stepsPerOrbit;
    const e0 = solver.energy(state);
    const scale = Math.abs(e0);
    const out: { lo: number; hi: number; mean: number }[] = [];

    for (let o = 0; o < orbits; o++) {
      let lo = Infinity;
      let hi = -Infinity;
      let sum = 0;
      for (let s = 0; s < stepsPerOrbit; s++) {
        solver.step(state, dt);
        const rel = (solver.energy(state) - e0) / scale;
        if (rel < lo) lo = rel;
        if (rel > hi) hi = rel;
        sum += rel;
      }
      out.push({ lo, hi, mean: sum / stepsPerOrbit });
    }
    return out;
  }

  /** Width of the energy oscillation over a window of orbits. */
  function band(profile: { lo: number; hi: number }[], from: number, to: number): number {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = from; i < to; i++) {
      if (profile[i].lo < lo) lo = profile[i].lo;
      if (profile[i].hi > hi) hi = profile[i].hi;
    }
    return hi - lo;
  }

  /** Where the oscillation is *centred* over a window — this is what drifts. */
  function meanOffset(profile: { mean: number }[], from: number, to: number): number {
    let sum = 0;
    for (let i = from; i < to; i++) sum += profile[i].mean;
    return sum / (to - from);
  }

  it('keeps a circular orbit circular', () => {
    const steps = 2000;
    const state = twoBodyCircular(M1, M2, D, G);
    const solver = new NBodySolver({ G, integrator: 'leapfrog' });
    const dt = PERIOD / steps;
    let lo = Infinity;
    let hi = 0;
    for (let i = 0; i < steps; i++) {
      solver.step(state, dt);
      const d = separation(state);
      lo = Math.min(lo, d);
      hi = Math.max(hi, d);
    }
    // A circular orbit has constant separation, so all of this breathing is the
    // integrator's. At second order the amplitude is ≈ D(ωΔt)²/4; bound it by the
    // full D(ωΔt)² so the test pins the order rather than a magic number.
    const omegaDt = OMEGA * dt;
    expect(hi - lo).toBeLessThan(D * omegaDt * omegaDt);
    expect(lo).toBeCloseTo(D, 4);
  });

  it('returns to its starting point after one Kepler period', () => {
    // Confirms the solver and the analytic period formula agree.
    expect(closureError('leapfrog', 4000)).toBeLessThan(1e-4);
  });

  it('closes the orbit at two different radii, as T ∝ a^{3/2} requires', () => {
    for (const d of [4, 25]) {
      const period = keplerPeriod(M1 + M2, d, G);
      const state = twoBodyCircular(M1, M2, d, G);
      const start = snapshotPositions(state);
      new NBodySolver({ G, integrator: 'leapfrog' }).integrate(state, period / 4000, 4000);
      const end = snapshotPositions(state);
      // Relative to the orbit size, so both radii face the same bar.
      expect(Math.hypot(end[1][0] - start[1][0], end[1][1] - start[1][1]) / d).toBeLessThan(1e-5);
    }
  });

  it('converges at the advertised order for each integrator', () => {
    // Measured a quarter of an orbit in, against the exact solution. The fraction
    // matters: see the whole-period test below.
    const ratio = (integrator: NBodyIntegrator, steps: number): number =>
      errorAgainstExact(integrator, steps, 0.25) / errorAgainstExact(integrator, steps * 2, 0.25);

    // Semi-implicit Euler — first order.
    expect(ratio('euler', 2000)).toBeGreaterThan(1.8);
    expect(ratio('euler', 2000)).toBeLessThan(2.2);

    // Both Verlet forms — second order.
    for (const integrator of ['leapfrog', 'verlet'] as const) {
      expect(ratio(integrator, 400)).toBeGreaterThan(3.7);
      expect(ratio(integrator, 400)).toBeLessThan(4.3);
    }

    // RK4 — fourth order.
    expect(ratio('rk4', 100)).toBeGreaterThan(14);
    expect(ratio('rk4', 100)).toBeLessThan(20);
  });

  it('measures Euler at second order over a whole period, and first order inside one', () => {
    // Not a contradiction, and worth pinning because it will otherwise look like a
    // bug in whichever test is read second. Semi-implicit Euler is symplectic, and
    // the leading term of its error is a *periodic* distortion of the orbit rather
    // than an accumulating one. Compare the state at t = T against t = 0 and that
    // periodic term is at the same phase in both, so it cancels and only the
    // second-order secular part survives. Compare a quarter period in and it does
    // not cancel.
    const whole = errorAgainstExact('euler', 2000, 1) / errorAgainstExact('euler', 4000, 1);
    const quarter = errorAgainstExact('euler', 2000, 0.25) / errorAgainstExact('euler', 4000, 0.25);
    expect(whole).toBeGreaterThan(3.7);
    expect(quarter).toBeLessThan(2.2);
  });

  it("bounds a symplectic integrator's energy error while rk4's drifts", () => {
    // The reason a second-order symplectic scheme is the default over a
    // fourth-order accurate one. The distinguishing measurement is not the size of
    // the energy error but the position of its *centre*: a symplectic method
    // oscillates around a fixed offset forever, rk4 walks away from it. Note that
    // rk4's oscillation width barely changes either — a band-only test would call
    // rk4 well behaved.
    const late = 180;
    const orbits = 200;

    for (const integrator of ['leapfrog', 'verlet', 'euler'] as const) {
      const p = energyProfile(integrator, orbits, 50);
      const bandEarly = band(p, 0, 20);
      const bandLate = band(p, late, orbits);
      const centreEarly = meanOffset(p, 0, 20);
      const centreLate = meanOffset(p, late, orbits);

      expect(bandLate / bandEarly).toBeLessThan(1.05);
      expect(Math.abs(centreLate / centreEarly - 1)).toBeLessThan(0.05);
    }

    const rk = energyProfile('rk4', orbits, 50);
    // Width: essentially unchanged, so this is not a widening oscillation.
    expect(band(rk, late, orbits) / band(rk, 0, 20)).toBeLessThan(1.5);
    // Centre: ten times the elapsed time moves it about ten times as far.
    expect(Math.abs(meanOffset(rk, late, orbits) / meanOffset(rk, 0, 20))).toBeGreaterThan(8);
  });

  it('is exactly time-reversible under leapfrog', () => {
    // Drift–kick–drift run backwards retraces its own steps, which is the
    // observable face of its symplectic structure.
    const state = twoBodyCircular(M1, M2, D, G);
    const start = snapshotPositions(state);
    const solver = new NBodySolver({ G, integrator: 'leapfrog' });
    const dt = PERIOD / 500;

    solver.integrate(state, dt, 500);
    expect(separation(state)).toBeGreaterThan(0); // it really did move
    solver.integrate(state, -dt, 500);

    const end = snapshotPositions(state);
    for (let i = 0; i < start.length; i++) {
      expect(Math.hypot(end[i][0] - start[i][0], end[i][1] - start[i][1])).toBeLessThan(1e-9);
    }
  });

  it('distinguishes a bound orbit from an escape by the sign of the energy', () => {
    // Scaling a circular orbit's velocities by k scales K by k², and a circular
    // orbit has E = −K, so k > √2 unbinds it. No integration needed to know the
    // sign; the integration confirms the trajectory agrees with it.
    const bound = twoBodyCircular(M1, M2, D, G);
    const free = twoBodyCircular(M1, M2, D, G);
    for (let i = 0; i < free.velocities.length; i++) free.velocities[i] *= 1.5;

    const solver = new NBodySolver({ G, integrator: 'leapfrog' });
    expect(solver.energy(bound)).toBeLessThan(0);
    expect(solver.energy(free)).toBeGreaterThan(0);

    solver.integrate(bound, PERIOD / 1000, 8000);
    solver.integrate(free, PERIOD / 1000, 8000);

    expect(separation(bound)).toBeLessThan(2 * D); // still in orbit
    expect(separation(free)).toBeGreaterThan(10 * D); // gone
  });

  it('keeps an equal-mass binary antisymmetric through the barycentre', () => {
    const s = twoBodyCircular(5, 5, 4, G);
    const solver = new NBodySolver({ G, integrator: 'leapfrog' });
    solver.integrate(s, 0.001, 5000);
    // Equal masses with antisymmetric initial conditions stay antisymmetric; any
    // asymmetry would mean the pair loop is treating i and j differently.
    for (let k = 0; k < 3; k++) {
      expect(Math.abs(s.positions[k] + s.positions[3 + k])).toBeLessThan(1e-12);
      expect(Math.abs(s.velocities[k] + s.velocities[3 + k])).toBeLessThan(1e-12);
    }
  });

  it('conserves momentum and angular momentum over a long run', () => {
    const s = threeBody();
    removeMomentumDrift(s);
    const solver = new NBodySolver({ G: 1, integrator: 'leapfrog', softening: 0.2 });
    const l0 = norm(angularMomentum(s));
    solver.integrate(s, 1e-3, 20000);
    expect(norm(totalMomentum(s))).toBeLessThan(1e-12);
    // Angular momentum is conserved by the central-force structure, not by the
    // integrator's order, so this is tight even at second order.
    expect(Math.abs(norm(angularMomentum(s)) - l0) / l0).toBeLessThan(1e-10);
  });
});

describe('nbody — agreement with the verified integrator', () => {
  it('matches velocityVerletStep step for step', () => {
    const G = 1;
    const reference = twoBodyCircular(1000, 1, 10, G);
    const masses = reference.masses;
    const count = reference.count;

    const accel = (positions: number[]): number[] => {
      const out = new Array<number>(positions.length).fill(0);
      accelerationsInto(positions, masses, count, G, 0, out);
      return out;
    };

    let verlet = initVerlet(Array.from(reference.positions), Array.from(reference.velocities), 0, accel);
    const mine = cloneParticleState(reference);
    const solver = new NBodySolver({ G, integrator: 'verlet' });
    const dt = 1e-3;

    for (let i = 0; i < 500; i++) {
      verlet = velocityVerletStep(verlet, dt, accel);
      solver.step(mine, dt);
    }

    // Same recurrence, same order of operations, different container — so this is
    // rounding-level agreement, not merely "close enough".
    for (let i = 0; i < count * 3; i++) {
      expect(Math.abs(mine.positions[i] - verlet.positions[i])).toBeLessThan(1e-12);
      expect(Math.abs(mine.velocities[i] - verlet.velocities[i])).toBeLessThan(1e-12);
    }
  });

  it('gives the same trajectory whether or not the verlet cache is used', () => {
    const G = 1;
    const cached = twoBodyCircular(1000, 1, 10, G);
    const fresh = cloneParticleState(cached);
    const solver = new NBodySolver({ G, integrator: 'verlet' });
    const dt = 1e-3;

    for (let i = 0; i < 300; i++) {
      solver.step(cached, dt);
      solver.step(fresh, dt);
      solver.invalidate(); // force a recompute of the opening kick next step
    }
    for (let i = 0; i < cached.count * 3; i++) {
      expect(Math.abs(cached.positions[i] - fresh.positions[i])).toBeLessThan(1e-12);
    }
  });

  it('does not kick one system with another cached system forces', () => {
    const G = 1;
    const dt = 1e-3;
    const shared = new NBodySolver({ G, integrator: 'verlet' });
    const a = twoBodyCircular(1000, 1, 10, G);
    const b = twoBodyCircular(500, 2, 6, G);

    const dedicatedA = twoBodyCircular(1000, 1, 10, G);
    const dedicatedB = twoBodyCircular(500, 2, 6, G);
    const solverA = new NBodySolver({ G, integrator: 'verlet' });
    const solverB = new NBodySolver({ G, integrator: 'verlet' });

    for (let i = 0; i < 200; i++) {
      shared.step(a, dt);
      shared.step(b, dt);
      solverA.step(dedicatedA, dt);
      solverB.step(dedicatedB, dt);
    }

    for (let i = 0; i < 6; i++) {
      expect(Math.abs(a.positions[i] - dedicatedA.positions[i])).toBeLessThan(1e-14);
      expect(Math.abs(b.positions[i] - dedicatedB.positions[i])).toBeLessThan(1e-14);
    }
  });
});

describe('nbody — solver plumbing', () => {
  const s = () => twoBodyCircular(100, 1, 5, 1);

  it('mutates in place and returns the same object', () => {
    const state = s();
    const returned = new NBodySolver({ G: 1 }).step(state, 1e-3);
    expect(returned).toBe(state);
  });

  it('treats dt = 0 and an empty system as no-ops', () => {
    const state = s();
    const before = Array.from(state.positions);
    new NBodySolver({ G: 1 }).step(state, 0);
    expect(Array.from(state.positions)).toEqual(before);

    const empty = makeParticleState([]);
    expect(() => new NBodySolver({ G: 1 }).step(empty, 0.1)).not.toThrow();
  });

  it('refuses a non-finite dt rather than poisoning the system', () => {
    expect(() => new NBodySolver({ G: 1 }).step(s(), NaN)).toThrow('dt must be finite');
    expect(() => new NBodySolver({ G: 1 }).step(s(), Infinity)).toThrow('dt must be finite');
  });

  it('rejects a malformed state with a message that names the problem', () => {
    const solver = new NBodySolver({ G: 1 });
    const short: ParticleState = {
      positions: new Float64Array(3),
      velocities: new Float64Array(6),
      masses: new Float64Array(2),
      count: 2,
    };
    expect(() => solver.step(short, 0.1)).toThrow('positions holds 3 slots, need 6');

    const fractional: ParticleState = { ...s(), count: 1.5 };
    expect(() => solver.step(fractional, 0.1)).toThrow('non-negative integer');
  });

  it('integrate matches repeated step', () => {
    const viaIntegrate = s();
    const viaStep = s();
    new NBodySolver({ G: 1 }).integrate(viaIntegrate, 1e-3, 50);
    const solver = new NBodySolver({ G: 1 });
    for (let i = 0; i < 50; i++) solver.step(viaStep, 1e-3);
    expect(Array.from(viaIntegrate.positions)).toEqual(Array.from(viaStep.positions));
  });

  it('defaults to SI gravity and to leapfrog', () => {
    const solver = new NBodySolver();
    expect(solver.G).toBe(DEFAULT_G);
    expect(solver.integrator).toBe('leapfrog');
    expect(solver.softening).toBe(0);
  });

  it('clones and snapshots without aliasing', () => {
    const original = s();
    const copy = cloneParticleState(original);
    const trail = snapshotPositions(original);
    original.positions[0] = 999;
    expect(copy.positions[0]).not.toBe(999);
    expect(trail[0][0]).not.toBe(999);
  });

  it('hands the state straight to the renderer', () => {
    const state = s();
    expect(new NBodySolver({ G: 1 }).getRenderableState(state)).toBe(state);
  });

  it('reports energy through its own G and softening', () => {
    const state = makeParticleState([
      { mass: 1, position: [0, 0, 0] },
      { mass: 1, position: [2, 0, 0] },
    ]);
    const solver = new NBodySolver({ G: 1, softening: 0 });
    expect(solver.potential(state)).toBeCloseTo(-0.5, 12);
    expect(solver.energy(state)).toBeCloseTo(-0.5, 12);
    // Softening raises the potential toward zero at fixed separation.
    expect(new NBodySolver({ G: 1, softening: 1 }).potential(state)).toBeGreaterThan(-0.5);
  });
});
