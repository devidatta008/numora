/**
 * Hard-sphere collision correctness.
 *
 * Four strategies, chosen so that a failure points at the solver rather than at a
 * golden number that drifted:
 *
 * 1. **The 1D closed form is the oracle for the solver.** `collisionFinalSpeeds1D`
 *    is derived independently of the impulse machinery, so a head-on run checked
 *    against it tests the impulse, not itself. It is also exact for a discrete
 *    integrator: between contacts nothing changes a velocity, so the impulse sees
 *    exactly the analytic approach speed no matter how deep the overlap got.
 *    Those tests therefore assert to 12 digits, not to a tolerance.
 *
 * 2. **Angular momentum is the one instrument that can catch a wrong contact
 *    point.** A frictionless normal impulse acts along the line of centres and has
 *    no moment about either centre, so it conserves L whatever the code does — the
 *    test proves nothing. A *tangential* impulse has a one-radius moment arm, so
 *    if it changes velocities without changing spins by exactly the right amount,
 *    L walks. The stick tests below fix every number analytically (jt = 1/6,
 *    ω = −1/3, loss = 1/12) and then check L, so a sign error in either the torque
 *    or the moment arm shows up as a specific wrong number rather than as a vague
 *    drift. Conservation is only exact at zero overlap — the leak is `jt × overlap`
 *    — so those scenes are set up with a 1e-12 overlap and that bound is asserted
 *    directly, which is a stronger statement than a loose tolerance.
 *
 * 3. **The broad phase is checked against brute force, not against itself.**
 *    `overlappingPairs` is O(N²) and obviously right; the hash grid must be a
 *    superset of it. Missing a real contact is the failure that matters, and it is
 *    invisible in a picture — two discs simply pass through each other once.
 *
 * 4. **Thermodynamics is checked where it is exact.** A single disc bouncing
 *    between two walls has an exact impulse rate of `2mv²/(L−2r)`, so the
 *    pressure plumbing is verified deterministically before the statistical
 *    many-disc case is asked for anything.
 */

import { describe, it, expect } from 'vitest';
import { kineticEnergy } from '../nbody';
import {
  BOLTZMANN,
  DISC_INERTIA_FACTOR,
  HOOP_INERTIA_FACTOR,
  SPHERE_INERTIA_FACTOR,
  CollisionSolver,
  broadPhaseCellSize,
  broadPhasePairs,
  cloneCollisionState,
  collisionAngularMomentum,
  collisionFinalSpeeds1D,
  collisionKineticEnergy,
  collisionLinearMomentum,
  collisionMomentOfInertia,
  collisionRotationalEnergy,
  collisionStateIsFinite,
  collisionStateIsPlanar,
  idealGasPressure2D,
  latticeGas,
  makeCollisionState,
  meanFreePath2D,
  overlappingPairs,
  packingFraction,
  pairApproachSpeed,
  pairDistance,
  pairEnergyLoss,
  pairOverlap,
  pressureFromWallImpulse,
  resolvePair,
  resolveWalls,
  restitutionFromSpeeds,
  separatePair,
  simulateCollisions,
  temperatureFromKineticEnergy,
  type CollisionBox,
  type CollisionState,
  type DiscSpec,
} from '../collisions';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Read particle `i`'s planar position out of the interleaved buffer. */
function pos(state: CollisionState, i: number): [number, number] {
  return [state.positions[i * 3], state.positions[i * 3 + 1]];
}

function vel(state: CollisionState, i: number): [number, number] {
  return [state.velocities[i * 3], state.velocities[i * 3 + 1]];
}

/**
 * Two unit discs almost exactly touching along `+x`, with the given velocities.
 *
 * The overlap is 1e-12 rather than zero because `resolvePair` requires a genuine
 * interpenetration — a pair that is exactly touching is not yet in contact. Small
 * overlap matters for the angular-momentum tests: the L leak is `jt × overlap`,
 * so a 1e-12 gap buys a ~1e-13 bound and makes conservation assertable.
 */
const TOUCH_OVERLAP = 1e-12;

function touchingPair(
  vi: readonly [number, number],
  vj: readonly [number, number],
  spins: readonly [number, number] = [0, 0],
): CollisionState {
  return makeCollisionState([
    { mass: 1, radius: 1, position: [0, 0], velocity: [vi[0], vi[1]], spin: spins[0] },
    {
      mass: 1,
      radius: 1,
      position: [2 - TOUCH_OVERLAP, 0],
      velocity: [vj[0], vj[1]],
      spin: spins[1],
    },
  ]);
}

/** Tangential slip at the contact point of pair (i, j) — zero after a stick. */
function contactSlip(state: CollisionState, i: number, j: number): number {
  const dx = state.positions[j * 3] - state.positions[i * 3];
  const dy = state.positions[j * 3 + 1] - state.positions[i * 3 + 1];
  const d = Math.hypot(dx, dy);
  const tx = -dy / d;
  const ty = dx / d;
  const rvx = state.velocities[j * 3] - state.velocities[i * 3];
  const rvy = state.velocities[j * 3 + 1] - state.velocities[i * 3 + 1];
  return rvx * tx + rvy * ty - state.spins[j] * state.radii[j] - state.spins[i] * state.radii[i];
}

/** A deterministic scatter, dense enough that a real fraction of pairs overlap. */
function scatter(n: number, extent: number, radius: number): CollisionState {
  // Lehmer's minimal-standard LCG: the product stays under 2^53 so every step is
  // exact in double precision, which makes the sequence — and therefore every
  // assertion below — reproducible without depending on the platform's Math.random.
  let s = 20260824;
  const rnd = () => {
    s = (s * 48271) % 2147483647;
    return s / 2147483647;
  };
  const discs: DiscSpec[] = [];
  for (let i = 0; i < n; i++) {
    discs.push({
      mass: 1,
      radius: radius,
      position: [rnd() * extent, rnd() * extent],
      velocity: [rnd() * 2 - 1, rnd() * 2 - 1],
    });
  }
  return makeCollisionState(discs);
}

/** Translate a whole state, so the same geometry can be tested at other coordinates. */
function shifted(state: CollisionState, dx: number, dy: number): CollisionState {
  const out = cloneCollisionState(state);
  for (let i = 0; i < out.count; i++) {
    out.positions[i * 3] += dx;
    out.positions[i * 3 + 1] += dy;
  }
  return out;
}

function pairKey([i, j]: [number, number]): string {
  return `${i}-${j}`;
}

// ---------------------------------------------------------------------------

describe('collision state construction', () => {
  it('lays discs out in the interleaved buffer nbody already understands', () => {
    const state = makeCollisionState([
      { mass: 2, radius: 0.5, position: [1, 2], velocity: [3, 4], spin: 5 },
      { mass: 1, radius: 1.5, position: [-1, -2] },
    ]);
    expect(state.count).toBe(2);
    expect(state.positions.length).toBe(6);
    expect(pos(state, 0)).toEqual([1, 2]);
    expect(vel(state, 0)).toEqual([3, 4]);
    expect(pos(state, 1)).toEqual([-1, -2]);
    expect(vel(state, 1)).toEqual([0, 0]);
    // The z lane exists — the renderer indexes at stride 3 — and stays zero.
    expect(state.positions[2]).toBe(0);
    expect(state.positions[5]).toBe(0);
    expect(state.masses[0]).toBe(2);
    expect(state.radii[1]).toBe(1.5);
    expect(state.spins[0]).toBe(5);
    expect(state.spins[1]).toBe(0);
    // I = ½mr² for a disc: ½·2·0.25 = 0.25.
    expect(state.inertias[0]).toBeCloseTo(0.25, 15);
    expect(state.inertias[1]).toBeCloseTo(0.5 * 1 * 2.25, 15);
  });

  it('honours the inertia factor for other shapes', () => {
    expect(collisionMomentOfInertia(3, 2)).toBeCloseTo(0.5 * 3 * 4, 12);
    expect(collisionMomentOfInertia(3, 2, SPHERE_INERTIA_FACTOR)).toBeCloseTo(0.4 * 3 * 4, 12);
    expect(collisionMomentOfInertia(3, 2, HOOP_INERTIA_FACTOR)).toBeCloseTo(12, 12);
    expect(DISC_INERTIA_FACTOR).toBe(0.5);

    const hoops = makeCollisionState(
      [{ mass: 2, radius: 3, position: [0, 0] }],
      HOOP_INERTIA_FACTOR,
    );
    expect(hoops.inertias[0]).toBeCloseTo(18, 12);
  });

  it('rejects a disc it could not simulate rather than producing a NaN world', () => {
    expect(() => makeCollisionState([{ mass: 0, radius: 1, position: [0, 0] }])).toThrow('mass');
    expect(() => makeCollisionState([{ mass: -1, radius: 1, position: [0, 0] }])).toThrow('mass');
    expect(() => makeCollisionState([{ mass: NaN, radius: 1, position: [0, 0] }])).toThrow('mass');
    expect(() => makeCollisionState([{ mass: 1, radius: 0, position: [0, 0] }])).toThrow('radius');
    expect(() => makeCollisionState([{ mass: 1, radius: -2, position: [0, 0] }])).toThrow('radius');
    // Out-of-plane motion is the dangerous one: it does not error later, the
    // particle simply drifts where the planar contact test cannot see it.
    expect(() => makeCollisionState([{ mass: 1, radius: 1, position: [0, 0, 1] }])).toThrow(
      'out-of-plane',
    );
    expect(() =>
      makeCollisionState([{ mass: 1, radius: 1, position: [0, 0], velocity: [0, 0, 1] }]),
    ).toThrow('out-of-plane');
    // A zero third component is fine — that is still the plane.
    expect(
      makeCollisionState([{ mass: 1, radius: 1, position: [0, 0, 0], velocity: [1, 1, 0] }]).count,
    ).toBe(1);
  });

  it('clones deeply, including the arrays nbody does not know about', () => {
    const a = touchingPair([1, 0], [0, 0], [2, 3]);
    const b = cloneCollisionState(a);
    b.positions[0] = 99;
    b.velocities[1] = 99;
    b.masses[0] = 99;
    b.radii[0] = 99;
    b.spins[0] = 99;
    b.inertias[0] = 99;
    expect(a.positions[0]).toBe(0);
    expect(a.velocities[1]).toBe(0);
    expect(a.masses[0]).toBe(1);
    expect(a.radii[0]).toBe(1);
    expect(a.spins[0]).toBe(2);
    expect(a.inertias[0]).toBeCloseTo(0.5, 15);
    expect(b.count).toBe(2);
  });

  it('reports planarity and finiteness', () => {
    const state = touchingPair([1, 0], [-1, 0]);
    expect(collisionStateIsPlanar(state)).toBe(true);
    expect(collisionStateIsFinite(state)).toBe(true);

    const outOfPlane = cloneCollisionState(state);
    outOfPlane.positions[2] = 1e-9;
    expect(collisionStateIsPlanar(outOfPlane)).toBe(false);

    const drifted = cloneCollisionState(state);
    drifted.velocities[5] = 1;
    expect(collisionStateIsPlanar(drifted)).toBe(false);

    const broken = cloneCollisionState(state);
    broken.velocities[0] = NaN;
    expect(collisionStateIsFinite(broken)).toBe(false);
    const spun = cloneCollisionState(state);
    spun.spins[1] = Infinity;
    expect(collisionStateIsFinite(spun)).toBe(false);
  });
});

describe('conserved quantities', () => {
  it('reduces to the verified nbody energy when nothing spins', () => {
    const state = touchingPair([3, 4], [-1, 2]);
    // ½·1·25 + ½·1·5 = 15
    expect(collisionKineticEnergy(state)).toBeCloseTo(15, 12);
    expect(collisionKineticEnergy(state)).toBe(kineticEnergy(state));
    expect(collisionRotationalEnergy(state)).toBe(0);
  });

  it('adds the rotational term once a disc spins', () => {
    const state = touchingPair([3, 4], [-1, 2], [2, -4]);
    // I = ½ for both: ½·½·4 + ½·½·16 = 1 + 4 = 5
    expect(collisionRotationalEnergy(state)).toBeCloseTo(5, 12);
    expect(collisionKineticEnergy(state)).toBeCloseTo(20, 12);
    // The translational-only helper must not silently include it, or a scene that
    // reads either function gets a different answer for the same world.
    expect(kineticEnergy(state)).toBeCloseTo(15, 12);
  });

  it('sums linear momentum in the plane', () => {
    const state = makeCollisionState([
      { mass: 2, radius: 1, position: [0, 0], velocity: [3, -1] },
      { mass: 5, radius: 1, position: [5, 0], velocity: [-1, 2] },
    ]);
    const p = collisionLinearMomentum(state);
    expect(p[0]).toBeCloseTo(6 - 5, 12);
    expect(p[1]).toBeCloseTo(-2 + 10, 12);
  });

  it('sums orbital and spin angular momentum, about any origin', () => {
    // m=2, r=1 → I = ½·2·1 = 1. At (3, 0) moving (0, 5) with ω = 4.
    const state = makeCollisionState([
      { mass: 2, radius: 1, position: [3, 0], velocity: [0, 5], spin: 4 },
    ]);
    // Orbital 2·(3·5 − 0) = 30, spin 1·4 = 4.
    expect(collisionAngularMomentum(state)).toBeCloseTo(34, 12);
    // About the particle itself the orbital term vanishes and only spin is left —
    // which is how a test distinguishes the two contributions.
    expect(collisionAngularMomentum(state, 3, 0)).toBeCloseTo(4, 12);
    expect(collisionAngularMomentum(state, 0, 5)).toBeCloseTo(2 * (3 * 5 - -5 * 0) + 4, 12);
  });
});

describe('one-dimensional closed form', () => {
  it('exchanges velocities for equal masses, elastically', () => {
    const [v1, v2] = collisionFinalSpeeds1D(1, 4, 1, 0);
    expect(v1).toBeCloseTo(0, 14);
    expect(v2).toBeCloseTo(4, 14);
    // And symmetrically for a head-on pair.
    const [a, b] = collisionFinalSpeeds1D(2, 3, 2, -3);
    expect(a).toBeCloseTo(-3, 14);
    expect(b).toBeCloseTo(3, 14);
  });

  it('sends both bodies to the centre-of-mass velocity when e = 0', () => {
    const [v1, v2] = collisionFinalSpeeds1D(1, 5, 4, 0, 0);
    const vCom = (1 * 5 + 4 * 0) / 5;
    expect(v1).toBeCloseTo(vCom, 14);
    expect(v2).toBeCloseTo(vCom, 14);
    expect(v1).toBe(v2);
  });

  it('conserves momentum at every restitution and loses the analytic energy', () => {
    for (const e of [0, 0.25, 0.5, 0.9, 1]) {
      const m1 = 1.5;
      const m2 = 4;
      const u1 = 3;
      const u2 = -2;
      const [v1, v2] = collisionFinalSpeeds1D(m1, u1, m2, u2, e);
      expect(m1 * v1 + m2 * v2).toBeCloseTo(m1 * u1 + m2 * u2, 12);

      const before = 0.5 * m1 * u1 * u1 + 0.5 * m2 * u2 * u2;
      const after = 0.5 * m1 * v1 * v1 + 0.5 * m2 * v2 * v2;
      expect(before - after).toBeCloseTo(pairEnergyLoss(m1, m2, u1 - u2, e), 12);
      // Restitution is the definition: the separation speed is e times the approach.
      expect(restitutionFromSpeeds(u1 - u2, v2 - v1)).toBeCloseTo(e, 12);
    }
  });

  it('reproduces the textbook heavy-target limit', () => {
    // A light ball off an effectively immovable wall reverses and the wall barely
    // moves — the limit that makes `resolveWalls` a legitimate special case.
    const [v1, v2] = collisionFinalSpeeds1D(1, 7, 1e12, 0);
    expect(v1).toBeCloseTo(-7, 6);
    expect(Math.abs(v2)).toBeLessThan(1e-10);
  });

  it('refuses inputs with no answer instead of returning NaN', () => {
    expect(() => collisionFinalSpeeds1D(0, 1, 1, 0)).toThrow('positive');
    expect(() => collisionFinalSpeeds1D(1, 1, -1, 0)).toThrow('positive');
    expect(() => restitutionFromSpeeds(0, 1)).toThrow('non-zero');
  });
});

describe('pair geometry', () => {
  it('measures distance, overlap and closure rate with the signs the solver needs', () => {
    const apart = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [1, 0] },
      { mass: 1, radius: 1, position: [3, 4], velocity: [-1, 0] },
    ]);
    expect(pairDistance(apart, 0, 1)).toBeCloseTo(5, 12);
    // Apart by 3, so the overlap is negative — callers test `> 0`.
    expect(pairOverlap(apart, 0, 1)).toBeCloseTo(-3, 12);
    // Closing along the line of centres at 2·cos(θ) with cosθ = 3/5.
    expect(pairApproachSpeed(apart, 0, 1)).toBeCloseTo(2 * 0.6, 12);

    const overlapping = touchingPair([1, 0], [-1, 0]);
    expect(pairOverlap(overlapping, 0, 1)).toBeCloseTo(TOUCH_OVERLAP, 15);
    expect(pairApproachSpeed(overlapping, 0, 1)).toBeCloseTo(2, 12);

    const separating = touchingPair([-1, 0], [1, 0]);
    expect(pairApproachSpeed(separating, 0, 1)).toBeCloseTo(-2, 12);

    const coincident = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [1, 0] },
      { mass: 1, radius: 1, position: [0, 0], velocity: [-1, 0] },
    ]);
    expect(pairApproachSpeed(coincident, 0, 1)).toBe(0);
  });
});

describe('resolvePair — normal impulse', () => {
  it('matches the 1D closed form head-on, for every restitution', () => {
    for (const e of [0, 0.3, 0.75, 1]) {
      const state = makeCollisionState([
        { mass: 1, radius: 0.5, position: [0, 0], velocity: [1, 0] },
        { mass: 3, radius: 0.5, position: [0.9, 0], velocity: [-1, 0] },
      ]);
      expect(resolvePair(state, 0, 1, { restitution: e })).toBe(true);
      const [v1, v2] = collisionFinalSpeeds1D(1, 1, 3, -1, e);
      expect(vel(state, 0)[0]).toBeCloseTo(v1, 12);
      expect(vel(state, 1)[0]).toBeCloseTo(v2, 12);
      // Nothing transverse and nothing rotational: frictionless contact along x.
      expect(vel(state, 0)[1]).toBe(0);
      expect(vel(state, 1)[1]).toBe(0);
      expect(state.spins[0]).toBe(0);
      expect(state.spins[1]).toBe(0);
    }
  });

  it('leaves the tangential velocity alone in a frictionless glancing hit', () => {
    // Contact normal at exactly 45°: i drives along +x into j's lower-left.
    const d = 2 - TOUCH_OVERLAP;
    const state = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [2, 0] },
      { mass: 1, radius: 1, position: [d / Math.SQRT2, d / Math.SQRT2] },
    ]);
    const before = collisionKineticEnergy(state);
    expect(resolvePair(state, 0, 1, { restitution: 1 })).toBe(true);

    // The normal component (2/√2 along n̂) transfers entirely; the tangential
    // component is untouched, so i ends at (1, −1) and j at (1, 1).
    expect(vel(state, 0)[0]).toBeCloseTo(1, 10);
    expect(vel(state, 0)[1]).toBeCloseTo(-1, 10);
    expect(vel(state, 1)[0]).toBeCloseTo(1, 10);
    expect(vel(state, 1)[1]).toBeCloseTo(1, 10);

    expect(collisionKineticEnergy(state)).toBeCloseTo(before, 12);
    const p = collisionLinearMomentum(state);
    expect(p[0]).toBeCloseTo(2, 12);
    expect(p[1]).toBeCloseTo(0, 12);
    // No friction means no torque, so a frictionless contact can never spin a disc.
    expect(state.spins[0]).toBe(0);
    expect(state.spins[1]).toBe(0);
  });

  it('declines a contact that is not there, or is already resolving itself', () => {
    const apart = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [1, 0] },
      { mass: 1, radius: 1, position: [5, 0], velocity: [-1, 0] },
    ]);
    expect(resolvePair(apart, 0, 1)).toBe(false);
    expect(vel(apart, 0)[0]).toBe(1);

    // Exactly touching is not yet interpenetrating — there is no impulse to apply.
    const touching = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [1, 0] },
      { mass: 1, radius: 1, position: [2, 0], velocity: [-1, 0] },
    ]);
    expect(resolvePair(touching, 0, 1)).toBe(false);

    // Overlapping but separating: impulsing again is the sticky-collision bug, and
    // would pump energy in on every step for as long as the overlap survived.
    const separating = touchingPair([-1, 0], [1, 0]);
    const energy = collisionKineticEnergy(separating);
    expect(resolvePair(separating, 0, 1)).toBe(false);
    expect(collisionKineticEnergy(separating)).toBe(energy);

    // Coincident centres have no line of action at all.
    const coincident = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [1, 0] },
      { mass: 1, radius: 1, position: [0, 0], velocity: [-1, 0] },
    ]);
    expect(resolvePair(coincident, 0, 1)).toBe(false);
  });
});

describe('resolvePair — friction, spin and angular momentum', () => {
  it('conserves angular momentum through a sticking tangential impulse', () => {
    // i arrives at 45° into a stationary j; contact normal is exactly +x, so every
    // number below is closed-form: jn = 1, jt = 1/6, ω = −1/3, loss = 1/12.
    const state = touchingPair([1, 1], [0, 0]);
    const pBefore = collisionLinearMomentum(state);
    const lBefore = collisionAngularMomentum(state);
    const eBefore = collisionKineticEnergy(state);

    expect(resolvePair(state, 0, 1, { restitution: 1, stick: true })).toBe(true);

    // invMt = 2 + 1/0.5 + 1/0.5 = 6, and vt = −1, so jt = 1/6.
    expect(vel(state, 0)[0]).toBeCloseTo(0, 12);
    expect(vel(state, 0)[1]).toBeCloseTo(5 / 6, 12);
    expect(vel(state, 1)[0]).toBeCloseTo(1, 12);
    expect(vel(state, 1)[1]).toBeCloseTo(1 / 6, 12);
    expect(state.spins[0]).toBeCloseTo(-1 / 3, 12);
    expect(state.spins[1]).toBeCloseTo(-1 / 3, 12);

    // Linear momentum is exact — the impulses are equal and opposite.
    const pAfter = collisionLinearMomentum(state);
    expect(pAfter[0]).toBeCloseTo(pBefore[0], 13);
    expect(pAfter[1]).toBeCloseTo(pBefore[1], 13);

    // Angular momentum leaks by exactly `jt × overlap`, because the two contact
    // points only coincide at zero interpenetration. With a 1e-12 overlap that is
    // 1.7e-13, so asserting the bound is a far stronger claim than a tolerance:
    // it says the moment arms are right, not merely close.
    const leak = Math.abs(collisionAngularMomentum(state) - lBefore);
    expect(leak).toBeLessThan(2 * (1 / 6) * TOUCH_OVERLAP);

    // Without the spin term the orbital part alone would report +1/3 out of
    // nothing — a 33% violation on a scene whose true L is zero. That is the
    // failure the spin sum exists to prevent.
    let orbital = 0;
    for (let i = 0; i < state.count; i++) {
      orbital +=
        state.masses[i] *
        (state.positions[i * 3] * state.velocities[i * 3 + 1] -
          state.positions[i * 3 + 1] * state.velocities[i * 3]);
    }
    expect(orbital).toBeCloseTo(1 / 3, 10);

    // A stick is a perfectly inelastic tangential collision, so it dissipates
    // ½vt²/invMt = 1/12 even though the normal restitution is 1.
    expect(eBefore - collisionKineticEnergy(state)).toBeCloseTo(1 / 12, 12);
    // And the contact points now move together, which is what "stick" means.
    expect(contactSlip(state, 0, 1)).toBeCloseTo(0, 12);
  });

  it('caps the tangential impulse at μ|jn| and keeps slipping', () => {
    const state = touchingPair([1, 1], [0, 0]);
    // jn = 1, so μ = 0.05 caps jt at 0.05 — well below the 1/6 a stick would use.
    expect(resolvePair(state, 0, 1, { restitution: 1, friction: 0.05 })).toBe(true);
    expect(vel(state, 0)[1]).toBeCloseTo(0.95, 12);
    expect(vel(state, 1)[1]).toBeCloseTo(0.05, 12);
    expect(state.spins[0]).toBeCloseTo(-0.1, 12);
    expect(state.spins[1]).toBeCloseTo(-0.1, 12);
    // Still sliding: −0.9 of relative surface motion remains, reduced from −1.
    expect(contactSlip(state, 0, 1)).toBeCloseTo(-0.7, 12);
  });

  it('behaves like a stick once μ exceeds the ratio the contact needs', () => {
    const capped = touchingPair([1, 1], [0, 0]);
    const stuck = touchingPair([1, 1], [0, 0]);
    // The unclamped jt is 1/6 and jn is 1, so any μ above 1/6 is never reached.
    resolvePair(capped, 0, 1, { restitution: 1, friction: 5 });
    resolvePair(stuck, 0, 1, { restitution: 1, stick: true });
    expect(vel(capped, 0)[1]).toBeCloseTo(vel(stuck, 0)[1], 14);
    expect(capped.spins[0]).toBeCloseTo(stuck.spins[0], 14);
    expect(contactSlip(capped, 0, 1)).toBeCloseTo(0, 12);
  });

  it('does not fabricate spin when there is no tangential motion', () => {
    const state = touchingPair([1, 0], [-1, 0]);
    expect(resolvePair(state, 0, 1, { restitution: 1, stick: true, friction: 1 })).toBe(true);
    expect(state.spins[0]).toBe(0);
    expect(state.spins[1]).toBe(0);
    // Pure head-on: still the closed-form exchange.
    expect(vel(state, 0)[0]).toBeCloseTo(-1, 12);
    expect(vel(state, 1)[0]).toBeCloseTo(1, 12);
  });

  it('converts an incoming spin into translation, conserving angular momentum', () => {
    // Neither disc translates; i spins. Friction must turn that into orbital
    // motion and take it out of the spin column, not create it from nothing.
    const state = touchingPair([0, 0], [0, 0], [6, 0]);
    // With no normal approach speed the pair is not in contact dynamically, so
    // give it a small closing velocity to license the impulse.
    state.velocities[0] = 1e-9;
    const lBefore = collisionAngularMomentum(state);
    const eBefore = collisionKineticEnergy(state);
    expect(resolvePair(state, 0, 1, { restitution: 1, stick: true })).toBe(true);

    expect(state.spins[0]).toBeLessThan(6);
    expect(state.spins[1]).toBeLessThan(0);
    expect(vel(state, 0)[1]).not.toBe(0);
    const leak = Math.abs(collisionAngularMomentum(state) - lBefore);
    expect(leak).toBeLessThan(1e-11);
    // Sticking dissipates, so energy must fall, never rise.
    expect(collisionKineticEnergy(state)).toBeLessThan(eBefore);
    expect(contactSlip(state, 0, 1)).toBeCloseTo(0, 10);
  });
});

describe('separatePair', () => {
  it('removes the overlap by inverse mass and touches no velocity', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0], velocity: [3, -2] },
      { mass: 3, radius: 1, position: [1.5, 0], velocity: [-1, 4] },
    ]);
    const energy = collisionKineticEnergy(state);
    expect(pairOverlap(state, 0, 1)).toBeCloseTo(0.5, 12);

    separatePair(state, 0, 1);
    expect(pairDistance(state, 0, 1)).toBeCloseTo(2, 12);
    expect(pairOverlap(state, 0, 1)).toBeCloseTo(0, 12);
    // The light disc moves three times as far as the heavy one.
    expect(pos(state, 0)[0]).toBeCloseTo(-0.375, 12);
    expect(pos(state, 1)[0]).toBeCloseTo(1.625, 12);
    // Positions only — a projection that also nudged velocities would inject
    // energy on every step of every dense pack.
    expect(vel(state, 0)).toEqual([3, -2]);
    expect(vel(state, 1)).toEqual([-1, 4]);
    expect(collisionKineticEnergy(state)).toBe(energy);
  });

  it('applies a partial correction and leaves the rest for the next step', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0] },
      { mass: 1, radius: 1, position: [1.5, 0] },
    ]);
    separatePair(state, 0, 1, 0.5);
    expect(pairOverlap(state, 0, 1)).toBeCloseTo(0.25, 12);
  });

  it('is a no-op for discs that are apart or coincident', () => {
    const apart = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0] },
      { mass: 1, radius: 1, position: [5, 0] },
    ]);
    separatePair(apart, 0, 1);
    expect(pos(apart, 1)[0]).toBe(5);

    const coincident = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 0] },
      { mass: 1, radius: 1, position: [0, 0] },
    ]);
    separatePair(coincident, 0, 1);
    expect(pos(coincident, 0)).toEqual([0, 0]);
  });
});

describe('resolveWalls', () => {
  const box: CollisionBox = { xMin: 0, xMax: 10, yMin: 0, yMax: 10 };

  it('reverses the normal component and reports the textbook 2mv impulse', () => {
    const state = makeCollisionState([
      { mass: 2, radius: 0.5, position: [0.2, 5], velocity: [-3, 1] },
    ]);
    const impulse = resolveWalls(state, 0, box);
    expect(vel(state, 0)[0]).toBeCloseTo(3, 12);
    // Tangential motion is untouched without friction.
    expect(vel(state, 0)[1]).toBe(1);
    expect(impulse).toBeCloseTo(2 * 2 * 3, 12);
    // The disc is projected back to resting contact, not left interpenetrating.
    expect(pos(state, 0)[0]).toBeCloseTo(0.5, 12);
    expect(state.spins[0]).toBe(0);
  });

  it('scales the rebound and the impulse by restitution', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [9.9, 5], velocity: [4, 0] },
    ]);
    const impulse = resolveWalls(state, 0, box, { restitution: 0.5 });
    expect(vel(state, 0)[0]).toBeCloseTo(-2, 12);
    expect(impulse).toBeCloseTo(1.5 * 1 * 4, 12);
    expect(pos(state, 0)[0]).toBeCloseTo(9.5, 12);

    // e = 0 stops the normal motion dead and still delivers mv.
    const dead = makeCollisionState([
      { mass: 1, radius: 0.5, position: [9.9, 5], velocity: [4, 0] },
    ]);
    expect(resolveWalls(dead, 0, box, { restitution: 0 })).toBeCloseTo(4, 12);
    expect(vel(dead, 0)[0]).toBeCloseTo(0, 12);
  });

  it('delivers nothing to a wall the disc is already leaving', () => {
    // Overlapping the wall but travelling away: the previous step's projection is
    // still settling, and a second impulse here would add energy from nowhere.
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [0.2, 5], velocity: [3, 0] },
    ]);
    expect(resolveWalls(state, 0, box)).toBe(0);
    expect(vel(state, 0)[0]).toBe(3);
    expect(pos(state, 0)[0]).toBe(0.2);

    const inside = makeCollisionState([
      { mass: 1, radius: 0.5, position: [5, 5], velocity: [3, 3] },
    ]);
    expect(resolveWalls(inside, 0, box)).toBe(0);
  });

  it('resolves both walls of a corner in one pass', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [0.2, 0.3], velocity: [-1, -2] },
    ]);
    const impulse = resolveWalls(state, 0, box);
    expect(vel(state, 0)[0]).toBeCloseTo(1, 12);
    expect(vel(state, 0)[1]).toBeCloseTo(2, 12);
    // 2m|vx| + 2m|vy| = 2 + 4
    expect(impulse).toBeCloseTo(6, 12);
    expect(pos(state, 0)).toEqual([0.5, 0.5]);
  });

  it('spins a disc up against a sticking wall by exactly the analytic amount', () => {
    // m = 1, r = 1, I = ½, so invMt = 1 + 1/0.5 = 3. After the normal bounce the
    // slip is −3, giving jt = 1: v → (2, 2) and ω → 2.
    const state = makeCollisionState([
      { mass: 1, radius: 1, position: [0.5, 5], velocity: [-2, 3] },
    ]);
    const before = collisionKineticEnergy(state);
    const impulse = resolveWalls(state, 0, box, { restitution: 1, stick: true });
    expect(impulse).toBeCloseTo(4, 12);
    expect(vel(state, 0)[0]).toBeCloseTo(2, 12);
    expect(vel(state, 0)[1]).toBeCloseTo(2, 12);
    expect(state.spins[0]).toBeCloseTo(2, 12);
    // ½·9/3 = 1.5 of energy goes into the wall, and the wall is external so no
    // angular-momentum statement is available here — only energy.
    expect(before - collisionKineticEnergy(state)).toBeCloseTo(1.5, 12);

    // A small μ caps the same contact: jt = μ·jn = 0.4·4 = 1.6 would exceed the
    // 1 the slip needs, so 0.1 gives jt = 0.4 and the disc still slides.
    const slipping = makeCollisionState([
      { mass: 1, radius: 1, position: [0.5, 5], velocity: [-2, 3] },
    ]);
    resolveWalls(slipping, 0, box, { restitution: 1, friction: 0.1 });
    expect(slipping.spins[0]).toBeCloseTo(0.8, 12);
    expect(vel(slipping, 0)[1]).toBeCloseTo(3 - 0.4, 12);
  });
});

describe('broad phase', () => {
  it('sizes cells so the 3×3 neighbourhood cannot miss a contact', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [0, 0] },
      { mass: 1, radius: 2, position: [10, 0] },
      { mass: 1, radius: 1, position: [20, 0] },
    ]);
    expect(broadPhaseCellSize(state)).toBeCloseTo(4, 12);
    expect(() => broadPhasePairs(state, 0)).toThrow('cell size');
  });

  it('never misses an overlapping pair', () => {
    const state = scatter(120, 6, 0.35);
    const truth = overlappingPairs(state);
    // The scene has to actually have contacts, or the superset claim is vacuous.
    expect(truth.length).toBeGreaterThan(20);

    const candidates = new Set(broadPhasePairs(state).map(pairKey));
    for (const pair of truth) expect(candidates.has(pairKey(pair))).toBe(true);
  });

  it('visits each pair exactly once', () => {
    const pairs = broadPhasePairs(scatter(120, 6, 0.35));
    expect(new Set(pairs.map(pairKey)).size).toBe(pairs.length);
    for (const [i, j] of pairs) expect(i).toBeLessThan(j);
  });

  it('costs far less than brute force on a spread-out scene', () => {
    // 400 discs on a wide lattice: every pair is several cells apart, so the grid
    // should find essentially nothing while brute force would test 79,800 pairs.
    const state = latticeGas({ xMin: 0, xMax: 200, yMin: 0, yMax: 200 }, 20, 0.5, 1, 1);
    expect(state.count).toBe(400);
    const tested = broadPhasePairs(state).length;
    expect(tested).toBeLessThan(0.01 * (400 * 399) / 2);
    expect(overlappingPairs(state).length).toBe(0);
  });

  it('works at negative coordinates, where a naive modulo hash folds cells together', () => {
    const state = scatter(120, 6, 0.35);
    const moved = shifted(state, -1000.25, -763.5);
    const truth = overlappingPairs(moved);
    expect(truth.length).toBeGreaterThan(20);
    // Relative geometry is untouched, so the contact set must be identical.
    expect(truth.map(pairKey)).toEqual(overlappingPairs(state).map(pairKey));

    const candidates = new Set(broadPhasePairs(moved).map(pairKey));
    for (const pair of truth) expect(candidates.has(pairKey(pair))).toBe(true);
  });

  it('handles the degenerate counts', () => {
    const one = makeCollisionState([{ mass: 1, radius: 1, position: [0, 0] }]);
    expect(broadPhasePairs(one)).toEqual([]);
    expect(overlappingPairs(one)).toEqual([]);
    const none = makeCollisionState([]);
    expect(overlappingPairs(none)).toEqual([]);
  });
});

describe('CollisionSolver', () => {
  it('reproduces the closed form through a full integration', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [-2, 0], velocity: [1, 0] },
      { mass: 3, radius: 0.5, position: [2, 0], velocity: [-1, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 1 });
    let collisions = 0;
    for (let s = 0; s < 400; s++) {
      solver.step(state, 0.01);
      collisions += solver.diagnostics.collisions;
    }

    // Exact, not approximate: free flight changes no velocity, so however deep the
    // overlap got when the contact was detected, the impulse saw the analytic
    // approach speed. A discrete integrator has no excuse for a wrong answer here.
    const [v1, v2] = collisionFinalSpeeds1D(1, 1, 3, -1, 1);
    expect(vel(state, 0)[0]).toBeCloseTo(v1, 12);
    expect(vel(state, 1)[0]).toBeCloseTo(v2, 12);
    expect(collisions).toBe(1);
    expect(collisionKineticEnergy(state)).toBeCloseTo(2, 12);
    expect(collisionLinearMomentum(state)[0]).toBeCloseTo(-2, 12);
    expect(solver.diagnostics.pairsTotal).toBe(1);
  });

  it('measures the energy it dissipated, matching the analytic normal-only loss', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [-2, 0], velocity: [1, 0] },
      { mass: 3, radius: 0.5, position: [2, 0], velocity: [-1, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 0.5 });
    for (let s = 0; s < 400; s++) solver.step(state, 0.01);

    // ½μ(1−e²)u² with μ = 3/4 and u = 2.
    expect(solver.diagnostics.energyLost).toBeCloseTo(pairEnergyLoss(1, 3, 2, 0.5), 12);
    expect(solver.diagnostics.energyLost).toBeCloseTo(1.125, 12);
    // Momentum survives dissipation — that is what distinguishes restitution from
    // a velocity fudge.
    expect(collisionLinearMomentum(state)[0]).toBeCloseTo(-2, 12);
  });

  it('bounces one disc round a box without gaining or losing a bit of energy', () => {
    const box: CollisionBox = { xMin: 0, xMax: 10, yMin: 0, yMax: 6 };
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [2, 3], velocity: [1, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 1, box });
    const energy = collisionKineticEnergy(state);
    let hits = 0;
    for (let s = 0; s < 10000; s++) {
      solver.step(state, 0.01);
      hits += solver.diagnostics.wallHits;
    }

    // An elastic wall negates one component, which is bit-exact in floating point.
    expect(collisionKineticEnergy(state)).toBe(energy);
    expect(vel(state, 0)[1]).toBe(0);
    expect(pos(state, 0)[1]).toBe(3);
    // Round trip is 2·(10 − 1) = 18 at unit speed, so ~1 hit per 9 s over 100 s.
    expect(hits).toBeGreaterThanOrEqual(10);
    expect(hits).toBeLessThanOrEqual(12);
    // Every hit is 2mv = 2, exactly.
    expect(solver.diagnostics.wallImpulse).toBeCloseTo(2 * hits, 12);
    expect(pos(state, 0)[0]).toBeGreaterThan(0.5 - 1e-9);
    expect(pos(state, 0)[0]).toBeLessThan(9.5 + 1e-9);
  });

  it('sub-cycles to stop a fast disc tunnelling — and admits when the cap binds', () => {
    const build = () =>
      makeCollisionState([
        { mass: 1, radius: 0.1, position: [0, 0], velocity: [100, 0] },
        { mass: 1, radius: 0.1, position: [1, 0] },
      ]);

    // 100 × 0.05 = 5 units of travel against a 0.1 radius: a single step overshoots
    // the target by 25 diameters.
    const caught = build();
    const fine = new CollisionSolver({ restitution: 1, maxSubsteps: 200 });
    fine.step(caught, 0.05);
    // travel / (½·minRadius) = 5 / 0.05 = 100 sub-cycles, under the 200 cap.
    expect(fine.diagnostics.substeps).toBe(100);
    expect(fine.diagnostics.collisions).toBe(1);
    expect(vel(caught, 0)[0]).toBeCloseTo(0, 12);
    expect(vel(caught, 1)[0]).toBeCloseTo(100, 12);

    // With sub-cycling disabled the collision simply never happens. Nothing errors,
    // no NaN appears, and the disc is left travelling through its target — which is
    // exactly why the cap is reported rather than assumed generous.
    const missed = build();
    const coarse = new CollisionSolver({ restitution: 1, maxSubsteps: 1 });
    coarse.step(missed, 0.05);
    expect(coarse.diagnostics.substeps).toBe(1);
    expect(coarse.diagnostics.collisions).toBe(0);
    expect(vel(missed, 0)[0]).toBe(100);
    expect(pos(missed, 0)[0]).toBeGreaterThan(pos(missed, 1)[0]);
  });

  it('integrates uniform gravity exactly in velocity', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 1, position: [0, 100] },
    ]);
    const solver = new CollisionSolver({ gravity: [0, -10] });
    const h = 0.01;
    const n = 100;
    for (let s = 0; s < n; s++) solver.step(state, h);

    // Semi-implicit Euler kicks then drifts, so v is exact for a uniform force and
    // y carries the closed-form offset y₀ + Σₖ (v₀ + kgh)h = y₀ + gh²n(n+1)/2.
    expect(vel(state, 0)[1]).toBeCloseTo(-10, 12);
    expect(pos(state, 0)[1]).toBeCloseTo(100 - 10 * h * h * (n * (n + 1)) / 2, 10);
    expect(solver.diagnostics.substeps).toBe(1);
  });

  it('loses height by e² per bounce under gravity', () => {
    const box: CollisionBox = { xMin: 0, xMax: 4, yMin: 0, yMax: 20 };
    const e = 0.8;
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [2, 5], velocity: [0, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: e, box, gravity: [0, -10] });

    // Height above resting contact, so the first apex is the 4.5 it was dropped from.
    const apexes: number[] = [];
    let hitsSoFar = 0;
    let apex = 0;
    for (let s = 0; s < 40000; s++) {
      solver.step(state, 5e-4);
      if (solver.diagnostics.wallHits > 0) {
        if (hitsSoFar > 0) apexes.push(apex);
        apex = 0;
        hitsSoFar++;
      }
      apex = Math.max(apex, pos(state, 0)[1] - 0.5);
    }

    expect(hitsSoFar).toBeGreaterThanOrEqual(3);
    // Each bounce keeps e² = 0.64 of the height. The tolerance covers the position
    // clamp, which lifts the disc out of its penetration and so hands back a little
    // potential energy on every contact.
    expect(apexes.length).toBeGreaterThanOrEqual(2);
    expect(apexes[0] / 4.5).toBeCloseTo(e * e, 2);
    expect(apexes[1] / apexes[0]).toBeCloseTo(e * e, 2);
    expect(solver.diagnostics.energyLost).toBeGreaterThan(0);
  });

  it('projects overlap out, or leaves it in, as configured', () => {
    const build = () =>
      makeCollisionState([
        { mass: 1, radius: 0.5, position: [0, 0], velocity: [1, 0] },
        { mass: 1, radius: 0.5, position: [0.9, 0], velocity: [-1, 0] },
      ]);

    const corrected = build();
    const a = new CollisionSolver({ restitution: 1, positionCorrection: 1 });
    a.step(corrected, 0.01);
    expect(a.diagnostics.maxOverlap).toBeCloseTo(0.12, 12);
    expect(pairOverlap(corrected, 0, 1)).toBeCloseTo(0, 12);

    // Left in place, the pair re-detects next step — the sticky-collision bug the
    // projection exists to prevent, kept configurable for dense packs.
    const left = build();
    const b = new CollisionSolver({ restitution: 1, positionCorrection: 0 });
    b.step(left, 0.01);
    expect(b.diagnostics.maxOverlap).toBeCloseTo(0.12, 12);
    expect(pairOverlap(left, 0, 1)).toBeCloseTo(0.12, 12);
  });

  it('flags a pair it could not resolve as jammed rather than forcing an impulse', () => {
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [0, 0], velocity: [-1, 0] },
      { mass: 1, radius: 0.5, position: [0.9, 0], velocity: [1, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 1 });
    const energy = collisionKineticEnergy(state);
    solver.step(state, 0.01);
    expect(solver.diagnostics.collisions).toBe(0);
    expect(solver.diagnostics.jammed).toBe(1);
    // The point of declining: no energy was invented.
    expect(collisionKineticEnergy(state)).toBeCloseTo(energy, 12);
  });

  it('refuses a dt with no answer and ignores a zero one', () => {
    const state = touchingPair([1, 0], [-1, 0]);
    const solver = new CollisionSolver();
    expect(() => solver.step(state, NaN)).toThrow('finite');
    expect(() => solver.step(state, Infinity)).toThrow('finite');
    const snapshot = state.positions.slice();
    solver.step(state, 0);
    expect(Array.from(state.positions)).toEqual(Array.from(snapshot));
  });

  it('validates its configuration up front', () => {
    expect(() => new CollisionSolver({ restitution: 1.5 })).toThrow('restitution');
    expect(() => new CollisionSolver({ restitution: -0.1 })).toThrow('restitution');
    expect(() => new CollisionSolver({ wallRestitution: 2 })).toThrow('wallRestitution');
    expect(() => new CollisionSolver({ friction: -1 })).toThrow('friction');
    expect(() => new CollisionSolver({ maxSubsteps: 0 })).toThrow('maxSubsteps');
    expect(() => new CollisionSolver({ positionCorrection: 2 })).toThrow('positionCorrection');
    // One slider drives both surfaces unless the scene overrides it.
    const shared = new CollisionSolver({ restitution: 0.5, friction: 0.3 });
    expect(shared.wallRestitution).toBe(0.5);
    expect(shared.wallFriction).toBe(0.3);
    const split = new CollisionSolver({ restitution: 0.5, wallRestitution: 1 });
    expect(split.wallRestitution).toBe(1);
  });

  it('zeroes the cumulative counters on reset', () => {
    const box: CollisionBox = { xMin: 0, xMax: 4, yMin: 0, yMax: 4 };
    const state = makeCollisionState([
      { mass: 1, radius: 0.5, position: [1, 2], velocity: [-5, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 0.5, box });
    for (let s = 0; s < 200; s++) solver.step(state, 0.01);
    expect(solver.diagnostics.wallImpulse).toBeGreaterThan(0);
    expect(solver.diagnostics.energyLost).toBeGreaterThan(0);

    solver.reset();
    expect(solver.diagnostics.wallImpulse).toBe(0);
    expect(solver.diagnostics.energyLost).toBe(0);
    expect(solver.diagnostics.collisions).toBe(0);
    expect(solver.diagnostics.jammed).toBe(0);
  });

  it('keeps a crowded box finite, planar and elastic', () => {
    const box: CollisionBox = { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    const state = latticeGas(box, 8, 0.02, 1, 1);
    const energy = collisionKineticEnergy(state);
    const solver = new CollisionSolver({ restitution: 1, box, maxSubsteps: 8 });
    let collisions = 0;
    for (let s = 0; s < 2000; s++) {
      solver.step(state, 0.002);
      collisions += solver.diagnostics.collisions;
    }

    expect(collisionStateIsFinite(state)).toBe(true);
    // Nothing in the solver writes the z lane, so a planar world stays planar and
    // the contact test keeps seeing every particle.
    expect(collisionStateIsPlanar(state)).toBe(true);
    expect(collisions).toBeGreaterThan(100);
    // Elastic throughout: the only energy change allowed is rounding.
    expect(Math.abs(collisionKineticEnergy(state) - energy) / energy).toBeLessThan(1e-9);
    // And every disc is still inside the walls.
    for (let i = 0; i < state.count; i++) {
      const [x, y] = pos(state, i);
      expect(x).toBeGreaterThan(box.xMin - 1e-9);
      expect(x).toBeLessThan(box.xMax + 1e-9);
      expect(y).toBeGreaterThan(box.yMin - 1e-9);
      expect(y).toBeLessThan(box.yMax + 1e-9);
    }
  });

  it('matches the one-shot helper', () => {
    const manual = makeCollisionState([
      { mass: 1, radius: 0.5, position: [-2, 0], velocity: [1, 0] },
      { mass: 2, radius: 0.5, position: [2, 0], velocity: [-1, 0] },
    ]);
    const oneShot = cloneCollisionState(manual);
    const config = { restitution: 0.7 };

    const solver = new CollisionSolver(config);
    for (let s = 0; s < 300; s++) solver.step(manual, 0.01);
    const d = simulateCollisions(oneShot, config, 0.01, 300);

    expect(Array.from(oneShot.velocities)).toEqual(Array.from(manual.velocities));
    expect(Array.from(oneShot.positions)).toEqual(Array.from(manual.positions));
    expect(d.energyLost).toBe(solver.diagnostics.energyLost);
  });
});

describe('thermodynamic helpers', () => {
  it('computes the 2D ideal-gas pressure and refuses a degenerate box', () => {
    expect(idealGasPressure2D(50, 300, 2)).toBeCloseTo((50 * BOLTZMANN * 300) / 2, 30);
    expect(() => idealGasPressure2D(1, 300, 0)).toThrow('area');
    expect(() => idealGasPressure2D(1, 300, -2)).toThrow('area');
    expect(BOLTZMANN).toBe(1.380649e-23);
  });

  it('round-trips temperature through equipartition, in both dimensionalities', () => {
    // 2D: KE = N k T, because each particle has two quadratic degrees of freedom.
    const ke2 = 50 * BOLTZMANN * 300;
    expect(temperatureFromKineticEnergy(ke2, 50, 2)).toBeCloseTo(300, 9);
    // 3D: KE = (3/2) N k T — the form the MD blueprint quotes. Confusing the two
    // scales every temperature by 3/2, which reads as a units bug.
    const ke3 = 1.5 * 50 * BOLTZMANN * 300;
    expect(temperatureFromKineticEnergy(ke3, 50, 3)).toBeCloseTo(300, 9);
    expect(temperatureFromKineticEnergy(ke2, 50)).toBeCloseTo(300, 9);
    expect(() => temperatureFromKineticEnergy(1, 0)).toThrow('count');
  });

  it('uses the diameter, not the radius, as the 2D collision cross-section', () => {
    // λ = 1/(√2 · n · 2r): contact happens when centres come within 2r, so a
    // radius here would double every mean free path.
    expect(meanFreePath2D(100, 0.01)).toBeCloseTo(1 / (Math.SQRT2 * 100 * 0.02), 12);
    expect(meanFreePath2D(100, 0.01)).toBeCloseTo(0.3535533905932738, 12);
    expect(() => meanFreePath2D(0, 0.01)).toThrow('positive');
    expect(() => meanFreePath2D(100, 0)).toThrow('positive');
  });

  it('reports the packing fraction the solver jams above', () => {
    const box: CollisionBox = { xMin: 0, xMax: 10, yMin: 0, yMax: 10 };
    const two = makeCollisionState([
      { mass: 1, radius: 1, position: [2, 2] },
      { mass: 1, radius: 1, position: [6, 6] },
    ]);
    expect(packingFraction(two, box)).toBeCloseTo((2 * Math.PI) / 100, 12);
    expect(() => packingFraction(two, { xMin: 0, xMax: 0, yMin: 0, yMax: 1 })).toThrow('area');
  });

  it('divides accumulated impulse by perimeter and time', () => {
    const box: CollisionBox = { xMin: 0, xMax: 3, yMin: 0, yMax: 5 };
    // Perimeter 2(3 + 5) = 16.
    expect(pressureFromWallImpulse(32, box, 4)).toBeCloseTo(32 / (16 * 4), 12);
    expect(() => pressureFromWallImpulse(1, box, 0)).toThrow('positive');
    expect(() => pressureFromWallImpulse(1, { xMin: 0, xMax: 0, yMin: 0, yMax: 0 }, 1)).toThrow(
      'positive',
    );
  });

  it('accumulates wall impulse at the exact rate a single bouncer delivers', () => {
    // One disc between two walls is the deterministic case: each hit is 2mv and
    // hits arrive every (L − 2r)/v seconds, so the rate is 2mv²/(L − 2r) with no
    // statistics involved. Verifying that before the many-disc test means a later
    // pressure mismatch is a physics question, not a plumbing one.
    const box: CollisionBox = { xMin: 0, xMax: 10, yMin: 0, yMax: 4 };
    const m = 2;
    const v = 1.5;
    const r = 0.5;
    const state = makeCollisionState([
      { mass: m, radius: r, position: [2, 2], velocity: [v, 0] },
    ]);
    const solver = new CollisionSolver({ restitution: 1, box });
    const dt = 0.01;
    const steps = 90000;
    for (let s = 0; s < steps; s++) solver.step(state, dt);
    const elapsed = dt * steps;

    const expectedRate = (2 * m * v * v) / (box.xMax - box.xMin - 2 * r);
    const measuredRate = solver.diagnostics.wallImpulse / elapsed;
    // The position clamp shortens each traversal by about v·dt out of 9, so the
    // hit count runs ~0.1% high. A 3% band is dominated by the ±1 hit at the end
    // of the run, not by that bias.
    expect(measuredRate / expectedRate).toBeGreaterThan(0.97);
    expect(measuredRate / expectedRate).toBeLessThan(1.03);
    expect(pressureFromWallImpulse(solver.diagnostics.wallImpulse, box, elapsed)).toBeCloseTo(
      measuredRate / (2 * (10 + 4)),
      12,
    );
  });

  it('reproduces P = NkT/A from the impulses a gas actually delivers', () => {
    const box: CollisionBox = { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    const state = latticeGas(box, 10, 0.005, 1, 1);
    expect(state.count).toBe(100);
    // A dilute gas: at η ≈ 0.8% the hard-disc virial correction to NkT/A is a
    // couple of percent, so any real disagreement is the solver's, not the model's.
    expect(packingFraction(state, box)).toBeLessThan(0.01);

    const solver = new CollisionSolver({ restitution: 1, box });
    const dt = 0.002;
    const steps = 3000;
    for (let s = 0; s < steps; s++) solver.step(state, dt);
    const elapsed = dt * steps;

    // Elastic walls and contacts, so the temperature the pressure is compared
    // against is the temperature the run started at.
    const ke = collisionKineticEnergy(state);
    expect(Math.abs(ke - 50) / 50).toBeLessThan(1e-9);
    const temperature = temperatureFromKineticEnergy(ke, state.count, 2);
    const predicted = idealGasPressure2D(state.count, temperature, 1);
    const measured = pressureFromWallImpulse(solver.diagnostics.wallImpulse, box, elapsed);

    // N·½m⟨v²⟩/A = 100·0.5/1 = 50, and Boltzmann cancels between the two sides.
    expect(predicted).toBeCloseTo(50, 8);
    expect(measured / predicted).toBeGreaterThan(0.9);
    expect(measured / predicted).toBeLessThan(1.1);
  });
});

describe('latticeGas', () => {
  const box: CollisionBox = { xMin: -2, xMax: 2, yMin: -2, yMax: 2 };

  it('fills the box with discs of one speed and no two-fold symmetry', () => {
    const state = latticeGas(box, 5, 0.2, 3, 7);
    expect(state.count).toBe(25);
    const seen = new Set<string>();
    for (let i = 0; i < state.count; i++) {
      const [vx, vy] = vel(state, i);
      expect(Math.hypot(vx, vy)).toBeCloseTo(7, 12);
      expect(state.masses[i]).toBe(3);
      expect(state.radii[i]).toBe(0.2);
      // Every disc starts fully inside, or the first step would resolve a wall
      // contact that the scene never asked for.
      const [x, y] = pos(state, i);
      expect(x - 0.2).toBeGreaterThan(box.xMin - 1e-12);
      expect(x + 0.2).toBeLessThan(box.xMax + 1e-12);
      expect(y - 0.2).toBeGreaterThan(box.yMin - 1e-12);
      expect(y + 0.2).toBeLessThan(box.yMax + 1e-12);
      seen.add(`${x.toFixed(9)},${y.toFixed(9)}`);
    }
    // Distinct sites, and no starting overlaps.
    expect(seen.size).toBe(25);
    expect(overlappingPairs(state).length).toBe(0);
    // The golden-angle heading spread means no two discs share a direction, so the
    // gas cannot settle into a standing pattern that never collides.
    const headings = new Set<string>();
    for (let i = 0; i < state.count; i++) {
      headings.add(Math.atan2(vel(state, i)[1], vel(state, i)[0]).toFixed(6));
    }
    expect(headings.size).toBe(25);
  });

  it('is deterministic, so a gas run is reproducible without an RNG', () => {
    const a = latticeGas(box, 4, 0.1, 1, 2);
    const b = latticeGas(box, 4, 0.1, 1, 2);
    expect(Array.from(a.positions)).toEqual(Array.from(b.positions));
    expect(Array.from(a.velocities)).toEqual(Array.from(b.velocities));
  });

  it('refuses a lattice the discs do not fit into', () => {
    expect(() => latticeGas(box, 0, 0.1, 1, 1)).toThrow('perSide');
    // Cell is 4/10 = 0.4 wide and the discs are 0.5 across.
    expect(() => latticeGas(box, 10, 0.25, 1, 1)).toThrow('does not fit');
  });
});
