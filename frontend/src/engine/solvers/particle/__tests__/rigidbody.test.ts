/**
 * Rigid-body tests.
 *
 * Four instruments, in the order a failure would be easiest to misread.
 *
 * **The inertia catalogue is derived, not recited.** A rod about its end is checked as
 * `parallelAxis(rodAboutCentre, m, L/2)` rather than against 1/3, so the test proves
 * the theorem and the catalogue agree instead of proving two typed constants match.
 * The same trick pins the composite: a rod plus a point mass, composed and then shifted
 * back to the original origin, must reproduce the inertia the two pieces had about that
 * origin in the first place.
 *
 * **Statics is checked twice, from two different axes.** Support reactions are read off
 * by taking moments about the left support, then confirmed by taking them about the
 * right — an error in the lever arm cannot satisfy both.
 *
 * **The integrator is tested by closed-form periods and by its own convergence order.**
 * A rod pivoted at its end has a period of exactly `2π√(2L/3g)`, and the measured swing
 * has to find it; the anharmonic correction to that period is a *separate* prediction
 * the same measurement is checked against at larger amplitude. Where no closed form
 * exists, the test halves `dt` and demands the energy error fall by four.
 *
 * **Dissipation is tested by its books, not by its shape.** Every dissipative branch
 * reports the energy it removed, so the test asserts `totalEnergy + dissipatedEnergy` is
 * constant to ten digits — which is a stronger statement than "ω went down".
 */

import { describe, it, expect } from 'vitest';
import {
  // constants
  STANDARD_GRAVITY,
  DISC_INERTIA_FACTOR,
  HOOP_INERTIA_FACTOR,
  SOLID_SPHERE_INERTIA_FACTOR,
  HOLLOW_SPHERE_INERTIA_FACTOR,
  ROD_INERTIA_FACTOR,
  // inertia
  inertiaPointMass,
  inertiaDisc,
  inertiaHoop,
  inertiaSolidSphere,
  inertiaHollowSphere,
  inertiaRod,
  inertiaRodAboutEnd,
  inertiaRectangle,
  inertiaAnnulus,
  shapeInertia,
  parallelAxis,
  radiusOfGyration,
  inertiaFactor,
  // composites
  composeBody,
  compositeInertiaAbout,
  // torque
  torque2D,
  leverArm,
  torqueMagnitude,
  angularAcceleration,
  angularMomentum,
  rotationalEnergy,
  // statics
  gravitationalTorque,
  netLeverTorque,
  leverCenterOfMass,
  tipDirection,
  isBalanced,
  balancingDistance,
  balancingMass,
  supportReactions,
  // kinematics
  angularVelocityAt,
  angleAt,
  angularVelocityAfterTurning,
  tangentialSpeed,
  centripetalAcceleration,
  tangentialAcceleration,
  rotationalPower,
  wrapAngle,
  revolutions,
  // rolling
  rollingAcceleration,
  rollingEnergyFraction,
  rollingSpeedAfterDrop,
  rollingFrictionRequired,
  // angular momentum exchange
  spinAfterInertiaChange,
  energyAfterInertiaChange,
  clutchAngularVelocity,
  clutchEnergyLoss,
  // state
  makeRigidBody,
  cloneRigidBody,
  rigidBodyIsFinite,
  bodyToWorld,
  worldToBody,
  pointVelocity,
  translationalEnergy,
  rigidKineticEnergy,
  rigidPotentialEnergy,
  rigidTotalEnergy,
  rigidAngularMomentumAbout,
  rigidInertiaAbout,
  applyImpulseAtPoint,
  syncPivotedPose,
  // solver
  RigidBodySolver,
  simulateRigidBody,
  makeBalanceBeam,
} from '../rigidbody';
import type { RigidBodyState, RigidShape } from '../rigidbody';

// ---------------------------------------------------------------------------
// Local helpers
// ---------------------------------------------------------------------------

/**
 * Relative comparison. The shim's `toBeCloseTo` tolerance is absolute, which is the
 * wrong instrument for torques of order 100 and periods of order 1 in the same file.
 */
function ratio(actual: number, expected: number): number {
  return actual / expected;
}

/** A uniform rod of `length` hanging from a pivot at the origin, held at `amplitude`. */
function rodPendulum(amplitude: number, length = 1, mass = 1): RigidBodyState {
  const d = 0.5 * length;
  return makeRigidBody({
    mass,
    inertia: inertiaRod(mass, length),
    // The centre of mass sits a half-length from the pivot along the body's own axis,
    // so at `amplitude` it is at `d·(sin θ, −cos θ)` — hanging straight down at θ = 0.
    position: [d * Math.sin(amplitude), -d * Math.cos(amplitude)],
    angle: amplitude,
  });
}

/** A point mass on a massless rod of `length`, held at `amplitude`. */
function simplePendulum(amplitude: number, length: number, mass = 1): RigidBodyState {
  return makeRigidBody({
    mass,
    inertia: 0,
    position: [length * Math.sin(amplitude), -length * Math.cos(amplitude)],
    angle: amplitude,
  });
}

/**
 * Full period of a swing released from rest, from two interpolated zero crossings.
 *
 * Successive crossings are half a period apart — `T/4` and `3T/4` after release — so
 * the period is twice their separation.
 */
function measureSwingPeriod(state: RigidBodyState, dt: number): number {
  const solver = new RigidBodySolver({ pivot: [0, 0] });
  const crossings: number[] = [];
  let t = 0;
  let prev = state.angle;
  for (let i = 0; i < 400000 && crossings.length < 2; i++) {
    solver.step(state, dt);
    t += dt;
    if (prev > 0 !== state.angle > 0) {
      // Linear interpolation is unusually accurate here: the angular acceleration is
      // proportional to sin θ, so it vanishes exactly at the crossing and the
      // trajectory is locally a straight line.
      crossings.push(t - dt + (dt * prev) / (prev - state.angle));
    }
    prev = state.angle;
  }
  if (crossings.length < 2) return NaN;
  return 2 * (crossings[1] - crossings[0]);
}

/** Worst departure of the total energy from its starting value over a run. */
function energyExcursion(
  state: RigidBodyState,
  dt: number,
  steps: number,
): { worst: number; substeps: number; start: number } {
  const solver = new RigidBodySolver({ pivot: [0, 0] });
  solver.step(state, 0);
  const start = solver.diagnostics.totalEnergy;
  let worst = 0;
  let substeps = 1;
  for (let i = 0; i < steps; i++) {
    solver.step(state, dt);
    worst = Math.max(worst, Math.abs(solver.diagnostics.totalEnergy - start));
    substeps = Math.max(substeps, solver.diagnostics.substeps);
  }
  return { worst, substeps, start };
}

/** Small-oscillation period of a rod pivoted at its end: `2π√(2L/3g)`. */
const ROD_PERIOD = 2 * Math.PI * Math.sqrt(2 / (3 * STANDARD_GRAVITY));

// ---------------------------------------------------------------------------

describe('the inertia catalogue', () => {
  it('has the shape factors the textbook does', () => {
    expect(DISC_INERTIA_FACTOR).toBe(0.5);
    expect(HOOP_INERTIA_FACTOR).toBe(1);
    expect(SOLID_SPHERE_INERTIA_FACTOR).toBe(0.4);
    expect(HOLLOW_SPHERE_INERTIA_FACTOR).toBeCloseTo(2 / 3, 15);
    expect(ROD_INERTIA_FACTOR).toBeCloseTo(1 / 12, 15);
    expect(STANDARD_GRAVITY).toBe(9.80665);
  });

  it('computes each shape from its factor', () => {
    expect(inertiaPointMass(2, 3)).toBe(18);
    expect(inertiaDisc(4, 3)).toBe(18);
    expect(inertiaHoop(4, 3)).toBe(36);
    expect(inertiaSolidSphere(5, 2)).toBe(8);
    expect(inertiaHollowSphere(3, 1)).toBeCloseTo(2, 15);
    expect(inertiaRod(12, 1)).toBe(1);
    expect(inertiaRectangle(12, 3, 4)).toBe(25);
    expect(inertiaAnnulus(2, 1, 2)).toBe(5);
  });

  it('derives the rod-about-its-end value from the parallel axis theorem', () => {
    // The point of the whole catalogue convention: the shifted value is not a second
    // constant to keep in step, it is the theorem applied to the first one.
    expect(inertiaRodAboutEnd(12, 1)).toBeCloseTo(parallelAxis(inertiaRod(12, 1), 12, 0.5), 14);
    expect(inertiaRodAboutEnd(12, 1)).toBeCloseTo(4, 12);
    // Four times the about-centre value, which is why a rod pivoted at its end swings
    // so much more slowly than one balanced on its middle.
    expect(ratio(inertiaRodAboutEnd(3, 2), inertiaRod(3, 2))).toBeCloseTo(4, 12);
  });

  it('shifts an annulus into its degenerate cases', () => {
    // Inner radius zero is a disc; inner equal to outer is a hoop. A single formula
    // spanning both means a scene can animate a ring being bored out.
    expect(inertiaAnnulus(4, 0, 3)).toBe(inertiaDisc(4, 3));
    expect(inertiaAnnulus(4, 3, 3)).toBe(inertiaHoop(4, 3));
  });

  it('reduces a rectangle to a rod when one side vanishes', () => {
    expect(inertiaRectangle(12, 5, 0)).toBeCloseTo(inertiaRod(12, 5), 12);
  });

  it('ranks the shapes by where they keep their mass', () => {
    // Same mass, same radius: the further out the mass sits, the harder it is to spin.
    // This ordering is the whole reason a hoop loses the race down a ramp.
    const m = 2;
    const r = 0.5;
    const point = shapeInertia('point', m, r);
    const sphere = shapeInertia('solidSphere', m, r);
    const disc = shapeInertia('disc', m, r);
    const shell = shapeInertia('hollowSphere', m, r);
    const hoop = shapeInertia('hoop', m, r);
    expect(point).toBe(0);
    expect(sphere).toBeGreaterThan(point);
    expect(disc).toBeGreaterThan(sphere);
    expect(shell).toBeGreaterThan(disc);
    expect(hoop).toBeGreaterThan(shell);
  });

  it('routes every named shape to its formula', () => {
    expect(shapeInertia('disc', 4, 3)).toBe(inertiaDisc(4, 3));
    expect(shapeInertia('hoop', 4, 3)).toBe(inertiaHoop(4, 3));
    expect(shapeInertia('solidSphere', 5, 2)).toBe(inertiaSolidSphere(5, 2));
    expect(shapeInertia('hollowSphere', 3, 1)).toBe(inertiaHollowSphere(3, 1));
    expect(shapeInertia('rod', 12, 1)).toBe(inertiaRod(12, 1));
    expect(shapeInertia('rectangle', 12, 3, 4)).toBe(inertiaRectangle(12, 3, 4));
    expect(shapeInertia('annulus', 2, 1, 2)).toBe(inertiaAnnulus(2, 1, 2));
  });

  it('gives a point mass no inertia of its own', () => {
    // Not `m·size²`: a point has no extent, and its distance from the axis belongs to
    // the composite. Returning `m·size²` here would double-count the offset.
    expect(shapeInertia('point', 5, 3)).toBe(0);
  });

  it('rejects the shapes it cannot size', () => {
    expect(() => shapeInertia('disc', 0, 1)).toThrow('positive finite mass');
    expect(() => shapeInertia('disc', -1, 1)).toThrow('positive finite mass');
    expect(() => shapeInertia('disc', Number.NaN, 1)).toThrow('positive finite mass');
    expect(() => shapeInertia('disc', 1, -1)).toThrow('non-negative finite size');
    expect(() => shapeInertia('rectangle', 1, 2)).toThrow('second size');
    expect(() => shapeInertia('annulus', 1, 2)).toThrow('outer radius');
    // Outer smaller than inner is a ring turned inside out, and would give a plausible
    // number rather than an obviously wrong one.
    expect(() => shapeInertia('annulus', 1, 2, 1)).toThrow('outer radius');
    expect(() => shapeInertia('sphere' as RigidShape, 1, 1)).toThrow('unknown shape');
  });

  it('reports the radius of gyration a shape is equivalent to', () => {
    // A disc behaves like all its mass at R/√2 — a real, drawable length.
    expect(radiusOfGyration(inertiaDisc(3, 2), 3)).toBeCloseTo(2 / Math.SQRT2, 12);
    expect(radiusOfGyration(inertiaHoop(3, 2), 3)).toBeCloseTo(2, 12);
    expect(radiusOfGyration(inertiaSolidSphere(3, 2), 3)).toBeCloseTo(2 * Math.sqrt(0.4), 12);
    expect(radiusOfGyration(1, 0)).toBeNaN();
  });

  it('reports the dimensionless factor that sets every rolling result', () => {
    expect(inertiaFactor(inertiaDisc(4, 3), 4, 3)).toBeCloseTo(0.5, 14);
    expect(inertiaFactor(inertiaHoop(4, 3), 4, 3)).toBeCloseTo(1, 14);
    expect(inertiaFactor(inertiaSolidSphere(4, 3), 4, 3)).toBeCloseTo(0.4, 14);
    expect(inertiaFactor(1, 0, 1)).toBeNaN();
    expect(inertiaFactor(1, 1, 0)).toBeNaN();
  });

  it('shifts by the square of the distance, so the shift dominates quickly', () => {
    const iCm = inertiaDisc(1, 0.1);
    expect(parallelAxis(iCm, 1, 0)).toBe(iCm);
    // A metre away, a 10 cm disc's own inertia is 0.5% of the total: this is why the
    // brick on the plank can be treated as a point and the plank cannot.
    expect(ratio(iCm, parallelAxis(iCm, 1, 1))).toBeLessThan(0.01);
  });
});

describe('composite bodies', () => {
  it('finds the centre of mass and the inertia about it', () => {
    const body = composeBody([
      { mass: 1, position: [-3, 0] },
      { mass: 1, position: [3, 0] },
    ]);
    expect(body.mass).toBe(2);
    expect(body.com[0]).toBe(0);
    expect(body.com[1]).toBe(0);
    // Two point masses at ±d: `2md²`, with no shape inertia in sight.
    expect(body.inertia).toBe(18);
  });

  it('agrees with the inertia the parts had about the original origin', () => {
    // The load-bearing consistency check. Composing shifts everything to the centre of
    // mass; shifting the composite back to the origin must undo that exactly, and it
    // only can if both directions use the same theorem.
    const parts = [
      { mass: 1, position: [0, 0], shape: 'rod' as RigidShape, size: 1 },
      { mass: 1, position: [0.5, 0] },
    ];
    const body = composeBody(parts);
    expect(body.com[0]).toBeCloseTo(0.25, 15);
    expect(body.inertia).toBeCloseTo(1 / 12 + 2 * 0.0625, 14);

    const aboutOrigin = compositeInertiaAbout(body, [0, 0]);
    // Directly: the rod about its own centre, plus the point mass at half a metre.
    expect(aboutOrigin).toBeCloseTo(inertiaRod(1, 1) + inertiaPointMass(1, 0.5), 14);
    expect(aboutOrigin).toBeCloseTo(1 / 3, 14);
  });

  it('is minimised about the centre of mass', () => {
    // The parallel axis theorem says the centre of mass is the easiest axis to spin
    // about; every other point costs `md²`.
    const body = composeBody([
      { mass: 3, position: [-0.5, 0] },
      { mass: 1, position: [0.5, 0] },
    ]);
    expect(compositeInertiaAbout(body, body.com)).toBeCloseTo(body.inertia, 14);
    for (const point of [
      [0, 0],
      [1, 0],
      [0, 1],
      [-2, 3],
    ]) {
      expect(compositeInertiaAbout(body, point)).toBeGreaterThan(body.inertia - 1e-15);
    }
  });

  it('takes a shape or an explicit inertia for each part', () => {
    const named = composeBody([{ mass: 2, position: [1, 0], shape: 'disc', size: 0.5 }]);
    const explicit = composeBody([{ mass: 2, position: [1, 0], inertia: inertiaDisc(2, 0.5) }]);
    expect(named.inertia).toBe(explicit.inertia);
    // One part alone: the composite's centre of mass is that part's position, and the
    // inertia is about it, so the offset drops out entirely.
    expect(named.com[0]).toBe(1);
    expect(named.inertia).toBe(inertiaDisc(2, 0.5));
  });

  it('treats a part with neither shape nor inertia as a point mass', () => {
    const body = composeBody([
      { mass: 1, position: [0, 0] },
      { mass: 1, position: [0, 2] },
    ]);
    expect(body.inertia).toBe(2);
  });

  it('adds mass off-axis and gets both effects at once', () => {
    // Balancing Act in two lines: the brick moves the centre of mass *and* raises the
    // inertia, and a scene that modelled only the first would show a plank that tips
    // the right way at the wrong speed.
    const bare = composeBody([{ mass: 1, position: [0, 0], shape: 'rod', size: 2 }]);
    const loaded = composeBody([
      { mass: 1, position: [0, 0], shape: 'rod', size: 2 },
      { mass: 3, position: [-0.5, 0] },
    ]);
    expect(bare.com[0]).toBe(0);
    expect(loaded.com[0]).toBeCloseTo(-0.375, 15);
    expect(compositeInertiaAbout(loaded, [0, 0])).toBeGreaterThan(
      compositeInertiaAbout(bare, [0, 0]),
    );
    // About the fulcrum the sum is simply rod + point, independent of where the centre
    // of mass ended up.
    expect(compositeInertiaAbout(loaded, [0, 0])).toBeCloseTo(
      inertiaRod(1, 2) + inertiaPointMass(3, 0.5),
      13,
    );
  });

  it('rejects the compositions it cannot make sense of', () => {
    expect(() => composeBody([])).toThrow('at least one part');
    expect(() => composeBody([{ mass: 0, position: [0, 0] }])).toThrow('positive finite mass');
    expect(() => composeBody([{ mass: -1, position: [0, 0] }])).toThrow('positive finite mass');
    expect(() => composeBody([{ mass: 1, position: [Number.NaN, 0] }])).toThrow('non-finite');
    expect(() => composeBody([{ mass: 1, position: [0, 0], inertia: -1 }])).toThrow(
      'non-negative finite inertia',
    );
    // A z offset this solver cannot see would contribute the wrong inertia silently.
    expect(() => composeBody([{ mass: 1, position: [0, 0, 1] }])).toThrow('out of plane');
  });
});

describe('torque and the lever', () => {
  it('is the z component of r cross F', () => {
    // A metre to the right, pushed up: counter-clockwise, so positive.
    expect(torque2D(1, 0, 0, 10)).toBe(10);
    // A metre to the left, pushed up: clockwise.
    expect(torque2D(-1, 0, 0, 10)).toBe(-10);
    // A force along the lever does nothing at all — the classic pull-on-the-hinge.
    expect(torque2D(1, 0, 10, 0)).toBe(0);
    expect(torque2D(0, 1, 0, 10)).toBe(0);
  });

  it('is antisymmetric in its two vectors', () => {
    expect(torque2D(2, 3, 5, 7)).toBe(-torque2D(5, 7, 2, 3));
  });

  it('counts only the perpendicular part of the lever', () => {
    expect(leverArm(2, Math.PI / 2)).toBeCloseTo(2, 14);
    expect(leverArm(2, Math.PI / 6)).toBeCloseTo(1, 14);
    // Pulling straight along the spanner achieves nothing.
    expect(leverArm(2, 0)).toBe(0);
  });

  it('agrees between the cross-product form and r F sin theta', () => {
    // A 10 N force 30 degrees off a 2 m lever, written both ways.
    const angle = Math.PI / 6;
    const r = 2;
    const f = 10;
    const cross = torque2D(r, 0, f * Math.cos(angle), f * Math.sin(angle));
    expect(cross).toBeCloseTo(torqueMagnitude(r, f, angle), 12);
    expect(cross).toBeCloseTo(10, 12);
  });

  it('divides torque by inertia and refuses to divide by zero', () => {
    expect(angularAcceleration(10, 4)).toBe(2.5);
    // NaN rather than Infinity: an inertialess body has no rotational degree of
    // freedom at all, and Infinity would propagate into a drawable-looking angle.
    expect(angularAcceleration(10, 0)).toBeNaN();
    expect(angularAcceleration(10, -1)).toBeNaN();
  });

  it('reports angular momentum, energy, and power', () => {
    expect(angularMomentum(0.25, 8)).toBe(2);
    expect(rotationalEnergy(0.25, 8)).toBe(8);
    expect(rotationalPower(2, 3)).toBe(6);
    // Energy is quadratic in ω while momentum is linear: doubling the spin doubles L
    // and quadruples the energy, which is the whole of the ice-skater surprise.
    expect(ratio(angularMomentum(0.25, 16), angularMomentum(0.25, 8))).toBe(2);
    expect(ratio(rotationalEnergy(0.25, 16), rotationalEnergy(0.25, 8))).toBe(4);
  });
});

describe('static equilibrium', () => {
  it('signs a load to the right as clockwise', () => {
    expect(gravitationalTorque(1, 1)).toBeCloseTo(-STANDARD_GRAVITY, 12);
    expect(gravitationalTorque(1, -1)).toBeCloseTo(STANDARD_GRAVITY, 12);
    expect(gravitationalTorque(1, 0)).toBe(-0);
  });

  it('balances three kilograms at one metre against one at three', () => {
    const loads = [
      { mass: 3, distance: -1 },
      { mass: 1, distance: 3 },
    ];
    expect(netLeverTorque(loads)).toBeCloseTo(0, 12);
    expect(isBalanced(loads)).toBeTruthy();
    expect(tipDirection(loads)).toBe(0);
    // And the centre of mass sits over the fulcrum, which is the same statement.
    expect(leverCenterOfMass(loads)).toBeCloseTo(0, 15);
  });

  it('balances the same way on the Moon', () => {
    // A lever balances where the centre of mass is, and that has no g in it. A scene
    // that hard-coded 9.81 into the balance test would quietly break on any other body.
    const loads = [
      { mass: 3, distance: -1 },
      { mass: 1, distance: 3 },
    ];
    expect(isBalanced(loads, 1.625)).toBeTruthy();
    expect(tipDirection(loads, 1.625)).toBe(0);
    const lopsided = [{ mass: 3, distance: -1 }];
    expect(tipDirection(lopsided, STANDARD_GRAVITY)).toBe(tipDirection(lopsided, 1.625));
    // The torque itself does scale with g, even though the verdict does not.
    expect(ratio(netLeverTorque(lopsided, 1.625), netLeverTorque(lopsided))).toBeCloseTo(
      1.625 / STANDARD_GRAVITY,
      12,
    );
  });

  it('tips toward the heavier moment', () => {
    // A weight on the left turns the beam counter-clockwise, dropping the left end.
    expect(tipDirection([{ mass: 3, distance: -1 }])).toBe(1);
    expect(tipDirection([{ mass: 3, distance: 1 }])).toBe(-1);
    expect(
      tipDirection([
        { mass: 3, distance: -1 },
        { mass: 1, distance: 1 },
      ]),
    ).toBe(1);
  });

  it('lets the caller set what balanced means', () => {
    // A torque of 1e-6 N·m is a rounding artefact on a playground see-saw and a real
    // imbalance on a torsion balance, so the tolerance is an argument and not a
    // hidden epsilon.
    const nearly = [{ mass: 1e-7, distance: 1 }];
    expect(tipDirection(nearly, STANDARD_GRAVITY, 1e-3)).toBe(0);
    expect(tipDirection(nearly, STANDARD_GRAVITY, 1e-12)).toBe(-1);
  });

  it('solves for the missing distance and the missing mass', () => {
    const loads = [{ mass: 3, distance: -1 }];
    expect(balancingDistance(loads, 1)).toBe(3);
    expect(balancingMass(loads, 3)).toBe(1);
    // Each answer, put back in, balances the beam.
    expect(isBalanced([...loads, { mass: 1, distance: balancingDistance(loads, 1) }])).toBeTruthy();
    expect(isBalanced([...loads, { mass: balancingMass(loads, 3), distance: 3 }])).toBeTruthy();
  });

  it('says when no positive mass will do', () => {
    // Adding weight to the side that is already down cannot fix it, and reporting a
    // negative mass would let a scene draw an anti-brick.
    expect(balancingMass([{ mass: 3, distance: -1 }], -2)).toBeNaN();
    expect(balancingMass([{ mass: 3, distance: -1 }], 0)).toBeNaN();
    expect(balancingDistance([{ mass: 3, distance: -1 }], 0)).toBeNaN();
    expect(leverCenterOfMass([])).toBeNaN();
  });

  it('splits a symmetric load evenly between two supports', () => {
    const r = supportReactions([{ mass: 10, distance: 0 }], -1, 1);
    expect(r.left).toBeCloseTo(5 * STANDARD_GRAVITY, 10);
    expect(r.right).toBeCloseTo(5 * STANDARD_GRAVITY, 10);
    expect(r.left + r.right).toBeCloseTo(10 * STANDARD_GRAVITY, 10);
  });

  it('holds an asymmetric load in the ratio of its distances, checked from both axes', () => {
    const loads = [{ mass: 10, distance: 0.5 }];
    const r = supportReactions(loads, -1, 1);
    const weight = 10 * STANDARD_GRAVITY;
    expect(r.left + r.right).toBeCloseTo(weight, 10);
    // Moments about the *right* support: the left reaction has a 2 m arm, the load a
    // 0.5 m one. An error in the arm cannot satisfy this and the sum at once.
    expect(r.left * 2).toBeCloseTo(weight * 0.5, 10);
    expect(r.left).toBeCloseTo(0.25 * weight, 10);
    expect(r.right).toBeCloseTo(0.75 * weight, 10);
  });

  it('adds the beams own weight only when it is given as a load', () => {
    // Not implicit: a massless idealisation stays available, and a heavy plank is
    // never counted twice.
    const massless = supportReactions([{ mass: 10, distance: 0.5 }], -1, 1);
    const heavy = supportReactions(
      [
        { mass: 10, distance: 0.5 },
        { mass: 4, distance: 0 },
      ],
      -1,
      1,
    );
    expect(heavy.left - massless.left).toBeCloseTo(2 * STANDARD_GRAVITY, 10);
    expect(heavy.right - massless.right).toBeCloseTo(2 * STANDARD_GRAVITY, 10);
    expect(supportReactions([], -1, 1).left).toBe(0);
  });

  it('reports a negative reaction rather than clamping it', () => {
    // A load past the right support lifts the left end. Clamping to zero would hide
    // the fact that the two-support model has stopped applying.
    const r = supportReactions([{ mass: 10, distance: 2 }], -1, 1);
    expect(r.left).toBeLessThan(0);
    expect(r.left).toBeCloseTo(-5 * STANDARD_GRAVITY, 10);
    expect(r.left + r.right).toBeCloseTo(10 * STANDARD_GRAVITY, 10);
  });

  it('rejects two supports in the same place', () => {
    expect(() => supportReactions([], 1, 1)).toThrow('distinct finite positions');
    expect(() => supportReactions([], 0, Number.POSITIVE_INFINITY)).toThrow(
      'distinct finite positions',
    );
  });
});

describe('angular kinematics', () => {
  it('is self-consistent across its three formulas', () => {
    // ω(t), θ(t), and ω(Δθ) are three views of one constant-α motion. Reaching θ = 12
    // by the second and then asking the third for the speed there has to give what the
    // first says at t = 3.
    const w = angularVelocityAt(1, 2, 3);
    const theta = angleAt(0, 1, 2, 3);
    expect(w).toBe(7);
    expect(theta).toBe(12);
    expect(angularVelocityAfterTurning(1, 2, theta)).toBeCloseTo(w, 12);
  });

  it('reduces to uniform rotation with no acceleration', () => {
    expect(angularVelocityAt(5, 0, 3)).toBe(5);
    expect(angleAt(1, 5, 0, 3)).toBe(16);
    expect(angularVelocityAfterTurning(5, 0, 15)).toBe(5);
    expect(angularVelocityAfterTurning(5, 0, 0)).toBe(5);
  });

  it('signs the swept speed to match the direction of travel', () => {
    expect(angularVelocityAfterTurning(-1, -2, -12)).toBeCloseTo(-7, 12);
    expect(angularVelocityAfterTurning(1, 2, 12)).toBeCloseTo(7, 12);
  });

  it('reports NaN for an angle the body never reaches', () => {
    // Decelerating from 1 rad/s at 2 rad/s², the body stops after a quarter radian.
    // Asking about a full radian has no answer, and clamping would draw a rotation
    // that does not happen.
    expect(angularVelocityAfterTurning(1, -2, 1)).toBeNaN();
    expect(angularVelocityAfterTurning(1, -2, 0.25)).toBeCloseTo(0, 12);
  });

  it('translates between the rim and the axis', () => {
    expect(tangentialSpeed(3, 2)).toBe(6);
    expect(centripetalAcceleration(3, 2)).toBe(18);
    expect(tangentialAcceleration(2, 0.5)).toBe(1);
    // Centripetal is `v²/r` written the other way round.
    expect(centripetalAcceleration(3, 2)).toBeCloseTo(tangentialSpeed(3, 2) ** 2 / 2, 12);
  });
});

describe('angles and revolutions', () => {
  it('wraps into a half-open turn', () => {
    expect(wrapAngle(0)).toBe(0);
    expect(wrapAngle(1)).toBeCloseTo(1, 15);
    expect(wrapAngle(-1)).toBeCloseTo(-1, 15);
    expect(wrapAngle(2 * Math.PI)).toBeCloseTo(0, 14);
    expect(wrapAngle(-2 * Math.PI)).toBeCloseTo(0, 14);
  });

  it('puts a half turn at +pi rather than -pi', () => {
    // Both are the same direction; picking one keeps a label from flickering between
    // "180" and "-180" as a wheel creeps past the top.
    expect(wrapAngle(Math.PI)).toBeCloseTo(Math.PI, 14);
    expect(wrapAngle(-Math.PI)).toBeCloseTo(Math.PI, 14);
    expect(wrapAngle(3 * Math.PI)).toBeCloseTo(Math.PI, 13);
  });

  it('counts whole turns off an unwrapped angle', () => {
    const nineAndABit = 9 * 2 * Math.PI + 0.5;
    expect(revolutions(nineAndABit)).toBeCloseTo(9, 9);
    expect(wrapAngle(nineAndABit)).toBeCloseTo(0.5, 10);
    const backwards = -3 * 2 * Math.PI - 0.5;
    expect(revolutions(backwards)).toBeCloseTo(-3, 9);
    expect(wrapAngle(backwards)).toBeCloseTo(-0.5, 10);
    expect(revolutions(1)).toBe(0);
  });

  it('leaves a non-finite angle alone rather than returning nonsense', () => {
    expect(wrapAngle(Number.NaN)).toBeNaN();
    expect(wrapAngle(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('rolling without slipping', () => {
  it('slows every shape down by its inertia factor', () => {
    const slope = Math.PI / 6;
    const free = STANDARD_GRAVITY * Math.sin(slope);
    // A sliding block gets all of it; a rolling body has to spin up as well.
    expect(rollingAcceleration(slope, 0)).toBeCloseTo(free, 12);
    expect(rollingAcceleration(slope, DISC_INERTIA_FACTOR)).toBeCloseTo((2 / 3) * free, 12);
    expect(rollingAcceleration(slope, HOOP_INERTIA_FACTOR)).toBeCloseTo(0.5 * free, 12);
    expect(rollingAcceleration(slope, SOLID_SPHERE_INERTIA_FACTOR)).toBeCloseTo(
      (5 / 7) * free,
      12,
    );
  });

  it('ranks the race down the ramp', () => {
    // Sphere beats disc beats hoop, at every angle, for every mass and radius — the
    // one result every rolling demonstration is built on.
    const slope = 0.3;
    const sphere = rollingAcceleration(slope, SOLID_SPHERE_INERTIA_FACTOR);
    const disc = rollingAcceleration(slope, DISC_INERTIA_FACTOR);
    const hoop = rollingAcceleration(slope, HOOP_INERTIA_FACTOR);
    expect(sphere).toBeGreaterThan(disc);
    expect(disc).toBeGreaterThan(hoop);
  });

  it('is independent of mass and radius', () => {
    // The factor is dimensionless, so a marble and a cannonball arrive together.
    const slope = 0.4;
    const marble = inertiaFactor(inertiaSolidSphere(0.01, 0.005), 0.01, 0.005);
    const cannonball = inertiaFactor(inertiaSolidSphere(20, 0.1), 20, 0.1);
    expect(rollingAcceleration(slope, marble)).toBeCloseTo(
      rollingAcceleration(slope, cannonball),
      12,
    );
  });

  it('splits the kinetic energy in the same ratio at every speed', () => {
    expect(rollingEnergyFraction(0)).toBe(0);
    expect(rollingEnergyFraction(DISC_INERTIA_FACTOR)).toBeCloseTo(1 / 3, 14);
    expect(rollingEnergyFraction(HOOP_INERTIA_FACTOR)).toBe(0.5);
    expect(rollingEnergyFraction(SOLID_SPHERE_INERTIA_FACTOR)).toBeCloseTo(2 / 7, 14);
    expect(rollingEnergyFraction(-1)).toBeNaN();
  });

  it('conserves energy down a drop, split between sliding and spinning', () => {
    // The independent check on the pair: `½v²` has to be the translational share of
    // `gh`, with the rest in the spin.
    const h = 1;
    const k = DISC_INERTIA_FACTOR;
    const v = rollingSpeedAfterDrop(h, k);
    expect(v).toBeCloseTo(3.6160107, 6);
    const translational = 0.5 * v * v;
    const total = STANDARD_GRAVITY * h;
    expect(ratio(translational, total)).toBeCloseTo(1 - rollingEnergyFraction(k), 12);
    // A hoop keeps half its energy in the rim and arrives measurably slower.
    expect(rollingSpeedAfterDrop(h, HOOP_INERTIA_FACTOR)).toBeLessThan(v);
    expect(rollingSpeedAfterDrop(0, k)).toBe(0);
    expect(rollingSpeedAfterDrop(-1, k)).toBeNaN();
  });

  it('says how much grip rolling needs', () => {
    // A hoop needs twice the friction a solid sphere does on the same slope, which is
    // why the hoop is the one that slips first.
    expect(rollingFrictionRequired(Math.PI / 4, DISC_INERTIA_FACTOR)).toBeCloseTo(1 / 3, 12);
    expect(rollingFrictionRequired(Math.PI / 4, HOOP_INERTIA_FACTOR)).toBeCloseTo(0.5, 12);
    expect(rollingFrictionRequired(Math.PI / 4, SOLID_SPHERE_INERTIA_FACTOR)).toBeCloseTo(
      2 / 7,
      12,
    );
    // A flat surface needs none, and a sliding block needs none either.
    expect(rollingFrictionRequired(0, DISC_INERTIA_FACTOR)).toBe(0);
    expect(rollingFrictionRequired(Math.PI / 4, 0)).toBe(0);
  });
});

describe('angular momentum exchange', () => {
  it('speeds the skater up when they pull their arms in', () => {
    expect(spinAfterInertiaChange(4, 2, 1)).toBe(8);
    // L is what is conserved, not ω.
    expect(angularMomentum(1, spinAfterInertiaChange(4, 2, 1))).toBe(angularMomentum(4, 2));
    expect(spinAfterInertiaChange(4, 2, 0)).toBeNaN();
  });

  it('raises the energy when it does, and says by how much', () => {
    // The energy goes *up*, and that is correct physics: the skater does work pulling
    // their arms in. A conservation badge that flagged this would be flagging the
    // demonstration itself, so the ratio is exposed to be subtracted.
    const before = rotationalEnergy(4, 2);
    const after = energyAfterInertiaChange(4, 2, 1);
    expect(before).toBe(8);
    expect(after).toBe(32);
    expect(ratio(after, before)).toBeCloseTo(4, 12);
    expect(ratio(after, before)).toBeCloseTo(4 / 1, 12);
    // Letting the arms back out returns exactly the energy that was put in.
    expect(energyAfterInertiaChange(1, 8, 4)).toBeCloseTo(before, 12);
    expect(energyAfterInertiaChange(4, 2, 0)).toBeNaN();
  });

  it('shares out momentum when two bodies clutch together', () => {
    const w = clutchAngularVelocity(2, 10, 3, 0);
    expect(w).toBe(4);
    // Momentum in equals momentum out.
    expect(angularMomentum(5, w)).toBeCloseTo(angularMomentum(2, 10) + angularMomentum(3, 0), 12);
    // Counter-rotating wheels of equal momentum stop dead.
    expect(clutchAngularVelocity(2, 5, 2, -5)).toBe(0);
    expect(clutchAngularVelocity(0, 1, 0, 1)).toBeNaN();
  });

  it('loses energy in the clutch, and only in the clutch', () => {
    const loss = clutchEnergyLoss(2, 10, 3, 0);
    expect(loss).toBeCloseTo(60, 10);
    // The reduced-inertia form: `½·I₁I₂/(I₁+I₂)·Δω²`. Two derivations, one number.
    expect(loss).toBeCloseTo(0.5 * ((2 * 3) / 5) * 100, 10);
    // Already matched speeds lose nothing.
    expect(clutchEnergyLoss(2, 7, 3, 7)).toBeCloseTo(0, 12);
    expect(clutchEnergyLoss(2, 5, 3, -5)).toBeGreaterThan(0);
  });
});

describe('body construction and frames', () => {
  it('builds from a mass and a shape or an explicit inertia', () => {
    const named = makeRigidBody({ mass: 2, shape: 'disc', size: 0.5 });
    expect(named.inertia).toBe(inertiaDisc(2, 0.5));
    expect(named.mass).toBe(2);
    expect(named.x).toBe(0);
    expect(named.angle).toBe(0);
    expect(named.comOffset[0]).toBe(0);
    const explicit = makeRigidBody({ mass: 2, inertia: 0.25 });
    expect(explicit.inertia).toBe(0.25);
    expect(rigidBodyIsFinite(explicit)).toBeTruthy();
  });

  it('places the body frames origin, not the centre of mass', () => {
    // So that adding a brick to a plank does not teleport the plank. The centre of
    // mass moves; the fulcrum the scene drew stays where it was put.
    const state = makeRigidBody({
      parts: [
        { mass: 1, position: [0, 0], shape: 'rod', size: 1 },
        { mass: 1, position: [0.5, 0] },
      ],
      position: [3, 4],
    });
    expect(state.comOffset[0]).toBeCloseTo(0.25, 15);
    expect(state.x).toBeCloseTo(3.25, 14);
    expect(state.y).toBeCloseTo(4, 14);
    const [ox, oy] = bodyToWorld(state, [0, 0]);
    expect(ox).toBeCloseTo(3, 13);
    expect(oy).toBeCloseTo(4, 13);
  });

  it('rotates the offset when the body starts turned', () => {
    const state = makeRigidBody({
      parts: [
        { mass: 1, position: [0, 0], shape: 'rod', size: 1 },
        { mass: 1, position: [0.5, 0] },
      ],
      position: [3, 4],
      angle: Math.PI / 2,
    });
    // A quarter turn sends the +x offset to +y.
    expect(state.x).toBeCloseTo(3, 13);
    expect(state.y).toBeCloseTo(4.25, 13);
    const [ox, oy] = bodyToWorld(state, [0, 0]);
    expect(ox).toBeCloseTo(3, 13);
    expect(oy).toBeCloseTo(4, 13);
  });

  it('round-trips between the body frame and the world', () => {
    const state = makeRigidBody({
      parts: [
        { mass: 1, position: [0, 0], shape: 'rod', size: 1 },
        { mass: 3, position: [0.5, 0.2] },
      ],
      position: [-2, 7],
      angle: 1.3,
    });
    for (const point of [
      [0, 0],
      [0.5, 0.2],
      [-1, 4],
    ]) {
      const [wx, wy] = bodyToWorld(state, point);
      const [bx, by] = worldToBody(state, [wx, wy]);
      expect(bx).toBeCloseTo(point[0], 12);
      expect(by).toBeCloseTo(point[1], 12);
    }
    // Distances are preserved, because the map is a rotation and a shift.
    const [ax, ay] = bodyToWorld(state, [0, 0]);
    const [bx2, by2] = bodyToWorld(state, [1, 0]);
    expect(Math.hypot(bx2 - ax, by2 - ay)).toBeCloseTo(1, 12);
  });

  it('gives every attached point its rigid velocity', () => {
    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 2 });
    // Pure spin about the origin: a point on +x moves in +y at ωr.
    expect(pointVelocity(state, [1, 0])[0]).toBeCloseTo(0, 14);
    expect(pointVelocity(state, [1, 0])[1]).toBeCloseTo(2, 14);
    expect(pointVelocity(state, [0, 1])[0]).toBeCloseTo(-2, 14);
    // The centre of mass itself is the one point the spin does not move.
    expect(pointVelocity(state, [0, 0])[0]).toBe(0);
    expect(pointVelocity(state, [0, 0])[1]).toBe(0);
    // Add a translation and every point picks it up.
    state.vx = 5;
    expect(pointVelocity(state, [1, 0])[0]).toBeCloseTo(5, 14);
    expect(pointVelocity(state, [0, 1])[0]).toBeCloseTo(3, 14);
  });

  it('splits the kinetic energy into sliding and spinning', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25, velocity: [3, 4], angularVelocity: 8 });
    expect(translationalEnergy(state)).toBe(25);
    expect(rotationalEnergy(state.inertia, state.angularVelocity)).toBe(8);
    expect(rigidKineticEnergy(state)).toBe(33);
    state.y = 2;
    expect(rigidPotentialEnergy(state)).toBeCloseTo(2 * STANDARD_GRAVITY * 2, 12);
    expect(rigidTotalEnergy(state)).toBeCloseTo(33 + 4 * STANDARD_GRAVITY, 12);
    // Zero gravity leaves the datum out of it entirely.
    expect(rigidTotalEnergy(state, 0)).toBe(33);
  });

  it('takes angular momentum about any point', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25, position: [0, 3], velocity: [5, 0] });
    // Passing to the right above the origin is clockwise, so negative.
    expect(rigidAngularMomentumAbout(state, [0, 0])).toBe(-30);
    // And it stays constant as the body travels: no torque about the origin, because
    // the momentum's line of action never moves.
    state.x = 10;
    expect(rigidAngularMomentumAbout(state, [0, 0])).toBe(-30);
    // About a point on its own line of action there is none at all.
    expect(rigidAngularMomentumAbout(state, [4, 3])).toBe(0);
    // Spin adds on top, independent of the point.
    state.angularVelocity = 8;
    expect(rigidAngularMomentumAbout(state, [4, 3])).toBe(2);
  });

  it('shifts the inertia to any axis, and to none', () => {
    const state = makeRigidBody({ mass: 3, inertia: 0.5, position: [1, 0] });
    expect(rigidInertiaAbout(state)).toBe(0.5);
    expect(rigidInertiaAbout(state, [1, 0])).toBe(0.5);
    expect(rigidInertiaAbout(state, [0, 0])).toBeCloseTo(3.5, 13);
    expect(rigidInertiaAbout(state, [1, 2])).toBeCloseTo(0.5 + 3 * 4, 13);
  });

  it('clones without sharing the offset array', () => {
    const state = makeRigidBody({ parts: [{ mass: 1, position: [1, 2] }] });
    const copy = cloneRigidBody(state);
    copy.comOffset[0] = 99;
    copy.angle = 1;
    expect(state.comOffset[0]).toBe(1);
    expect(state.angle).toBe(0);
  });

  it('spots a state that has gone non-finite', () => {
    const state = makeRigidBody({ mass: 1, inertia: 1 });
    expect(rigidBodyIsFinite(state)).toBeTruthy();
    state.angularVelocity = Number.POSITIVE_INFINITY;
    expect(rigidBodyIsFinite(state)).toBeFalsy();
  });

  it('rejects the bodies it cannot build', () => {
    expect(() => makeRigidBody({})).toThrow('either parts or a mass');
    expect(() => makeRigidBody({ mass: 0, inertia: 1 })).toThrow('positive finite mass');
    expect(() => makeRigidBody({ mass: Number.NaN, inertia: 1 })).toThrow('positive finite mass');
    expect(() => makeRigidBody({ mass: 1 })).toThrow('an inertia or a shape');
    expect(() => makeRigidBody({ mass: 1, inertia: -1 })).toThrow('non-negative finite inertia');
    // Both at once is ambiguous: which one wins would be a coin toss the caller loses.
    expect(() => makeRigidBody({ parts: [{ mass: 1, position: [0, 0] }], mass: 2 })).toThrow(
      'either parts or a single mass',
    );
    expect(() => makeRigidBody({ mass: 1, inertia: 1, angle: Number.NaN })).toThrow(
      'must be finite',
    );
    expect(() =>
      makeRigidBody({ mass: 1, inertia: 1, angularVelocity: Number.POSITIVE_INFINITY }),
    ).toThrow('must be finite');
    // Out-of-plane motion would leave the plane and stop interacting with anything.
    expect(() => makeRigidBody({ mass: 1, inertia: 1, position: [0, 0, 1] })).toThrow(
      'out-of-plane',
    );
    expect(() => makeRigidBody({ mass: 1, inertia: 1, velocity: [0, 0, 1] })).toThrow(
      'out-of-plane',
    );
    expect(() => makeRigidBody({ mass: 1, inertia: 1, position: [Number.NaN, 0] })).toThrow(
      'position must be finite',
    );
  });
});

describe('impulses', () => {
  it('splits an off-centre hit between velocity and spin', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25 });
    // A 1 N·s upward impulse half a metre to the right of the centre of mass.
    applyImpulseAtPoint(state, [0.5, 0], [0, 1]);
    expect(state.vy).toBe(0.5);
    expect(state.angularVelocity).toBe(2);
    expect(state.vx).toBe(0);
  });

  it('gives a hit through the centre of mass no spin at all', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25 });
    applyImpulseAtPoint(state, [0, 0], [0, 1]);
    expect(state.vy).toBe(0.5);
    expect(state.angularVelocity).toBe(0);
    // And a hit along the line through the centre is the same, however far out it is.
    applyImpulseAtPoint(state, [3, 0], [1, 0]);
    expect(state.angularVelocity).toBe(0);
    expect(state.vx).toBe(0.5);
  });

  it('uses the inertia about the pivot when there is one', () => {
    // The axle absorbs whatever linear impulse it must, so only the moment survives —
    // divided by the inertia about the *pivot*. Dividing by the centre-of-mass value
    // instead would make a tap near the axle spin the plank as hard as one at the tip.
    const state = simplePendulum(-Math.PI / 2, 1);
    expect(state.x).toBeCloseTo(-1, 13);
    // Reposition to the +x arm so the geometry is easy to read.
    const arm = makeRigidBody({ mass: 1, inertia: 0, position: [1, 0], angle: 0 });
    const inertiaAboutPivot = rigidInertiaAbout(arm, [0, 0]);
    expect(inertiaAboutPivot).toBe(1);
    applyImpulseAtPoint(arm, [2, 0], [0, 1], [0, 0]);
    expect(arm.angularVelocity).toBeCloseTo(2, 13);
    // The centre of mass velocity is derived from the spin, not integrated separately.
    expect(arm.vy).toBeCloseTo(2, 13);
    expect(arm.vx).toBeCloseTo(0, 13);
  });

  it('makes a hit near the axle four times weaker than one twice as far out', () => {
    const near = makeRigidBody({ mass: 1, inertia: 0, position: [1, 0] });
    const far = makeRigidBody({ mass: 1, inertia: 0, position: [1, 0] });
    applyImpulseAtPoint(near, [0.5, 0], [0, 1], [0, 0]);
    applyImpulseAtPoint(far, [2, 0], [0, 1], [0, 0]);
    expect(ratio(far.angularVelocity, near.angularVelocity)).toBeCloseTo(4, 12);
  });

  it('refuses a pivoted impulse on a body with no inertia about that pivot', () => {
    const state = makeRigidBody({ mass: 1, inertia: 0 });
    expect(() => applyImpulseAtPoint(state, [1, 0], [0, 1], [0, 0])).toThrow('positive inertia');
  });

  it('rewrites the velocity of a pivoted body from its spin alone', () => {
    const state = makeRigidBody({ mass: 1, inertia: 0.1, position: [2, 0], angularVelocity: 3 });
    state.vx = 99;
    state.vy = -99;
    syncPivotedPose(state, [0, 0]);
    // `v = ω × r`: on the +x arm that is straight up at ωr.
    expect(state.vx).toBe(-0);
    expect(state.vy).toBe(6);
  });
});

describe('the solver: free rotation', () => {
  it('leaves an untorqued spin exactly alone', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25, angularVelocity: 3 });
    const solver = new RigidBodySolver({ gravity: 0 });
    for (let i = 0; i < 500; i++) solver.step(state, 1e-3);
    // Bit-exact, not close: with no torque the kick adds exactly zero, so any drift
    // here would be a bug in the integrator rather than rounding in the physics.
    expect(state.angularVelocity).toBe(3);
    expect(solver.diagnostics.angularMomentum).toBe(0.75);
    expect(state.angle).toBeCloseTo(1.5, 10);
    expect(solver.diagnostics.steps).toBe(500);
    expect(solver.diagnostics.time).toBeCloseTo(0.5, 12);
  });

  it('is exact under a constant torque, because Verlet is exact for constant acceleration', () => {
    // ω' = ω + ½αh, θ += ω'h, ω' += ½αh reproduces `θ₀ + ω₀t + ½αt²` term for term.
    const state = makeRigidBody({ mass: 2, inertia: inertiaDisc(2, 0.5) });
    expect(state.inertia).toBe(0.25);
    const solver = new RigidBodySolver({ gravity: 0, appliedTorque: 0.5 });
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    expect(solver.diagnostics.angularAcceleration).toBeCloseTo(2, 12);
    expect(ratio(state.angularVelocity, angularVelocityAt(0, 2, 1))).toBeCloseTo(1, 12);
    expect(ratio(state.angle, angleAt(0, 0, 2, 1))).toBeCloseTo(1, 11);
    expect(solver.diagnostics.substeps).toBe(1);
  });

  it('accounts for the work the applied torque did', () => {
    const state = makeRigidBody({ mass: 2, inertia: 0.25 });
    const solver = new RigidBodySolver({ gravity: 0, appliedTorque: 0.5 });
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    // All of it went into the spin, because nothing else was there to take it.
    expect(solver.diagnostics.appliedWork).toBeCloseTo(rotationalEnergy(0.25, 2), 10);
    expect(solver.diagnostics.appliedWork).toBeCloseTo(0.5, 10);
  });

  it('carries a free body along a parabola while it spins', () => {
    const state = makeRigidBody({ mass: 3, inertia: 0.2, velocity: [4, 5], angularVelocity: 7 });
    const solver = new RigidBodySolver({});
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    // Gravity acts at the centre of mass, so it cannot change the spin at all.
    expect(state.angularVelocity).toBe(7);
    expect(state.x).toBeCloseTo(4, 10);
    expect(state.y).toBeCloseTo(5 - 0.5 * STANDARD_GRAVITY, 8);
    expect(state.vy).toBeCloseTo(5 - STANDARD_GRAVITY, 10);
    expect(solver.diagnostics.revolutions).toBe(1);
  });

  it('reports the wrapped angle for display and keeps the unwrapped one in the state', () => {
    const state = makeRigidBody({ mass: 1, inertia: 1, angularVelocity: 20 });
    const solver = new RigidBodySolver({ gravity: 0, maxAngleStep: 1 });
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    // Twenty radians is a bit over three turns.
    expect(state.angle).toBeCloseTo(20, 9);
    expect(solver.diagnostics.revolutions).toBe(3);
    expect(solver.diagnostics.angle).toBeCloseTo(20 - 3 * 2 * Math.PI, 8);
    expect(Math.abs(solver.diagnostics.angle)).toBeLessThan(Math.PI);
  });

  it('sub-cycles a step too coarse for the spin, up to its ceiling', () => {
    const fast = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 100 });
    // 100 rad/s across 10 ms is a full radian, fifty times the default limit.
    const capped = new RigidBodySolver({ gravity: 0 });
    capped.step(fast, 0.01);
    expect(capped.diagnostics.substeps).toBe(8);

    const roomy = new RigidBodySolver({ gravity: 0, maxSubsteps: 64 });
    roomy.step(makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 100 }), 0.01);
    expect(roomy.diagnostics.substeps).toBe(50);

    // A step inside the limit is not divided at all.
    const slow = new RigidBodySolver({ gravity: 0 });
    slow.step(makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 1 }), 0.01);
    expect(slow.diagnostics.substeps).toBe(1);
  });

  it('treats a zero step as a measurement and a non-finite one as an error', () => {
    const state = rodPendulum(Math.PI / 2);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    solver.step(state, 0);
    // Held horizontal, the whole weight acts through a half-metre arm.
    expect(solver.diagnostics.torque).toBeCloseTo(-0.5 * STANDARD_GRAVITY, 10);
    expect(solver.diagnostics.angularAcceleration).toBeCloseTo(-1.5 * STANDARD_GRAVITY, 9);
    expect(solver.diagnostics.steps).toBe(0);
    expect(solver.diagnostics.substeps).toBe(0);
    expect(state.angularVelocity).toBe(0);
    expect(state.angle).toBe(Math.PI / 2);
    // There is no smaller step to fall back to for a non-finite dt, and letting it
    // through fills the state with NaN one step later.
    expect(() => solver.step(state, Number.NaN)).toThrow('dt must be finite');
    expect(() => solver.step(state, Number.POSITIVE_INFINITY)).toThrow('dt must be finite');
  });

  it('refuses to step a body with no rotational degree of freedom', () => {
    // Dividing by a zero inertia would fill the state with NaN one step later, which
    // reads as a rendering bug rather than a modelling one.
    const point = makeRigidBody({ mass: 1, inertia: 0 });
    const solver = new RigidBodySolver({ gravity: 0 });
    expect(() => solver.step(point, 1e-3)).toThrow('inertia about the axis is zero');
    // A pivot offset gives it one, through the parallel axis theorem.
    const offset = makeRigidBody({ mass: 1, inertia: 0, position: [1, 0] });
    const pivoted = new RigidBodySolver({ gravity: 0, pivot: [0, 0] });
    expect(() => pivoted.step(offset, 1e-3)).not.toThrow();
  });

  it('refuses to step a state that has already gone non-finite', () => {
    const state = makeRigidBody({ mass: 1, inertia: 1 });
    state.angularVelocity = Number.NaN;
    const solver = new RigidBodySolver({ gravity: 0 });
    expect(() => solver.step(state, 1e-3)).toThrow('not finite');
  });

  it('rejects the configurations it cannot honour', () => {
    expect(() => new RigidBodySolver({ gravity: Number.NaN })).toThrow('gravity must be finite');
    expect(() => new RigidBodySolver({ appliedTorque: Number.NaN })).toThrow(
      'appliedTorque must be finite',
    );
    expect(() => new RigidBodySolver({ angularDamping: -1 })).toThrow('angularDamping');
    expect(() => new RigidBodySolver({ axleFriction: -1 })).toThrow('axleFriction');
    expect(() => new RigidBodySolver({ maxAngleStep: 0 })).toThrow('maxAngleStep');
    expect(() => new RigidBodySolver({ maxAngleStep: -1 })).toThrow('maxAngleStep');
    expect(() => new RigidBodySolver({ maxSubsteps: 0 })).toThrow('maxSubsteps');
    expect(() => new RigidBodySolver({ maxSubsteps: 2.5 })).toThrow('maxSubsteps');
    expect(() => new RigidBodySolver({ pivot: [Number.NaN, 0] })).toThrow('finite point');
  });

  it('runs a whole simulation in one call, identically', () => {
    const oneShot = makeRigidBody({ mass: 2, inertia: 0.25, angularVelocity: 1 });
    const stepped = makeRigidBody({ mass: 2, inertia: 0.25, angularVelocity: 1 });
    const diagnostics = simulateRigidBody(oneShot, { gravity: 0, appliedTorque: 0.1 }, 1e-3, 400);
    const solver = new RigidBodySolver({ gravity: 0, appliedTorque: 0.1 });
    for (let i = 0; i < 400; i++) solver.step(stepped, 1e-3);
    // Same code path, same order of operations, so bit-exact rather than close.
    expect(oneShot.angle).toBe(stepped.angle);
    expect(oneShot.angularVelocity).toBe(stepped.angularVelocity);
    expect(diagnostics.steps).toBe(400);
    expect(() => simulateRigidBody(oneShot, {}, 1e-3, -1)).toThrow('non-negative integer');
    expect(() => simulateRigidBody(oneShot, {}, 1e-3, 1.5)).toThrow('non-negative integer');
  });
});

describe('the solver: the physical pendulum', () => {
  it('knows the period a rod pivoted at its end should have', () => {
    const state = rodPendulum(0.02);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    solver.step(state, 0);
    // I about the end, straight from the parallel axis theorem.
    expect(solver.inertiaAboutAxis(state)).toBeCloseTo(inertiaRodAboutEnd(1, 1), 12);
    expect(solver.pivotDistance(state)).toBeCloseTo(0.5, 13);
    // `2π√(I/Mgd)` = `2π√(2L/3g)`.
    expect(solver.pendulumPeriod(state)).toBeCloseTo(ROD_PERIOD, 12);
    expect(ROD_PERIOD).toBeCloseTo(1.638226, 5);
  });

  it('measures that period out of the integrated swing', () => {
    // The load-bearing test of the whole module: a closed-form period, found by
    // watching zero crossings of a trajectory nothing analytic went into.
    const measured = measureSwingPeriod(rodPendulum(0.02), 1e-4);
    // At 0.02 rad the anharmonic correction is θ₀²/16 = 2.5e-5, so the small-angle
    // formula is good to about that and the tolerance is set just outside it.
    expect(ratio(measured, ROD_PERIOD)).toBeCloseTo(1, 3);
    expect(Math.abs(ratio(measured, ROD_PERIOD) - 1)).toBeLessThan(2e-4);
  });

  it('finds the anharmonic lengthening at larger amplitude', () => {
    // A second, independent prediction from the same measurement:
    // `T/T₀ = 1 + θ₀²/16 + 11θ₀⁴/3072 + …`, which is 1.0663 at one radian.
    const measured = measureSwingPeriod(rodPendulum(1), 1e-4);
    const series = 1 + 1 / 16 + 11 / 3072 + 173 / 737280;
    expect(series).toBeCloseTo(1.0663, 4);
    expect(ratio(measured, ROD_PERIOD)).toBeCloseTo(series, 3);
    // And the trend is monotone: a wider swing is always a slower one.
    const wide = measureSwingPeriod(rodPendulum(2), 1e-4);
    expect(wide).toBeGreaterThan(measured);
    expect(measured).toBeGreaterThan(measureSwingPeriod(rodPendulum(0.02), 1e-4));
  });

  it('gives two very different bodies the same period', () => {
    // A rod pivoted at its end swings like a bob on two thirds of its length. The
    // equivalent length is `I_p/Md`, and this is the check that both routes agree.
    const rod = rodPendulum(0.05, 1, 1);
    const rodSolver = new RigidBodySolver({ pivot: [0, 0] });
    rodSolver.step(rod, 0);
    const equivalentLength = rodSolver.inertiaAboutAxis(rod) / (rod.mass * 0.5);
    expect(equivalentLength).toBeCloseTo(2 / 3, 12);

    const bob = simplePendulum(0.05, equivalentLength, 1);
    const bobSolver = new RigidBodySolver({ pivot: [0, 0] });
    bobSolver.step(bob, 0);
    expect(bobSolver.pendulumPeriod(bob)).toBeCloseTo(rodSolver.pendulumPeriod(rod), 12);
    expect(measureSwingPeriod(rodPendulum(0.05, 1, 1), 1e-4)).toBeCloseTo(
      measureSwingPeriod(simplePendulum(0.05, 2 / 3, 1), 1e-4),
      5,
    );
  });

  it('does not care how heavy the pendulum is', () => {
    // Mass cancels between the restoring torque and the inertia, so a lead rod and a
    // balsa one keep the same time.
    const light = new RigidBodySolver({ pivot: [0, 0] });
    const heavy = new RigidBodySolver({ pivot: [0, 0] });
    const a = rodPendulum(0.05, 1, 0.01);
    const b = rodPendulum(0.05, 1, 100);
    light.step(a, 0);
    heavy.step(b, 0);
    expect(light.pendulumPeriod(a)).toBeCloseTo(heavy.pendulumPeriod(b), 12);
    expect(light.pendulumPeriod(a)).toBeCloseTo(ROD_PERIOD, 12);
    // It does care how long: period goes as √L, so four times the length is twice
    // the period.
    const longer = rodPendulum(0.05, 4, 1);
    const longSolver = new RigidBodySolver({ pivot: [0, 0] });
    longSolver.step(longer, 0);
    expect(ratio(longSolver.pendulumPeriod(longer), ROD_PERIOD)).toBeCloseTo(2, 12);
  });

  it('reports an infinite period when nothing restores it', () => {
    const free = makeRigidBody({ mass: 1, inertia: 1 });
    expect(new RigidBodySolver({}).pendulumPeriod(free)).toBe(Number.POSITIVE_INFINITY);
    // Balanced on its own centre of mass, and in free fall, there is no swing either.
    const balanced = makeRigidBody({ mass: 1, inertia: 1 });
    expect(new RigidBodySolver({ pivot: [0, 0] }).pendulumPeriod(balanced)).toBe(
      Number.POSITIVE_INFINITY,
    );
    const weightless = rodPendulum(0.5);
    expect(new RigidBodySolver({ pivot: [0, 0], gravity: 0 }).pendulumPeriod(weightless)).toBe(
      Number.POSITIVE_INFINITY,
    );
  });

  it('conserves energy across a wide swing', () => {
    const { worst, substeps, start } = energyExcursion(rodPendulum(1), 1e-3, 2000);
    // The swing exchanges `Mgd(1 − cos θ₀)` = 2.254 J between height and spin, so the
    // excursion is measured against a real energy scale rather than against zero.
    const scale = STANDARD_GRAVITY * 0.5 * (1 - Math.cos(1));
    expect(scale).toBeCloseTo(2.254, 3);
    expect(worst / scale).toBeLessThan(1e-4);
    expect(start).toBeLessThan(0);
    expect(substeps).toBe(1);
  });

  it('quarters that energy error when the step is halved', () => {
    // Velocity Verlet is second order, so this ratio is the one number that says the
    // integrator is the one it claims to be rather than a dressed-up Euler.
    const coarse = energyExcursion(rodPendulum(1), 2e-3, 1000);
    const fine = energyExcursion(rodPendulum(1), 1e-3, 2000);
    expect(coarse.worst).toBeGreaterThan(0);
    expect(fine.worst).toBeGreaterThan(0);
    expect(ratio(coarse.worst, fine.worst)).toBeGreaterThan(3);
    expect(ratio(coarse.worst, fine.worst)).toBeLessThan(6);
    // Neither run leaned on sub-cycling to get there.
    expect(coarse.substeps).toBe(1);
    expect(fine.substeps).toBe(1);
  });

  it('keeps the centre of mass on its circle for a long run', () => {
    // The pivoted body has one degree of freedom, and the position is derived from it
    // every step. Integrating x and y separately would let the body walk off its axle.
    const state = rodPendulum(1.2);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    let worst = 0;
    for (let i = 0; i < 5000; i++) {
      solver.step(state, 1e-3);
      worst = Math.max(worst, Math.abs(Math.hypot(state.x, state.y) - 0.5));
    }
    expect(worst).toBeLessThan(1e-15);
  });

  it('agrees with Koenigs theorem every step of the way', () => {
    // `½Mv² + ½I_cm ω²` and `½I_pivot ω²` are the same energy written two ways, so a
    // scene may read either. If the derived velocity were wrong they would diverge.
    const state = rodPendulum(1.2);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    for (let i = 0; i < 400; i++) {
      solver.step(state, 1e-3);
      const aboutPivot = rotationalEnergy(solver.inertiaAboutAxis(state), state.angularVelocity);
      expect(ratio(rigidKineticEnergy(state), aboutPivot)).toBeCloseTo(1, 11);
    }
  });

  it('turns the fastest at the bottom, at the speed energy says', () => {
    // Released from θ₀, all of `Mgd(1 − cos θ₀)` is in the spin at the bottom:
    // `ω = √(2Mgd(1 − cos θ₀)/I_p)`.
    const amplitude = 1;
    const state = rodPendulum(amplitude);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    let fastest = 0;
    // The bottom is a quarter period away — about 0.44 s at this amplitude — so the run
    // has to be long enough to actually get there before the maximum means anything.
    for (let i = 0; i < 6000; i++) {
      solver.step(state, 1e-4);
      fastest = Math.max(fastest, Math.abs(state.angularVelocity));
    }
    const predicted = Math.sqrt(
      (2 * 1 * STANDARD_GRAVITY * 0.5 * (1 - Math.cos(amplitude))) / (1 / 3),
    );
    expect(predicted).toBeCloseTo(3.678, 3);
    expect(ratio(fastest, predicted)).toBeCloseTo(1, 6);
  });

  it('rebinds its pivot geometry after a reset', () => {
    // The offset is captured once so rounding cannot walk the body off its axle, which
    // means a reset has to release it or a re-placed body snaps back to the old radius.
    const state = rodPendulum(0.3);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    for (let i = 0; i < 100; i++) solver.step(state, 1e-3);
    expect(Math.hypot(state.x, state.y)).toBeCloseTo(0.5, 12);

    solver.reset();
    expect(solver.diagnostics.steps).toBe(0);
    expect(solver.diagnostics.time).toBe(0);
    const closer = rodPendulum(0.3, 0.5);
    for (let i = 0; i < 100; i++) solver.step(closer, 1e-3);
    expect(Math.hypot(closer.x, closer.y)).toBeCloseTo(0.25, 12);

    // Without the reset the cached offset wins, which is the behaviour that makes the
    // long run stable — and exactly why reset must clear it.
    const stale = new RigidBodySolver({ pivot: [0, 0] });
    stale.step(rodPendulum(0.3, 1), 1e-3);
    const moved = rodPendulum(0.3, 0.5);
    stale.step(moved, 1e-3);
    expect(Math.hypot(moved.x, moved.y)).toBeCloseTo(0.5, 3);
  });
});

describe('the solver: dissipation', () => {
  it('damps a spin down the exponential it should', () => {
    // `Iω̇ = −cω` integrates to `ω₀e^(−ct/I)`, and composing one exponential per step
    // reproduces it exactly rather than approximately.
    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 4 });
    const solver = new RigidBodySolver({ gravity: 0, angularDamping: 0.05 });
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    const predicted = 4 * Math.exp((-0.05 * 1) / 0.25);
    expect(predicted).toBeCloseTo(3.2749230, 6);
    expect(ratio(state.angularVelocity, predicted)).toBeCloseTo(1, 12);
  });

  it('closes its books to ten digits', () => {
    // The reason dissipation is a separate operator with a work report: a conservation
    // badge can subtract it and still watch a constant.
    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 4 });
    const solver = new RigidBodySolver({ gravity: 0, angularDamping: 0.05 });
    solver.step(state, 0);
    const start = solver.diagnostics.totalEnergy;
    expect(start).toBe(2);
    for (let i = 0; i < 1000; i++) {
      solver.step(state, 1e-3);
      expect(
        ratio(solver.diagnostics.totalEnergy + solver.diagnostics.dissipatedEnergy, start),
      ).toBeCloseTo(1, 10);
    }
    expect(solver.diagnostics.dissipatedEnergy).toBeCloseTo(0.65935992, 7);
    expect(solver.diagnostics.dissipatedEnergy).toBeGreaterThan(0);
  });

  it('never lets damping reverse the spin, however coarse the step', () => {
    // The whole reason for the exponential. Explicitly, `ω − (c/I)ω·dt` with these
    // numbers is enormously negative: a braking wheel spinning up, backwards.
    const explicit = 5 - (1e6 / 0.25) * 5 * 0.01;
    expect(explicit).toBeLessThan(-100000);

    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 5 });
    const solver = new RigidBodySolver({ gravity: 0, angularDamping: 1e6 });
    for (let i = 0; i < 10; i++) solver.step(state, 0.01);
    expect(state.angularVelocity).toBeGreaterThanOrEqual(0);
    expect(state.angularVelocity).toBeLessThan(1e-12);
    expect(rigidBodyIsFinite(state)).toBeTruthy();
    // And the energy it removed is all of it, not more.
    expect(solver.diagnostics.dissipatedEnergy).toBeCloseTo(rotationalEnergy(0.25, 5), 10);
  });

  it('damps in the same direction whichever way the body turns', () => {
    const forward = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 4 });
    const backward = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: -4 });
    const a = new RigidBodySolver({ gravity: 0, angularDamping: 0.05 });
    const b = new RigidBodySolver({ gravity: 0, angularDamping: 0.05 });
    for (let i = 0; i < 500; i++) {
      a.step(forward, 1e-3);
      b.step(backward, 1e-3);
    }
    expect(forward.angularVelocity).toBe(-backward.angularVelocity);
    expect(a.diagnostics.dissipatedEnergy).toBeCloseTo(b.diagnostics.dissipatedEnergy, 12);
  });

  it('stops a wheel dead under axle friction and leaves it stopped', () => {
    // The failure this prevents: an explicit Coulomb torque overshoots through zero on
    // the last step, reverses to oppose the new direction, and jitters forever.
    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 1 });
    const solver = new RigidBodySolver({ gravity: 0, axleFriction: 0.5 });
    let stoppedAt = -1;
    for (let i = 1; i <= 200 && stoppedAt < 0; i++) {
      solver.step(state, 0.01);
      if (solver.diagnostics.stalled) stoppedAt = i;
    }
    // `Δω = τ·dt/I` = 0.02 per step from 1 rad/s: fifty steps, give or take rounding.
    expect(stoppedAt).toBeGreaterThanOrEqual(49);
    expect(stoppedAt).toBeLessThanOrEqual(52);
    expect(state.angularVelocity).toBe(0);

    const restingAt = state.angle;
    for (let i = 0; i < 200; i++) solver.step(state, 0.01);
    // Bit-exact: the wheel is not creeping, oscillating, or reversing.
    expect(state.angle).toBe(restingAt);
    expect(state.angularVelocity).toBe(0);
    expect(solver.diagnostics.stalled).toBeTruthy();
    // And it dissipated exactly the energy it had.
    expect(solver.diagnostics.dissipatedEnergy).toBeCloseTo(rotationalEnergy(0.25, 1), 8);
  });

  it('brakes a spin in either direction toward rest, not through it', () => {
    const backward = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: -1 });
    const solver = new RigidBodySolver({ gravity: 0, axleFriction: 0.5 });
    let previous = backward.angularVelocity;
    for (let i = 0; i < 200; i++) {
      solver.step(backward, 0.01);
      // Monotone toward zero, and never past it.
      expect(backward.angularVelocity).toBeGreaterThanOrEqual(previous);
      expect(backward.angularVelocity).toBeLessThanOrEqual(0);
      previous = backward.angularVelocity;
    }
    expect(backward.angularVelocity).toBe(0);
  });

  it('lets a driving torque win against friction and settle at a terminal speed', () => {
    // Viscous damping and a constant drive reach `ω = τ/c`, the electric-motor result.
    // The approach is exponential with time constant `I/c` = 2.5 s, so 60 s is
    // twenty-four of them and the transient is down to 4e-11.
    const dt = 1e-3;
    const state = makeRigidBody({ mass: 1, inertia: 0.25 });
    const solver = new RigidBodySolver({ gravity: 0, appliedTorque: 0.2, angularDamping: 0.1 });
    for (let i = 0; i < 70000 && solver.diagnostics.time < 60; i++) solver.step(state, dt);
    expect(ratio(state.angularVelocity, 0.2 / 0.1)).toBeCloseTo(1, 3);
    // Sharper: splitting the kick from the damping exponential moves the fixed point
    // slightly below `τ/c`, because each step's whole kick is delivered before any of
    // that step's damping sees it. Solving `ω = (ω + α·dt)·e^(−c·dt/I)` gives it in
    // closed form, and the discrete solver hits that, not the continuous limit. The
    // offset is O(dt) and does not decay with time, so a test that only demanded
    // "close to τ/c" would drift into failure the day someone raised the default step.
    const decay = Math.exp((-0.1 * dt) / 0.25);
    const fixedPoint = ((0.2 / 0.25) * dt * decay) / (1 - decay);
    expect(ratio(fixedPoint, 0.2 / 0.1)).toBeCloseTo(1 - (0.1 * dt) / (2 * 0.25), 7);
    expect(ratio(state.angularVelocity, fixedPoint)).toBeCloseTo(1, 9);
    // The drive's work and the dissipation now differ only by the stored spin energy.
    const stored = rotationalEnergy(0.25, state.angularVelocity);
    expect(
      ratio(solver.diagnostics.appliedWork - solver.diagnostics.dissipatedEnergy, stored),
    ).toBeCloseTo(1, 4);
  });

  it('is off by default, so a leak would show', () => {
    // Damping a body nobody asked to damp would mask an integrator that had started
    // losing energy on its own.
    const state = makeRigidBody({ mass: 1, inertia: 0.25, angularVelocity: 3 });
    const solver = new RigidBodySolver({ gravity: 0 });
    for (let i = 0; i < 1000; i++) solver.step(state, 1e-3);
    expect(state.angularVelocity).toBe(3);
    expect(solver.diagnostics.dissipatedEnergy).toBe(0);
    expect(solver.diagnostics.stalled).toBeFalsy();
  });

  it('damps a swinging pendulum to rest at the bottom', () => {
    const state = rodPendulum(1);
    const solver = new RigidBodySolver({ pivot: [0, 0], angularDamping: 0.4 });
    solver.step(state, 0);
    const start = solver.diagnostics.totalEnergy;
    for (let i = 0; i < 40000; i++) solver.step(state, 1e-3);
    // Hanging straight down, which is the lowest the centre of mass can get.
    expect(wrapAngle(state.angle)).toBeCloseTo(0, 6);
    expect(state.y).toBeCloseTo(-0.5, 6);
    expect(Math.abs(state.angularVelocity)).toBeLessThan(1e-5);
    // Every joule it lost is on the books. Not to twelve digits here, unlike the
    // gravity-free case: the dissipation accounting itself is exact, but the Verlet
    // step's own second-order error in the gravity torque is now inside the sum, and it
    // is that error the residual measures. 1e-5 of the swing energy at dt = 1e-3.
    const swing = STANDARD_GRAVITY * 0.5 * (1 - Math.cos(1));
    const residual =
      solver.diagnostics.totalEnergy + solver.diagnostics.dissipatedEnergy - start;
    expect(Math.abs(residual) / swing).toBeLessThan(1e-5);
    expect(solver.diagnostics.dissipatedEnergy).toBeCloseTo(swing, 4);
    // All of it, and only it: the pendulum started with `Mgd(1 − cos θ₀)` above the
    // bottom and ended at rest there.
    expect(swing).toBeCloseTo(2.254047, 5);
  });
});

describe('the solver: the balance beam', () => {
  it('leaves a balanced beam exactly balanced', () => {
    // Not nearly: the centre of mass is on the pivot, so the lever arm is zero and the
    // torque is exactly zero, every step. A beam that crept would be a beam whose
    // gravity torque had picked up a stray offset.
    const beam = makeBalanceBeam({
      length: 2,
      mass: 1,
      loads: [
        { mass: 3, distance: -0.5 },
        { mass: 3, distance: 0.5 },
      ],
    });
    expect(beam.comOffset[0]).toBe(0);
    expect(beam.comOffset[1]).toBe(0);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    for (let i = 0; i < 2000; i++) solver.step(beam, 1e-3);
    expect(beam.angle).toBe(0);
    expect(beam.angularVelocity).toBe(0);
    expect(solver.pendulumPeriod(beam)).toBe(Number.POSITIVE_INFINITY);
    // The plank's own mass still contributes inertia, even with nothing to turn it.
    expect(solver.inertiaAboutAxis(beam)).toBeCloseTo(inertiaRod(1, 2) + 2 * 0.75, 13);
  });

  it('tips the way the statics say it will', () => {
    const loads = [
      { mass: 3, distance: -0.5 },
      { mass: 1, distance: 0.5 },
    ];
    expect(tipDirection(loads)).toBe(1);
    const beam = makeBalanceBeam({ length: 2, mass: 1, loads });
    // Centre of mass at `(3·−0.5 + 1·0.5)/5` = −0.2 m, left of the fulcrum.
    expect(beam.comOffset[0]).toBeCloseTo(-0.2, 15);
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    for (let i = 0; i < 200; i++) solver.step(beam, 1e-3);
    // Counter-clockwise, dropping the heavy left end, which is what tipDirection said.
    expect(beam.angle).toBeGreaterThan(0);
    expect(solver.diagnostics.angularAcceleration).toBeGreaterThan(0);
  });

  it('has the inertia the parts have about the fulcrum', () => {
    const beam = makeBalanceBeam({
      length: 2,
      mass: 1,
      loads: [
        { mass: 3, distance: -0.5 },
        { mass: 1, distance: 0.5 },
      ],
    });
    const solver = new RigidBodySolver({ pivot: [0, 0] });
    solver.step(beam, 0);
    // Rod about its centre plus each load as a point mass: 1/3 + 0.75 + 0.25.
    expect(solver.inertiaAboutAxis(beam)).toBeCloseTo(
      inertiaRod(1, 2) + inertiaPointMass(3, 0.5) + inertiaPointMass(1, 0.5),
      12,
    );
    expect(solver.inertiaAboutAxis(beam)).toBeCloseTo(4 / 3, 12);
    // And the small-oscillation period about the hanging equilibrium follows.
    expect(solver.pivotDistance(beam)).toBeCloseTo(0.2, 13);
    expect(solver.pendulumPeriod(beam)).toBeCloseTo(2.316802, 5);
  });

  it('tips faster when the imbalance is bigger and slower when the plank is heavier', () => {
    const gentle = makeBalanceBeam({
      length: 2,
      mass: 1,
      loads: [{ mass: 0.2, distance: -0.5 }],
    });
    const sharp = makeBalanceBeam({ length: 2, mass: 1, loads: [{ mass: 3, distance: -0.5 }] });
    const sluggish = makeBalanceBeam({
      length: 2,
      mass: 40,
      loads: [{ mass: 3, distance: -0.5 }],
    });
    const g = new RigidBodySolver({ pivot: [0, 0] });
    const s = new RigidBodySolver({ pivot: [0, 0] });
    const h = new RigidBodySolver({ pivot: [0, 0] });
    g.step(gentle, 0);
    s.step(sharp, 0);
    h.step(sluggish, 0);
    expect(s.diagnostics.angularAcceleration).toBeGreaterThan(
      g.diagnostics.angularAcceleration,
    );
    // A heavy plank carries inertia the imbalance has to fight, so the same load tips
    // it more slowly. A model that tracked only the centre of mass would miss this.
    expect(h.diagnostics.angularAcceleration).toBeLessThan(s.diagnostics.angularAcceleration);
    expect(h.diagnostics.angularAcceleration).toBeGreaterThan(0);
  });

  it('rejects a load hanging off the end of the beam', () => {
    expect(() =>
      makeBalanceBeam({ length: 2, mass: 1, loads: [{ mass: 1, distance: 1.5 }] }),
    ).toThrow('off a beam');
    expect(() => makeBalanceBeam({ length: 0, mass: 1 })).toThrow('positive finite length');
    // Right at the end is on the beam.
    expect(() =>
      makeBalanceBeam({ length: 2, mass: 1, loads: [{ mass: 1, distance: 1 }] }),
    ).not.toThrow();
  });
});
