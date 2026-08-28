/**
 * Bead-on-track tests.
 *
 * Five instruments.
 *
 * **The straight ramp is exact, and is tested as exact.** RK4 integrates a constant
 * acceleration with no error at all, and a chord-length-parameterised two-point spline is
 * the straight line between its knots, so `v = g sin θ · t` holds to twelve digits.
 * Coulomb friction on that ramp is also a constant, so `g(sin θ − μ cos θ)` holds to
 * twelve digits too. Anything less means the geometry is wrong, not that the integrator
 * is imprecise.
 *
 * **The circular arc is a pendulum, so it has a closed-form period.** `2π√(R/g)`, found
 * by watching the bead cross the bottom of the arc — and the anharmonic correction at
 * larger amplitude is a second, independent prediction from the same measurement.
 *
 * **The normal force has three closed forms, and all three are checked.** `mg cos θ` on a
 * straight ramp, `mg(3 − 2cos θ₀)` at the bottom of a dip released from `θ₀`, and zero at
 * the top of a loop entered at `√(5gR)`. The last one is the whole point of the
 * simulation: enter slower and the bead needs the wire to pull.
 *
 * **The constraint is checked for drift that cannot happen.** A bead on a straight ramp
 * has to satisfy `y/x = tan θ` to the last bit, forever, because the position is not a
 * state variable. On a curved track the check is that the error at step 20 000 is no
 * worse than at step 100 — no secular walk off the wire.
 *
 * **The energy account is checked as an identity, not as a trend.** `kinetic + potential
 * + thermal − appliedWork` is constant, and the residual is compared against the swing's
 * own energy scale rather than against zero. Where that residual is not tiny, halving the
 * step must shrink it by sixteen.
 */

import { describe, it, expect } from 'vitest';
import {
  STANDARD_GRAVITY,
  // closed forms
  releaseHeightSpeed,
  speedRiseHeight,
  loopMinimumSpeed,
  loopMinimumHeight,
  dipNormalForce,
  staticFrictionHolds,
  rampAcceleration,
  frictionHeat,
  // tracks
  makeTrack,
  makeRampTrack,
  makeParabolicTrack,
  makeCircularTrack,
  // beads
  makeBead,
  cloneBead,
  beadIsFinite,
  beadPosition,
  beadVelocity,
  beadKineticEnergy,
  beadPotentialEnergy,
  beadMechanicalEnergy,
  beadNormalForce,
  // solver
  ConstrainedSolver,
  simulateBead,
} from '../constrained';
import type { BeadState, ConstrainedConfig, Track } from '../constrained';

// ---------------------------------------------------------------------------
// Local helpers
// ---------------------------------------------------------------------------

/** Relative comparison; the shim's `toBeCloseTo` tolerance is absolute. */
function ratio(actual: number, expected: number): number {
  return actual / expected;
}

/**
 * A circular arc of `radius` with its floor at the origin, swept in the angle-from-the-
 * bottom convention, sampled `margin` radians past each end so the natural spline's
 * zero-curvature boundary is nowhere near the measurement.
 */
function arc(radius: number, fromPhi: number, toPhi: number, margin = 0.4, samples = 1025) {
  return makeCircularTrack({
    radius,
    startAngle: fromPhi - margin,
    endAngle: toPhi + margin,
    samples,
  });
}

/** World point at angle `phi` from the bottom of such an arc. */
function arcPoint(radius: number, phi: number): [number, number] {
  return [radius * Math.sin(phi), radius * (1 - Math.cos(phi))];
}

/** Reduced to `(−π, π]`, the range `slopeAngleAt` reports in. */
function wrapAngle(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

/**
 * Full period of a swing released from rest, from two interpolated crossings of the
 * track's lowest point (`x = 0` on these arcs).
 *
 * Successive crossings are half a period apart — `T/4` and `3T/4` after release. Linear
 * interpolation is unusually good at the bottom, where the tangential acceleration
 * vanishes and the motion is locally a straight line.
 */
function measureArcPeriod(track: Track, state: BeadState, dt: number, steps = 200000): number {
  const solver = new ConstrainedSolver({ track, maxArcStep: 1e9 });
  const crossings: number[] = [];
  let t = 0;
  let prev = track.positionAt(state.u)[0];
  for (let i = 0; i < steps && crossings.length < 2; i++) {
    solver.step(state, dt);
    t += dt;
    const x = track.positionAt(state.u)[0];
    if (prev > 0 !== x > 0) crossings.push(t - dt + (dt * prev) / (prev - x));
    prev = x;
  }
  if (crossings.length < 2) return NaN;
  return 2 * (crossings[1] - crossings[0]);
}

/** Worst absolute energy-book residual over a run, plus the sub-step count it used. */
function worstDrift(
  state: BeadState,
  config: ConstrainedConfig,
  dt: number,
  steps: number,
): { worst: number; substeps: number } {
  const solver = new ConstrainedSolver(config);
  solver.step(state, 0);
  let worst = 0;
  let substeps = 1;
  for (let i = 0; i < steps; i++) {
    solver.step(state, dt);
    worst = Math.max(worst, Math.abs(solver.diagnostics.energyDrift));
    substeps = Math.max(substeps, solver.diagnostics.substeps);
  }
  return { worst, substeps };
}

/** Small-oscillation period of a pendulum of length `R`. */
function pendulumPeriod(radius: number): number {
  return 2 * Math.PI * Math.sqrt(radius / STANDARD_GRAVITY);
}

// ---------------------------------------------------------------------------

describe('the closed forms', () => {
  it('restates standard gravity without drifting from the units table', () => {
    expect(STANDARD_GRAVITY).toBe(9.80665);
  });

  it('converts between a drop and the speed it buys, both ways', () => {
    const v = releaseHeightSpeed(2);
    expect(v).toBeCloseTo(6.263115, 5);
    expect(v).toBeCloseTo(Math.sqrt(2 * STANDARD_GRAVITY * 2), 12);
    // And back again: a bead that falls 2 m can climb exactly 2 m.
    expect(speedRiseHeight(v)).toBeCloseTo(2, 12);
    expect(releaseHeightSpeed(0)).toBe(0);
    expect(releaseHeightSpeed(-1)).toBeNaN();
    expect(speedRiseHeight(5, 0)).toBeNaN();
  });

  it('knows the two and a half radii a loop needs', () => {
    // Not two: the extra half radius is the `√(gR)` the bead must still carry at the top.
    expect(loopMinimumHeight(2)).toBe(5);
    expect(loopMinimumSpeed(2)).toBeCloseTo(Math.sqrt(2 * STANDARD_GRAVITY), 12);
    // The two statements are the same statement. Falling `2.5R` gives `v² = 5gR`, and
    // arriving at the top `2R` up leaves exactly `gR`.
    const entry = releaseHeightSpeed(loopMinimumHeight(2));
    const atTop = Math.sqrt(entry * entry - 2 * STANDARD_GRAVITY * 2 * 2);
    expect(ratio(atTop, loopMinimumSpeed(2))).toBeCloseTo(1, 12);
    expect(loopMinimumHeight(0)).toBeNaN();
    expect(loopMinimumSpeed(-1)).toBeNaN();
  });

  it('predicts three times the weight at the bottom of a one-radius drop', () => {
    // `mg(1 + 2h/R)`, and equivalently `mg(3 − 2cos θ₀)`.
    expect(dipNormalForce(1, 1, 1)).toBeCloseTo(3 * STANDARD_GRAVITY, 12);
    expect(dipNormalForce(1, 1, 0)).toBeCloseTo(STANDARD_GRAVITY, 12);
    const theta = Math.PI / 3;
    expect(dipNormalForce(1, 1, 1 - Math.cos(theta))).toBeCloseTo(
      STANDARD_GRAVITY * (3 - 2 * Math.cos(theta)),
      12,
    );
    expect(dipNormalForce(1, 0, 1)).toBeNaN();
  });

  it('holds a bead on a slope exactly when mu reaches the tangent', () => {
    const slope = Math.PI / 6;
    expect(staticFrictionHolds(slope, 0.7)).toBeTruthy();
    expect(staticFrictionHolds(slope, 0.5)).toBeFalsy();
    // Right at the boundary it holds: the inequality is not strict, because at exactly
    // `μ = tan θ` the bead is in equilibrium rather than accelerating.
    expect(staticFrictionHolds(slope, Math.tan(slope))).toBeTruthy();
    // A level track holds anything, however slippery.
    expect(staticFrictionHolds(0, 0)).toBeTruthy();
  });

  it('gives the sliding acceleration, and exactly zero when it does not slide', () => {
    expect(rampAcceleration(Math.PI / 6)).toBeCloseTo(0.5 * STANDARD_GRAVITY, 12);
    expect(rampAcceleration(Math.PI / 6, 0.2)).toBeCloseTo(3.204761, 5);
    // Not a small number: exactly zero, so a scene can test it and park the bead.
    expect(rampAcceleration(Math.PI / 6, 0.7)).toBe(0);
    // Downhill or uphill slope, the magnitude is the same.
    expect(rampAcceleration(-Math.PI / 6, 0.2)).toBe(rampAcceleration(Math.PI / 6, 0.2));
  });

  it('measures the heat of a drag', () => {
    // `μmg cos θ · d`, which on the level is just `μmgd`.
    expect(frictionHeat(2, 5, 0, 0.3)).toBeCloseTo(0.3 * 2 * STANDARD_GRAVITY * 5, 12);
    // A vertical wall presses on nothing, so it rubs on nothing.
    expect(frictionHeat(2, 5, Math.PI / 2, 0.3)).toBeCloseTo(0, 12);
    expect(frictionHeat(2, 5, 0, 0)).toBe(0);
  });
});

describe('track geometry', () => {
  it('makes a two-point track the straight line between them', () => {
    const track = makeRampTrack({ length: 10, angle: -Math.PI / 6 });
    expect(track.uMin).toBe(0);
    // Chord-length parameterisation, so `u` is the distance along a straight track.
    expect(track.uMax).toBeCloseTo(10, 12);
    expect(track.totalArcLength()).toBeCloseTo(10, 12);
    expect(track.speedFactorAt(5)).toBeCloseTo(1, 12);
    expect(track.curvatureAt(5)).toBeCloseTo(0, 14);
    expect(track.slopeAngleAt(5)).toBeCloseTo(-Math.PI / 6, 12);
    const [x, y] = track.positionAt(4);
    expect(x).toBeCloseTo(4 * Math.cos(Math.PI / 6), 12);
    expect(y).toBeCloseTo(-2, 12);
  });

  it('parameterises by chord length, not by index', () => {
    // Two points close together and one far away. Index parameterisation would give the
    // sparse stretch the same `du` as the dense one, and the bead would appear to sprint
    // across it. Chord length keeps `|dr/du|` near one everywhere.
    const track = makeTrack([
      { x: 0, y: 0 },
      { x: 0.1, y: 0 },
      { x: 10, y: 0 },
    ]);
    expect(track.uMax).toBeCloseTo(10, 12);
    for (const u of [0.05, 0.5, 5, 9.5]) {
      expect(track.speedFactorAt(u)).toBeCloseTo(1, 10);
    }
  });

  it('gives a circular arc the curvature and the arc length of its circle', () => {
    const radius = 2;
    const track = makeCircularTrack({
      radius,
      startAngle: -1,
      endAngle: 4,
      samples: 1025,
    });
    // Sweep 5 rad at radius 2.
    expect(track.totalArcLength()).toBeCloseTo(10, 4);
    for (const phi of [-0.5, 0, 1, 2, 3.5]) {
      const u = track.nearestParameter(...arcPoint(radius, phi));
      expect(ratio(track.curvatureAt(u), 1 / radius)).toBeCloseTo(1, 4);
      // The normal points at the centre of the circle, which is directly above the floor.
      const [nx, ny] = track.unitNormalAt(u);
      expect(nx).toBeCloseTo(-Math.sin(phi), 4);
      expect(ny).toBeCloseTo(Math.cos(phi), 4);
      // And the tangent's angle is the arc angle itself — reported by `atan2`, so it
      // wraps into `(−π, π]` rather than counting revolutions. A scene reading
      // `slopeAngle` on a full loop sees that wrap.
      expect(track.slopeAngleAt(u)).toBeCloseTo(wrapAngle(phi), 4);
    }
  });

  it('pins the curvature to zero at its own ends, which is why the arcs are oversampled', () => {
    // A natural cubic spline has zero second derivative at its endpoints. A bead
    // measured right at the end of a digitised arc reports no curvature and no
    // centripetal force, which reads as a physics bug rather than as a spline boundary.
    const track = makeCircularTrack({ radius: 2, startAngle: 0, endAngle: 2, samples: 513 });
    expect(track.curvatureAt(track.uMin)).toBeCloseTo(0, 12);
    expect(track.curvatureAt(track.uMax)).toBeCloseTo(0, 12);
    // A quarter of the way in it has already recovered: the boundary error decays
    // geometrically per knot, so a margin of a few dozen knots is more than enough. What
    // is left is not the boundary at all but the spline's own interpolation error, which
    // is `h²/12R²` — here 1.3e-6, which is what this measures.
    const inside = track.uMin + 0.25 * (track.uMax - track.uMin);
    expect(ratio(track.curvatureAt(inside), 0.5)).toBeCloseTo(1, 5);
  });

  it('inverts arc length, and keeps going off both ends', () => {
    const track = makeCircularTrack({ radius: 1, startAngle: -1, endAngle: 1, samples: 513 });
    for (const s of [0, 0.3, 1, 1.9, track.totalArcLength()]) {
      expect(track.arcLengthAt(track.uAtArcLength(s))).toBeCloseTo(s, 9);
    }
    // Off the end the spline extrapolates along its tangent, so the odometer keeps
    // reading rather than stopping: a bead that overshoots coasts up a straight ramp.
    expect(track.arcLengthAt(track.uMax + 0.5)).toBeGreaterThan(track.totalArcLength());
    expect(track.arcLengthAt(track.uMin - 0.5)).toBeLessThan(0);
  });

  it('finds the nearest point even on a track that comes back on itself', () => {
    // A full loop passes near the origin twice; a bare Newton from a bad start would
    // happily converge on the wrong branch.
    const track = makeCircularTrack({ radius: 1, startAngle: 0, endAngle: 6, samples: 1025 });
    const u = track.nearestParameter(...arcPoint(1, 3));
    const [x, y] = track.positionAt(u);
    const [tx, ty] = arcPoint(1, 3);
    expect(x).toBeCloseTo(tx, 5);
    expect(y).toBeCloseTo(ty, 5);
    // And a point off the track maps to the closest place on it.
    const outside = track.nearestParameter(0, -1);
    expect(track.positionAt(outside)[1]).toBeCloseTo(0, 4);
  });

  it('takes a parabolic bowl and an inverted one', () => {
    const bowl = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    expect(bowl.heightAt(bowl.uMin)).toBeCloseTo(2, 12);
    const floor = bowl.nearestParameter(0, 0);
    expect(bowl.heightAt(floor)).toBeCloseTo(0, 8);
    // `y'' = 2·depth/halfWidth²` at the floor, so the radius of curvature is 8 m.
    expect(ratio(bowl.curvatureAt(floor), 0.25)).toBeCloseTo(1, 4);

    // A negative depth is a hill, and its curvature has the other sign.
    const hill = makeParabolicTrack({ halfWidth: 4, depth: -2, samples: 257 });
    const apex = hill.nearestParameter(0, 0);
    expect(ratio(hill.curvatureAt(apex), -0.25)).toBeCloseTo(1, 4);
  });

  it('rejects the tracks it cannot give a tangent', () => {
    expect(() => makeTrack([{ x: 0, y: 0 }])).toThrow('at least two points');
    expect(() =>
      makeTrack([
        { x: 0, y: 0 },
        { x: Number.NaN, y: 1 },
      ]),
    ).toThrow('must be finite');
    // Coincident points leave a zero-length segment and no direction to travel in.
    expect(() =>
      makeTrack([
        { x: 1, y: 1 },
        { x: 1, y: 1 },
      ]),
    ).toThrow('coincide');
    // Doubling straight back gives a cusp: `dr/du` vanishes at the turn, and the bead's
    // equation of motion divides by it.
    expect(() =>
      makeTrack([
        { x: 0, y: 0 },
        { x: 1, y: 0 },
        { x: 0, y: 0 },
      ]),
    ).toThrow('cusp');
    expect(() => makeRampTrack({ length: 0, angle: 0 })).toThrow('positive finite');
    expect(() => makeParabolicTrack({ halfWidth: 0, depth: 1 })).toThrow('positive finite');
    expect(() => makeParabolicTrack({ halfWidth: 1, depth: 1, samples: 2 })).toThrow('samples');
    expect(() => makeCircularTrack({ radius: 0, startAngle: 0, endAngle: 1 })).toThrow(
      'positive finite',
    );
    expect(() => makeCircularTrack({ radius: 1, startAngle: 1, endAngle: 1 })).toThrow(
      'non-zero angle',
    );
    expect(() =>
      makeCircularTrack({ radius: 1, startAngle: 0, endAngle: 1, samples: 2.5 }),
    ).toThrow('samples');
  });
});

describe('placing a bead', () => {
  it('places by parameter, by distance along the track, or by world point', () => {
    const track = makeRampTrack({ length: 10, angle: -Math.PI / 6 });
    expect(makeBead({ track }).u).toBe(track.uMin);
    expect(makeBead({ track, u: 3 }).u).toBe(3);
    expect(track.arcLengthAt(makeBead({ track, arcPosition: 4 }).u)).toBeCloseTo(4, 9);
    const world = track.positionAt(6);
    const placed = makeBead({ track, position: [world[0], world[1]] });
    expect(track.arcLengthAt(placed.u)).toBeCloseTo(6, 6);
    expect(makeBead({ track, speed: -2 }).speed).toBe(-2);
    expect(makeBead({ track, mass: 3 }).mass).toBe(3);
  });

  it('reports the bead position, velocity, and energies', () => {
    const track = makeRampTrack({ length: 10, angle: -Math.PI / 6 });
    const bead = makeBead({ track, mass: 2, u: 4, speed: 3 });
    const [x, y] = beadPosition(track, bead);
    expect(x).toBeCloseTo(4 * Math.cos(Math.PI / 6), 12);
    expect(y).toBeCloseTo(-2, 12);
    // The velocity is the speed along the tangent, so it points down the ramp.
    const [vx, vy] = beadVelocity(track, bead);
    expect(vx).toBeCloseTo(3 * Math.cos(Math.PI / 6), 12);
    expect(vy).toBeCloseTo(-1.5, 12);
    expect(Math.hypot(vx, vy)).toBeCloseTo(3, 12);
    // `½mv²`: the state's speed is already the physical speed, with no stretch factor.
    expect(beadKineticEnergy(bead)).toBeCloseTo(9, 12);
    expect(beadPotentialEnergy(track, bead)).toBeCloseTo(2 * STANDARD_GRAVITY * -2, 12);
    expect(beadMechanicalEnergy(track, bead)).toBeCloseTo(
      beadKineticEnergy(bead) + beadPotentialEnergy(track, bead),
      12,
    );
  });

  it('clones without sharing, and spots a broken state', () => {
    const track = makeRampTrack({ length: 10, angle: 0 });
    const bead = makeBead({ track, u: 2, speed: 1 });
    const copy = cloneBead(bead);
    copy.u = 9;
    expect(bead.u).toBe(2);
    expect(beadIsFinite(bead)).toBeTruthy();
    copy.speed = Number.NaN;
    expect(beadIsFinite(copy)).toBeFalsy();
  });

  it('rejects the placements it cannot make sense of', () => {
    const track = makeRampTrack({ length: 10, angle: 0 });
    // Two placements would need a rule for which one wins, and either rule surprises.
    expect(() => makeBead({ track, u: 1, arcPosition: 2 })).toThrow('at most one');
    expect(() => makeBead({ track, mass: 0 })).toThrow('mass must be a positive finite');
    expect(() => makeBead({ track, speed: Number.NaN })).toThrow('speed must be finite');
    expect(() => makeBead({ track, u: Number.NaN })).toThrow('u must be finite');
    expect(() => makeBead({ track, position: [0] })).toThrow('finite [x, y]');
    expect(() => makeBead({ track, position: [0, 0, 1] })).toThrow('out of plane');
  });
});

describe('the straight ramp, where the answer is exact', () => {
  it('accelerates at g sin theta, to twelve digits', () => {
    // RK4 is exact for a constant acceleration, and a two-point spline is exactly the
    // line between its knots, so there is nothing left to be approximate about.
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({ track });
    for (let i = 0; i < 1000; i++) solver.step(bead, 1e-3);
    const a = 0.5 * STANDARD_GRAVITY;
    expect(ratio(bead.speed, a * 1)).toBeCloseTo(1, 12);
    expect(ratio(bead.u, 0.5 * a * 1)).toBeCloseTo(1, 12);
    expect(ratio(solver.diagnostics.arcPosition, 0.5 * a)).toBeCloseTo(1, 12);
    expect(solver.diagnostics.substeps).toBe(1);
    // Descending: the bead has lost height and gained exactly that much kinetic energy.
    expect(solver.diagnostics.y).toBeCloseTo(-0.5 * bead.u, 12);
    expect(Math.abs(solver.diagnostics.energyDrift)).toBeLessThan(1e-11);
  });

  it('presses on the track with mg cos theta', () => {
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    const bead = makeBead({ track, mass: 2 });
    const solver = new ConstrainedSolver({ track });
    solver.step(bead, 0);
    expect(solver.diagnostics.normalForce).toBeCloseTo(
      2 * STANDARD_GRAVITY * Math.cos(Math.PI / 6),
      10,
    );
    // A straight track has no curvature, so speed makes no difference to it at all.
    bead.speed = 40;
    expect(solver.normalForce(bead)).toBeCloseTo(
      2 * STANDARD_GRAVITY * Math.cos(Math.PI / 6),
      10,
    );
    expect(solver.diagnostics.leftTrack).toBeFalsy();
  });

  it('slides under friction at g(sin theta - mu cos theta), to twelve digits', () => {
    // The normal force is constant on a straight track, so the clamped friction operator
    // subtracts exactly the same amount every step and the speed is a closed form.
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({ track, friction: 0.2 });
    for (let i = 0; i < 1000; i++) solver.step(bead, 1e-3);
    expect(ratio(bead.speed, rampAcceleration(Math.PI / 6, 0.2))).toBeCloseTo(1, 12);
    expect(solver.diagnostics.stalled).toBeFalsy();
    expect(solver.diagnostics.thermalEnergy).toBeGreaterThan(0);
  });

  it('books the heat friction made, and the books close', () => {
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({ track, friction: 0.2 });
    solver.step(bead, 0);
    const start = solver.diagnostics.totalEnergy;
    for (let i = 0; i < 2000; i++) {
      solver.step(bead, 1e-3);
      // Kinetic plus potential plus thermal, constant to twelve digits at every step —
      // this is the bar chart, and it has to add up frame by frame, not on average.
      expect(Math.abs(solver.diagnostics.totalEnergy - start)).toBeLessThan(1e-12);
    }
    // And the heat matches the closed form `μmg cos θ · d` for the distance covered.
    expect(
      ratio(
        solver.diagnostics.thermalEnergy,
        frictionHeat(1, solver.diagnostics.arcPosition, Math.PI / 6, 0.2),
      ),
    ).toBeCloseTo(1, 3);
  });

  it('parks a bead that friction can hold, bit-exactly', () => {
    // The failure this prevents: an RK stage that moves the bead a little before the
    // friction clamp catches up leaves it creeping down a slope it should be sitting on.
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    const bead = makeBead({ track, u: 10 });
    expect(staticFrictionHolds(Math.PI / 6, 0.7)).toBeTruthy();
    const solver = new ConstrainedSolver({ track, friction: 0.7 });
    for (let i = 0; i < 5000; i++) solver.step(bead, 1e-3);
    // Not "close to 10": exactly 10, and exactly at rest.
    expect(bead.u).toBe(10);
    expect(bead.speed).toBe(0);
    expect(solver.diagnostics.stalled).toBeTruthy();
    expect(solver.diagnostics.thermalEnergy).toBe(0);
  });

  it('lets go the moment mu drops below the tangent', () => {
    const track = makeRampTrack({ length: 100, angle: -Math.PI / 6 });
    expect(staticFrictionHolds(Math.PI / 6, 0.5)).toBeFalsy();
    const bead = makeBead({ track, u: 10 });
    const solver = new ConstrainedSolver({ track, friction: 0.5 });
    for (let i = 0; i < 1000; i++) solver.step(bead, 1e-3);
    expect(bead.u).toBeGreaterThan(10);
    expect(ratio(bead.speed, rampAcceleration(Math.PI / 6, 0.5))).toBeCloseTo(1, 12);
    expect(solver.diagnostics.stalled).toBeFalsy();
  });

  it('brings a bead thrown uphill to rest and holds it there', () => {
    // Going up, gravity and friction both oppose; at the top, friction alone decides
    // whether it comes back. With `μ > tan θ` it stays.
    const track = makeRampTrack({ length: 100, angle: Math.PI / 6 });
    const bead = makeBead({ track, u: 5, speed: 4 });
    const solver = new ConstrainedSolver({ track, friction: 0.7 });
    for (let i = 0; i < 4000; i++) solver.step(bead, 1e-3);
    expect(bead.speed).toBe(0);
    expect(solver.diagnostics.stalled).toBeTruthy();
    const parked = bead.u;
    for (let i = 0; i < 4000; i++) solver.step(bead, 1e-3);
    // Bit-identical: it is not creeping back down, and it is not buzzing.
    expect(bead.u).toBe(parked);
  });

  it('never lets friction reverse the bead, however coarse the step', () => {
    // Signed rather than clamped, the last step before rest overshoots through zero,
    // friction turns round to oppose the new direction, and the bead buzzes forever.
    const track = makeRampTrack({ length: 100, angle: 0 });
    const bead = makeBead({ track, u: 10, speed: 1 });
    const solver = new ConstrainedSolver({ track, friction: 5, maxArcStep: 1e9 });
    let previous = bead.speed;
    for (let i = 0; i < 100; i++) {
      solver.step(bead, 0.05);
      expect(bead.speed).toBeLessThanOrEqual(previous);
      expect(bead.speed).toBeGreaterThanOrEqual(0);
      previous = bead.speed;
    }
    expect(bead.speed).toBe(0);
    expect(solver.diagnostics.thermalEnergy).toBeCloseTo(0.5, 10);
  });

  it('stays exactly on the line, forever', () => {
    // The headline of the parameterisation: the position is computed from `u`, so there
    // is no `y` in the state to drift off the wire. A formulation carrying `(x, y)` with
    // a Lagrange multiplier needs a projection every step and still walks off.
    const track = makeRampTrack({ length: 1000, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({ track });
    let worst = 0;
    for (let i = 0; i < 10000; i++) {
      solver.step(bead, 1e-3);
      const [x, y] = beadPosition(track, bead);
      worst = Math.max(worst, Math.abs(y / x + Math.tan(Math.PI / 6)));
    }
    expect(worst).toBeLessThan(1e-14);
  });
});

describe('the bowl and the arc', () => {
  it('reaches the speed the drop is worth, whatever shape the drop was', () => {
    // `√(2gh)` depends only on the height, so the bowl's exact profile is irrelevant —
    // which is what makes this a test of the solver rather than of the spline.
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    const bead = makeBead({ track, u: track.uMin });
    const solver = new ConstrainedSolver({ track });
    solver.step(bead, 0);
    expect(solver.diagnostics.y).toBeCloseTo(2, 10);
    let fastest = 0;
    for (let i = 0; i < 4000; i++) {
      solver.step(bead, 1e-3);
      fastest = Math.max(fastest, Math.abs(bead.speed));
    }
    expect(ratio(fastest, releaseHeightSpeed(2))).toBeCloseTo(1, 6);
  });

  it('trades height for speed exactly, at every point of the swing', () => {
    // The strong form: `½v² + gy` is the same number at every step, not just at the
    // bottom. Independent of the track's shape and of the bead's mass.
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    const bead = makeBead({ track, u: track.uMin, mass: 3 });
    const solver = new ConstrainedSolver({ track });
    solver.step(bead, 0);
    const start = solver.diagnostics.totalEnergy;
    for (let i = 0; i < 4000; i++) {
      solver.step(bead, 1e-3);
      expect(Math.abs(solver.diagnostics.totalEnergy - start) / Math.abs(start)).toBeLessThan(
        1e-9,
      );
    }
    expect(solver.diagnostics.thermalEnergy).toBe(0);
  });

  it('climbs back to the height it was released from', () => {
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    const bead = makeBead({ track, u: track.uMin });
    const solver = new ConstrainedSolver({ track });
    let highest = -Infinity;
    let crossed = false;
    for (let i = 0; i < 4000; i++) {
      solver.step(bead, 1e-3);
      if (solver.diagnostics.x > 1) crossed = true;
      if (crossed) highest = Math.max(highest, solver.diagnostics.y);
    }
    expect(crossed).toBeTruthy();
    // It gets back to 2 m on the far side, and no higher.
    expect(highest).toBeCloseTo(2, 5);
    expect(highest).toBeLessThan(2 + 1e-4);
  });

  it('swings on a circular arc with the pendulum period', () => {
    // The load-bearing test: a bead on a circular arc *is* a simple pendulum, so it has
    // a closed-form period that nothing analytic went into the trajectory to produce.
    const radius = 1;
    const track = arc(radius, -0.02, 0.02, 0.6);
    const bead = makeBead({ track, position: arcPoint(radius, 0.02) });
    const measured = measureArcPeriod(track, bead, 1e-4);
    expect(pendulumPeriod(1)).toBeCloseTo(2.0064091, 6);
    expect(ratio(measured, pendulumPeriod(radius))).toBeCloseTo(1, 4);
  });

  it('lengthens that period at larger amplitude, by the anharmonic series', () => {
    // A second, independent prediction from the same measurement:
    // `T/T₀ = 1 + θ₀²/16 + 11θ₀⁴/3072 + …`, which is 1.0663 at one radian.
    const radius = 1;
    const track = arc(radius, -1, 1, 0.6);
    const wide = measureArcPeriod(track, makeBead({ track, position: arcPoint(radius, 1) }), 1e-4);
    const series = 1 + 1 / 16 + 11 / 3072 + 173 / 737280;
    expect(series).toBeCloseTo(1.0663, 4);
    expect(ratio(wide, pendulumPeriod(radius))).toBeCloseTo(series, 3);

    const narrow = measureArcPeriod(
      track,
      makeBead({ track, position: arcPoint(radius, 0.05) }),
      1e-4,
    );
    expect(wide).toBeGreaterThan(narrow);
  });

  it('scales the period as the square root of the radius', () => {
    const small = arc(1, -0.05, 0.05, 0.6);
    const big = arc(4, -0.05, 0.05, 0.6);
    const a = measureArcPeriod(small, makeBead({ track: small, position: arcPoint(1, 0.05) }), 1e-4);
    const b = measureArcPeriod(big, makeBead({ track: big, position: arcPoint(4, 0.05) }), 2e-4);
    // Four times the radius, twice the period.
    expect(ratio(b, a)).toBeCloseTo(2, 3);
  });

  it('reports that period from the local curvature alone', () => {
    const radius = 2;
    const track = arc(radius, -0.05, 0.05, 0.6);
    const bead = makeBead({ track, u: track.nearestParameter(0, 0) });
    const solver = new ConstrainedSolver({ track });
    expect(ratio(solver.oscillationPeriod(bead), pendulumPeriod(radius))).toBeCloseTo(1, 5);
  });

  it('reports no oscillation where nothing cups the bead', () => {
    const flat = makeRampTrack({ length: 10, angle: -0.3 });
    const onFlat = makeBead({ track: flat, u: 5 });
    expect(new ConstrainedSolver({ track: flat }).oscillationPeriod(onFlat)).toBe(
      Number.POSITIVE_INFINITY,
    );
    // A hilltop curves the wrong way: the bead runs away from it rather than swinging.
    const hill = makeParabolicTrack({ halfWidth: 4, depth: -2, samples: 257 });
    const onHill = makeBead({ track: hill, u: hill.nearestParameter(0, 0) });
    expect(new ConstrainedSolver({ track: hill }).oscillationPeriod(onHill)).toBe(
      Number.POSITIVE_INFINITY,
    );
    // And in free fall there is no restoring force to time.
    const bowl = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    const floating = makeBead({ track: bowl, u: bowl.nearestParameter(0, 0) });
    expect(
      new ConstrainedSolver({ track: bowl, gravity: 0 }).oscillationPeriod(floating),
    ).toBe(Number.POSITIVE_INFINITY);
  });

  it('does not walk off a curved track over a long run', () => {
    // On a curve the spline is not exactly the circle, so the bead's distance from the
    // centre is off by the interpolation error. What matters is that the error does not
    // *grow*: a secular walk is what a projected Lagrange formulation would show.
    const radius = 1;
    const track = arc(radius, -1, 1, 0.6);
    const bead = makeBead({ track, position: arcPoint(radius, 1) });
    const solver = new ConstrainedSolver({ track });
    const errorAt = (): number => {
      const [x, y] = beadPosition(track, bead);
      return Math.abs(Math.hypot(x, y - radius) - radius);
    };
    for (let i = 0; i < 100; i++) solver.step(bead, 1e-3);
    const early = errorAt();
    let late = 0;
    for (let i = 0; i < 20000; i++) {
      solver.step(bead, 1e-3);
      late = Math.max(late, errorAt());
    }
    // Bounded by the spline's own accuracy, not creeping upward with step count.
    expect(late).toBeLessThan(1e-6);
    expect(late).toBeLessThan(Math.max(1e-9, 20 * early) + 1e-6);
  });
});

describe('the normal force and leaving the track', () => {
  it('presses three times as hard at the bottom of a one-radius drop', () => {
    // `mg(3 − 2cos θ₀)`, the classic. Released level with the centre, the bead pushes
    // on the track with three times its own weight at the bottom.
    //
    // The arc is swept both ways from the bottom so the bead never approaches either end
    // of the spline, and the run is 0.8 s — the bottom is a quarter period away, which at
    // this amplitude is 0.59 s, so a shorter run would measure the press somewhere up the
    // side of the dip and report a plausible wrong answer.
    const radius = 1;
    const track = arc(radius, -Math.PI / 2, Math.PI / 2, 0.4);
    const bead = makeBead({ track, position: arcPoint(radius, Math.PI / 2) });
    const solver = new ConstrainedSolver({ track });
    let hardest = 0;
    for (let i = 0; i < 8000; i++) {
      solver.step(bead, 1e-4);
      hardest = Math.max(hardest, solver.diagnostics.normalForce);
    }
    expect(dipNormalForce(1, radius, radius)).toBeCloseTo(3 * STANDARD_GRAVITY, 12);
    expect(Math.abs(ratio(hardest, 3 * STANDARD_GRAVITY) - 1)).toBeLessThan(1e-3);
    expect(solver.diagnostics.leftTrack).toBeFalsy();
  });

  it('scales that press with the drop, and with the mass', () => {
    const radius = 2;
    const track = arc(radius, -Math.PI / 3, Math.PI / 3, 0.4);
    const measure = (mass: number): number => {
      const bead = makeBead({ track, mass, position: arcPoint(radius, Math.PI / 3) });
      const solver = new ConstrainedSolver({ track });
      let hardest = 0;
      // A quarter period here is 0.76 s.
      for (let i = 0; i < 10000; i++) {
        solver.step(bead, 1e-4);
        hardest = Math.max(hardest, solver.diagnostics.normalForce);
      }
      return hardest;
    };
    const height = radius * (1 - Math.cos(Math.PI / 3));
    const light = measure(1);
    expect(dipNormalForce(1, radius, height)).toBeCloseTo(2 * STANDARD_GRAVITY, 12);
    expect(Math.abs(ratio(light, dipNormalForce(1, radius, height)) - 1)).toBeLessThan(1e-3);
    // Twice the mass, twice the force — the geometry is unchanged.
    expect(ratio(measure(2), light)).toBeCloseTo(2, 6);
  });

  it('keeps the bead on a loop entered above the critical speed', () => {
    // The run stops at the top rather than at a step count. Past the top the bead would
    // reach the end of the sampled arc, where the natural spline's curvature is pinned to
    // zero and the reported normal force turns negative for a boundary reason rather than
    // a physical one — the artefact `makeTrack` warns about, met head-on.
    const radius = 1;
    const track = arc(radius, 0, Math.PI, 0.3);
    const uTop = track.nearestParameter(...arcPoint(radius, Math.PI));
    const critical = 5 * STANDARD_GRAVITY * radius;
    const bead = makeBead({
      track,
      u: track.nearestParameter(0, 0),
      speed: Math.sqrt(1.02 * critical),
    });
    const solver = new ConstrainedSolver({ track });
    let leastPress = Number.POSITIVE_INFINITY;
    let overTheTop = false;
    for (let i = 0; i < 40000; i++) {
      solver.step(bead, 1e-4);
      leastPress = Math.min(leastPress, solver.diagnostics.normalForce);
      if (bead.u >= uTop) {
        overTheTop = true;
        break;
      }
    }
    expect(overTheTop).toBeTruthy();
    expect(solver.diagnostics.y).toBeCloseTo(2 * radius, 4);
    // `N = m(v₀²/R − 2g + 3g cos φ)` bottoms out at the top, where 1.02 of critical
    // leaves two per cent of a weight still pressing.
    expect(ratio(leastPress, 0.02 * 5 * STANDARD_GRAVITY)).toBeCloseTo(1, 2);
    expect(leastPress).toBeGreaterThan(0);
    expect(solver.diagnostics.leftTrack).toBeFalsy();
  });

  it('flags the frame a loop entered too slowly would need to be pulled', () => {
    // The whole point of the simulation. `v² = 5gR` at the bottom is the boundary, and it
    // is a boundary in the *normal force*, not in whether the bead reaches the top: at
    // 0.98 of critical it still gets all the way there, and still falls off.
    const radius = 1;
    const track = arc(radius, 0, Math.PI, 0.3);
    const uTop = track.nearestParameter(...arcPoint(radius, Math.PI));
    const critical = 5 * STANDARD_GRAVITY * radius;
    const bead = makeBead({
      track,
      u: track.nearestParameter(0, 0),
      speed: Math.sqrt(0.98 * critical),
    });
    const solver = new ConstrainedSolver({ track });
    // `N` first goes negative where `cos φ = (2g − v₀²/R)/3g`, which is 2.88 rad — before
    // the top, not at it.
    let leftAt = Number.NaN;
    for (let i = 0; i < 40000; i++) {
      solver.step(bead, 1e-4);
      if (solver.diagnostics.leftTrack && Number.isNaN(leftAt)) {
        leftAt = track.slopeAngleAt(bead.u);
      }
      if (bead.u >= uTop) break;
    }
    expect(solver.diagnostics.leftTrack).toBeTruthy();
    expect(leftAt).toBeCloseTo(2.8827, 2);
    expect(solver.diagnostics.y).toBeCloseTo(2 * radius, 4);
    // Reported, not simulated: the bead is still on the wire. Launching it here would
    // need a re-attachment search with no natural bound.
    expect(beadIsFinite(bead)).toBeTruthy();
  });

  it('agrees with the closed-form entry speed at the boundary', () => {
    // Entering at exactly `√(2g·2.5R)` should put the normal force at the top within a
    // whisker of zero — the same number `loopMinimumHeight` reports.
    const radius = 1;
    const track = arc(radius, 0, Math.PI, 0.3);
    const uTop = track.nearestParameter(...arcPoint(radius, Math.PI));
    const bead = makeBead({
      track,
      u: track.nearestParameter(0, 0),
      speed: releaseHeightSpeed(loopMinimumHeight(radius)),
    });
    const solver = new ConstrainedSolver({ track });
    let atTop = Number.POSITIVE_INFINITY;
    for (let i = 0; i < 40000; i++) {
      solver.step(bead, 1e-4);
      atTop = Math.min(atTop, Math.abs(solver.diagnostics.normalForce));
      if (bead.u >= uTop) break;
    }
    // And the speed it arrives with is `√(gR)`, the other half of the same statement.
    expect(ratio(bead.speed, loopMinimumSpeed(radius))).toBeCloseTo(1, 4);
    expect(atTop).toBeLessThan(0.01 * STANDARD_GRAVITY);
  });

  it('computes the normal force from the state alone, without a solver', () => {
    const radius = 1;
    const track = arc(radius, 0, Math.PI, 0.3);
    const bottom = track.nearestParameter(0, 0);
    // At rest at the bottom, the track just carries the weight.
    expect(beadNormalForce(track, { mass: 2, u: bottom, speed: 0 })).toBeCloseTo(
      2 * STANDARD_GRAVITY,
      3,
    );
    // Moving, it carries the weight plus the centripetal demand `mv²/R`.
    expect(beadNormalForce(track, { mass: 2, u: bottom, speed: 3 })).toBeCloseTo(
      2 * STANDARD_GRAVITY + (2 * 9) / radius,
      3,
    );
    // A sideways applied force presses on the track too, when the track is curved to
    // meet it — here at the bottom the normal is vertical, so a horizontal push does not.
    expect(
      beadNormalForce(track, { mass: 2, u: bottom, speed: 0 }, STANDARD_GRAVITY, 50, 0),
    ).toBeCloseTo(2 * STANDARD_GRAVITY, 2);
  });
});

describe('the integrator and the energy account', () => {
  it('cuts the energy error by sixteen when the step is halved', () => {
    // RK4 is fourth order, so this ratio is the one number that says the integrator is
    // the one it claims to be. `maxArcStep` is opened up so neither run sub-cycles —
    // otherwise the coarse run would quietly be taking the fine run's step.
    const radius = 1;
    const track = arc(radius, -1, 1, 0.6);
    const config: ConstrainedConfig = { track, maxArcStep: 1e9 };
    const coarse = worstDrift(makeBead({ track, position: arcPoint(radius, 1) }), config, 8e-3, 250);
    const fine = worstDrift(makeBead({ track, position: arcPoint(radius, 1) }), config, 4e-3, 500);
    expect(coarse.substeps).toBe(1);
    expect(fine.substeps).toBe(1);
    expect(coarse.worst).toBeGreaterThan(0);
    expect(fine.worst).toBeGreaterThan(0);
    expect(ratio(coarse.worst, fine.worst)).toBeGreaterThan(10);
    expect(ratio(coarse.worst, fine.worst)).toBeLessThan(24);
  });

  it('sub-cycles a step too coarse for the speed, up to its ceiling', () => {
    const track = makeRampTrack({ length: 1000, angle: -Math.PI / 4 });
    const fast = makeBead({ track, speed: 100 });
    // 100 m/s across 40 ms is 4 m, against a default limit of 1000/256 ≈ 3.9 m.
    const capped = new ConstrainedSolver({ track });
    capped.step(fast, 0.04);
    expect(capped.diagnostics.substeps).toBe(2);

    const tight = new ConstrainedSolver({ track, maxArcStep: 0.1, maxSubsteps: 64 });
    tight.step(makeBead({ track, speed: 100 }), 0.04);
    expect(tight.diagnostics.substeps).toBe(40);

    // And the ceiling holds: 40 wanted, 8 allowed.
    const limited = new ConstrainedSolver({ track, maxArcStep: 0.1 });
    limited.step(makeBead({ track, speed: 100 }), 0.04);
    expect(limited.diagnostics.substeps).toBe(8);

    const gentle = new ConstrainedSolver({ track });
    gentle.step(makeBead({ track, speed: 1 }), 0.04);
    expect(gentle.diagnostics.substeps).toBe(1);
  });

  it('treats a zero step as a measurement and a non-finite one as an error', () => {
    const track = arc(1, 0, Math.PI / 2, 0.4);
    const bead = makeBead({ track, position: arcPoint(1, Math.PI / 2) });
    const solver = new ConstrainedSolver({ track });
    solver.step(bead, 0);
    expect(solver.diagnostics.steps).toBe(0);
    expect(solver.diagnostics.substeps).toBe(0);
    expect(solver.diagnostics.time).toBe(0);
    expect(bead.speed).toBe(0);
    // Released level with the centre, the track carries only the perpendicular part of
    // the weight — which at 90 degrees round the arc is none of it.
    expect(solver.diagnostics.normalForce).toBeCloseTo(0, 2);
    expect(solver.diagnostics.slopeAngle).toBeCloseTo(Math.PI / 2, 3);
    expect(() => solver.step(bead, Number.NaN)).toThrow('dt must be finite');
    expect(() => solver.step(bead, Number.POSITIVE_INFINITY)).toThrow('dt must be finite');
  });

  it('refuses to step a bead that has already gone non-finite', () => {
    const track = makeRampTrack({ length: 10, angle: 0 });
    const bead = makeBead({ track });
    bead.speed = Number.NaN;
    expect(() => new ConstrainedSolver({ track }).step(bead, 1e-3)).toThrow('not finite');
  });

  it('is mass-independent when nothing but gravity and friction act', () => {
    // Gravity's tangential pull and Coulomb friction both scale with the mass, so they
    // both cancel. A power-of-two mass makes the cancellation bit-exact, which is a
    // stronger statement than "close".
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 257 });
    const light = makeBead({ track, u: track.uMin, mass: 1 });
    const heavy = makeBead({ track, u: track.uMin, mass: 1024 });
    const a = new ConstrainedSolver({ track, friction: 0.1 });
    const b = new ConstrainedSolver({ track, friction: 0.1 });
    for (let i = 0; i < 2000; i++) {
      a.step(light, 1e-3);
      b.step(heavy, 1e-3);
    }
    expect(heavy.u).toBe(light.u);
    expect(heavy.speed).toBe(light.speed);
    // The energies do scale, of course.
    expect(ratio(b.diagnostics.thermalEnergy, a.diagnostics.thermalEnergy)).toBeCloseTo(1024, 9);
  });

  it('books the work an applied force does', () => {
    // A level track, no gravity, a steady push: the work done is the kinetic energy
    // gained, exactly. `F = 2 N`, `m = 2 kg`, so `a = 1 m/s²` and one second buys half a
    // metre and one joule.
    const track = makeRampTrack({ length: 100, angle: 0 });
    const bead = makeBead({ track, mass: 2 });
    const solver = new ConstrainedSolver({
      track,
      gravity: 0,
      appliedForce: [2, 0],
    });
    for (let i = 0; i < 1000; i++) solver.step(bead, 1e-3);
    expect(ratio(bead.speed, 1)).toBeCloseTo(1, 11);
    expect(ratio(bead.u, 0.5)).toBeCloseTo(1, 11);
    expect(solver.diagnostics.appliedWork).toBeCloseTo(1, 8);
    expect(solver.diagnostics.appliedWork).toBeCloseTo(beadKineticEnergy(bead), 8);
    // The books account for it, so the drift stays at zero rather than growing by 1 J.
    expect(Math.abs(solver.diagnostics.energyDrift)).toBeLessThan(1e-8);
  });

  it('leaves the energy projection off, and says so when it is on', () => {
    // Decision 6: a correction is legitimate only when its size is visible. Off, the
    // drift is whatever the integrator earned; on, the drift is gone and the projection
    // reports exactly how much it moved to get there.
    const radius = 1;
    const track = arc(radius, -1, 1, 0.6);
    const plain = new ConstrainedSolver({ track, maxArcStep: 1e9 });
    const propped = new ConstrainedSolver({
      track,
      maxArcStep: 1e9,
      energyProjection: true,
    });
    const a = makeBead({ track, position: arcPoint(radius, 1) });
    const b = makeBead({ track, position: arcPoint(radius, 1) });
    for (let i = 0; i < 400; i++) {
      plain.step(a, 8e-3);
      propped.step(b, 8e-3);
    }
    expect(plain.diagnostics.projectionWork).toBe(0);
    expect(Math.abs(plain.diagnostics.energyDrift)).toBeGreaterThan(0);
    expect(Math.abs(propped.diagnostics.energyDrift)).toBeLessThan(1e-12);
    expect(propped.diagnostics.projectionWork).toBeGreaterThan(0);
  });

  it('runs a whole simulation in one call, identically', () => {
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 129 });
    const config: ConstrainedConfig = { track, friction: 0.05 };
    const oneShot = makeBead({ track, u: track.uMin });
    const stepped = makeBead({ track, u: track.uMin });
    const diagnostics = simulateBead(oneShot, config, 1e-3, 500);
    const solver = new ConstrainedSolver(config);
    solver.step(stepped, 0);
    for (let i = 0; i < 500; i++) solver.step(stepped, 1e-3);
    // Same code path, same order, so bit-exact rather than close.
    expect(oneShot.u).toBe(stepped.u);
    expect(oneShot.speed).toBe(stepped.speed);
    expect(diagnostics.steps).toBe(500);
    expect(() => simulateBead(oneShot, config, 1e-3, -1)).toThrow('non-negative integer');
    expect(() => simulateBead(oneShot, config, 1e-3, 2.5)).toThrow('non-negative integer');
  });

  it('clears its clock and its books on reset', () => {
    const track = makeParabolicTrack({ halfWidth: 4, depth: 2, samples: 129 });
    const bead = makeBead({ track, u: track.uMin });
    const solver = new ConstrainedSolver({ track, friction: 0.2 });
    for (let i = 0; i < 500; i++) solver.step(bead, 1e-3);
    expect(solver.diagnostics.thermalEnergy).toBeGreaterThan(0);
    const held = solver.diagnostics;
    solver.reset();
    // The same object, cleared — a scene holding `solver.diagnostics` keeps reading it.
    expect(held).toBe(solver.diagnostics);
    expect(solver.diagnostics.steps).toBe(0);
    expect(solver.diagnostics.time).toBe(0);
    expect(solver.diagnostics.thermalEnergy).toBe(0);
    expect(solver.diagnostics.leftTrack).toBeFalsy();
    // And the baseline is recaptured, so the drift is measured from the new start.
    const fresh = makeBead({ track, u: track.uMin });
    for (let i = 0; i < 500; i++) solver.step(fresh, 1e-3);
    expect(Math.abs(solver.diagnostics.energyDrift)).toBeLessThan(1e-9);
  });

  it('rejects the configurations it cannot honour', () => {
    const track = makeRampTrack({ length: 10, angle: 0 });
    expect(() => new ConstrainedSolver({ track, gravity: Number.NaN })).toThrow(
      'gravity must be finite',
    );
    expect(() => new ConstrainedSolver({ track, friction: -1 })).toThrow('friction');
    expect(() => new ConstrainedSolver({ track, endRestitution: 1.5 })).toThrow(
      'endRestitution',
    );
    expect(() => new ConstrainedSolver({ track, endRestitution: -0.1 })).toThrow(
      'endRestitution',
    );
    expect(() => new ConstrainedSolver({ track, maxSubsteps: 0 })).toThrow('maxSubsteps');
    expect(() => new ConstrainedSolver({ track, maxSubsteps: 2.5 })).toThrow('maxSubsteps');
    expect(() => new ConstrainedSolver({ track, maxArcStep: 0 })).toThrow('maxArcStep');
    expect(() => new ConstrainedSolver({ track, appliedForce: [1] })).toThrow('appliedForce');
    expect(() => new ConstrainedSolver({ track, appliedForce: [1, 0, 1] })).toThrow(
      'out of plane',
    );
    expect(() => new ConstrainedSolver({ track, appliedForce: [Number.NaN, 0] })).toThrow(
      'appliedForce must be finite',
    );
  });
});

describe('running off the end', () => {
  it('bounces without inventing or destroying energy', () => {
    // The bounce sets the speed from the energy budget at the clamped position, not by
    // negating whatever the bead arrived with — otherwise the position snap would quietly
    // add or remove the potential energy of the overshoot.
    const track = makeRampTrack({ length: 5, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({ track, maxArcStep: 1e9 });
    solver.step(bead, 0);
    const start = solver.diagnostics.totalEnergy;
    let bounced = false;
    let highest = -Infinity;
    for (let i = 0; i < 4000; i++) {
      solver.step(bead, 1e-3);
      if (bead.speed < 0) bounced = true;
      if (bounced) highest = Math.max(highest, solver.diagnostics.y);
      // The bounce is inside the account, so the total never moves — not on average
      // across the bounce, but at the very step it happens.
      expect(Math.abs(solver.diagnostics.totalEnergy - start)).toBeLessThan(1e-9);
    }
    expect(bounced).toBeTruthy();
    expect(solver.diagnostics.thermalEnergy).toBe(0);
    // A perfectly elastic bounce sends it back up to the height it started at, and the
    // clamp means it cannot come back higher than that.
    expect(highest).toBeGreaterThan(-1e-5);
    expect(highest).toBeLessThanOrEqual(0);
  });

  it('books the energy a lossy bounce took', () => {
    const track = makeRampTrack({ length: 5, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({
      track,
      endRestitution: 0.5,
      maxArcStep: 1e9,
    });
    solver.step(bead, 0);
    const start = solver.diagnostics.totalEnergy;
    for (let i = 0; i < 2000; i++) solver.step(bead, 1e-3);
    expect(solver.diagnostics.thermalEnergy).toBeGreaterThan(0);
    // A half-restitution bounce keeps a quarter of the kinetic energy, and the other
    // three quarters are on the books rather than gone.
    expect(Math.abs(solver.diagnostics.totalEnergy - start)).toBeLessThan(1e-9);
  });

  it('parks the bead at the end when told to stop, and books the rest', () => {
    const track = makeRampTrack({ length: 5, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({
      track,
      endBehavior: 'stop',
      maxArcStep: 1e9,
    });
    solver.step(bead, 0);
    const start = solver.diagnostics.totalEnergy;
    for (let i = 0; i < 3000; i++) solver.step(bead, 1e-3);
    expect(bead.u).toBe(track.uMax);
    expect(bead.speed).toBe(0);
    expect(solver.diagnostics.atEnd).toBeTruthy();
    // All the kinetic energy it had went to heat, and the total is unchanged.
    expect(solver.diagnostics.thermalEnergy).toBeCloseTo(
      STANDARD_GRAVITY * 2.5,
      6,
    );
    expect(Math.abs(solver.diagnostics.totalEnergy - start)).toBeLessThan(1e-9);
  });

  it('lets the bead coast off a track that stays open', () => {
    // The spline extrapolates along its end tangent rather than continuing the cubic, so
    // the bead runs onto a straight ramp instead of being flung by a curve that grows
    // without bound.
    const track = makeRampTrack({ length: 5, angle: -Math.PI / 6 });
    const bead = makeBead({ track });
    const solver = new ConstrainedSolver({
      track,
      endBehavior: 'open',
      maxArcStep: 1e9,
    });
    for (let i = 0; i < 2000; i++) solver.step(bead, 1e-3);
    expect(bead.u).toBeGreaterThan(track.uMax);
    expect(bead.speed).toBeGreaterThan(0);
    expect(beadIsFinite(bead)).toBeTruthy();
    // Still on the same straight line, extrapolated.
    const [x, y] = beadPosition(track, bead);
    expect(y / x).toBeCloseTo(-Math.tan(Math.PI / 6), 10);
    // And still accelerating at the same rate, because the ramp continues.
    expect(ratio(solver.diagnostics.energyDrift, 1)).toBeCloseTo(0, 9);
  });
});
