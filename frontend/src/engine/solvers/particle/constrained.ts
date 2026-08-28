/**
 * Numora — a bead constrained to a spline track, with Coulomb friction and an
 * energy account that closes.
 *
 * This is Energy Skate Park: a skater on a curved wire, a bar chart that has to add up,
 * and a loop the skater falls off if they enter it too slowly. Seven decisions, each
 * naming the silent failure it prevents.
 *
 * **1. The track is parameterised, not a graph.** Two splines `x(u)`, `y(u)` rather than
 * one `y(x)`. A loop-the-loop is multivalued in x, and so is a vertical drop and an
 * overhang; a graph formulation cannot represent the one track the simulation is famous
 * for. The cost is that `u` is not arc length and not x, so every geometric quantity has
 * to divide by `|dr/du|` — which is why that factor is a named method rather than an
 * inline `Math.hypot` at nine call sites.
 *
 * **2. The state is `(u, v)` — track parameter and signed speed along the tangent — so
 * the constraint is satisfied identically rather than approximately.** There is no `y` in
 * the state to drift away from the wire. The usual formulation carries `(x, y, vx, vy)`
 * with a Lagrange multiplier, needs a position projection every step, and still walks off
 * the track over a long run; here there is nothing to project, because the position is
 * computed from `u` and cannot disagree with the spline. That is the whole reason this
 * module has no `constraintDrift`: the geometric drift is exactly zero, and the only
 * error left is energy error, which decision 5 puts on the books.
 *
 * **3. Chord-length parameterisation.** `u` runs along cumulative straight-line distance
 * between the given points, not their index. Index parameterisation on unevenly spaced
 * points makes `|dr/du|` swing by whatever the spacing ratio is — a track digitised with
 * a dense curve and a sparse straight would have the bead apparently sprint down the
 * sparse part, because the same `du` covers ten times the ground there.
 *
 * **4. Coulomb friction is applied outside the Runge–Kutta stage, and clamped.** The
 * same failure as an axle-friction torque: `sign(v)` inside an RK stage means the last
 * step before rest overshoots through zero, friction reverses to oppose the new
 * direction, and a skater who should be parked in the bowl buzzes about the bottom
 * forever, spending energy it does not have. Clamped, the bead stops dead — and the
 * static-friction condition `μ ≥ |tan θ|` falls out of the clamp rather than being coded
 * as a second rule that could disagree with the first.
 *
 * **5. Thermal energy is measured, not modelled.** Every dissipative branch reports the
 * kinetic energy it actually removed, rather than an integral of `μN·v` computed
 * alongside. The two differ by the integrator's error, and only the measured one makes
 * `kinetic + potential + thermal − appliedWork` constant to rounding however coarse the
 * step is. That sum is the bar chart, and a bar chart that does not add up is worse than
 * no bar chart.
 *
 * **6. Energy projection exists, is off by default, and reports what it did.** Rescaling
 * the speed each step to restore the energy books is the standard fix for a drifting
 * constrained integrator, and it is also how a wrong model hides. It is legitimate only
 * when its size is visible, so `diagnostics.projectionWork` accumulates every joule the
 * projection moved: a scene can show that the answer needed no help, or that it needed a
 * great deal.
 *
 * **7. Leaving the track is reported, not simulated.** A negative normal force means the
 * wire would have to *pull* the bead inward to keep it on, which a wire does and a
 * skateboard does not. The frame it happens in is flagged and the bead stays on the
 * track. Launching into free flight here would need a re-attachment search with no
 * natural bound, and a solver that sometimes silently becomes a different solver is the
 * hardest kind of wrong to see.
 */

import { makeCubicSpline } from '../symbolic/calculus';
import type { CubicSpline } from '../symbolic/calculus';

/**
 * Standard gravity, m/s². Restated rather than imported: this module is L2 and
 * `engine/units.ts` is above it. The test suite guards the two against drift.
 */
export const STANDARD_GRAVITY = 9.80665;

/** Below this `|dr/du|` a parameterisation has no usable tangent. */
const CUSP_TOLERANCE = 1e-9;

/** Four-point Gauss–Legendre nodes on [-1, 1], for the arc-length table. */
const GAUSS_NODES = [
  -0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526,
];
const GAUSS_WEIGHTS = [
  0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538,
];

// ---------------------------------------------------------------------------
// Closed forms
//
// The results a scene labels a diagram with, and the oracles the solver is checked
// against. Keeping them here rather than in the test file means a caption and an
// assertion cannot drift apart.
// ---------------------------------------------------------------------------

/** Speed reached falling through `height` from rest: `√(2gh)`. */
export function releaseHeightSpeed(height: number, gravity = STANDARD_GRAVITY): number {
  if (!Number.isFinite(height) || height < 0) return NaN;
  return Math.sqrt(2 * gravity * height);
}

/** Height a given speed can climb to: `v²/2g`. */
export function speedRiseHeight(speed: number, gravity = STANDARD_GRAVITY): number {
  if (gravity <= 0) return NaN;
  return (speed * speed) / (2 * gravity);
}

/**
 * Speed at the top of a loop of `radius` at which the track stops pushing: `√(gR)`.
 * Below it the wire would have to pull, and a skateboard cannot.
 */
export function loopMinimumSpeed(radius: number, gravity = STANDARD_GRAVITY): number {
  if (!(radius > 0)) return NaN;
  return Math.sqrt(gravity * radius);
}

/**
 * Release height that just clears a loop of `radius`: `2.5R`, independent of gravity and
 * of mass. Two and a half radii, not two — the extra half is the `√(gR)` the bead must
 * still be carrying at the top.
 */
export function loopMinimumHeight(radius: number): number {
  if (!(radius > 0)) return NaN;
  return 2.5 * radius;
}

/**
 * Normal force on a bead at the bottom of a circular dip of `radius`, released from
 * `height` above it: `mg(1 + 2h/R)`. Three times its weight from one radius up.
 */
export function dipNormalForce(
  mass: number,
  radius: number,
  height: number,
  gravity = STANDARD_GRAVITY,
): number {
  if (!(radius > 0)) return NaN;
  return mass * gravity * (1 + (2 * height) / radius);
}

/** Whether static friction alone holds a bead on a slope: `μ ≥ |tan θ|`. */
export function staticFrictionHolds(slopeAngle: number, friction: number): boolean {
  return friction >= Math.abs(Math.tan(slopeAngle));
}

/**
 * Downhill acceleration of a bead sliding on a straight slope:
 * `g(sin θ − μ cos θ)`, and exactly zero when static friction holds it.
 */
export function rampAcceleration(
  slopeAngle: number,
  friction = 0,
  gravity = STANDARD_GRAVITY,
): number {
  const theta = Math.abs(slopeAngle);
  if (staticFrictionHolds(theta, friction)) return 0;
  return gravity * (Math.sin(theta) - friction * Math.cos(theta));
}

/** Heat generated dragging a bead `distance` along a slope: `μ mg cos θ · d`. */
export function frictionHeat(
  mass: number,
  distance: number,
  slopeAngle: number,
  friction: number,
  gravity = STANDARD_GRAVITY,
): number {
  return friction * mass * gravity * Math.cos(slopeAngle) * Math.abs(distance);
}

// ---------------------------------------------------------------------------
// The track
// ---------------------------------------------------------------------------

/** One digitised point of a track, in world units. */
export interface TrackPoint {
  x: number;
  y: number;
}

export interface Track {
  /** Parameter at the first point. Always 0. */
  readonly uMin: number;
  /** Parameter at the last point: the total chord length of the given points. */
  readonly uMax: number;
  /** World position of the bead at parameter `u`. */
  positionAt(u: number): [number, number];
  /** `dr/du`. Not a unit vector — its length is the parameterisation's stretch. */
  derivativeAt(u: number): [number, number];
  /** `d²r/du²`. */
  secondDerivativeAt(u: number): [number, number];
  /** `|dr/du|`: world distance per unit parameter. Never zero on a valid track. */
  speedFactorAt(u: number): number;
  /** Unit tangent, in the direction of increasing `u`. */
  unitTangentAt(u: number): [number, number];
  /** Unit normal: the tangent turned a quarter turn counter-clockwise. */
  unitNormalAt(u: number): [number, number];
  /** Angle of the tangent above the horizontal, in `(-π, π]`. */
  slopeAngleAt(u: number): number;
  /** Signed curvature, positive where the track bends toward the unit normal. */
  curvatureAt(u: number): number;
  /** Height above the world origin. */
  heightAt(u: number): number;
  /** Arc length from `uMin` to `u`, by four-point Gauss quadrature per segment. */
  arcLengthAt(u: number): number;
  /** Arc length of the whole track. */
  totalArcLength(): number;
  /** Inverse of `arcLengthAt`, by bisection then Newton. */
  uAtArcLength(s: number): number;
  /** Parameter of the point on the track closest to a world position. */
  nearestParameter(x: number, y: number): number;
  /** `u` clamped to the track's own range. */
  clampParameter(u: number): number;
}

/**
 * A cubic-spline track through the given points, parameterised by cumulative chord
 * length.
 *
 * Two or more points are needed; two give a straight ramp, because a natural cubic
 * spline through two knots is the straight line between them.
 *
 * The spline is *natural*, so its second derivative — and therefore the curvature, and
 * therefore the centripetal part of the normal force — is pinned to zero at both ends.
 * Sample past the stretch of track that matters: a bead measured at the very end of a
 * digitised arc reports no curvature and no centripetal force, which reads as a physics
 * bug rather than as a boundary condition.
 */
export function makeTrack(points: readonly TrackPoint[]): Track {
  if (points.length < 2) {
    throw new Error('makeTrack: a track needs at least two points');
  }
  for (const p of points) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) {
      throw new Error('makeTrack: track points must be finite');
    }
  }

  // Chord-length parameterisation: `u` advances by the straight-line distance between
  // consecutive points, so `|dr/du|` stays near 1 whatever the digitising density.
  const us: number[] = [0];
  for (let i = 1; i < points.length; i++) {
    const dx = points[i].x - points[i - 1].x;
    const dy = points[i].y - points[i - 1].y;
    const chord = Math.hypot(dx, dy);
    if (!(chord > CUSP_TOLERANCE)) {
      throw new Error(`makeTrack: points ${i - 1} and ${i} coincide, leaving no tangent`);
    }
    us.push(us[i - 1] + chord);
  }

  const xs: number[] = points.map((p) => p.x);
  const ys: number[] = points.map((p) => p.y);
  const sx: CubicSpline = makeCubicSpline(us, xs);
  const sy: CubicSpline = makeCubicSpline(us, ys);

  const uMin = us[0];
  const uMax = us[us.length - 1];

  function derivative(u: number): [number, number] {
    return [sx.slopeAt(u), sy.slopeAt(u)];
  }

  function speedFactor(u: number): number {
    return Math.hypot(sx.slopeAt(u), sy.slopeAt(u));
  }

  // A cusp anywhere the bead can reach would make its equation of motion divide by zero.
  // Checked at the knots and the segment midpoints, which is where a chord-length
  // parameterisation would produce one if the points doubled back on themselves.
  for (let i = 0; i < us.length; i++) {
    if (!(speedFactor(us[i]) > CUSP_TOLERANCE)) {
      throw new Error(`makeTrack: the track has a cusp at point ${i} and no tangent there`);
    }
    if (i + 1 < us.length) {
      const mid = 0.5 * (us[i] + us[i + 1]);
      if (!(speedFactor(mid) > CUSP_TOLERANCE)) {
        throw new Error(`makeTrack: the track doubles back between points ${i} and ${i + 1}`);
      }
    }
  }

  /** `∫|dr/du| du` over `[a, b]`, four-point Gauss — exact enough that the table is
   * limited by the spline's own accuracy rather than by the quadrature. */
  function segmentLength(a: number, b: number): number {
    const half = 0.5 * (b - a);
    const mid = 0.5 * (a + b);
    let total = 0;
    for (let k = 0; k < GAUSS_NODES.length; k++) {
      total += GAUSS_WEIGHTS[k] * speedFactor(mid + half * GAUSS_NODES[k]);
    }
    return total * half;
  }

  // Cumulative arc length at each knot, built once.
  const cumulative: number[] = [0];
  for (let i = 1; i < us.length; i++) {
    cumulative.push(cumulative[i - 1] + segmentLength(us[i - 1], us[i]));
  }
  const total = cumulative[cumulative.length - 1];

  function knotBefore(u: number): number {
    if (u <= us[0]) return 0;
    if (u >= us[us.length - 1]) return us.length - 2;
    let lo = 0;
    let hi = us.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (us[mid] <= u) lo = mid;
      else hi = mid;
    }
    return lo;
  }

  function arcLengthAt(u: number): number {
    // Off the ends the spline extrapolates along its end tangent, so the arc length
    // continues linearly rather than stopping — a bead that overshoots keeps a
    // meaningful odometer reading.
    if (u <= uMin) return -segmentLength(u, uMin);
    if (u >= uMax) return total + segmentLength(uMax, u);
    const i = knotBefore(u);
    return cumulative[i] + segmentLength(us[i], u);
  }

  function uAtArcLength(s: number): number {
    if (!Number.isFinite(s)) return NaN;
    if (s <= 0) return uMin + s / speedFactor(uMin);
    if (s >= total) return uMax + (s - total) / speedFactor(uMax);
    let lo = uMin;
    let hi = uMax;
    // Bisect on the monotone arc-length function, then let Newton finish: `ds/du` is
    // exactly `|dr/du|`, so the refinement is one division.
    for (let i = 0; i < 60 && hi - lo > 1e-14 * (1 + Math.abs(hi)); i++) {
      const mid = 0.5 * (lo + hi);
      if (arcLengthAt(mid) < s) lo = mid;
      else hi = mid;
    }
    let u = 0.5 * (lo + hi);
    for (let i = 0; i < 3; i++) {
      const w = speedFactor(u);
      if (!(w > CUSP_TOLERANCE)) break;
      u -= (arcLengthAt(u) - s) / w;
    }
    return u;
  }

  function nearestParameter(x: number, y: number): number {
    // Coarse scan at eight samples per segment, then golden section inside the winning
    // bracket. A single Newton from a bad start would happily converge to the far side
    // of a loop.
    const samples = Math.max(32, 8 * (us.length - 1));
    const span = uMax - uMin;
    let bestU = uMin;
    let bestD = Number.POSITIVE_INFINITY;
    for (let i = 0; i <= samples; i++) {
      const u = uMin + (span * i) / samples;
      const px = sx.at(u);
      const py = sy.at(u);
      const d = (px - x) ** 2 + (py - y) ** 2;
      if (d < bestD) {
        bestD = d;
        bestU = u;
      }
    }
    const h = span / samples;
    let lo = Math.max(uMin, bestU - h);
    let hi = Math.min(uMax, bestU + h);
    const phi = 0.5 * (Math.sqrt(5) - 1);
    let c = hi - phi * (hi - lo);
    let d = lo + phi * (hi - lo);
    const dist = (u: number) => (sx.at(u) - x) ** 2 + (sy.at(u) - y) ** 2;
    let fc = dist(c);
    let fd = dist(d);
    for (let i = 0; i < 80 && hi - lo > 1e-13 * (1 + Math.abs(hi)); i++) {
      if (fc < fd) {
        hi = d;
        d = c;
        fd = fc;
        c = hi - phi * (hi - lo);
        fc = dist(c);
      } else {
        lo = c;
        c = d;
        fc = fd;
        d = lo + phi * (hi - lo);
        fd = dist(d);
      }
    }
    return 0.5 * (lo + hi);
  }

  return {
    uMin,
    uMax,
    positionAt(u) {
      return [sx.at(u), sy.at(u)];
    },
    derivativeAt: derivative,
    secondDerivativeAt(u) {
      return [sx.curvatureAt(u), sy.curvatureAt(u)];
    },
    speedFactorAt: speedFactor,
    unitTangentAt(u) {
      const dx = sx.slopeAt(u);
      const dy = sy.slopeAt(u);
      const w = Math.hypot(dx, dy);
      return [dx / w, dy / w];
    },
    unitNormalAt(u) {
      const dx = sx.slopeAt(u);
      const dy = sy.slopeAt(u);
      const w = Math.hypot(dx, dy);
      return [-dy / w, dx / w];
    },
    slopeAngleAt(u) {
      return Math.atan2(sy.slopeAt(u), sx.slopeAt(u));
    },
    curvatureAt(u) {
      const dx = sx.slopeAt(u);
      const dy = sy.slopeAt(u);
      const ddx = sx.curvatureAt(u);
      const ddy = sy.curvatureAt(u);
      const w = Math.hypot(dx, dy);
      return (dx * ddy - dy * ddx) / (w * w * w);
    },
    heightAt(u) {
      return sy.at(u);
    },
    arcLengthAt,
    totalArcLength() {
      return total;
    },
    uAtArcLength,
    nearestParameter,
    clampParameter(u) {
      return Math.min(uMax, Math.max(uMin, u));
    },
  };
}

/** A straight ramp of `length` rising at `angle` from `(x0, y0)`. */
export function makeRampTrack(spec: {
  length: number;
  angle: number;
  x0?: number;
  y0?: number;
}): Track {
  const { length, angle, x0 = 0, y0 = 0 } = spec;
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new Error('makeRampTrack: length must be a positive finite number');
  }
  return makeTrack([
    { x: x0, y: y0 },
    { x: x0 + length * Math.cos(angle), y: y0 + length * Math.sin(angle) },
  ]);
}

/**
 * A parabolic half-pipe: `y = depth·(x/halfWidth)²` across `[-halfWidth, halfWidth]`,
 * with its floor at the origin. The skate-park bowl.
 */
export function makeParabolicTrack(spec: {
  halfWidth: number;
  depth: number;
  samples?: number;
}): Track {
  const { halfWidth, depth, samples = 129 } = spec;
  if (!(halfWidth > 0) || !Number.isFinite(halfWidth)) {
    throw new Error('makeParabolicTrack: halfWidth must be a positive finite number');
  }
  if (!(samples >= 3) || !Number.isInteger(samples)) {
    throw new Error('makeParabolicTrack: samples must be an integer of at least 3');
  }
  const points: TrackPoint[] = [];
  for (let i = 0; i < samples; i++) {
    const x = -halfWidth + (2 * halfWidth * i) / (samples - 1);
    points.push({ x, y: depth * (x / halfWidth) ** 2 });
  }
  return makeTrack(points);
}

/**
 * A circular arc of `radius`, swept from `startAngle` to `endAngle`, with angle measured
 * from the bottom of the circle so that `0` is the floor and `π` is the top of a loop.
 * The centre sits at `(centerX, centerY + radius)`, putting the arc's `0` point at
 * `(centerX, centerY)`.
 *
 * Sample past the part of the arc being measured — see `makeTrack` on the natural
 * spline's zero curvature at its ends.
 */
export function makeCircularTrack(spec: {
  radius: number;
  startAngle: number;
  endAngle: number;
  centerX?: number;
  centerY?: number;
  samples?: number;
}): Track {
  const { radius, startAngle, endAngle, centerX = 0, centerY = 0, samples = 257 } = spec;
  if (!(radius > 0) || !Number.isFinite(radius)) {
    throw new Error('makeCircularTrack: radius must be a positive finite number');
  }
  if (!(samples >= 3) || !Number.isInteger(samples)) {
    throw new Error('makeCircularTrack: samples must be an integer of at least 3');
  }
  if (!(Math.abs(endAngle - startAngle) > 0)) {
    throw new Error('makeCircularTrack: the arc must sweep a non-zero angle');
  }
  const points: TrackPoint[] = [];
  for (let i = 0; i < samples; i++) {
    const phi = startAngle + ((endAngle - startAngle) * i) / (samples - 1);
    points.push({
      x: centerX + radius * Math.sin(phi),
      y: centerY + radius * (1 - Math.cos(phi)),
    });
  }
  return makeTrack(points);
}

// ---------------------------------------------------------------------------
// The bead
// ---------------------------------------------------------------------------

/**
 * A bead's whole state: which point of the track it is at, and how fast it is moving
 * along the tangent there. Two numbers, because a bead on a wire has one degree of
 * freedom — see decision 2.
 */
export interface BeadState {
  mass: number;
  /** Track parameter. */
  u: number;
  /** Signed speed along the increasing-`u` tangent. */
  speed: number;
}

export interface BeadSpec {
  track: Track;
  mass?: number;
  /** Place by track parameter. */
  u?: number;
  /** Place by distance along the track from its start. */
  arcPosition?: number;
  /** Place at the track point nearest a world position. */
  position?: readonly number[];
  /** Signed speed along the tangent. Defaults to rest. */
  speed?: number;
}

/** A bead placed on a track. Exactly one of `u`, `arcPosition`, `position` may be given. */
export function makeBead(spec: BeadSpec): BeadState {
  const { track, mass = 1, speed = 0 } = spec;
  const placements = [spec.u, spec.arcPosition, spec.position].filter((p) => p !== undefined);
  if (placements.length > 1) {
    throw new Error('makeBead: give at most one of u, arcPosition, position');
  }
  if (!(mass > 0) || !Number.isFinite(mass)) {
    throw new Error('makeBead: mass must be a positive finite number');
  }
  if (!Number.isFinite(speed)) {
    throw new Error('makeBead: speed must be finite');
  }

  let u: number;
  if (spec.u !== undefined) {
    if (!Number.isFinite(spec.u)) throw new Error('makeBead: u must be finite');
    u = spec.u;
  } else if (spec.arcPosition !== undefined) {
    if (!Number.isFinite(spec.arcPosition)) {
      throw new Error('makeBead: arcPosition must be finite');
    }
    u = track.uAtArcLength(spec.arcPosition);
  } else if (spec.position !== undefined) {
    const p = spec.position;
    if (p.length < 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
      throw new Error('makeBead: position must be a finite [x, y]');
    }
    if (p.length > 2 && p[2] !== 0) {
      throw new Error('makeBead: position is out of plane; this solver is 2D');
    }
    u = track.nearestParameter(p[0], p[1]);
  } else {
    u = track.uMin;
  }

  return { mass, u, speed };
}

export function cloneBead(state: BeadState): BeadState {
  return { mass: state.mass, u: state.u, speed: state.speed };
}

export function beadIsFinite(state: BeadState): boolean {
  return Number.isFinite(state.u) && Number.isFinite(state.speed) && state.mass > 0;
}

/** World position of the bead. */
export function beadPosition(track: Track, state: BeadState): [number, number] {
  return track.positionAt(state.u);
}

/** World velocity of the bead: its signed speed along the unit tangent. */
export function beadVelocity(track: Track, state: BeadState): [number, number] {
  const [tx, ty] = track.unitTangentAt(state.u);
  return [tx * state.speed, ty * state.speed];
}

/** `½mv²`. The speed is already the physical speed, so there is no factor to remember. */
export function beadKineticEnergy(state: BeadState): number {
  return 0.5 * state.mass * state.speed * state.speed;
}

/** `mgy`, with the world origin as the datum. */
export function beadPotentialEnergy(
  track: Track,
  state: BeadState,
  gravity = STANDARD_GRAVITY,
): number {
  return state.mass * gravity * track.heightAt(state.u);
}

/** Kinetic plus potential. Thermal is the solver's to track, not the state's. */
export function beadMechanicalEnergy(
  track: Track,
  state: BeadState,
  gravity = STANDARD_GRAVITY,
): number {
  return beadKineticEnergy(state) + beadPotentialEnergy(track, state, gravity);
}

/**
 * Normal force the track exerts, along the unit normal: `mv²κ − F·n`.
 *
 * Positive means the track pushes the bead toward the inside of the bend. Negative means
 * it would have to pull, which a wire can and a skateboard cannot — see decision 7.
 */
export function beadNormalForce(
  track: Track,
  state: BeadState,
  gravity = STANDARD_GRAVITY,
  forceX = 0,
  forceY = 0,
): number {
  const [nx, ny] = track.unitNormalAt(state.u);
  const kappa = track.curvatureAt(state.u);
  const external = forceX * nx + (forceY - state.mass * gravity) * ny;
  return state.mass * state.speed * state.speed * kappa - external;
}

// ---------------------------------------------------------------------------
// The solver
// ---------------------------------------------------------------------------

export type TrackEndBehavior = 'bounce' | 'stop' | 'open';

export interface ConstrainedConfig {
  track: Track;
  /** Defaults to standard gravity. Zero makes a frictionless track a free glide. */
  gravity?: number;
  /** Coulomb coefficient. Default 0. */
  friction?: number;
  /** World-frame force applied to the bead — wind, thrust. Default none. */
  appliedForce?: readonly number[];
  /** What happens when the bead runs off the end. Default `'bounce'`. */
  endBehavior?: TrackEndBehavior;
  /** Restitution of an end bounce. Default 1, which conserves energy exactly. */
  endRestitution?: number;
  /** Rescale the speed each step to close the energy books. Default off — decision 6. */
  energyProjection?: boolean;
  /** Longest arc a sub-step may cover. Defaults to 1/256 of the track. */
  maxArcStep?: number;
  /** Ceiling on sub-cycling. Default 8. */
  maxSubsteps?: number;
}

export interface ConstrainedDiagnostics {
  time: number;
  steps: number;
  /** Sub-steps the last `step` used. Zero for a measurement-only call. */
  substeps: number;
  u: number;
  x: number;
  y: number;
  /** Signed, along the increasing-`u` tangent. */
  speed: number;
  /** Distance along the track from its start. */
  arcPosition: number;
  slopeAngle: number;
  curvature: number;
  normalForce: number;
  /** True in any frame where the normal force went negative. */
  leftTrack: boolean;
  kineticEnergy: number;
  potentialEnergy: number;
  /** Cumulative heat from friction and from end bounces. Never decreases. */
  thermalEnergy: number;
  /** Kinetic plus potential plus thermal: the bar chart's total. */
  totalEnergy: number;
  /** Signed work done by `appliedForce`. */
  appliedWork: number;
  /** `totalEnergy − appliedWork` less its starting value. The only drift there is. */
  energyDrift: number;
  /** Cumulative energy the optional projection moved. Zero when it is off. */
  projectionWork: number;
  /** True while friction holds the bead at rest. */
  stalled: boolean;
  /** True while the bead is at or past an end of the track. */
  atEnd: boolean;
}

function emptyDiagnostics(): ConstrainedDiagnostics {
  return {
    time: 0,
    steps: 0,
    substeps: 0,
    u: 0,
    x: 0,
    y: 0,
    speed: 0,
    arcPosition: 0,
    slopeAngle: 0,
    curvature: 0,
    normalForce: 0,
    leftTrack: false,
    kineticEnergy: 0,
    potentialEnergy: 0,
    thermalEnergy: 0,
    totalEnergy: 0,
    appliedWork: 0,
    energyDrift: 0,
    projectionWork: 0,
    stalled: false,
    atEnd: false,
  };
}

/**
 * Advances a bead along a track.
 *
 * The conservative part is integrated with classical Runge–Kutta 4, which is exact for
 * the straight-ramp case and fourth-order elsewhere. Friction and end handling are
 * separate clamped operators applied after it, each booking the energy it removed — see
 * decisions 4 and 5.
 */
export class ConstrainedSolver {
  readonly diagnostics: ConstrainedDiagnostics;

  private readonly track: Track;
  private readonly gravity: number;
  private readonly friction: number;
  private readonly forceX: number;
  private readonly forceY: number;
  private readonly endBehavior: TrackEndBehavior;
  private readonly endRestitution: number;
  private readonly energyProjection: boolean;
  private readonly maxArcStep: number;
  private readonly maxSubsteps: number;

  /** Starting value of `totalEnergy − appliedWork`, captured on the first resolve. */
  private baseline: number | null = null;

  constructor(config: ConstrainedConfig) {
    const {
      track,
      gravity = STANDARD_GRAVITY,
      friction = 0,
      appliedForce,
      endBehavior = 'bounce',
      endRestitution = 1,
      energyProjection = false,
      maxArcStep,
      maxSubsteps = 8,
    } = config;

    if (track === undefined || track === null) {
      throw new Error('ConstrainedSolver: a track is required');
    }
    if (!Number.isFinite(gravity)) {
      throw new Error('ConstrainedSolver: gravity must be finite');
    }
    if (!(friction >= 0) || !Number.isFinite(friction)) {
      throw new Error('ConstrainedSolver: friction must be a non-negative finite number');
    }
    if (!(endRestitution >= 0) || !(endRestitution <= 1)) {
      throw new Error('ConstrainedSolver: endRestitution must be between 0 and 1');
    }
    if (!Number.isInteger(maxSubsteps) || maxSubsteps < 1) {
      throw new Error('ConstrainedSolver: maxSubsteps must be a positive integer');
    }

    let fx = 0;
    let fy = 0;
    if (appliedForce !== undefined) {
      if (appliedForce.length < 2) {
        throw new Error('ConstrainedSolver: appliedForce must be an [fx, fy]');
      }
      if (appliedForce.length > 2 && appliedForce[2] !== 0) {
        throw new Error('ConstrainedSolver: appliedForce is out of plane; this solver is 2D');
      }
      fx = appliedForce[0];
      fy = appliedForce[1];
      if (!Number.isFinite(fx) || !Number.isFinite(fy)) {
        throw new Error('ConstrainedSolver: appliedForce must be finite');
      }
    }

    const defaultArcStep = track.totalArcLength() / 256;
    const arcStep = maxArcStep === undefined ? defaultArcStep : maxArcStep;
    if (!(arcStep > 0) || !Number.isFinite(arcStep)) {
      throw new Error('ConstrainedSolver: maxArcStep must be a positive finite number');
    }

    this.track = track;
    this.gravity = gravity;
    this.friction = friction;
    this.forceX = fx;
    this.forceY = fy;
    this.endBehavior = endBehavior;
    this.endRestitution = endRestitution;
    this.energyProjection = energyProjection;
    this.maxArcStep = arcStep;
    this.maxSubsteps = maxSubsteps;
    this.diagnostics = emptyDiagnostics();
  }

  /** Clears the clock, the energy account, and the captured baseline. */
  reset(): void {
    // Assigning into the existing object rather than replacing it: a scene may be
    // holding `solver.diagnostics` and would otherwise keep reading the stale one.
    Object.assign(this.diagnostics, emptyDiagnostics());
    this.baseline = null;
  }

  /** The normal force at the bead's current state, including any applied force. */
  normalForce(state: BeadState): number {
    return beadNormalForce(this.track, state, this.gravity, this.forceX, this.forceY);
  }

  /** World position. */
  position(state: BeadState): [number, number] {
    return this.track.positionAt(state.u);
  }

  /** World velocity. */
  velocity(state: BeadState): [number, number] {
    return beadVelocity(this.track, state);
  }

  /** Kinetic plus potential, excluding the heat the solver has booked. */
  mechanicalEnergy(state: BeadState): number {
    return beadMechanicalEnergy(this.track, state, this.gravity);
  }

  /**
   * Small-oscillation period of the bead about the lowest point it is near, from the
   * local curvature: `2π√(R/g)` with `R = 1/κ`, the pendulum result.
   *
   * Infinite where the track is straight, where there is no gravity, or where the track
   * curves away from the bead instead of cupping it — none of those oscillate.
   */
  oscillationPeriod(state: BeadState): number {
    const kappa = this.track.curvatureAt(state.u);
    const [, ny] = this.track.unitNormalAt(state.u);
    // The bend must cup the bead against gravity: the normal has to point upward.
    const effective = kappa * ny * this.gravity;
    if (!(effective > 0)) return Number.POSITIVE_INFINITY;
    return 2 * Math.PI * Math.sqrt(1 / effective);
  }

  /**
   * Advances by `dt`, sub-cycling when the bead would cover more than `maxArcStep`.
   *
   * A step too coarse for the motion is softened rather than refused: a scene that let a
   * skater reach forty metres a second should get a slightly less accurate frame and a
   * diagnostic, not an exception mid-animation. A non-finite `dt` does throw — there is
   * no smaller step to fall back to.
   */
  step(state: BeadState, dt: number): void {
    if (!Number.isFinite(dt)) {
      throw new Error('ConstrainedSolver.step: dt must be finite');
    }
    this.resolve(state);

    if (dt === 0) {
      this.diagnostics.substeps = 0;
      this.refresh(state);
      return;
    }

    const arc = Math.abs(state.speed * dt);
    let substeps = 1;
    if (arc > this.maxArcStep) {
      substeps = Math.min(this.maxSubsteps, Math.ceil(arc / this.maxArcStep));
    }
    const h = dt / substeps;

    for (let i = 0; i < substeps; i++) {
      const driven = this.forceX !== 0 || this.forceY !== 0;
      // Only worth an arc-length quadrature when there is applied work to measure.
      const arcBefore = driven ? this.track.arcLengthAt(state.u) : 0;

      if (this.heldAtRest(state)) {
        // Bit-exact rest. Running the RK stage and then clamping would let the bead
        // creep by whatever the stage moved it before friction caught up.
        this.diagnostics.stalled = true;
      } else {
        this.diagnostics.stalled = false;
        this.rungeKutta(state, h);
        this.applyFriction(state, h);
        this.handleEnds(state);
      }

      // Applied work, from the distance actually covered along the tangent. Taken from
      // the arc-length odometer rather than from `v·dt` so that it agrees with where the
      // bead really ended up, bounces and all.
      if (driven) {
        const arcAfter = this.track.arcLengthAt(state.u);
        const mid = 0.5 * (arcBefore + arcAfter);
        const [tx, ty] = this.track.unitTangentAt(this.track.uAtArcLength(mid));
        this.diagnostics.appliedWork +=
          (this.forceX * tx + this.forceY * ty) * (arcAfter - arcBefore);
      }

      if (this.energyProjection) this.project(state);
      this.diagnostics.time += h;
    }

    this.diagnostics.steps += 1;
    this.diagnostics.substeps = substeps;
    this.refresh(state);
  }

  // -- internals ----------------------------------------------------------

  private resolve(state: BeadState): void {
    if (!beadIsFinite(state)) {
      throw new Error('ConstrainedSolver: the bead state is not finite');
    }
    if (!(state.mass > 0)) {
      throw new Error('ConstrainedSolver: the bead needs a positive mass');
    }
    if (this.baseline === null) {
      this.baseline =
        beadMechanicalEnergy(this.track, state, this.gravity) + this.diagnostics.thermalEnergy;
    }
  }

  /** Tangential acceleration from gravity and any applied force, at parameter `u`. */
  private tangentialAcceleration(u: number, mass: number): number {
    const [tx, ty] = this.track.unitTangentAt(u);
    return (this.forceX * tx + (this.forceY - mass * this.gravity) * ty) / mass;
  }

  /**
   * Whether friction alone holds a stationary bead: `|F_tangential| ≤ μ|N|`.
   *
   * With `v = 0` the normal force is whatever the external force presses with, so this is
   * `μ ≥ |tan θ|` on a plain slope — the textbook condition, arrived at rather than
   * asserted.
   */
  private heldAtRest(state: BeadState): boolean {
    if (state.speed !== 0 || this.friction === 0) return false;
    const drive = Math.abs(this.tangentialAcceleration(state.u, state.mass) * state.mass);
    const held = this.friction * Math.abs(this.normalForce(state));
    return held >= drive;
  }

  /** Classical RK4 on `(u, v)` for the conservative part. Exact on a straight ramp. */
  private rungeKutta(state: BeadState, h: number): void {
    const m = state.mass;
    const du = (u: number, v: number): number => v / this.track.speedFactorAt(u);
    const dv = (u: number, _v: number): number => this.tangentialAcceleration(u, m);

    const u0 = state.u;
    const v0 = state.speed;

    const k1u = du(u0, v0);
    const k1v = dv(u0, v0);
    const k2u = du(u0 + 0.5 * h * k1u, v0 + 0.5 * h * k1v);
    const k2v = dv(u0 + 0.5 * h * k1u, v0 + 0.5 * h * k1v);
    const k3u = du(u0 + 0.5 * h * k2u, v0 + 0.5 * h * k2v);
    const k3v = dv(u0 + 0.5 * h * k2u, v0 + 0.5 * h * k2v);
    const k4u = du(u0 + h * k3u, v0 + h * k3v);
    const k4v = dv(u0 + h * k3u, v0 + h * k3v);

    state.u = u0 + (h / 6) * (k1u + 2 * k2u + 2 * k3u + k4u);
    state.speed = v0 + (h / 6) * (k1v + 2 * k2v + 2 * k3v + k4v);
  }

  /**
   * Coulomb friction as a clamped speed reduction, booking the heat it made.
   *
   * Clamped, never signed: allowed to reverse the speed, the last step before rest
   * overshoots through zero and the bead buzzes about the bottom of the bowl forever.
   */
  private applyFriction(state: BeadState, h: number): void {
    if (this.friction === 0 || state.speed === 0) return;
    const before = beadKineticEnergy(state);
    const drop = (this.friction * Math.abs(this.normalForce(state)) * Math.abs(h)) / state.mass;
    if (Math.abs(state.speed) <= drop) {
      state.speed = 0;
      this.diagnostics.stalled = true;
    } else {
      state.speed -= Math.sign(state.speed) * drop;
    }
    this.diagnostics.thermalEnergy += before - beadKineticEnergy(state);
  }

  /**
   * Keeps the bead on the track's own extent, or knowingly lets it off.
   *
   * A bounce sets the speed from the energy budget at the clamped position rather than
   * just negating it, so that the position snap cannot invent or destroy potential
   * energy behind the account's back.
   */
  private handleEnds(state: BeadState): void {
    if (this.endBehavior === 'open') return;
    const { uMin, uMax } = this.track;
    if (state.u >= uMin && state.u <= uMax) return;

    const budget = beadMechanicalEnergy(this.track, state, this.gravity);
    const direction = state.speed < 0 ? 1 : -1;
    state.u = state.u < uMin ? uMin : uMax;
    // Whatever kinetic energy the bead is entitled to *at the clamped position* — which
    // is not the same as the kinetic energy it arrived with, because the snap moved it.
    // Taking it from the budget is what keeps the snap out of the energy account.
    const entitled = Math.max(0, budget - beadPotentialEnergy(this.track, state, this.gravity));

    if (this.endBehavior === 'stop') {
      state.speed = 0;
      this.diagnostics.thermalEnergy += entitled;
      return;
    }

    state.speed = direction * Math.sqrt((2 * entitled) / state.mass) * this.endRestitution;
    this.diagnostics.thermalEnergy += entitled - beadKineticEnergy(state);
  }

  /**
   * Optional projection: rescale the speed so the books balance exactly. Off by default,
   * and it reports every joule it moved — decision 6.
   */
  private project(state: BeadState): void {
    if (this.baseline === null || state.speed === 0) return;
    const target =
      this.baseline +
      this.diagnostics.appliedWork -
      beadPotentialEnergy(this.track, state, this.gravity) -
      this.diagnostics.thermalEnergy;
    if (!(target > 0)) return;
    const before = beadKineticEnergy(state);
    state.speed = Math.sign(state.speed) * Math.sqrt((2 * target) / state.mass);
    this.diagnostics.projectionWork += Math.abs(target - before);
  }

  private refresh(state: BeadState): void {
    const d = this.diagnostics;
    const [x, y] = this.track.positionAt(state.u);
    d.u = state.u;
    d.x = x;
    d.y = y;
    d.speed = state.speed;
    d.arcPosition = this.track.arcLengthAt(state.u);
    d.slopeAngle = this.track.slopeAngleAt(state.u);
    d.curvature = this.track.curvatureAt(state.u);
    d.normalForce = this.normalForce(state);
    if (d.normalForce < 0) d.leftTrack = true;
    d.kineticEnergy = beadKineticEnergy(state);
    d.potentialEnergy = beadPotentialEnergy(this.track, state, this.gravity);
    d.totalEnergy = d.kineticEnergy + d.potentialEnergy + d.thermalEnergy;
    d.energyDrift =
      this.baseline === null ? 0 : d.totalEnergy - d.appliedWork - this.baseline;
    d.atEnd = state.u <= this.track.uMin || state.u >= this.track.uMax;
  }
}

/** Runs a whole simulation and hands back the final diagnostics. */
export function simulateBead(
  state: BeadState,
  config: ConstrainedConfig,
  dt: number,
  steps: number,
): ConstrainedDiagnostics {
  if (!Number.isInteger(steps) || steps < 0) {
    throw new Error('simulateBead: steps must be a non-negative integer');
  }
  const solver = new ConstrainedSolver(config);
  solver.step(state, 0);
  for (let i = 0; i < steps; i++) solver.step(state, dt);
  return solver.diagnostics;
}
