/**
 * Planar rigid-body rotation: moment of inertia, torque, and one angular degree of
 * freedom about a fixed axis or a free centre of mass.
 *
 * Six decisions, each of them preventing a specific silent failure.
 *
 * **1. One body, plain numbers — not an interleaved buffer.** Every other particle
 * module here stores `Float64Array(3N)` because N is a gas. A rigid body is one
 * object with one orientation, and a scene wanting three planks makes three
 * solvers. Packing a single body into typed arrays would buy nothing and cost the
 * readability that makes `state.angularVelocity` self-documenting. The orientation
 * is deliberately kept out of any shared buffer for the same reason: an angle is not
 * a third position component, and code that treats it as one — `renderPoints2D`,
 * the conservation helpers in `nbody.ts` — would silently draw it as a z coordinate.
 *
 * **2. Every shape inertia is about the shape's own centre of mass.** `shapeInertia`
 * has no 'rod about its end' entry, even though that is the most-quoted value in the
 * textbook, because `composeBody` adds `m d²` itself. An already-shifted value handed
 * to a composite gets shifted twice and the body comes out too sluggish by exactly
 * `m d²` — a factor of four for a rod pivoted at its end, which reads as a plausible
 * heavy plank rather than as a bug. `inertiaRodAboutEnd` exists as a separate,
 * loudly-named convenience for direct fixed-axis use, and the tests derive it from
 * `parallelAxis` rather than restating 1/3.
 *
 * **3. The angle in the state is never wrapped.** A wheel that has turned nine times
 * has `angle ≈ 56.5`, not `0.5`. Wrapping in the state destroys the revolution count
 * a scene wants to display, and worse, it puts a 2π discontinuity into a value the
 * renderer may be interpolating between frames — the wheel visibly snaps backwards
 * once per turn. `wrapAngle` is exported for the one place that needs it, drawing.
 *
 * **4. Dissipation is applied once per step, outside the Verlet kick, and its work is
 * reported.** Velocity Verlet is symplectic only for a torque that depends on the
 * angle alone; damping depends on ω. Folding it into the kick would quietly cost the
 * second-order energy behaviour that makes a long pendulum swing trustworthy, so the
 * conservative torque integrates on its own and the dissipative operators run after
 * it. `diagnostics.dissipatedEnergy` then closes the books exactly: with no applied
 * torque, `totalEnergy + dissipatedEnergy` is constant, which is the only quantity a
 * conservation badge can honestly watch once friction is on.
 *
 * **5. Viscous damping uses the exact exponential, not an explicit step.** `I ω̇ = −cω`
 * integrates to `ω ← ω e^(−c·dt/I)`, so that is what is written. The explicit form
 * `ω -= (c/I)ω·dt` is unconditionally unstable: past `c·dt/I = 2` it flips the sign
 * of ω every step and a braking wheel spins *faster*, backwards. The exponential can
 * never change sign, so a scene handing over an absurd damping coefficient gets a
 * wheel that stops instead of one that explodes.
 *
 * **6. Coulomb axle friction is clamped, never allowed to reverse the spin.** A dry
 * bearing applies a torque of fixed magnitude opposing the motion. Integrated
 * explicitly, the last step before rest overshoots through zero, the friction
 * reverses to oppose the new direction, and the wheel jitters about zero forever —
 * spending energy it does not have and never coming to rest. If the step's friction
 * impulse exceeds the remaining angular momentum, ω is set to exactly zero and
 * `diagnostics.stalled` says so.
 *
 * Units are SI throughout: kg, m, rad, s, N·m. Angles are radians, positive
 * counter-clockwise, and torque follows the same sign — `τ = r_x F_y − r_y F_x`, the
 * z component of `r × F`.
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Standard gravity, m/s². Restated rather than imported: this module is L2. */
export const STANDARD_GRAVITY = 9.80665;

/** `I = factor · m · r²` for the shapes whose inertia scales that way. */
export const DISC_INERTIA_FACTOR = 0.5;
export const HOOP_INERTIA_FACTOR = 1;
export const SOLID_SPHERE_INERTIA_FACTOR = 0.4;
export const HOLLOW_SPHERE_INERTIA_FACTOR = 2 / 3;
/** A uniform rod about its centre: `I = mL²/12`, so the factor is on `L²`. */
export const ROD_INERTIA_FACTOR = 1 / 12;

const TWO_PI = 2 * Math.PI;

// ---------------------------------------------------------------------------
// Moment of inertia
// ---------------------------------------------------------------------------

/**
 * Shapes whose inertia this module knows, **each about the shape's own centre of
 * mass**. `'rod'` and `'rectangle'` take their full extent, not a half-length.
 */
export type RigidShape =
  | 'point'
  | 'disc'
  | 'hoop'
  | 'solidSphere'
  | 'hollowSphere'
  | 'rod'
  | 'rectangle'
  | 'annulus';

/** `I = m r²` for a point mass a distance `r` from the axis. */
export function inertiaPointMass(mass: number, distance: number): number {
  return mass * distance * distance;
}

/** Uniform disc or solid cylinder about its axis: `½ m R²`. */
export function inertiaDisc(mass: number, radius: number): number {
  return DISC_INERTIA_FACTOR * mass * radius * radius;
}

/** Thin hoop or ring about its axis: `m R²`. All the mass at the rim. */
export function inertiaHoop(mass: number, radius: number): number {
  return HOOP_INERTIA_FACTOR * mass * radius * radius;
}

/** Solid uniform sphere about a diameter: `⅖ m R²`. */
export function inertiaSolidSphere(mass: number, radius: number): number {
  return SOLID_SPHERE_INERTIA_FACTOR * mass * radius * radius;
}

/** Thin spherical shell about a diameter: `⅔ m R²`. */
export function inertiaHollowSphere(mass: number, radius: number): number {
  return HOLLOW_SPHERE_INERTIA_FACTOR * mass * radius * radius;
}

/** Uniform rod about its centre, perpendicular to its length: `mL²/12`. */
export function inertiaRod(mass: number, length: number): number {
  return ROD_INERTIA_FACTOR * mass * length * length;
}

/**
 * Uniform rod about one **end**: `mL²/3`.
 *
 * Already includes the `m(L/2)²` shift, so this is the value for a fixed axis at the
 * end and **not** a value to hand to `composeBody`, which would shift it again.
 */
export function inertiaRodAboutEnd(mass: number, length: number): number {
  return parallelAxis(inertiaRod(mass, length), mass, 0.5 * length);
}

/** Uniform rectangular plate about its centre, axis out of plane: `m(w² + h²)/12`. */
export function inertiaRectangle(mass: number, width: number, height: number): number {
  return (mass * (width * width + height * height)) / 12;
}

/** Uniform annulus about its axis: `½ m (R_in² + R_out²)`. */
export function inertiaAnnulus(mass: number, innerRadius: number, outerRadius: number): number {
  return 0.5 * mass * (innerRadius * innerRadius + outerRadius * outerRadius);
}

/**
 * Inertia of a named shape about its own centre of mass.
 *
 * `size` is a radius for the round shapes, the full length for `'rod'`, the width
 * for `'rectangle'`, and the inner radius for `'annulus'`. `size2` is the height of a
 * rectangle or the outer radius of an annulus, and is required for those two.
 */
export function shapeInertia(
  shape: RigidShape,
  mass: number,
  size = 0,
  size2?: number,
): number {
  if (!(mass > 0) || !Number.isFinite(mass)) {
    throw new Error(`rigidbody: shape inertia needs a positive finite mass, got ${mass}`);
  }
  if (!Number.isFinite(size) || size < 0) {
    throw new Error(`rigidbody: shape '${shape}' needs a non-negative finite size, got ${size}`);
  }
  switch (shape) {
    case 'point':
      // Not `m·size²`: a point mass has no extent of its own, and its distance from
      // the axis is the composite's business, not the shape's.
      return 0;
    case 'disc':
      return inertiaDisc(mass, size);
    case 'hoop':
      return inertiaHoop(mass, size);
    case 'solidSphere':
      return inertiaSolidSphere(mass, size);
    case 'hollowSphere':
      return inertiaHollowSphere(mass, size);
    case 'rod':
      return inertiaRod(mass, size);
    case 'rectangle':
      if (size2 === undefined || !Number.isFinite(size2) || size2 < 0) {
        throw new Error("rigidbody: shape 'rectangle' needs a second size (its height)");
      }
      return inertiaRectangle(mass, size, size2);
    case 'annulus':
      if (size2 === undefined || !Number.isFinite(size2) || size2 < size) {
        throw new Error(
          "rigidbody: shape 'annulus' needs an outer radius (size2) at least the inner one",
        );
      }
      return inertiaAnnulus(mass, size, size2);
    default:
      throw new Error(`rigidbody: unknown shape '${String(shape)}'`);
  }
}

/**
 * Parallel axis theorem: `I = I_cm + m d²`.
 *
 * The single most useful identity in the module, and the reason every shape value
 * above is quoted about its own centre of mass.
 */
export function parallelAxis(inertiaAboutCom: number, mass: number, distance: number): number {
  return inertiaAboutCom + mass * distance * distance;
}

/**
 * `k = √(I/m)` — the distance at which a point mass of the same mass would have the
 * same inertia. A disc's is `R/√2`, which is why it beats a hoop down a ramp.
 */
export function radiusOfGyration(inertia: number, mass: number): number {
  if (!(mass > 0)) return NaN;
  return Math.sqrt(inertia / mass);
}

/** `I/(mR²)` — the dimensionless shape number that sets every rolling result. */
export function inertiaFactor(inertia: number, mass: number, radius: number): number {
  if (!(mass > 0) || !(radius > 0)) return NaN;
  return inertia / (mass * radius * radius);
}

// ---------------------------------------------------------------------------
// Composite bodies
// ---------------------------------------------------------------------------

/**
 * One piece of a composite body: a plank, or a brick sitting on it.
 *
 * `position` is in the body frame — whatever coordinates the caller finds natural,
 * usually with the origin at the feature the scene cares about (a fulcrum, an axle).
 * `inertia` is about the part's **own** centre of mass; omit it for a point mass.
 */
export interface BodyPart {
  mass: number;
  /** `[x, y]` in the body frame. A third component is accepted only if it is zero. */
  position: readonly number[];
  /** Inertia about this part's own centre of mass. Default 0, a point mass. */
  inertia?: number;
  /** Alternative to `inertia`: name a shape and give its size. */
  shape?: RigidShape;
  size?: number;
  size2?: number;
}

/** Mass, centre of mass, and inertia about that centre, for an assembled body. */
export interface CompositeBody {
  mass: number;
  /** `[x, y]` in the same body frame the parts were given in. */
  com: [number, number];
  /** Inertia about `com`. */
  inertia: number;
}

function partInertia(part: BodyPart, index: number): number {
  if (part.inertia !== undefined) {
    if (!Number.isFinite(part.inertia) || part.inertia < 0) {
      throw new Error(
        `rigidbody: part ${index} needs a non-negative finite inertia, got ${part.inertia}`,
      );
    }
    return part.inertia;
  }
  if (part.shape !== undefined) return shapeInertia(part.shape, part.mass, part.size, part.size2);
  return 0;
}

function partPosition(part: BodyPart, index: number): [number, number] {
  const x = part.position[0] ?? 0;
  const y = part.position[1] ?? 0;
  const z = part.position[2] ?? 0;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error(`rigidbody: part ${index} has a non-finite position`);
  }
  // A z offset this solver cannot see is worse than an error: the part contributes
  // the wrong inertia and nothing ever says so.
  if (z !== 0) {
    throw new Error(`rigidbody: part ${index} is out of plane (z=${z}); this solver is 2D`);
  }
  return [x, y];
}

/**
 * Assemble parts into one body: total mass, centre of mass, and inertia about that
 * centre via the parallel axis theorem.
 *
 * This is the whole of Balancing Act. Adding a brick to a plank moves the centre of
 * mass *and* raises the inertia, and both fall out of the same sum.
 */
export function composeBody(parts: readonly BodyPart[]): CompositeBody {
  if (parts.length === 0) throw new Error('rigidbody: a composite body needs at least one part');

  let mass = 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (!(p.mass > 0) || !Number.isFinite(p.mass)) {
      throw new Error(`rigidbody: part ${i} needs a positive finite mass, got ${p.mass}`);
    }
    const [x, y] = partPosition(p, i);
    mass += p.mass;
    sx += p.mass * x;
    sy += p.mass * y;
  }
  const com: [number, number] = [sx / mass, sy / mass];

  let inertia = 0;
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    const [x, y] = partPosition(p, i);
    const d = Math.hypot(x - com[0], y - com[1]);
    inertia += parallelAxis(partInertia(p, i), p.mass, d);
  }
  return { mass, com, inertia };
}

/** Inertia of an assembled body about an arbitrary body-frame point. */
export function compositeInertiaAbout(body: CompositeBody, point: readonly number[]): number {
  const d = Math.hypot((point[0] ?? 0) - body.com[0], (point[1] ?? 0) - body.com[1]);
  return parallelAxis(body.inertia, body.mass, d);
}

// ---------------------------------------------------------------------------
// Torque and static equilibrium
// ---------------------------------------------------------------------------

/**
 * The z component of `r × F`, which in the plane is the whole of the torque.
 *
 * Positive is counter-clockwise, matching the angle convention. `r` runs from the
 * axis to the point the force acts on.
 */
export function torque2D(rx: number, ry: number, fx: number, fy: number): number {
  return rx * fy - ry * fx;
}

/**
 * `r sin θ` — the perpendicular distance from the axis to the force's line of
 * action, which is the only part of `r` that does any turning.
 */
export function leverArm(distance: number, angleBetween: number): number {
  return distance * Math.sin(angleBetween);
}

/** `τ = r F sin θ`, the textbook form. Signed by `sin θ`, so it agrees with `torque2D`. */
export function torqueMagnitude(distance: number, force: number, angleBetween: number): number {
  return distance * force * Math.sin(angleBetween);
}

/** `α = τ/I` — Newton's second law for rotation. */
export function angularAcceleration(torque: number, inertia: number): number {
  if (!(inertia > 0)) return NaN;
  return torque / inertia;
}

/** `L = Iω`. */
export function angularMomentum(inertia: number, angularVelocity: number): number {
  return inertia * angularVelocity;
}

/** `½Iω²`. */
export function rotationalEnergy(inertia: number, angularVelocity: number): number {
  return 0.5 * inertia * angularVelocity * angularVelocity;
}

/**
 * A weight hung on a lever: mass at a signed distance along the beam from the axis.
 *
 * `distance` is positive to the right of the axis, so its gravitational torque is
 * negative — clockwise, which is the direction a weight on the right tips a plank.
 */
export interface LeverLoad {
  mass: number;
  distance: number;
}

/** `τ = −m g x`, signed so that a load to the right turns the beam clockwise. */
export function gravitationalTorque(
  mass: number,
  distance: number,
  gravity = STANDARD_GRAVITY,
): number {
  return -mass * gravity * distance;
}

/** Net gravitational torque of every load about the axis at `distance = 0`. */
export function netLeverTorque(loads: readonly LeverLoad[], gravity = STANDARD_GRAVITY): number {
  let total = 0;
  for (const load of loads) total += gravitationalTorque(load.mass, load.distance, gravity);
  return total;
}

/**
 * Centre of mass of a set of lever loads, as a signed distance from the axis.
 *
 * Independent of `g`, which is the point: a lever balances where the centre of mass
 * sits over the fulcrum, on the Moon exactly as on Earth.
 */
export function leverCenterOfMass(loads: readonly LeverLoad[]): number {
  let mass = 0;
  let moment = 0;
  for (const load of loads) {
    mass += load.mass;
    moment += load.mass * load.distance;
  }
  if (!(mass > 0)) return NaN;
  return moment / mass;
}

/**
 * Which way the beam tips: `+1` counter-clockwise, `-1` clockwise, `0` balanced.
 *
 * `tolerance` is a torque, so the caller decides what "balanced" means for the scale
 * of the problem rather than inheriting a hidden epsilon.
 */
export function tipDirection(
  loads: readonly LeverLoad[],
  gravity = STANDARD_GRAVITY,
  tolerance = 1e-9,
): -1 | 0 | 1 {
  const net = netLeverTorque(loads, gravity);
  if (Math.abs(net) <= tolerance) return 0;
  return net > 0 ? 1 : -1;
}

/** True when the net torque is within `tolerance` of zero. */
export function isBalanced(
  loads: readonly LeverLoad[],
  gravity = STANDARD_GRAVITY,
  tolerance = 1e-9,
): boolean {
  return tipDirection(loads, gravity, tolerance) === 0;
}

/**
 * Where to place `mass` so the beam balances, or `NaN` if it cannot be done.
 *
 * Independent of `g` — the answer is `−Σm_i x_i / m`, a statement about moments.
 */
export function balancingDistance(loads: readonly LeverLoad[], mass: number): number {
  if (!(mass > 0)) return NaN;
  let moment = 0;
  for (const load of loads) moment += load.mass * load.distance;
  return -moment / mass;
}

/**
 * How heavy a mass at `distance` must be to balance the beam, or `NaN` when no
 * positive mass will do — a load on the same side as the existing imbalance.
 */
export function balancingMass(loads: readonly LeverLoad[], distance: number): number {
  if (distance === 0 || !Number.isFinite(distance)) return NaN;
  let moment = 0;
  for (const load of loads) moment += load.mass * load.distance;
  const m = -moment / distance;
  return m > 0 ? m : NaN;
}

/** The two upward forces holding a loaded beam on a pair of supports. */
export interface SupportReactions {
  left: number;
  right: number;
}

/**
 * Statics for a beam on two supports: two equations, two unknowns.
 *
 * `ΣF = 0` and `Στ = 0` about the left support give the pair directly. The beam's own
 * weight is not implicit — pass it as a load at its centre of mass like any other, so
 * that a massless idealisation stays available and a heavy beam is never counted twice.
 *
 * A negative reaction is physically meaningful and is reported rather than clamped: it
 * means that support is being pulled down, so a beam merely resting on it would lift
 * off and the two-support model no longer applies.
 */
export function supportReactions(
  loads: readonly LeverLoad[],
  leftSupport: number,
  rightSupport: number,
  gravity = STANDARD_GRAVITY,
): SupportReactions {
  const span = rightSupport - leftSupport;
  if (span === 0 || !Number.isFinite(span)) {
    throw new Error('rigidbody: the two supports must be at distinct finite positions');
  }
  let weight = 0;
  let momentAboutLeft = 0;
  for (const load of loads) {
    const w = load.mass * gravity;
    weight += w;
    momentAboutLeft += w * (load.distance - leftSupport);
  }
  const right = momentAboutLeft / span;
  return { left: weight - right, right };
}

// ---------------------------------------------------------------------------
// Angular kinematics
// ---------------------------------------------------------------------------

/** `ω = ω₀ + αt`. */
export function angularVelocityAt(
  initialAngularVelocity: number,
  angularAcceleration_: number,
  time: number,
): number {
  return initialAngularVelocity + angularAcceleration_ * time;
}

/** `θ = θ₀ + ω₀t + ½αt²`. */
export function angleAt(
  initialAngle: number,
  initialAngularVelocity: number,
  angularAcceleration_: number,
  time: number,
): number {
  return (
    initialAngle + initialAngularVelocity * time + 0.5 * angularAcceleration_ * time * time
  );
}

/**
 * `ω² = ω₀² + 2αΔθ`, solved for ω and signed to match the motion.
 *
 * Returns `NaN` when the body never reaches that angle — a wheel decelerating to a
 * stop short of it. Reporting `NaN` rather than clamping keeps a scene from drawing
 * a rotation that does not happen.
 */
export function angularVelocityAfterTurning(
  initialAngularVelocity: number,
  angularAcceleration_: number,
  angleSwept: number,
): number {
  const w2 = initialAngularVelocity * initialAngularVelocity + 2 * angularAcceleration_ * angleSwept;
  if (w2 < 0) return NaN;
  const w = Math.sqrt(w2);
  // The sign follows the direction of travel, which is the sign of the sweep unless
  // the body starts at rest and the torque decides.
  if (angleSwept < 0) return -w;
  if (angleSwept > 0) return w;
  return initialAngularVelocity;
}

/** `v = ωr` — the speed of a point on a rotating body, tangential to its circle. */
export function tangentialSpeed(angularVelocity: number, radius: number): number {
  return angularVelocity * radius;
}

/** `a = ω²r` — centripetal, pointing at the axis. */
export function centripetalAcceleration(angularVelocity: number, radius: number): number {
  return angularVelocity * angularVelocity * radius;
}

/** `a = αr` — the tangential part, which only exists while ω is changing. */
export function tangentialAcceleration(angularAcceleration_: number, radius: number): number {
  return angularAcceleration_ * radius;
}

/** `P = τω`, the rate a torque does work. */
export function rotationalPower(torque: number, angularVelocity: number): number {
  return torque * angularVelocity;
}

/** Wraps an angle to `(−π, π]`, for drawing. Never call this on a stored state. */
export function wrapAngle(angle: number): number {
  if (!Number.isFinite(angle)) return angle;
  const wrapped = angle - TWO_PI * Math.floor((angle + Math.PI) / TWO_PI);
  // `floor` puts the boundary at −π; the convention here is the half-open other way,
  // so that a half turn reports +π rather than −π.
  return wrapped === -Math.PI ? Math.PI : wrapped;
}

/** How many whole turns an unwrapped angle represents, signed. */
export function revolutions(angle: number): number {
  return (angle - wrapAngle(angle)) / TWO_PI;
}

// ---------------------------------------------------------------------------
// Rolling without slipping
// ---------------------------------------------------------------------------

/**
 * `a = g sin θ / (1 + I/mR²)` — the acceleration of a body rolling down an incline.
 *
 * Independent of mass and radius, and depending on the shape only through its
 * inertia factor: a disc manages ⅔ g sin θ, a hoop only ½. The `1 +` is the whole
 * physics — some of the gravitational energy has to go into spinning up, and how
 * much is set by where the shape keeps its mass.
 */
export function rollingAcceleration(
  inclineAngle: number,
  factor: number,
  gravity = STANDARD_GRAVITY,
): number {
  if (!(factor >= 0)) return NaN;
  return (gravity * Math.sin(inclineAngle)) / (1 + factor);
}

/**
 * The fraction of a rolling body's kinetic energy that is rotational: `k/(1 + k)`.
 *
 * A third for a disc, a half for a hoop — and it is the same fraction at every speed,
 * which is why the ranking down a ramp never changes.
 */
export function rollingEnergyFraction(factor: number): number {
  if (!(factor >= 0)) return NaN;
  return factor / (1 + factor);
}

/**
 * Speed at the bottom of a drop of `height`, rolling without slipping:
 * `v = √(2gh/(1 + k))`.
 */
export function rollingSpeedAfterDrop(
  height: number,
  factor: number,
  gravity = STANDARD_GRAVITY,
): number {
  if (!(factor >= 0) || height < 0) return NaN;
  return Math.sqrt((2 * gravity * height) / (1 + factor));
}

/**
 * Least coefficient of static friction that still rolls rather than slips:
 * `μ = k tan θ /(1 + k)`.
 */
export function rollingFrictionRequired(inclineAngle: number, factor: number): number {
  if (!(factor >= 0)) return NaN;
  return (factor * Math.tan(inclineAngle)) / (1 + factor);
}

// ---------------------------------------------------------------------------
// Angular momentum exchange
// ---------------------------------------------------------------------------

/**
 * `ω₂ = I₁ω₁/I₂` — the skater pulling their arms in.
 *
 * No torque acts, so `L` is conserved and ω rises. The energy does **not**: see
 * `energyAfterInertiaChange`.
 */
export function spinAfterInertiaChange(
  inertiaBefore: number,
  angularVelocityBefore: number,
  inertiaAfter: number,
): number {
  if (!(inertiaAfter > 0)) return NaN;
  return (inertiaBefore * angularVelocityBefore) / inertiaAfter;
}

/**
 * Rotational energy after the same change: `KE₂ = KE₁ · I₁/I₂`.
 *
 * It goes **up** when the inertia shrinks, and that is not a violation — the skater
 * does work pulling their arms in against the centrifugal effect. A scene that
 * flagged this as an energy-conservation failure would be flagging correct physics,
 * so the ratio is exposed for a badge to subtract.
 */
export function energyAfterInertiaChange(
  inertiaBefore: number,
  angularVelocityBefore: number,
  inertiaAfter: number,
): number {
  if (!(inertiaAfter > 0)) return NaN;
  const l = inertiaBefore * angularVelocityBefore;
  return (l * l) / (2 * inertiaAfter);
}

/**
 * Two bodies clutching together, an inelastic collision in rotation:
 * `ω = (I₁ω₁ + I₂ω₂)/(I₁ + I₂)`.
 */
export function clutchAngularVelocity(
  inertia1: number,
  angularVelocity1: number,
  inertia2: number,
  angularVelocity2: number,
): number {
  const total = inertia1 + inertia2;
  if (!(total > 0)) return NaN;
  return (inertia1 * angularVelocity1 + inertia2 * angularVelocity2) / total;
}

/** Energy lost when two spinning bodies clutch together. Always ≥ 0. */
export function clutchEnergyLoss(
  inertia1: number,
  angularVelocity1: number,
  inertia2: number,
  angularVelocity2: number,
): number {
  const before =
    rotationalEnergy(inertia1, angularVelocity1) + rotationalEnergy(inertia2, angularVelocity2);
  const after = rotationalEnergy(
    inertia1 + inertia2,
    clutchAngularVelocity(inertia1, angularVelocity1, inertia2, angularVelocity2),
  );
  return before - after;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/**
 * A planar rigid body: where its centre of mass is, how fast, and which way it faces.
 *
 * `comOffset` is where that centre of mass sits **in the body frame**, so a scene can
 * still talk about the fulcrum at the plank's origin after adding a brick to one end.
 * `angle` is unwrapped — see decision 3.
 */
export interface RigidBodyState {
  mass: number;
  /** Inertia about the centre of mass. */
  inertia: number;
  /** Centre of mass, world coordinates. */
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** Radians, counter-clockwise, unwrapped. */
  angle: number;
  /** rad/s, counter-clockwise. */
  angularVelocity: number;
  /** Centre of mass in the body frame. `[0, 0]` for a body given no parts. */
  comOffset: [number, number];
}

export interface RigidBodySpec {
  /** Give either `parts`, or `mass` with `inertia`/`shape`. */
  parts?: readonly BodyPart[];
  mass?: number;
  /** Inertia about the centre of mass. */
  inertia?: number;
  shape?: RigidShape;
  size?: number;
  size2?: number;
  /**
   * World position of the body frame's **origin**, not of the centre of mass — so
   * that placing a plank does not move when a brick is added to it. Default `[0, 0]`.
   */
  position?: readonly number[];
  velocity?: readonly number[];
  angle?: number;
  angularVelocity?: number;
}

export function makeRigidBody(spec: RigidBodySpec): RigidBodyState {
  let mass: number;
  let inertia: number;
  let comOffset: [number, number];

  if (spec.parts !== undefined) {
    if (spec.mass !== undefined || spec.inertia !== undefined || spec.shape !== undefined) {
      throw new Error('rigidbody: give either parts or a single mass/inertia, not both');
    }
    const body = composeBody(spec.parts);
    mass = body.mass;
    inertia = body.inertia;
    comOffset = body.com;
  } else {
    if (spec.mass === undefined) {
      throw new Error('rigidbody: a body needs either parts or a mass');
    }
    if (!(spec.mass > 0) || !Number.isFinite(spec.mass)) {
      throw new Error(`rigidbody: a body needs a positive finite mass, got ${spec.mass}`);
    }
    mass = spec.mass;
    if (spec.inertia !== undefined) {
      if (!Number.isFinite(spec.inertia) || spec.inertia < 0) {
        throw new Error(
          `rigidbody: a body needs a non-negative finite inertia, got ${spec.inertia}`,
        );
      }
      inertia = spec.inertia;
    } else if (spec.shape !== undefined) {
      inertia = shapeInertia(spec.shape, mass, spec.size, spec.size2);
    } else {
      throw new Error('rigidbody: a single-piece body needs an inertia or a shape');
    }
    comOffset = [0, 0];
  }

  const angle = spec.angle ?? 0;
  const angularVelocity = spec.angularVelocity ?? 0;
  if (!Number.isFinite(angle) || !Number.isFinite(angularVelocity)) {
    throw new Error('rigidbody: angle and angular velocity must be finite');
  }

  const ox = spec.position?.[0] ?? 0;
  const oy = spec.position?.[1] ?? 0;
  const oz = spec.position?.[2] ?? 0;
  const vz = spec.velocity?.[2] ?? 0;
  if (oz !== 0 || vz !== 0) {
    throw new Error(`rigidbody: out-of-plane motion (z=${oz}, vz=${vz}); this solver is 2D`);
  }
  if (!Number.isFinite(ox) || !Number.isFinite(oy)) {
    throw new Error('rigidbody: the body position must be finite');
  }

  // The origin is placed; the centre of mass follows from it through the rotation.
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    mass,
    inertia,
    x: ox + c * comOffset[0] - s * comOffset[1],
    y: oy + s * comOffset[0] + c * comOffset[1],
    vx: spec.velocity?.[0] ?? 0,
    vy: spec.velocity?.[1] ?? 0,
    angle,
    angularVelocity,
    comOffset: [comOffset[0], comOffset[1]],
  };
}

export function cloneRigidBody(state: RigidBodyState): RigidBodyState {
  return { ...state, comOffset: [state.comOffset[0], state.comOffset[1]] };
}

export function rigidBodyIsFinite(state: RigidBodyState): boolean {
  return (
    Number.isFinite(state.x) &&
    Number.isFinite(state.y) &&
    Number.isFinite(state.vx) &&
    Number.isFinite(state.vy) &&
    Number.isFinite(state.angle) &&
    Number.isFinite(state.angularVelocity)
  );
}

/** Where a body-frame point currently is in the world. */
export function bodyToWorld(state: RigidBodyState, point: readonly number[]): [number, number] {
  const px = (point[0] ?? 0) - state.comOffset[0];
  const py = (point[1] ?? 0) - state.comOffset[1];
  const c = Math.cos(state.angle);
  const s = Math.sin(state.angle);
  return [state.x + c * px - s * py, state.y + s * px + c * py];
}

/** The inverse of `bodyToWorld`. */
export function worldToBody(state: RigidBodyState, point: readonly number[]): [number, number] {
  const dx = (point[0] ?? 0) - state.x;
  const dy = (point[1] ?? 0) - state.y;
  const c = Math.cos(state.angle);
  const s = Math.sin(state.angle);
  return [c * dx + s * dy + state.comOffset[0], -s * dx + c * dy + state.comOffset[1]];
}

/**
 * Velocity of a world point rigidly attached to the body: `v_com + ω × r`.
 *
 * The one function a renderer needs to draw a trail from any point on a spinning
 * plank, and the one an impulse needs to know the approach speed at a contact.
 */
export function pointVelocity(state: RigidBodyState, point: readonly number[]): [number, number] {
  const rx = (point[0] ?? 0) - state.x;
  const ry = (point[1] ?? 0) - state.y;
  return [state.vx - state.angularVelocity * ry, state.vy + state.angularVelocity * rx];
}

/** `½mv²` of the centre of mass. */
export function translationalEnergy(state: RigidBodyState): number {
  return 0.5 * state.mass * (state.vx * state.vx + state.vy * state.vy);
}

/**
 * Total kinetic energy, `½mv_com² + ½I_cmω²`.
 *
 * König's theorem: for a body turning about a fixed pivot this equals `½I_pivot ω²`
 * exactly, and the tests check it — so a scene can read either and get the same
 * number.
 */
export function rigidKineticEnergy(state: RigidBodyState): number {
  return translationalEnergy(state) + rotationalEnergy(state.inertia, state.angularVelocity);
}

/** `mgy` of the centre of mass, with the datum at `y = 0`. */
export function rigidPotentialEnergy(state: RigidBodyState, gravity = STANDARD_GRAVITY): number {
  return state.mass * gravity * state.y;
}

export function rigidTotalEnergy(state: RigidBodyState, gravity = STANDARD_GRAVITY): number {
  return rigidKineticEnergy(state) + rigidPotentialEnergy(state, gravity);
}

/** Angular momentum about an arbitrary world point: `I_cm ω + m (r × v_com)`. */
export function rigidAngularMomentumAbout(
  state: RigidBodyState,
  point: readonly number[],
): number {
  const rx = state.x - (point[0] ?? 0);
  const ry = state.y - (point[1] ?? 0);
  return state.inertia * state.angularVelocity + state.mass * torque2D(rx, ry, state.vx, state.vy);
}

/**
 * Inertia about a world point, via the parallel axis theorem.
 *
 * With no point this is the inertia about the centre of mass, which is what the
 * state stores.
 */
export function rigidInertiaAbout(state: RigidBodyState, point?: readonly number[]): number {
  if (point === undefined) return state.inertia;
  const d = Math.hypot(state.x - (point[0] ?? 0), state.y - (point[1] ?? 0));
  return parallelAxis(state.inertia, state.mass, d);
}

/**
 * Apply an impulse at a world point, changing both the velocity and the spin.
 *
 * With a `pivot` the body has one degree of freedom, the axle absorbs whatever linear
 * impulse it must, and only the component of `r × J` about the pivot survives —
 * divided by the inertia about the *pivot*, not the centre of mass. Getting that
 * wrong makes a hit near the axle spin a plank as hard as a hit at its tip.
 */
export function applyImpulseAtPoint(
  state: RigidBodyState,
  point: readonly number[],
  impulse: readonly number[],
  pivot?: readonly number[],
): void {
  const jx = impulse[0] ?? 0;
  const jy = impulse[1] ?? 0;
  if (pivot !== undefined) {
    const px = pivot[0] ?? 0;
    const py = pivot[1] ?? 0;
    const inertia = rigidInertiaAbout(state, pivot);
    if (!(inertia > 0)) throw new Error('rigidbody: a pivoted impulse needs a positive inertia');
    state.angularVelocity += torque2D((point[0] ?? 0) - px, (point[1] ?? 0) - py, jx, jy) / inertia;
    syncPivotedPose(state, pivot);
    return;
  }
  state.vx += jx / state.mass;
  state.vy += jy / state.mass;
  if (state.inertia > 0) {
    state.angularVelocity +=
      torque2D((point[0] ?? 0) - state.x, (point[1] ?? 0) - state.y, jx, jy) / state.inertia;
  }
}

/**
 * Rewrite the centre of mass and its velocity from the current angle and spin, given
 * that the body turns about `pivot`.
 *
 * The pivoted body has one degree of freedom; `x`, `y`, `vx`, `vy` are consequences of
 * it, not independent numbers. Integrating them separately would let the body drift
 * off its own axle over a long run.
 */
export function syncPivotedPose(state: RigidBodyState, pivot: readonly number[]): void {
  const px = pivot[0] ?? 0;
  const py = pivot[1] ?? 0;
  const rx = state.x - px;
  const ry = state.y - py;
  state.vx = -state.angularVelocity * ry;
  state.vy = state.angularVelocity * rx;
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export interface RigidBodyConfig {
  /** Downward acceleration, m/s². Default standard gravity; pass 0 for a flat axle. */
  gravity?: number;
  /**
   * World point the body turns about. With one, the body has a single degree of
   * freedom and the centre of mass is derived from the angle every step.
   */
  pivot?: readonly number[];
  /** Constant torque, N·m, counter-clockwise positive. Default 0. */
  appliedTorque?: number;
  /**
   * Constant world force on the centre of mass, `[fx, fy]`. Applied at the centre of
   * mass and so producing no torque about it — an off-centre push is an impulse, and
   * `applyImpulseAtPoint` is the honest way to deliver one. A "constant force at a
   * body-fixed point" would have to decide whether the point rotates with the body,
   * and either answer is wrong for half the scenes that would ask.
   */
  appliedForce?: readonly number[];
  /** Viscous, N·m·s/rad: `τ = −cω`. Default 0. */
  angularDamping?: number;
  /** Coulomb, N·m: a dry bearing opposing whichever way the body turns. Default 0. */
  axleFriction?: number;
  /** Largest angle a single sub-step may sweep, rad. Default 0.02. */
  maxAngleStep?: number;
  /** Ceiling on sub-cycling. Default 8. */
  maxSubsteps?: number;
}

export interface RigidBodyDiagnostics {
  time: number;
  steps: number;
  /** Sub-steps the last `step` call used. 1 unless the request was too coarse. */
  substeps: number;
  /** Wrapped to `(−π, π]`, for display. The state keeps the unwrapped value. */
  angle: number;
  revolutions: number;
  angularVelocity: number;
  angularAcceleration: number;
  /** Conservative torque about the axis at the end of the step. */
  torque: number;
  /** About the pivot when there is one, otherwise about the centre of mass. */
  inertiaAboutAxis: number;
  angularMomentum: number;
  rotationalEnergy: number;
  translationalEnergy: number;
  potentialEnergy: number;
  totalEnergy: number;
  /** Cumulative energy taken out by damping and axle friction. Never negative. */
  dissipatedEnergy: number;
  /** Cumulative work done by the applied torque, signed. */
  appliedWork: number;
  /** True when Coulomb friction is holding the body at rest. */
  stalled: boolean;
}

function emptyDiagnostics(): RigidBodyDiagnostics {
  return {
    time: 0,
    steps: 0,
    substeps: 0,
    angle: 0,
    revolutions: 0,
    angularVelocity: 0,
    angularAcceleration: 0,
    torque: 0,
    inertiaAboutAxis: 0,
    angularMomentum: 0,
    rotationalEnergy: 0,
    translationalEnergy: 0,
    potentialEnergy: 0,
    totalEnergy: 0,
    dissipatedEnergy: 0,
    appliedWork: 0,
    stalled: false,
  };
}

/**
 * Velocity-Verlet integration of one angular degree of freedom, with dissipation
 * applied as a separate operator so its work can be accounted (decision 4).
 */
export class RigidBodySolver {
  readonly diagnostics: RigidBodyDiagnostics = emptyDiagnostics();

  private readonly gravity: number;
  private readonly pivot: [number, number] | null;
  private readonly appliedTorque: number;
  private readonly forceX: number;
  private readonly forceY: number;
  private readonly angularDamping: number;
  private readonly axleFriction: number;
  private readonly maxAngleStep: number;
  private readonly maxSubsteps: number;

  /** Centre of mass in the pivot's frame at `angle = 0`, resolved on the first step. */
  private pivotOffset: [number, number] | null = null;

  constructor(config: RigidBodyConfig = {}) {
    this.gravity = config.gravity ?? STANDARD_GRAVITY;
    this.appliedTorque = config.appliedTorque ?? 0;
    this.forceX = config.appliedForce?.[0] ?? 0;
    this.forceY = config.appliedForce?.[1] ?? 0;
    this.angularDamping = config.angularDamping ?? 0;
    this.axleFriction = config.axleFriction ?? 0;
    this.maxAngleStep = config.maxAngleStep ?? 0.02;
    this.maxSubsteps = config.maxSubsteps ?? 8;

    if (!Number.isFinite(this.gravity)) throw new Error('rigidbody: gravity must be finite');
    if (!Number.isFinite(this.appliedTorque)) {
      throw new Error('rigidbody: appliedTorque must be finite');
    }
    if (!(this.angularDamping >= 0) || !Number.isFinite(this.angularDamping)) {
      throw new Error(
        `rigidbody: angularDamping must be non-negative and finite, got ${this.angularDamping}`,
      );
    }
    if (!(this.axleFriction >= 0) || !Number.isFinite(this.axleFriction)) {
      throw new Error(
        `rigidbody: axleFriction must be non-negative and finite, got ${this.axleFriction}`,
      );
    }
    if (!(this.maxAngleStep > 0)) {
      throw new Error(`rigidbody: maxAngleStep must be positive, got ${this.maxAngleStep}`);
    }
    if (!Number.isInteger(this.maxSubsteps) || this.maxSubsteps < 1) {
      throw new Error(`rigidbody: maxSubsteps must be a positive integer, got ${this.maxSubsteps}`);
    }

    if (config.pivot === undefined) {
      this.pivot = null;
    } else {
      const px = config.pivot[0] ?? 0;
      const py = config.pivot[1] ?? 0;
      if (!Number.isFinite(px) || !Number.isFinite(py)) {
        throw new Error('rigidbody: the pivot must be a finite point');
      }
      this.pivot = [px, py];
    }
  }

  /** Clears the counters and the resolved pivot geometry, so the body can be re-placed. */
  reset(): void {
    const d = this.diagnostics;
    d.time = 0;
    d.steps = 0;
    d.substeps = 0;
    d.dissipatedEnergy = 0;
    d.appliedWork = 0;
    d.stalled = false;
    this.pivotOffset = null;
  }

  /** Inertia about whichever axis the body actually turns about. */
  inertiaAboutAxis(state: RigidBodyState): number {
    return this.pivot === null ? state.inertia : rigidInertiaAbout(state, this.pivot);
  }

  /**
   * Distance from the pivot to the centre of mass, `0` for a free body.
   *
   * The lever arm gravity acts through, and half of the physical pendulum's period.
   */
  pivotDistance(state: RigidBodyState): number {
    if (this.pivot === null) return 0;
    return Math.hypot(state.x - this.pivot[0], state.y - this.pivot[1]);
  }

  /**
   * Small-oscillation period of the body hanging from its pivot: `2π√(I_p/(mgd))`.
   *
   * `Infinity` when nothing restores it — a free body, a balanced one, or zero
   * gravity. The equivalent simple-pendulum length is `I_p/(md)`, which is why a
   * rod pivoted at its end swings like a bob on two thirds of its length.
   */
  pendulumPeriod(state: RigidBodyState): number {
    const d = this.pivotDistance(state);
    const restoring = state.mass * this.gravity * d;
    if (!(restoring > 0)) return Infinity;
    return TWO_PI * Math.sqrt(this.inertiaAboutAxis(state) / restoring);
  }

  private resolve(state: RigidBodyState): void {
    if (!rigidBodyIsFinite(state)) {
      throw new Error('rigidbody: the state is not finite; refusing to step');
    }
    if (!(state.mass > 0)) throw new Error('rigidbody: the body needs a positive mass');
    if (this.inertiaAboutAxis(state) <= 0) {
      // A point mass on its own centre has no rotational degree of freedom, and
      // dividing by its zero inertia would fill the state with NaN one step later.
      throw new Error(
        'rigidbody: the inertia about the axis is zero; give the body an extent or a pivot offset',
      );
    }
    if (this.pivot !== null && this.pivotOffset === null) {
      const c = Math.cos(state.angle);
      const s = Math.sin(state.angle);
      const rx = state.x - this.pivot[0];
      const ry = state.y - this.pivot[1];
      // R(−θ)·r: the offset in the body's own frame, captured once so that a long
      // run cannot let rounding walk the body off its axle.
      this.pivotOffset = [c * rx + s * ry, -s * rx + c * ry];
      syncPivotedPose(state, this.pivot);
    }
  }

  /**
   * Conservative torque about the axis at a given angle: applied, plus gravity and
   * the applied force through the lever arm when the body is pivoted.
   *
   * A free body feels no torque from either — gravity and `appliedForce` both act at
   * the centre of mass, which is the axis.
   */
  private conservativeTorque(state: RigidBodyState, angle: number): number {
    let torque = this.appliedTorque;
    if (this.pivot !== null && this.pivotOffset !== null) {
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const [ox, oy] = this.pivotOffset;
      const rx = c * ox - s * oy;
      const ry = s * ox + c * oy;
      torque += torque2D(rx, ry, this.forceX, this.forceY - state.mass * this.gravity);
    }
    return torque;
  }

  /** Places the centre of mass and its velocity from the angle, for a pivoted body. */
  private applyPose(state: RigidBodyState): void {
    if (this.pivot === null || this.pivotOffset === null) return;
    const c = Math.cos(state.angle);
    const s = Math.sin(state.angle);
    const [ox, oy] = this.pivotOffset;
    state.x = this.pivot[0] + c * ox - s * oy;
    state.y = this.pivot[1] + s * ox + c * oy;
    syncPivotedPose(state, this.pivot);
  }

  private verletStep(state: RigidBodyState, dt: number): void {
    const inertia = this.inertiaAboutAxis(state);
    // Kick, drift, kick — with the torque re-read at the new angle, which is what
    // makes the scheme second order rather than plain Euler.
    const alpha1 = this.conservativeTorque(state, state.angle) / inertia;
    state.angularVelocity += 0.5 * alpha1 * dt;
    state.angle += state.angularVelocity * dt;
    const alpha2 = this.conservativeTorque(state, state.angle) / inertia;
    state.angularVelocity += 0.5 * alpha2 * dt;

    if (this.pivot === null) {
      // A free body's centre of mass just accelerates under the net force.
      const ax = this.forceX / state.mass;
      const ay = this.forceY / state.mass - this.gravity;
      state.x += state.vx * dt + 0.5 * ax * dt * dt;
      state.y += state.vy * dt + 0.5 * ay * dt * dt;
      state.vx += ax * dt;
      state.vy += ay * dt;
    } else {
      this.applyPose(state);
    }
    this.diagnostics.angularAcceleration = alpha2;
    this.diagnostics.torque = alpha2 * inertia;
  }

  /**
   * Viscous damping and Coulomb axle friction, applied after the conservative step
   * and charged to `dissipatedEnergy` (decisions 5 and 6).
   */
  private dissipate(state: RigidBodyState, dt: number): void {
    if (this.angularDamping === 0 && this.axleFriction === 0) return;
    const inertia = this.inertiaAboutAxis(state);
    const before = rotationalEnergy(inertia, state.angularVelocity);

    if (this.angularDamping > 0) {
      // Exact, so it can never change sign however coarse dt is.
      state.angularVelocity *= Math.exp((-this.angularDamping * Math.abs(dt)) / inertia);
    }
    if (this.axleFriction > 0) {
      const drop = (this.axleFriction * Math.abs(dt)) / inertia;
      if (Math.abs(state.angularVelocity) <= drop) {
        state.angularVelocity = 0;
        this.diagnostics.stalled = true;
      } else {
        state.angularVelocity -= Math.sign(state.angularVelocity) * drop;
        this.diagnostics.stalled = false;
      }
    }

    this.diagnostics.dissipatedEnergy +=
      before - rotationalEnergy(inertia, state.angularVelocity);
    if (this.pivot !== null) this.applyPose(state);
  }

  /**
   * Advance by `dt`, sub-cycling when the body would sweep more than `maxAngleStep`.
   *
   * A step too coarse for the motion is softened rather than refused: a scene that
   * spun a wheel up to a thousand rad/s should get a slightly less accurate frame and
   * a diagnostic, not an exception mid-animation. A non-finite `dt` does throw — there
   * is no smaller step to fall back to, and letting it through fills the state with
   * NaN one step later.
   */
  step(state: RigidBodyState, dt: number): void {
    if (!Number.isFinite(dt)) throw new Error(`rigidbody: dt must be finite, got ${dt}`);
    this.resolve(state);
    if (dt === 0) {
      this.diagnostics.substeps = 0;
      this.refresh(state);
      return;
    }

    const sweep = Math.abs(state.angularVelocity * dt);
    let substeps = 1;
    if (sweep > this.maxAngleStep) {
      substeps = Math.min(this.maxSubsteps, Math.ceil(sweep / this.maxAngleStep));
    }
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      const spinBefore = state.angularVelocity;
      this.verletStep(state, h);
      this.diagnostics.appliedWork +=
        this.appliedTorque * 0.5 * (spinBefore + state.angularVelocity) * h;
      this.dissipate(state, h);
    }

    this.diagnostics.substeps = substeps;
    this.diagnostics.steps++;
    this.diagnostics.time += dt;
    this.refresh(state);
  }

  private refresh(state: RigidBodyState): void {
    const d = this.diagnostics;
    const inertia = this.inertiaAboutAxis(state);
    d.angle = wrapAngle(state.angle);
    d.revolutions = revolutions(state.angle);
    d.angularVelocity = state.angularVelocity;
    d.inertiaAboutAxis = inertia;
    d.angularMomentum = angularMomentum(inertia, state.angularVelocity);
    d.rotationalEnergy = rotationalEnergy(state.inertia, state.angularVelocity);
    d.translationalEnergy = translationalEnergy(state);
    d.potentialEnergy = rigidPotentialEnergy(state, this.gravity);
    d.totalEnergy = d.rotationalEnergy + d.translationalEnergy + d.potentialEnergy;
    if (d.steps === 0) {
      d.torque = this.conservativeTorque(state, state.angle);
      d.angularAcceleration = d.torque / inertia;
    }
  }
}

/** Run `steps` steps of `dt` and hand back the diagnostics. Mutates `state`. */
export function simulateRigidBody(
  state: RigidBodyState,
  config: RigidBodyConfig,
  dt: number,
  steps: number,
): RigidBodyDiagnostics {
  if (!Number.isInteger(steps) || steps < 0) {
    throw new Error(`rigidbody: steps must be a non-negative integer, got ${steps}`);
  }
  const solver = new RigidBodySolver(config);
  for (let s = 0; s < steps; s++) solver.step(state, dt);
  return solver.diagnostics;
}

/**
 * A uniform plank with weights on it, ready to pivot about its own centre — the
 * Balancing Act setup in one call.
 *
 * The beam's body frame has its origin at the plank's centre, which is where the
 * fulcrum goes: pair this with `{ pivot: [0, 0] }`. The centre of mass moves away
 * from that origin as loads are added, which is exactly the imbalance being shown.
 *
 * The plank's own mass matters: it contributes inertia even when the loads balance,
 * which is what makes a heavy plank tip slowly and a light one snap.
 */
export function makeBalanceBeam(options: {
  length: number;
  mass: number;
  loads?: readonly LeverLoad[];
  angle?: number;
}): RigidBodyState {
  const { length, mass } = options;
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new Error(`rigidbody: the beam needs a positive finite length, got ${length}`);
  }
  const parts: BodyPart[] = [
    { mass, position: [0, 0], shape: 'rod', size: length },
  ];
  for (const load of options.loads ?? []) {
    if (Math.abs(load.distance) > 0.5 * length) {
      throw new Error(
        `rigidbody: a load at ${load.distance} m is off a beam of length ${length} m`,
      );
    }
    parts.push({ mass: load.mass, position: [load.distance, 0] });
  }
  return makeRigidBody({ parts, position: [0, 0], angle: options.angle ?? 0 });
}
