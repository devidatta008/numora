/**
 * Numora — N-body gravitation.
 *
 * The `"paradigm": "particle"` half of the router: mutual gravitational
 * attraction among N masses, stepped by a symplectic integrator so an orbit
 * stays an orbit over the minutes a student leaves the tab open.
 *
 * Three decisions worth knowing before reading:
 *
 * **The state is a flat `Float64Array` with stride 3, and steps mutate it in
 * place.** This is the engine's hot loop — O(N²) pair forces at 60 fps — and the
 * alternative, allocating six `number[]` of length 3N per step, thrashes the
 * collector at exactly the N where scenes get interesting. `renderPoints2D`
 * already reads this layout, so it is also the shape the renderer expects. Use
 * `cloneParticleState` when you need history; `snapshotPositions` for a trail.
 *
 * **Softening is part of the potential, not a patch on the force.** Newtonian
 * gravity diverges at zero separation, so a close approach either explodes or
 * ejects a particle at lightspeed. The Plummer form used here replaces `1/d²`
 * with `1/(d² + ε²)^{3/2}`, and — this is the part that is easy to get wrong —
 * `potentialEnergy` uses `−Gm₁m₂/√(d² + ε²)`, whose gradient is *exactly* that
 * force. Pairing a softened force with the bare `−Gm₁m₂/d` potential makes the
 * energy diagnostic report drift that the integrator is not committing, which
 * turns the one instrument you have for judging a solver into a liar.
 *
 * **The pair loop runs `i < j` only, applying Newton's third law directly.** Half
 * the distance computations, and total momentum is conserved to rounding rather
 * than to truncation — so `totalMomentum` is a sharp test of the *integrator*
 * instead of a blunt test of the force sum.
 *
 * This module deliberately does not call into `integrators/verlet.ts`: that API
 * is `number[]`-based and returns a fresh state per step. The recurrences here
 * are the same ones, re-expressed on typed arrays, and the test suite asserts
 * step-for-step agreement with `velocityVerletStep` so the duplication stays
 * pinned to the verified implementation.
 */

/**
 * Read-only indexed access, so one force kernel serves both the `Float64Array`
 * hot loop and the plain-array intermediates an RK4 stage builds.
 */
type ReadVector = ArrayLike<number>;

/** Anything the force kernel can write component-wise. */
type WriteVector = Float64Array | number[];

/**
 * Positions and velocities are `[x₀,y₀,z₀, x₁,y₁,z₁, …]`, always three
 * components per particle even for a 2D scene, because `renderPoints2D` indexes
 * `i*3` and `i*3+1` and a 2D scene simply leaves z at zero.
 */
export interface ParticleState {
  positions: Float64Array;
  velocities: Float64Array;
  masses: Float64Array;
  count: number;
}

/**
 * | Name       | Order | Symplectic | Force calls | Use when                     |
 * |------------|-------|------------|-------------|------------------------------|
 * | `euler`    | 1     | yes        | 1           | the instability lesson       |
 * | `leapfrog` | 2     | yes        | 1           | default — orbits, long runs  |
 * | `verlet`   | 2     | yes        | 1 (cached)  | when you need aₙ each step   |
 * | `rk4`      | 4     | no         | 4           | short, accuracy-dominated    |
 *
 * `euler` here is *semi-implicit* (symplectic) Euler, not the explicit scheme:
 * it kicks before it drifts, which costs nothing and bounds the energy error
 * instead of letting it grow without limit.
 *
 * `rk4` is fourth-order and still the wrong default. It is not symplectic, so its
 * energy error accumulates monotonically; over a few hundred orbits a visibly
 * more accurate scheme produces a visibly wrong picture — the orbit spirals.
 */
export type NBodyIntegrator = 'euler' | 'leapfrog' | 'verlet' | 'rk4';

export interface NBodyConfig {
  /** Gravitational constant. Defaults to SI; scene units usually want 1. */
  G?: number;
  integrator?: NBodyIntegrator;
  /**
   * Plummer softening length ε. Default 0, i.e. exact Newtonian gravity, which
   * *will* blow up on a close approach. Set it to roughly the rendered particle
   * radius: below that separation the point-mass idealisation is already fiction.
   */
  softening?: number;
}

/** CODATA 2018, m³·kg⁻¹·s⁻². */
export const DEFAULT_G = 6.6743e-11;

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

export interface BodySpec {
  mass: number;
  /** Missing components default to 0, so a 2D scene can pass `[x, y]`. */
  position: readonly number[];
  velocity?: readonly number[];
}

export function makeParticleState(bodies: readonly BodySpec[]): ParticleState {
  const count = bodies.length;
  const positions = new Float64Array(count * 3);
  const velocities = new Float64Array(count * 3);
  const masses = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const b = bodies[i];
    masses[i] = b.mass;
    for (let k = 0; k < 3; k++) {
      positions[i * 3 + k] = b.position[k] ?? 0;
      velocities[i * 3 + k] = b.velocity?.[k] ?? 0;
    }
  }
  return { positions, velocities, masses, count };
}

export function cloneParticleState(state: ParticleState): ParticleState {
  return {
    positions: state.positions.slice(),
    velocities: state.velocities.slice(),
    masses: state.masses.slice(),
    count: state.count,
  };
}

/** Positions as `[x, y, z]` triples — for recording a trail without aliasing. */
export function snapshotPositions(state: ParticleState): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (let i = 0; i < state.count; i++) {
    out.push([state.positions[i * 3], state.positions[i * 3 + 1], state.positions[i * 3 + 2]]);
  }
  return out;
}

function assertWellFormed(state: ParticleState): void {
  const { count, positions, velocities, masses } = state;
  if (!Number.isInteger(count) || count < 0) {
    throw new Error(`NBody: count must be a non-negative integer, got ${count}`);
  }
  // Reading past the end would yield `undefined`, quietly become NaN in the pair
  // loop, and surface as an unexplained blank canvas several frames later.
  if (positions.length < count * 3) {
    throw new Error(`NBody: positions holds ${positions.length} slots, need ${count * 3}`);
  }
  if (velocities.length < count * 3) {
    throw new Error(`NBody: velocities holds ${velocities.length} slots, need ${count * 3}`);
  }
  if (masses.length < count) {
    throw new Error(`NBody: masses holds ${masses.length} slots, need ${count}`);
  }
}

// ---------------------------------------------------------------------------
// Forces
// ---------------------------------------------------------------------------

/**
 * Pairwise gravitational acceleration, written into `out` (fully overwritten).
 *
 * Reads through `ReadVector` so the same kernel serves the `Float64Array`
 * hot loop and the plain-array intermediate states an RK4 stage produces, with
 * no copying at the boundary.
 */
export function accelerationsInto(
  positions: ReadVector,
  masses: ReadVector,
  count: number,
  G: number,
  softening: number,
  out: WriteVector,
): void {
  const n = count * 3;
  for (let i = 0; i < n; i++) out[i] = 0;

  const eps2 = softening * softening;

  for (let i = 0; i < count; i++) {
    const ix = i * 3;
    const xi = positions[ix];
    const yi = positions[ix + 1];
    const zi = positions[ix + 2];
    const mi = masses[i];

    for (let j = i + 1; j < count; j++) {
      const jx = j * 3;
      const dx = positions[jx] - xi;
      const dy = positions[jx + 1] - yi;
      const dz = positions[jx + 2] - zi;

      const d2 = dx * dx + dy * dy + dz * dz + eps2;
      // Exactly coincident, unsoftened particles have no defined force
      // *direction*, and the arithmetic would be Infinity × 0 = NaN — one such
      // pair poisons every particle in the system on the next step. Contributing
      // nothing is the only finite answer, and it is the physically honest one.
      if (d2 === 0) continue;

      const invD = 1 / Math.sqrt(d2);
      const invD3 = invD * invD * invD;
      const s = G * invD3;
      const si = s * masses[j];
      const sj = s * mi;

      // Newton's third law applied at the pair, not recovered from a double loop.
      out[ix] += si * dx;
      out[ix + 1] += si * dy;
      out[ix + 2] += si * dz;
      out[jx] -= sj * dx;
      out[jx + 1] -= sj * dy;
      out[jx + 2] -= sj * dz;
    }
  }
}

/** Allocating convenience wrapper around `accelerationsInto`. */
export function accelerations(
  state: ParticleState,
  G: number = DEFAULT_G,
  softening: number = 0,
): Float64Array {
  assertWellFormed(state);
  const out = new Float64Array(state.count * 3);
  accelerationsInto(state.positions, state.masses, state.count, G, softening, out);
  return out;
}

// ---------------------------------------------------------------------------
// Conserved quantities — the raw material of a drift badge
// ---------------------------------------------------------------------------

export function kineticEnergy(state: ParticleState): number {
  let k = 0;
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    const vx = state.velocities[ix];
    const vy = state.velocities[ix + 1];
    const vz = state.velocities[ix + 2];
    k += 0.5 * state.masses[i] * (vx * vx + vy * vy + vz * vz);
  }
  return k;
}

/**
 * Gravitational potential energy, softened consistently with the force.
 *
 * `−Gm₁m₂/√(d² + ε²)` is the potential whose gradient is the Plummer-softened
 * acceleration in `accelerationsInto`. Using `−Gm₁m₂/d` here instead would make
 * every energy-drift measurement wrong by a term that grows as particles
 * approach — see the module header.
 */
export function potentialEnergy(
  state: ParticleState,
  G: number = DEFAULT_G,
  softening: number = 0,
): number {
  const eps2 = softening * softening;
  let u = 0;
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    for (let j = i + 1; j < state.count; j++) {
      const jx = j * 3;
      const dx = state.positions[jx] - state.positions[ix];
      const dy = state.positions[jx + 1] - state.positions[ix + 1];
      const dz = state.positions[jx + 2] - state.positions[ix + 2];
      const d2 = dx * dx + dy * dy + dz * dz + eps2;
      if (d2 === 0) continue; // matches the force kernel's skip
      u -= (G * state.masses[i] * state.masses[j]) / Math.sqrt(d2);
    }
  }
  return u;
}

export function totalEnergy(
  state: ParticleState,
  G: number = DEFAULT_G,
  softening: number = 0,
): number {
  return kineticEnergy(state) + potentialEnergy(state, G, softening);
}

export function totalMomentum(state: ParticleState): [number, number, number] {
  let px = 0;
  let py = 0;
  let pz = 0;
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    const m = state.masses[i];
    px += m * state.velocities[ix];
    py += m * state.velocities[ix + 1];
    pz += m * state.velocities[ix + 2];
  }
  return [px, py, pz];
}

/** L = Σ mᵢ (rᵢ × vᵢ), about the origin. */
export function angularMomentum(state: ParticleState): [number, number, number] {
  let lx = 0;
  let ly = 0;
  let lz = 0;
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    const m = state.masses[i];
    const x = state.positions[ix];
    const y = state.positions[ix + 1];
    const z = state.positions[ix + 2];
    const vx = state.velocities[ix];
    const vy = state.velocities[ix + 1];
    const vz = state.velocities[ix + 2];
    lx += m * (y * vz - z * vy);
    ly += m * (z * vx - x * vz);
    lz += m * (x * vy - y * vx);
  }
  return [lx, ly, lz];
}

export function totalMass(state: ParticleState): number {
  let m = 0;
  for (let i = 0; i < state.count; i++) m += state.masses[i];
  return m;
}

export function centerOfMass(state: ParticleState): [number, number, number] {
  const m = totalMass(state);
  if (m === 0) return [0, 0, 0];
  let x = 0;
  let y = 0;
  let z = 0;
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    x += state.masses[i] * state.positions[ix];
    y += state.masses[i] * state.positions[ix + 1];
    z += state.masses[i] * state.positions[ix + 2];
  }
  return [x / m, y / m, z / m];
}

export function centerOfMassVelocity(state: ParticleState): [number, number, number] {
  const m = totalMass(state);
  if (m === 0) return [0, 0, 0];
  const [px, py, pz] = totalMomentum(state);
  return [px / m, py / m, pz / m];
}

/**
 * Subtract the centre-of-mass velocity, in place.
 *
 * Net momentum is conserved, so any that exists at t=0 translates the whole
 * system forever and drifts it off screen. Removing it is a change of inertial
 * frame — it alters no relative motion, only the camera problem.
 */
export function removeMomentumDrift(state: ParticleState): ParticleState {
  const [vx, vy, vz] = centerOfMassVelocity(state);
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    state.velocities[ix] -= vx;
    state.velocities[ix + 1] -= vy;
    state.velocities[ix + 2] -= vz;
  }
  return state;
}

/** Translate so the centre of mass sits at the origin, in place. */
export function recenterOnCenterOfMass(state: ParticleState): ParticleState {
  const [cx, cy, cz] = centerOfMass(state);
  for (let i = 0; i < state.count; i++) {
    const ix = i * 3;
    state.positions[ix] -= cx;
    state.positions[ix + 1] -= cy;
    state.positions[ix + 2] -= cz;
  }
  return state;
}

// ---------------------------------------------------------------------------
// Analytic set-up helpers
// ---------------------------------------------------------------------------

/** Speed for a circular orbit of radius `r` about a fixed mass `M`: √(GM/r). */
export function circularOrbitSpeed(centralMass: number, r: number, G: number = DEFAULT_G): number {
  return Math.sqrt((G * centralMass) / r);
}

/** Kepler's third law: T = 2π√(a³/(G·M_total)). */
export function keplerPeriod(
  totalSystemMass: number,
  semiMajorAxis: number,
  G: number = DEFAULT_G,
): number {
  return 2 * Math.PI * Math.sqrt(semiMajorAxis ** 3 / (G * totalSystemMass));
}

/**
 * Two bodies on a mutually circular orbit about their common centre of mass,
 * already drift-free and centred.
 *
 * Both bodies orbit — treating the primary as pinned is only valid as m₂/m₁ → 0,
 * and the error shows up immediately as a wandering centre of mass. The relative
 * orbit has separation `separation`, so `keplerPeriod(m1 + m2, separation, G)` is
 * the period.
 */
export function twoBodyCircular(
  m1: number,
  m2: number,
  separation: number,
  G: number = DEFAULT_G,
): ParticleState {
  const M = m1 + m2;
  // Relative circular speed, split between the bodies by the mass ratio.
  const vRel = Math.sqrt((G * M) / separation);
  const r1 = (separation * m2) / M;
  const r2 = (separation * m1) / M;
  return makeParticleState([
    { mass: m1, position: [-r1, 0, 0], velocity: [0, (-vRel * m2) / M, 0] },
    { mass: m2, position: [r2, 0, 0], velocity: [0, (vRel * m1) / M, 0] },
  ]);
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/**
 * Stateful N-body stepper.
 *
 * `step` mutates the state it is given and returns the same object. That is the
 * allocation-free contract the render loop needs; it does mean
 * `history.push(solver.step(s, dt))` fills the history with aliases of one
 * buffer. Use `cloneParticleState` or `snapshotPositions` for history.
 */
export class NBodySolver {
  readonly G: number;
  readonly softening: number;
  readonly integrator: NBodyIntegrator;

  /** Scratch, sized on first use and reused; never handed out. */
  private a0: Float64Array = new Float64Array(0);
  private a1: Float64Array = new Float64Array(0);
  private a2: Float64Array = new Float64Array(0);
  private a3: Float64Array = new Float64Array(0);
  private xs: Float64Array = new Float64Array(0);
  private vs: Float64Array = new Float64Array(0);

  /**
   * `verlet` (KDK) reuses the end-of-step acceleration as the next step's
   * opening kick, which is what keeps it at one force call. That cache is only
   * valid while the solver is the sole writer of the state — call `invalidate`
   * after editing positions from outside, e.g. when a user drags a body.
   */
  private cacheValid = false;

  /**
   * Which state the cached acceleration belongs to. One solver driving two
   * systems would otherwise kick system B with system A's forces, which looks
   * like a plausible orbit rather than like a bug.
   */
  private cachedFor: ParticleState | null = null;

  constructor(config: NBodyConfig = {}) {
    this.G = config.G ?? DEFAULT_G;
    this.integrator = config.integrator ?? 'leapfrog';
    this.softening = config.softening ?? 0;
  }

  /** Drop the cached acceleration; required after an outside write to the state. */
  invalidate(): void {
    this.cacheValid = false;
    this.cachedFor = null;
  }

  private ensureScratch(n: number): void {
    if (this.a0.length >= n) return;
    this.a0 = new Float64Array(n);
    this.a1 = new Float64Array(n);
    this.a2 = new Float64Array(n);
    this.a3 = new Float64Array(n);
    this.xs = new Float64Array(n);
    this.vs = new Float64Array(n);
    this.invalidate(); // the cache lived in a buffer we just replaced
  }

  private accel(positions: ReadVector, masses: ReadVector, count: number, out: WriteVector): void {
    accelerationsInto(positions, masses, count, this.G, this.softening, out);
  }

  step(state: ParticleState, dt: number): ParticleState {
    assertWellFormed(state);
    // A scene computing dt from a frame delta yields NaN on its very first frame
    // more often than anyone expects, and one NaN step poisons the whole system
    // permanently. Refusing is recoverable; silently returning a dead scene is not.
    if (!Number.isFinite(dt)) throw new Error(`NBody: dt must be finite, got ${dt}`);
    if (state.count === 0 || dt === 0) return state;
    this.ensureScratch(state.count * 3);

    switch (this.integrator) {
      case 'euler':
        this.semiImplicitEuler(state, dt);
        break;
      case 'verlet':
        this.velocityVerlet(state, dt);
        break;
      case 'rk4':
        this.rk4(state, dt);
        break;
      case 'leapfrog':
      default:
        this.leapfrog(state, dt);
        break;
    }
    return state;
  }

  /** Advance by `steps` uniform steps. Returns the same, mutated, state. */
  integrate(state: ParticleState, dt: number, steps: number): ParticleState {
    for (let i = 0; i < steps; i++) this.step(state, dt);
    return state;
  }

  /**
   * Kick then drift. First order but symplectic: the energy error is bounded
   * where explicit Euler's grows without limit, for the same one force call.
   */
  private semiImplicitEuler(state: ParticleState, dt: number): void {
    const n = state.count * 3;
    const { positions, velocities, masses } = state;
    this.accel(positions, masses, state.count, this.a0);
    for (let i = 0; i < n; i++) {
      velocities[i] += dt * this.a0[i];
      positions[i] += dt * velocities[i];
    }
    this.cacheValid = false;
  }

  /**
   * Drift–kick–drift leapfrog. Second order, symplectic, one force call, and no
   * cached state — which is why it is the default: there is no staleness hazard
   * if a caller edits the system between steps.
   */
  private leapfrog(state: ParticleState, dt: number): void {
    const n = state.count * 3;
    const half = 0.5 * dt;
    const { positions, velocities, masses } = state;

    for (let i = 0; i < n; i++) positions[i] += half * velocities[i];
    this.accel(positions, masses, state.count, this.a0);
    for (let i = 0; i < n; i++) {
      velocities[i] += dt * this.a0[i];
      positions[i] += half * velocities[i];
    }
    this.cacheValid = false;
  }

  /**
   * Kick–drift–kick velocity Verlet. Same order and symplecticity as leapfrog,
   * but it leaves `aₙ` consistent with `xₙ` at the end of the step, so the
   * acceleration is available to a renderer and the next step needs one force
   * call.
   */
  private velocityVerlet(state: ParticleState, dt: number): void {
    const n = state.count * 3;
    const half = 0.5 * dt;
    const { positions, velocities, masses } = state;

    if (!this.cacheValid || this.cachedFor !== state) {
      this.accel(positions, masses, state.count, this.a0);
    }
    for (let i = 0; i < n; i++) {
      velocities[i] += half * this.a0[i];
      positions[i] += dt * velocities[i];
    }
    this.accel(positions, masses, state.count, this.a0);
    for (let i = 0; i < n; i++) velocities[i] += half * this.a0[i];
    this.cacheValid = true;
    this.cachedFor = state;
  }

  /**
   * Classical RK4 on the pair (x, v) with x' = v, v' = a(x). Four force calls,
   * fourth order, and *not* symplectic — accurate over a few orbits, spiralling
   * over a few hundred. Offered for the short accuracy-dominated case.
   */
  private rk4(state: ParticleState, dt: number): void {
    const n = state.count * 3;
    const { positions, velocities, masses } = state;
    const count = state.count;
    const h2 = 0.5 * dt;
    const { a0, a1, a2, a3, xs, vs } = this;

    // Stage 1 at (x, v).
    this.accel(positions, masses, count, a0);

    // Stage 2 at (x + h/2·v, v + h/2·a0).
    for (let i = 0; i < n; i++) xs[i] = positions[i] + h2 * velocities[i];
    for (let i = 0; i < n; i++) vs[i] = velocities[i] + h2 * a0[i];
    this.accel(xs, masses, count, a1);

    // Stage 3 at (x + h/2·v₂, v + h/2·a1), where v₂ is stage 2's velocity.
    for (let i = 0; i < n; i++) xs[i] = positions[i] + h2 * vs[i];
    // `vs` is overwritten only after it has been consumed above.
    for (let i = 0; i < n; i++) vs[i] = velocities[i] + h2 * a1[i];
    this.accel(xs, masses, count, a2);

    // Stage 4 at (x + h·v₃, v + h·a2).
    for (let i = 0; i < n; i++) xs[i] = positions[i] + dt * vs[i];
    this.accel(xs, masses, count, a3);

    // Combine. Position needs the four *velocity* slopes, which are
    // v, v + h/2·a0, v + h/2·a1, v + h·a2 — expanded here rather than stored, so
    // the position update reduces to v plus a weighted acceleration sum.
    const sixth = dt / 6;
    for (let i = 0; i < n; i++) {
      const dv = a0[i] + 2 * a1[i] + 2 * a2[i] + a3[i];
      // Σ wₖ·vₖ / 6 = v + (h/6)(a0/2·1 + … ) collapses to the form below.
      const slopeSum = 6 * velocities[i] + dt * (a0[i] + a1[i] + a2[i]);
      positions[i] += sixth * slopeSum;
      velocities[i] += sixth * dv;
    }
    this.cacheValid = false;
  }

  // --- diagnostics -----------------------------------------------------------

  energy(state: ParticleState): number {
    return totalEnergy(state, this.G, this.softening);
  }

  potential(state: ParticleState): number {
    return potentialEnergy(state, this.G, this.softening);
  }

  accelerationsOf(state: ParticleState): Float64Array {
    return accelerations(state, this.G, this.softening);
  }

  /** Hand-off to `renderPoints2D` / `points3d`, which read this layout directly. */
  getRenderableState(state: ParticleState): ParticleState {
    return state;
  }
}
