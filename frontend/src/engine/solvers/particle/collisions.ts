/**
 * Numora — hard-sphere collisions.
 *
 * The rest of the `"paradigm": "particle"` story: `nbody.ts` handles what
 * particles do at a distance, this handles what they do on contact. Impulsive
 * resolution with restitution, Coulomb friction and spin, a spatial-hash broad
 * phase, and rigid walls that report the impulse they absorbed so a box of discs
 * can be read as a gas.
 *
 * Six decisions, each of which prevents a specific silent failure:
 *
 * **Impulses are resolved sequentially, one pair at a time, not simultaneously.**
 * A simultaneous solve is a linear complementarity problem; this is a single pass
 * of pairwise impulses. For the collisions these scenes are about — two discs on
 * a table, a few hundred in a box — the two agree, because genuinely
 * simultaneous three-body contact is measure-zero. Where they differ is a
 * *resting stack*, which this solver will jitter forever rather than settle. That
 * is a real limitation, so `diagnostics.jammed` counts pairs found overlapping
 * while already separating, which is the signature. Do not use this module to
 * build a tower.
 *
 * **Every impulse is applied at the contact point, in an equal-and-opposite
 * pair.** That is not a stylistic choice: it is the reason total angular momentum
 * is conserved to rounding rather than approximately. A frictionless normal
 * impulse acts along the line of centres and so has no moment about either
 * centre, which makes angular-momentum conservation automatic and therefore
 * *untested* — the interesting case is friction. A tangential impulse has a
 * moment arm of one radius, so if it changes velocities without also changing
 * spins, angular momentum walks. The failure is invisible in the picture (two
 * discs separating look correct either way) and shows up only as a conservation
 * badge that drifts, which turns the one instrument for judging the solver into a
 * liar. `collisionAngularMomentum` sums the orbital *and* spin parts for exactly
 * this reason.
 *
 * **Spin is a scalar and the world is the xy-plane.** ω is the out-of-plane
 * component, kept in its own array rather than in the interleaved position
 * buffer, because the renderer indexes that buffer at stride 3 and does not know
 * about rotation. The normal impulse would generalise to 3D unchanged; the
 * tangential one would need a full inertia tensor. `makeCollisionState` therefore
 * rejects a non-zero z outright instead of letting a particle drift out of the
 * plane where the collision test cannot see it.
 *
 * **Overlap is projected out after the impulse.** Time is discrete, so a pair is
 * always already interpenetrating by the time it is detected. Leaving the overlap
 * in place means the pair re-collides on the next step, and the next, which reads
 * as two discs welding themselves together — the classic sticky-collision bug.
 * The projection moves positions only, split by inverse mass, so it changes no
 * velocity and injects no kinetic energy.
 *
 * **Fast particles force sub-cycling.** A disc that moves more than its own
 * radius in one step can pass clean through another one. Nothing errors; the
 * collision simply never happens, the count comes out low, and a gas reads a
 * pressure well below `NkT/A` for no visible reason. `step` sub-divides `dt`
 * until the fastest particle moves less than half the smallest radius, up to
 * `maxSubsteps`, and reports the count.
 *
 * **Energy loss is measured, not modelled.** `diagnostics.energyLost`
 * accumulates the actual kinetic-energy difference across each resolution rather
 * than a closed form, so it stays right when restitution and friction act
 * together and the closed form no longer applies. `pairEnergyLoss` gives the
 * analytic normal-only result separately, for scenes that want to predict rather
 * than measure — and for the tests, which check the two against each other.
 *
 * `ParticleState` and the conservation helpers come from `nbody.ts`: reusing the
 * already-verified `angularMomentum` means the collision tests measure L with the
 * same code the N-body tests validated, instead of with a second implementation
 * that could be wrong in a matching way.
 */

import {
  type ParticleState,
  angularMomentum,
  kineticEnergy,
  totalMomentum,
} from './nbody';

export type { ParticleState };
export { makeParticleState, cloneParticleState, snapshotPositions } from './nbody';

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/**
 * A `ParticleState` plus the two things contact needs: a radius, and a spin.
 *
 * `spins` is one scalar per particle (rad/s, positive counter-clockwise), and
 * `inertias` caches `factor·m·r²` so the tangential impulse does not recompute it
 * per contact. Both are plain arrays alongside the interleaved buffer, so
 * anything that consumes a `ParticleState` — `renderPoints2D`, every conservation
 * helper in `nbody.ts` — works on this unchanged.
 */
export interface CollisionState extends ParticleState {
  radii: Float64Array;
  spins: Float64Array;
  inertias: Float64Array;
}

export interface DiscSpec {
  mass: number;
  radius: number;
  /** `[x, y]`. A third component is accepted only if it is zero. */
  position: readonly number[];
  velocity?: readonly number[];
  /** Out-of-plane angular velocity, rad/s. Default 0. */
  spin?: number;
}

/**
 * `I = factor · m · r²`. The default 0.5 is a uniform disc, which is what the
 * renderer draws. A solid sphere is 0.4, a hoop 1.0, and a point mass 0 — but a
 * zero here makes the tangential impulse infinite, so it is rejected.
 */
export const DISC_INERTIA_FACTOR = 0.5;
export const SPHERE_INERTIA_FACTOR = 0.4;
export const HOOP_INERTIA_FACTOR = 1;

/** Boltzmann constant, J/K. Restated rather than imported: this module is L2. */
export const BOLTZMANN = 1.380649e-23;

export function collisionMomentOfInertia(
  mass: number,
  radius: number,
  factor: number = DISC_INERTIA_FACTOR,
): number {
  return factor * mass * radius * radius;
}

export function makeCollisionState(
  discs: readonly DiscSpec[],
  inertiaFactor: number = DISC_INERTIA_FACTOR,
): CollisionState {
  const count = discs.length;
  const positions = new Float64Array(count * 3);
  const velocities = new Float64Array(count * 3);
  const masses = new Float64Array(count);
  const radii = new Float64Array(count);
  const spins = new Float64Array(count);
  const inertias = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const d = discs[i];
    if (!(d.mass > 0) || !Number.isFinite(d.mass)) {
      throw new Error(`collisions: disc ${i} needs a positive finite mass, got ${d.mass}`);
    }
    if (!(d.radius > 0) || !Number.isFinite(d.radius)) {
      throw new Error(`collisions: disc ${i} needs a positive finite radius, got ${d.radius}`);
    }
    // A z component the collision test cannot see is worse than an error: the
    // particle drifts out of plane and simply stops colliding.
    const pz = d.position[2] ?? 0;
    const vz = d.velocity?.[2] ?? 0;
    if (pz !== 0 || vz !== 0) {
      throw new Error(
        `collisions: disc ${i} has out-of-plane motion (z=${pz}, vz=${vz}); this solver is 2D`,
      );
    }
    masses[i] = d.mass;
    radii[i] = d.radius;
    spins[i] = d.spin ?? 0;
    inertias[i] = collisionMomentOfInertia(d.mass, d.radius, inertiaFactor);
    positions[i * 3] = d.position[0] ?? 0;
    positions[i * 3 + 1] = d.position[1] ?? 0;
    velocities[i * 3] = d.velocity?.[0] ?? 0;
    velocities[i * 3 + 1] = d.velocity?.[1] ?? 0;
  }
  return { positions, velocities, masses, radii, spins, inertias, count };
}

export function cloneCollisionState(state: CollisionState): CollisionState {
  return {
    positions: state.positions.slice(),
    velocities: state.velocities.slice(),
    masses: state.masses.slice(),
    radii: state.radii.slice(),
    spins: state.spins.slice(),
    inertias: state.inertias.slice(),
    count: state.count,
  };
}

/** True when every z position and velocity is zero — the solver's precondition. */
export function collisionStateIsPlanar(state: CollisionState): boolean {
  for (let i = 0; i < state.count; i++) {
    if (state.positions[i * 3 + 2] !== 0) return false;
    if (state.velocities[i * 3 + 2] !== 0) return false;
  }
  return true;
}

export function collisionStateIsFinite(state: CollisionState): boolean {
  for (let i = 0; i < state.count; i++) {
    if (!Number.isFinite(state.positions[i * 3])) return false;
    if (!Number.isFinite(state.positions[i * 3 + 1])) return false;
    if (!Number.isFinite(state.velocities[i * 3])) return false;
    if (!Number.isFinite(state.velocities[i * 3 + 1])) return false;
    if (!Number.isFinite(state.spins[i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Conserved quantities
// ---------------------------------------------------------------------------

/**
 * Translational + rotational kinetic energy, `Σ ½mv² + ½Iω²`.
 *
 * Reduces to `nbody.kineticEnergy` when every spin is zero, which is the
 * frictionless case — and the tests check that, so a scene that never enables
 * friction can trust either function.
 */
export function collisionKineticEnergy(state: CollisionState): number {
  let ke = kineticEnergy(state);
  for (let i = 0; i < state.count; i++) {
    ke += 0.5 * state.inertias[i] * state.spins[i] * state.spins[i];
  }
  return ke;
}

/** Rotational part alone, `Σ ½Iω²`. */
export function collisionRotationalEnergy(state: CollisionState): number {
  let ke = 0;
  for (let i = 0; i < state.count; i++) {
    ke += 0.5 * state.inertias[i] * state.spins[i] * state.spins[i];
  }
  return ke;
}

/** `[pₓ, p_y]`. Delegates to the verified 3-vector sum and drops the zero z. */
export function collisionLinearMomentum(state: CollisionState): [number, number] {
  const p = totalMomentum(state);
  return [p[0], p[1]];
}

/**
 * Total angular momentum about `(originX, originY)`: orbital `Σ m(x v_y − y v_x)`
 * plus spin `Σ Iω`.
 *
 * The spin term is the whole point. A friction impulse moves angular momentum
 * from the orbital column to the spin column; omit the second sum and the badge
 * reports a violation that the solver did not commit.
 */
export function collisionAngularMomentum(
  state: CollisionState,
  originX = 0,
  originY = 0,
): number {
  let spin = 0;
  for (let i = 0; i < state.count; i++) spin += state.inertias[i] * state.spins[i];

  if (originX === 0 && originY === 0) return angularMomentum(state)[2] + spin;

  let orbital = 0;
  for (let i = 0; i < state.count; i++) {
    const x = state.positions[i * 3] - originX;
    const y = state.positions[i * 3 + 1] - originY;
    orbital += state.masses[i] * (x * state.velocities[i * 3 + 1] - y * state.velocities[i * 3]);
  }
  return orbital + spin;
}

// ---------------------------------------------------------------------------
// Closed forms — the scene-facing predictions, and the tests' references
// ---------------------------------------------------------------------------

/**
 * The 1D two-body result with restitution `e`, as
 * `[v₁, v₂]`.
 *
 * `e = 1` is elastic and gives the textbook
 * `v₁ = ((m₁−m₂)u₁ + 2m₂u₂)/(m₁+m₂)`; `e = 0` sends both to the centre-of-mass
 * velocity. Exported because a scene that only needs the answer should not have
 * to run the solver to get it, and because it is the reference the solver is
 * tested against.
 */
export function collisionFinalSpeeds1D(
  m1: number,
  u1: number,
  m2: number,
  u2: number,
  restitution = 1,
): [number, number] {
  if (!(m1 > 0) || !(m2 > 0)) throw new Error('collisions: masses must be positive');
  const total = m1 + m2;
  const vCom = (m1 * u1 + m2 * u2) / total;
  // Each body's velocity relative to the COM simply reverses and shrinks by e.
  return [vCom - restitution * (m2 / total) * (u1 - u2), vCom + restitution * (m1 / total) * (u1 - u2)];
}

/**
 * Kinetic energy dissipated by a normal impulse alone:
 * `½ μ (1 − e²) u_n²` with reduced mass `μ = m₁m₂/(m₁+m₂)`.
 *
 * Normal-only. Once friction is in play the loss also has a tangential term and
 * this under-reports, which is why the solver measures instead.
 */
export function pairEnergyLoss(
  m1: number,
  m2: number,
  approachSpeed: number,
  restitution: number,
): number {
  const mu = (m1 * m2) / (m1 + m2);
  return 0.5 * mu * (1 - restitution * restitution) * approachSpeed * approachSpeed;
}

/** Restitution read off a measured pair of relative normal speeds, `−v'/v`. */
export function restitutionFromSpeeds(approachSpeed: number, separationSpeed: number): number {
  if (approachSpeed === 0) throw new Error('collisions: approach speed must be non-zero');
  return separationSpeed / approachSpeed;
}

/** Centre-to-centre distance between two discs. */
export function pairDistance(state: CollisionState, i: number, j: number): number {
  return Math.hypot(
    state.positions[j * 3] - state.positions[i * 3],
    state.positions[j * 3 + 1] - state.positions[i * 3 + 1],
  );
}

/** How far two discs interpenetrate; negative when they are apart. */
export function pairOverlap(state: CollisionState, i: number, j: number): number {
  return state.radii[i] + state.radii[j] - pairDistance(state, i, j);
}

/**
 * Rate of closure along the line of centres — positive while approaching.
 *
 * Sign matters: a pair that overlaps but is already separating must *not* be
 * given another impulse, or the two lock together and gain energy every step.
 */
export function pairApproachSpeed(state: CollisionState, i: number, j: number): number {
  const dx = state.positions[j * 3] - state.positions[i * 3];
  const dy = state.positions[j * 3 + 1] - state.positions[i * 3 + 1];
  const d = Math.hypot(dx, dy);
  if (d === 0) return 0;
  const rvx = state.velocities[j * 3] - state.velocities[i * 3];
  const rvy = state.velocities[j * 3 + 1] - state.velocities[i * 3 + 1];
  return -(rvx * dx + rvy * dy) / d;
}

/**
 * 2D ideal-gas pressure — a *force per unit length*, since the "volume" of a 2D
 * box is its area and its "surface" is its perimeter. `P = NkT/A`.
 */
export function idealGasPressure2D(count: number, temperature: number, area: number): number {
  if (!(area > 0)) throw new Error('collisions: area must be positive');
  return (count * BOLTZMANN * temperature) / area;
}

/**
 * Temperature from kinetic energy by equipartition: `KE = ½ · dof · N · kT`, so
 * `T = 2·KE/(dof·N·k)`.
 *
 * `dof` defaults to 2 because this solver is planar. The 3D form the blueprint
 * quotes for molecular dynamics, `T = (2/3)KE/k` per particle, is `dof = 3`.
 * Getting this wrong scales every temperature by 3/2, which looks like a units
 * bug rather than a dimensionality one.
 */
export function temperatureFromKineticEnergy(
  kineticEnergyTotal: number,
  count: number,
  dof = 2,
): number {
  if (count <= 0) throw new Error('collisions: count must be positive');
  return (2 * kineticEnergyTotal) / (dof * count * BOLTZMANN);
}

/**
 * 2D mean free path `λ = 1/(√2 · n · 2r)`, with `n` discs per unit area.
 *
 * The collision cross-section of two identical discs is their diameter, not their
 * radius: contact happens when the centres come within `2r`.
 */
export function meanFreePath2D(numberDensity: number, radius: number): number {
  if (!(numberDensity > 0) || !(radius > 0)) {
    throw new Error('collisions: density and radius must be positive');
  }
  return 1 / (Math.SQRT2 * numberDensity * 2 * radius);
}

/** Fraction of the box area covered by discs. Above ~0.7 the solver will jam. */
export function packingFraction(state: CollisionState, box: CollisionBox): number {
  const area = (box.xMax - box.xMin) * (box.yMax - box.yMin);
  if (!(area > 0)) throw new Error('collisions: box must have positive area');
  let discs = 0;
  for (let i = 0; i < state.count; i++) discs += Math.PI * state.radii[i] * state.radii[i];
  return discs / area;
}

// ---------------------------------------------------------------------------
// Broad phase
// ---------------------------------------------------------------------------

export interface CollisionBox {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

/**
 * Cell size that makes the 3×3 neighbourhood sufficient: twice the largest
 * radius, so no touching pair can be more than one cell apart.
 */
export function broadPhaseCellSize(state: CollisionState): number {
  let maxR = 0;
  for (let i = 0; i < state.count; i++) maxR = Math.max(maxR, state.radii[i]);
  return 2 * maxR;
}

interface GridScratch {
  head: Int32Array;
  next: Int32Array;
  cellX: Int32Array;
  cellY: Int32Array;
  buckets: number;
}

function makeGridScratch(count: number): GridScratch {
  // A power-of-two bucket count so the hash reduces with a mask. Two buckets per
  // particle keeps chains short without a resize dance.
  let buckets = 16;
  while (buckets < count * 2) buckets *= 2;
  return {
    head: new Int32Array(buckets),
    next: new Int32Array(count),
    cellX: new Int32Array(count),
    cellY: new Int32Array(count),
    buckets,
  };
}

/**
 * A hash grid rather than a dense one, so the scene needs no bounding box and an
 * unbounded, sparsely-populated world costs memory proportional to the particle
 * count instead of to the extent it happens to span.
 */
function hashCell(cx: number, cy: number, mask: number): number {
  return ((cx * 92837111) ^ (cy * 689287499)) & mask;
}

/**
 * Visit every pair whose discs are within one cell of each other, exactly once.
 * Returns the number of pairs visited — the broad phase's own cost, which the
 * caller reports so a scene can see that it is doing less work than `N(N−1)/2`.
 */
function forEachCandidatePair(
  state: CollisionState,
  cellSize: number,
  g: GridScratch,
  visit: (i: number, j: number) => void,
): number {
  const n = state.count;
  const mask = g.buckets - 1;
  g.head.fill(-1);

  const inv = 1 / cellSize;
  for (let i = 0; i < n; i++) {
    const cx = Math.floor(state.positions[i * 3] * inv);
    const cy = Math.floor(state.positions[i * 3 + 1] * inv);
    g.cellX[i] = cx;
    g.cellY[i] = cy;
    const b = hashCell(cx, cy, mask);
    g.next[i] = g.head[b];
    g.head[b] = i;
  }

  let tested = 0;
  for (let i = 0; i < n; i++) {
    const cx = g.cellX[i];
    const cy = g.cellY[i];
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const qx = cx + dx;
        const qy = cy + dy;
        let j = g.head[hashCell(qx, qy, mask)];
        while (j >= 0) {
          // `j > i` visits each unordered pair once; the cell comparison filters
          // the false neighbours a hash collision drags into the chain, so a
          // collision costs a comparison rather than a wrong pair.
          if (j > i && g.cellX[j] === qx && g.cellY[j] === qy) {
            tested++;
            visit(i, j);
          }
          j = g.next[j];
        }
      }
    }
  }
  return tested;
}

/**
 * Candidate pairs from the broad phase, as `[i, j]` with `i < j`. Allocating —
 * for scenes and tests, not for the hot loop, which uses the callback form.
 */
export function broadPhasePairs(state: CollisionState, cellSize?: number): [number, number][] {
  const size = cellSize ?? broadPhaseCellSize(state);
  if (!(size > 0)) throw new Error('collisions: broad-phase cell size must be positive');
  const g = makeGridScratch(Math.max(1, state.count));
  const out: [number, number][] = [];
  forEachCandidatePair(state, size, g, (i, j) => out.push([i, j]));
  return out;
}

/** Every pair that is actually overlapping, by brute force. The oracle. */
export function overlappingPairs(state: CollisionState): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < state.count; i++) {
    for (let j = i + 1; j < state.count; j++) {
      if (pairOverlap(state, i, j) > 0) out.push([i, j]);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Impulse resolution
// ---------------------------------------------------------------------------

export interface ContactOptions {
  /** Normal restitution, 0 (perfectly inelastic) to 1 (elastic). Default 1. */
  restitution?: number;
  /**
   * Coulomb friction coefficient, capping the tangential impulse at `μ|jₙ|`.
   * Default 0 — frictionless, so no spin is ever created.
   */
  friction?: number;
  /**
   * Remove the tangential surface velocity outright, ignoring the Coulomb cap.
   * This is the "stick" mode: the contact points move together afterwards, and
   * the discs spin up by exactly enough to conserve angular momentum.
   */
  stick?: boolean;
}

/**
 * Resolve one pair if it is overlapping *and* approaching. Returns true when an
 * impulse was applied.
 *
 * Positions are not touched — separation is the solver's job, because it knows
 * how much of the overlap the caller wants projected out.
 */
export function resolvePair(
  state: CollisionState,
  i: number,
  j: number,
  options: ContactOptions = {},
): boolean {
  const e = options.restitution ?? 1;
  const mu = options.friction ?? 0;
  const stick = options.stick ?? false;

  const dx = state.positions[j * 3] - state.positions[i * 3];
  const dy = state.positions[j * 3 + 1] - state.positions[i * 3 + 1];
  const dist = Math.hypot(dx, dy);
  if (dist === 0) return false; // Coincident centres have no line of action.
  if (dist >= state.radii[i] + state.radii[j]) return false;

  // n̂ from i to j; t̂ = ẑ × n̂, so a positive spin carries the contact point in +t̂.
  const nx = dx / dist;
  const ny = dy / dist;
  const tx = -ny;
  const ty = nx;

  const mi = state.masses[i];
  const mj = state.masses[j];
  const invM = 1 / mi + 1 / mj;

  const rvx = state.velocities[j * 3] - state.velocities[i * 3];
  const rvy = state.velocities[j * 3 + 1] - state.velocities[i * 3 + 1];
  const vn = rvx * nx + rvy * ny;
  // Already separating: an overlapping pair here means the previous step left
  // them interpenetrating. Impulsing again would pump energy in indefinitely.
  if (vn >= 0) return false;

  const jn = -(1 + e) * vn / invM;
  state.velocities[i * 3] -= (jn / mi) * nx;
  state.velocities[i * 3 + 1] -= (jn / mi) * ny;
  state.velocities[j * 3] += (jn / mj) * nx;
  state.velocities[j * 3 + 1] += (jn / mj) * ny;

  if (!stick && mu <= 0) return true;

  // Tangential surface velocity of j relative to i at the contact point. The
  // contact sits at +Rᵢn̂ from i and −Rⱼn̂ from j, so both spins push it along t̂.
  const ri = state.radii[i];
  const rj = state.radii[j];
  const vt =
    rvx * tx + rvy * ty - state.spins[j] * rj - state.spins[i] * ri;
  if (vt === 0) return true;

  const invMt = invM + (ri * ri) / state.inertias[i] + (rj * rj) / state.inertias[j];
  let jt = -vt / invMt;
  if (!stick) {
    const cap = mu * Math.abs(jn);
    if (Math.abs(jt) > cap) jt = Math.sign(jt) * cap;
  }

  state.velocities[i * 3] -= (jt / mi) * tx;
  state.velocities[i * 3 + 1] -= (jt / mi) * ty;
  state.velocities[j * 3] += (jt / mj) * tx;
  state.velocities[j * 3 + 1] += (jt / mj) * ty;
  // Both torques have the same sign: the impulse pushes j's contact point along
  // +t̂ and i's along −t̂, and the moment arms point opposite ways too.
  state.spins[i] -= (ri * jt) / state.inertias[i];
  state.spins[j] -= (rj * jt) / state.inertias[j];
  return true;
}

/**
 * Push an overlapping pair apart along the line of centres, split by inverse
 * mass. Positions only, so no energy is created.
 */
export function separatePair(state: CollisionState, i: number, j: number, fraction = 1): void {
  const overlap = pairOverlap(state, i, j);
  if (overlap <= 0) return;
  const dx = state.positions[j * 3] - state.positions[i * 3];
  const dy = state.positions[j * 3 + 1] - state.positions[i * 3 + 1];
  const dist = Math.hypot(dx, dy);
  if (dist === 0) return;
  const mi = state.masses[i];
  const mj = state.masses[j];
  const share = (fraction * overlap) / (mi + mj);
  const ux = dx / dist;
  const uy = dy / dist;
  state.positions[i * 3] -= ux * share * mj;
  state.positions[i * 3 + 1] -= uy * share * mj;
  state.positions[j * 3] += ux * share * mi;
  state.positions[j * 3 + 1] += uy * share * mi;
}

/**
 * Bounce one disc off the walls of `box`, returning the total impulse magnitude
 * delivered to the walls — the quantity that integrates to pressure.
 *
 * A wall is an infinitely massive, immovable partner, so the pair formulas apply
 * with `1/m₂ → 0` and `R₂ → 0`.
 */
export function resolveWalls(
  state: CollisionState,
  i: number,
  box: CollisionBox,
  options: ContactOptions = {},
): number {
  const e = options.restitution ?? 1;
  const mu = options.friction ?? 0;
  const stick = options.stick ?? false;
  const m = state.masses[i];
  const r = state.radii[i];
  const inertia = state.inertias[i];
  let impulse = 0;

  // Each wall in turn, as an axis-aligned normal pointing from the disc's centre
  // toward the wall it is penetrating.
  const walls: [number, number, boolean][] = [
    [-1, 0, state.positions[i * 3] - r < box.xMin],
    [1, 0, state.positions[i * 3] + r > box.xMax],
    [0, -1, state.positions[i * 3 + 1] - r < box.yMin],
    [0, 1, state.positions[i * 3 + 1] + r > box.yMax],
  ];

  for (const [nx, ny, hit] of walls) {
    if (!hit) continue;
    const vn = state.velocities[i * 3] * nx + state.velocities[i * 3 + 1] * ny;
    if (vn <= 0) continue; // Moving away from this wall already.

    const jn = (1 + e) * m * vn;
    state.velocities[i * 3] -= (jn / m) * nx;
    state.velocities[i * 3 + 1] -= (jn / m) * ny;
    impulse += jn;

    if (stick || mu > 0) {
      const tx = -ny;
      const ty = nx;
      const vt = state.velocities[i * 3] * tx + state.velocities[i * 3 + 1] * ty + state.spins[i] * r;
      if (vt !== 0) {
        const invMt = 1 / m + (r * r) / inertia;
        let jt = -vt / invMt;
        if (!stick) {
          const cap = mu * jn;
          if (Math.abs(jt) > cap) jt = Math.sign(jt) * cap;
        }
        state.velocities[i * 3] += (jt / m) * tx;
        state.velocities[i * 3 + 1] += (jt / m) * ty;
        state.spins[i] += (r * jt) / inertia;
      }
    }

    // Project the disc back inside. Clamping the *penetrating* coordinate only,
    // so a corner hit resolved on two walls in one pass lands correctly.
    if (nx < 0) state.positions[i * 3] = box.xMin + r;
    else if (nx > 0) state.positions[i * 3] = box.xMax - r;
    if (ny < 0) state.positions[i * 3 + 1] = box.yMin + r;
    else if (ny > 0) state.positions[i * 3 + 1] = box.yMax - r;
  }
  return impulse;
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export interface CollisionConfig extends ContactOptions {
  /** Wall restitution. Defaults to `restitution`, so one slider drives both. */
  wallRestitution?: number;
  /** Wall friction. Defaults to `friction`. */
  wallFriction?: number;
  /** `null` (the default) is an unbounded world. */
  box?: CollisionBox | null;
  /** Uniform acceleration, e.g. `[0, -9.81]`. Default none. */
  gravity?: readonly [number, number];
  /** Cap on sub-cycles per `step`. Default 8. */
  maxSubsteps?: number;
  /**
   * Fraction of each overlap projected out per resolution, 0–1. Default 1.
   * Below 1 the residual is left for the next step, which is gentler on a dense
   * pack at the cost of visible interpenetration.
   */
  positionCorrection?: number;
  /** Broad-phase cell size. Default `2 × max radius`, recomputed per step. */
  cellSize?: number;
}

export interface CollisionDiagnostics {
  /** Pair impulses applied during the last `step`. */
  collisions: number;
  wallHits: number;
  /** Pairs the broad phase handed to the narrow phase. */
  pairsTested: number;
  /** `N(N−1)/2` — what brute force would have cost. */
  pairsTotal: number;
  /** Cumulative kinetic energy dissipated, measured. Reset with `reset()`. */
  energyLost: number;
  /** Cumulative impulse delivered to the walls. Divide by `perimeter·Δt` for P. */
  wallImpulse: number;
  /** Sub-cycles the last `step` needed. */
  substeps: number;
  /** Deepest interpenetration seen during the last `step`. */
  maxOverlap: number;
  /**
   * Pairs found overlapping while already separating. Non-zero means the
   * sequential solver could not resolve a contact cluster — a jammed stack.
   */
  jammed: number;
}

export class CollisionSolver {
  readonly restitution: number;
  readonly wallRestitution: number;
  readonly friction: number;
  readonly wallFriction: number;
  readonly stick: boolean;
  readonly box: CollisionBox | null;
  readonly gravityX: number;
  readonly gravityY: number;
  readonly maxSubsteps: number;
  readonly positionCorrection: number;
  readonly cellSize: number | undefined;

  readonly diagnostics: CollisionDiagnostics = {
    collisions: 0,
    wallHits: 0,
    pairsTested: 0,
    pairsTotal: 0,
    energyLost: 0,
    wallImpulse: 0,
    substeps: 0,
    maxOverlap: 0,
    jammed: 0,
  };

  private grid: GridScratch = makeGridScratch(1);
  private pairOptions: ContactOptions;
  private wallOptions: ContactOptions;

  constructor(config: CollisionConfig = {}) {
    this.restitution = config.restitution ?? 1;
    this.wallRestitution = config.wallRestitution ?? this.restitution;
    this.friction = config.friction ?? 0;
    this.wallFriction = config.wallFriction ?? this.friction;
    this.stick = config.stick ?? false;
    this.box = config.box ?? null;
    this.gravityX = config.gravity?.[0] ?? 0;
    this.gravityY = config.gravity?.[1] ?? 0;
    this.maxSubsteps = config.maxSubsteps ?? 8;
    this.positionCorrection = config.positionCorrection ?? 1;
    this.cellSize = config.cellSize;

    for (const [name, value] of [
      ['restitution', this.restitution],
      ['wallRestitution', this.wallRestitution],
    ] as const) {
      if (!(value >= 0 && value <= 1)) {
        throw new Error(`collisions: ${name} must be in [0, 1], got ${value}`);
      }
    }
    if (this.friction < 0 || this.wallFriction < 0) {
      throw new Error('collisions: friction must be non-negative');
    }
    if (!(this.maxSubsteps >= 1)) throw new Error('collisions: maxSubsteps must be at least 1');
    if (!(this.positionCorrection >= 0 && this.positionCorrection <= 1)) {
      throw new Error('collisions: positionCorrection must be in [0, 1]');
    }

    this.pairOptions = { restitution: this.restitution, friction: this.friction, stick: this.stick };
    this.wallOptions = {
      restitution: this.wallRestitution,
      friction: this.wallFriction,
      stick: this.stick,
    };
  }

  /** Zero the cumulative counters. Per-step counters are cleared by `step`. */
  reset(): void {
    const d = this.diagnostics;
    d.energyLost = 0;
    d.wallImpulse = 0;
    d.collisions = 0;
    d.wallHits = 0;
    d.pairsTested = 0;
    d.pairsTotal = 0;
    d.substeps = 0;
    d.maxOverlap = 0;
    d.jammed = 0;
  }

  private ensureScratch(state: CollisionState): void {
    if (this.grid.next.length < state.count) {
      this.grid = makeGridScratch(Math.max(1, state.count));
    }
  }

  /**
   * Advance by `dt`, sub-cycling as needed so no disc travels more than half the
   * smallest radius in one sub-step.
   *
   * Sub-cycles rather than throwing on a too-large `dt`: a scene that hands over
   * a step three times too big should render slightly softer collisions, not
   * blow up. A non-finite `dt` is different — there is no smaller step to fall
   * back to, and letting it through fills the buffers with NaN.
   */
  step(state: CollisionState, dt: number): void {
    if (!Number.isFinite(dt)) throw new Error(`collisions: dt must be finite, got ${dt}`);
    if (dt === 0) return;
    this.ensureScratch(state);

    const d = this.diagnostics;
    d.collisions = 0;
    d.wallHits = 0;
    d.pairsTested = 0;
    d.pairsTotal = (state.count * (state.count - 1)) / 2;
    d.maxOverlap = 0;
    d.jammed = 0;

    let maxSpeed = 0;
    let minRadius = Infinity;
    for (let i = 0; i < state.count; i++) {
      maxSpeed = Math.max(
        maxSpeed,
        Math.hypot(state.velocities[i * 3], state.velocities[i * 3 + 1]),
      );
      minRadius = Math.min(minRadius, state.radii[i]);
    }
    let substeps = 1;
    if (Number.isFinite(minRadius) && minRadius > 0 && maxSpeed > 0) {
      const travel = maxSpeed * Math.abs(dt);
      substeps = Math.min(this.maxSubsteps, Math.max(1, Math.ceil(travel / (0.5 * minRadius))));
    }
    d.substeps = substeps;

    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) this.substep(state, h);
  }

  private substep(state: CollisionState, h: number): void {
    const d = this.diagnostics;
    const n = state.count;

    // Semi-implicit Euler: kick then drift, which bounds the energy error of the
    // free-flight phase instead of letting it grow. Between contacts there is no
    // position-dependent force, so for uniform gravity this is exact in velocity
    // and off by the usual ½gh² in position — the same order the collision times
    // are resolved to anyway.
    if (this.gravityX !== 0 || this.gravityY !== 0) {
      for (let i = 0; i < n; i++) {
        state.velocities[i * 3] += this.gravityX * h;
        state.velocities[i * 3 + 1] += this.gravityY * h;
      }
    }
    for (let i = 0; i < n; i++) {
      state.positions[i * 3] += state.velocities[i * 3] * h;
      state.positions[i * 3 + 1] += state.velocities[i * 3 + 1] * h;
    }

    const before = collisionKineticEnergy(state);

    if (this.box !== null) {
      const box = this.box;
      for (let i = 0; i < n; i++) {
        const impulse = resolveWalls(state, i, box, this.wallOptions);
        if (impulse > 0) {
          d.wallHits++;
          d.wallImpulse += impulse;
        }
      }
    }

    if (n > 1) {
      const size = this.cellSize ?? broadPhaseCellSize(state);
      if (size > 0) {
        d.pairsTested += forEachCandidatePair(state, size, this.grid, (i, j) => {
          const overlap = pairOverlap(state, i, j);
          if (overlap <= 0) return;
          d.maxOverlap = Math.max(d.maxOverlap, overlap);
          if (resolvePair(state, i, j, this.pairOptions)) d.collisions++;
          else if (pairApproachSpeed(state, i, j) <= 0) d.jammed++;
          if (this.positionCorrection > 0) separatePair(state, i, j, this.positionCorrection);
        });
      }
    }

    // Measured, not modelled: with restitution and friction acting together no
    // single closed form covers the loss, and a wall contact adds its own.
    d.energyLost += before - collisionKineticEnergy(state);
  }
}

/** One-shot convenience: build a solver, run `steps` of `dt`, return diagnostics. */
export function simulateCollisions(
  state: CollisionState,
  config: CollisionConfig,
  dt: number,
  steps: number,
): CollisionDiagnostics {
  const solver = new CollisionSolver(config);
  for (let s = 0; s < steps; s++) solver.step(state, dt);
  return solver.diagnostics;
}

/**
 * Pressure from accumulated wall impulse: `P = Σ|Δp| / (perimeter · elapsed)`.
 *
 * In 2D this is a force per unit length, which is what `idealGasPressure2D`
 * returns too — the pair is only comparable because both use the perimeter as
 * the "surface".
 */
export function pressureFromWallImpulse(
  wallImpulse: number,
  box: CollisionBox,
  elapsed: number,
): number {
  const perimeter = 2 * (box.xMax - box.xMin + box.yMax - box.yMin);
  if (!(perimeter > 0) || !(elapsed > 0)) {
    throw new Error('collisions: perimeter and elapsed time must be positive');
  }
  return wallImpulse / (perimeter * elapsed);
}

/**
 * Discs on a square lattice inside `box`, each given speed `speed` in a
 * direction that depends only on its index — deterministic, so a gas run is
 * reproducible without threading an RNG through this module.
 */
export function latticeGas(
  box: CollisionBox,
  perSide: number,
  radius: number,
  mass: number,
  speed: number,
): CollisionState {
  if (!(perSide >= 1)) throw new Error('collisions: perSide must be at least 1');
  const discs: DiscSpec[] = [];
  const w = (box.xMax - box.xMin) / perSide;
  const hgt = (box.yMax - box.yMin) / perSide;
  if (2 * radius > Math.min(w, hgt)) {
    throw new Error(`collisions: radius ${radius} does not fit a ${perSide}×${perSide} lattice`);
  }
  for (let a = 0; a < perSide; a++) {
    for (let b = 0; b < perSide; b++) {
      // An irrational multiple of 2π so the directions never repeat or align into
      // a standing pattern that would never collide.
      const theta = (a * perSide + b) * 2.399963229728653;
      discs.push({
        mass,
        radius,
        position: [box.xMin + (a + 0.5) * w, box.yMin + (b + 0.5) * hgt],
        velocity: [speed * Math.cos(theta), speed * Math.sin(theta)],
      });
    }
  }
  return makeCollisionState(discs);
}
