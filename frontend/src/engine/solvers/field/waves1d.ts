/**
 * Numora — 1D wave equation on a string, explicit leapfrog FDTD.
 *
 * Solves `ρ ∂²u/∂t² = T ∂²u/∂x² − γρ ∂u/∂t`, written per node as
 * `∂²u/∂t² = c(x)² ∂²u/∂x² − γ ∂u/∂t`, so a spatially varying wave speed is just
 * a varying linear density at fixed tension. That is the physical picture behind
 * every "heavy rope tied to a light rope" demo, and it means one array — `speed`
 * — covers uniform strings, impedance steps and graded media without a second
 * code path.
 *
 * **Two buffers, rotated, not three.** `u^{n−1}` is dead the moment it has been
 * read, so `u^{n+1}` is written straight into its storage and the two references
 * swap. The consequence for callers: `state.u` points at a *different*
 * Float64Array after every step. Read it fresh each frame; a cached reference
 * silently becomes the previous time level.
 *
 * **CFL is enforced by sub-cycling, not by throwing.** A render loop hands over
 * whatever `dt` the frame took, and on a fine grid that is routinely past the
 * stability limit. Refusing would kill the scene and clamping would quietly slow
 * time down, so `step` splits the interval into as many stable substeps as it
 * needs and reports what it did in `diagnostics`. Only a genuinely unusable
 * request — non-finite `dt`, or a `dt` needing more than `maxSubsteps` — is
 * surfaced as a flag rather than absorbed.
 *
 * At `courant === 1` exactly the scheme reduces to
 * `u^{n+1}_i = u^n_{i+1} + u^n_{i−1} − u^{n−1}_i` and propagates a pulse with no
 * dispersion at all. That "magic time step" is what the traveling-pulse test
 * pins: any sign or index slip breaks exactness immediately.
 */

/** Left/right edge treatment. */
export type Wave1DBoundary =
  /** Clamped: `u = 0`. Reflects inverted, like a string pinned to a wall. */
  | 'fixed'
  /** Zero-gradient Neumann. Reflects upright, like a ring on a frictionless post. */
  | 'free'
  /** First-order Mur radiating condition — lets a pulse leave the domain. */
  | 'absorbing';

export interface Wave1DConfig {
  /** Node count, ≥ 3. */
  nx: number;
  xMin?: number;
  xMax?: number;
  /** Uniform wave speed in m/s. Per-node values go in `state.speed`. */
  speed?: number;
  /** String tension in N. Only affects the energy scale, never the motion. */
  tension?: number;
  /** Amplitude damping rate γ in 1/s. */
  damping?: number;
  left?: Wave1DBoundary;
  right?: Wave1DBoundary;
}

export interface Wave1DState {
  readonly nx: number;
  readonly xMin: number;
  readonly xMax: number;
  /** `(xMax − xMin) / (nx − 1)`. Node-centred, matching `field/grid.ts`. */
  readonly dx: number;
  /** Displacement at the current time level. Re-read after every step. */
  u: Float64Array;
  /** Displacement one step back. */
  uPrev: Float64Array;
  /** Per-node wave speed, m/s. */
  readonly speed: Float64Array;
  /** Non-zero entries are clamped to zero every step — interior walls. */
  readonly barrier: Uint8Array;
  readonly tension: number;
  readonly damping: number;
  left: Wave1DBoundary;
  right: Wave1DBoundary;
  /** Simulated time in seconds. */
  t: number;
}

/** What the last `step` actually did, for a HUD or a correctness gate. */
export interface Wave1DDiagnostics {
  /** Courant number `c_max · dtSub / dx` of the substeps just taken. */
  courant: number;
  /** How many substeps the requested `dt` was split into. */
  substeps: number;
  /** False when even `maxSubsteps` could not reach a stable step. */
  cflSatisfied: boolean;
}

/** World x of node `i`. */
export function wave1dX(state: Wave1DState, i: number): number {
  return state.xMin + i * state.dx;
}

export function makeWave1D(config: Wave1DConfig): Wave1DState {
  const { nx } = config;
  if (!Number.isInteger(nx) || nx < 3) {
    throw new Error(`makeWave1D: need at least 3 nodes, got ${nx}`);
  }
  const xMin = config.xMin ?? 0;
  const xMax = config.xMax ?? 1;
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || xMax <= xMin) {
    throw new Error(`makeWave1D: need xMin < xMax, got [${xMin}, ${xMax}]`);
  }
  const c = config.speed ?? 1;
  if (!Number.isFinite(c) || c <= 0) {
    throw new Error(`makeWave1D: speed must be positive and finite, got ${c}`);
  }
  const speed = new Float64Array(nx);
  speed.fill(c);
  return {
    nx,
    xMin,
    xMax,
    dx: (xMax - xMin) / (nx - 1),
    u: new Float64Array(nx),
    uPrev: new Float64Array(nx),
    speed,
    barrier: new Uint8Array(nx),
    tension: config.tension ?? 1,
    damping: config.damping ?? 0,
    left: config.left ?? 'fixed',
    right: config.right ?? 'fixed',
    t: 0,
  };
}

/** Highest wave speed anywhere on the string — the one CFL cares about. */
export function wave1dMaxSpeed(state: Wave1DState): number {
  let m = 0;
  for (let i = 0; i < state.nx; i++) if (state.speed[i] > m) m = state.speed[i];
  return m;
}

/** Courant number `c_max · dt / dx`. Stable when ≤ 1. */
export function wave1dCourant(state: Wave1DState, dt: number): number {
  return (wave1dMaxSpeed(state) * Math.abs(dt)) / state.dx;
}

/**
 * The hard stability limit, `dx / c_max` — the step at which `courant === 1`.
 *
 * This is the bound the solver sub-cycles against, and it is inclusive. `C = 1`
 * is the magic time step where propagation becomes exact, so splitting a step
 * that lands there would trade an exact answer for a dispersive one.
 */
export function wave1dCriticalDt(state: Wave1DState): number {
  const c = wave1dMaxSpeed(state);
  return c > 0 ? state.dx / c : Infinity;
}

/**
 * Advisory largest step, with margin: `safety · dx / c_max`.
 *
 * Callers picking their own `dt` should use this rather than `wave1dCriticalDt`.
 * At exactly `C = 1` the Nyquist mode sits on a defective eigenvalue and grows
 * linearly, which a smooth pulse never excites but a hard barrier edge does — so
 * the default backs off by a percent.
 */
export function wave1dMaxStableDt(state: Wave1DState, safety = 0.99): number {
  return safety * wave1dCriticalDt(state);
}

/**
 * Linear density `ρ = T / c²` at each node.
 *
 * The solver never needs this — it steps on `c²` directly — but the energy does,
 * and deriving it here keeps the two definitions from drifting apart.
 */
export function wave1dDensity(state: Wave1DState, i: number): number {
  const c = state.speed[i];
  return state.tension / (c * c);
}

// ---------------------------------------------------------------------------
// Initial conditions
// ---------------------------------------------------------------------------

/**
 * Release a shape from rest: `u = f(x)` at both time levels.
 *
 * Zero initial velocity, so the shape splits into two half-amplitude pulses
 * traveling opposite ways. That is the honest answer to "pluck the string", and
 * the reason a released Gaussian looks like it tears in half.
 */
export function wave1dSetShape(state: Wave1DState, f: (x: number) => number): void {
  for (let i = 0; i < state.nx; i++) {
    const v = f(wave1dX(state, i));
    state.u[i] = v;
    state.uPrev[i] = v;
  }
  applyBarriers(state);
}

/**
 * Launch a shape traveling in one direction with `uPrev = f(x ± c·dt)`.
 *
 * Encoding the motion in the *offset between time levels* is what makes it a
 * single traveling pulse rather than a standing pair. `direction = 1` is
 * rightward, so `u = f(x − ct)` and the previous level — being one step *earlier*
 * — is the same shape displaced to the left, i.e. `f(x + c·dt)`. The sign reads
 * backwards at a glance and is the easy thing to get wrong: flip it and the pulse
 * runs the other way while looking perfectly healthy.
 *
 * `dt` must be the step the solver will use, or the launch speed will not match
 * the propagation speed.
 */
export function wave1dSetTraveling(
  state: Wave1DState,
  f: (x: number) => number,
  dt: number,
  direction: 1 | -1 = 1,
): void {
  for (let i = 0; i < state.nx; i++) {
    const x = wave1dX(state, i);
    state.u[i] = f(x);
    state.uPrev[i] = f(x + direction * state.speed[i] * dt);
  }
  applyBarriers(state);
}

/**
 * Mode `n` of a fixed–fixed string: `A·sin(nπ(x − xMin)/L)`, released from rest.
 *
 * Oscillates at `f = n·c/(2L)` and keeps its shape exactly, which makes it the
 * cleanest available check on the time stepping.
 */
export function wave1dSetMode(state: Wave1DState, n: number, amplitude = 1): void {
  const L = state.xMax - state.xMin;
  wave1dSetShape(state, (x) => amplitude * Math.sin((n * Math.PI * (x - state.xMin)) / L));
}

/** Frequency of mode `n` on a fixed–fixed string of uniform speed: `n·c/(2L)`. */
export function wave1dModeFrequency(state: Wave1DState, n: number): number {
  return (n * state.speed[Math.floor(state.nx / 2)]) / (2 * (state.xMax - state.xMin));
}

/** A unit-height Gaussian bump — the standard pulse for propagation tests. */
export function gaussianPulse(centre: number, width: number, amplitude = 1): (x: number) => number {
  const inv = 1 / (2 * width * width);
  return (x) => amplitude * Math.exp(-((x - centre) * (x - centre)) * inv);
}

/**
 * Set an impedance step: `speed = cRight` for every node at or past `xSplit`.
 *
 * A pulse crossing into slower material reflects inverted with amplitude
 * `(c₂ − c₁)/(c₂ + c₁)` and transmits the rest, which is the same algebra that
 * makes a fixed end (`c₂ → 0`) invert and a free end (`c₂ → ∞`) not.
 */
export function wave1dSetMediumStep(state: Wave1DState, xSplit: number, cRight: number): void {
  if (!Number.isFinite(cRight) || cRight <= 0) {
    throw new Error(`wave1dSetMediumStep: speed must be positive, got ${cRight}`);
  }
  for (let i = 0; i < state.nx; i++) {
    if (wave1dX(state, i) >= xSplit) state.speed[i] = cRight;
  }
}

/** Clamp a run of nodes to zero permanently — a rigid wall inside the domain. */
export function wave1dSetBarrier(state: Wave1DState, xFrom: number, xTo: number): void {
  for (let i = 0; i < state.nx; i++) {
    const x = wave1dX(state, i);
    if (x >= xFrom && x <= xTo) state.barrier[i] = 1;
  }
  applyBarriers(state);
}

function applyBarriers(state: Wave1DState): void {
  const { barrier, u, uPrev, nx } = state;
  for (let i = 0; i < nx; i++) {
    if (barrier[i]) {
      u[i] = 0;
      uPrev[i] = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// Observables
// ---------------------------------------------------------------------------

/**
 * Total string energy, in the discretely-conserved form.
 *
 * Kinetic uses the staggered velocity `(u^n − u^{n−1})/dt`; potential pairs the
 * gradient at the two time levels rather than squaring one of them. That cross-time
 * product is not an approximation of convenience — it is the exact invariant of the
 * leapfrog update, so an undamped run holds it to rounding instead of drifting at
 * O(dt²). Squaring a single level would show a spurious oscillation at twice the
 * mode frequency and invite someone to "fix" a solver that was already correct.
 */
export function wave1dEnergy(state: Wave1DState, dt: number): number {
  const { nx, dx, u, uPrev, tension } = state;
  if (!Number.isFinite(dt) || dt === 0) return NaN;
  let kinetic = 0;
  for (let i = 0; i < nx; i++) {
    const v = (u[i] - uPrev[i]) / dt;
    kinetic += 0.5 * wave1dDensity(state, i) * v * v * dx;
  }
  let potential = 0;
  for (let i = 0; i < nx - 1; i++) {
    const gNew = (u[i + 1] - u[i]) / dx;
    const gOld = (uPrev[i + 1] - uPrev[i]) / dx;
    potential += 0.5 * tension * gNew * gOld * dx;
  }
  return kinetic + potential;
}

/** Largest `|u|` on the string. */
export function wave1dAmplitude(state: Wave1DState): number {
  let m = 0;
  for (let i = 0; i < state.nx; i++) {
    const a = Math.abs(state.u[i]);
    if (a > m) m = a;
  }
  return m;
}

/** Node index of the largest `|u|`, or −1 on an empty/flat-NaN string. */
export function wave1dPeakIndex(state: Wave1DState): number {
  let best = -1;
  let bestV = -Infinity;
  for (let i = 0; i < state.nx; i++) {
    const a = Math.abs(state.u[i]);
    if (a > bestV) {
      bestV = a;
      best = i;
    }
  }
  return best;
}

/** True when every displacement is finite — the guard before rendering. */
export function wave1dIsFinite(state: Wave1DState): boolean {
  for (let i = 0; i < state.nx; i++) {
    if (!Number.isFinite(state.u[i]) || !Number.isFinite(state.uPrev[i])) return false;
  }
  return true;
}

/** `[x, u]` pairs for a line renderer. The one allocation-per-frame in this module. */
export function wave1dPolyline(state: Wave1DState): [number, number][] {
  const out: [number, number][] = new Array(state.nx);
  for (let i = 0; i < state.nx; i++) out[i] = [wave1dX(state, i), state.u[i]];
  return out;
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export class Wave1DSolver {
  /** Cap on CFL sub-cycling per `step`, so one absurd `dt` cannot hang a frame. */
  readonly maxSubsteps: number;

  readonly diagnostics: Wave1DDiagnostics = { courant: 0, substeps: 0, cflSatisfied: true };

  constructor(maxSubsteps = 64) {
    this.maxSubsteps = Math.max(1, Math.floor(maxSubsteps));
  }

  /**
   * Advance by `dt`, sub-cycling as CFL requires. Mutates and returns `state`.
   *
   * `state.u` and `state.uPrev` are swapped an unpredictable number of times —
   * once per substep — so neither reference survives the call.
   */
  step(state: Wave1DState, dt: number): Wave1DState {
    if (!Number.isFinite(dt)) throw new Error(`Wave1D: dt must be finite, got ${dt}`);
    if (dt === 0) {
      this.diagnostics.substeps = 0;
      this.diagnostics.courant = 0;
      this.diagnostics.cflSatisfied = true;
      return state;
    }

    const dtMax = wave1dCriticalDt(state);
    // The `1e-9` slack keeps a deliberately-critical `dt` — the magic time step,
    // where `dt` and `dx/c` differ only in the last bits — from being split in two.
    let substeps = Math.ceil(Math.abs(dt) / dtMax - 1e-9);
    if (!Number.isFinite(substeps) || substeps < 1) substeps = 1;
    const cflSatisfied = substeps <= this.maxSubsteps;
    if (!cflSatisfied) substeps = this.maxSubsteps;

    const dtSub = dt / substeps;
    for (let s = 0; s < substeps; s++) this.advance(state, dtSub);

    this.diagnostics.substeps = substeps;
    this.diagnostics.courant = wave1dCourant(state, dtSub);
    this.diagnostics.cflSatisfied = cflSatisfied;
    return state;
  }

  /** `steps` uniform steps of `dt`. */
  integrate(state: Wave1DState, dt: number, steps: number): Wave1DState {
    for (let i = 0; i < steps; i++) this.step(state, dt);
    return state;
  }

  /** One raw leapfrog update at exactly `dt`, CFL unchecked. */
  private advance(state: Wave1DState, dt: number): void {
    const { nx, dx, speed, barrier, damping } = state;
    const u = state.u;
    const next = state.uPrev; // u^{n−1}'s storage becomes u^{n+1}'s
    const invDx2 = 1 / (dx * dx);

    // Damped leapfrog: A·u^{n+1} = 2u^n − B·u^{n−1} + dt²c²∇²u^n.
    const A = 1 + (damping * dt) / 2;
    const B = 1 - (damping * dt) / 2;
    const dt2 = dt * dt;

    // Mur needs the *old* edge values, which `next` is about to overwrite.
    const oldU0 = u[0];
    const oldU1 = u[1];
    const oldUn1 = u[nx - 1];
    const oldUn2 = u[nx - 2];

    for (let i = 1; i < nx - 1; i++) {
      if (barrier[i]) {
        next[i] = 0;
        continue;
      }
      const c = speed[i];
      const lap = (u[i + 1] - 2 * u[i] + u[i - 1]) * invDx2;
      next[i] = (2 * u[i] - B * next[i] + dt2 * c * c * lap) / A;
    }

    next[0] = this.edge(state.left, next[1], oldU0, oldU1, speed[0], dt, dx);
    next[nx - 1] = this.edge(state.right, next[nx - 2], oldUn1, oldUn2, speed[nx - 1], dt, dx);

    if (barrier[0]) next[0] = 0;
    if (barrier[nx - 1]) next[nx - 1] = 0;

    // Rotate. After this `state.u` is the new level and `state.uPrev` the old one.
    state.uPrev = u;
    state.u = next;
    state.t += dt;
  }

  /**
   * New value at an edge node.
   *
   * `newInner` is `u^{n+1}` one node in; `oldEdge`/`oldInner` are that node and
   * its neighbour at `u^n`. Mur's condition advects the edge from the interior at
   * the local wave speed, which absorbs a normally-incident pulse to a few parts
   * in a thousand — enough to stop a domain edge from reading as a physical wall.
   */
  private edge(
    kind: Wave1DBoundary,
    newInner: number,
    oldEdge: number,
    oldInner: number,
    c: number,
    dt: number,
    dx: number,
  ): number {
    switch (kind) {
      case 'free':
        return newInner;
      case 'absorbing': {
        const courant = (c * Math.abs(dt)) / dx;
        return oldInner + ((courant - 1) / (courant + 1)) * (newInner - oldEdge);
      }
      case 'fixed':
      default:
        return 0;
    }
  }
}
