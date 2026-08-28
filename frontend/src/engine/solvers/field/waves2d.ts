/**
 * Numora — 2D wave equation, explicit leapfrog FDTD over the shared grid.
 *
 * `∂²u/∂t² = c(x,y)²∇²u − γ ∂u/∂t` on the `GridParams` box from `./grid.ts`, with
 * a barrier mask for walls and slits and per-edge boundary conditions. This is the
 * solver behind ripple tanks, membrane modes and two-slit interference; the last
 * of those is the reason barriers are a first-class part of the state rather than
 * something a caller paints on afterwards.
 *
 * **Indexing is `grid.ts`'s and nothing else's.** `k = j*nx + i`, `i` across x,
 * `j` up y, `j` increasing with increasing y, no pre-flipping for the canvas. A
 * transposed 2D field is the single most convincing wrong picture in this
 * codebase — it ripples, it conserves energy, it looks like physics — so the
 * orientation tests assert node coordinates rather than eyeballed symmetry.
 *
 * **Two buffers, rotated.** As in `waves1d.ts`: `u^{n+1}` is written into
 * `u^{n−1}`'s storage and the references swap, so `state.u` is a different
 * `Float64Array` after every step. Re-read it; never cache it across a step.
 *
 * **CFL is `c·dt·√(1/dx² + 1/dy²) ≤ 1`,** not the 1D `c·dt/dx ≤ 1`. The extra
 * dimension tightens the bound by √2 on a square grid, which is exactly the
 * margin someone loses by porting the 1D condition across. `step` sub-cycles to
 * satisfy it and reports what it did.
 */

import {
  type GridParams,
  gridIndex,
  gridX,
  gridY,
  makeGridField,
  gridToHeatmapRows,
  gridExtent,
  makeGrid,
} from './grid';

export type { GridParams };
export { makeGrid, gridIndex, gridX, gridY };

/** Edge treatment, per side. Same meanings as the 1D case. */
export type Wave2DBoundary = 'fixed' | 'free' | 'absorbing';

export interface Wave2DBoundaries {
  left: Wave2DBoundary;
  right: Wave2DBoundary;
  bottom: Wave2DBoundary;
  top: Wave2DBoundary;
}

/**
 * A hard sinusoidal driver pinned to one node.
 *
 * Hard, not additive: the node's value is *assigned* each step, so the source is
 * perfectly stiff and radiates a clean `λ = c/f` wave. The cost is that it also
 * reflects anything coming back at it, which is physically what a rigidly driven
 * membrane point does.
 */
export interface Wave2DSource {
  i: number;
  j: number;
  amplitude: number;
  /** Hz. Wavelength is `c/frequency`. */
  frequency: number;
  /** Radians. */
  phase: number;
  /** Source is silent before this time, in seconds. */
  startTime: number;
}

export interface Wave2DConfig {
  grid: GridParams;
  /** Uniform wave speed in m/s; per-node values live in `state.speed`. */
  speed?: number;
  /** Surface tension analogue, N/m. Scales the energy only, never the motion. */
  tension?: number;
  /** Amplitude damping rate γ, 1/s. */
  damping?: number;
  boundaries?: Partial<Wave2DBoundaries>;
}

export interface Wave2DState {
  readonly grid: GridParams;
  /** Current level, row-major `j*nx + i`. Re-read after every step. */
  u: Float64Array;
  /** One step back. */
  uPrev: Float64Array;
  readonly speed: Float64Array;
  /** Non-zero entries are clamped to zero every step — walls and slit edges. */
  readonly barrier: Uint8Array;
  readonly tension: number;
  readonly damping: number;
  boundaries: Wave2DBoundaries;
  sources: Wave2DSource[];
  t: number;
}

export interface Wave2DDiagnostics {
  /** `c_max · dt · √(1/dx² + 1/dy²)` for the substeps just taken. Stable ≤ 1. */
  courant: number;
  substeps: number;
  cflSatisfied: boolean;
}

export function makeWave2D(config: Wave2DConfig): Wave2DState {
  const { grid } = config;
  if (grid.nx < 3 || grid.ny < 3) {
    throw new Error(`makeWave2D: need at least 3 nodes per axis, got ${grid.nx}×${grid.ny}`);
  }
  const c = config.speed ?? 1;
  if (!Number.isFinite(c) || c <= 0) {
    throw new Error(`makeWave2D: speed must be positive and finite, got ${c}`);
  }
  const speed = makeGridField(grid);
  speed.fill(c);
  const b = config.boundaries ?? {};
  return {
    grid,
    u: makeGridField(grid),
    uPrev: makeGridField(grid),
    speed,
    barrier: new Uint8Array(grid.nx * grid.ny),
    tension: config.tension ?? 1,
    damping: config.damping ?? 0,
    boundaries: {
      left: b.left ?? 'fixed',
      right: b.right ?? 'fixed',
      bottom: b.bottom ?? 'fixed',
      top: b.top ?? 'fixed',
    },
    sources: [],
    t: 0,
  };
}

/** Every edge to the same condition — the common case. */
export function wave2dSetAllBoundaries(state: Wave2DState, kind: Wave2DBoundary): void {
  state.boundaries = { left: kind, right: kind, bottom: kind, top: kind };
}

// ---------------------------------------------------------------------------
// CFL
// ---------------------------------------------------------------------------

export function wave2dMaxSpeed(state: Wave2DState): number {
  let m = 0;
  for (let k = 0; k < state.speed.length; k++) if (state.speed[k] > m) m = state.speed[k];
  return m;
}

/** `c_max · dt · √(1/dx² + 1/dy²)`. The 2D condition, stable when ≤ 1. */
export function wave2dCourant(state: Wave2DState, dt: number): number {
  const { dx, dy } = state.grid;
  return wave2dMaxSpeed(state) * Math.abs(dt) * Math.sqrt(1 / (dx * dx) + 1 / (dy * dy));
}

/** The step at which `courant === 1`. Inclusive; the solver sub-cycles past it. */
export function wave2dCriticalDt(state: Wave2DState): number {
  const { dx, dy } = state.grid;
  const c = wave2dMaxSpeed(state);
  return c > 0 ? 1 / (c * Math.sqrt(1 / (dx * dx) + 1 / (dy * dy))) : Infinity;
}

/**
 * Advisory step with margin.
 *
 * Unlike 1D there is no magic time step in 2D — `C = 1` is dispersive along the
 * axes no matter what — so there is no reason to sit on the limit and the default
 * margin is larger.
 */
export function wave2dMaxStableDt(state: Wave2DState, safety = 0.95): number {
  return safety * wave2dCriticalDt(state);
}

/** Surface density `ρ = T / c²` at node `k`. */
export function wave2dDensity(state: Wave2DState, k: number): number {
  const c = state.speed[k];
  return state.tension / (c * c);
}

// ---------------------------------------------------------------------------
// Initial conditions, barriers and sources
// ---------------------------------------------------------------------------

/** Release `f(x, y)` from rest — both time levels get the same shape. */
export function wave2dSetShape(state: Wave2DState, f: (x: number, y: number) => number): void {
  const { grid } = state;
  for (let j = 0; j < grid.ny; j++) {
    for (let i = 0; i < grid.nx; i++) {
      const k = gridIndex(grid, i, j);
      const v = f(gridX(grid, i), gridY(grid, j));
      state.u[k] = v;
      state.uPrev[k] = v;
    }
  }
  applyBarriers(state);
}

/**
 * Membrane mode `(m, n)` of a fixed-edge rectangle, released from rest.
 *
 * `A·sin(mπ(x−xMin)/Lx)·sin(nπ(y−yMin)/Ly)`, which oscillates at
 * `f = (c/2)√((m/Lx)² + (n/Ly)²)` and holds its shape exactly. With `m ≠ n` on a
 * non-square grid it is also the sharpest available transposition test.
 */
export function wave2dSetMode(state: Wave2DState, m: number, n: number, amplitude = 1): void {
  const { xMin, xMax, yMin, yMax } = state.grid;
  const Lx = xMax - xMin;
  const Ly = yMax - yMin;
  wave2dSetShape(
    state,
    (x, y) =>
      amplitude *
      Math.sin((m * Math.PI * (x - xMin)) / Lx) *
      Math.sin((n * Math.PI * (y - yMin)) / Ly),
  );
}

/** `f = (c/2)·√((m/Lx)² + (n/Ly)²)` for a fixed-edge rectangular membrane. */
export function wave2dModeFrequency(state: Wave2DState, m: number, n: number): number {
  const { grid } = state;
  const Lx = grid.xMax - grid.xMin;
  const Ly = grid.yMax - grid.yMin;
  const c = state.speed[gridIndex(grid, Math.floor(grid.nx / 2), Math.floor(grid.ny / 2))];
  return (c / 2) * Math.sqrt((m / Lx) ** 2 + (n / Ly) ** 2);
}

/** A radially symmetric Gaussian bump. */
export function gaussianBump2D(
  cx: number,
  cy: number,
  width: number,
  amplitude = 1,
): (x: number, y: number) => number {
  const inv = 1 / (2 * width * width);
  return (x, y) => amplitude * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) * inv);
}

/** Clamp every node inside a world-space rectangle. */
export function wave2dAddBarrierRect(
  state: Wave2DState,
  xFrom: number,
  xTo: number,
  yFrom: number,
  yTo: number,
): void {
  const { grid } = state;
  for (let j = 0; j < grid.ny; j++) {
    const y = gridY(grid, j);
    if (y < yFrom || y > yTo) continue;
    for (let i = 0; i < grid.nx; i++) {
      const x = gridX(grid, i);
      if (x >= xFrom && x <= xTo) state.barrier[gridIndex(grid, i, j)] = 1;
    }
  }
  applyBarriers(state);
}

/**
 * A vertical wall at `x = xWall` pierced by `count` horizontal slits.
 *
 * Slits are centred on `yCentre` and spaced `separation` apart, so `count = 2`
 * with `separation = d` puts them at `yCentre ± d/2` — the geometry the far-field
 * `d·sinθ = mλ` prediction assumes. The wall is `thickness` wide in world units;
 * one node is enough to reflect, but a thicker wall stops the numerical leakage
 * that a single-node wall lets through at grazing incidence.
 */
export function wave2dAddSlitWall(
  state: Wave2DState,
  xWall: number,
  options: {
    count?: number;
    slitWidth: number;
    separation?: number;
    yCentre?: number;
    thickness?: number;
  },
): void {
  const { grid } = state;
  const count = options.count ?? 1;
  const separation = options.separation ?? 0;
  const yCentre = options.yCentre ?? (grid.yMin + grid.yMax) / 2;
  const thickness = options.thickness ?? 2 * grid.dx;
  const halfW = options.slitWidth / 2;

  // Slit centres, symmetric about yCentre.
  const centres: number[] = [];
  for (let s = 0; s < count; s++) centres.push(yCentre + (s - (count - 1) / 2) * separation);

  for (let j = 0; j < grid.ny; j++) {
    const y = gridY(grid, j);
    let open = false;
    for (const cy of centres) {
      if (Math.abs(y - cy) <= halfW) {
        open = true;
        break;
      }
    }
    if (open) continue;
    for (let i = 0; i < grid.nx; i++) {
      const x = gridX(grid, i);
      if (Math.abs(x - xWall) <= thickness / 2) state.barrier[gridIndex(grid, i, j)] = 1;
    }
  }
  applyBarriers(state);
}

function applyBarriers(state: Wave2DState): void {
  const { barrier, u, uPrev } = state;
  for (let k = 0; k < barrier.length; k++) {
    if (barrier[k]) {
      u[k] = 0;
      uPrev[k] = 0;
    }
  }
}

/** A point driver at the nearest node to `(x, y)`. */
export function wave2dAddSource(
  state: Wave2DState,
  i: number,
  j: number,
  amplitude: number,
  frequency: number,
  phase = 0,
  startTime = 0,
): Wave2DSource {
  const src: Wave2DSource = { i, j, amplitude, frequency, phase, startTime };
  state.sources.push(src);
  return src;
}

/**
 * A full column of in-phase drivers at `x` — a plane-wave launcher.
 *
 * One source per row rather than a special "line source" case, so the stepping
 * loop has exactly one kind of source to apply.
 */
export function wave2dAddPlaneSource(
  state: Wave2DState,
  i: number,
  amplitude: number,
  frequency: number,
  phase = 0,
): void {
  for (let j = 0; j < state.grid.ny; j++) {
    wave2dAddSource(state, i, j, amplitude, frequency, phase);
  }
}

// ---------------------------------------------------------------------------
// Observables
// ---------------------------------------------------------------------------

/**
 * Membrane energy, in the leapfrog-conserved form.
 *
 * Same construction as `wave1dEnergy`: kinetic from the staggered velocity and
 * weighted by `ρ = T/c²`, potential from the *product* of the two time levels'
 * gradients. Exactly invariant for the undamped update, including where `c` varies.
 */
export function wave2dEnergy(state: Wave2DState, dt: number): number {
  if (!Number.isFinite(dt) || dt === 0) return NaN;
  const { grid, u, uPrev, tension } = state;
  const { nx, ny, dx, dy } = grid;
  const cellArea = dx * dy;
  let kinetic = 0;
  for (let k = 0; k < u.length; k++) {
    const v = (u[k] - uPrev[k]) / dt;
    kinetic += 0.5 * wave2dDensity(state, k) * v * v * cellArea;
  }
  let potential = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const k = j * nx + i;
      potential += 0.5 * tension * ((u[k + 1] - u[k]) / dx) * ((uPrev[k + 1] - uPrev[k]) / dx) * cellArea;
    }
  }
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      potential += 0.5 * tension * ((u[k + nx] - u[k]) / dy) * ((uPrev[k + nx] - uPrev[k]) / dy) * cellArea;
    }
  }
  return kinetic + potential;
}

/** Largest `|u|` anywhere. */
export function wave2dAmplitude(state: Wave2DState): number {
  let m = 0;
  for (let k = 0; k < state.u.length; k++) {
    const a = Math.abs(state.u[k]);
    if (a > m) m = a;
  }
  return m;
}

/** `[i, j]` of the largest `|u|`. */
export function wave2dPeak(state: Wave2DState): [number, number] {
  let best = 0;
  let bestV = -Infinity;
  for (let k = 0; k < state.u.length; k++) {
    const a = Math.abs(state.u[k]);
    if (a > bestV) {
      bestV = a;
      best = k;
    }
  }
  return [best % state.grid.nx, Math.floor(best / state.grid.nx)];
}

export function wave2dIsFinite(state: Wave2DState): boolean {
  for (let k = 0; k < state.u.length; k++) if (!Number.isFinite(state.u[k])) return false;
  return true;
}

export function wave2dExtent(state: Wave2DState): { min: number; max: number } {
  return gridExtent(state.u);
}

/** The current level as `Shape.heatmap.grid`'s `number[][]`, via `grid.ts`. */
export function wave2dHeatmap(state: Wave2DState): number[][] {
  return gridToHeatmapRows(state.grid, state.u);
}

/**
 * Time-averaged intensity accumulator, for the fringe pattern behind a slit wall.
 *
 * A snapshot of `u` is a wave, not a pattern — the interference fringes only
 * appear in `⟨u²⟩` over at least one period. Callers integrate with `accumulate`
 * and read `mean()`; keeping the sum out of `Wave2DState` means an interference
 * scene and a ripple-tank scene share one solver without one paying for the other.
 */
export class Wave2DIntensity {
  readonly sum: Float64Array;
  private samples = 0;

  constructor(grid: GridParams) {
    this.sum = makeGridField(grid);
  }

  accumulate(state: Wave2DState): void {
    const u = state.u;
    for (let k = 0; k < u.length; k++) this.sum[k] += u[k] * u[k];
    this.samples++;
  }

  /** `⟨u²⟩`, or an all-zero field before the first sample. */
  mean(): Float64Array {
    const out = new Float64Array(this.sum.length);
    if (this.samples === 0) return out;
    const inv = 1 / this.samples;
    for (let k = 0; k < this.sum.length; k++) out[k] = this.sum[k] * inv;
    return out;
  }

  get sampleCount(): number {
    return this.samples;
  }

  reset(): void {
    this.sum.fill(0);
    this.samples = 0;
  }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export class Wave2DSolver {
  readonly maxSubsteps: number;
  readonly diagnostics: Wave2DDiagnostics = { courant: 0, substeps: 0, cflSatisfied: true };

  constructor(maxSubsteps = 64) {
    this.maxSubsteps = Math.max(1, Math.floor(maxSubsteps));
  }

  /** Advance by `dt`, sub-cycling as CFL requires. Mutates and returns `state`. */
  step(state: Wave2DState, dt: number): Wave2DState {
    if (!Number.isFinite(dt)) throw new Error(`Wave2D: dt must be finite, got ${dt}`);
    if (dt === 0) {
      this.diagnostics.substeps = 0;
      this.diagnostics.courant = 0;
      this.diagnostics.cflSatisfied = true;
      return state;
    }

    const dtMax = wave2dCriticalDt(state);
    let substeps = Math.ceil(Math.abs(dt) / dtMax - 1e-9);
    if (!Number.isFinite(substeps) || substeps < 1) substeps = 1;
    const cflSatisfied = substeps <= this.maxSubsteps;
    if (!cflSatisfied) substeps = this.maxSubsteps;

    const dtSub = dt / substeps;
    for (let s = 0; s < substeps; s++) this.advance(state, dtSub);

    this.diagnostics.substeps = substeps;
    this.diagnostics.courant = wave2dCourant(state, dtSub);
    this.diagnostics.cflSatisfied = cflSatisfied;
    return state;
  }

  integrate(state: Wave2DState, dt: number, steps: number): Wave2DState {
    for (let i = 0; i < steps; i++) this.step(state, dt);
    return state;
  }

  private advance(state: Wave2DState, dt: number): void {
    const { grid, speed, barrier, damping } = state;
    const { nx, ny, dx, dy } = grid;
    const u = state.u;
    const next = state.uPrev;
    const invDx2 = 1 / (dx * dx);
    const invDy2 = 1 / (dy * dy);
    const A = 1 + (damping * dt) / 2;
    const B = 1 - (damping * dt) / 2;
    const dt2 = dt * dt;

    // Interior.
    for (let j = 1; j < ny - 1; j++) {
      const row = j * nx;
      for (let i = 1; i < nx - 1; i++) {
        const k = row + i;
        if (barrier[k]) {
          next[k] = 0;
          continue;
        }
        const c = speed[k];
        const lap =
          (u[k + 1] - 2 * u[k] + u[k - 1]) * invDx2 + (u[k + nx] - 2 * u[k] + u[k - nx]) * invDy2;
        next[k] = (2 * u[k] - B * next[k] + dt2 * c * c * lap) / A;
      }
    }

    this.applyEdges(state, u, next, dt);

    for (let k = 0; k < barrier.length; k++) if (barrier[k]) next[k] = 0;

    state.uPrev = u;
    state.u = next;
    state.t += dt;

    this.applySources(state);
  }

  /**
   * Edge nodes, after the interior is known.
   *
   * x-edges first for every row, then y-edges for every column — so the four
   * corners are written twice and keep the y result. First-order Mur has no corner
   * form at all (the outgoing direction is ambiguous there), and one corner node
   * per side is not worth a special case; a scene that needs a clean corner needs a
   * larger domain, not better corner algebra.
   */
  private applyEdges(state: Wave2DState, u: Float64Array, next: Float64Array, dt: number): void {
    const { grid, speed, boundaries } = state;
    const { nx, ny, dx, dy } = grid;

    for (let j = 0; j < ny; j++) {
      const row = j * nx;
      next[row] = edgeValue(
        boundaries.left,
        next[row + 1],
        u[row],
        u[row + 1],
        speed[row],
        dt,
        dx,
      );
      const r = row + nx - 1;
      next[r] = edgeValue(boundaries.right, next[r - 1], u[r], u[r - 1], speed[r], dt, dx);
    }

    for (let i = 0; i < nx; i++) {
      next[i] = edgeValue(boundaries.bottom, next[i + nx], u[i], u[i + nx], speed[i], dt, dy);
      const t = (ny - 1) * nx + i;
      next[t] = edgeValue(boundaries.top, next[t - nx], u[t], u[t - nx], speed[t], dt, dy);
    }
  }

  /**
   * Hard sources, applied after the rotation so they write the new level.
   *
   * `state.t` has already advanced, so the driven value is the source's amplitude
   * at the time the field now represents — off by one substep otherwise, which
   * shows up as a small systematic phase error in an interference pattern.
   */
  private applySources(state: Wave2DState): void {
    if (state.sources.length === 0) return;
    const { grid, u, t } = state;
    for (const s of state.sources) {
      if (t < s.startTime) continue;
      const k = gridIndex(grid, s.i, s.j);
      if (state.barrier[k]) continue;
      u[k] = s.amplitude * Math.sin(2 * Math.PI * s.frequency * (t - s.startTime) + s.phase);
    }
  }
}

function edgeValue(
  kind: Wave2DBoundary,
  newInner: number,
  oldEdge: number,
  oldInner: number,
  c: number,
  dt: number,
  h: number,
): number {
  switch (kind) {
    case 'free':
      return newInner;
    case 'absorbing': {
      const courant = (c * Math.abs(dt)) / h;
      return oldInner + ((courant - 1) / (courant + 1)) * (newInner - oldEdge);
    }
    case 'fixed':
    default:
      return 0;
  }
}
