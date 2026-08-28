/**
 * Numora — 2D heat/diffusion equation on the shared grid.
 *
 * Solves the conservative form `∂T/∂t = ∇·(D∇T) + S`, so a spatially varying
 * diffusivity is handled correctly rather than as `D∇²T` with `D` pulled out
 * front. The difference only shows up at a material interface — and there it is
 * the whole answer, because the non-conservative form leaks heat across the joint
 * and the conservative one does not.
 *
 * **Two schemes, deliberately both.**
 *
 * `explicit` (FTCS) is one pass, allocation-free, and stable only while
 * `dt · max_k Σ(face conductances at k) ≤ 1`, which for uniform `D` and a
 * rectangular grid is the textbook `dt ≤ 1/(2D(1/dx² + 1/dy²))`. Refining the
 * grid by 2 cuts the allowed step by 4, which is why it stops being usable
 * exactly when a scene starts looking good.
 *
 * `crank-nicolson` is second-order and unconditionally stable, implemented as
 * Peaceman–Rachford ADI: implicit in x for half a step, implicit in y for the
 * other half. Each half is a set of independent tridiagonal systems — `O(n)` per
 * row, not `O(n³)` on the full `nx·ny` matrix, which is the only reason an
 * implicit scheme is affordable per frame at all.
 *
 * **Boundaries are node-centred.** `dirichlet` pins the outer ring of nodes to a
 * value; `neumann` updates them with the outward face conductance set to zero, so
 * no flux crosses. Both fall out of one uniform rule: every node gets an equation,
 * and a pinned node's equation is `T = value`. Interior pinned nodes — a heater or
 * a heat sink inside the domain — are then the same mechanism, not a special case.
 *
 * Indexing is `grid.ts`'s throughout: `k = j*nx + i`, `i` across x, `j` up y.
 */

import {
  type GridParams,
  gridIndex,
  gridX,
  gridY,
  makeGridField,
  gridToHeatmapRows,
  gridExtent,
  gridIsFinite,
  makeGrid,
} from './grid';

export type { GridParams };
export { makeGrid, gridIndex, gridX, gridY };

export type DiffusionBoundary =
  /** Outer ring pinned to `value`. */
  | { kind: 'dirichlet'; value: number }
  /** Insulated: zero flux across the outer face. */
  | { kind: 'neumann' };

export type DiffusionScheme = 'explicit' | 'crank-nicolson';

export interface DiffusionBoundaries {
  left: DiffusionBoundary;
  right: DiffusionBoundary;
  bottom: DiffusionBoundary;
  top: DiffusionBoundary;
}

export interface Diffusion2DConfig {
  grid: GridParams;
  /** Uniform diffusivity in m²/s. Per-node values live in `state.diffusivity`. */
  diffusivity?: number;
  scheme?: DiffusionScheme;
  boundaries?: Partial<DiffusionBoundaries>;
  /** Initial uniform temperature, K. */
  initial?: number;
}

export interface Diffusion2DState {
  readonly grid: GridParams;
  /** Temperature field, K. Swapped by `step` — re-read, never cache. */
  T: Float64Array;
  /** Per-node diffusivity, m²/s. */
  readonly diffusivity: Float64Array;
  /** Volumetric heating in K/s, or `null` for none. */
  source: Float64Array | null;
  /** Non-zero entries are held at `fixedValue` — heaters, sinks, Dirichlet nodes. */
  readonly fixedMask: Uint8Array;
  readonly fixedValue: Float64Array;
  boundaries: DiffusionBoundaries;
  scheme: DiffusionScheme;
  t: number;
}

export interface DiffusionDiagnostics {
  /** `dt · max_k Σ(face conductances)`. The explicit scheme needs this ≤ 1. */
  stabilityNumber: number;
  substeps: number;
  /** Always true for `crank-nicolson`; false when explicit sub-cycling ran out. */
  stable: boolean;
  scheme: DiffusionScheme;
}

export function makeDiffusion2D(config: Diffusion2DConfig): Diffusion2DState {
  const { grid } = config;
  if (grid.nx < 3 || grid.ny < 3) {
    throw new Error(`makeDiffusion2D: need at least 3 nodes per axis, got ${grid.nx}×${grid.ny}`);
  }
  const D = config.diffusivity ?? 1;
  if (!Number.isFinite(D) || D <= 0) {
    throw new Error(`makeDiffusion2D: diffusivity must be positive and finite, got ${D}`);
  }
  const diffusivity = makeGridField(grid);
  diffusivity.fill(D);
  const T = makeGridField(grid);
  if (config.initial) T.fill(config.initial);
  const b = config.boundaries ?? {};
  const state: Diffusion2DState = {
    grid,
    T,
    diffusivity,
    source: null,
    fixedMask: new Uint8Array(grid.nx * grid.ny),
    fixedValue: makeGridField(grid),
    boundaries: {
      left: b.left ?? { kind: 'neumann' },
      right: b.right ?? { kind: 'neumann' },
      bottom: b.bottom ?? { kind: 'neumann' },
      top: b.top ?? { kind: 'neumann' },
    },
    scheme: config.scheme ?? 'crank-nicolson',
    t: 0,
  };
  syncBoundaryPins(state);
  return state;
}

/**
 * Rewrite the `fixedMask`/`fixedValue` entries that the boundary conditions own.
 *
 * Called on construction and after any boundary change. Boundary pins and
 * user-set interior pins share one mask, so this has to clear the outer ring
 * before re-pinning it — otherwise switching an edge from `dirichlet` to
 * `neumann` would leave the old pins in place and the edge would stay hot for no
 * visible reason.
 */
export function syncBoundaryPins(state: Diffusion2DState): void {
  const { grid, boundaries, fixedMask, fixedValue, T } = state;
  const { nx, ny } = grid;

  // Clear the ring first; interior pins are untouched.
  for (let i = 0; i < nx; i++) {
    fixedMask[i] = 0;
    fixedMask[(ny - 1) * nx + i] = 0;
  }
  for (let j = 0; j < ny; j++) {
    fixedMask[j * nx] = 0;
    fixedMask[j * nx + nx - 1] = 0;
  }

  const pin = (k: number, v: number): void => {
    fixedMask[k] = 1;
    fixedValue[k] = v;
    T[k] = v;
  };

  if (boundaries.bottom.kind === 'dirichlet') {
    for (let i = 0; i < nx; i++) pin(i, boundaries.bottom.value);
  }
  if (boundaries.top.kind === 'dirichlet') {
    for (let i = 0; i < nx; i++) pin((ny - 1) * nx + i, boundaries.top.value);
  }
  // Left/right last, so a corner takes the vertical edge's value when the two
  // disagree. Arbitrary but fixed: a corner belongs to two edges and something
  // has to win, and a silently *varying* winner is the version that produces
  // irreproducible pictures.
  if (boundaries.left.kind === 'dirichlet') {
    for (let j = 0; j < ny; j++) pin(j * nx, boundaries.left.value);
  }
  if (boundaries.right.kind === 'dirichlet') {
    for (let j = 0; j < ny; j++) pin(j * nx + nx - 1, boundaries.right.value);
  }
}

export function diffusionSetBoundaries(
  state: Diffusion2DState,
  boundaries: Partial<DiffusionBoundaries>,
): void {
  state.boundaries = { ...state.boundaries, ...boundaries };
  syncBoundaryPins(state);
}

/** Set the initial field from a function of world position. */
export function diffusionSetField(
  state: Diffusion2DState,
  f: (x: number, y: number) => number,
): void {
  const { grid } = state;
  for (let j = 0; j < grid.ny; j++) {
    for (let i = 0; i < grid.nx; i++) {
      state.T[gridIndex(grid, i, j)] = f(gridX(grid, i), gridY(grid, j));
    }
  }
  applyPins(state);
}

/** Pin every node in a world-space rectangle to `value` — a heater or a sink. */
export function diffusionPinRect(
  state: Diffusion2DState,
  xFrom: number,
  xTo: number,
  yFrom: number,
  yTo: number,
  value: number,
): void {
  const { grid } = state;
  for (let j = 0; j < grid.ny; j++) {
    const y = gridY(grid, j);
    if (y < yFrom || y > yTo) continue;
    for (let i = 0; i < grid.nx; i++) {
      const x = gridX(grid, i);
      if (x < xFrom || x > xTo) continue;
      const k = gridIndex(grid, i, j);
      state.fixedMask[k] = 1;
      state.fixedValue[k] = value;
      state.T[k] = value;
    }
  }
}

/** Give the right half of the domain a different diffusivity. */
export function diffusionSetMaterialStep(
  state: Diffusion2DState,
  xSplit: number,
  dRight: number,
): void {
  if (!Number.isFinite(dRight) || dRight <= 0) {
    throw new Error(`diffusionSetMaterialStep: diffusivity must be positive, got ${dRight}`);
  }
  const { grid } = state;
  for (let j = 0; j < grid.ny; j++) {
    for (let i = 0; i < grid.nx; i++) {
      if (gridX(grid, i) >= xSplit) state.diffusivity[gridIndex(grid, i, j)] = dRight;
    }
  }
}

/** Allocate and fill a volumetric heating field, K/s. */
export function diffusionSetSource(
  state: Diffusion2DState,
  f: (x: number, y: number) => number,
): void {
  const { grid } = state;
  const s = makeGridField(grid);
  for (let j = 0; j < grid.ny; j++) {
    for (let i = 0; i < grid.nx; i++) {
      s[gridIndex(grid, i, j)] = f(gridX(grid, i), gridY(grid, j));
    }
  }
  state.source = s;
}

function applyPins(state: Diffusion2DState): void {
  const { fixedMask, fixedValue, T } = state;
  for (let k = 0; k < fixedMask.length; k++) if (fixedMask[k]) T[k] = fixedValue[k];
}

// ---------------------------------------------------------------------------
// Stability and observables
// ---------------------------------------------------------------------------

/**
 * The explicit scheme's largest stable step.
 *
 * Computed as `1 / max_k Σ(face conductances at k)` rather than from the uniform
 * formula, so it stays correct when `D` varies or an edge is insulated. For
 * uniform `D` on a rectangular grid it reduces exactly to
 * `1 / (2D(1/dx² + 1/dy²))`, which the tests check.
 */
export function diffusionCriticalDt(state: Diffusion2DState): number {
  const { grid, diffusivity, fixedMask } = state;
  const { nx, ny, dx, dy } = grid;
  const invDx2 = 1 / (dx * dx);
  const invDy2 = 1 / (dy * dy);
  let worst = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      if (fixedMask[k]) continue; // pinned nodes never move, so they never destabilise
      let sum = 0;
      if (i > 0) sum += 0.5 * (diffusivity[k] + diffusivity[k - 1]) * invDx2;
      if (i < nx - 1) sum += 0.5 * (diffusivity[k] + diffusivity[k + 1]) * invDx2;
      if (j > 0) sum += 0.5 * (diffusivity[k] + diffusivity[k - nx]) * invDy2;
      if (j < ny - 1) sum += 0.5 * (diffusivity[k] + diffusivity[k + nx]) * invDy2;
      if (sum > worst) worst = sum;
    }
  }
  return worst > 0 ? 1 / worst : Infinity;
}

/** `dt / criticalDt`. The explicit scheme needs this ≤ 1; CN ignores it. */
export function diffusionStabilityNumber(state: Diffusion2DState, dt: number): number {
  return Math.abs(dt) / diffusionCriticalDt(state);
}

/** Advisory explicit step, with margin. */
export function diffusionMaxStableDt(state: Diffusion2DState, safety = 0.9): number {
  return safety * diffusionCriticalDt(state);
}

/**
 * `∫T dA` over the domain, up to the volumetric heat capacity.
 *
 * Conserved exactly under all-Neumann boundaries with no source and no pins,
 * which is the sharpest available check that the discretisation is conservative:
 * the non-conservative `D∇²T` form fails it as soon as `D` varies.
 */
export function diffusionHeatContent(state: Diffusion2DState): number {
  const { grid, T } = state;
  const cellArea = grid.dx * grid.dy;
  let sum = 0;
  for (let k = 0; k < T.length; k++) sum += T[k];
  return sum * cellArea;
}

/** Analytic decay rate of Dirichlet mode `(m, n)`: `D·π²((m/Lx)² + (n/Ly)²)`. */
export function diffusionModeDecayRate(state: Diffusion2DState, m: number, n: number): number {
  const { grid } = state;
  const Lx = grid.xMax - grid.xMin;
  const Ly = grid.yMax - grid.yMin;
  const D = state.diffusivity[gridIndex(grid, Math.floor(grid.nx / 2), Math.floor(grid.ny / 2))];
  return D * Math.PI * Math.PI * ((m / Lx) ** 2 + (n / Ly) ** 2);
}

export function diffusionExtent(state: Diffusion2DState): { min: number; max: number } {
  return gridExtent(state.T);
}

export function diffusionIsFinite(state: Diffusion2DState): boolean {
  return gridIsFinite(state.T);
}

/** The field as `Shape.heatmap.grid`'s `number[][]`, via `grid.ts`. */
export function diffusionHeatmap(state: Diffusion2DState): number[][] {
  return gridToHeatmapRows(state.grid, state.T);
}

/**
 * Thomas algorithm on preallocated `Float64Array`s, solution written to `out`.
 *
 * `symbolic/linalg.ts` already has `solveTridiagonal`, and this is not a
 * disagreement with it — the tests assert the two agree to rounding on random
 * diagonally-dominant systems. It exists because that one takes and returns
 * `number[]`, which would mean four array allocations per grid line per half step
 * (hundreds of thousands per second on a modest grid), and because `field/`
 * reaching sideways into `symbolic/` for a fifteen-line recurrence buys nothing.
 *
 * No pivoting, because the ADI matrices are diagonally dominant by construction
 * (`1 + h(fL + fR)` against off-diagonals summing to `h(fL + fR)`). That is a
 * property of *these* systems, not of tridiagonal systems in general — this is not
 * a general-purpose solver.
 *
 * `cp` is scratch of length ≥ `n`; its contents afterwards are meaningless.
 */
export function tridiagonalSolveInPlace(
  sub: Float64Array,
  diag: Float64Array,
  sup: Float64Array,
  rhs: Float64Array,
  cp: Float64Array,
  out: Float64Array,
  n: number,
): void {
  let denom = diag[0];
  cp[0] = sup[0] / denom;
  out[0] = rhs[0] / denom;
  for (let i = 1; i < n; i++) {
    denom = diag[i] - sub[i] * cp[i - 1];
    cp[i] = sup[i] / denom;
    out[i] = (rhs[i] - sub[i] * out[i - 1]) / denom;
  }
  for (let i = n - 2; i >= 0; i--) out[i] -= cp[i] * out[i + 1];
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

export class Diffusion2DSolver {
  readonly maxSubsteps: number;
  readonly diagnostics: DiffusionDiagnostics = {
    stabilityNumber: 0,
    substeps: 0,
    stable: true,
    scheme: 'crank-nicolson',
  };

  /** Scratch, sized on first use and reused. Never handed out. */
  // Annotated rather than inferred: `new Float64Array(0)` narrows to
  // `Float64Array<ArrayBuffer>`, and the buffers swapped in from `state.T` are
  // `Float64Array<ArrayBufferLike>`. Without this the ping-pong swap at the end
  // of every step fails to typecheck even though it is the whole point of the
  // field.
  private next: Float64Array = new Float64Array(0);
  private half = new Float64Array(0);
  private snapshot = new Float64Array(0);
  private sub = new Float64Array(0);
  private diag = new Float64Array(0);
  private sup = new Float64Array(0);
  private rhs = new Float64Array(0);
  private cp = new Float64Array(0);
  private sol = new Float64Array(0);

  constructor(maxSubsteps = 512) {
    this.maxSubsteps = Math.max(1, Math.floor(maxSubsteps));
  }

  private ensureScratch(state: Diffusion2DState): void {
    const n = state.T.length;
    const line = Math.max(state.grid.nx, state.grid.ny);
    if (this.next.length !== n) {
      this.next = new Float64Array(n);
      this.half = new Float64Array(n);
      this.snapshot = new Float64Array(n);
    }
    if (this.sub.length < line) {
      this.sub = new Float64Array(line);
      this.diag = new Float64Array(line);
      this.sup = new Float64Array(line);
      this.rhs = new Float64Array(line);
      this.cp = new Float64Array(line);
      this.sol = new Float64Array(line);
    }
  }

  /**
   * Advance by `dt`. Mutates and returns `state`; `state.T` is swapped.
   *
   * The explicit scheme sub-cycles to stay stable, the same way the wave solvers
   * do — a render loop's `dt` has nothing to do with a grid's diffusion limit, and
   * on a refined grid the gap is enormous (halving `dx` quarters the allowed step).
   * Crank–Nicolson never sub-cycles because it never has to.
   */
  step(state: Diffusion2DState, dt: number): Diffusion2DState {
    if (!Number.isFinite(dt)) throw new Error(`Diffusion2D: dt must be finite, got ${dt}`);
    this.diagnostics.scheme = state.scheme;
    if (dt === 0) {
      this.diagnostics.substeps = 0;
      this.diagnostics.stabilityNumber = 0;
      this.diagnostics.stable = true;
      return state;
    }
    this.ensureScratch(state);

    let substeps = 1;
    let stable = true;
    if (state.scheme === 'explicit') {
      const dtMax = diffusionMaxStableDt(state);
      substeps = Math.ceil(Math.abs(dt) / dtMax);
      if (!Number.isFinite(substeps) || substeps < 1) substeps = 1;
      stable = substeps <= this.maxSubsteps;
      if (!stable) substeps = this.maxSubsteps;
    }

    const dtSub = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      if (state.scheme === 'explicit') this.explicitStep(state, dtSub);
      else this.adiStep(state, dtSub);
      state.t += dtSub;
    }

    this.diagnostics.substeps = substeps;
    this.diagnostics.stabilityNumber = diffusionStabilityNumber(state, dtSub);
    this.diagnostics.stable = stable;
    return state;
  }

  integrate(state: Diffusion2DState, dt: number, steps: number): Diffusion2DState {
    for (let i = 0; i < steps; i++) this.step(state, dt);
    return state;
  }

  /**
   * Step with Crank–Nicolson until the field stops moving.
   *
   * Returns the iteration count and the final maximum per-step change, so a
   * caller can tell "converged" from "hit the cap" — a steady-state routine that
   * only returns the field lets a half-relaxed picture pass as the answer.
   */
  relaxToSteadyState(
    state: Diffusion2DState,
    options: { dt?: number; tolerance?: number; maxIterations?: number } = {},
  ): { iterations: number; residual: number; converged: boolean } {
    this.ensureScratch(state);
    const critical = diffusionCriticalDt(state);
    // An entirely pinned domain has no stability limit at all, so the default
    // would come out Infinity and `step` would reject it. Any finite step reaches
    // the same answer in one iteration there.
    const dt = options.dt ?? (Number.isFinite(critical) ? 50 * critical : 1);
    const tolerance = options.tolerance ?? 1e-10;
    const maxIterations = options.maxIterations ?? 20000;
    const scheme = state.scheme;
    state.scheme = 'crank-nicolson';

    let residual = Infinity;
    let iterations = 0;
    while (iterations < maxIterations) {
      this.snapshot.set(state.T);
      const snapshot = this.snapshot;
      this.step(state, dt);
      iterations++;
      let worst = 0;
      for (let k = 0; k < snapshot.length; k++) {
        const d = Math.abs(state.T[k] - snapshot[k]);
        if (d > worst) worst = d;
      }
      residual = worst;
      if (worst < tolerance) break;
    }
    state.scheme = scheme;
    return { iterations, residual, converged: residual < tolerance };
  }

  // -------------------------------------------------------------------------
  // Explicit FTCS
  // -------------------------------------------------------------------------

  private explicitStep(state: Diffusion2DState, dt: number): void {
    const { grid, T, diffusivity, fixedMask, fixedValue, source } = state;
    const { nx, ny, dx, dy } = grid;
    const out = this.next;
    const invDx2 = 1 / (dx * dx);
    const invDy2 = 1 / (dy * dy);

    for (let j = 0; j < ny; j++) {
      const row = j * nx;
      for (let i = 0; i < nx; i++) {
        const k = row + i;
        if (fixedMask[k]) {
          out[k] = fixedValue[k];
          continue;
        }
        const Tk = T[k];
        let flux = 0;
        if (i > 0) flux += 0.5 * (diffusivity[k] + diffusivity[k - 1]) * invDx2 * (T[k - 1] - Tk);
        if (i < nx - 1) flux += 0.5 * (diffusivity[k] + diffusivity[k + 1]) * invDx2 * (T[k + 1] - Tk);
        if (j > 0) flux += 0.5 * (diffusivity[k] + diffusivity[k - nx]) * invDy2 * (T[k - nx] - Tk);
        if (j < ny - 1) flux += 0.5 * (diffusivity[k] + diffusivity[k + nx]) * invDy2 * (T[k + nx] - Tk);
        out[k] = Tk + dt * (flux + (source ? source[k] : 0));
      }
    }

    state.T = out;
    this.next = T;
  }

  // -------------------------------------------------------------------------
  // Crank–Nicolson by Peaceman–Rachford ADI
  // -------------------------------------------------------------------------

  /**
   * One ADI step: implicit in x over `dt/2`, then implicit in y over `dt/2`.
   *
   * Splitting the operator is what turns one `nx·ny` system into `ny` systems of
   * size `nx` followed by `nx` systems of size `ny`. Each is tridiagonal and
   * diagonally dominant, so the Thomas recurrence below is stable without pivoting
   * — a property of *this* matrix, not of tridiagonal matrices in general.
   */
  private adiStep(state: Diffusion2DState, dt: number): void {
    const { grid, diffusivity, fixedMask, fixedValue, source } = state;
    const { nx, ny, dx, dy } = grid;
    const invDx2 = 1 / (dx * dx);
    const invDy2 = 1 / (dy * dy);
    const h = dt / 2;
    const T = state.T;
    const mid = this.half;

    // --- Half step 1: implicit x, explicit y -------------------------------
    for (let j = 0; j < ny; j++) {
      const row = j * nx;
      for (let i = 0; i < nx; i++) {
        const k = row + i;
        if (fixedMask[k]) {
          this.sub[i] = 0;
          this.diag[i] = 1;
          this.sup[i] = 0;
          this.rhs[i] = fixedValue[k];
          continue;
        }
        const fxL = i > 0 ? 0.5 * (diffusivity[k] + diffusivity[k - 1]) * invDx2 : 0;
        const fxR = i < nx - 1 ? 0.5 * (diffusivity[k] + diffusivity[k + 1]) * invDx2 : 0;
        const fyD = j > 0 ? 0.5 * (diffusivity[k] + diffusivity[k - nx]) * invDy2 : 0;
        const fyU = j < ny - 1 ? 0.5 * (diffusivity[k] + diffusivity[k + nx]) * invDy2 : 0;

        this.sub[i] = -h * fxL;
        this.diag[i] = 1 + h * (fxL + fxR);
        this.sup[i] = -h * fxR;
        let explicitY = 0;
        if (fyD > 0) explicitY += fyD * (T[k - nx] - T[k]);
        if (fyU > 0) explicitY += fyU * (T[k + nx] - T[k]);
        this.rhs[i] = T[k] + h * (explicitY + (source ? source[k] : 0));
      }
      tridiagonalSolveInPlace(this.sub, this.diag, this.sup, this.rhs, this.cp, this.sol, nx);
      for (let i = 0; i < nx; i++) mid[row + i] = this.sol[i];
    }

    // --- Half step 2: implicit y, explicit x -------------------------------
    const out = this.next;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const k = j * nx + i;
        if (fixedMask[k]) {
          this.sub[j] = 0;
          this.diag[j] = 1;
          this.sup[j] = 0;
          this.rhs[j] = fixedValue[k];
          continue;
        }
        const fxL = i > 0 ? 0.5 * (diffusivity[k] + diffusivity[k - 1]) * invDx2 : 0;
        const fxR = i < nx - 1 ? 0.5 * (diffusivity[k] + diffusivity[k + 1]) * invDx2 : 0;
        const fyD = j > 0 ? 0.5 * (diffusivity[k] + diffusivity[k - nx]) * invDy2 : 0;
        const fyU = j < ny - 1 ? 0.5 * (diffusivity[k] + diffusivity[k + nx]) * invDy2 : 0;

        this.sub[j] = -h * fyD;
        this.diag[j] = 1 + h * (fyD + fyU);
        this.sup[j] = -h * fyU;
        let explicitX = 0;
        if (fxL > 0) explicitX += fxL * (mid[k - 1] - mid[k]);
        if (fxR > 0) explicitX += fxR * (mid[k + 1] - mid[k]);
        this.rhs[j] = mid[k] + h * (explicitX + (source ? source[k] : 0));
      }
      tridiagonalSolveInPlace(this.sub, this.diag, this.sup, this.rhs, this.cp, this.sol, ny);
      for (let j = 0; j < ny; j++) out[j * nx + i] = this.sol[j];
    }

    state.T = out;
    this.next = T;
  }
}
