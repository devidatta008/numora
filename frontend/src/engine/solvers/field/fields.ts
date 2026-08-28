/**
 * Numora — static electric and magnetic fields by superposition, on the shared grid.
 *
 * Point charges give `V = Σ kqᵢ/rᵢ` and `E⃗ = Σ kqᵢ r̂ᵢ/rᵢ²`; infinite line currents
 * perpendicular to the plane give `B⃗ = Σ (μ₀Iᵢ/2π) φ̂ᵢ/rᵢ`. This is the solver
 * behind Charges and Fields, Coulomb's Law and the magnetism sims.
 *
 * **The charges are 3D point charges sampled in the z = 0 plane; the currents are
 * genuinely 2D.** That asymmetry is physics, not sloppiness: a point charge falls
 * off as 1/r even when you only ever look at one plane through it, while a wire
 * threading the plane is a line source whose field falls off as 1/r. Using a 2D
 * log potential for the charges would give the wrong falloff for every sim in the
 * catalogue that shows a Coulomb field, so the two source types deliberately do
 * not share a kernel.
 *
 * **Softening is part of the potential, not a patch on the field.** As in
 * `particle/nbody.ts`: `V = kq/√(r² + ε²)` and `E⃗ = kq r⃗/(r² + ε²)^{3/2}` are an
 * exact `E⃗ = −∇V` pair, and `A_z = −(μ₀I/4π)ln(r² + ε²)` is the exact generator of
 * the softened `B⃗`. Softening the visible field while leaving the potential bare
 * would put the equipotentials and the arrows in disagreement about where the
 * energy is — the picture would look fine and be internally inconsistent. Default
 * `ε = 0`, i.e. exact Coulomb.
 *
 * **Indexing is `grid.ts`'s and nothing else's.** `k = j*nx + i`, `i` across x, `j`
 * up y, no pre-flipping for the canvas. A transposed field is the most convincing
 * wrong picture in this codebase, so the orientation tests compare every node
 * against the analytic evaluator at that node's world coordinates rather than
 * eyeballing symmetry.
 *
 * **Grid buffers are lazy.** Mutating the source list marks the state dirty;
 * anything that reads a buffer calls `fieldsEnsure` first. The pointwise
 * evaluators (`electricFieldAt` and friends) never touch the buffers at all, so a
 * ray tracer or a field-line walker costs nothing per grid node.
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
  marchingSquares,
  makeGrid,
} from './grid';

export type { GridParams };
export { makeGrid, gridIndex, gridX, gridY };

/**
 * Coulomb constant `1/(4πε₀)` in N·m²/C², vacuum permeability in H/m, vacuum
 * permittivity in F/m.
 *
 * Same values as `units.ts`'s `PHYSICAL_CONSTANTS` table, restated here rather
 * than imported: this module sits below `units.ts` in the layering, and every
 * other solver in `solvers/` states its own constants for the same reason. They
 * are checked against each other in the tests, which is where a drift between the
 * two tables would show up.
 */
export const COULOMB_CONSTANT = 8.9875517923e9;
export const VACUUM_PERMEABILITY = 1.25663706212e-6;
export const VACUUM_PERMITTIVITY = 8.8541878128e-12;

/** A 3D point charge sampled in the z = 0 plane. `q` in coulombs. */
export interface PointCharge {
  x: number;
  y: number;
  q: number;
}

/**
 * An infinite straight current perpendicular to the plane, crossing it at
 * `(x, y)`. Positive `current` flows in +z, i.e. out of the screen, so its field
 * circulates counter-clockwise.
 */
export interface LineCurrent {
  x: number;
  y: number;
  /** Amperes, +z positive. */
  current: number;
}

/** Mutable 2-vector, so the per-sample path can be allocation-free. */
export interface Vec2 {
  x: number;
  y: number;
}

export interface FieldsConfig {
  grid: GridParams;
  charges?: PointCharge[];
  currents?: LineCurrent[];
  /** Plummer softening length ε in metres. Default 0 — exact Coulomb. */
  softening?: number;
  /** Override `1/(4πε₀)`, for scaled or non-SI demonstrations. */
  k?: number;
  /** Override μ₀, same reason. */
  mu0?: number;
}

export interface FieldsState {
  readonly grid: GridParams;
  /** Owned by the state; mutate through the helpers so `dirty` stays honest. */
  charges: PointCharge[];
  currents: LineCurrent[];
  softening: number;
  readonly k: number;
  readonly mu0: number;
  /** Electric potential in volts, row-major. Electric only — B has no scalar potential. */
  readonly potential: Float64Array;
  /** Electric field components in V/m. */
  readonly ex: Float64Array;
  readonly ey: Float64Array;
  /** Magnetic flux density components in tesla. */
  readonly bx: Float64Array;
  readonly by: Float64Array;
  /**
   * Magnetic vector potential's z component in T·m. `B⃗ = (∂A_z/∂y, −∂A_z/∂x)`, so
   * its level sets *are* the magnetic field lines — which is why it is worth
   * carrying a sixth buffer rather than tracing streamlines to draw them.
   */
  readonly az: Float64Array;
  /** False when the buffers are stale with respect to the source list. */
  computed: boolean;
}

/** One contour level and the unjoined segments where the field crosses it. */
export interface EquipotentialSet {
  level: number;
  /** Each entry is a run of `[x, y]` world points, from `marchingSquares`. */
  segments: [number, number][][];
}

export interface StreamlineOptions {
  /** Which field to follow. Default `'E'`. */
  field?: 'E' | 'B';
  /** Arc length per step in metres. Default `min(dx, dy)`. */
  step?: number;
  /** Hard cap on emitted points, including the seed. Default 2000. */
  maxPoints?: number;
  /** `+1` follows the field, `-1` walks against it. Default `+1`. */
  direction?: 1 | -1;
  /** Stop within this distance of a source. Default `0.5·min(dx, dy)`. */
  stopRadius?: number;
  /**
   * Stop when `|field|` drops below this. Default 0, which still stops at an
   * exact null point because the direction there is undefined.
   */
  minMagnitude?: number;
}

// ---------------------------------------------------------------------------
// Construction and source mutation
// ---------------------------------------------------------------------------

/**
 * Field state over `config.grid`. Sources are copied, not aliased, so a caller
 * rebuilding its own array does not silently mutate the solver.
 *
 * Buffers start zeroed and `computed: false`; nothing is evaluated until a grid
 * consumer asks. A state with no sources is legal and gives a uniformly zero
 * field, which is the right answer rather than an error.
 */
export function makeFields(config: FieldsConfig): FieldsState {
  const { grid } = config;
  const softening = config.softening ?? 0;
  if (!Number.isFinite(softening) || softening < 0) {
    throw new Error(`makeFields: softening must be finite and non-negative, got ${softening}`);
  }
  const k = config.k ?? COULOMB_CONSTANT;
  const mu0 = config.mu0 ?? VACUUM_PERMEABILITY;
  if (!Number.isFinite(k) || !Number.isFinite(mu0)) {
    throw new Error(`makeFields: k and mu0 must be finite, got k=${k}, mu0=${mu0}`);
  }

  return {
    grid,
    charges: (config.charges ?? []).map((c) => ({ x: c.x, y: c.y, q: c.q })),
    currents: (config.currents ?? []).map((c) => ({ x: c.x, y: c.y, current: c.current })),
    softening,
    k,
    mu0,
    potential: makeGridField(grid),
    ex: makeGridField(grid),
    ey: makeGridField(grid),
    bx: makeGridField(grid),
    by: makeGridField(grid),
    az: makeGridField(grid),
    computed: false,
  };
}

/** Append a point charge. Returns its index, so a caller can move it later. */
export function fieldsAddCharge(state: FieldsState, x: number, y: number, q: number): number {
  state.charges.push({ x, y, q });
  state.computed = false;
  return state.charges.length - 1;
}

/** Append a line current, `+current` flowing out of the screen. */
export function fieldsAddCurrent(state: FieldsState, x: number, y: number, current: number): number {
  state.currents.push({ x, y, current });
  state.computed = false;
  return state.currents.length - 1;
}

/** Move an existing charge. Out-of-range indices throw — a silent no-op here reads as "the drag didn't take". */
export function fieldsMoveCharge(state: FieldsState, index: number, x: number, y: number): void {
  const c = state.charges[index];
  if (!c) throw new Error(`fieldsMoveCharge: no charge at index ${index}`);
  c.x = x;
  c.y = y;
  state.computed = false;
}

/** Replace the whole charge list. Copied, like the constructor's. */
export function fieldsSetCharges(state: FieldsState, charges: PointCharge[]): void {
  state.charges = charges.map((c) => ({ x: c.x, y: c.y, q: c.q }));
  state.computed = false;
}

/** Replace the whole current list. */
export function fieldsSetCurrents(state: FieldsState, currents: LineCurrent[]): void {
  state.currents = currents.map((c) => ({ x: c.x, y: c.y, current: c.current }));
  state.computed = false;
}

export function fieldsClearSources(state: FieldsState): void {
  state.charges.length = 0;
  state.currents.length = 0;
  state.computed = false;
}

/** Change ε. Non-negative and finite, same rule as the constructor. */
export function fieldsSetSoftening(state: FieldsState, softening: number): void {
  if (!Number.isFinite(softening) || softening < 0) {
    throw new Error(`fieldsSetSoftening: must be finite and non-negative, got ${softening}`);
  }
  state.softening = softening;
  state.computed = false;
}

/** Total charge in coulombs — the quantity the far-field monopole term sees. */
export function fieldsTotalCharge(state: FieldsState): number {
  let sum = 0;
  for (let n = 0; n < state.charges.length; n++) sum += state.charges[n].q;
  return sum;
}

// ---------------------------------------------------------------------------
// Pointwise analytic evaluation — no grid, no allocation
// ---------------------------------------------------------------------------

/**
 * `V = Σ kqᵢ/√(rᵢ² + ε²)` in volts.
 *
 * A query exactly on an unsoftened charge contributes nothing from that charge
 * rather than Infinity. One Infinity in a grid buffer destroys the renderer's
 * colour scale for the whole frame — every other node collapses to the same
 * colour — so a finite hole is both the safer answer and the only one that lets
 * the rest of the picture stay readable. Give the charge a softening length if you
 * want a physical core value.
 */
export function electricPotentialAt(state: FieldsState, x: number, y: number): number {
  const { charges, k, softening } = state;
  const eps2 = softening * softening;
  let v = 0;
  for (let n = 0; n < charges.length; n++) {
    const c = charges[n];
    const dx = x - c.x;
    const dy = y - c.y;
    const d2 = dx * dx + dy * dy + eps2;
    if (d2 === 0) continue;
    v += (k * c.q) / Math.sqrt(d2);
  }
  return v;
}

/**
 * `E⃗ = Σ kqᵢ r⃗ᵢ/(rᵢ² + ε²)^{3/2}` in V/m, written into `out`.
 *
 * Exactly `−∇` of `electricPotentialAt` for any ε, which the tests check by
 * central difference — the pair is the load-bearing invariant of this module,
 * because a field and a potential that disagree still each look plausible alone.
 */
export function electricFieldAt(state: FieldsState, x: number, y: number, out?: Vec2): Vec2 {
  const v = out ?? { x: 0, y: 0 };
  const { charges, k, softening } = state;
  const eps2 = softening * softening;
  let ex = 0;
  let ey = 0;
  for (let n = 0; n < charges.length; n++) {
    const c = charges[n];
    const dx = x - c.x;
    const dy = y - c.y;
    const d2 = dx * dx + dy * dy + eps2;
    if (d2 === 0) continue;
    const invD = 1 / Math.sqrt(d2);
    const s = k * c.q * invD * invD * invD;
    ex += s * dx;
    ey += s * dy;
  }
  v.x = ex;
  v.y = ey;
  return v;
}

/**
 * `B⃗ = Σ (μ₀Iᵢ/2π) (−Δy, Δx)/(rᵢ² + ε²)` in tesla, written into `out`.
 *
 * Positive current is out of the screen, so the field circulates
 * counter-clockwise: directly to a wire's +x side, `B⃗` points in +y. Getting that
 * handedness backwards is invisible in a magnitude heatmap and wrong in every
 * arrow plot, so the tests assert the sign at a known point rather than only the
 * magnitude.
 */
export function magneticFieldAt(state: FieldsState, x: number, y: number, out?: Vec2): Vec2 {
  const v = out ?? { x: 0, y: 0 };
  const { currents, mu0, softening } = state;
  const eps2 = softening * softening;
  const scale = mu0 / (2 * Math.PI);
  let bx = 0;
  let by = 0;
  for (let n = 0; n < currents.length; n++) {
    const w = currents[n];
    const dx = x - w.x;
    const dy = y - w.y;
    const d2 = dx * dx + dy * dy + eps2;
    if (d2 === 0) continue;
    const s = (scale * w.current) / d2;
    bx += -s * dy;
    by += s * dx;
  }
  v.x = bx;
  v.y = by;
  return v;
}

/**
 * `A_z = −Σ (μ₀Iᵢ/4π) ln(rᵢ² + ε²)` in T·m.
 *
 * The generator of `magneticFieldAt`: `Bx = ∂A_z/∂y`, `By = −∂A_z/∂x` identically,
 * for any ε. Two consequences the module leans on — `∇·B⃗ = 0` exactly rather than
 * approximately, and the magnetic field lines are the contours of `A_z`, so they
 * come out of the same marching-squares path as the equipotentials instead of
 * needing a separate streamline tracer.
 *
 * The additive gauge constant is arbitrary; only differences of `A_z` mean
 * anything, which is exactly what a contour set uses.
 */
export function magneticVectorPotentialAt(state: FieldsState, x: number, y: number): number {
  const { currents, mu0, softening } = state;
  const eps2 = softening * softening;
  const scale = mu0 / (4 * Math.PI);
  let a = 0;
  for (let n = 0; n < currents.length; n++) {
    const w = currents[n];
    const dx = x - w.x;
    const dy = y - w.y;
    const d2 = dx * dx + dy * dy + eps2;
    if (d2 === 0) continue;
    a += -scale * w.current * Math.log(d2);
  }
  return a;
}

/** `|E⃗|` at a world point. */
export function electricMagnitudeAt(state: FieldsState, x: number, y: number): number {
  const v = electricFieldAt(state, x, y, SCRATCH);
  return Math.hypot(v.x, v.y);
}

/** `|B⃗|` at a world point. */
export function magneticMagnitudeAt(state: FieldsState, x: number, y: number): number {
  const v = magneticFieldAt(state, x, y, SCRATCH);
  return Math.hypot(v.x, v.y);
}

/**
 * Potential energy of a test charge at a point, `U = qV`, in joules. Separate from
 * `electricPotentialAt` because the two differ by a factor a caller forgets in
 * exactly one direction.
 */
export function chargePotentialEnergy(state: FieldsState, x: number, y: number, q: number): number {
  return q * electricPotentialAt(state, x, y);
}

/**
 * Interaction energy of the configuration itself, `Σ_{i<j} kqᵢqⱼ/√(dᵢⱼ² + ε²)`.
 *
 * Pair-summed, so no self-energy term and no double counting — the number a
 * "work done assembling this" readout wants.
 */
export function fieldsInteractionEnergy(state: FieldsState): number {
  const { charges, k, softening } = state;
  const eps2 = softening * softening;
  let u = 0;
  for (let a = 0; a < charges.length; a++) {
    const ca = charges[a];
    for (let b = a + 1; b < charges.length; b++) {
      const cb = charges[b];
      const dx = cb.x - ca.x;
      const dy = cb.y - ca.y;
      const d2 = dx * dx + dy * dy + eps2;
      if (d2 === 0) continue;
      u += (k * ca.q * cb.q) / Math.sqrt(d2);
    }
  }
  return u;
}

/** Module-level scratch for the magnitude helpers, which are called per pixel. */
const SCRATCH: Vec2 = { x: 0, y: 0 };

// ---------------------------------------------------------------------------
// Grid evaluation
// ---------------------------------------------------------------------------

/**
 * Fill every buffer from the current source list unconditionally.
 *
 * `O(nx·ny·sources)` — the whole cost of this module. Call `fieldsEnsure` on the
 * per-frame path instead; this is the escape hatch for a caller that mutated a
 * source object directly.
 */
export function fieldsRecompute(state: FieldsState): FieldsState {
  const { grid, charges, currents, k, mu0, softening } = state;
  const { nx, ny } = grid;
  const eps2 = softening * softening;
  const bScale = mu0 / (2 * Math.PI);
  const aScale = mu0 / (4 * Math.PI);
  const { potential, ex, ey, bx, by, az } = state;

  for (let j = 0; j < ny; j++) {
    const y = gridY(grid, j);
    const base = j * nx;
    for (let i = 0; i < nx; i++) {
      const x = gridX(grid, i);
      const idx = base + i;

      let v = 0;
      let fx = 0;
      let fy = 0;
      for (let n = 0; n < charges.length; n++) {
        const c = charges[n];
        const dx = x - c.x;
        const dy = y - c.y;
        const d2 = dx * dx + dy * dy + eps2;
        if (d2 === 0) continue;
        const invD = 1 / Math.sqrt(d2);
        const kq = k * c.q;
        v += kq * invD;
        const s = kq * invD * invD * invD;
        fx += s * dx;
        fy += s * dy;
      }

      let mx = 0;
      let my = 0;
      let a = 0;
      for (let n = 0; n < currents.length; n++) {
        const w = currents[n];
        const dx = x - w.x;
        const dy = y - w.y;
        const d2 = dx * dx + dy * dy + eps2;
        if (d2 === 0) continue;
        const s = (bScale * w.current) / d2;
        mx += -s * dy;
        my += s * dx;
        a += -aScale * w.current * Math.log(d2);
      }

      potential[idx] = v;
      ex[idx] = fx;
      ey[idx] = fy;
      bx[idx] = mx;
      by[idx] = my;
      az[idx] = a;
    }
  }

  state.computed = true;
  return state;
}

/** Recompute only if the sources changed since the last fill. The per-frame entry point. */
export function fieldsEnsure(state: FieldsState): FieldsState {
  if (!state.computed) fieldsRecompute(state);
  return state;
}

/** `|E⃗|` or `|B⃗|` per node, written into a grid-sized `out`. */
export function fieldsMagnitudeInto(state: FieldsState, which: 'E' | 'B', out: Float64Array): void {
  fieldsEnsure(state);
  const a = which === 'E' ? state.ex : state.bx;
  const b = which === 'E' ? state.ey : state.by;
  for (let idx = 0; idx < out.length; idx++) out[idx] = Math.hypot(a[idx], b[idx]);
}

/** Allocating `fieldsMagnitudeInto`, for one-off use. */
export function fieldsMagnitude(state: FieldsState, which: 'E' | 'B'): Float64Array {
  const out = makeGridField(state.grid);
  fieldsMagnitudeInto(state, which, out);
  return out;
}

/** Potential as the `[row][col]` nesting `Shape.heatmap.grid` wants. */
export function fieldsPotentialHeatmap(state: FieldsState): number[][] {
  fieldsEnsure(state);
  return gridToHeatmapRows(state.grid, state.potential);
}

/** Field magnitude as a heatmap. */
export function fieldsMagnitudeHeatmap(state: FieldsState, which: 'E' | 'B'): number[][] {
  return gridToHeatmapRows(state.grid, fieldsMagnitude(state, which));
}

/** Min/max of the potential over the grid, ignoring non-finite entries. */
export function fieldsPotentialExtent(state: FieldsState): { min: number; max: number } {
  fieldsEnsure(state);
  return gridExtent(state.potential);
}

/** Cheap guard before handing buffers to a renderer. */
export function fieldsIsFinite(state: FieldsState): boolean {
  fieldsEnsure(state);
  return (
    gridIsFinite(state.potential) &&
    gridIsFinite(state.ex) &&
    gridIsFinite(state.ey) &&
    gridIsFinite(state.bx) &&
    gridIsFinite(state.by) &&
    gridIsFinite(state.az)
  );
}

/**
 * Decimated arrow samples for a vector-field renderer.
 *
 * `stride` is in nodes, so `stride = 4` on a 121×121 grid gives a 31×31 arrow
 * lattice. Values are the true field at the node, not an average — a renderer that
 * wants normalized arrows should scale by the returned magnitude so the colour and
 * the length stay consistent with each other.
 */
export function fieldsVectorSamples(
  state: FieldsState,
  which: 'E' | 'B',
  stride = 1,
): { x: number; y: number; vx: number; vy: number; magnitude: number }[] {
  if (!Number.isInteger(stride) || stride < 1) {
    throw new Error(`fieldsVectorSamples: stride must be a positive integer, got ${stride}`);
  }
  fieldsEnsure(state);
  const { grid } = state;
  const a = which === 'E' ? state.ex : state.bx;
  const b = which === 'E' ? state.ey : state.by;
  const out: { x: number; y: number; vx: number; vy: number; magnitude: number }[] = [];
  for (let j = 0; j < grid.ny; j += stride) {
    for (let i = 0; i < grid.nx; i += stride) {
      const idx = j * grid.nx + i;
      const vx = a[idx];
      const vy = b[idx];
      out.push({ x: gridX(grid, i), y: gridY(grid, j), vx, vy, magnitude: Math.hypot(vx, vy) });
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Contours
// ---------------------------------------------------------------------------

/**
 * Equipotentials at the given levels, one entry per level.
 *
 * Segments are unjoined, one per crossed cell — `marchingSquares`' contract, and
 * what an equipotential renderer wants, since it strokes them independently.
 * Levels that the field never crosses come back with an empty `segments` array
 * rather than being dropped, so the caller's level list and the result stay
 * index-aligned.
 */
export function fieldsEquipotentials(state: FieldsState, levels: number[]): EquipotentialSet[] {
  fieldsEnsure(state);
  return levels.map((level) => ({
    level,
    segments: marchingSquares(state.grid, state.potential, level),
  }));
}

/**
 * Magnetic field lines, as contours of `A_z`.
 *
 * Not streamlines: because `B⃗ = ∇×A⃗` exactly, a level set of `A_z` *is* a field
 * line, with no integration error to accumulate and no seeding heuristic to get
 * wrong. Levels here are in T·m and only their differences are meaningful.
 */
export function fieldsMagneticFieldLines(state: FieldsState, levels: number[]): EquipotentialSet[] {
  fieldsEnsure(state);
  return levels.map((level) => ({
    level,
    segments: marchingSquares(state.grid, state.az, level),
  }));
}

/**
 * Levels for a readable equipotential plot: evenly spaced in V, clipped to a
 * quantile of `|V|` over the grid.
 *
 * Even spacing in V is the physically meaningful choice — equal work between
 * adjacent contours — but the potential is unbounded near a charge, so a plain
 * min-to-max range would put every level inside the first cell of the nearest
 * charge. The quantile clip is a display heuristic and nothing else depends on it;
 * pass explicit levels when the exact values matter.
 *
 * Fields with both signs get levels symmetric about zero, excluding zero itself:
 * on a dipole's bisector `V = 0` identically, and a contour along a line where the
 * field is exactly flat is a degenerate case marching squares should not be asked
 * to resolve.
 */
export function fieldsSuggestLevels(state: FieldsState, count = 8, quantile = 0.9): number[] {
  if (!Number.isInteger(count) || count < 1) return [];
  fieldsEnsure(state);
  const { potential } = state;

  const mags: number[] = [];
  let hasPositive = false;
  let hasNegative = false;
  for (let idx = 0; idx < potential.length; idx++) {
    const v = potential[idx];
    if (!Number.isFinite(v)) continue;
    if (v > 0) hasPositive = true;
    else if (v < 0) hasNegative = true;
    mags.push(Math.abs(v));
  }
  if (mags.length === 0) return [];

  mags.sort((a, b) => a - b);
  const q = quantile < 0 ? 0 : quantile > 1 ? 1 : quantile;
  const ref = mags[Math.floor(q * (mags.length - 1))];
  if (!(ref > 0)) return [];

  if (hasPositive && hasNegative) {
    const half = Math.max(1, Math.floor(count / 2));
    const levels: number[] = [];
    for (let m = half; m >= 1; m--) levels.push((-ref * m) / half);
    for (let m = 1; m <= half; m++) levels.push((ref * m) / half);
    return levels;
  }

  const sign = hasNegative ? -1 : 1;
  const levels: number[] = [];
  for (let m = 1; m <= count; m++) levels.push((sign * ref * m) / count);
  return sign < 0 ? levels.reverse() : levels;
}

// ---------------------------------------------------------------------------
// Streamlines
// ---------------------------------------------------------------------------

/**
 * Trace one field line from a seed, RK4 in arc length.
 *
 * Parametrizing by arc length rather than time — `dr⃗/ds = Ê` — is what makes the
 * step size mean something geometric: `step` is metres of curve per step
 * everywhere, instead of collapsing to nothing far from the sources where the
 * field is weak and overshooting the whole domain next to a charge.
 *
 * Terminates on leaving the grid box, on approaching a source within
 * `stopRadius`, on `|field|` falling to `minMagnitude` (a null point has no
 * direction), and at `maxPoints`. Returns at least the seed.
 */
export function fieldsStreamline(
  state: FieldsState,
  x0: number,
  y0: number,
  options: StreamlineOptions = {},
): [number, number][] {
  const { grid } = state;
  const which = options.field ?? 'E';
  const h0 = Math.min(grid.dx, grid.dy);
  const step = options.step ?? h0;
  const maxPoints = options.maxPoints ?? 2000;
  const dir = options.direction ?? 1;
  const stopRadius = options.stopRadius ?? 0.5 * h0;
  const minMagnitude = options.minMagnitude ?? 0;
  if (!Number.isFinite(step) || step <= 0) {
    throw new Error(`fieldsStreamline: step must be positive and finite, got ${step}`);
  }

  const sources: { x: number; y: number }[] = which === 'E' ? state.charges : state.currents;
  const stop2 = stopRadius * stopRadius;

  const k1: Vec2 = { x: 0, y: 0 };
  const k2: Vec2 = { x: 0, y: 0 };
  const k3: Vec2 = { x: 0, y: 0 };
  const k4: Vec2 = { x: 0, y: 0 };

  // Unit direction, or false where the field has no direction to follow.
  const unit = (x: number, y: number, out: Vec2): boolean => {
    if (which === 'E') electricFieldAt(state, x, y, out);
    else magneticFieldAt(state, x, y, out);
    const m = Math.hypot(out.x, out.y);
    if (!Number.isFinite(m) || m <= minMagnitude || m === 0) return false;
    out.x = (dir * out.x) / m;
    out.y = (dir * out.y) / m;
    return true;
  };

  const inside = (x: number, y: number): boolean =>
    x >= grid.xMin && x <= grid.xMax && y >= grid.yMin && y <= grid.yMax;

  const nearSource = (x: number, y: number): boolean => {
    for (let n = 0; n < sources.length; n++) {
      const dx = x - sources[n].x;
      const dy = y - sources[n].y;
      if (dx * dx + dy * dy <= stop2) return true;
    }
    return false;
  };

  const path: [number, number][] = [[x0, y0]];
  let x = x0;
  let y = y0;

  while (path.length < maxPoints) {
    if (!unit(x, y, k1)) break;
    if (!unit(x + 0.5 * step * k1.x, y + 0.5 * step * k1.y, k2)) break;
    if (!unit(x + 0.5 * step * k2.x, y + 0.5 * step * k2.y, k3)) break;
    if (!unit(x + step * k3.x, y + step * k3.y, k4)) break;

    const nx2 = x + (step / 6) * (k1.x + 2 * k2.x + 2 * k3.x + k4.x);
    const ny2 = y + (step / 6) * (k1.y + 2 * k2.y + 2 * k3.y + k4.y);
    if (!Number.isFinite(nx2) || !Number.isFinite(ny2)) break;

    x = nx2;
    y = ny2;
    path.push([x, y]);
    if (!inside(x, y) || nearSource(x, y)) break;
  }

  return path;
}

/**
 * Field lines seeded on a small circle around one charge, evenly in angle.
 *
 * `count` lines from charge `index`, always traced *outward* — following the field
 * from a positive charge, against it from a negative one. Following the field away
 * from a negative charge would walk straight back into it and terminate on the
 * first step, which is why the sign is chosen here rather than left to the caller.
 * Seeding on a ring rather than at the charge is what keeps the geometry honest:
 * the field at the charge itself is where the 1/r² blows up, and a line seeded
 * there starts with a direction set by floating-point noise.
 */
export function fieldsChargeFieldLines(
  state: FieldsState,
  index: number,
  count = 12,
  options: StreamlineOptions = {},
): [number, number][][] {
  const c = state.charges[index];
  if (!c) throw new Error(`fieldsChargeFieldLines: no charge at index ${index}`);
  if (!Number.isInteger(count) || count < 1) return [];
  if (c.q === 0) return [];

  const seedRadius = options.stopRadius ?? 0.5 * Math.min(state.grid.dx, state.grid.dy);
  const direction: 1 | -1 = c.q > 0 ? 1 : -1;
  const lines: [number, number][][] = [];
  for (let n = 0; n < count; n++) {
    const angle = (2 * Math.PI * n) / count;
    const sx = c.x + seedRadius * Math.cos(angle);
    const sy = c.y + seedRadius * Math.sin(angle);
    // The seed sits on the stop ring, so a naive trace would terminate on step
    // one; the tracer only checks proximity *after* moving, which is why the seed
    // radius and the stop radius can be the same number.
    lines.push(fieldsStreamline(state, sx, sy, { ...options, direction, stopRadius: seedRadius }));
  }
  return lines;
}
