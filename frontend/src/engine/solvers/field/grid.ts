/**
 * Numora — the one 2D grid type.
 *
 * Layer L0: imports nothing, not even `units.ts`. `waves2d.ts`, `diffusion.ts`,
 * `fields.ts`, `schrodinger.ts` and every field renderer share this type, which
 * is the whole point — a per-module grid struct is how you end up with two
 * modules that disagree about which axis `i` indexes.
 *
 * **Row-major, `idx(i, j) = j * nx + i`, `i` indexing x (column), `j` indexing y
 * (row).** Every field buffer in the engine, without exception. Transposition is
 * the most common silent failure in grid code: a transposed heatmap is still a
 * plausible picture, still finite, still animates, and is wrong. `gridIndex` is
 * the only sanctioned way to compute the offset, so there is one place to be
 * right rather than forty.
 *
 * **`j` increases with increasing y, and y is up.** Solvers never pre-flip;
 * `frameInterpreter.computeTransform` owns the flip on the way to the canvas. A
 * field module that helpfully inverted `j` would double-flip against a renderer
 * that already handles it.
 *
 * **`dx`/`dy` are cached, and consumers read them.** They are
 * `(xMax - xMin) / (nx - 1)` — node-centred, so the first sample sits exactly on
 * `xMin` and the last exactly on `xMax`. Recomputing the spacing locally is how
 * a cell-centred `(xMax - xMin) / nx` creeps into one module and shifts its
 * output by half a cell relative to every other.
 */

export interface GridParams {
  nx: number;
  ny: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  /** Cached spacing: `(xMax - xMin) / (nx - 1)`. Consumers read, never recompute. */
  dx: number;
  dy: number;
}

/**
 * Node-centred grid over the closed box `[xMin, xMax] × [yMin, yMax]`.
 *
 * `nx`/`ny` are node counts, so `nx = 3` over `[0, 1]` gives samples at 0, 0.5,
 * 1 with `dx = 0.5`. Fewer than 2 nodes on an axis makes `dx` divide by zero, so
 * the caller gets a throw here rather than a grid full of `Infinity` several
 * modules downstream — this is a programmer error, not a spec error.
 */
export function makeGrid(
  nx: number,
  ny: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
): GridParams {
  if (!Number.isInteger(nx) || !Number.isInteger(ny) || nx < 2 || ny < 2) {
    throw new Error(`makeGrid: need at least 2 nodes per axis, got nx=${nx}, ny=${ny}`);
  }
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || !Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    throw new Error(`makeGrid: bounds must be finite, got x[${xMin},${xMax}] y[${yMin},${yMax}]`);
  }
  return {
    nx,
    ny,
    xMin,
    xMax,
    yMin,
    yMax,
    dx: (xMax - xMin) / (nx - 1),
    dy: (yMax - yMin) / (ny - 1),
  };
}

/** Row-major offset. `j * nx + i`. The only sanctioned way to index a field buffer. */
export function gridIndex(g: GridParams, i: number, j: number): number {
  return j * g.nx + i;
}

/** World x of column `i`. */
export function gridX(g: GridParams, i: number): number {
  return g.xMin + i * g.dx;
}

/** World y of row `j`. */
export function gridY(g: GridParams, j: number): number {
  return g.yMin + j * g.dy;
}

// ---------------------------------------------------------------------------
// Derived helpers — additive, not part of the canonical block above
// ---------------------------------------------------------------------------

/** Number of nodes, i.e. the required length of every buffer over this grid. */
export function gridCellCount(g: GridParams): number {
  return g.nx * g.ny;
}

/** A zero-filled buffer of the right length for this grid. */
export function makeGridField(g: GridParams): Float64Array {
  return new Float64Array(g.nx * g.ny);
}

/**
 * Throws unless `buf` is exactly grid-sized.
 *
 * Length mismatches here are the 2× class of bug: a buffer sized `nx` instead of
 * `nx*ny` reads as a field that is correct along the bottom row and zero
 * everywhere else, which looks like a boundary condition rather than a bug.
 */
export function assertGridSized(g: GridParams, buf: ArrayLike<number>, name = 'buffer'): void {
  const need = g.nx * g.ny;
  if (buf.length !== need) {
    throw new Error(`${name}: expected ${need} entries for a ${g.nx}×${g.ny} grid, got ${buf.length}`);
  }
}

/** Nearest column index to world x, clamped into range. */
export function nearestI(g: GridParams, x: number): number {
  const i = Math.round((x - g.xMin) / g.dx);
  return i < 0 ? 0 : i > g.nx - 1 ? g.nx - 1 : i;
}

/** Nearest row index to world y, clamped into range. */
export function nearestJ(g: GridParams, y: number): number {
  const j = Math.round((y - g.yMin) / g.dy);
  return j < 0 ? 0 : j > g.ny - 1 ? g.ny - 1 : j;
}

/** True when `(i, j)` is a node of this grid. */
export function inBounds(g: GridParams, i: number, j: number): boolean {
  return i >= 0 && i < g.nx && j >= 0 && j < g.ny;
}

/** True when `(i, j)` sits on the outermost ring of nodes. */
export function isBoundaryNode(g: GridParams, i: number, j: number): boolean {
  return i === 0 || j === 0 || i === g.nx - 1 || j === g.ny - 1;
}

/**
 * Bilinear sample of a grid field at an arbitrary world point.
 *
 * Off-grid queries clamp to the edge rather than returning NaN: a renderer
 * probing one pixel outside the domain should get the boundary value, not a hole
 * in the picture. Exact at nodes, so `sampleBilinear(g, f, gridX(g,i), gridY(g,j))`
 * returns `f[gridIndex(g,i,j)]` to rounding.
 */
export function sampleBilinear(g: GridParams, field: ArrayLike<number>, x: number, y: number): number {
  const fx = (x - g.xMin) / g.dx;
  const fy = (y - g.yMin) / g.dy;
  let i0 = Math.floor(fx);
  let j0 = Math.floor(fy);
  if (i0 < 0) i0 = 0;
  if (j0 < 0) j0 = 0;
  if (i0 > g.nx - 2) i0 = g.nx - 2;
  if (j0 > g.ny - 2) j0 = g.ny - 2;
  let tx = fx - i0;
  let ty = fy - j0;
  if (tx < 0) tx = 0;
  else if (tx > 1) tx = 1;
  if (ty < 0) ty = 0;
  else if (ty > 1) ty = 1;

  const i1 = i0 + 1;
  const j1 = j0 + 1;
  const f00 = field[j0 * g.nx + i0];
  const f10 = field[j0 * g.nx + i1];
  const f01 = field[j1 * g.nx + i0];
  const f11 = field[j1 * g.nx + i1];
  const bottom = f00 + (f10 - f00) * tx;
  const top = f01 + (f11 - f01) * tx;
  return bottom + (top - bottom) * ty;
}

/**
 * Row-major grid field to the `number[][]` the frozen `Shape.heatmap.grid`
 * expects, indexed `[row][col]` — i.e. `out[j][i]`.
 *
 * This is the single conversion point between the engine's flattened convention
 * and the renderer's nested one. Field modules never produce `number[][]`; every
 * heatmap goes through here, reading via the same `j * nx + i` arithmetic, so the
 * orientation cannot invert on the way out.
 */
export function gridToHeatmapRows(g: GridParams, field: ArrayLike<number>): number[][] {
  assertGridSized(g, field, 'gridToHeatmapRows field');
  const rows: number[][] = new Array(g.ny);
  for (let j = 0; j < g.ny; j++) {
    const row = new Array<number>(g.nx);
    const base = j * g.nx;
    for (let i = 0; i < g.nx; i++) row[i] = field[base + i];
    rows[j] = row;
  }
  return rows;
}

/** Min and max over a grid field, ignoring non-finite entries. */
export function gridExtent(field: ArrayLike<number>): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (let k = 0; k < field.length; k++) {
    const v = field[k];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { min, max };
}

/** True when every entry is finite — the cheap guard before handing a field to a renderer. */
export function gridIsFinite(field: ArrayLike<number>): boolean {
  for (let k = 0; k < field.length; k++) if (!Number.isFinite(field[k])) return false;
  return true;
}

/**
 * Central-difference gradient of a grid field, one-sided at the boundary.
 *
 * Writes into `gx`/`gy` (grid-sized, fully overwritten) so the per-frame path
 * allocates nothing. Component-separated to match `VectorFieldSample`.
 */
export function gridGradient(
  g: GridParams,
  field: ArrayLike<number>,
  gx: Float64Array,
  gy: Float64Array,
): void {
  assertGridSized(g, field, 'gridGradient field');
  const { nx, ny, dx, dy } = g;
  const inv2dx = 1 / (2 * dx);
  const inv2dy = 1 / (2 * dy);
  for (let j = 0; j < ny; j++) {
    const base = j * nx;
    for (let i = 0; i < nx; i++) {
      const k = base + i;
      gx[k] =
        i === 0
          ? (field[base + 1] - field[base]) / dx
          : i === nx - 1
            ? (field[base + nx - 1] - field[base + nx - 2]) / dx
            : (field[k + 1] - field[k - 1]) * inv2dx;
      gy[k] =
        j === 0
          ? (field[k + nx] - field[k]) / dy
          : j === ny - 1
            ? (field[k] - field[k - nx]) / dy
            : (field[k + nx] - field[k - nx]) * inv2dy;
    }
  }
}

/**
 * Marching squares: the polylines where `field` crosses `level`.
 *
 * Each returned array is a run of `[x, y]` world points. Segments come out
 * unordered and unjoined — one entry per crossed cell, two points each — which is
 * exactly what an equipotential renderer wants (it strokes them independently)
 * and deliberately not a stitched contour, because stitching needs a tolerance
 * and a tolerance needs a caller who knows the field's scale.
 *
 * The saddle case (two opposite corners inside, two outside) is resolved by the
 * cell-centre average, so the two branches separate the way the underlying field
 * actually does instead of picking an arbitrary diagonal.
 */
export function marchingSquares(
  g: GridParams,
  field: ArrayLike<number>,
  level: number,
): [number, number][][] {
  assertGridSized(g, field, 'marchingSquares field');
  const segments: [number, number][][] = [];
  const { nx, ny } = g;

  // Linear interpolation along a cell edge to the crossing point.
  const lerpX = (i0: number, j: number, v0: number, v1: number): [number, number] => {
    const t = (level - v0) / (v1 - v0);
    return [gridX(g, i0) + t * g.dx, gridY(g, j)];
  };
  const lerpY = (i: number, j0: number, v0: number, v1: number): [number, number] => {
    const t = (level - v0) / (v1 - v0);
    return [gridX(g, i), gridY(g, j0) + t * g.dy];
  };

  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const k = j * nx + i;
      const v00 = field[k];
      const v10 = field[k + 1];
      const v01 = field[k + nx];
      const v11 = field[k + nx + 1];
      if (!Number.isFinite(v00) || !Number.isFinite(v10) || !Number.isFinite(v01) || !Number.isFinite(v11)) {
        continue;
      }

      // Corner mask, bit 0 = (i,j), 1 = (i+1,j), 2 = (i+1,j+1), 3 = (i,j+1).
      let mask = 0;
      if (v00 > level) mask |= 1;
      if (v10 > level) mask |= 2;
      if (v11 > level) mask |= 4;
      if (v01 > level) mask |= 8;
      if (mask === 0 || mask === 15) continue;

      const bottom = () => lerpX(i, j, v00, v10);
      const right = () => lerpY(i + 1, j, v10, v11);
      const top = () => lerpX(i, j + 1, v01, v11);
      const left = () => lerpY(i, j, v00, v01);

      switch (mask) {
        case 1:
        case 14:
          segments.push([left(), bottom()]);
          break;
        case 2:
        case 13:
          segments.push([bottom(), right()]);
          break;
        case 3:
        case 12:
          segments.push([left(), right()]);
          break;
        case 4:
        case 11:
          segments.push([right(), top()]);
          break;
        case 6:
        case 9:
          segments.push([bottom(), top()]);
          break;
        case 8:
        case 7:
          segments.push([left(), top()]);
          break;
        case 5:
        case 10: {
          // Saddle. The centre value says which pair of corners is actually
          // connected; guessing splits the contour the wrong way across a dipole.
          const centre = 0.25 * (v00 + v10 + v01 + v11);
          const centreInside = centre > level;
          if ((mask === 5) === centreInside) {
            segments.push([left(), top()]);
            segments.push([bottom(), right()]);
          } else {
            segments.push([left(), bottom()]);
            segments.push([right(), top()]);
          }
          break;
        }
      }
    }
  }
  return segments;
}
