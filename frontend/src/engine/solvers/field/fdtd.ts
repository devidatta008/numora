/**
 * Deprecated. `waves2d.ts` is the real FDTD solver.
 *
 * This module was a stub: `FDTDSolver.step` returned its input unchanged, so any
 * scene wired to it rendered a permanently frozen field. It survives only because
 * `renderers/field/vector_field.ts` imports `FieldState` from here, and breaking
 * that import is a bigger change than this file deserves.
 *
 * `FieldState` is kept at its original shape so existing type annotations still
 * resolve, but nothing in the engine produces one any more. New code takes
 * `Wave2DState` and the shared `GridParams`, which carry the domain bounds that
 * `FieldState`'s `spacing` pair leaves implicit — you cannot recover world
 * coordinates from `gridDimensions` and `spacing` alone without also assuming an
 * origin, and different call sites assumed different ones.
 *
 * Migration: `makeWave2D({ grid: makeGrid(nx, ny, xMin, xMax, yMin, yMax) })`,
 * then `Wave2DSolver.step`. `fieldStateFromWave2D` bridges an existing renderer.
 */

import {
  type Wave2DState,
  makeWave2D,
  makeGrid,
  Wave2DSolver,
  wave2dHeatmap,
} from './waves2d';

export { Wave2DSolver, makeWave2D, makeGrid, wave2dHeatmap };
export type { Wave2DState };

/**
 * @deprecated Use `Wave2DState` with its `GridParams`. Retained for
 * `renderers/field/vector_field.ts`, which still annotates against it.
 */
export interface FieldState {
  gridDimensions: [number, number];
  spacing: [number, number];
  fieldValues: Float32Array; // Electric field, pressure, etc.
}

/**
 * Project a `Wave2DState` down onto the legacy `FieldState`.
 *
 * Lossy on purpose: the domain origin and the previous time level are dropped,
 * and `Float64Array` values are narrowed to `Float32Array`. Fine for a renderer
 * that only wants magnitudes to colour; not something to round-trip a simulation
 * through.
 */
export function fieldStateFromWave2D(state: Wave2DState): FieldState {
  const { grid } = state;
  const fieldValues = new Float32Array(state.u.length);
  fieldValues.set(state.u);
  return {
    gridDimensions: [grid.nx, grid.ny],
    spacing: [grid.dx, grid.dy],
    fieldValues,
  };
}

/**
 * @deprecated Non-functional stub kept so an old import does not become a build
 * error. `step` throws rather than returning the state unchanged: a solver that
 * silently does nothing reads as "the physics is boring here", which is exactly
 * the failure this replacement exists to end.
 */
export class FDTDSolver {
  constructor(_config: { c?: number } = {}) {}

  step(_state: FieldState, _dt: number): FieldState {
    throw new Error(
      'FDTDSolver was a stub and has been removed. Use Wave2DSolver from solvers/field/waves2d.ts.',
    );
  }

  getRenderableState(_state: FieldState): never {
    throw new Error(
      'FDTDSolver was a stub and has been removed. Use wave2dHeatmap from solvers/field/waves2d.ts.',
    );
  }
}
