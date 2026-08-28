/**
 * N-body state → 2D shapes.
 *
 * The solver stores positions with a stride of 3 even for planar problems, so the
 * projection here is "drop z", not a real camera.
 */

import type { Shape } from '../../../types/conceptSpec';
import type { ParticleState } from '../../solvers/particle/nbody';

export interface Points2DOptions {
  /**
   * World-space radius of a unit-mass particle. Radius goes as mass^(1/3) — the
   * physical scaling for constant density — so a star 1000× heavier than a planet
   * draws 10× wider rather than 1000×, which would fill the frame.
   */
  radiusScale?: number;
  /** Lower bound on radius, in world units, so a light body stays visible. */
  minRadius?: number;
  fill?: string;
}

export function renderPoints2D(state: ParticleState, options: Points2DOptions = {}): Shape[] {
  const { radiusScale = 1, minRadius = 0, fill = '#3b82f6' } = options;
  const shapes: Shape[] = [];

  for (let i = 0; i < state.count; i++) {
    const x = state.positions[i * 3];
    const y = state.positions[i * 3 + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;

    const m = state.masses[i];
    const r = Math.max(
      minRadius,
      radiusScale * Math.cbrt(Number.isFinite(m) && m > 0 ? m : 1),
    );

    shapes.push({ kind: 'circle', center: [x, y], r, style: { fill } });
  }

  return shapes;
}
