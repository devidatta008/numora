import type { Shape } from '../../../types/conceptSpec';
import type { ParticleState } from '../../solvers/particle/nbody';

export function renderPoints2D(state: ParticleState): Shape[] {
  const shapes: Shape[] = [];
  for (let i = 0; i < state.count; i++) {
    const x = state.positions[i * 3];
    const y = state.positions[i * 3 + 1];
    shapes.push({
      kind: 'circle',
      at: [x, y],
      radius: Math.max(2, Math.sqrt(state.masses[i])),
      style: { fill: '#3b82f6' }
    } as any);
  }
  return shapes;
}
