export interface ParticleState {
  positions: Float64Array; // [x1, y1, z1, x2, y2, z2, ...]
  velocities: Float64Array;
  masses: Float64Array;
  count: number;
}

export class NBodySolver {
  private G: number;
  private integrator: 'euler' | 'leapfrog' | 'verlet' | 'rk4';

  constructor(config: { G?: number; integrator?: 'euler' | 'leapfrog' | 'verlet' | 'rk4' }) {
    this.G = config.G || 1.0;
    this.integrator = config.integrator || 'leapfrog';
  }

  public step(state: ParticleState, dt: number): ParticleState {
    // Stub: compute forces and integrate
    return state; // Returns updated state
  }

  public getRenderableState(state: ParticleState) {
    // Stub: return mapping for renderer
    return state;
  }
}
