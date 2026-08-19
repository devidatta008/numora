export interface ParticleState {
  positions: Float64Array; // [x1, y1, z1, x2, y2, z2, ...]
  velocities: Float64Array;
  masses: Float64Array;
  count: number;
}

export class NBodySolver {
  constructor(_config: { G?: number; integrator?: 'euler' | 'leapfrog' | 'verlet' | 'rk4' }) {
    // G = _config.G ?? 6.674e-11  — reserved for full implementation
    // integrator = _config.integrator ?? 'leapfrog'
  }

  public step(state: ParticleState, _dt: number): ParticleState {
    // Stub: compute forces and integrate
    return state; // Returns updated state
  }

  public getRenderableState(state: ParticleState) {
    // Stub: return mapping for renderer
    return state;
  }
}
