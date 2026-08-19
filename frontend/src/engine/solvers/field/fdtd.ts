export interface FieldState {
  gridDimensions: [number, number];
  spacing: [number, number];
  fieldValues: Float32Array; // Electric field, pressure, etc.
}

export class FDTDSolver {
  private c: number;

  constructor(config: { c?: number }) {
    this.c = config.c || 1.0;
  }

  public step(state: FieldState, dt: number): FieldState {
    // Stub: update field grid using Finite-Difference Time-Domain
    return state;
  }

  public getRenderableState(state: FieldState) {
    // Stub: return mapping for renderer (e.g. heatmap)
    return state;
  }
}
