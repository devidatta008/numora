export interface FieldState {
  gridDimensions: [number, number];
  spacing: [number, number];
  fieldValues: Float32Array; // Electric field, pressure, etc.
}

export class FDTDSolver {
  constructor(_config: { c?: number }) {
    // c = _config.c ?? 1.0  — reserved for full implementation
  }

  public step(state: FieldState, _dt: number): FieldState {
    // Stub: update field grid using Finite-Difference Time-Domain
    return state;
  }

  public getRenderableState(state: FieldState) {
    // Stub: return mapping for renderer (e.g. heatmap)
    return state;
  }
}
