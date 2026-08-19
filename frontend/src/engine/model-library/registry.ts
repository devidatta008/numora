// Stub for Model Registry

export interface ModelEntry {
  id: string;
  domain: string;
  paradigm: string;
  equation_latex?: string;
  state_shape: Record<string, string>;
  solver_module: string;
  renderer_module: string;
  default_params: Record<string, number>;
  integrator: string;
  stability_notes?: string;
}

export class ModelRegistry {
  private static models: Map<string, ModelEntry> = new Map();

  static register(model: ModelEntry) {
    this.models.set(model.id, model);
  }

  static get(id: string): ModelEntry | undefined {
    return this.models.get(id);
  }

  static search(query: string): ModelEntry[] {
    const results: ModelEntry[] = [];
    const lowerQuery = query.toLowerCase();
    for (const model of this.models.values()) {
      if (model.id.toLowerCase().includes(lowerQuery) || model.domain.includes(lowerQuery)) {
        results.push(model);
      }
    }
    return results;
  }
}
