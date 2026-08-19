import routingTable from './routing-table.json';

export interface RouteMatch {
  concept: string;
  paradigm: string;
  integrator: string;
  renderer: string;
  exactMatch: boolean;
}

/**
 * Resolves a natural language concept or a Concept Spec domain to a specific simulation paradigm.
 */
export class DomainRouter {
  /**
   * Matches a given concept to the routing table.
   * If exact match isn't found, falls back to a nearest neighbor or default approach.
   */
  static routeConcept(conceptName: string): RouteMatch {
    const normalizedQuery = conceptName.toLowerCase().trim();

    // Try exact match
    const exact = routingTable.find(
      (entry) => entry.concept.toLowerCase() === normalizedQuery
    );

    if (exact) {
      return { ...exact, exactMatch: true };
    }

    // Try partial match (nearest neighbor)
    const partial = routingTable.find((entry) =>
      entry.concept.toLowerCase().includes(normalizedQuery) ||
      normalizedQuery.includes(entry.concept.toLowerCase())
    );

    if (partial) {
      return { ...partial, exactMatch: false };
    }

    // Default fallback if no match is found
    return {
      concept: conceptName,
      paradigm: 'symbolic',
      integrator: 'closed-form',
      renderer: 'function_plot',
      exactMatch: false,
    };
  }
}
