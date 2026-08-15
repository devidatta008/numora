/**
 * Numora — Frontend Schema Validator
 *
 * Uses ajv to validate Concept Specs against the shared JSON Schema.
 * Used in development tooling and when loading specs at runtime.
 */

import Ajv from 'ajv';
import type { ConceptSpec } from '../types/conceptSpec';

// Import the schema — Vite handles JSON imports natively
import conceptSpecSchema from '../../../shared/conceptSpec.schema.json';

const ajv = new Ajv({ allErrors: true, verbose: true });
const validate = ajv.compile(conceptSpecSchema);

export interface ValidationResult {
  valid: boolean;
  errors: string[];
}

/**
 * Validate a Concept Spec object against the shared schema.
 */
export function validateConceptSpec(spec: unknown): ValidationResult {
  const valid = validate(spec);

  if (valid) {
    return { valid: true, errors: [] };
  }

  const errors = (validate.errors ?? []).map((err) => {
    const path = err.instancePath || '(root)';
    return `${path}: ${err.message}`;
  });

  return { valid: false, errors };
}

/**
 * Type-safe loader: validate and cast to ConceptSpec.
 * Throws if the spec is invalid.
 */
export function loadConceptSpec(raw: unknown): ConceptSpec {
  const result = validateConceptSpec(raw);
  if (!result.valid) {
    throw new Error(
      `Invalid Concept Spec:\n${result.errors.join('\n')}`
    );
  }
  return raw as ConceptSpec;
}
