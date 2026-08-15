import type { ConceptSpec } from './types/conceptSpec';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

export interface ConceptMetadata {
  id: string;
  title: string;
  domain: string;
  difficulty: string;
  short_description: string;
  tags: string[];
}

export async function fetchConcepts(): Promise<ConceptMetadata[]> {
  const res = await fetch(`${API_BASE}/concepts`);
  if (!res.ok) {
    throw new Error('Failed to fetch concepts');
  }
  const data = await res.json();
  return data.concepts;
}

export async function fetchConceptSpec(id: string): Promise<ConceptSpec> {
  const res = await fetch(`${API_BASE}/concepts/${id}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch concept spec for ${id}`);
  }
  return res.json();
}

export interface ResolveResponse {
  status: 'matched' | 'generate';
  concept_id?: string;
  similarity?: number;
  message?: string;
}

export async function resolveQuery(query: string, token: string | null): Promise<ResolveResponse> {
  const headers: HeadersInit = { 'Content-Type': 'application/json' };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  
  const res = await fetch(`${API_BASE}/resolve`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error('Resolve failed');
  return res.json();
}

export async function extractParams(conceptId: string, query: string, token: string | null): Promise<Record<string, number | string>> {
  const headers: HeadersInit = { 'Content-Type': 'application/json' };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}/concepts/${conceptId}/extract-params`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error('Extract params failed');
  const data = await res.json();
  return data.overrides || {};
}

export async function generateConcept(query: string, token: string | null): Promise<ConceptSpec> {
  const headers: HeadersInit = { 'Content-Type': 'application/json' };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}/generate`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ query }),
  });
  if (!res.ok) {
    let errorMsg = `Server returned ${res.status}`;
    try {
      const errorData = await res.json();
      if (errorData.detail) {
        const detailStr = String(errorData.detail);
        if (detailStr.includes('json_validate_failed') || detailStr.includes('Failed to generate JSON')) {
          errorMsg = "The AI failed to generate a valid simulation. Please try rephrasing your search.";
        } else {
          errorMsg = detailStr.length > 150 ? detailStr.substring(0, 150) + "..." : detailStr;
        }
      }
    } catch (e) {
      errorMsg = "An unknown error occurred during generation.";
    }
    throw new Error(errorMsg);
  }
  const data = await res.json();
  return data.concept;
}
