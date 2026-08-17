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

// All API calls require a valid Clerk JWT — no unauthenticated access
export async function fetchConcepts(token: string | null): Promise<ConceptMetadata[]> {
  const headers: HeadersInit = {};
  if (token) headers['Authorization'] = `Bearer ${token}`;
  const res = await fetch(`${API_BASE}/concepts`, { headers });
  if (!res.ok) throw new Error('Failed to fetch concepts');
  const data = await res.json();
  return data.concepts;
}

export async function fetchConceptSpec(id: string, token: string | null): Promise<ConceptSpec> {
  const headers: HeadersInit = {};
  if (token) headers['Authorization'] = `Bearer ${token}`;
  const res = await fetch(`${API_BASE}/concepts/${id}`, { headers });
  if (!res.ok) throw new Error(`Failed to fetch concept spec for ${id}`);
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

export interface AdminConfig {
  provider: string;
  model_id: string;
  has_api_key: boolean;
}

export async function checkIsAdmin(token: string | null): Promise<boolean> {
  const headers: HeadersInit = {};
  if (token) headers['Authorization'] = `Bearer ${token}`;
  
  try {
    const res = await fetch(`${API_BASE}/admin/check`, { headers });
    return res.ok;
  } catch (e) {
    return false;
  }
}

export async function getAdminConfig(token: string | null): Promise<AdminConfig> {
  const headers: HeadersInit = {};
  if (token) headers['Authorization'] = `Bearer ${token}`;
  
  const res = await fetch(`${API_BASE}/admin/config`, { headers });
  if (!res.ok) throw new Error('Failed to fetch admin config');
  return res.json();
}

export async function updateAdminConfig(
  provider: string, 
  model_id: string, 
  api_key: string, 
  token: string | null
): Promise<{ status: string, message: string }> {
  const headers: HeadersInit = { 'Content-Type': 'application/json' };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}/admin/config`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ provider, model_id, api_key }),
  });
  if (!res.ok) throw new Error('Failed to update admin config');
  return res.json();
}
