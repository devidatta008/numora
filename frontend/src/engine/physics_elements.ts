/**
 * Numora — Intelligent physics_elements
 *
 * This module interprets AI-generated RenderInstructions and converts them
 * into actual Shape objects for the Canvas2DRenderer. It dynamically evaluates
 * math formulas (like "mass1 * 9.8") embedded in the AI's JSON output.
 */

import type { Shape } from '../types/conceptSpec';
import { evaluate, evaluateOverRange } from './solvers/symbolic/evaluator';

export interface RenderInstructions {
  type: string;
  elements?: any[];
  coordinate_system?: {
    x_range?: [number, number];
    y_range?: [number, number];
    origin?: string;
  };
  background?: string;
  [key: string]: any;
}

export interface RenderResult {
  shapes: Shape[];
  bounds: [number, number, number, number];
  background?: string;
}

/**
 * Deep evaluate: recursively traverse the AI's element properties and evaluate
 * any strings as math formulas (e.g. `center: ["x0 + t*vx", "y0"]`).
 */
function safeEval(val: any, params: Record<string, number>): any {
  if (typeof val === 'number') return val;
  if (typeof val === 'string') {
    const num = parseFloat(val);
    // If it's a pure number string, return the number
    if (!isNaN(num) && num.toString() === val.trim()) return num;
    
    // Try to evaluate as a formula
    const evaluated = evaluate(val, params);
    if (Number.isFinite(evaluated)) return evaluated;
    
    // Fallback (e.g., color strings like "#ff0000" or raw text)
    return val;
  }
  if (Array.isArray(val)) {
    return val.map(v => safeEval(v, params));
  }
  if (typeof val === 'object' && val !== null) {
    const obj: any = {};
    for (const k of Object.keys(val)) {
      obj[k] = safeEval(val[k], params);
    }
    return obj;
  }
  return val;
}

function safeEvalNumber(val: any, params: Record<string, number>, fallback: number = 0): number {
  if (typeof val === 'number') return Number.isFinite(val) ? val : fallback;
  if (typeof val === 'string') {
    const num = parseFloat(val);
    if (!isNaN(num) && num.toString() === val.trim()) return num;
    const evaluated = evaluate(val, params);
    if (Number.isFinite(evaluated)) return evaluated;
  }
  return fallback;
}

function safeEvalCoord(val: any, params: Record<string, number>): [number, number] {
  if (Array.isArray(val) && val.length === 2) {
    return [safeEvalNumber(val[0], params), safeEvalNumber(val[1], params)];
  }
  return [0, 0];
}

/**
 * renderAllElements — interprets a RenderInstructions object and
 * produces a list of renderable shapes for the SimulationPlayer canvas.
 */
export function renderAllElements(
  instructions: RenderInstructions,
  params: Record<string, number>,
  t: number
): RenderResult {
  const evalParams = { ...params, t, time: t };
  const shapes: Shape[] = [];
  
  const rawBounds = instructions.coordinate_system;
  let bounds: [number, number, number, number] = [-50, -50, 50, 50];
  
  if (rawBounds && rawBounds.x_range && rawBounds.y_range) {
    bounds = [
      rawBounds.x_range[0],
      rawBounds.y_range[0],
      rawBounds.x_range[1],
      rawBounds.y_range[1]
    ];
  }

  for (const el of (instructions.elements || [])) {
    let kind = el.type || el.kind || el.shape || el.object;
    
    // Map AI domain terms to standard geometry
    if (kind === 'mass' || kind === 'point_mass' || kind === 'particle') kind = 'circle';
    if (kind === 'spring' || kind === 'rod' || kind === 'string') kind = 'line';
    if (kind === 'box' || kind === 'block') kind = 'rect';
    if (kind === 'label') kind = 'text';
    if (kind === 'plot') kind = 'path';

    // Auto-detect by properties if kind is still unknown
    if (!['circle', 'point', 'line', 'rect', 'text', 'path', 'function'].includes(kind)) {
      if (el.from && el.to) kind = 'line';
      else if (el.center && (el.r || el.radius)) kind = 'circle';
      else if (el.origin && el.size) kind = 'rect';
      else if (el.text || el.label) kind = 'text';
      else if (el.formula || el.points) kind = 'path';
      else if (el.center || el.at) kind = 'circle'; // Last resort
    }

    const style = el.style || {};
    
    try {
      if (kind === 'circle' || kind === 'point') {
        const center = safeEvalCoord(el.center || el.at || [0, 0], evalParams);
        const r = safeEvalNumber(el.r || el.radius || 2, evalParams);
        shapes.push({ kind: 'circle', center, r, style });
      } 
      else if (kind === 'line') {
        const from = safeEvalCoord(el.from || el.start || [0, 0], evalParams);
        const to = safeEvalCoord(el.to || el.end || [0, 0], evalParams);
        shapes.push({ kind: 'line', from, to, style });
      } 
      else if (kind === 'rect') {
        const origin = safeEvalCoord(el.origin || el.pos || [0, 0], evalParams);
        const size = safeEvalCoord(el.size || [10, 10], evalParams);
        shapes.push({ kind: 'rect', origin, size, style });
      } 
      else if (kind === 'text') {
        const at = safeEval(el.at || el.center || [0, 0], evalParams);
        let textStr = el.text || el.label || '';
        
        // Allow templating in text: "Mass: {m1} kg"
        if (typeof textStr === 'string' && textStr.includes('{')) {
          textStr = textStr.replace(/{([^}]+)}/g, (_, expr) => {
            const val = evaluate(expr, evalParams);
            return Number.isFinite(val) ? val.toFixed(2) : expr;
          });
        }
        shapes.push({ kind: 'text', at, text: textStr, style });
      } 
      else if (kind === 'path' || kind === 'function') {
        if (el.formula) {
          const xVar = el.x_var || 'x';
          const xrange = el.x_range || [bounds[0], bounds[2]];
          const { x, y } = evaluateOverRange(el.formula, xVar, xrange[0], xrange[1], el.num_points || 150, evalParams);
          const points = x.map((xi, i) => [xi, y[i]] as [number, number]);
          shapes.push({ kind: 'path', points, style });
        } else if (el.points) {
          shapes.push({ kind: 'path', points: safeEval(el.points, evalParams), style });
        }
      }
    } catch (e) {
      // Gracefully ignore element if evaluation throws
      console.warn('Failed to parse AI element:', el, e);
    }
  }

  return {
    shapes,
    bounds,
    background: instructions.background || '#0a0e17'
  };
}
