/**
 * Numora — Derivative as Slope Scene Module
 *
 * Computes a PlotFrame for the "Derivative as Instantaneous Slope" concept.
 *
 * Visual elements (per the Concept Spec's render.layers):
 *  1. function_curve — the base function f(x)
 *  2. secant_line — the line connecting (x0, f(x0)) to (x0+h, f(x0+h))
 *  3. tangent_line_ghost — dashed line showing the true tangent at x0
 *
 * All physics/math is analytic.
 */

import type { PlotFrame, PlotSceneModule, PlotSeries, PlotAnnotation } from '../types/conceptSpec';

// ─── Math Helpers ─────────────────────────────────────────────────────────────

type MathFn = (x: number) => number;

const FUNCTIONS: Record<string, { f: MathFn; df: MathFn }> = {
  'x^2': {
    f: (x) => x * x,
    df: (x) => 2 * x,
  },
  'sin(x)': {
    f: (x) => Math.sin(x),
    df: (x) => Math.cos(x),
  },
  'e^x': {
    f: (x) => Math.exp(x),
    df: (x) => Math.exp(x),
  },
  '1/x': {
    f: (x) => 1 / x,
    df: (x) => -1 / (x * x),
  },
};

// ─── Scene Module ─────────────────────────────────────────────────────────────

export const functionSecantTangentScene: PlotSceneModule = {
  computePlot(params: Record<string, number | string>, _t: number): PlotFrame {
    const x0 = params.x0 as number;
    const h = params.h as number;
    const fnName = params.function_choice as string;

    const { f, df } = FUNCTIONS[fnName] ?? FUNCTIONS['x^2'];

    // ── Compute Bounds ──────────────────────────────────────────────────
    // Keep the bounds reasonably centered around x0, but fixed enough
    // to provide context.
    const xMin = -5;
    const xMax = 5;
    const yMin = -5;
    const yMax = 10;

    // Generate points for the function curve
    const xVals: number[] = [];
    const yVals: number[] = [];
    const steps = 200;
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (i / steps) * (xMax - xMin);
      xVals.push(x);
      yVals.push(f(x));
    }

    const series: PlotSeries[] = [
      {
        x: xVals,
        y: yVals,
        label: 'f(x)',
        style: { color: '#60a5fa', lineWidth: 2 },
      },
    ];

    // ── Secant Line ─────────────────────────────────────────────────────
    const x1 = x0 + h;
    const y0 = f(x0);
    const y1 = f(x1);
    
    // slope of secant
    const m_sec = (y1 - y0) / h;
    
    // Line equation: y - y0 = m_sec * (x - x0)
    // Find points at xMin and xMax to draw a full line
    const secY_at_xMin = m_sec * (xMin - x0) + y0;
    const secY_at_xMax = m_sec * (xMax - x0) + y0;

    series.push({
      x: [xMin, xMax],
      y: [secY_at_xMin, secY_at_xMax],
      label: 'Secant',
      style: { color: '#f97316', lineWidth: 2 },
    });

    // ── Tangent Line (Ghost) ────────────────────────────────────────────
    const m_tan = df(x0);
    const tanY_at_xMin = m_tan * (xMin - x0) + y0;
    const tanY_at_xMax = m_tan * (xMax - x0) + y0;

    series.push({
      x: [xMin, xMax],
      y: [tanY_at_xMin, tanY_at_xMax],
      label: 'Tangent',
      style: { color: '#34d399', lineWidth: 1.5, lineDash: [5, 5] },
    });

    // ── Annotations ─────────────────────────────────────────────────────
    const annotations: PlotAnnotation[] = [
      // Base point (x0, f(x0))
      {
        type: 'point',
        x: x0,
        y: y0,
        label: '(x₀, f(x₀))',
        style: { stroke: '#34d399' }, // Greenish, matches tangent
      },
      // Second point (x0+h, f(x0+h))
      {
        type: 'point',
        x: x1,
        y: y1,
        label: '(x₀+h, f(x₀+h))',
        style: { stroke: '#f97316' }, // Orange, matches secant
      },
    ];

    return {
      xRange: [xMin, xMax],
      yRange: [yMin, yMax],
      xLabel: 'x',
      yLabel: 'f(x)',
      series,
      annotations,
    };
  },
};

/**
 * Compute derived quantities for the derivative concept.
 */
export function computeDerivativeDerived(params: Record<string, number | string>): Record<string, number | string> {
  const x0 = params.x0 as number;
  const h = params.h as number;
  const fnName = params.function_choice as string;

  const { f, df } = FUNCTIONS[fnName] ?? FUNCTIONS['x^2'];
  
  const y0 = f(x0);
  const y1 = f(x0 + h);

  const secantSlope = (y1 - y0) / h;
  const exactDerivative = df(x0);

  // Return strings for display formatting if needed, but numbers are fine too
  return {
    secant_slope: secantSlope.toFixed(4),
    derivative_value: exactDerivative.toFixed(4),
  };
}
