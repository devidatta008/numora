/**
 * Numora — Physics Elements Library
 *
 * Reusable, physics-correct rendering primitives. Each function takes
 * physical parameters and returns an array of Shapes (the FrameDescription
 * shape language) that accurately represent the phenomenon.
 *
 * These are the building blocks the intelligent generic scene uses
 * to render AI-generated concepts without hand-written scene modules.
 *
 * Supported element types:
 *  - function_curve: y = f(x) plot within a canvas scene
 *  - interference_pattern: 2D intensity heatmap (YDSE, single slit, etc.)
 *  - trajectory: RK4-integrated particle path with velocity vector
 *  - waveform: propagating wave with optional animation
 *  - vector_field: arrow plots for force/velocity fields
 *  - field_lines: streamlines from sources/sinks
 *  - histogram: bar chart for probability/statistics
 *  - geometric: points, lines, angles, circles with labels
 *  - static_shape: arbitrary static Shape passthrough
 *  - annotation: text labels, dimension lines, markers
 */

import type { Shape } from '../types/conceptSpec';
import { evaluate, evaluateOverRange, evaluateOver2DGrid } from './formulaEvaluator';

// ─── Type Definitions for Render Instructions ────────────────────────────────

export interface RenderInstructionElement {
  type: string;
  [key: string]: any;
}

export interface CoordinateSystem {
  x_range: [number, number];
  y_range: [number, number];
  x_label?: string;
  y_label?: string;
}

export interface RenderInstructions {
  type: 'canvas_2d' | 'plot';
  coordinate_system: CoordinateSystem;
  background?: string;
  elements: RenderInstructionElement[];
}

// ─── Color Utilities ─────────────────────────────────────────────────────────

function wavelengthToRGB(wavelength: number): string {
  let r = 0, g = 0, b = 0;
  if (wavelength >= 380 && wavelength < 440) {
    r = -(wavelength - 440) / (440 - 380); b = 1;
  } else if (wavelength >= 440 && wavelength < 490) {
    g = (wavelength - 440) / (490 - 440); b = 1;
  } else if (wavelength >= 490 && wavelength < 510) {
    g = 1; b = -(wavelength - 510) / (510 - 490);
  } else if (wavelength >= 510 && wavelength < 580) {
    r = (wavelength - 510) / (580 - 510); g = 1;
  } else if (wavelength >= 580 && wavelength < 645) {
    r = 1; g = -(wavelength - 645) / (645 - 580);
  } else if (wavelength >= 645 && wavelength <= 750) {
    r = 1;
  }
  let factor = 1.0;
  if (wavelength >= 380 && wavelength < 420) {
    factor = 0.3 + 0.7 * (wavelength - 380) / (420 - 380);
  } else if (wavelength >= 700 && wavelength <= 750) {
    factor = 0.3 + 0.7 * (750 - wavelength) / (750 - 700);
  }
  return `rgb(${Math.round(r * factor * 255)},${Math.round(g * factor * 255)},${Math.round(b * factor * 255)})`;
}

const PALETTE = [
  '#60a5fa', '#f97316', '#34d399', '#f472b6', '#a78bfa',
  '#fbbf24', '#22d3ee', '#fb923c', '#a3e635', '#e879f9',
];

function getColor(index: number, alpha: number = 1): string {
  const hex = PALETTE[index % PALETTE.length];
  if (alpha === 1) return hex;
  // Convert hex to rgba
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// ─── Element Renderers ───────────────────────────────────────────────────────

function evalBound(val: any, params: Record<string, number>): number {
  if (typeof val === 'number') return val;
  if (typeof val === 'string') {
    const res = evaluate(val, params);
    return Number.isFinite(res) ? res : 0;
  }
  return Number(val) || 0;
}

/**
 * Render a function curve: y = f(x) evaluated over a range.
 */
export function renderFunctionCurve(
  element: RenderInstructionElement,
  params: Record<string, number>,
  coordSys: CoordinateSystem,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];
  const formula = element.formula as string;
  const xVar = element.x_var || 'x';
  const xRange = element.x_range || coordSys.x_range;
  const numPoints = element.num_points || 300;
  const style = element.style || {};

  // Resolve variable mappings: element.variables maps formula vars → param IDs
  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const xMin = evalBound(xRange[0], resolvedParams);
  const xMax = evalBound(xRange[1], resolvedParams);

  const { x, y } = evaluateOverRange(
    formula, xVar, xMin, xMax, numPoints, resolvedParams
  );

  if (x.length < 2) return shapes;

  const points: [number, number][] = x.map((xi, i) => [xi, y[i]]);

  // Resolve stroke color
  let strokeColor = style.stroke || getColor(colorIndex);
  if (strokeColor === 'wavelength_color' && params.wavelength) {
    strokeColor = wavelengthToRGB(params.wavelength);
  }

  shapes.push({
    kind: 'path',
    points,
    style: {
      stroke: strokeColor,
      lineWidth: style.lineWidth || 2.5,
      ...(style.lineDash ? { lineDash: style.lineDash } : {}),
    },
  });

  // Optional label
  if (element.label) {
    const midIdx = Math.floor(points.length * 0.8);
    if (midIdx < points.length) {
      shapes.push({
        kind: 'text',
        at: [points[midIdx][0] + 1, points[midIdx][1] + 1],
        text: element.label,
        style: { fill: strokeColor, font: '12px "Inter", sans-serif' },
      });
    }
  }

  return shapes;
}

/**
 * Render an interference pattern as a heatmap.
 * Used for YDSE, single slit, diffraction grating simulations.
 */
export function renderInterferencePattern(
  element: RenderInstructionElement,
  params: Record<string, number>,
  coordSys: CoordinateSystem,
): Shape[] {
  const shapes: Shape[] = [];
  const formula = element.formula as string;
  const xVar = element.x_var || 'x';
  const yVar = element.y_var || 'y';
  const bounds = element.bounds || [coordSys.x_range, coordSys.y_range];
  const resolution = element.resolution || [80, 80];

  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const xMin = evalBound(bounds[0][0], resolvedParams);
  const xMax = evalBound(bounds[0][1], resolvedParams);
  const yMin = evalBound(bounds[1][0], resolvedParams);
  const yMax = evalBound(bounds[1][1], resolvedParams);

  const grid = evaluateOver2DGrid(
    formula, xVar, yVar,
    [xMin, xMax],
    [yMin, yMax],
    resolution as [number, number],
    resolvedParams,
  );

  if (grid.length === 0) return shapes;

  shapes.push({
    kind: 'heatmap',
    grid,
    bounds: [xMin, yMin, xMax, yMax],
    colormap: element.colormap || 'viridis',
  });

  return shapes;
}

/**
 * Render a particle trajectory using RK4 integration.
 */
export function renderTrajectory(
  element: RenderInstructionElement,
  params: Record<string, number>,
  t: number,
  coordSys: CoordinateSystem,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];

  // Resolve params
  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  // Extract motion formulas
  const xFormula = element.x_formula as string; // x(t) or dx/dt
  const yFormula = element.y_formula as string; // y(t) or dy/dt
  const tVar = element.t_var || 't';
  const tMax = evalBound(element.t_max || 10, resolvedParams);
  const dt = element.dt || 0.02;
  const numSteps = Math.min(Math.ceil(tMax / dt), 5000);

  // If formulas are position-based: x(t), y(t) — direct evaluation
  if (element.parametric) {
    const pathPoints: [number, number][] = [];
    let currentPos: [number, number] = [0, 0];

    for (let i = 0; i <= numSteps; i++) {
      const tVal = i * dt;
      const evalParams = { ...resolvedParams, [tVar]: tVal };
      const px = evaluate(xFormula, evalParams);
      const py = evaluate(yFormula, evalParams);

      if (Number.isFinite(px) && Number.isFinite(py)) {
        pathPoints.push([px, py]);
        if (tVal <= t) {
          currentPos = [px, py];
        }
      }

      // Stop if below ground (y < min y of coordinate system)
      if (py < coordSys.y_range[0]) break;
    }

    // Draw full trajectory (ghost)
    if (pathPoints.length >= 2) {
      shapes.push({
        kind: 'path',
        points: pathPoints,
        style: {
          stroke: getColor(colorIndex, 0.35),
          lineWidth: 2,
          lineDash: [5, 5],
        },
      });
    }

    // Draw current position
    const dotColor = element.dot_color || getColor(colorIndex);
    shapes.push({
      kind: 'circle',
      center: currentPos,
      r: element.dot_radius || 1.5,
      style: { fill: dotColor, stroke: dotColor },
    });

    // Trail up to current time
    const trailPoints = pathPoints.filter((_, i) => i * dt <= t);
    if (trailPoints.length >= 2) {
      shapes.push({
        kind: 'path',
        points: trailPoints,
        style: {
          stroke: getColor(colorIndex, 0.8),
          lineWidth: 2.5,
        },
      });
    }
  } else {
    // ODE-based: formulas are acceleration/derivatives
    // Simple Euler for now (RK4 is available via engine/rk4.ts)
    const ax_formula = element.ax_formula || '0';
    const ay_formula = element.ay_formula || '-9.81';
    const v0x = evaluate(element.v0x_formula || '0', resolvedParams);
    const v0y = evaluate(element.v0y_formula || '0', resolvedParams);
    const x0 = evaluate(element.x0_formula || '0', resolvedParams);
    const y0 = evaluate(element.y0_formula || '0', resolvedParams);

    const pathPoints: [number, number][] = [];
    let x = x0, y = y0, vx = v0x, vy = v0y;
    let currentPos: [number, number] = [x0, y0];
    let currentVel: [number, number] = [vx, vy];

    for (let i = 0; i <= numSteps; i++) {
      const tVal = i * dt;

      if (Number.isFinite(x) && Number.isFinite(y)) {
        pathPoints.push([x, y]);
        if (tVal <= t) {
          currentPos = [x, y];
          currentVel = [vx, vy];
        }
      }

      // Stop if below ground
      if (y < coordSys.y_range[0] && vy < 0 && i > 0) break;

      const accelParams = { ...resolvedParams, x, y, vx, vy, [tVar]: tVal };
      const ax = evaluate(ax_formula, accelParams);
      const ay = evaluate(ay_formula, accelParams);

      vx += ax * dt;
      vy += ay * dt;
      x += vx * dt;
      y += vy * dt;
    }

    // Draw full trajectory (ghost)
    if (pathPoints.length >= 2) {
      shapes.push({
        kind: 'path',
        points: pathPoints,
        style: {
          stroke: getColor(colorIndex, 0.35),
          lineWidth: 2,
          lineDash: [5, 5],
        },
      });
    }

    // Draw current position
    shapes.push({
      kind: 'circle',
      center: currentPos,
      r: element.dot_radius || 1.5,
      style: { fill: '#fbbf24', stroke: '#d97706', lineWidth: 1 },
    });

    // Velocity vector
    const vScale = element.velocity_scale || 0.2;
    if (Math.abs(currentVel[0]) > 0.01 || Math.abs(currentVel[1]) > 0.01) {
      shapes.push({
        kind: 'line',
        from: currentPos,
        to: [currentPos[0] + currentVel[0] * vScale, currentPos[1] + currentVel[1] * vScale],
        style: { stroke: '#f87171', lineWidth: 1.5 },
      });
    }

    // Trail
    const trailPoints = pathPoints.filter((_, i) => i * dt <= t);
    if (trailPoints.length >= 2) {
      shapes.push({
        kind: 'path',
        points: trailPoints,
        style: {
          stroke: getColor(colorIndex, 0.8),
          lineWidth: 2.5,
        },
      });
    }
  }

  return shapes;
}

/**
 * Render a propagating wave (sine, cosine, square, etc.)
 */
export function renderWaveform(
  element: RenderInstructionElement,
  params: Record<string, number>,
  t: number,
  coordSys: CoordinateSystem,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];
  const formula = element.formula as string;
  const xVar = element.x_var || 'x';
  const tVar = element.t_var || 't';
  const xRange = element.x_range || coordSys.x_range;
  const numPoints = element.num_points || 400;

  const resolvedParams: Record<string, number> = { ...params, [tVar]: t };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const xMin = evalBound(xRange[0], resolvedParams);
  const xMax = evalBound(xRange[1], resolvedParams);

  const { x, y } = evaluateOverRange(
    formula, xVar, xMin, xMax, numPoints,
    { ...resolvedParams, [tVar]: t }
  );

  if (x.length < 2) return shapes;

  const points: [number, number][] = x.map((xi, i) => [xi, y[i]]);

  let strokeColor = element.style?.stroke || getColor(colorIndex);
  if (strokeColor === 'wavelength_color' && params.wavelength) {
    strokeColor = wavelengthToRGB(params.wavelength);
  }

  shapes.push({
    kind: 'path',
    points,
    style: {
      stroke: strokeColor,
      lineWidth: element.style?.lineWidth || 2.5,
    },
  });

  // Optionally draw the equilibrium line
  if (element.show_equilibrium !== false) {
    const eqY = element.equilibrium_y || 0;
    shapes.push({
      kind: 'line',
      from: [xMin, eqY],
      to: [xMax, eqY],
      style: { stroke: 'rgba(255,255,255,0.15)', lineWidth: 1, lineDash: [4, 4] },
    });
  }

  // Label
  if (element.label) {
    shapes.push({
      kind: 'text',
      at: [xMax - 5, points[points.length - 1]?.[1] ?? 0],
      text: element.label,
      style: { fill: strokeColor, font: '12px "Inter", sans-serif', textAlign: 'right' },
    });
  }

  return shapes;
}

/**
 * Render a vector field as arrows on a grid.
 */
export function renderVectorField(
  element: RenderInstructionElement,
  params: Record<string, number>,
  coordSys: CoordinateSystem,
): Shape[] {
  const shapes: Shape[] = [];
  const fxFormula = element.fx_formula as string;
  const fyFormula = element.fy_formula as string;
  const xVar = element.x_var || 'x';
  const yVar = element.y_var || 'y';
  const gridSize = element.grid_size || [12, 8];
  const arrowScale = element.arrow_scale || 1;
  const color = element.style?.stroke || '#60a5fa';

  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const xMin = evalBound(coordSys.x_range[0], resolvedParams);
  const xMax = evalBound(coordSys.x_range[1], resolvedParams);
  const yMin = evalBound(coordSys.y_range[0], resolvedParams);
  const yMax = evalBound(coordSys.y_range[1], resolvedParams);
  const dx = (xMax - xMin) / gridSize[0];
  const dy = (yMax - yMin) / gridSize[1];

  // Find max magnitude for normalization
  let maxMag = 0;
  const fieldData: { x: number; y: number; fx: number; fy: number }[] = [];

  for (let i = 0; i <= gridSize[0]; i++) {
    for (let j = 0; j <= gridSize[1]; j++) {
      const xVal = xMin + i * dx;
      const yVal = yMin + j * dy;
      const evalP = { ...resolvedParams, [xVar]: xVal, [yVar]: yVal };
      const fx = evaluate(fxFormula, evalP);
      const fy = evaluate(fyFormula, evalP);

      if (Number.isFinite(fx) && Number.isFinite(fy)) {
        const mag = Math.sqrt(fx * fx + fy * fy);
        maxMag = Math.max(maxMag, mag);
        fieldData.push({ x: xVal, y: yVal, fx, fy });
      }
    }
  }

  if (maxMag === 0) maxMag = 1;
  const scale = Math.min(dx, dy) * 0.4 * arrowScale / maxMag;

  for (const { x, y, fx, fy } of fieldData) {
    const mag = Math.sqrt(fx * fx + fy * fy);
    if (mag < maxMag * 0.01) continue; // Skip near-zero vectors

    const tipX = x + fx * scale;
    const tipY = y + fy * scale;
    const alpha = 0.3 + 0.7 * (mag / maxMag);

    shapes.push({
      kind: 'line',
      from: [x, y],
      to: [tipX, tipY],
      style: {
        stroke: color.replace(/[\d.]+\)$/, `${alpha})`).includes('rgba')
          ? color
          : `rgba(96,165,250,${alpha})`,
        lineWidth: 1.2,
      },
    });

    // Arrowhead
    const angle = Math.atan2(fy, fx);
    const headLen = Math.min(dx, dy) * 0.15;
    const h1x = tipX - headLen * Math.cos(angle - 0.4);
    const h1y = tipY - headLen * Math.sin(angle - 0.4);
    const h2x = tipX - headLen * Math.cos(angle + 0.4);
    const h2y = tipY - headLen * Math.sin(angle + 0.4);

    shapes.push({
      kind: 'path',
      points: [[h1x, h1y], [tipX, tipY], [h2x, h2y]],
      style: {
        stroke: `rgba(96,165,250,${alpha})`,
        lineWidth: 1,
      },
    });
  }

  return shapes;
}

/**
 * Render a histogram / bar chart.
 */
export function renderHistogram(
  element: RenderInstructionElement,
  params: Record<string, number>,
  coordSys: CoordinateSystem,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];
  const formula = element.formula as string;
  const xVar = element.x_var || 'x';
  const numBins = element.num_bins || 20;

  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const xRange = element.x_range || coordSys.x_range;
  const xMin = evalBound(xRange[0], resolvedParams);
  const xMax = evalBound(xRange[1], resolvedParams);
  const binWidth = (xMax - xMin) / numBins;

  let maxVal = 0;
  const bins: number[] = [];

  for (let i = 0; i < numBins; i++) {
    const xVal = xMin + (i + 0.5) * binWidth;
    const val = evaluate(formula, { ...resolvedParams, [xVar]: xVal });
    const absVal = Math.abs(Number.isFinite(val) ? val : 0);
    bins.push(absVal);
    maxVal = Math.max(maxVal, absVal);
  }

  if (maxVal === 0) maxVal = 1;

  const yScale = (coordSys.y_range[1] - coordSys.y_range[0]) * 0.8;
  const baseY = coordSys.y_range[0];

  for (let i = 0; i < numBins; i++) {
    const barX = xMin + i * binWidth;
    const barH = (bins[i] / maxVal) * yScale;
    const barColor = getColor(colorIndex, 0.7);

    shapes.push({
      kind: 'rect',
      origin: [barX, baseY],
      size: [binWidth * 0.85, barH],
      style: { fill: barColor, stroke: getColor(colorIndex, 0.9), lineWidth: 1 },
    });
  }

  return shapes;
}

/**
 * Render geometric constructions: points, lines, circles, angles.
 */
export function renderGeometric(
  element: RenderInstructionElement,
  params: Record<string, number>,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];
  const items = element.items as any[];
  if (!items || !Array.isArray(items)) return shapes;

  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  for (const item of items) {
    const color = item.color || getColor(colorIndex);

    switch (item.type) {
      case 'point': {
        const x = evaluate(String(item.x), resolvedParams);
        const y = evaluate(String(item.y), resolvedParams);
        if (Number.isFinite(x) && Number.isFinite(y)) {
          shapes.push({
            kind: 'circle',
            center: [x, y],
            r: item.radius || 0.8,
            style: { fill: color, stroke: color },
          });
          if (item.label) {
            shapes.push({
              kind: 'text',
              at: [x + 1.5, y + 1.5],
              text: item.label,
              style: { fill: color, font: '12px "Inter", sans-serif' },
            });
          }
        }
        break;
      }

      case 'line_segment': {
        const x1 = evaluate(String(item.x1), resolvedParams);
        const y1 = evaluate(String(item.y1), resolvedParams);
        const x2 = evaluate(String(item.x2), resolvedParams);
        const y2 = evaluate(String(item.y2), resolvedParams);
        if ([x1, y1, x2, y2].every(Number.isFinite)) {
          shapes.push({
            kind: 'line',
            from: [x1, y1],
            to: [x2, y2],
            style: {
              stroke: color,
              lineWidth: item.lineWidth || 2,
              ...(item.dashed ? { lineDash: [5, 5] } : {}),
            },
          });
        }
        break;
      }

      case 'circle': {
        const cx = evaluate(String(item.cx), resolvedParams);
        const cy = evaluate(String(item.cy), resolvedParams);
        const r = evaluate(String(item.r), resolvedParams);
        if (Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(r)) {
          shapes.push({
            kind: 'circle',
            center: [cx, cy],
            r,
            style: {
              stroke: color,
              lineWidth: item.lineWidth || 2,
              fill: item.fill || 'transparent',
            },
          });
        }
        break;
      }

      case 'arc': {
        const cx = evaluate(String(item.cx), resolvedParams);
        const cy = evaluate(String(item.cy), resolvedParams);
        const r = evaluate(String(item.r), resolvedParams);
        const startAngle = evaluate(String(item.start_angle), resolvedParams);
        const endAngle = evaluate(String(item.end_angle), resolvedParams);
        if ([cx, cy, r, startAngle, endAngle].every(Number.isFinite)) {
          shapes.push({
            kind: 'arc',
            center: [cx, cy],
            r,
            startAngle,
            endAngle,
            style: { stroke: color, lineWidth: item.lineWidth || 1.5 },
          });
        }
        break;
      }
    }
  }

  return shapes;
}

/**
 * Render a static (non-computed) shape — passthrough from render instructions.
 */
export function renderStaticShape(element: RenderInstructionElement): Shape[] {
  const shapes: Shape[] = [];
  const shapeKind = element.kind || 'rect';

  switch (shapeKind) {
    case 'rect':
      shapes.push({
        kind: 'rect',
        origin: element.origin || [0, 0],
        size: element.size || [10, 10],
        style: element.style || {},
      });
      break;
    case 'circle':
      shapes.push({
        kind: 'circle',
        center: element.center || [0, 0],
        r: element.r || 5,
        style: element.style || {},
      });
      break;
    case 'line':
      shapes.push({
        kind: 'line',
        from: element.from || [0, 0],
        to: element.to || [10, 10],
        style: element.style || {},
      });
      break;
    case 'text':
      shapes.push({
        kind: 'text',
        at: element.at || [0, 0],
        text: element.text || '',
        style: element.style || {},
      });
      break;
  }

  return shapes;
}

/**
 * Render an annotation: text labels, dimension markers, etc.
 */
export function renderAnnotation(
  element: RenderInstructionElement,
  params: Record<string, number>,
): Shape[] {
  const shapes: Shape[] = [];

  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  const x = element.x !== undefined ? evaluate(String(element.x), resolvedParams) : 0;
  const y = element.y !== undefined ? evaluate(String(element.y), resolvedParams) : 0;

  if (element.annotation_type === 'dimension_line') {
    const x2 = evaluate(String(element.x2), resolvedParams);
    const y2 = evaluate(String(element.y2), resolvedParams);
    if ([x, y, x2, y2].every(Number.isFinite)) {
      shapes.push({
        kind: 'line',
        from: [x, y],
        to: [x2, y2],
        style: { stroke: 'rgba(251, 191, 36, 0.7)', lineWidth: 1.2 },
      });
      // Label
      const midX = (x + x2) / 2;
      const midY = (y + y2) / 2;
      let text = element.text || '';
      // Substitute parameter values into text
      text = text.replace(/\{(\w+)\}/g, (_: string, key: string) => {
        const val = resolvedParams[key];
        return val !== undefined ? val.toFixed(2) : key;
      });

      shapes.push({
        kind: 'text',
        at: [midX + 1, midY + 1],
        text,
        style: {
          fill: 'rgba(251, 191, 36, 0.9)',
          font: '12px "JetBrains Mono", monospace',
          ...element.style,
        },
      });
    }
  } else {
    // Simple text annotation
    let text = element.text || '';
    text = text.replace(/\{(\w+)\}/g, (_: string, key: string) => {
      const val = resolvedParams[key];
      return val !== undefined ? val.toFixed(2) : key;
    });

    if (Number.isFinite(x) && Number.isFinite(y)) {
      shapes.push({
        kind: 'text',
        at: [x, y],
        text,
        style: {
          fill: element.style?.fill || 'rgba(255,255,255,0.7)',
          font: element.style?.font || '13px "Inter", sans-serif',
          textAlign: element.style?.textAlign || 'center',
          ...element.style,
        },
      });
    }
  }

  return shapes;
}

// ─── Quantum Particles Renderer ───────────────────────────────────────────────

interface QuantumParticleState {
  lastParamHash: string;
  hits: { y: number; brightness: number }[];
  flying: { x: number; y: number; targetY: number; speed: number; phase: string }[];
  lastEmitTime: number;
  totalCount: number;
}
const quantumStates = new Map<number, QuantumParticleState>();

export function renderQuantumParticles(
  element: RenderInstructionElement,
  params: Record<string, number>,
  t: number,
  coordSys: CoordinateSystem,
  elementIndex: number,
  colorIndex: number,
): Shape[] {
  const shapes: Shape[] = [];

  const sourceX = element.source?.[0] ?? coordSys.x_range[0];
  const sourceY = element.source?.[1] ?? 0;
  const targetX = element.target_x ?? coordSys.x_range[1] * 0.9;
  const screenYRange = element.y_range || coordSys.y_range;
  const halfHeight = (screenYRange[1] - screenYRange[0]) / 2;
  const midY = (screenYRange[1] + screenYRange[0]) / 2;

  const emitRate = element.emit_rate || 8;
  const probFormula = element.prob_formula || '1';
  const yVar = element.y_var || 'y';

  // Resolve variable mappings
  const resolvedParams: Record<string, number> = { ...params };
  if (element.variables) {
    for (const [formulaVar, paramId] of Object.entries(element.variables)) {
      if (typeof paramId === 'string' && params[paramId] !== undefined) {
        resolvedParams[formulaVar] = params[paramId] as number;
      }
    }
  }

  // Get or initialize state
  let state = quantumStates.get(elementIndex);
  const currentHash = JSON.stringify(resolvedParams);
  
  if (!state || state.lastParamHash !== currentHash) {
    state = {
      lastParamHash: currentHash,
      hits: [],
      flying: [],
      lastEmitTime: t,
      totalCount: 0,
    };
    quantumStates.set(elementIndex, state);
  }

  const dt = t - state.lastEmitTime;
  if (dt > 0.03) {
    state.lastEmitTime = t;
    for (let i = 0; i < emitRate; i++) {
      // Rejection sampling for target Y
      let targetY = midY;
      for (let attempt = 0; attempt < 100; attempt++) {
        const y = midY + (Math.random() * 2 - 1) * halfHeight;
        const prob = evaluate(probFormula, { ...resolvedParams, [yVar]: y });
        if (Math.random() < prob) {
          targetY = y;
          break;
        }
      }

      state.flying.push({
        x: sourceX,
        y: sourceY,
        targetY,
        speed: (element.speed || 2) * (0.9 + Math.random() * 0.2),
        phase: 'to_screen',
      });
    }
  }

  // Update flying
  const stillFlying = [];
  for (const p of state.flying) {
    const dx = targetX - p.x;
    const dy = p.targetY - p.y;
    const dist = Math.sqrt(dx * dx + dy * dy);
    
    if (dist < p.speed * 2) {
      state.hits.push({
        y: p.targetY,
        brightness: 0.7 + Math.random() * 0.3,
      });
      state.totalCount++;
    } else {
      p.x += (dx / dist) * p.speed * 2;
      p.y += (dy / dist) * p.speed * 2;
      stillFlying.push(p);
    }
  }
  state.flying = stillFlying;

  // Resolve color
  let strokeColor = element.style?.stroke || getColor(colorIndex);
  if (strokeColor === 'wavelength_color' && params.wavelength) {
    strokeColor = wavelengthToRGB(params.wavelength);
  }
  const colorMatch = strokeColor.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
  const rgb = colorMatch ? `${colorMatch[1]},${colorMatch[2]},${colorMatch[3]}` : '255,255,255';

  // Screen line
  shapes.push({
    kind: 'line',
    from: [targetX, screenYRange[0]],
    to: [targetX, screenYRange[1]],
    style: { stroke: 'rgba(255,255,255,0.2)', lineWidth: 2 },
  });

  // Source dot
  shapes.push({
    kind: 'circle',
    center: [sourceX, sourceY],
    r: 1.5,
    style: { fill: strokeColor, stroke: 'transparent' },
  });

  // Hits
  const maxHits = 5000;
  const hitsToRender = state.hits.slice(-maxHits);
  for (const hit of hitsToRender) {
    shapes.push({
      kind: 'circle',
      center: [targetX + 0.5 + Math.random() * 2, hit.y],
      r: 0.3,
      style: { fill: `rgba(${rgb},${hit.brightness})`, stroke: 'transparent' },
    });
  }

  // Flying
  for (const p of state.flying) {
    shapes.push({
      kind: 'circle',
      center: [p.x, p.y],
      r: 0.5,
      style: { fill: strokeColor, stroke: 'transparent' },
    });
    shapes.push({
      kind: 'circle',
      center: [p.x, p.y],
      r: 1.2,
      style: { fill: `rgba(${rgb},0.2)`, stroke: 'transparent' },
    });
  }

  // Optional intensity profile graph
  if (element.show_intensity !== false) {
    const profileX = targetX + 5;
    const profileW = 10;
    const points: [number, number][] = [];
    for (let i = 0; i <= 100; i++) {
      const frac = i / 100;
      const y = screenYRange[0] + frac * (screenYRange[1] - screenYRange[0]);
      const prob = evaluate(probFormula, { ...resolvedParams, [yVar]: y });
      points.push([profileX + (Number.isFinite(prob) ? Math.max(0, prob) : 0) * profileW, y]);
    }
    
    shapes.push({
      kind: 'path',
      points,
      style: { stroke: `rgba(${rgb},0.5)`, lineWidth: 1.5 },
    });
  }

  return shapes;
}

// ─── Master Renderer ─────────────────────────────────────────────────────────

/**
 * Render all elements from a RenderInstructions object into Shape[].
 * This is the main entry point used by the generic scene.
 */
export function renderAllElements(
  instructions: RenderInstructions,
  params: Record<string, number>,
  t: number,
): { shapes: Shape[]; bounds: [number, number, number, number]; background: string } {
  const shapes: Shape[] = [];
  const coordSys = instructions.coordinate_system;
  const bounds: [number, number, number, number] = [
    coordSys.x_range[0], coordSys.y_range[0],
    coordSys.x_range[1], coordSys.y_range[1],
  ];

  // Draw axes
  shapes.push(...renderAxes(coordSys));

  // Render each element
  for (let i = 0; i < instructions.elements.length; i++) {
    const element = instructions.elements[i];

    switch (element.type) {
      case 'function_curve':
        shapes.push(...renderFunctionCurve(element, params, coordSys, i));
        break;
      case 'interference_pattern':
        shapes.push(...renderInterferencePattern(element, params, coordSys));
        break;
      case 'trajectory':
        shapes.push(...renderTrajectory(element, params, t, coordSys, i));
        break;
      case 'waveform':
      case 'wave':
        shapes.push(...renderWaveform(element, params, t, coordSys, i));
        break;
      case 'vector_field':
        shapes.push(...renderVectorField(element, params, coordSys));
        break;
      case 'histogram':
        shapes.push(...renderHistogram(element, params, coordSys, i));
        break;
      case 'geometric':
      case 'geometry':
        shapes.push(...renderGeometric(element, params, i));
        break;
      case 'static_shape':
        shapes.push(...renderStaticShape(element));
        break;
      case 'annotation':
      case 'label':
        shapes.push(...renderAnnotation(element, params));
        break;
      case 'quantum_particles':
        shapes.push(...renderQuantumParticles(element, params, t, coordSys, i, i));
        break;
      default:
        // Unknown element type — try to render as function_curve fallback
        if (element.formula) {
          shapes.push(...renderFunctionCurve(element, params, coordSys, i));
        }
        break;
    }
  }

  let safeBackground = instructions.background || '#0a0e17';
  const lowerBg = safeBackground.toLowerCase();
  if (
    safeBackground.startsWith('#f') ||
    safeBackground.startsWith('#e') ||
    safeBackground.startsWith('#d') ||
    lowerBg.includes('pink') ||
    lowerBg.includes('white') ||
    lowerBg.includes('magenta') ||
    lowerBg.includes('rgb(255')
  ) {
    safeBackground = '#0a0e17';
  }

  return {
    shapes,
    bounds,
    background: safeBackground,
  };
}

/**
 * Render coordinate axes with grid lines and labels.
 */
function renderAxes(coordSys: CoordinateSystem): Shape[] {
  const shapes: Shape[] = [];
  const [xMin, xMax] = coordSys.x_range;
  const [yMin, yMax] = coordSys.y_range;
  const xRange = xMax - xMin;
  const yRange = yMax - yMin;

  // Grid lines
  const xStep = niceStep(xRange, 8);
  const yStep = niceStep(yRange, 6);

  let xTick = Math.ceil(xMin / xStep) * xStep;
  while (xTick <= xMax) {
    shapes.push({
      kind: 'line',
      from: [xTick, yMin],
      to: [xTick, yMax],
      style: { stroke: 'rgba(255,255,255,0.06)', lineWidth: 0.5 },
    });
    // Tick label
    shapes.push({
      kind: 'text',
      at: [xTick, yMin - yRange * 0.04],
      text: formatTick(xTick),
      style: { fill: 'rgba(255,255,255,0.4)', font: '10px "Inter", sans-serif', textAlign: 'center' },
    });
    xTick += xStep;
  }

  let yTick = Math.ceil(yMin / yStep) * yStep;
  while (yTick <= yMax) {
    shapes.push({
      kind: 'line',
      from: [xMin, yTick],
      to: [xMax, yTick],
      style: { stroke: 'rgba(255,255,255,0.06)', lineWidth: 0.5 },
    });
    shapes.push({
      kind: 'text',
      at: [xMin - xRange * 0.03, yTick],
      text: formatTick(yTick),
      style: { fill: 'rgba(255,255,255,0.4)', font: '10px "Inter", sans-serif', textAlign: 'right' },
    });
    yTick += yStep;
  }

  // X-axis (at y=0 if visible)
  if (yMin <= 0 && yMax >= 0) {
    shapes.push({
      kind: 'line',
      from: [xMin, 0],
      to: [xMax, 0],
      style: { stroke: 'rgba(255,255,255,0.2)', lineWidth: 1 },
    });
  }
  // Y-axis (at x=0 if visible)
  if (xMin <= 0 && xMax >= 0) {
    shapes.push({
      kind: 'line',
      from: [0, yMin],
      to: [0, yMax],
      style: { stroke: 'rgba(255,255,255,0.2)', lineWidth: 1 },
    });
  }

  // Axis labels
  if (coordSys.x_label) {
    shapes.push({
      kind: 'text',
      at: [(xMin + xMax) / 2, yMin - yRange * 0.08],
      text: coordSys.x_label,
      style: { fill: 'rgba(255,255,255,0.6)', font: '12px "Inter", sans-serif', textAlign: 'center' },
    });
  }
  if (coordSys.y_label) {
    shapes.push({
      kind: 'text',
      at: [xMin - xRange * 0.07, (yMin + yMax) / 2],
      text: coordSys.y_label,
      style: { fill: 'rgba(255,255,255,0.6)', font: '12px "Inter", sans-serif', textAlign: 'center' },
    });
  }

  return shapes;
}

function niceStep(range: number, targetTicks: number): number {
  const rough = range / targetTicks;
  const pow = Math.pow(10, Math.floor(Math.log10(rough)));
  const frac = rough / pow;
  let nice: number;
  if (frac <= 1.5) nice = 1;
  else if (frac <= 3) nice = 2;
  else if (frac <= 7) nice = 5;
  else nice = 10;
  return nice * pow;
}

function formatTick(val: number): string {
  if (Math.abs(val) < 1e-10) return '0';
  if (Math.abs(val) >= 1000 || (Math.abs(val) < 0.01 && val !== 0)) {
    return val.toExponential(1);
  }
  return val.toPrecision(3).replace(/\.?0+$/, '');
}
