/**
 * Numora — Intelligent Generic Scene
 *
 * This is the key upgrade: the generic scene is no longer a dumb
 * "parameter display" — it's a physics-aware rendering engine that
 * interprets render_instructions to produce accurate simulations.
 *
 * For AI-generated concepts that include render_instructions,
 * this scene uses the physics_elements library to render:
 *  - Function curves (y = f(x))
 *  - Waveforms (propagating waves)
 *  - Trajectories (integrated particle paths)
 *  - Interference patterns (2D intensity heatmaps)
 *  - Vector fields (arrow plots)
 *  - Histograms
 *  - Geometric constructions
 *  - Static shapes and annotations
 *
 * For specs WITHOUT render_instructions, it falls back to an improved
 * version of the formula-based plot renderer.
 */

import type { SceneModule, PlotSceneModule } from '../types/conceptSpec';
import { renderAllElements, type RenderInstructions } from '../engine/physics_elements';
import { evaluateOverRange } from '../engine/solvers/symbolic/evaluator';

// ─── Canvas 2D Generic Scene ────────────────────────────────────────────────

export const genericScene: SceneModule = {
  computeFrame(params, t, spec) {
    if (!spec) {
      return { bounds: [0, 0, 100, 100], shapes: [] };
    }

    // ── Strategy 1: Use render_instructions if available ──────────────
    if (spec.render_instructions) {
      const instructions = spec.render_instructions as RenderInstructions;
      const numericParams: Record<string, number> = {};
      for (const [k, v] of Object.entries(params)) {
        numericParams[k] = Number(v);
      }

      const { shapes, bounds, background } = renderAllElements(
        instructions, numericParams, t
      );

      return { bounds, background, shapes };
    }

    // ── Strategy 2: Auto-generate visualization from spec metadata ────
    // Try to create a useful visualization from variables + derived_quantities
    const shapes: any[] = [];
    const keys = Object.keys(params);

    // Set up coordinate system based on variable ranges
    let xMin = 0, xMax = 100, yMin = -50, yMax = 50;

    // Find the best independent variable for X axis
    const xCandidates = ['x', 't', 'time', 'theta', 'angle', 'position', 'distance'];
    let xVar = spec.variables.find(v => xCandidates.includes(v.id))?.id;
    if (!xVar && spec.variables.length > 0) {
      xVar = spec.variables[0].id;
    }

    if (xVar) {
      const xSpec = spec.variables.find(v => v.id === xVar);
      if (xSpec) {
        xMin = xSpec.min ?? 0;
        xMax = xSpec.max ?? 100;
      }
    }

    const bounds: [number, number, number, number] = [xMin, yMin, xMax, yMax];

    // Draw axes
    shapes.push({
      kind: 'line',
      from: [xMin, 0],
      to: [xMax, 0],
      style: { stroke: 'rgba(255,255,255,0.2)', lineWidth: 1 },
    });
    shapes.push({
      kind: 'line',
      from: [0, yMin],
      to: [0, yMax],
      style: { stroke: 'rgba(255,255,255,0.2)', lineWidth: 1 },
    });

    // Title
    shapes.push({
      kind: 'text',
      at: [(xMin + xMax) / 2, yMax - 3],
      text: spec.title,
      style: {
        fill: 'rgba(255,255,255,0.8)',
        font: '14px "Inter", sans-serif',
        textAlign: 'center',
      },
    });

    // Try to plot derived quantities as curves
    const colors = ['#60a5fa', '#f97316', '#34d399', '#f472b6', '#a78bfa'];
    let curveIndex = 0;
    let hasPlottedSomething = false;

    if (spec.derived_quantities && xVar) {
      for (const dq of spec.derived_quantities) {
        const numericParams: Record<string, number> = {};
        for (const [k, v] of Object.entries(params)) {
          numericParams[k] = Number(v);
        }

        const { x, y } = evaluateOverRange(
          dq.formula, xVar, xMin, xMax, 200, numericParams
        );

        if (x.length >= 2) {
          // Auto-scale Y
          let plotYMin = Infinity, plotYMax = -Infinity;
          for (const yVal of y) {
            plotYMin = Math.min(plotYMin, yVal);
            plotYMax = Math.max(plotYMax, yVal);
          }
          if (plotYMin === plotYMax) {
            plotYMin -= 1;
            plotYMax += 1;
          }
          const padding = (plotYMax - plotYMin) * 0.1;
          yMin = plotYMin - padding;
          yMax = plotYMax + padding;
          bounds[1] = yMin;
          bounds[3] = yMax;

          const points: [number, number][] = x.map((xi: number, i: number) => [xi, y[i]] as [number, number]);
          const color = colors[curveIndex % colors.length];

          shapes.push({
            kind: 'path',
            points,
            style: { stroke: color, lineWidth: 2.5 },
          });

          // Label
          const labelIdx = Math.floor(points.length * 0.8);
          if (labelIdx < points.length) {
            shapes.push({
              kind: 'text',
              at: [points[labelIdx][0], points[labelIdx][1] + (yMax - yMin) * 0.04],
              text: dq.symbol || dq.id,
              style: {
                fill: color,
                font: '12px "Inter", sans-serif',
              },
            });
          }

          curveIndex++;
          hasPlottedSomething = true;
        }
      }
    }

    // If nothing was plotted, show parameter values as a dashboard
    if (!hasPlottedSomething) {
      bounds[0] = 0;
      bounds[1] = 0;
      bounds[2] = 100;
      bounds[3] = 60;

      // Title area
      shapes.push({
        kind: 'text',
        at: [50, 55],
        text: spec.title,
        style: {
          fill: '#ffffff',
          font: 'bold 16px "Inter", sans-serif',
          textAlign: 'center',
        },
      });

      // Parameter gauges
      let yPos = 45;
      for (const key of keys) {
        const val = Number(params[key]);
        const vSpec = spec.variables.find(v => v.id === key);
        const min = vSpec?.min ?? 0;
        const max = vSpec?.max ?? 100;
        const pct = Math.max(0, Math.min(1, (val - min) / (max - min || 1)));
        const label = vSpec?.label || key;
        const unit = vSpec?.unit || '';

        // Label
        shapes.push({
          kind: 'text',
          at: [5, yPos],
          text: `${label}: ${val.toFixed(2)} ${unit}`,
          style: {
            fill: '#8ab4f8',
            font: '12px "JetBrains Mono", monospace',
          },
        });

        // Gauge background
        shapes.push({
          kind: 'rect',
          origin: [45, yPos - 2],
          size: [50, 3],
          style: { fill: 'rgba(255,255,255,0.1)' },
        });

        // Gauge fill
        shapes.push({
          kind: 'rect',
          origin: [45, yPos - 2],
          size: [50 * pct, 3],
          style: { fill: colors[keys.indexOf(key) % colors.length] },
        });

        yPos -= 8;
      }
    }

    return {
      bounds,
      background: '#0a0e17',
      shapes,
    };
  },
};

// ─── Plot Generic Scene ─────────────────────────────────────────────────────

export const genericPlotScene: PlotSceneModule = {
  computePlot(params, t, spec) {
    if (!spec) {
      return { xRange: [0, 1], yRange: [0, 1], series: [] };
    }

    // Try to find the independent variable
    let indepVar = spec.variables.find(v =>
      ['x', 't', 'time', 'theta', 'angle'].includes(v.id)
    )?.id;
    if (!indepVar && spec.variables.length > 0) {
      indepVar = spec.variables[0].id;
    }

    const series = [];
    let minY = Infinity;
    let maxY = -Infinity;

    // Build numeric params
    const numericParams: Record<string, number> = {};
    for (const [k, v] of Object.entries(params)) {
      numericParams[k] = Number(v);
    }

    if (indepVar) {
      const indepSpec = spec.variables.find(v => v.id === indepVar);
      const min = indepSpec?.min ?? -10;
      const max = indepSpec?.max ?? 10;

      // If render_instructions are present and we're in plot mode, use them
      if (spec.render_instructions && spec.render_instructions.type === 'plot') {
        for (let i = 0; i < spec.render_instructions.elements.length; i++) {
          const element = spec.render_instructions.elements[i];
          if (element.formula) {
            const xVar = element.x_var || indepVar;
            const xRange = element.x_range || [min, max];
            const numPoints = element.num_points || 200;

            // Resolve variable mappings
            const resolvedParams = { ...numericParams };
            if (element.variables) {
              for (const [formulaVar, paramId] of Object.entries(element.variables)) {
                if (typeof paramId === 'string' && numericParams[paramId] !== undefined) {
                  resolvedParams[formulaVar] = numericParams[paramId];
                }
              }
            }
            // Include time for animated plots
            resolvedParams['t'] = t;

            const { x, y } = evaluateOverRange(
              element.formula, xVar, xRange[0], xRange[1], numPoints, resolvedParams
            );

            for (const yVal of y) {
              minY = Math.min(minY, yVal);
              maxY = Math.max(maxY, yVal);
            }

            const PALETTE = [
              '#60a5fa', '#f97316', '#34d399', '#f472b6', '#a78bfa', '#fbbf24',
            ];

            series.push({
              x,
              y,
              label: element.label || `f${i + 1}`,
              style: {
                lineWidth: element.style?.lineWidth || 2.5,
                color: element.style?.stroke || PALETTE[i % PALETTE.length],
              },
            });
          }
        }
      }

      // Fallback: plot derived quantities
      if (series.length === 0) {
        for (const dq of (spec.derived_quantities || [])) {
          const { x, y } = evaluateOverRange(
            dq.formula, indepVar, min, max, 200, numericParams
          );

          for (const yVal of y) {
            minY = Math.min(minY, yVal);
            maxY = Math.max(maxY, yVal);
          }

          series.push({
            x,
            y,
            label: dq.symbol || dq.id,
            style: { lineWidth: 2.5, color: '#60a5fa' },
          });
        }
      }
    }

    if (minY === Infinity) minY = -10;
    if (maxY === -Infinity) maxY = 10;
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const padding = (maxY - minY) * 0.1 || 1;

    return {
      xRange: indepVar
        ? [
            spec.variables.find(v => v.id === indepVar)?.min ?? -10,
            spec.variables.find(v => v.id === indepVar)?.max ?? 10,
          ]
        : [0, 1],
      yRange: [minY - padding, maxY + padding],
      xLabel: indepVar || 'x',
      series,
    };
  },
};
