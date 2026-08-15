/**
 * Numora — PlotRenderer
 *
 * Renders a PlotFrame as a 2D function plot using Canvas 2D.
 * Used for concepts with render.type === 'plot' (math calculus, etc.).
 *
 * Draws axes, gridlines, data series, and annotations.
 * Pure Canvas 2D — no D3 dependency needed for Phase 0.
 */

import { useRef, useEffect, useCallback } from 'react';
import type { PlotFrame } from '../../types/conceptSpec';

interface PlotRendererProps {
  plotFrame: PlotFrame | null;
  width?: number;
  height?: number;
  zoom?: number;
  pan?: { x: number; y: number };
  className?: string;
}

const PADDING = { top: 30, right: 30, bottom: 50, left: 60 };
const GRID_COLOR = 'rgba(255, 255, 255, 0.06)';
const AXIS_COLOR = 'rgba(255, 255, 255, 0.25)';
const TICK_COLOR = 'rgba(255, 255, 255, 0.5)';
const LABEL_COLOR = 'rgba(255, 255, 255, 0.7)';

// Default color palette for series
const SERIES_COLORS = [
  '#60a5fa', // blue
  '#f97316', // orange
  '#34d399', // emerald
  '#f472b6', // pink
  '#a78bfa', // violet
  '#fbbf24', // amber
];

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

export default function PlotRenderer({
  plotFrame,
  width = 800,
  height = 500,
  zoom = 1,
  pan = { x: 0, y: 0 },
  className = '',
}: PlotRendererProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !plotFrame) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Clear
    ctx.clearRect(0, 0, width, height);

    const plotW = width - PADDING.left - PADDING.right;
    const plotH = height - PADDING.bottom - PADDING.top; // NOTE: swapped top and bottom here for safety

    // Read range and apply zoom mathematically to the visible coordinate space
    const [rawXMin, rawXMax] = plotFrame.xRange;
    const [rawYMin, rawYMax] = plotFrame.yRange;
    const worldW = rawXMax - rawXMin || 1;
    const worldH = rawYMax - rawYMin || 1;

    // Calculate pixels per world unit
    const pxPerWorldX = plotW / worldW;
    const pxPerWorldY = plotH / worldH;

    // Pan shifts the bounds opposite to drag direction
    const panWorldX = -pan.x / pxPerWorldX;
    const panWorldY = pan.y / pxPerWorldY;

    const xCenter = (rawXMin + rawXMax) / 2 + panWorldX;
    const yCenter = (rawYMin + rawYMax) / 2 + panWorldY;
    const xSpan = worldW / zoom;
    const ySpan = worldH / zoom;

    const xMin = xCenter - xSpan / 2;
    const xMax = xCenter + xSpan / 2;
    const yMin = yCenter - ySpan / 2;
    const yMax = yCenter + ySpan / 2;

    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;

    // Transforms
    const toCanvasX = (x: number) => PADDING.left + ((x - xMin) / xRange) * plotW;
    const toCanvasY = (y: number) => PADDING.top + ((yMax - y) / yRange) * plotH;

    // ─── Grid ────────────────────────────────────────────────────────────
    const xStep = niceStep(xRange, 8);
    const yStep = niceStep(yRange, 6);

    ctx.strokeStyle = GRID_COLOR;
    ctx.lineWidth = 1;

    // Vertical grid
    let xTick = Math.ceil(xMin / xStep) * xStep;
    while (xTick <= xMax) {
      const px = toCanvasX(xTick);
      ctx.beginPath();
      ctx.moveTo(px, PADDING.top);
      ctx.lineTo(px, height - PADDING.bottom);
      ctx.stroke();
      xTick += xStep;
    }

    // Horizontal grid
    let yTick = Math.ceil(yMin / yStep) * yStep;
    while (yTick <= yMax) {
      const py = toCanvasY(yTick);
      ctx.beginPath();
      ctx.moveTo(PADDING.left, py);
      ctx.lineTo(width - PADDING.right, py);
      ctx.stroke();
      yTick += yStep;
    }

    // ─── Axes ────────────────────────────────────────────────────────────
    ctx.strokeStyle = AXIS_COLOR;
    ctx.lineWidth = 1.5;

    // X-axis (at y=0 if visible, else at bottom)
    const xAxisY = (yMin <= 0 && yMax >= 0) ? toCanvasY(0) : height - PADDING.bottom;
    ctx.beginPath();
    ctx.moveTo(PADDING.left, xAxisY);
    ctx.lineTo(width - PADDING.right, xAxisY);
    ctx.stroke();

    // Y-axis (at x=0 if visible, else at left)
    const yAxisX = (xMin <= 0 && xMax >= 0) ? toCanvasX(0) : PADDING.left;
    ctx.beginPath();
    ctx.moveTo(yAxisX, PADDING.top);
    ctx.lineTo(yAxisX, height - PADDING.bottom);
    ctx.stroke();

    // ─── Tick labels ─────────────────────────────────────────────────────
    ctx.fillStyle = TICK_COLOR;
    ctx.font = '11px "Inter", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';

    xTick = Math.ceil(xMin / xStep) * xStep;
    while (xTick <= xMax) {
      const px = toCanvasX(xTick);
      const label = Math.abs(xTick) < 1e-10 ? '0' : xTick.toPrecision(3).replace(/\.?0+$/, '');
      ctx.fillText(label, px, height - PADDING.bottom + 6);
      xTick += xStep;
    }

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    yTick = Math.ceil(yMin / yStep) * yStep;
    while (yTick <= yMax) {
      const py = toCanvasY(yTick);
      const label = Math.abs(yTick) < 1e-10 ? '0' : yTick.toPrecision(3).replace(/\.?0+$/, '');
      ctx.fillText(label, PADDING.left - 8, py);
      yTick += yStep;
    }

    // ─── Axis labels ─────────────────────────────────────────────────────
    ctx.fillStyle = LABEL_COLOR;
    ctx.font = '13px "Inter", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    if (plotFrame.xLabel) {
      ctx.fillText(plotFrame.xLabel, width / 2, height - 15);
    }
    if (plotFrame.yLabel) {
      ctx.save();
      ctx.translate(16, height / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = 'bottom';
      ctx.fillText(plotFrame.yLabel, 0, 0);
      ctx.restore();
    }

    // ─── Data series ─────────────────────────────────────────────────────
    ctx.save();
    ctx.beginPath();
    ctx.rect(PADDING.left, PADDING.top, plotW, plotH);
    ctx.clip();

    for (let si = 0; si < plotFrame.series.length; si++) {
      const series = plotFrame.series[si];
      const color = series.style?.color ?? SERIES_COLORS[si % SERIES_COLORS.length];

      ctx.strokeStyle = color;
      ctx.lineWidth = series.style?.lineWidth ?? 2;
      if (series.style?.lineDash) {
        ctx.setLineDash(series.style.lineDash);
      } else {
        ctx.setLineDash([]);
      }

      ctx.beginPath();
      let started = false;
      for (let i = 0; i < series.x.length; i++) {
        const px = toCanvasX(series.x[i]);
        const py = toCanvasY(series.y[i]);
        if (!Number.isFinite(py) || !Number.isFinite(px)) {
          started = false;
          continue;
        }
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    }

    ctx.restore();
    ctx.setLineDash([]);

    // ─── Annotations ─────────────────────────────────────────────────────
    if (plotFrame.annotations) {
      for (const ann of plotFrame.annotations) {
        ctx.save();
        const annColor = ann.style?.stroke ?? '#f97316';

        switch (ann.type) {
          case 'point': {
            if (ann.x == null || ann.y == null) break;
            const px = toCanvasX(ann.x);
            const py = toCanvasY(ann.y);
            ctx.fillStyle = annColor;
            ctx.beginPath();
            ctx.arc(px, py, 5, 0, Math.PI * 2);
            ctx.fill();
            if (ann.label) {
              ctx.fillStyle = LABEL_COLOR;
              ctx.font = '12px "Inter", system-ui, sans-serif';
              ctx.textAlign = 'left';
              ctx.textBaseline = 'bottom';
              ctx.fillText(ann.label, px + 8, py - 4);
            }
            break;
          }
          case 'vline': {
            if (ann.x == null) break;
            const px = toCanvasX(ann.x);
            ctx.strokeStyle = annColor;
            ctx.lineWidth = 1.5;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(px, PADDING.top);
            ctx.lineTo(px, height - PADDING.bottom);
            ctx.stroke();
            break;
          }
          case 'hline': {
            if (ann.y == null) break;
            const py = toCanvasY(ann.y);
            ctx.strokeStyle = annColor;
            ctx.lineWidth = 1.5;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(PADDING.left, py);
            ctx.lineTo(width - PADDING.right, py);
            ctx.stroke();
            break;
          }
          case 'text': {
            if (ann.x == null || ann.y == null) break;
            ctx.fillStyle = ann.style?.fill ?? LABEL_COLOR;
            ctx.font = ann.style?.font ?? '12px "Inter", system-ui, sans-serif';
            ctx.textAlign = (ann.style?.textAlign as CanvasTextAlign) ?? 'left';
            ctx.textBaseline = 'middle';
            ctx.fillText(ann.label ?? '', toCanvasX(ann.x), toCanvasY(ann.y));
            break;
          }
        }
        ctx.restore();
      }
    }
  }, [plotFrame, width, height, zoom, pan]);

  useEffect(() => {
    draw();
  }, [draw]);

  return (
    <canvas
      ref={canvasRef}
      className={`numora-plot-renderer ${className}`}
      style={{ width: `${width}px`, height: `${height}px` }}
    />
  );
}
