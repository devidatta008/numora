/**
 * Numora — Frame Interpreter
 *
 * Converts a declarative FrameDescription (data, not code) into actual
 * Canvas 2D draw calls. This is the key safety layer per §6.3:
 *
 *   "Requiring the LLM to emit a declarative frame description (data, not
 *    imperative canvas/WebGL code) is the single highest-leverage safety and
 *    correctness decision in this whole system."
 *
 * One interpreter, infinite concepts.
 *
 * Responsibilities:
 *  - Maps world-space coordinates → canvas pixel coordinates
 *  - Validates shapes before drawing (no NaN, no runaway counts)
 *  - Draws each shape kind: line, circle, path, rect, arc, text, heatmap,
 *    polygon, ellipse, arrow, quad_bezier, image
 *  - Applies style properties (stroke, fill, lineWidth, alpha, etc.)
 */

import type { FrameDescription, Shape, ShapeStyle } from '../types/conceptSpec';

// ─── Constants ────────────────────────────────────────────────────────────────

const MAX_SHAPES_PER_FRAME = 50000;
const DEFAULT_STROKE = '#e0e0e0';
const DEFAULT_LINE_WIDTH = 1.5;
const HEATMAP_COLORMAPS: Record<string, (t: number) => string> = {
  viridis: (t: number) => {
    // Simplified viridis: deep purple → teal → yellow
    const r = Math.round(68 + t * (253 - 68));
    const g = Math.round(1 + t * (231 - 1));
    const b = Math.round(84 + t * (37 - 84));
    return `rgb(${r},${g},${b})`;
  },
  hot: (t: number) => {
    const r = Math.round(Math.min(255, t * 3 * 255));
    const g = Math.round(Math.max(0, Math.min(255, (t - 0.33) * 3 * 255)));
    const b = Math.round(Math.max(0, Math.min(255, (t - 0.66) * 3 * 255)));
    return `rgb(${r},${g},${b})`;
  },
  grayscale: (t: number) => {
    const v = Math.round(t * 255);
    return `rgb(${v},${v},${v})`;
  },
  // Rainbow for wavelength-based rendering (useful for optics)
  wavelength: (t: number) => {
    // Map 0-1 to 380nm-750nm spectrum colors
    return wavelengthToColor(380 + t * 370);
  },
};

/**
 * Convert a wavelength (nm) to an approximate RGB color.
 * Used for optics simulations like YDSE.
 */
function wavelengthToColor(wavelength: number): string {
  let r = 0, g = 0, b = 0;

  if (wavelength >= 380 && wavelength < 440) {
    r = -(wavelength - 440) / (440 - 380);
    g = 0;
    b = 1;
  } else if (wavelength >= 440 && wavelength < 490) {
    r = 0;
    g = (wavelength - 440) / (490 - 440);
    b = 1;
  } else if (wavelength >= 490 && wavelength < 510) {
    r = 0;
    g = 1;
    b = -(wavelength - 510) / (510 - 490);
  } else if (wavelength >= 510 && wavelength < 580) {
    r = (wavelength - 510) / (580 - 510);
    g = 1;
    b = 0;
  } else if (wavelength >= 580 && wavelength < 645) {
    r = 1;
    g = -(wavelength - 645) / (645 - 580);
    b = 0;
  } else if (wavelength >= 645 && wavelength <= 750) {
    r = 1;
    g = 0;
    b = 0;
  }

  // Intensity fall-off at edges of visible spectrum
  let factor = 1.0;
  if (wavelength >= 380 && wavelength < 420) {
    factor = 0.3 + 0.7 * (wavelength - 380) / (420 - 380);
  } else if (wavelength >= 700 && wavelength <= 750) {
    factor = 0.3 + 0.7 * (750 - wavelength) / (750 - 700);
  }

  return `rgb(${Math.round(r * factor * 255)},${Math.round(g * factor * 255)},${Math.round(b * factor * 255)})`;
}

// ─── Coordinate Transformation ────────────────────────────────────────────────

interface Transform {
  scaleX: number;
  scaleY: number;
  offsetX: number;
  offsetY: number;
}

function computeTransform(
  bounds: [number, number, number, number],
  canvasWidth: number,
  canvasHeight: number,
  padding: number = 0
): Transform {
  const [xMin, yMin, xMax, yMax] = bounds;
  const worldW = xMax - xMin || 1;
  const worldH = yMax - yMin || 1;
  const drawW = canvasWidth - 2 * padding;
  const drawH = canvasHeight - 2 * padding;

  const scaleX = drawW / worldW;
  const scaleY = drawH / worldH;

  return {
    scaleX,
    scaleY: -scaleY, // Flip Y: world Y-up → canvas Y-down
    offsetX: padding - xMin * scaleX,
    offsetY: canvasHeight - padding + yMin * scaleY,
  };
}

function worldToCanvas(
  x: number,
  y: number,
  transform: Transform
): [number, number] {
  return [
    x * transform.scaleX + transform.offsetX,
    y * transform.scaleY + transform.offsetY,
  ];
}

function worldToCanvasLength(length: number, transform: Transform, axis: 'x' | 'y' = 'x'): number {
  return Math.abs(length * (axis === 'x' ? transform.scaleX : transform.scaleY));
}

// ─── Validation ───────────────────────────────────────────────────────────────

function isFiniteCoord(v: number): boolean {
  return Number.isFinite(v);
}

function validateShape(shape: Shape): boolean {
  switch (shape.kind) {
    case 'line':
      return shape.from.every(isFiniteCoord) && shape.to.every(isFiniteCoord);
    case 'circle':
      return shape.center.every(isFiniteCoord) && isFiniteCoord(shape.r) && shape.r >= 0;
    case 'path':
      return shape.points.length > 0 && shape.points.every(p => p.every(isFiniteCoord));
    case 'rect':
      return shape.origin.every(isFiniteCoord) && shape.size.every(isFiniteCoord);
    case 'arc':
      return shape.center.every(isFiniteCoord) && isFiniteCoord(shape.r) && shape.r >= 0
        && isFiniteCoord(shape.startAngle) && isFiniteCoord(shape.endAngle);
    case 'text':
      return shape.at.every(isFiniteCoord) && typeof shape.text === 'string';
    case 'heatmap':
      return shape.grid.length > 0 && shape.bounds.every(isFiniteCoord);
    case 'polygon':
      return shape.points.length >= 3 && shape.points.every(p => p.every(isFiniteCoord));
    case 'ellipse':
      return shape.center.every(isFiniteCoord) && isFiniteCoord(shape.rx) && isFiniteCoord(shape.ry)
        && shape.rx >= 0 && shape.ry >= 0
        && (shape.rotation === undefined || isFiniteCoord(shape.rotation));
    case 'arrow':
      return shape.from.every(isFiniteCoord) && shape.to.every(isFiniteCoord);
    case 'quad_bezier':
      return shape.from.every(isFiniteCoord) && shape.control.every(isFiniteCoord)
        && shape.to.every(isFiniteCoord);
    case 'image':
      return typeof shape.src === 'string' && shape.src.length > 0
        && shape.origin.every(isFiniteCoord) && shape.size.every(isFiniteCoord);
    default:
      return false;
  }
}

// ─── Style Application ───────────────────────────────────────────────────────

function applyStyle(ctx: CanvasRenderingContext2D, style?: ShapeStyle): void {
  ctx.strokeStyle = style?.stroke ?? DEFAULT_STROKE;
  ctx.fillStyle = style?.fill ?? 'transparent';
  ctx.lineWidth = style?.lineWidth ?? DEFAULT_LINE_WIDTH;
  ctx.globalAlpha = style?.globalAlpha ?? 1.0;

  if (style?.lineDash) {
    ctx.setLineDash(style.lineDash);
  } else {
    ctx.setLineDash([]);
  }

  if (style?.font) {
    ctx.font = style.font;
  }
  if (style?.textAlign) {
    ctx.textAlign = style.textAlign;
  }
  if (style?.textBaseline) {
    ctx.textBaseline = style.textBaseline;
  }
}

// ─── Shape Renderers ──────────────────────────────────────────────────────────

function drawLine(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'line' }>,
  transform: Transform
): void {
  const [x1, y1] = worldToCanvas(shape.from[0], shape.from[1], transform);
  const [x2, y2] = worldToCanvas(shape.to[0], shape.to[1], transform);

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.restore();
}

function drawCircle(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'circle' }>,
  transform: Transform
): void {
  const [cx, cy] = worldToCanvas(shape.center[0], shape.center[1], transform);
  const r = worldToCanvasLength(shape.r, transform, 'x');

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  ctx.arc(cx, cy, Math.max(r, 0.5), 0, Math.PI * 2);
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  if (shape.style?.stroke !== 'transparent') {
    ctx.stroke();
  }
  ctx.restore();
}

function drawPath(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'path' }>,
  transform: Transform
): void {
  if (shape.points.length < 2) return;

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();

  const [startX, startY] = worldToCanvas(shape.points[0][0], shape.points[0][1], transform);
  ctx.moveTo(startX, startY);

  for (let i = 1; i < shape.points.length; i++) {
    const [px, py] = worldToCanvas(shape.points[i][0], shape.points[i][1], transform);
    ctx.lineTo(px, py);
  }

  if (shape.closed) {
    ctx.closePath();
  }

  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  ctx.stroke();
  ctx.restore();
}

function drawRect(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'rect' }>,
  transform: Transform
): void {
  const [x, y] = worldToCanvas(shape.origin[0], shape.origin[1] + shape.size[1], transform);
  const w = worldToCanvasLength(shape.size[0], transform, 'x');
  const h = worldToCanvasLength(shape.size[1], transform, 'y');

  ctx.save();
  applyStyle(ctx, shape.style);
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fillRect(x, y, w, h);
  }
  if (shape.style?.stroke !== 'transparent') {
    ctx.strokeRect(x, y, w, h);
  }
  ctx.restore();
}

function drawArc(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'arc' }>,
  transform: Transform
): void {
  const [cx, cy] = worldToCanvas(shape.center[0], shape.center[1], transform);
  const r = worldToCanvasLength(shape.r, transform, 'x');

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  // Note: canvas Y is flipped, so we negate angles for correct rendering
  ctx.arc(cx, cy, Math.max(r, 0.5), -shape.startAngle, -shape.endAngle, true);
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  ctx.stroke();
  ctx.restore();
}

function drawText(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'text' }>,
  transform: Transform
): void {
  const [x, y] = worldToCanvas(shape.at[0], shape.at[1], transform);

  ctx.save();
  applyStyle(ctx, shape.style);
  if (!shape.style?.font) {
    ctx.font = '13px "Inter", system-ui, sans-serif';
  }
  if (!shape.style?.textAlign) {
    ctx.textAlign = 'left';
  }
  if (!shape.style?.textBaseline) {
    ctx.textBaseline = 'middle';
  }

  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fillText(shape.text, x, y);
  } else {
    // Default: fill with stroke color for text
    ctx.fillStyle = shape.style?.stroke ?? DEFAULT_STROKE;
    ctx.fillText(shape.text, x, y);
  }
  ctx.restore();
}

function drawHeatmap(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'heatmap' }>,
  transform: Transform
): void {
  const [xMin, yMin, xMax, yMax] = shape.bounds;
  const rows = shape.grid.length;
  const cols = shape.grid[0]?.length ?? 0;
  if (rows === 0 || cols === 0) return;

  const colorFn = HEATMAP_COLORMAPS[shape.colormap ?? 'viridis'] ?? HEATMAP_COLORMAPS.viridis;

  // Find min/max for normalization
  let vMin = Infinity, vMax = -Infinity;
  for (const row of shape.grid) {
    for (const v of row) {
      if (Number.isFinite(v)) {
        vMin = Math.min(vMin, v);
        vMax = Math.max(vMax, v);
      }
    }
  }
  const vRange = vMax - vMin || 1;

  const cellW = (xMax - xMin) / cols;
  const cellH = (yMax - yMin) / rows;

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const val = shape.grid[row][col];
      if (!Number.isFinite(val)) continue;

      const t = (val - vMin) / vRange;
      const worldX = xMin + col * cellW;
      // Grid row 0 = top of bounds (yMax)
      const worldY = yMax - (row + 1) * cellH;

      const [px, py] = worldToCanvas(worldX, worldY + cellH, transform);
      const pw = worldToCanvasLength(cellW, transform, 'x');
      const ph = worldToCanvasLength(cellH, transform, 'y');

      ctx.fillStyle = colorFn(t);
      ctx.fillRect(px, py, Math.ceil(pw), Math.ceil(ph));
    }
  }
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'polygon' }>,
  transform: Transform
): void {
  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  const [x0, y0] = worldToCanvas(shape.points[0][0], shape.points[0][1], transform);
  ctx.moveTo(x0, y0);
  for (let i = 1; i < shape.points.length; i++) {
    const [px, py] = worldToCanvas(shape.points[i][0], shape.points[i][1], transform);
    ctx.lineTo(px, py);
  }
  ctx.closePath();
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  // An unfilled, unstroked polygon would be invisible, so stroke unless the
  // caller explicitly asked for no outline.
  if (shape.style?.stroke !== 'transparent') {
    ctx.stroke();
  }
  ctx.restore();
}

function drawEllipse(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'ellipse' }>,
  transform: Transform
): void {
  const [cx, cy] = worldToCanvas(shape.center[0], shape.center[1], transform);
  const rx = worldToCanvasLength(shape.rx, transform, 'x');
  const ry = worldToCanvasLength(shape.ry, transform, 'y');

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  // Rotation is CCW in world space; canvas Y points down, so it negates.
  ctx.ellipse(cx, cy, Math.max(rx, 0.5), Math.max(ry, 0.5), -(shape.rotation ?? 0), 0, Math.PI * 2);
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  if (shape.style?.stroke !== 'transparent') {
    ctx.stroke();
  }
  ctx.restore();
}

const DEFAULT_ARROW_HEAD_LENGTH = 10;
const DEFAULT_ARROW_HEAD_WIDTH = 7;

function drawArrow(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'arrow' }>,
  transform: Transform
): void {
  const [x1, y1] = worldToCanvas(shape.from[0], shape.from[1], transform);
  const [x2, y2] = worldToCanvas(shape.to[0], shape.to[1], transform);

  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);

  ctx.save();
  applyStyle(ctx, shape.style);

  // A zero-length arrow has no direction, so there is no head to orient. Draw
  // the degenerate dot rather than dividing by zero — a vector field sampled at
  // a null point of the field hits this on every frame.
  if (len < 1e-9) {
    ctx.beginPath();
    ctx.arc(x1, y1, Math.max(ctx.lineWidth, 1), 0, Math.PI * 2);
    ctx.fillStyle = shape.style?.stroke ?? DEFAULT_STROKE;
    ctx.fill();
    ctx.restore();
    return;
  }

  const ux = dx / len;
  const uy = dy / len;
  // Head sized in pixels, but never longer than the arrow itself — otherwise a
  // short arrow renders as a head pointing backwards past its own tail.
  const head = Math.min(shape.headLength ?? DEFAULT_ARROW_HEAD_LENGTH, len * 0.9);
  const halfWidth = ((shape.headWidth ?? DEFAULT_ARROW_HEAD_WIDTH) / 2)
    * (head / (shape.headLength ?? DEFAULT_ARROW_HEAD_LENGTH));

  // Shaft stops at the base of the head so a translucent head does not show the
  // shaft through it.
  const bx = x2 - ux * head;
  const by = y2 - uy * head;

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(bx, by);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(bx - uy * halfWidth, by + ux * halfWidth);
  ctx.lineTo(bx + uy * halfWidth, by - ux * halfWidth);
  ctx.closePath();
  ctx.fillStyle = shape.style?.fill && shape.style.fill !== 'transparent'
    ? shape.style.fill
    : (shape.style?.stroke ?? DEFAULT_STROKE);
  ctx.fill();
  ctx.restore();
}

function drawQuadBezier(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'quad_bezier' }>,
  transform: Transform
): void {
  const [x1, y1] = worldToCanvas(shape.from[0], shape.from[1], transform);
  const [cx, cy] = worldToCanvas(shape.control[0], shape.control[1], transform);
  const [x2, y2] = worldToCanvas(shape.to[0], shape.to[1], transform);

  ctx.save();
  applyStyle(ctx, shape.style);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.quadraticCurveTo(cx, cy, x2, y2);
  if (shape.style?.fill && shape.style.fill !== 'transparent') {
    ctx.fill();
  }
  ctx.stroke();
  ctx.restore();
}

/**
 * Images decode asynchronously, and `renderFrame` is synchronous — it cannot
 * await a load. So the first frame that references a `src` kicks off the load and
 * skips the draw; every later frame finds a decoded image in this cache and
 * draws it. In an animating player that costs one frame. In a static scene the
 * caller must re-render on load, which is why `imageLoadCount` is exported: a
 * host can poll it or a scene can trigger a repaint.
 */
const imageCache = new Map<string, HTMLImageElement>();
let imageLoadCount = 0;

function drawImageShape(
  ctx: CanvasRenderingContext2D,
  shape: Extract<Shape, { kind: 'image' }>,
  transform: Transform
): void {
  if (typeof Image === 'undefined') return; // non-DOM environment

  let img = imageCache.get(shape.src);
  if (!img) {
    img = new Image();
    img.onload = () => { imageLoadCount++; };
    img.src = shape.src;
    imageCache.set(shape.src, img);
  }
  if (!img.complete || img.naturalWidth === 0) return;

  // World origin is the bottom-left corner; canvas wants the top-left.
  const [x, y] = worldToCanvas(shape.origin[0], shape.origin[1] + shape.size[1], transform);
  const w = worldToCanvasLength(shape.size[0], transform, 'x');
  const h = worldToCanvasLength(shape.size[1], transform, 'y');

  ctx.save();
  ctx.globalAlpha = shape.style?.globalAlpha ?? 1.0;
  ctx.drawImage(img, x, y, w, h);
  ctx.restore();
}

// ─── Main Render Function ─────────────────────────────────────────────────────
/**
 * Render a FrameDescription onto a Canvas 2D context.
 *
 * This is the single interpreter that turns declarative frame data
 * into actual pixels — one function, infinite concepts.
 *
 * @param ctx - Canvas 2D rendering context
 * @param frame - Declarative frame description from a scene module
 * @param canvasWidth - Canvas width in pixels
 * @param canvasHeight - Canvas height in pixels
 * @param padding - Padding in pixels around the drawing area
 */
export function renderFrame(
  ctx: CanvasRenderingContext2D,
  frame: FrameDescription,
  canvasWidth: number,
  canvasHeight: number,
  padding: number = 20
): void {
  // Validate frame
  if (!frame || !frame.shapes || !frame.bounds) {
    console.warn('[frameInterpreter] Invalid frame description');
    return;
  }

  if (frame.shapes.length > MAX_SHAPES_PER_FRAME) {
    console.warn(
      `[frameInterpreter] Shape count (${frame.shapes.length}) exceeds limit (${MAX_SHAPES_PER_FRAME}). Truncating.`
    );
  }
  // Truncated locally, not by reassigning `frame.shapes`. A `FrameDescription`
  // comes out of a scene module that is contractually pure, and callers cache and
  // re-render it; mutating it here would make one frame that overshot the cap
  // permanently clipped for every frame after it.
  const drawable = frame.shapes.length > MAX_SHAPES_PER_FRAME
    ? frame.shapes.slice(0, MAX_SHAPES_PER_FRAME)
    : frame.shapes;

  // Clear canvas
  ctx.clearRect(0, 0, canvasWidth, canvasHeight);

  // Draw background
  if (frame.background) {
    ctx.fillStyle = frame.background;
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);
  }

  // Compute world → canvas transform
  const transform = computeTransform(frame.bounds, canvasWidth, canvasHeight, padding);

  // Draw each shape
  for (const shape of drawable) {
    if (!validateShape(shape)) {
      // Silently skip invalid shapes (logged in dev).
      //
      // `import.meta.env` is a Vite injection and is undefined outside a Vite
      // build, so it is read defensively: a malformed shape must not be able to
      // turn "skip this one" into a thrown TypeError that kills the whole frame.
      if (typeof import.meta.env !== 'undefined' && import.meta.env.DEV) {
        console.warn('[frameInterpreter] Skipping invalid shape:', shape);
      }
      continue;
    }

    switch (shape.kind) {
      case 'line':
        drawLine(ctx, shape, transform);
        break;
      case 'circle':
        drawCircle(ctx, shape, transform);
        break;
      case 'path':
        drawPath(ctx, shape, transform);
        break;
      case 'rect':
        drawRect(ctx, shape, transform);
        break;
      case 'arc':
        drawArc(ctx, shape, transform);
        break;
      case 'text':
        drawText(ctx, shape, transform);
        break;
      case 'heatmap':
        drawHeatmap(ctx, shape, transform);
        break;
      case 'polygon':
        drawPolygon(ctx, shape, transform);
        break;
      case 'ellipse':
        drawEllipse(ctx, shape, transform);
        break;
      case 'arrow':
        drawArrow(ctx, shape, transform);
        break;
      case 'quad_bezier':
        drawQuadBezier(ctx, shape, transform);
        break;
      case 'image':
        drawImageShape(ctx, shape, transform);
        break;
    }
  }
}

// ─── Exports ──────────────────────────────────────────────────────────────────

export { wavelengthToColor, computeTransform, worldToCanvas, worldToCanvasLength, validateShape };
export { MAX_SHAPES_PER_FRAME, HEATMAP_COLORMAPS };
/** How many `image` shapes have finished decoding — a repaint trigger for static scenes. */
export const imageLoads = () => imageLoadCount;
export type { Transform };
