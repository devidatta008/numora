/**
 * Numora — element interpreter
 *
 * Turns a spec's `render_instructions.elements` into `Shape[]`. One handler per
 * element type, looked up in a table.
 *
 * Four things this rewrite changes, and why:
 *
 * **1. The documented vocabulary is actually implemented.** The AI prompt in
 * `backend/ai_service.py` promises ten element types. The previous version
 * understood five geometric primitives and reached the rest only by accident:
 * `function_curve` worked because it happens to carry a `formula` field, and
 * `trajectory`, `vector_field`, `interference_pattern`, `histogram`, `geometric`
 * and `quantum_particles` were silently dropped on the floor. Asking a model for
 * a vector field and rendering nothing is worse than not offering vector fields.
 *
 * **2. Unknown types are diagnosed, not guessed.** The old fallback chain ended
 * in `else if (el.center || el.at) kind = 'circle'; // Last resort`, so a
 * misspelled type became a dot at the origin and the author had no way to learn
 * why. Unknown types now produce a `RenderDiagnostic` naming the type and listing
 * what is available, and — only when the element's own fields make the intent
 * unambiguous — a structural inference that is *also* reported.
 *
 * **3. Bounds can auto-fit.** A `coordinate_system` of `[-2, 2]` around a
 * trajectory that reaches x = 40 used to render off-screen, which looks exactly
 * like a blank canvas. When the declared window contains too little of what was
 * drawn, the window is widened to the content and the substitution is reported.
 *
 * **4. `visible_when` is honoured.** Phase 1 made comparisons and booleans
 * evaluable, so an element can now declare the condition under which it exists
 * instead of every element being unconditional.
 */

import type { Shape, ShapeStyle, RenderDiagnostic } from '../types/conceptSpec';
import {
  evaluate, evaluateOverRange, compile, tryCompile, findUnresolvedSymbols,
} from './solvers/symbolic/evaluator';

// ─── Public types ─────────────────────────────────────────────────────────────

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

export type DiagnosticLevel = RenderDiagnostic['level'];
export type { RenderDiagnostic };

export interface RenderResult {
  shapes: Shape[];
  bounds: [number, number, number, number];
  background?: string;
  /** Everything that went wrong or was substituted. Empty on a clean render. */
  diagnostics: RenderDiagnostic[];
}

// ─── Constants ────────────────────────────────────────────────────────────────

const DEFAULT_BOUNDS: [number, number, number, number] = [-50, -50, 50, 50];
const DEFAULT_BACKGROUND = '#0a0e17';
const DEFAULT_CURVE_POINTS = 150;
const MAX_CURVE_POINTS = 4000;
const DEFAULT_GRID_SIZE = 12;
const MAX_GRID_SIZE = 60;
const DEFAULT_HEATMAP_RES = 64;
const MAX_HEATMAP_RES = 256;
const DEFAULT_BINS = 20;
const MAX_BINS = 200;
const MAX_PARTICLES = 4000;

const PALETTE = ['#60a5fa', '#f97316', '#34d399', '#f472b6', '#a78bfa', '#fbbf24'];

/**
 * Fraction of drawn geometry that must fall inside the declared window before we
 * accept it. Below this, the window is refit to the content.
 *
 * Not 1.0: clipping is a legitimate authorial choice — a wave train running off
 * both edges of a viewport is *correct*, and a curve with one asymptotic spike is
 * better clipped than zoomed out until the interesting part is a flat line. 0.6
 * distinguishes "deliberately cropped" from "the window is in the wrong place".
 */
const MIN_INSIDE_FRACTION = 0.6;

// ─── Evaluation helpers ───────────────────────────────────────────────────────

/**
 * A number, a numeric string, or a formula over `params` — otherwise `fallback`.
 *
 * Everything geometric goes through this. Note the deliberate absence of a
 * "return the string unchanged" branch: a coordinate is a number or it is a bug,
 * and silently passing `"twenty"` through as a coordinate is how NaN reaches the
 * canvas. Strings that are *meant* to stay strings (colours, labels) are read
 * directly off the element instead.
 */
function evalNumber(val: any, params: Record<string, number>, fallback: number): number {
  if (typeof val === 'number') return Number.isFinite(val) ? val : fallback;
  if (typeof val === 'string') {
    const direct = Number(val);
    if (val.trim() !== '' && Number.isFinite(direct)) return direct;
    const compiled = tryCompile(val);
    if (compiled) {
      const out = compiled(params);
      if (Number.isFinite(out)) return out;
    }
  }
  return fallback;
}

function evalCoord(
  val: any,
  params: Record<string, number>,
  fallback: [number, number] = [0, 0],
): [number, number] {
  if (Array.isArray(val) && val.length >= 2) {
    return [evalNumber(val[0], params, fallback[0]), evalNumber(val[1], params, fallback[1])];
  }
  if (val && typeof val === 'object') {
    const x = (val as any).x, y = (val as any).y;
    if (x !== undefined || y !== undefined) {
      return [evalNumber(x, params, fallback[0]), evalNumber(y, params, fallback[1])];
    }
  }
  return fallback;
}

/** Integer count clamped to a hard ceiling, so one bad formula can't allocate a million points. */
function evalCount(val: any, params: Record<string, number>, fallback: number, max: number): number {
  const n = Math.floor(evalNumber(val, params, fallback));
  if (!Number.isFinite(n) || n < 1) return fallback;
  return Math.min(n, max);
}

function evalRange(
  val: any,
  params: Record<string, number>,
  fallback: [number, number],
): [number, number] {
  if (Array.isArray(val) && val.length >= 2) {
    const lo = evalNumber(val[0], params, fallback[0]);
    const hi = evalNumber(val[1], params, fallback[1]);
    return lo <= hi ? [lo, hi] : [hi, lo];
  }
  return fallback;
}

/** `"Mass: {m} kg"` → `"Mass: 2.50 kg"`. An unresolvable `{expr}` is left visible on purpose. */
function interpolateText(text: string, params: Record<string, number>): string {
  if (!text.includes('{')) return text;
  return text.replace(/\{([^}]+)\}/g, (_m, expr: string) => {
    const val = evaluate(expr, params);
    return Number.isFinite(val) ? val.toFixed(2) : expr;
  });
}

/**
 * A deterministic PRNG, seeded per element.
 *
 * `quantum_particles` and `histogram` need randomness, and `Math.random()` would
 * make every frame of a paused simulation look different — the scrubber would
 * shimmer and a rendered frame would never be reproducible for a test. mulberry32
 * keyed off the element index gives each element its own stable speckle.
 */
function makeRng(seed: number): () => number {
  let a = (seed | 0) + 0x6d2b79f5;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ─── Handler contract ─────────────────────────────────────────────────────────

interface ElementContext {
  /** Params plus `t`/`time`, already merged. */
  params: Record<string, number>;
  t: number;
  /** The frame's declared window, for elements that default their own range to it. */
  bounds: [number, number, number, number];
  style: ShapeStyle & Record<string, any>;
  index: number;
  emit: (shape: Shape) => void;
  warn: (message: string, level?: DiagnosticLevel) => void;
}

type ElementHandler = (el: any, ctx: ElementContext) => void;

// ─── Geometric primitives ─────────────────────────────────────────────────────

const handleCircle: ElementHandler = (el, { params, style, emit }) => {
  const center = evalCoord(el.center ?? el.at ?? el.position ?? el.pos, params);
  const r = evalNumber(el.r ?? el.radius ?? el.size, params, 2);
  emit({ kind: 'circle', center, r: Math.abs(r), style });
};

const handleLine: ElementHandler = (el, { params, style, emit }) => {
  const from = evalCoord(el.from ?? el.start ?? el.p1, params);
  const to = evalCoord(el.to ?? el.end ?? el.p2, params);
  emit({ kind: 'line', from, to, style });
};

const handleRect: ElementHandler = (el, { params, style, emit }) => {
  const size = evalCoord(el.size ?? [el.width, el.height], params, [10, 10]);
  // A box is more naturally authored by its centre than its corner, so accept both.
  const origin = el.origin !== undefined || el.pos !== undefined
    ? evalCoord(el.origin ?? el.pos, params)
    : el.center !== undefined
      ? (() => {
          const c = evalCoord(el.center, params);
          return [c[0] - size[0] / 2, c[1] - size[1] / 2] as [number, number];
        })()
      : ([0, 0] as [number, number]);
  emit({ kind: 'rect', origin, size, style });
};

const handleText: ElementHandler = (el, { params, style, emit }) => {
  // `annotation` puts its position in scalar `x`/`y`; every other text-ish
  // element uses a pair. Honouring both is the documented-but-missing fix.
  const at = el.x !== undefined || el.y !== undefined
    ? ([evalNumber(el.x, params, 0), evalNumber(el.y, params, 0)] as [number, number])
    : evalCoord(el.at ?? el.center ?? el.position, params);
  const raw = el.text ?? el.label ?? el.content ?? '';
  emit({ kind: 'text', at, text: interpolateText(String(raw), params), style });
};

const handleArc: ElementHandler = (el, { params, style, emit }) => {
  emit({
    kind: 'arc',
    center: evalCoord(el.center ?? el.at, params),
    r: Math.abs(evalNumber(el.r ?? el.radius, params, 1)),
    startAngle: evalNumber(el.start_angle ?? el.startAngle ?? el.theta1, params, 0),
    endAngle: evalNumber(el.end_angle ?? el.endAngle ?? el.theta2, params, Math.PI),
    style,
  });
};

const handlePolygon: ElementHandler = (el, { params, style, emit, warn }) => {
  const pts = coercePoints(el.points ?? el.vertices, params);
  if (pts.length < 3) {
    warn('polygon needs at least 3 finite vertices');
    return;
  }
  emit({ kind: 'polygon', points: pts, style });
};

const handleEllipse: ElementHandler = (el, { params, style, emit }) => {
  emit({
    kind: 'ellipse',
    center: evalCoord(el.center ?? el.at, params),
    rx: Math.abs(evalNumber(el.rx ?? el.a ?? el.semi_major, params, 1)),
    ry: Math.abs(evalNumber(el.ry ?? el.b ?? el.semi_minor, params, 1)),
    rotation: evalNumber(el.rotation ?? el.angle, params, 0),
    style,
  });
};

const handleArrow: ElementHandler = (el, { params, style, emit }) => {
  const from = evalCoord(el.from ?? el.at ?? el.origin ?? el.tail, params);
  // A force in a free-body diagram is authored as a vector, not as two endpoints.
  const to = el.to !== undefined || el.end !== undefined || el.tip !== undefined
    ? evalCoord(el.to ?? el.end ?? el.tip, params)
    : (() => {
        const v = evalCoord([el.dx ?? el.vx ?? el.fx, el.dy ?? el.vy ?? el.fy], params);
        const scale = evalNumber(el.scale, params, 1);
        return [from[0] + v[0] * scale, from[1] + v[1] * scale] as [number, number];
      })();
  emit({
    kind: 'arrow',
    from,
    to,
    headLength: el.head_length !== undefined ? evalNumber(el.head_length, params, 10) : undefined,
    headWidth: el.head_width !== undefined ? evalNumber(el.head_width, params, 7) : undefined,
    style,
  });
};

function coercePoints(raw: any, params: Record<string, number>): [number, number][] {
  if (!Array.isArray(raw)) return [];
  const out: [number, number][] = [];
  for (const p of raw) {
    const pt = evalCoord(p, params, [NaN, NaN]);
    if (Number.isFinite(pt[0]) && Number.isFinite(pt[1])) out.push(pt);
  }
  return out;
}

// ─── Curves ───────────────────────────────────────────────────────────────────

/**
 * `function_curve` and `waveform` are the same operation — sample `formula` over
 * `x_range` — and differ only in that a waveform's formula references `t`, which
 * is already in the params bag. So one handler serves both.
 */
const handleCurve: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const formula = el.formula ?? el.y_formula ?? el.expr;
  if (typeof formula !== 'string' || formula.trim() === '') {
    // A `path` may carry literal points instead of a formula.
    const pts = coercePoints(el.points, params);
    if (pts.length >= 2) {
      emit({ kind: 'path', points: pts, closed: el.closed === true, style });
    } else {
      warn('curve needs a `formula` (or a `points` array of at least 2 points)');
    }
    return;
  }

  const xVar = el.x_var ?? el.xVar ?? 'x';
  const range = evalRange(el.x_range ?? el.xRange, params, [bounds[0], bounds[2]]);
  const n = evalCount(el.num_points ?? el.numPoints ?? el.resolution, params, DEFAULT_CURVE_POINTS, MAX_CURVE_POINTS);

  const { x, y } = evaluateOverRange(formula, xVar, range[0], range[1], n, params);
  const points: [number, number][] = [];
  for (let i = 0; i < x.length; i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(y[i])) points.push([x[i], y[i]]);
  }
  if (points.length < 2) {
    warn(`curve "${formula}" produced ${points.length} finite point(s) over ${xVar} ∈ [${range[0]}, ${range[1]}]`);
    return;
  }
  // Against `n`, the count we asked for — not against `x.length`, which is what
  // came back. `evaluateOverRange` already drops non-finite samples, so comparing
  // the two arrays it returned can never differ and this diagnostic would never
  // fire. A curve through a pole silently losing points is exactly the case it
  // exists to report.
  if (points.length < n) {
    warn(`curve dropped ${n - points.length} non-finite sample(s) — check for poles in "${formula}"`, 'info');
  }
  emit({ kind: 'path', points, style });
};

/**
 * A particle path, either parametric (x(t), y(t)) or integrated from acceleration.
 *
 * The integrated branch is closed-form on purpose: `ax`/`ay` are constants in
 * every spec that uses this element, so `r = r0 + v0·τ + ½aτ²` is exact and there
 * is nothing to gain from stepping. Anything with a non-constant acceleration
 * belongs in a `model` block, where a real integrator handles it.
 */
const handleTrajectory: ElementHandler = (el, ctx) => {
  const { params, t, style, emit, warn } = ctx;
  const n = evalCount(el.num_points ?? el.resolution, params, DEFAULT_CURVE_POINTS, MAX_CURVE_POINTS);
  const tMax = evalNumber(el.t_max ?? el.tMax ?? el.duration, params, t > 0 ? t : 1);
  const showFull = el.trace === 'full' || el.show_full === true;
  const tEnd = showFull ? tMax : Math.min(t > 0 ? t : tMax, tMax);
  const tVar = el.t_var ?? 'tau';

  const parametric = el.parametric !== false && (el.x_formula !== undefined || el.y_formula !== undefined);

  const points: [number, number][] = [];

  if (parametric) {
    const fx = tryCompile(String(el.x_formula ?? '0'));
    const fy = tryCompile(String(el.y_formula ?? '0'));
    if (!fx || !fy) {
      warn('trajectory could not parse x_formula/y_formula');
      return;
    }
    const scratch: Record<string, number> = { ...params };
    for (let i = 0; i < n; i++) {
      const tau = tEnd * (i / (n - 1));
      // The formula may name its parameter `t` or something else; supply both so
      // `"x_formula": "v0*t"` and `"x_formula": "v0*tau"` both work.
      scratch.t = tau;
      scratch[tVar] = tau;
      const px = fx(scratch);
      const py = fy(scratch);
      if (Number.isFinite(px) && Number.isFinite(py)) points.push([px, py]);
    }
  } else {
    const x0 = evalNumber(el.x0_formula ?? el.x0, params, 0);
    const y0 = evalNumber(el.y0_formula ?? el.y0, params, 0);
    const vx = evalNumber(el.v0x_formula ?? el.v0x ?? el.vx, params, 0);
    const vy = evalNumber(el.v0y_formula ?? el.v0y ?? el.vy, params, 0);
    const ax = evalNumber(el.ax_formula ?? el.ax, params, 0);
    const ay = evalNumber(el.ay_formula ?? el.ay, params, 0);
    for (let i = 0; i < n; i++) {
      const tau = tEnd * (i / (n - 1));
      points.push([
        x0 + vx * tau + 0.5 * ax * tau * tau,
        y0 + vy * tau + 0.5 * ay * tau * tau,
      ]);
    }
  }

  if (points.length < 2) {
    warn('trajectory produced fewer than 2 finite points');
    return;
  }
  emit({ kind: 'path', points, style });

  // The moving body itself, unless the element only wants the path.
  if (el.show_marker !== false) {
    const last = points[points.length - 1];
    const r = evalNumber(el.marker_r ?? el.r, params, 0);
    if (r > 0) {
      emit({ kind: 'circle', center: last, r, style: { ...style, fill: style.fill ?? style.stroke } });
    }
  }
};

// ─── Fields, patterns, distributions ──────────────────────────────────────────

/**
 * Arrow grid over `fx_formula`/`fy_formula`.
 *
 * Arrows are normalised to a fraction of the cell and coloured/scaled by
 * magnitude, because raw field vectors span orders of magnitude — an unnormalised
 * Coulomb field near a charge draws one arrow across the whole canvas and leaves
 * the rest sub-pixel.
 */
const handleVectorField: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const fxRaw = el.fx_formula ?? el.fx ?? el.u_formula;
  const fyRaw = el.fy_formula ?? el.fy ?? el.v_formula;
  const fx = typeof fxRaw === 'string' ? tryCompile(fxRaw) : null;
  const fy = typeof fyRaw === 'string' ? tryCompile(fyRaw) : null;
  if (!fx || !fy) {
    warn('vector_field needs parseable fx_formula and fy_formula');
    return;
  }

  const xVar = el.x_var ?? 'x';
  const yVar = el.y_var ?? 'y';
  const nx = evalCount(el.grid_size ?? el.grid_x, params, DEFAULT_GRID_SIZE, MAX_GRID_SIZE);
  const ny = evalCount(el.grid_y ?? el.grid_size, params, nx, MAX_GRID_SIZE);
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);

  const cellW = (xr[1] - xr[0]) / Math.max(nx, 1);
  const cellH = (yr[1] - yr[0]) / Math.max(ny, 1);
  const maxLen = 0.45 * Math.min(cellW, cellH) * 2;

  const scratch: Record<string, number> = { ...params };
  const samples: { x: number; y: number; u: number; v: number; mag: number }[] = [];
  let maxMag = 0;
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      const x = xr[0] + cellW * (i + 0.5);
      const y = yr[0] + cellH * (j + 0.5);
      scratch[xVar] = x;
      scratch[yVar] = y;
      const u = fx(scratch);
      const v = fy(scratch);
      if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
      const mag = Math.hypot(u, v);
      maxMag = Math.max(maxMag, mag);
      samples.push({ x, y, u, v, mag });
    }
  }
  if (samples.length === 0) {
    warn('vector_field evaluated to no finite samples');
    return;
  }
  if (maxMag === 0) {
    warn('vector_field is identically zero', 'info');
  }

  const norm = el.normalize !== false;
  for (const s of samples) {
    // sqrt keeps weak regions visible while still ranking magnitudes.
    const frac = maxMag > 0 ? Math.sqrt(s.mag / maxMag) : 0;
    const len = norm ? maxLen * frac : Math.min(s.mag, maxLen);
    if (len <= 0) continue;
    const ux = s.u / (s.mag || 1);
    const uy = s.v / (s.mag || 1);
    emit({
      kind: 'arrow',
      from: [s.x - (ux * len) / 2, s.y - (uy * len) / 2],
      to: [s.x + (ux * len) / 2, s.y + (uy * len) / 2],
      headLength: 6,
      headWidth: 5,
      style: { ...style, globalAlpha: (style.globalAlpha ?? 1) * (0.35 + 0.65 * frac) },
    });
  }
};

/** 2D intensity → heatmap grid. Row 0 of the grid is the TOP of the bounds. */
const handleHeatmap: ElementHandler = (el, ctx) => {
  const { params, bounds, emit, warn, style } = ctx;
  const formula = el.formula ?? el.intensity_formula ?? el.expr;
  const compiled = typeof formula === 'string' ? tryCompile(formula) : null;
  if (!compiled) {
    warn('interference_pattern needs a parseable `formula`');
    return;
  }

  const xVar = el.x_var ?? 'x';
  const yVar = el.y_var ?? 'y';
  const declared = Array.isArray(el.bounds) && el.bounds.length === 4
    ? (el.bounds.map((b: any) => evalNumber(b, params, 0)) as [number, number, number, number])
    : ([
        ...evalRange(el.x_range, params, [bounds[0], bounds[2]]),
        ...evalRange(el.y_range, params, [bounds[1], bounds[3]]),
      ].length === 4
      ? ((): [number, number, number, number] => {
          const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
          const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
          return [xr[0], yr[0], xr[1], yr[1]];
        })()
      : bounds);

  const res = evalCount(el.resolution ?? el.grid_size, params, DEFAULT_HEATMAP_RES, MAX_HEATMAP_RES);
  const [xMin, yMin, xMax, yMax] = declared;
  const grid: number[][] = [];
  const scratch: Record<string, number> = { ...params };
  let finite = 0;

  for (let row = 0; row < res; row++) {
    const y = yMax - ((row + 0.5) / res) * (yMax - yMin);
    const line: number[] = new Array(res);
    for (let col = 0; col < res; col++) {
      const x = xMin + ((col + 0.5) / res) * (xMax - xMin);
      scratch[xVar] = x;
      scratch[yVar] = y;
      const v = compiled(scratch);
      line[col] = v;
      if (Number.isFinite(v)) finite++;
    }
    grid.push(line);
  }

  if (finite === 0) {
    warn(`interference_pattern "${formula}" produced no finite values`);
    return;
  }
  emit({
    kind: 'heatmap',
    grid,
    bounds: declared,
    colormap: el.colormap ?? style.colormap ?? 'viridis',
  });
};

/** Bars, not a line: a histogram of a density over `x_range` split into `num_bins`. */
const handleHistogram: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const formula = el.formula ?? el.density_formula ?? el.pdf;
  const compiled = typeof formula === 'string' ? tryCompile(formula) : null;

  const xVar = el.x_var ?? 'x';
  const range = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const bins = evalCount(el.num_bins ?? el.bins, params, DEFAULT_BINS, MAX_BINS);
  const width = (range[1] - range[0]) / bins;

  let heights: number[];

  if (Array.isArray(el.values)) {
    // Literal samples: count them into bins.
    heights = new Array(bins).fill(0);
    for (const raw of el.values) {
      const v = evalNumber(raw, params, NaN);
      if (!Number.isFinite(v)) continue;
      const b = Math.floor((v - range[0]) / width);
      if (b >= 0 && b < bins) heights[b]++;
    }
  } else if (compiled) {
    // A density: the bar height is the density at the bin centre.
    heights = [];
    const scratch: Record<string, number> = { ...params };
    for (let b = 0; b < bins; b++) {
      scratch[xVar] = range[0] + width * (b + 0.5);
      const v = compiled(scratch);
      heights.push(Number.isFinite(v) ? v : 0);
    }
  } else {
    warn('histogram needs either a `formula` or a `values` array');
    return;
  }

  const peak = Math.max(...heights, 0);
  if (peak <= 0) {
    warn('histogram is empty or entirely non-positive', 'info');
    return;
  }
  // Normalise into the frame's vertical extent unless the author fixed a height.
  const target = evalNumber(el.max_height, params, (bounds[3] - bounds[1]) * 0.8);
  const baseline = evalNumber(el.baseline, params, 0);
  const gap = width * (el.bar_gap !== undefined ? evalNumber(el.bar_gap, params, 0.1) : 0.1);

  for (let b = 0; b < bins; b++) {
    const h = (heights[b] / peak) * target;
    if (!(h > 0)) continue;
    emit({
      kind: 'rect',
      origin: [range[0] + b * width + gap / 2, baseline],
      size: [Math.max(width - gap, width * 0.1), h],
      style: { fill: style.fill ?? PALETTE[0], stroke: style.stroke ?? 'transparent', ...style },
    });
  }
};

/**
 * PhET's signature energy bars: named categories, one bar each, shared scale.
 *
 * Separate from `histogram` because the axes mean different things — a histogram
 * bins a continuum, a bar chart labels discrete quantities — and conflating them
 * is why energy-bar visuals kept coming out as smooth curves.
 */
const handleBarChart: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const raw = el.bars ?? el.items ?? el.categories;
  if (!Array.isArray(raw) || raw.length === 0) {
    warn('bar_chart needs a `bars` array of {label, formula|value}');
    return;
  }

  const entries = raw.map((b: any, i: number) => ({
    label: String(b.label ?? b.name ?? b.id ?? `#${i + 1}`),
    value: evalNumber(b.formula ?? b.value ?? b.expr, params, 0),
    color: b.color ?? b.style?.fill ?? PALETTE[i % PALETTE.length],
  }));

  const finite = entries.filter(e => Number.isFinite(e.value));
  if (finite.length === 0) {
    warn('bar_chart: no bar evaluated to a finite value');
    return;
  }
  // Scale to the largest magnitude so negative bars (e.g. bound-state potential
  // energy) hang below the axis at the same scale as positive ones.
  const peak = Math.max(...finite.map(e => Math.abs(e.value)), 0);
  const x0 = evalNumber(el.x ?? el.origin_x, params, bounds[0] + (bounds[2] - bounds[0]) * 0.1);
  const x1 = evalNumber(el.x_end, params, bounds[0] + (bounds[2] - bounds[0]) * 0.9);
  const baseline = evalNumber(el.baseline, params, bounds[1] + (bounds[3] - bounds[1]) * 0.15);
  const maxH = evalNumber(el.max_height, params, (bounds[3] - baseline) * 0.8);
  const slot = (x1 - x0) / entries.length;
  const barW = slot * (el.bar_width_fraction !== undefined ? evalNumber(el.bar_width_fraction, params, 0.6) : 0.6);

  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const cx = x0 + slot * (i + 0.5);
    const h = peak > 0 ? (e.value / peak) * maxH : 0;
    if (Number.isFinite(h) && h !== 0) {
      emit({
        kind: 'rect',
        // A negative bar is drawn downward from the baseline, so its origin drops.
        origin: [cx - barW / 2, h >= 0 ? baseline : baseline + h],
        size: [barW, Math.abs(h)],
        style: { fill: e.color, stroke: 'transparent' },
      });
    }
    if (el.show_labels !== false) {
      emit({
        kind: 'text',
        at: [cx, baseline - (bounds[3] - bounds[1]) * 0.05],
        text: e.label,
        style: { fill: e.color, textAlign: 'center', ...style },
      });
    }
    if (el.show_values === true) {
      emit({
        kind: 'text',
        at: [cx, (h >= 0 ? baseline + h : baseline + h) + (bounds[3] - bounds[1]) * 0.03],
        text: e.value.toFixed(2),
        style: { fill: e.color, textAlign: 'center', ...style },
      });
    }
  }

  if (el.show_axis !== false) {
    emit({
      kind: 'line',
      from: [x0 - slot * 0.2, baseline],
      to: [x1 + slot * 0.2, baseline],
      style: { stroke: 'rgba(255,255,255,0.35)', lineWidth: 1 },
    });
  }
};

/**
 * Particle-by-particle emission against a probability density — the double-slit
 * "one photon at a time" build-up.
 *
 * Inverse-CDF sampling on a discretised `prob_formula`, so the histogram of hits
 * converges to the declared density rather than to a uniform smear. Seeded, so a
 * paused frame is stable.
 */
const handleQuantumParticles: ElementHandler = (el, ctx) => {
  const { params, bounds, style, index, emit, warn } = ctx;
  const probRaw = el.prob_formula ?? el.probability_formula ?? el.intensity_formula ?? el.formula;
  const compiled = typeof probRaw === 'string' ? tryCompile(probRaw) : null;
  if (!compiled) {
    warn('quantum_particles needs a parseable `prob_formula`');
    return;
  }

  const yVar = el.y_var ?? 'y';
  const source = evalCoord(el.source, params, [bounds[0], (bounds[1] + bounds[3]) / 2]);
  const targetX = evalNumber(el.target_x ?? el.screen_x, params, bounds[2]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
  const count = evalCount(el.count ?? el.num_particles ?? el.particles, params, 400, MAX_PARTICLES);
  const r = evalNumber(el.r ?? el.particle_r, params, (bounds[3] - bounds[1]) * 0.004);

  // Discretise the density and build its CDF once.
  const nBins = 512;
  const cdf = new Float64Array(nBins);
  const scratch: Record<string, number> = { ...params };
  let total = 0;
  for (let i = 0; i < nBins; i++) {
    scratch[yVar] = yr[0] + ((i + 0.5) / nBins) * (yr[1] - yr[0]);
    const p = compiled(scratch);
    total += Number.isFinite(p) && p > 0 ? p : 0;
    cdf[i] = total;
  }
  if (total <= 0) {
    warn(`quantum_particles: "${probRaw}" is non-positive everywhere on y ∈ [${yr[0]}, ${yr[1]}]`);
    return;
  }

  const rng = makeRng(index * 7919 + 13);
  for (let k = 0; k < count; k++) {
    const target = rng() * total;
    // Binary search the CDF.
    let lo = 0, hi = nBins - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < target) lo = mid + 1; else hi = mid;
    }
    const y = yr[0] + ((lo + rng()) / nBins) * (yr[1] - yr[0]);
    emit({
      kind: 'circle',
      center: [targetX, y],
      r,
      style: { fill: style.fill ?? style.stroke ?? '#9ae6ff', stroke: 'transparent', globalAlpha: style.globalAlpha ?? 0.75 },
    });
  }

  if (el.show_beam !== false) {
    emit({
      kind: 'line',
      from: source,
      to: [targetX, source[1]],
      style: { stroke: 'rgba(154,230,255,0.25)', lineDash: [4, 4], lineWidth: 1 },
    });
  }
};

/** A container element: `items: [{type, ...}]`, each dispatched as its own element. */
const handleGeometric: ElementHandler = (el, ctx) => {
  const items = el.items ?? el.shapes ?? el.parts;
  if (!Array.isArray(items) || items.length === 0) {
    ctx.warn('geometric needs an `items` array');
    return;
  }
  for (const item of items) {
    // Items name their type the same way top-level elements do; a bare {x, y}
    // point is the one shorthand worth supporting because `geometric` is
    // documented as "Points/lines/circles".
    const type = item.type ?? item.kind
      ?? (item.x !== undefined && item.y !== undefined && item.text === undefined ? 'point' : undefined);
    const handler = type ? HANDLERS[normalizeType(String(type))] : undefined;
    if (!handler) {
      ctx.warn(`geometric item of unknown type "${type}"`);
      continue;
    }
    const merged = { ...item };
    if (item.x !== undefined && item.y !== undefined && item.center === undefined && type === 'point') {
      merged.center = [item.x, item.y];
    }
    handler(merged, { ...ctx, style: { ...ctx.style, ...(item.style ?? {}) } });
  }
};

// ─── Decoration and instrumentation ───────────────────────────────────────────

const handleAxes: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit } = ctx;
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
  const ox = evalNumber(el.origin_x, params, 0);
  const oy = evalNumber(el.origin_y, params, 0);
  const axisStyle: ShapeStyle = { stroke: style.stroke ?? 'rgba(255,255,255,0.35)', lineWidth: style.lineWidth ?? 1 };

  emit({ kind: 'line', from: [xr[0], oy], to: [xr[1], oy], style: axisStyle });
  emit({ kind: 'line', from: [ox, yr[0]], to: [ox, yr[1]], style: axisStyle });

  const tick = evalNumber(el.tick, params, 0);
  if (tick > 0) {
    const len = (yr[1] - yr[0]) * 0.012;
    const maxTicks = 200; // a runaway `tick` of 1e-6 would otherwise emit millions
    let emitted = 0;
    for (let x = Math.ceil(xr[0] / tick) * tick; x <= xr[1] && emitted < maxTicks; x += tick, emitted++) {
      emit({ kind: 'line', from: [x, oy - len], to: [x, oy + len], style: axisStyle });
    }
    emitted = 0;
    const lenX = (xr[1] - xr[0]) * 0.012;
    for (let y = Math.ceil(yr[0] / tick) * tick; y <= yr[1] && emitted < maxTicks; y += tick, emitted++) {
      emit({ kind: 'line', from: [ox - lenX, y], to: [ox + lenX, y], style: axisStyle });
    }
  }

  if (el.x_label) {
    emit({ kind: 'text', at: [xr[1], oy - (yr[1] - yr[0]) * 0.05], text: String(el.x_label), style: { fill: axisStyle.stroke, textAlign: 'right' } });
  }
  if (el.y_label) {
    emit({ kind: 'text', at: [ox + (xr[1] - xr[0]) * 0.02, yr[1]], text: String(el.y_label), style: { fill: axisStyle.stroke } });
  }
};

const handleGrid: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
  const spacing = evalNumber(el.spacing ?? el.step, params, (xr[1] - xr[0]) / 10);
  if (!(spacing > 0)) {
    warn('grid needs a positive `spacing`');
    return;
  }
  const gridStyle: ShapeStyle = { stroke: style.stroke ?? 'rgba(255,255,255,0.08)', lineWidth: style.lineWidth ?? 1 };
  const maxLines = 400;
  let n = 0;
  for (let x = Math.ceil(xr[0] / spacing) * spacing; x <= xr[1] && n < maxLines; x += spacing, n++) {
    emit({ kind: 'line', from: [x, yr[0]], to: [x, yr[1]], style: gridStyle });
  }
  n = 0;
  for (let y = Math.ceil(yr[0] / spacing) * spacing; y <= yr[1] && n < maxLines; y += spacing, n++) {
    emit({ kind: 'line', from: [xr[0], y], to: [xr[1], y], style: gridStyle });
  }
};

/** Zigzag coil between two points — the visual every spring-mass scene needs. */
const handleSpring: ElementHandler = (el, ctx) => {
  const { params, style, emit } = ctx;
  const from = evalCoord(el.from ?? el.start ?? el.anchor, params);
  const to = evalCoord(el.to ?? el.end, params);
  const coils = Math.max(1, evalCount(el.coils ?? el.turns, params, 8, 200));
  const amp = evalNumber(el.amplitude ?? el.width, params, 0);

  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const len = Math.hypot(dx, dy);
  if (len < 1e-12) {
    emit({ kind: 'line', from, to, style });
    return;
  }
  const ux = dx / len, uy = dy / len;
  // Perpendicular, and an amplitude that defaults to a fixed fraction of the
  // rest length so a compressed spring visibly bulges instead of flattening.
  const a = amp > 0 ? amp : len * 0.08;
  // Straight lead-ins at each end, as a real spring has.
  const lead = evalNumber(el.lead, params, len * 0.12);
  const bodyLen = Math.max(len - 2 * lead, len * 0.1);

  const points: [number, number][] = [from];
  points.push([from[0] + ux * lead, from[1] + uy * lead]);
  const segments = coils * 2;
  for (let i = 1; i < segments; i++) {
    const s = lead + (bodyLen * i) / segments;
    const sign = i % 2 === 1 ? 1 : -1;
    points.push([from[0] + ux * s - uy * a * sign, from[1] + uy * s + ux * a * sign]);
  }
  points.push([from[0] + ux * (lead + bodyLen), from[1] + uy * (lead + bodyLen)]);
  points.push(to);
  emit({ kind: 'path', points, style });
};

/** A rod from a pivot at a given angle — measured from straight down, as pendulums are. */
const handlePendulumArm: ElementHandler = (el, ctx) => {
  const { params, style, emit } = ctx;
  const pivot = evalCoord(el.pivot ?? el.from ?? el.at, params);
  const L = evalNumber(el.length ?? el.L ?? el.r, params, 1);
  const theta = evalNumber(el.angle ?? el.theta, params, 0);
  const bob: [number, number] = [pivot[0] + L * Math.sin(theta), pivot[1] - L * Math.cos(theta)];
  emit({ kind: 'line', from: pivot, to: bob, style });
  const r = evalNumber(el.bob_r ?? el.r, params, L * 0.08);
  if (r > 0) {
    emit({ kind: 'circle', center: bob, r, style: { ...style, fill: style.fill ?? style.stroke ?? PALETTE[0] } });
  }
  if (el.show_pivot !== false) {
    emit({ kind: 'circle', center: pivot, r: r * 0.3, style: { fill: 'rgba(255,255,255,0.6)', stroke: 'transparent' } });
  }
};

/**
 * (x(param), y(param)) over a parameter sweep — the phase portrait of a 2D system,
 * or any parametric curve. `param` defaults to `s`.
 */
const handleParametric: ElementHandler = (el, ctx) => {
  const { params, style, emit, warn } = ctx;
  const fx = typeof (el.x_formula ?? el.fx) === 'string' ? tryCompile(el.x_formula ?? el.fx) : null;
  const fy = typeof (el.y_formula ?? el.fy) === 'string' ? tryCompile(el.y_formula ?? el.fy) : null;
  if (!fx || !fy) {
    warn('phase_portrait/parametric needs parseable x_formula and y_formula');
    return;
  }
  const pVar = el.param ?? el.param_var ?? 's';
  const range = evalRange(el.param_range ?? el.s_range, params, [0, 2 * Math.PI]);
  const n = evalCount(el.num_points, params, DEFAULT_CURVE_POINTS, MAX_CURVE_POINTS);
  const scratch: Record<string, number> = { ...params };
  const points: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const s = range[0] + ((range[1] - range[0]) * i) / (n - 1);
    scratch[pVar] = s;
    const px = fx(scratch);
    const py = fy(scratch);
    if (Number.isFinite(px) && Number.isFinite(py)) points.push([px, py]);
  }
  if (points.length < 2) {
    warn('phase_portrait produced fewer than 2 finite points');
    return;
  }
  emit({ kind: 'path', points, closed: el.closed === true, style });
};

/**
 * Strip chart of a scalar's history up to now.
 *
 * Rendered by *re-evaluating* the formula over past times, not by accumulating
 * state across calls: `renderAllElements` must stay a pure function of `(params,
 * t)` or scrubbing backwards would show a trace that never shortens.
 */
const handleTimeSeries: ElementHandler = (el, ctx) => {
  const { params, t, bounds, style, emit, warn } = ctx;
  const formula = el.formula ?? el.expr ?? el.y_formula;
  const compiled = typeof formula === 'string' ? tryCompile(formula) : null;
  if (!compiled) {
    warn('time_series needs a parseable `formula`');
    return;
  }
  const window = evalNumber(el.window ?? el.duration, params, 10);
  const n = evalCount(el.num_points, params, 200, MAX_CURVE_POINTS);
  const t0 = Math.max(0, t - window);
  const scratch: Record<string, number> = { ...params };
  const raw: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const tau = t0 + ((t - t0) * i) / Math.max(n - 1, 1);
    scratch.t = tau;
    scratch.time = tau;
    const v = compiled(scratch);
    if (Number.isFinite(v)) raw.push([tau, v]);
  }
  if (raw.length < 2) {
    warn('time_series produced fewer than 2 finite points', 'info');
    return;
  }

  // Map t → the element's x extent and value → its y extent, so a strip chart can
  // sit in a corner of a scene whose world coordinates are metres.
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
  let vMin = Infinity, vMax = -Infinity;
  for (const [, v] of raw) { vMin = Math.min(vMin, v); vMax = Math.max(vMax, v); }
  const vSpan = vMax - vMin || 1;
  const tSpan = (t - t0) || 1;
  const points = raw.map(([tau, v]) => [
    xr[0] + ((tau - t0) / tSpan) * (xr[1] - xr[0]),
    yr[0] + ((v - vMin) / vSpan) * (yr[1] - yr[0]),
  ] as [number, number]);
  emit({ kind: 'path', points, style });

  if (el.show_frame !== false) {
    emit({
      kind: 'rect',
      origin: [xr[0], yr[0]],
      size: [xr[1] - xr[0], yr[1] - yr[0]],
      style: { stroke: 'rgba(255,255,255,0.2)', fill: 'transparent', lineWidth: 1 },
    });
  }
};

/** A dial: needle plus arc, for speed/temperature readouts. */
const handleGauge: ElementHandler = (el, ctx) => {
  const { params, style, emit } = ctx;
  const center = evalCoord(el.center ?? el.at, params);
  const r = evalNumber(el.r ?? el.radius, params, 1);
  const value = evalNumber(el.value ?? el.formula, params, 0);
  const min = evalNumber(el.min, params, 0);
  const max = evalNumber(el.max, params, 1);
  // 240° of sweep, opening downward — the standard analogue-dial layout.
  const a0 = (-30 * Math.PI) / 180;
  const a1 = (210 * Math.PI) / 180;
  const frac = max === min ? 0 : Math.min(1, Math.max(0, (value - min) / (max - min)));
  const angle = a0 + (a1 - a0) * frac;

  emit({ kind: 'arc', center, r, startAngle: a0, endAngle: a1, style: { stroke: style.stroke ?? 'rgba(255,255,255,0.3)', lineWidth: style.lineWidth ?? 2 } });
  emit({
    kind: 'line',
    from: center,
    to: [center[0] + r * 0.85 * Math.cos(angle), center[1] + r * 0.85 * Math.sin(angle)],
    style: { stroke: style.fill ?? PALETTE[1], lineWidth: (style.lineWidth ?? 2) + 1 },
  });
  emit({ kind: 'circle', center, r: r * 0.06, style: { fill: style.fill ?? PALETTE[1], stroke: 'transparent' } });
  if (el.label) {
    emit({ kind: 'text', at: [center[0], center[1] - r * 0.35], text: interpolateText(String(el.label), params), style: { textAlign: 'center', ...style } });
  }
};

/** A grid of up/down spins — Ising, magnetisation, lattice models. */
const handleSpinGrid: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const nx = evalCount(el.nx ?? el.grid_size ?? el.n, params, 16, 128);
  const ny = evalCount(el.ny ?? el.grid_size ?? el.n, params, nx, 128);
  const formula = el.spin_formula ?? el.formula;
  const compiled = typeof formula === 'string' ? tryCompile(formula) : null;
  const values = Array.isArray(el.values) ? el.values : null;
  if (!compiled && !values) {
    warn('spin_grid needs a `spin_formula` or a `values` grid');
    return;
  }
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);
  const cellW = (xr[1] - xr[0]) / nx;
  const cellH = (yr[1] - yr[0]) / ny;
  const half = Math.min(cellW, cellH) * 0.38;
  const scratch: Record<string, number> = { ...params };
  const iVar = el.i_var ?? 'i';
  const jVar = el.j_var ?? 'j';

  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      let s: number;
      if (values) {
        const row = values[j];
        s = Number(Array.isArray(row) ? row[i] : NaN);
      } else {
        scratch[iVar] = i;
        scratch[jVar] = j;
        scratch.x = xr[0] + cellW * (i + 0.5);
        scratch.y = yr[0] + cellH * (j + 0.5);
        s = compiled!(scratch);
      }
      if (!Number.isFinite(s) || s === 0) continue;
      const cx = xr[0] + cellW * (i + 0.5);
      const cy = yr[0] + cellH * (j + 0.5);
      const dir = s > 0 ? 1 : -1;
      emit({
        kind: 'arrow',
        from: [cx, cy - half * dir],
        to: [cx, cy + half * dir],
        headLength: 5,
        headWidth: 4,
        style: { stroke: dir > 0 ? (style.stroke ?? '#f97316') : (style.fill ?? '#60a5fa'), lineWidth: style.lineWidth ?? 1.5 },
      });
    }
  }
};

/** Level curves of f(x, y) by marching-squares-free linear interpolation per cell edge. */
const handleContour: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const formula = el.formula ?? el.expr;
  const compiled = typeof formula === 'string' ? tryCompile(formula) : null;
  if (!compiled) {
    warn('contour needs a parseable `formula`');
    return;
  }
  const xVar = el.x_var ?? 'x';
  const yVar = el.y_var ?? 'y';
  const res = evalCount(el.resolution ?? el.grid_size, params, 48, 200);
  const xr = evalRange(el.x_range, params, [bounds[0], bounds[2]]);
  const yr = evalRange(el.y_range, params, [bounds[1], bounds[3]]);

  const scratch: Record<string, number> = { ...params };
  const f: number[][] = [];
  let vMin = Infinity, vMax = -Infinity;
  for (let j = 0; j <= res; j++) {
    const row: number[] = [];
    for (let i = 0; i <= res; i++) {
      scratch[xVar] = xr[0] + ((xr[1] - xr[0]) * i) / res;
      scratch[yVar] = yr[0] + ((yr[1] - yr[0]) * j) / res;
      const v = compiled(scratch);
      row.push(v);
      if (Number.isFinite(v)) { vMin = Math.min(vMin, v); vMax = Math.max(vMax, v); }
    }
    f.push(row);
  }
  if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
    warn(`contour "${formula}" produced no finite values`);
    return;
  }

  const levels: number[] = Array.isArray(el.levels)
    ? el.levels.map((L: any) => evalNumber(L, params, NaN)).filter(Number.isFinite)
    : (() => {
        const k = evalCount(el.num_levels, params, 8, 40);
        return Array.from({ length: k }, (_, i) => vMin + ((vMax - vMin) * (i + 1)) / (k + 1));
      })();

  const dx = (xr[1] - xr[0]) / res;
  const dy = (yr[1] - yr[0]) / res;

  // Per cell, emit the segment(s) where the level crosses an edge. Drawn as
  // independent short segments rather than stitched loops: stitching buys
  // smoother joins and costs a topology pass that would not change what a viewer
  // sees at this resolution.
  for (const level of levels) {
    const color = style.stroke ?? PALETTE[levels.indexOf(level) % PALETTE.length];
    for (let j = 0; j < res; j++) {
      for (let i = 0; i < res; i++) {
        const x0 = xr[0] + dx * i, y0 = yr[0] + dy * j;
        const v00 = f[j][i], v10 = f[j][i + 1], v01 = f[j + 1][i], v11 = f[j + 1][i + 1];
        if (![v00, v10, v01, v11].every(Number.isFinite)) continue;
        const crossings: [number, number][] = [];
        const edge = (
          va: number, vb: number,
          ax: number, ay: number, bx: number, by: number,
        ) => {
          if ((va - level) * (vb - level) > 0) return;
          if (va === vb) return;
          const s = (level - va) / (vb - va);
          crossings.push([ax + (bx - ax) * s, ay + (by - ay) * s]);
        };
        edge(v00, v10, x0, y0, x0 + dx, y0);
        edge(v10, v11, x0 + dx, y0, x0 + dx, y0 + dy);
        edge(v11, v01, x0 + dx, y0 + dy, x0, y0 + dy);
        edge(v01, v00, x0, y0 + dy, x0, y0);
        for (let c = 0; c + 1 < crossings.length; c += 2) {
          emit({
            kind: 'line',
            from: crossings[c],
            to: crossings[c + 1],
            style: { stroke: color, lineWidth: style.lineWidth ?? 1.2 },
          });
        }
      }
    }
  }
};

/** Straight light rays from `origin` at given angles, optionally reflecting off y = 0. */
const handleRayDiagram: ElementHandler = (el, ctx) => {
  const { params, bounds, style, emit, warn } = ctx;
  const origin = evalCoord(el.origin ?? el.source ?? el.from, params);
  const raysRaw = el.rays ?? el.angles;
  const length = evalNumber(el.length, params, Math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]));
  let angles: number[];
  if (Array.isArray(raysRaw)) {
    angles = raysRaw.map((a: any) => evalNumber(typeof a === 'object' ? (a.angle ?? a.theta) : a, params, NaN))
      .filter(Number.isFinite);
  } else {
    const n = evalCount(el.num_rays, params, 5, 200);
    const spread = evalNumber(el.spread, params, Math.PI / 3);
    const center = evalNumber(el.direction, params, 0);
    angles = Array.from({ length: n }, (_, i) => center - spread / 2 + (spread * i) / Math.max(n - 1, 1));
  }
  if (angles.length === 0) {
    warn('ray_diagram has no finite ray angles');
    return;
  }
  for (const a of angles) {
    emit({
      kind: 'line',
      from: origin,
      to: [origin[0] + length * Math.cos(a), origin[1] + length * Math.sin(a)],
      style: { stroke: style.stroke ?? '#fbbf24', lineWidth: style.lineWidth ?? 1.2, ...style },
    });
  }
  if (el.show_source !== false) {
    emit({ kind: 'circle', center: origin, r: evalNumber(el.source_r, params, length * 0.01), style: { fill: style.stroke ?? '#fbbf24', stroke: 'transparent' } });
  }
};

/** Smooth track through control points — a quadratic Bézier chain, so it is C¹. */
const handleTrackSpline: ElementHandler = (el, ctx) => {
  const { params, style, emit, warn } = ctx;
  const pts = coercePoints(el.points ?? el.control_points, params);
  if (pts.length < 2) {
    warn('track_spline needs at least 2 control points');
    return;
  }
  if (pts.length === 2) {
    emit({ kind: 'line', from: pts[0], to: pts[1], style });
    return;
  }
  // Midpoint construction: each interior control point becomes a Bézier control,
  // with segment ends at edge midpoints. That is what makes the joins smooth.
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    const start: [number, number] = i === 0 ? a : [(pts[i - 1][0] + a[0]) / 2, (pts[i - 1][1] + a[1]) / 2];
    const end: [number, number] = i === pts.length - 2 ? b : [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    emit({ kind: 'quad_bezier', from: start, control: a, to: end, style });
  }
};

const handleImage: ElementHandler = (el, ctx) => {
  const { params, style, emit, warn } = ctx;
  const src = el.src ?? el.url ?? el.href;
  if (typeof src !== 'string' || src === '') {
    warn('image needs a `src`');
    return;
  }
  const size = evalCoord(el.size ?? [el.width, el.height], params, [1, 1]);
  const origin = el.origin !== undefined
    ? evalCoord(el.origin, params)
    : el.center !== undefined
      ? (() => {
          const c = evalCoord(el.center, params);
          return [c[0] - size[0] / 2, c[1] - size[1] / 2] as [number, number];
        })()
      : ([0, 0] as [number, number]);
  emit({ kind: 'image', src, origin, size, style });
};

/** A ruler with tick marks and a length readout — PhET's measuring tool. */
const handleRuler: ElementHandler = (el, ctx) => {
  const { params, style, emit } = ctx;
  const from = evalCoord(el.from ?? el.at ?? el.origin, params);
  const to = el.to !== undefined
    ? evalCoord(el.to, params)
    : ([from[0] + evalNumber(el.length, params, 1), from[1]] as [number, number]);
  const dx = to[0] - from[0], dy = to[1] - from[1];
  const len = Math.hypot(dx, dy);
  const lineStyle: ShapeStyle = { stroke: style.stroke ?? 'rgba(255,255,255,0.7)', lineWidth: style.lineWidth ?? 1.5 };
  emit({ kind: 'line', from, to, style: lineStyle });
  if (len < 1e-12) return;
  const ux = dx / len, uy = dy / len;
  const tick = evalNumber(el.tick, params, len / 10);
  const tickLen = len * 0.03;
  if (tick > 0) {
    const n = Math.min(Math.floor(len / tick), 200);
    for (let i = 0; i <= n; i++) {
      const s = tick * i;
      const major = i % 5 === 0;
      const h = tickLen * (major ? 2 : 1);
      emit({
        kind: 'line',
        from: [from[0] + ux * s, from[1] + uy * s],
        to: [from[0] + ux * s - uy * h, from[1] + uy * s + ux * h],
        style: lineStyle,
      });
    }
  }
  if (el.show_length !== false) {
    emit({
      kind: 'text',
      at: [(from[0] + to[0]) / 2 - uy * tickLen * 4, (from[1] + to[1]) / 2 + ux * tickLen * 4],
      text: el.label ? interpolateText(String(el.label), params) : len.toFixed(2),
      style: { fill: lineStyle.stroke, textAlign: 'center' },
    });
  }
};

// ─── Dispatch table ───────────────────────────────────────────────────────────

/**
 * Element type → handler.
 *
 * Aliases are entries, not a preprocessing step, so `Object.keys` is the honest
 * answer to "what can I write?" and the diagnostic for an unknown type can list
 * it. Domain nouns (`mass`, `rod`, `block`) are first-class keys because that is
 * what a physics author reaches for and what the model emits.
 */
const HANDLERS: Record<string, ElementHandler> = {
  // primitives
  circle: handleCircle,
  point: handleCircle,
  dot: handleCircle,
  mass: handleCircle,
  point_mass: handleCircle,
  particle: handleCircle,
  charge: handleCircle,
  ball: handleCircle,
  planet: handleCircle,

  line: handleLine,
  rod: handleLine,
  string: handleLine,
  segment: handleLine,
  wall: handleLine,
  floor: handleLine,
  surface: handleLine,

  rect: handleRect,
  rectangle: handleRect,
  box: handleRect,
  block: handleRect,
  bar: handleRect,

  text: handleText,
  label: handleText,
  annotation: handleText,

  arc: handleArc,
  angle: handleArc,

  polygon: handlePolygon,
  triangle: handlePolygon,
  wedge: handlePolygon,

  ellipse: handleEllipse,
  oval: handleEllipse,
  orbit: handleEllipse,

  arrow: handleArrow,
  vector: handleArrow,
  force: handleArrow,
  velocity: handleArrow,

  // curves
  path: handleCurve,
  curve: handleCurve,
  plot: handleCurve,
  function: handleCurve,
  function_curve: handleCurve,
  waveform: handleCurve,
  wave: handleCurve,

  trajectory: handleTrajectory,
  projectile: handleTrajectory,

  parametric: handleParametric,
  phase_portrait: handleParametric,
  parametric_curve: handleParametric,

  // fields and distributions
  vector_field: handleVectorField,
  field: handleVectorField,
  flow_field: handleVectorField,

  interference_pattern: handleHeatmap,
  heatmap: handleHeatmap,
  intensity_map: handleHeatmap,
  density_map: handleHeatmap,

  contour: handleContour,
  contour_plot: handleContour,
  equipotential: handleContour,

  histogram: handleHistogram,
  bar_chart: handleBarChart,
  energy_bars: handleBarChart,

  quantum_particles: handleQuantumParticles,
  particle_emission: handleQuantumParticles,

  spin_grid: handleSpinGrid,
  lattice: handleSpinGrid,

  // composites and instruments
  geometric: handleGeometric,
  group: handleGeometric,

  axes: handleAxes,
  axis: handleAxes,
  grid: handleGrid,
  ruler: handleRuler,
  gauge: handleGauge,
  dial: handleGauge,

  spring: handleSpring,
  coil: handleSpring,
  pendulum_arm: handlePendulumArm,
  pendulum: handlePendulumArm,

  time_series: handleTimeSeries,
  strip_chart: handleTimeSeries,

  ray_diagram: handleRayDiagram,
  rays: handleRayDiagram,

  track_spline: handleTrackSpline,
  track: handleTrackSpline,
  spline: handleTrackSpline,

  image: handleImage,
  sprite: handleImage,
};

/** The type names an element may declare, for docs and diagnostics. */
export const SUPPORTED_ELEMENT_TYPES: readonly string[] = Object.keys(HANDLERS).sort();

function normalizeType(raw: string): string {
  return raw.trim().toLowerCase().replace(/[\s-]+/g, '_');
}

/**
 * `static_shape` is a wrapper, not a shape: it declares its real type in `kind`.
 * Resolved here rather than in the table because it changes which handler runs.
 */
function resolveType(el: any): string | undefined {
  const declared = el.type ?? el.element_type ?? el.kind ?? el.shape ?? el.object;
  if (declared === undefined) return undefined;
  let name = normalizeType(String(declared));
  if (name === 'static_shape' || name === 'shape' || name === 'static') {
    const inner = el.kind ?? el.shape ?? el.subtype;
    if (inner !== undefined) name = normalizeType(String(inner));
  }
  return name;
}

/**
 * Last-resort structural inference — deliberately narrower than the old one.
 *
 * The old chain ended in "has a `center` or an `at`? call it a circle", which
 * turned every typo into a dot. These four rules each require a field pair that
 * has exactly one sensible reading, and even when one matches, the caller still
 * gets a diagnostic. A type nobody can infer draws nothing and says so.
 */
function inferType(el: any): string | undefined {
  if (el.from !== undefined && el.to !== undefined) return 'line';
  if (el.center !== undefined && (el.r !== undefined || el.radius !== undefined)) return 'circle';
  if (el.origin !== undefined && el.size !== undefined) return 'rect';
  if (el.formula !== undefined || Array.isArray(el.points)) return 'path';
  return undefined;
}

// ─── Bounds ───────────────────────────────────────────────────────────────────

function shapeExtent(shape: Shape, acc: [number, number, number, number]): void {
  const add = (x: number, y: number) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    acc[0] = Math.min(acc[0], x);
    acc[1] = Math.min(acc[1], y);
    acc[2] = Math.max(acc[2], x);
    acc[3] = Math.max(acc[3], y);
  };
  switch (shape.kind) {
    case 'line': case 'arrow':
      add(shape.from[0], shape.from[1]); add(shape.to[0], shape.to[1]); break;
    case 'quad_bezier':
      add(shape.from[0], shape.from[1]); add(shape.to[0], shape.to[1]);
      add(shape.control[0], shape.control[1]); break;
    case 'circle': case 'arc':
      add(shape.center[0] - shape.r, shape.center[1] - shape.r);
      add(shape.center[0] + shape.r, shape.center[1] + shape.r); break;
    case 'ellipse':
      add(shape.center[0] - shape.rx, shape.center[1] - shape.ry);
      add(shape.center[0] + shape.rx, shape.center[1] + shape.ry); break;
    case 'path': case 'polygon':
      for (const p of shape.points) add(p[0], p[1]); break;
    case 'rect': case 'image':
      add(shape.origin[0], shape.origin[1]);
      add(shape.origin[0] + shape.size[0], shape.origin[1] + shape.size[1]); break;
    case 'text':
      add(shape.at[0], shape.at[1]); break;
    case 'heatmap':
      add(shape.bounds[0], shape.bounds[1]); add(shape.bounds[2], shape.bounds[3]); break;
  }
}

/** Fraction of a shape's own extent that lies inside `bounds`, by sampled corners. */
function insideFraction(shapes: Shape[], bounds: [number, number, number, number]): number {
  let inside = 0, total = 0;
  const [xMin, yMin, xMax, yMax] = bounds;
  for (const shape of shapes) {
    const ext: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
    shapeExtent(shape, ext);
    if (!Number.isFinite(ext[0])) continue;
    // Sample the shape's own bounding box corners plus its centre: cheap, and it
    // distinguishes "mostly visible" from "one corner clipped".
    const xs = [ext[0], (ext[0] + ext[2]) / 2, ext[2]];
    const ys = [ext[1], (ext[1] + ext[3]) / 2, ext[3]];
    for (const x of xs) {
      for (const y of ys) {
        total++;
        if (x >= xMin && x <= xMax && y >= yMin && y <= yMax) inside++;
      }
    }
  }
  return total === 0 ? 1 : inside / total;
}

function fitBounds(shapes: Shape[]): [number, number, number, number] | null {
  const acc: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const s of shapes) shapeExtent(s, acc);
  if (!Number.isFinite(acc[0]) || !Number.isFinite(acc[2])) return null;
  let [xMin, yMin, xMax, yMax] = acc;
  // A degenerate extent (all shapes on one line, or a single point) has no scale
  // of its own, so give it one rather than dividing by zero downstream.
  const w = xMax - xMin, h = yMax - yMin;
  const pad = 0.08;
  if (w <= 0) { const s = Math.max(Math.abs(xMin), 1); xMin -= s * 0.5; xMax += s * 0.5; }
  if (h <= 0) { const s = Math.max(Math.abs(yMin), 1); yMin -= s * 0.5; yMax += s * 0.5; }
  const padX = (xMax - xMin) * pad;
  const padY = (yMax - yMin) * pad;
  return [xMin - padX, yMin - padY, xMax + padX, yMax + padY];
}

// ─── Entry point ──────────────────────────────────────────────────────────────

/**
 * Interpret a `RenderInstructions` block into shapes plus diagnostics.
 *
 * Pure in `(instructions, params, t)`: same inputs, same output, every time. That
 * is what makes scrubbing a timeline coherent and makes these frames testable.
 */
export function renderAllElements(
  instructions: RenderInstructions,
  params: Record<string, number>,
  t: number,
): RenderResult {
  const diagnostics: RenderDiagnostic[] = [];
  const shapes: Shape[] = [];
  const evalParams: Record<string, number> = { ...params, t, time: t };

  const cs = instructions?.coordinate_system;
  let declaredBounds: [number, number, number, number] | null = null;
  if (cs?.x_range && cs?.y_range) {
    const xr = evalRange(cs.x_range, evalParams, [DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[2]]);
    const yr = evalRange(cs.y_range, evalParams, [DEFAULT_BOUNDS[1], DEFAULT_BOUNDS[3]]);
    if (xr[1] > xr[0] && yr[1] > yr[0]) {
      declaredBounds = [xr[0], yr[0], xr[1], yr[1]];
    } else {
      diagnostics.push({
        level: 'warning', element: -1, type: '<frame>',
        message: `coordinate_system is degenerate (x_range ${JSON.stringify(cs.x_range)}, y_range ${JSON.stringify(cs.y_range)}); fitting to content instead`,
      });
    }
  }
  const bounds: [number, number, number, number] = declaredBounds ?? [...DEFAULT_BOUNDS];

  const elements = Array.isArray(instructions?.elements) ? instructions.elements : [];

  for (let index = 0; index < elements.length; index++) {
    const el = elements[index];
    if (!el || typeof el !== 'object') {
      diagnostics.push({ level: 'error', element: index, type: '<invalid>', message: 'element is not an object' });
      continue;
    }

    const declared = resolveType(el);
    const push = (level: DiagnosticLevel, message: string) =>
      diagnostics.push({ level, element: index, type: declared ?? '<untyped>', message });

    // `visible_when` gates existence, not styling: a hidden element emits nothing.
    if (el.visible_when !== undefined) {
      const cond = el.visible_when;
      if (typeof cond === 'boolean') {
        if (!cond) continue;
      } else if (typeof cond === 'string') {
        const compiled = tryCompile(cond);
        if (!compiled) {
          push('warning', `visible_when "${cond}" did not parse; showing the element`);
        } else {
          // Checked before evaluating, because an undefined symbol evaluates to a
          // number rather than failing: `"undefined_symbol > 0"` is a well-formed
          // comparison that is quietly false, so the element would vanish and the
          // author would get no diagnostic at all. Hiding physics over a typo is
          // the worse of the two failures, so this fails open and says why.
          const unresolved = findUnresolvedSymbols(cond, evalParams);
          if (unresolved.length > 0) {
            push(
              'warning',
              `visible_when "${cond}" references undefined symbol(s) ${unresolved.join(', ')}; showing the element`,
            );
          } else {
            const v = compiled(evalParams);
            if (!Number.isFinite(v)) {
              push('warning', `visible_when "${cond}" evaluated to ${v}; showing the element`);
            } else if (v === 0) {
              continue;
            }
          }
        }
      }
    }

    let handler = declared ? HANDLERS[declared] : undefined;

    if (!handler) {
      const inferred = inferType(el);
      if (inferred) {
        handler = HANDLERS[inferred];
        push(
          declared ? 'warning' : 'info',
          declared
            ? `unknown element type "${declared}"; inferred "${inferred}" from its fields. Known types: ${SUPPORTED_ELEMENT_TYPES.join(', ')}`
            : `element has no "type"; inferred "${inferred}" from its fields`,
        );
      } else {
        push(
          'error',
          declared
            ? `unknown element type "${declared}" and no recognisable field pattern; nothing drawn. Known types: ${SUPPORTED_ELEMENT_TYPES.join(', ')}`
            : `element has no "type" and no recognisable field pattern; nothing drawn`,
        );
        continue;
      }
    }

    const before = shapes.length;
    const diagnosticsBefore = diagnostics.length;
    const style = (el.style ?? {}) as ShapeStyle & Record<string, any>;
    try {
      handler(el, {
        params: evalParams,
        t,
        bounds,
        style,
        index,
        emit: (s) => { shapes.push(s); },
        warn: (message, level = 'warning') => push(level, message),
      });
    } catch (e) {
      // Roll back a partial emission: half a vector field is more confusing than none.
      shapes.length = before;
      push('error', `handler threw: ${e instanceof Error ? e.message : String(e)}`);
    }

    /**
     * A handler that drew nothing lost content the author asked for, so its own
     * complaint is promoted to an error.
     *
     * This is what makes `level === 'error'` a usable gate. Without it, "unknown
     * element type" is an error while "your vector_field's fx_formula does not
     * parse" is a warning — even though both render the same blank space, and the
     * second is the more common bug. Doing it here rather than at each bail-out
     * means a new handler cannot forget.
     *
     * A handler that considered drawing nothing *correct* said so with `'info'`,
     * and that judgement survives: a vector field that is identically zero is a
     * physical state (the midpoint between equal charges), not a spec defect.
     */
    if (shapes.length === before) {
      for (let d = diagnosticsBefore; d < diagnostics.length; d++) {
        if (diagnostics[d].level === 'warning') diagnostics[d].level = 'error';
      }
    }
  }

  // Auto-fit: a window that contains almost nothing that was drawn is a window in
  // the wrong place, and it renders as a blank canvas with no explanation.
  let finalBounds = bounds;
  if (shapes.length > 0) {
    const fitted = fitBounds(shapes);
    if (!declaredBounds) {
      if (fitted) finalBounds = fitted;
    } else {
      const frac = insideFraction(shapes, declaredBounds);
      if (frac < MIN_INSIDE_FRACTION && fitted) {
        finalBounds = fitted;
        diagnostics.push({
          level: 'warning', element: -1, type: '<frame>',
          message: `only ${(frac * 100).toFixed(0)}% of drawn geometry falls inside coordinate_system `
            + `[${declaredBounds.map(n => n.toFixed(2)).join(', ')}]; refit to `
            + `[${finalBounds.map(n => n.toFixed(2)).join(', ')}]`,
        });
      }
    }
  }

  return {
    shapes,
    bounds: finalBounds,
    background: instructions?.background || DEFAULT_BACKGROUND,
    diagnostics,
  };
}

// Kept exported: callers outside this module compile formulas against the same
// evaluator, and re-exporting it here means they do not need to know where it lives.
export { compile };
