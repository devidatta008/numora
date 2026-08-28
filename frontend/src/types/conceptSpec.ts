/**
 * Numora — Concept Spec TypeScript Types
 *
 * These types mirror the shared JSON Schema (conceptSpec.schema.json).
 * They are the single source of truth for the frontend's understanding
 * of what a Concept Spec looks like.
 */

// ─── Domain Taxonomy (§5.2) ───────────────────────────────────────────────────

export type Domain =
  | 'mechanics'
  | 'waves_and_optics'
  | 'electromagnetism'
  | 'thermodynamics'
  | 'quantum'
  | 'fluid_dynamics'
  | 'math_calculus'
  | 'math_linear_algebra'
  | 'math_probability_stats'
  | 'math_geometry';

export type Difficulty = 'beginner' | 'intermediate' | 'advanced';

export type ControlType = 'slider' | 'dropdown' | 'toggle' | 'number_input';

export type RenderType = 'canvas_2d' | 'webgl_3d' | 'plot';

export type SimulationType = 'analytic' | 'integrated';

// ─── Variable ─────────────────────────────────────────────────────────────────

export interface Variable {
  id: string;
  symbol?: string;
  label: string;
  unit?: string;
  default: number | string;
  min?: number;
  max?: number;
  step?: number;
  control: ControlType;
  options?: string[];
}

// ─── Derived Quantity ─────────────────────────────────────────────────────────

export interface DerivedQuantity {
  id: string;
  symbol?: string;
  formula: string;
  unit?: string;
  explanation?: string;
}

// ─── Governing Equation ───────────────────────────────────────────────────────

export interface GoverningEquation {
  name: string;
  latex: string;
}

// ─── Render Config ────────────────────────────────────────────────────────────

export interface RenderLayer {
  element: string;
  bind?: string[];
}

export interface RenderConfig {
  type: RenderType;
  scene: string;
  layers: RenderLayer[];
}

// ─── Simulation Config ────────────────────────────────────────────────────────

export interface SimulationConfig {
  type: SimulationType;
  time_dependent: boolean;
  update_fn_ref?: string;
}

// ─── Predict-Observe-Explain ──────────────────────────────────────────────────

export interface POEQuestion {
  question: string;
  options: string[];
  correct: number;
  explanation: string;
}

// ─── Validation Config ────────────────────────────────────────────────────────

export interface DimensionalCheck {
  expression: string;
  expected_unit: string;
}

export interface SanityRange {
  variable: string;
  min: number;
  max: number;
}

export interface ValidationConfig {
  conserved_quantities?: string[];
  dimensional_checks?: DimensionalCheck[];
  sanity_ranges?: SanityRange[];
}

// ─── Render Instructions (for AI-generated concepts) ──────────────────────────

export interface RenderInstructionElement {
  type: string;
  formula?: string;
  x_var?: string;
  y_var?: string;
  t_var?: string;
  x_range?: [number, number];
  y_range?: [number, number];
  variables?: Record<string, string>;
  style?: ShapeStyle & Record<string, any>;
  label?: string;
  [key: string]: any;
}

export interface RenderInstructionCoordinateSystem {
  x_range: [number, number];
  y_range: [number, number];
  x_label?: string;
  y_label?: string;
}

export interface RenderInstructions {
  type: 'canvas_2d' | 'plot';
  coordinate_system: RenderInstructionCoordinateSystem;
  background?: string;
  elements: RenderInstructionElement[];
}

// ─── Declarative Model Block ──────────────────────────────────────────────────
//
// The `model` block is what lets a spec declare a *system* instead of pre-solving
// it into pixel formulas of `t`. `engine/model_runner.ts` compiles these formulas
// and integrates them; render elements then bind to the resolved state by name,
// so `"center": ["L*sin(theta)", "-L*cos(theta)"]` works because `theta` came out
// of a solver rather than out of a hand-written `cos(w*t)`.
//
// The types live here rather than in the engine because they are part of the spec
// contract that the backend, the schema, and the renderer all read.

/** Solver family. `engine/model_runner.ts::SUPPORTED_MODEL_KINDS` lists what is wired. */
export type ModelKind =
  | "ode"
  | "nbody"
  | "collisions"
  | "wave1d"
  | "wave2d"
  | "field"
  | "circuit"
  | "md"
  | "schrodinger"
  | "stochastic"
  | "rigidbody"
  | "constrained"
  | "analytic";

export interface ModelInvariantSpec {
  name: string;
  /** Formula over params and state variables, e.g. `0.5*m*v^2`. */
  expr: string;
  /** Relative drift above which the conservation badge should call this broken. */
  tolerance?: number;
}

export type ModelEventAction = "reflect" | "stop" | "set" | "observe";

export interface ModelEventSpec {
  name?: string;
  /**
   * Firing condition. A comparison (`"y < 0"`) becomes a signed guard plus a
   * crossing direction; a bare expression (`"y"`) becomes the guard directly and
   * takes its direction from `direction`.
   */
  when: string;
  /** Default `"observe"` — record the time, change nothing. */
  action?: ModelEventAction;
  /** `"reflect"`: coefficient of restitution. Formula or number, default 1. */
  restitution?: string | number;
  /** `"reflect"`: state variable to negate. Inferred from `derivatives` if absent. */
  velocity?: string;
  /** `"reflect"`: state variable to snap onto `wall`. Inferred from `when`. */
  position?: string;
  /** `"reflect"`: where the wall is. Default: the guard's constant side, else 0. */
  wall?: string | number;
  /** `"set"`: state variable to overwrite. */
  target?: string;
  /** `"set"`: value to write. */
  value?: string | number;
  direction?: "up" | "down" | "any";
  cooldown?: string | number;
  max_count?: number;
}

export interface ModelSpec {
  kind: ModelKind;
  /** Ordered state vector. Defaults to the keys of `derivatives`. */
  state?: string[];
  /** `state name -> dy/dt formula`. May use `t`, params, and state names. */
  derivatives?: Record<string, string>;
  /** `state name -> value at t0`. May use params but not state names. */
  initial?: Record<string, string | number>;
  integrator?: "rk4" | "rk45" | "euler";
  invariants?: ModelInvariantSpec[];
  events?: ModelEventSpec[];
  /** `analytic` kind: `name -> formula of t`. No integration is performed. */
  expressions?: Record<string, string>;
  /** Integration horizon. Falls back to a `t_max`/`duration` param, then 10. */
  t_max?: number | string;
  /** Initial/fixed step. Omit to let the integrator choose. */
  dt?: number | string;
  /** Minimum stored samples; also caps the integrator's step. Default 600. */
  samples?: number;
  [key: string]: unknown;
}

// ─── Full Concept Spec ────────────────────────────────────────────────────────

export interface ConceptSpec {
  id: string;
  title: string;
  domain: string;
  difficulty: "beginner" | "intermediate" | "advanced";
  short_description: string;
  variables: Variable[];
  derived_quantities: DerivedQuantity[];
  governing_equations: GoverningEquation[];
  render: {
    type: "canvas_2d" | "plot" | "webgl3d";
    scene: string;
    layers?: string[];
  };
  simulation: {
    type: "analytic" | "integrated";
    time_dependent: boolean;
    update_fn_ref: string;
  };
  controls: string[]; // references variable ids
  narration: string[];
  validation: {
    conserved_quantities: string[];
    dimensional_checks: string[];
    sanity_ranges: Record<string, [number, number]>;
  };
  /** Structured rendering directives for AI-generated concepts */
  render_instructions?: RenderInstructions;
  /**
   * Declarative dynamical system. When present, `engine/model_runner.ts`
   * integrates it and the scene binds render elements to the resolved state by
   * name. Absent → the scene behaves exactly as it did before Phase 3.
   */
  model?: ModelSpec;
}

// Runtime Scene Interface (Frontend only)

export interface Scene3DModule {
  computeFrame: (params: Record<string, number | string>, t: number) => { shapes: any[] };
}

export interface ShapeStyle {
  stroke?: string;
  fill?: string;
  lineWidth?: number;
  lineDash?: number[];
  font?: string;
  textAlign?: CanvasTextAlign;
  textBaseline?: CanvasTextBaseline;
  globalAlpha?: number;
}
export type Shape =
  | { kind: 'line'; from: [number, number]; to: [number, number]; style?: ShapeStyle }
  | { kind: 'circle'; center: [number, number]; r: number; style?: ShapeStyle }
  | { kind: 'path'; points: [number, number][]; closed?: boolean; style?: ShapeStyle }
  | { kind: 'rect'; origin: [number, number]; size: [number, number]; style?: ShapeStyle }
  | { kind: 'arc'; center: [number, number]; r: number; startAngle: number; endAngle: number; style?: ShapeStyle }
  | { kind: 'text'; at: [number, number]; text: string; style?: ShapeStyle }
  | { kind: 'heatmap'; grid: number[][]; bounds: [number, number, number, number]; colormap?: string }
  /**
   * Closed region. Overlaps `path` with `closed: true`, but is worth its own kind:
   * a polygon is a region, so it always closes and it is meaningless with fewer
   * than three vertices — both of which the interpreter can then enforce instead
   * of guessing what a two-point "closed path" meant.
   */
  | { kind: 'polygon'; points: [number, number][]; style?: ShapeStyle }
  /** Axis-aligned unless `rotation` (radians, CCW in world space) is given. */
  | { kind: 'ellipse'; center: [number, number]; rx: number; ry: number; rotation?: number; style?: ShapeStyle }
  /**
   * Line with a head at `to`. `headLength`/`headWidth` are **pixels**, not world
   * units: a free-body-diagram arrowhead must stay legible whether the world
   * spans 2 metres or 2 astronomical units, so the head does not scale with the
   * view the way the shaft does.
   */
  | { kind: 'arrow'; from: [number, number]; to: [number, number]; headLength?: number; headWidth?: number; style?: ShapeStyle }
  /** Single quadratic Bézier segment — one control point, for smooth arcs and field lines. */
  | { kind: 'quad_bezier'; from: [number, number]; control: [number, number]; to: [number, number]; style?: ShapeStyle }
  /** Bitmap placed in world space. `src` may be a URL, data URI, or preloaded image key. */
  | { kind: 'image'; src: string; origin: [number, number]; size: [number, number]; style?: ShapeStyle };

/**
 * Something the element interpreter could not do, or did differently than asked.
 *
 * Carried on the frame rather than logged and forgotten, because the only caller
 * that can act on "your coordinate_system excludes your own trajectory" is a
 * validator or an author-facing panel, and neither can read `console.warn`.
 */
export interface RenderDiagnostic {
  level: 'error' | 'warning' | 'info';
  /** Index into `render_instructions.elements`, or -1 for whole-frame diagnostics. */
  element: number;
  /** The element's declared type, or `'<frame>'`. */
  type: string;
  message: string;
}

export interface FrameDescription {
  /** World-space coordinate bounds: [xMin, yMin, xMax, yMax] */
  bounds: [number, number, number, number];
  /** Background color (optional, defaults to transparent) */
  background?: string;
  /** Ordered list of shapes to draw */
  shapes: Shape[];
  /** Interpretation problems, if any. Absent or empty means a clean render. */
  diagnostics?: RenderDiagnostic[];
}

// ─── Scene Module Contract (§6.3) ─────────────────────────────────────────────
// Every scene module must export a function matching this signature.

export interface SceneModule {
  /**
   * Pure function: given current parameter values and a time t (0 if static),
   * return a declarative FrameDescription — NOT direct canvas calls.
   */
  computeFrame(params: Record<string, number | string>, t: number, spec?: ConceptSpec): FrameDescription;
}

// ─── Plot Data (for render.type = 'plot') ─────────────────────────────────────

export interface PlotSeries {
  x: number[];
  y: number[];
  label?: string;
  style?: {
    color?: string;
    lineWidth?: number;
    lineDash?: number[];
  };
}

export interface PlotAnnotation {
  type: 'point' | 'vline' | 'hline' | 'text';
  x?: number;
  y?: number;
  label?: string;
  style?: ShapeStyle;
}

export interface PlotFrame {
  /** X-axis bounds: [min, max] */
  xRange: [number, number];
  /** Y-axis bounds: [min, max] */
  yRange: [number, number];
  /** X-axis label */
  xLabel?: string;
  /** Y-axis label */
  yLabel?: string;
  /** Data series to plot */
  series: PlotSeries[];
  /** Annotations (points, lines, labels) */
  annotations?: PlotAnnotation[];
}

export interface PlotSceneModule {
  /**
   * Pure function: given current parameter values and a time t,
   * return a PlotFrame describing what to draw.
   */
  computePlot(params: Record<string, number | string>, t: number, spec?: ConceptSpec): PlotFrame;
}
