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
  | { kind: 'heatmap'; grid: number[][]; bounds: [number, number, number, number]; colormap?: string };

export interface FrameDescription {
  /** World-space coordinate bounds: [xMin, yMin, xMax, yMax] */
  bounds: [number, number, number, number];
  /** Background color (optional, defaults to transparent) */
  background?: string;
  /** Ordered list of shapes to draw */
  shapes: Shape[];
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
