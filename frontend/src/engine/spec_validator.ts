/**
 * Numora — Spec Validator (headless dry-run)
 *
 * Phase 5's spec_validator.ts: integrate N steps, render M frames, assert
 * shapes non-empty, all coords finite, >=60% inside bounds, frames differ for
 * time_dependent sims, invariants within tolerance, each slider measurably
 * changes output.
 *
 * Why a headless dry-run rather than just catching errors at render time?
 * Because a spec that renders a blank canvas is indistinguishable from a
 * correct one, visually, until a user complains. The validator makes "the
 * physics is correct" a checkable claim that can gate publication.
 *
 * This module runs entirely in JS — no canvas, no DOM. It uses the same
 * renderAllElements / runModel / sampleModel path that the live renderer
 * does, so a spec that passes here will render correctly in the player.
 *
 * Three deliberate choices about failure semantics:
 *
 * Never throws. A malformed spec is a finding, not a crash. The repair
 * loop needs the diagnosis, not a stack trace.
 *
 * Errors vs warnings are claims about correctness. error means the spec
 * provably cannot render a correct physics simulation. warning means the
 * spec may work but shows signs that it probably will not.
 *
 * Per-step diagnostics are human-readable. They are the input to the LLM
 * repair prompt in backend/ai_service.py::generate_concept, so they must be
 * precise enough for the LLM to act on without additional context.
 */

import type { ConceptSpec } from '../types/conceptSpec';
import { renderAllElements } from './physics_elements';
import { runModel, sampleModel, worstDrift } from './model_runner';
import { checkSpecDimensions, formatReport } from './dimensional_check';

// ─── Result types ─────────────────────────────────────────────────────────────

export type ValidationLevel = 'error' | 'warning' | 'info';

export interface ValidationFinding {
  level: ValidationLevel;
  step: string;
  message: string;
}

export interface SpecValidationResult {
  /**
   * False iff at least one error-level finding was produced.
   * warning and info do not fail the spec; they inform the repair prompt.
   */
  ok: boolean;
  findings: ValidationFinding[];
  /** Convenience accessors. */
  errors: ValidationFinding[];
  warnings: ValidationFinding[];
  /** Aggregate timing, for the repair-loop budget. */
  durationMs: number;
}

// ─── Configuration ────────────────────────────────────────────────────────────

export interface SpecValidatorOptions {
  /** Simulation frames rendered during the render check. Default 10. */
  frameCount?: number;
  /**
   * Minimum fraction of rendered shapes that must fall inside the declared
   * coordinate window. Default 0.6.
   */
  minInsideFraction?: number;
  /**
   * Maximum relative drift of model invariants across the integration.
   * Default 0.05 (5%).
   */
  maxInvariantDrift?: number;
  /**
   * Minimum fractional change in shape count when a slider is tweaked +/-10%.
   * Below this the slider is considered to do nothing. Default 0.01 (1%).
   */
  minSliderEffect?: number;
  /**
   * Number of slider values to probe when checking sensitivity.
   * Default: all sliders.
   */
  maxSlidersChecked?: number;
}

const DEFAULT_FRAME_COUNT = 10;
const DEFAULT_MIN_INSIDE = 0.6;
const DEFAULT_MAX_DRIFT = 0.05;
const DEFAULT_MIN_SLIDER_EFFECT = 0.01;

// ─── Internal helpers ─────────────────────────────────────────────────────────

function defaultParams(spec: ConceptSpec): Record<string, number> {
  const p: Record<string, number> = {};
  for (const v of spec.variables ?? []) {
    const n = Number(v.default);
    p[v.id] = Number.isFinite(n) ? n : 0;
  }
  return p;
}

/**
 * Resolved params at time t — merges solver state when a model block exists.
 * Never throws; returns plain params on any model error.
 */
function paramsAt(
  spec: ConceptSpec,
  base: Record<string, number>,
  t: number,
): Record<string, number> {
  if (!spec.model) return { ...base, t };
  try {
    return sampleModel(spec.model, base, t).params;
  } catch {
    return { ...base, t };
  }
}

interface ShapeStats {
  total: number;
  finite: number;
  inside: number;
  /**
   * Sum of all representative x+y coordinates for finite shapes.
   * Used as a lightweight positional fingerprint: two frames that differ only
   * in shape positions (not counts) will have different coordSums. This lets
   * the slider-sensitivity check catch the common case where a slider moves
   * objects without creating or destroying them — e.g. a pendulum bob's angle,
   * a spring's compression, a charge's field-line density.
   */
  coordSum: number;
}

/**
 * Render one frame and compute shape statistics without a canvas.
 *
 * "Inside" means the shape's representative coordinate lies within the declared
 * bounds — we use the first coordinate of the shape for shapes that are single
 * points, and the bounding box centroid for paths. The check is deliberately
 * lenient (one coordinate per shape, not every vertex) because an intentionally
 * clipped wave or a pendulum arm that transiently overshoots by a pixel are not
 * bugs.
 */
function renderStats(
  spec: ConceptSpec,
  params: Record<string, number>,
  t: number,
): ShapeStats {
  if (!spec.render_instructions) {
    return { total: 0, finite: 0, inside: 0, coordSum: 0 };
  }

  const { shapes, bounds } = renderAllElements(
    spec.render_instructions as any,
    params,
    t,
  );

  const [xMin, yMin, xMax, yMax] = bounds;
  let finite = 0;
  let inside = 0;
  let coordSum = 0;

  for (const shape of shapes) {
    // Extract a representative point per shape.
    let px: number | undefined;
    let py: number | undefined;

    switch (shape.kind) {
      case 'circle':
        [px, py] = shape.center;
        break;
      case 'line':
        px = (shape.from[0] + shape.to[0]) / 2;
        py = (shape.from[1] + shape.to[1]) / 2;
        break;
      case 'path':
      case 'polygon':
        if (shape.points.length > 0) {
          px = shape.points.reduce((s, p) => s + p[0], 0) / shape.points.length;
          py = shape.points.reduce((s, p) => s + p[1], 0) / shape.points.length;
        }
        break;
      case 'rect':
        px = shape.origin[0] + shape.size[0] / 2;
        py = shape.origin[1] + shape.size[1] / 2;
        break;
      case 'text':
        [px, py] = shape.at;
        break;
      case 'arc':
      case 'ellipse':
        [px, py] = shape.center;
        break;
      case 'arrow':
        px = (shape.from[0] + shape.to[0]) / 2;
        py = (shape.from[1] + shape.to[1]) / 2;
        break;
      case 'heatmap':
        px = (shape.bounds[0] + shape.bounds[2]) / 2;
        py = (shape.bounds[1] + shape.bounds[3]) / 2;
        break;
      case 'quad_bezier':
        px = shape.control[0];
        py = shape.control[1];
        break;
      case 'image':
        px = shape.origin[0] + shape.size[0] / 2;
        py = shape.origin[1] + shape.size[1] / 2;
        break;
    }

    if (px === undefined || py === undefined) continue;
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;

    finite++;
    coordSum += px + py;

    // Generous +/-50% tolerance: the declared window is often tighter than the
    // full physics range, and clipping is legitimate. What we want to catch is
    // "everything is at the origin because a formula failed".
    const margin = 0.5;
    const w = xMax - xMin;
    const h = yMax - yMin;
    if (
      px >= xMin - margin * w &&
      px <= xMax + margin * w &&
      py >= yMin - margin * h &&
      py <= yMax + margin * h
    ) {
      inside++;
    }
  }

  return { total: shapes.length, finite, inside, coordSum };
}

// ─── Main entry point ─────────────────────────────────────────────────────────

/**
 * Validate a spec end-to-end without a browser.
 *
 * Never throws; returns findings for every failure mode the blueprint
 * enumerates. Use result.ok as the publication gate and result.findings
 * as the LLM repair prompt.
 */
export function validateSpec(
  spec: ConceptSpec,
  options: SpecValidatorOptions = {},
): SpecValidationResult {
  const start = Date.now();
  const findings: ValidationFinding[] = [];

  const frameCount = options.frameCount ?? DEFAULT_FRAME_COUNT;
  const minInsideFraction = options.minInsideFraction ?? DEFAULT_MIN_INSIDE;
  const maxInvariantDrift = options.maxInvariantDrift ?? DEFAULT_MAX_DRIFT;
  const minSliderEffect = options.minSliderEffect ?? DEFAULT_MIN_SLIDER_EFFECT;

  const add = (level: ValidationLevel, step: string, message: string): void => {
    findings.push({ level, step, message });
  };

  // ── 0. Guard against a completely malformed spec ──────────────────────────
  if (!spec || typeof spec !== 'object') {
    add('error', 'schema', 'spec is not an object');
    return buildResult(findings, start);
  }

  // ── 1. Dimensional consistency check ─────────────────────────────────────
  //
  // `dimensional_check.ts` checks derived_quantities, model.derivatives, and
  // model.invariants. For model blocks, the checker often cannot resolve ODE
  // state variable units (e.g. theta=dimensionless from `deg`, omega=unknown
  // because model.state has no `unit` annotation), which produces false-positive
  // errors on physically correct pendulum/oscillator specs.
  //
  // Policy: only `derived_quantity`, `dimensional_check`, and `sanity_range`
  // errors are hard failures. `model_derivative` and `model_invariant` errors
  // are downgraded to warnings because state variable unit inference is
  // fundamentally incomplete without explicit annotations on every state variable.
  // This matches the blueprint's intent: dimensional checking gates publication
  // of derived_quantities (the human-facing formulas), not ODE internals.
  try {
    const dimReport = checkSpecDimensions(spec);

    // Partition findings by source
    const hardErrorSources = new Set([
      'derived_quantity', 'dimensional_check', 'sanity_range', 'variable',
    ] as const);

    const hardErrors = dimReport.findings.filter(
      (f) => f.level === 'error' && hardErrorSources.has(f.source as any),
    );
    const modelErrors = dimReport.findings.filter(
      (f) => f.level === 'error' &&
        (f.source === 'model_derivative' || f.source === 'model_invariant'),
    );
    const anyWarning = dimReport.findings.some((f) => f.level === 'warning');

    if (hardErrors.length > 0) {
      // Build a filtered report with only the hard errors to avoid noise
      const filtered = {
        ...dimReport,
        findings: hardErrors,
        ok: false,
      };
      add('error', 'dimensional', `Dimensional analysis failed: ${formatReport(filtered)}`);
    }

    // Model-block dimensional problems are warnings, not errors.
    // They indicate missing unit annotations on state variables — worth fixing
    // for completeness, but not evidence of wrong physics.
    if (modelErrors.length > 0) {
      const modelLines = modelErrors
        .map((f) => `[${f.source}] ${f.target}: ${f.message}`)
        .join('\n');
      add(
        'warning',
        'dimensional',
        `Model block dimensional warnings (state variable units unannotated): ` +
          `\n${modelLines}\n` +
          `Add unit annotations to model.state entries to resolve.`,
      );
    }

    if (anyWarning && hardErrors.length === 0 && modelErrors.length === 0) {
      add('warning', 'dimensional', `Dimensional warnings: ${formatReport(dimReport)}`);
    }
  } catch (e) {
    add('warning', 'dimensional', `Dimensional check threw: ${e}`);
  }

  // ── 2. Model integration check ────────────────────────────────────────────
  //
  // If the spec declares a model block, run it and assert:
  //   - run.supported is true (unwired kind is an error, not a degraded render)
  //   - all states are finite (a NaN/Inf state variable means a formula is wrong)
  //   - integration completed (terminated early means an event loop or stiff problem)
  const baseParams = defaultParams(spec);

  if (spec.model) {
    try {
      const run = runModel(spec.model, baseParams);

      if (!run.supported) {
        add(
          'error',
          'model_integration',
          `model.kind "${spec.model.kind}" is not wired in the model runner. ` +
            `Supported kinds: ${run.warnings.join('; ')}`,
        );
      } else {
        // State finiteness
        const badStateCount = run.states.filter((s) => !s.every(Number.isFinite)).length;
        if (badStateCount > 0) {
          add(
            'error',
            'model_integration',
            `Integration produced ${badStateCount} non-finite state vector(s). ` +
              `Check that all derivatives evaluate to finite values for the default parameters.`,
          );
        }

        // Completion
        if (!run.completed && run.terminatedBy !== 'reached_t1') {
          const severity: ValidationLevel = run.terminatedBy === 'non_finite' ? 'error' : 'warning';
          add(
            severity,
            'model_integration',
            `Integration terminated early: "${run.terminatedBy}". ` +
              (run.terminatedBy === 'non_finite'
                ? 'A derivative or event action returned NaN or Infinity.'
                : 'Consider reducing t_max or fixing stiff parameters.'),
          );
        }

        // Invariant drift
        const drift = worstDrift(run);
        if (Number.isFinite(drift) && drift > maxInvariantDrift) {
          add(
            'warning',
            'model_invariants',
            `Worst invariant relative drift is ${(drift * 100).toFixed(2)}%, ` +
              `above the ${(maxInvariantDrift * 100).toFixed(0)}% threshold. ` +
              (spec.model.integrator === 'euler' || spec.model.integrator === 'rk4'
                ? `The "${spec.model.integrator}" integrator is non-symplectic; ` +
                  `consider "verlet" or "semi_implicit" for long-run energy conservation.`
                : `Consider whether the invariant formula or the integration horizon is correct.`),
          );
        }

        // Surface model warnings
        for (const w of run.warnings) {
          add('warning', 'model_integration', w);
        }
      }
    } catch (e) {
      add('error', 'model_integration', `runModel threw: ${e}`);
    }
  }

  // ── 3. Render check ───────────────────────────────────────────────────────
  //
  // Render M frames across the declared time range. For each:
  //   - shapes.length > 0 (a blank canvas is a failure)
  //   - all shape coordinates are finite
  //   - >= minInsideFraction of shapes are inside the declared window
  if (spec.render_instructions) {
    const horizon =
      spec.model && typeof spec.model.t_max === 'number'
        ? spec.model.t_max
        : 10;
    const times = Array.from(
      { length: frameCount },
      (_, i) => (i / Math.max(frameCount - 1, 1)) * horizon,
    );

    let emptyFrames = 0;
    let infFrames = 0;
    let outsideFrames = 0;

    for (const t of times) {
      const resolved = paramsAt(spec, baseParams, t);
      let stats: ShapeStats;
      try {
        stats = renderStats(spec, resolved, t);
      } catch (e) {
        add('error', 'render', `renderAllElements threw at t=${t.toFixed(2)}: ${e}`);
        continue;
      }

      if (stats.total === 0) {
        emptyFrames++;
      } else {
        if (stats.finite < stats.total) infFrames++;
        const insideFraction = stats.finite > 0 ? stats.inside / stats.finite : 0;
        if (insideFraction < minInsideFraction) outsideFrames++;
      }
    }

    if (emptyFrames === frameCount) {
      add(
        'error',
        'render',
        `All ${frameCount} rendered frames were empty (0 shapes). ` +
          `The render_instructions may be missing elements, or every element's ` +
          `visible_when condition evaluates to false for the default parameters.`,
      );
    } else if (emptyFrames > 0) {
      add(
        'warning',
        'render',
        `${emptyFrames}/${frameCount} frames were empty. ` +
          `Check that elements do not disappear entirely during normal playback.`,
      );
    }

    if (infFrames > 0) {
      add(
        'error',
        'render',
        `${infFrames}/${frameCount} frames contained non-finite shape coordinates. ` +
          `A formula is evaluating to NaN or Infinity for some parameters.`,
      );
    }

    if (outsideFrames > frameCount / 2) {
      add(
        'warning',
        'render',
        `${outsideFrames}/${frameCount} frames had <${Math.round(minInsideFraction * 100)}% ` +
          `of shapes inside the declared coordinate_system. ` +
          `Consider widening the coordinate window or checking that formulas produce values in the expected range.`,
      );
    }
  } else if (!spec.render?.scene) {
    add(
      'warning',
      'render',
      'spec has no render_instructions and no registered scene. ' +
        'It will render a blank canvas for all generated specs.',
    );
  }

  // ── 4. Time-dependence check ──────────────────────────────────────────────
  //
  // A time-dependent spec must produce different output at t=0 and t=1.
  // A spec whose animation never moves is a static image with a play button.
  if (spec.simulation?.time_dependent && spec.render_instructions) {
    try {
      const params0 = paramsAt(spec, baseParams, 0);
      const params1 = paramsAt(spec, baseParams, 1);
      const stats0 = renderStats(spec, params0, 0);
      const stats1 = renderStats(spec, params1, 1);

      // Model state difference: if the spec has a model block, compare state at
      // t=0 vs t=1. This is the authoritative check for ODE-driven animations.
      const modelStateDiffers =
        spec.model !== undefined
          ? (() => {
              try {
                const f0 = sampleModel(spec.model!, baseParams, 0);
                const f1 = sampleModel(spec.model!, baseParams, 1);
                return Object.keys(f0.state).some(
                  (k) => Math.abs((f0.state[k] ?? 0) - (f1.state[k] ?? 0)) > 1e-10,
                );
              } catch {
                return false;
              }
            })()
          : false;

      const countsDiffer = stats0.total !== stats1.total;

      if (!countsDiffer && !modelStateDiffers && stats0.total > 0) {
        add(
          'warning',
          'time_dependence',
          'spec.simulation.time_dependent is true, but frames at t=0 and t=1 ' +
            'appear identical. Either the animation loop is not advancing state, ' +
            'or the render elements are not bound to any time-varying quantity.',
        );
      }
    } catch (e) {
      add('warning', 'time_dependence', `Time-dependence check threw: ${e}`);
    }
  }

  // ── 5. Slider sensitivity check ───────────────────────────────────────────
  //
  // For each user-facing slider, tweak the value by +/-10% of its range and
  // render one frame. If the shape count does not change by at least
  // minSliderEffect fraction, the slider is cosmetically connected but
  // physically disconnected.
  const sliderVars = (spec.variables ?? []).filter(
    (v) => v.control === 'slider' && (spec.controls ?? []).includes(v.id),
  );
  const maxSliders = options.maxSlidersChecked ?? sliderVars.length;

  const refParams = paramsAt(spec, baseParams, 0);
  let refStats: ShapeStats | null = null;
  if (spec.render_instructions) {
    try {
      refStats = renderStats(spec, refParams, 0);
    } catch { /* ignore */ }
  }

  if (refStats && refStats.total > 0) {
    let checked = 0;
    for (const v of sliderVars) {
      if (checked >= maxSliders) break;
      checked++;

      const min = v.min ?? 0;
      const max = v.max ?? (Math.abs(Number(baseParams[v.id])) * 2 || 10);
      const range = max - min;
      const tweakAmount = Math.max(range * 0.1, Math.abs(Number(baseParams[v.id])) * 0.1, 1e-6);

      let changed = false;
      for (const sign of [+1, -1] as const) {
        const tweaked = { ...baseParams };
        tweaked[v.id] = Math.max(min, Math.min(max, Number(baseParams[v.id]) + sign * tweakAmount));
        const tweakedResolved = paramsAt(spec, tweaked, 0);
        try {
          const stats = renderStats(spec, tweakedResolved, 0);

          // Count change — detects elements appearing or disappearing
          const countChange =
            refStats!.total > 0
              ? Math.abs(stats.total - refStats!.total) / refStats!.total
              : 0;
          if (countChange >= minSliderEffect) {
            changed = true;
            break;
          }

          // Inside-count change — detects elements crossing the boundary
          if (
            refStats!.inside > 0 &&
            Math.abs(stats.inside - refStats!.inside) / refStats!.inside >= minSliderEffect
          ) {
            changed = true;
            break;
          }

          // Coordinate-sum change — detects elements moving without count change.
          // This is the critical case: a pendulum bob whose angle changes, a
          // spring whose compression changes, a circle whose radius changes.
          // The threshold is 1% of the coordinate scale (sum of xMax-xMin and
          // yMax-yMin) to avoid false positives from floating-point noise.
          if (stats.finite > 0 && refStats!.finite > 0) {
            const coordScale = Math.max(
              Math.abs(refStats!.coordSum) * 0.01,
              1e-6,
            );
            if (Math.abs(stats.coordSum - refStats!.coordSum) > coordScale) {
              changed = true;
              break;
            }
          }
        } catch { /* render threw for this param value — count as not-changed */ }
      }

      if (!changed && spec.render_instructions) {
        add(
          'warning',
          'slider_sensitivity',
          `Slider "${v.id}" (label: "${v.label}") does not appear to affect the ` +
            `rendered output when tweaked by +/-${tweakAmount.toFixed(3)} from its ` +
            `default of ${baseParams[v.id]}. ` +
            `Check that "${v.id}" appears in at least one render_instructions formula.`,
        );
      }
    }
  }

  return buildResult(findings, start);
}

function buildResult(
  findings: ValidationFinding[],
  startMs: number,
): SpecValidationResult {
  const errors = findings.filter((f) => f.level === 'error');
  const warnings = findings.filter((f) => f.level === 'warning');
  return {
    ok: errors.length === 0,
    findings,
    errors,
    warnings,
    durationMs: Date.now() - startMs,
  };
}

/**
 * One-line-per-finding summary, suitable for an LLM repair prompt.
 *
 * The format mirrors dimensional_check.ts::formatReport so the backend's
 * repair loop can treat both outputs uniformly.
 */
export function formatValidationResult(result: SpecValidationResult): string {
  if (result.findings.length === 0) {
    return `spec validation: clean (${result.durationMs} ms)`;
  }
  const lines = result.findings.map(
    (f) => `[${f.level}] ${f.step}: ${f.message}`,
  );
  lines.push(
    `— ${result.errors.length} error(s), ${result.warnings.length} warning(s), ` +
      `${result.durationMs} ms`,
  );
  return lines.join('\n');
}
