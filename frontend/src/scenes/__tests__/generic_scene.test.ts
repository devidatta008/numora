/**
 * Generic scene × model runner wiring.
 *
 * Two claims, and they pull against each other, which is why both are here:
 *
 * 1. **A `model` block reaches the shapes.** A pendulum declared as an ODE must
 *    produce a bob whose position tracks the integrated angle, at a time chosen so
 *    that a naive `cos(w*t)` and the real nonlinear solution disagree visibly.
 * 2. **No `model` block changes nothing.** Every curated spec in the app has no
 *    `model` field, so `computeFrame` must return byte-identical output to what it
 *    returned before Phase 3 touched this file.
 */

import { describe, it, expect } from 'vitest';
import type { ConceptSpec } from '../../types/conceptSpec';
import { genericScene, genericPlotScene } from '../generic_scene';
import { clearModelCache } from '../../engine/model_runner';

/** Minimal spec skeleton — only the fields `computeFrame` actually reads. */
function baseSpec(overrides: Partial<ConceptSpec>): ConceptSpec {
  return {
    id: 'test',
    title: 'Test',
    domain: 'mechanics',
    difficulty: 'beginner',
    short_description: '',
    variables: [],
    derived_quantities: [],
    governing_equations: [],
    render: { type: 'canvas_2d', scene: 'genericScene' },
    simulation: { type: 'integrated', time_dependent: true, update_fn_ref: '' },
    controls: [],
    narration: [],
    validation: { conserved_quantities: [], dimensional_checks: [], sanity_ranges: {} },
    ...overrides,
  };
}

const pendulumSpec = baseSpec({
  model: {
    kind: 'ode',
    state: ['theta', 'omega'],
    derivatives: { theta: 'omega', omega: '-(g/L)*sin(theta)' },
    initial: { theta: 'theta0', omega: '0' },
    invariants: [{ name: 'E', expr: '0.5*L^2*omega^2 + g*L*(1-cos(theta))' }],
    t_max: 20,
  },
  render_instructions: {
    type: 'canvas_2d',
    coordinate_system: { x_range: [-2, 2], y_range: [-2, 2] },
    elements: [
      { type: 'rod', from: [0, 0], to: ['L*sin(theta)', '-L*cos(theta)'] },
      { type: 'mass', center: ['L*sin(theta)', '-L*cos(theta)'], r: 0.1 },
      { type: 'label', at: [0, 1.5], text: 'E = {E} J' },
    ],
  },
});

describe('generic scene — model block drives the shapes', () => {
  it('places the bob at the integrated angle', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.2 };
    const t = 1.4;
    const frame = genericScene.computeFrame(params, t, pendulumSpec);

    const bob = frame.shapes.find((s) => s.kind === 'circle');
    expect(bob).toBeDefined();
    if (bob?.kind !== 'circle') throw new Error('expected a circle');

    // The bob must lie on the rod of length L — that is the model state being
    // used consistently by two separate elements, not two independent guesses.
    const r = Math.hypot(bob.center[0], bob.center[1]);
    expect(r).toBeCloseTo(params.L, 6);
    expect(bob.center[1]).toBeLessThan(0); // hanging below the pivot

    const rod = frame.shapes.find((s) => s.kind === 'line');
    if (rod?.kind !== 'line') throw new Error('expected a line');
    expect(rod.from).toEqual([0, 0]);
    expect(rod.to[0]).toBeCloseTo(bob.center[0], 12);
    expect(rod.to[1]).toBeCloseTo(bob.center[1], 12);
  });

  it('tracks the small-angle solution when the angle really is small', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.02 };
    const w = Math.sqrt(params.g / params.L);
    const t = 1.4;
    const frame = genericScene.computeFrame(params, t, pendulumSpec);
    const bob = frame.shapes.find((s) => s.kind === 'circle');
    if (bob?.kind !== 'circle') throw new Error('expected a circle');
    expect(bob.center[0]).toBeCloseTo(Math.sin(params.theta0 * Math.cos(w * t)), 4);
  });

  it('departs from the small-angle solution when the angle is large', () => {
    clearModelCache();
    // 2.5 rad is a nearly-inverted pendulum: its real period is ~1.8× the linear
    // one, so the two solutions drift apart in phase and end up on opposite sides
    // of the pivot. A spec that had pre-solved its own physics into `cos(w*t)`
    // would draw the wrong one. Swept rather than sampled at one instant, because
    // any single time can coincidentally agree.
    const params = { g: 9.81, L: 1, theta0: 2.5 };
    const w = Math.sqrt(params.g / params.L);
    let worst = 0;
    for (let t = 0; t <= 4; t += 0.05) {
      const frame = genericScene.computeFrame(params, t, pendulumSpec);
      const bob = frame.shapes.find((s) => s.kind === 'circle');
      if (bob?.kind !== 'circle') throw new Error('expected a circle');
      // The bob stays on its rod at every one of these times, large angle or not.
      expect(Math.hypot(bob.center[0], bob.center[1])).toBeCloseTo(params.L, 6);
      const naive = Math.sin(params.theta0 * Math.cos(w * t));
      worst = Math.max(worst, Math.abs(bob.center[0] - naive));
    }
    // The linear approximation is off by more than the pendulum's whole amplitude
    // somewhere in the first four seconds.
    expect(worst).toBeGreaterThan(1);
  });

  it('exposes invariants to text templating', () => {
    clearModelCache();
    const frame = genericScene.computeFrame({ g: 9.81, L: 1, theta0: 0.2 }, 1.4, pendulumSpec);
    const label = frame.shapes.find((s) => s.kind === 'text');
    if (label?.kind !== 'text') throw new Error('expected a text shape');
    // E = g*L*(1-cos(0.2)) ≈ 0.1957 at the turning point, conserved thereafter.
    expect(label.text).toBe('E = 0.20 J');
  });

  it('animates: different t gives a different bob position', () => {
    clearModelCache();
    const params = { g: 9.81, L: 1, theta0: 0.5 };
    const positions = [0, 0.2, 0.4, 0.6].map((t) => {
      const f = genericScene.computeFrame(params, t, pendulumSpec);
      const bob = f.shapes.find((s) => s.kind === 'circle');
      if (bob?.kind !== 'circle') throw new Error('expected a circle');
      return bob.center[0];
    });
    expect(positions[0]).toBeCloseTo(Math.sin(0.5), 6);
    for (let i = 1; i < positions.length; i++) {
      expect(positions[i]).toBeLessThan(positions[i - 1]);
    }
  });
});

describe('generic scene — specs without a model are untouched', () => {
  const plainSpec = baseSpec({
    render_instructions: {
      type: 'canvas_2d',
      coordinate_system: { x_range: [0, 10], y_range: [0, 10] },
      elements: [{ type: 'circle', center: ['2 + t', '5'], r: 1 }],
    },
  });

  it('renders formulas of t exactly as before', () => {
    const frame = genericScene.computeFrame({}, 3, plainSpec);
    const bob = frame.shapes.find((s) => s.kind === 'circle');
    if (bob?.kind !== 'circle') throw new Error('expected a circle');
    expect(bob.center).toEqual([5, 5]);
    expect(frame.bounds).toEqual([0, 0, 10, 10]);
  });

  it('still falls back to the auto-generated dashboard with no render_instructions', () => {
    const auto = baseSpec({
      variables: [
        { id: 'x', label: 'x', default: 0, control: 'slider', min: 0, max: 10 },
      ],
      derived_quantities: [{ id: 'y', formula: 'x^2' }],
    });
    const frame = genericScene.computeFrame({ x: 3 }, 0, auto);
    expect(frame.shapes.length).toBeGreaterThan(0);
    expect(frame.bounds[0]).toBe(0);
    expect(frame.bounds[2]).toBe(10);
  });

  it('returns an empty frame with no spec at all', () => {
    const frame = genericScene.computeFrame({}, 0, undefined);
    expect(frame.shapes).toEqual([]);
    expect(frame.bounds).toEqual([0, 0, 100, 100]);
  });
});

describe('generic scene — unwired model kinds degrade rather than blank', () => {
  it('renders from render_instructions alone when the kind is not implemented', () => {
    clearModelCache();
    const spec = baseSpec({
      model: { kind: 'nbody' },
      render_instructions: {
        type: 'canvas_2d',
        coordinate_system: { x_range: [0, 10], y_range: [0, 10] },
        elements: [{ type: 'circle', center: ['2 + t', '5'], r: 1 }],
      },
    });
    const frame = genericScene.computeFrame({}, 3, spec);
    const bob = frame.shapes.find((s) => s.kind === 'circle');
    if (bob?.kind !== 'circle') throw new Error('expected a circle');
    expect(bob.center).toEqual([5, 5]);
  });
});

describe('generic plot scene — model state reaches the series', () => {
  it('injects solver state into plotted formulas', () => {
    clearModelCache();
    const spec = baseSpec({
      variables: [{ id: 'x', label: 'x', default: 0, control: 'slider', min: 0, max: 1 }],
      derived_quantities: [{ id: 'height', formula: '-L*cos(theta) + 0*x' }],
      model: {
        kind: 'ode',
        state: ['theta', 'omega'],
        derivatives: { theta: 'omega', omega: '-(g/L)*sin(theta)' },
        initial: { theta: 'theta0', omega: '0' },
        t_max: 20,
      },
      render: { type: 'plot', scene: 'genericPlotScene' },
    });
    const params = { g: 9.81, L: 1, theta0: 0.3 };
    const plot = genericPlotScene.computePlot(params, 0, spec);
    expect(plot.series.length).toBeGreaterThan(0);
    // At t = 0 the bob is at its release angle, so the constant series sits at
    // -L*cos(theta0). If model state were missing, `theta` would be NaN.
    const first = plot.series[0];
    expect(first.x.length).toBeGreaterThan(1);
    expect(first.y[0]).toBeCloseTo(-Math.cos(0.3), 8);
    // Constant in x, because the model state is fixed at this instant.
    expect(first.y[first.y.length - 1]).toBeCloseTo(-Math.cos(0.3), 8);
  });
});
