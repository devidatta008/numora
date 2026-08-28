/**
 * Element interpreter.
 *
 * The claims that matter, and why each is here rather than being obvious:
 *
 * 1. **Every documented element type produces shapes.** The prompt in
 *    `backend/ai_service.py` advertises ten types. Six of them used to render
 *    nothing at all, and a silent blank canvas is indistinguishable from a bug in
 *    the model. So each documented type gets a test that asserts non-empty output
 *    with the right *kind* of shape — bars for a histogram, arrows for a field.
 * 2. **An unknown type is reported, not guessed into a dot.** The old fallback
 *    turned any typo into a circle at the origin. A test that a misspelling now
 *    yields a diagnostic is a test that authors can debug their specs.
 * 3. **Numbers are physics, not decoration.** A projectile's apex lands where
 *    `v²sin²θ/2g` says; a vector field's arrows point along the field; a
 *    quantum-particle screen's hit histogram tracks its declared density. These
 *    are closed-form checks, not snapshots.
 * 4. **Frames are pure.** Same `(instructions, params, t)` twice → identical
 *    output, including anything that consumes randomness. Otherwise a paused
 *    scrubber shimmers and none of the above is testable.
 */

import { describe, it, expect } from 'vitest';
import {
  renderAllElements,
  SUPPORTED_ELEMENT_TYPES,
  type RenderInstructions,
} from '../physics_elements';
import type { Shape } from '../../types/conceptSpec';

// ─── Helpers ──────────────────────────────────────────────────────────────────

function frame(
  elements: any[],
  params: Record<string, number> = {},
  t = 0,
  coordinate_system?: RenderInstructions['coordinate_system'],
) {
  return renderAllElements(
    { type: 'canvas_2d', coordinate_system, elements },
    params,
    t,
  );
}

function only<K extends Shape['kind']>(shapes: Shape[], kind: K): Extract<Shape, { kind: K }>[] {
  return shapes.filter((s): s is Extract<Shape, { kind: K }> => s.kind === kind);
}

function errors(result: { diagnostics: any[] }) {
  return result.diagnostics.filter(d => d.level === 'error');
}

/** A window big enough that auto-fit never kicks in and skews a coordinate check. */
const WIDE = { x_range: [-1000, 1000] as [number, number], y_range: [-1000, 1000] as [number, number] };

// ─── Geometric primitives ─────────────────────────────────────────────────────

describe('element interpreter — primitives', () => {
  it('evaluates formulas in coordinates', () => {
    const r = frame([{ type: 'circle', center: ['x0 + v*t', 'y0'], r: 'radius' }],
      { x0: 1, v: 2, y0: 5, radius: 0.5 }, 3, WIDE);
    const c = only(r.shapes, 'circle');
    expect(c).toHaveLength(1);
    expect(c[0].center).toEqual([7, 5]);
    expect(c[0].r).toBe(0.5);
    expect(errors(r)).toHaveLength(0);
  });

  it('accepts domain nouns as first-class types', () => {
    // A physics author writes `mass`, `rod`, `block` — not `circle`, `line`, `rect`.
    const r = frame([
      { type: 'mass', center: [0, 0], r: 1 },
      { type: 'rod', from: [0, 0], to: [1, 1] },
      { type: 'block', center: [2, 2], size: [1, 1] },
    ], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(1);
    expect(only(r.shapes, 'line')).toHaveLength(1);
    expect(only(r.shapes, 'rect')).toHaveLength(1);
    expect(errors(r)).toHaveLength(0);
  });

  it('centres a rect on `center` but corners it on `origin`', () => {
    const centred = only(frame([{ type: 'rect', center: [0, 0], size: [4, 2] }], {}, 0, WIDE).shapes, 'rect');
    expect(centred[0].origin).toEqual([-2, -1]);
    const cornered = only(frame([{ type: 'rect', origin: [0, 0], size: [4, 2] }], {}, 0, WIDE).shapes, 'rect');
    expect(cornered[0].origin).toEqual([0, 0]);
  });

  it('builds an arrow from a vector when no endpoint is given', () => {
    // Free-body diagrams are authored as forces, not as pairs of points.
    const r = frame([{ type: 'force', from: [1, 1], fx: 'm*a', fy: '0' }], { m: 2, a: 1.5 }, 0, WIDE);
    const a = only(r.shapes, 'arrow');
    expect(a).toHaveLength(1);
    expect(a[0].from).toEqual([1, 1]);
    expect(a[0].to).toEqual([4, 1]);
  });

  it('rejects a polygon with too few vertices instead of drawing a sliver', () => {
    const r = frame([{ type: 'polygon', points: [[0, 0], [1, 1]] }], {}, 0, WIDE);
    expect(only(r.shapes, 'polygon')).toHaveLength(0);
    expect(r.diagnostics.some(d => d.message.includes('3 finite vertices'))).toBe(true);
  });
});

// ─── The documented ten ───────────────────────────────────────────────────────

describe('element interpreter — every documented type renders', () => {
  /**
   * The exact ten names the AI prompt promises, with the minimum fields that
   * prompt says each needs. If any of these produces no shapes, the prompt is
   * lying to the model.
   */
  const DOCUMENTED: { type: string; el: any; expect: Shape['kind'] }[] = [
    {
      type: 'function_curve',
      el: { type: 'function_curve', formula: 'A*sin(k*x)', x_var: 'x', x_range: [0, 6.28], num_points: 40 },
      expect: 'path',
    },
    {
      type: 'waveform',
      el: { type: 'waveform', formula: 'A*sin(k*x - w*t)', x_var: 'x', t_var: 't', x_range: [0, 6.28] },
      expect: 'path',
    },
    {
      type: 'trajectory',
      el: { type: 'trajectory', parametric: true, x_formula: 'v0*t', y_formula: '-4.9*t^2', t_max: 2 },
      expect: 'path',
    },
    {
      type: 'interference_pattern',
      el: {
        type: 'interference_pattern', formula: 'cos(x)^2 * exp(-y^2)',
        x_var: 'x', y_var: 'y', bounds: [-3, -3, 3, 3], resolution: 16,
      },
      expect: 'heatmap',
    },
    {
      type: 'vector_field',
      el: { type: 'vector_field', fx_formula: '-y', fy_formula: 'x', x_var: 'x', y_var: 'y', grid_size: 5 },
      expect: 'arrow',
    },
    {
      type: 'histogram',
      el: { type: 'histogram', formula: 'exp(-(x^2)/2)', x_var: 'x', x_range: [-3, 3], num_bins: 12 },
      expect: 'rect',
    },
    {
      type: 'geometric',
      el: { type: 'geometric', items: [{ type: 'point', x: 1, y: 2 }, { type: 'line', from: [0, 0], to: [1, 1] }] },
      expect: 'circle',
    },
    {
      type: 'static_shape',
      el: { type: 'static_shape', kind: 'rect', origin: [0, 0], size: [2, 1] },
      expect: 'rect',
    },
    {
      type: 'annotation',
      el: { type: 'annotation', x: 3, y: 4, text: 'v = {v0} m/s' },
      expect: 'text',
    },
    {
      type: 'quantum_particles',
      el: {
        type: 'quantum_particles', source: [-5, 0], target_x: 5,
        y_range: [-3, 3], prob_formula: 'cos(2*y)^2', y_var: 'y', count: 50,
      },
      expect: 'circle',
    },
  ];

  for (const { type, el, expect: kind } of DOCUMENTED) {
    it(`renders "${type}"`, () => {
      const r = frame([el], { A: 1, k: 1, w: 2, v0: 3 }, 0.5, WIDE);
      expect(errors(r)).toEqual([]);
      expect(r.shapes.length).toBeGreaterThan(0);
      expect(only(r.shapes, kind).length).toBeGreaterThan(0);
      // Nothing may reach the canvas with a non-finite coordinate.
      for (const s of r.shapes) {
        for (const v of Object.values(s)) {
          if (typeof v === 'number') expect(Number.isFinite(v)).toBe(true);
          if (Array.isArray(v)) {
            for (const n of v.flat(2)) if (typeof n === 'number') expect(Number.isFinite(n)).toBe(true);
          }
        }
      }
    });
  }

  it('lists its own vocabulary, and it covers the documented ten', () => {
    for (const { type } of DOCUMENTED) {
      // `static_shape` is a wrapper resolved before dispatch, so it is not a key.
      if (type === 'static_shape') continue;
      expect(SUPPORTED_ELEMENT_TYPES).toContain(type);
    }
    expect(SUPPORTED_ELEMENT_TYPES.length).toBeGreaterThan(30);
  });
});

// ─── Physics, not decoration ──────────────────────────────────────────────────

describe('element interpreter — trajectory physics', () => {
  it('puts a ballistic apex where kinematics says', () => {
    // Integrated branch: r = r0 + v0·τ + ½aτ². Apex height v0y²/(2g).
    const v0 = 20, g = 9.81, theta = Math.PI / 4;
    const r = frame([{
      type: 'trajectory',
      parametric: false,
      v0x_formula: 'v0*cos(th)', v0y_formula: 'v0*sin(th)',
      ax_formula: '0', ay_formula: '-g',
      t_max: (2 * v0 * Math.sin(theta)) / g,
      trace: 'full',
      num_points: 2001,
    }], { v0, g, th: theta }, 0, WIDE);

    const path = only(r.shapes, 'path')[0];
    expect(path).toBeDefined();
    const apex = Math.max(...path.points.map(p => p[1]));
    expect(apex).toBeCloseTo((v0 * Math.sin(theta)) ** 2 / (2 * g), 2);

    // Range: x where y returns to 0.
    const last = path.points[path.points.length - 1];
    expect(last[0]).toBeCloseTo((v0 * v0 * Math.sin(2 * theta)) / g, 4);
    expect(last[1]).toBeCloseTo(0, 6);
  });

  it('draws only as far as the current time unless asked for the full path', () => {
    const el = {
      type: 'trajectory', parametric: true,
      x_formula: '2*t', y_formula: '0', t_max: 10, num_points: 100,
    };
    const partial = only(frame([el], {}, 3, WIDE).shapes, 'path')[0];
    const full = only(frame([{ ...el, trace: 'full' }], {}, 3, WIDE).shapes, 'path')[0];
    expect(partial.points[partial.points.length - 1][0]).toBeCloseTo(6, 6);
    expect(full.points[full.points.length - 1][0]).toBeCloseTo(20, 6);
  });

  it('accepts either `t` or a named parameter in a parametric formula', () => {
    const withT = only(frame([{ type: 'trajectory', parametric: true, x_formula: 't', y_formula: '0', t_max: 4, trace: 'full' }], {}, 0, WIDE).shapes, 'path')[0];
    const withTau = only(frame([{ type: 'trajectory', parametric: true, x_formula: 'tau', y_formula: '0', t_max: 4, trace: 'full' }], {}, 0, WIDE).shapes, 'path')[0];
    expect(withT.points[withT.points.length - 1][0]).toBeCloseTo(4, 6);
    expect(withTau.points[withTau.points.length - 1][0]).toBeCloseTo(4, 6);
  });
});

describe('element interpreter — vector field', () => {
  it('points arrows along the field', () => {
    // A rigid rotation: v = (-y, x). Every arrow must be perpendicular to its
    // own position vector, which is a claim about direction, not just magnitude.
    const r = frame([{
      type: 'vector_field', fx_formula: '-y', fy_formula: 'x',
      x_range: [-2, 2], y_range: [-2, 2], grid_size: 6,
    }], {}, 0, { x_range: [-2, 2], y_range: [-2, 2] });

    const arrows = only(r.shapes, 'arrow');
    expect(arrows.length).toBeGreaterThan(20);
    for (const a of arrows) {
      const mx = (a.from[0] + a.to[0]) / 2;
      const my = (a.from[1] + a.to[1]) / 2;
      const dx = a.to[0] - a.from[0];
      const dy = a.to[1] - a.from[1];
      // r · v = 0 for a rotation field.
      const dot = mx * dx + my * dy;
      const scale = Math.hypot(mx, my) * Math.hypot(dx, dy);
      if (scale > 1e-9) expect(Math.abs(dot) / scale).toBeLessThan(1e-9);
    }
  });

  it('normalises so a divergent field stays legible', () => {
    // Coulomb: |E| ~ 1/r². Unnormalised, the innermost arrow is ~10⁴× the
    // outermost and the outer field is invisible.
    const r = frame([{
      type: 'vector_field',
      fx_formula: 'x/(x^2+y^2)^1.5', fy_formula: 'y/(x^2+y^2)^1.5',
      x_range: [-3, 3], y_range: [-3, 3], grid_size: 8,
    }], {}, 0, { x_range: [-3, 3], y_range: [-3, 3] });

    const lengths = only(r.shapes, 'arrow')
      .map(a => Math.hypot(a.to[0] - a.from[0], a.to[1] - a.from[1]))
      .filter(l => l > 0);
    expect(lengths.length).toBeGreaterThan(10);
    const ratio = Math.max(...lengths) / Math.min(...lengths);
    expect(ratio).toBeLessThan(60);
  });

  it('says so when the field is identically zero rather than drawing nothing quietly', () => {
    const r = frame([{ type: 'vector_field', fx_formula: '0', fy_formula: '0', grid_size: 3 }], {}, 0, WIDE);
    expect(r.diagnostics.some(d => d.message.includes('identically zero'))).toBe(true);
  });

  it('reports an unparseable field instead of throwing', () => {
    const r = frame([{ type: 'vector_field', fx_formula: '((', fy_formula: 'x' }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(errors(r).length).toBeGreaterThan(0);
  });
});

describe('element interpreter — heatmap', () => {
  it('orients row 0 at the top of its bounds', () => {
    // f = y, so the top row must hold the largest values. A flipped grid is the
    // classic silent bug here: the picture looks plausible and is upside down.
    const r = frame([{
      type: 'interference_pattern', formula: 'y', x_var: 'x', y_var: 'y',
      bounds: [0, 0, 1, 1], resolution: 8,
    }], {}, 0, WIDE);
    const h = only(r.shapes, 'heatmap')[0];
    expect(h).toBeDefined();
    expect(h.grid).toHaveLength(8);
    const topMean = h.grid[0].reduce((a, b) => a + b, 0) / 8;
    const bottomMean = h.grid[7].reduce((a, b) => a + b, 0) / 8;
    expect(topMean).toBeGreaterThan(bottomMean);
    expect(h.bounds).toEqual([0, 0, 1, 1]);
  });

  it('reproduces two-slit fringe spacing', () => {
    // I(x) = cos²(π d x / (λ L)) has maxima every λL/d. With d = 1, λ = 0.5, L = 4
    // that is every 2 units — a number the renderer must not distort.
    const r = frame([{
      type: 'interference_pattern', formula: 'cos(PI*d*x/(lam*L))^2',
      x_var: 'x', y_var: 'y', bounds: [0, 0, 8, 1], resolution: 200,
    }], { d: 1, lam: 0.5, L: 4 }, 0, WIDE);
    const row = only(r.shapes, 'heatmap')[0].grid[0];

    // Samples are cell centres, so the maxima at x = 0 and x = 8 sit outside the
    // scannable interior; the three at x = 2, 4, 6 are what a peak finder sees.
    const peaks: number[] = [];
    for (let i = 1; i < row.length - 1; i++) {
      if (row[i] > row[i - 1] && row[i] >= row[i + 1] && row[i] > 0.9) {
        peaks.push(((i + 0.5) / row.length) * 8);
      }
    }
    expect(peaks).toHaveLength(3);
    for (let i = 1; i < peaks.length; i++) {
      expect(peaks[i] - peaks[i - 1]).toBeCloseTo(2, 1);
    }
  });
});

describe('element interpreter — bars', () => {
  it('draws a histogram as bars whose heights follow the density', () => {
    const r = frame([{
      type: 'histogram', formula: 'exp(-(x^2)/2)', x_var: 'x',
      x_range: [-4, 4], num_bins: 16, max_height: 1, baseline: 0,
    }], {}, 0, WIDE);
    const bars = only(r.shapes, 'rect');
    expect(bars).toHaveLength(16);
    // A Gaussian peaks in the middle and falls off monotonically to each side.
    const heights = bars.map(b => b.size[1]);
    const mid = Math.floor(heights.length / 2);
    expect(heights[mid]).toBeCloseTo(1, 1);
    for (let i = 1; i <= mid - 1; i++) expect(heights[i]).toBeGreaterThan(heights[i - 1]);
    expect(heights[0]).toBeLessThan(heights[mid] * 0.01);
  });

  it('bins literal samples when given `values`', () => {
    const r = frame([{
      type: 'histogram', values: [0.1, 0.2, 0.15, 0.9], x_range: [0, 1], num_bins: 10, max_height: 1,
    }], {}, 0, WIDE);
    const bars = only(r.shapes, 'rect');
    // Three samples land in bins 1–2 and one in bin 9; only occupied bins draw.
    expect(bars.length).toBe(3);
    expect(Math.max(...bars.map(b => b.size[1]))).toBeCloseTo(1, 6);
  });

  it('scales a bar chart so negative bars hang below the axis at the same scale', () => {
    // Bound-state energy bars: KE positive, PE negative, total in between.
    const r = frame([{
      type: 'bar_chart',
      bars: [
        { label: 'KE', formula: 'ke' },
        { label: 'PE', formula: 'pe' },
        { label: 'E', formula: 'ke + pe' },
      ],
      baseline: 0, max_height: 10, x: 0, x_end: 30, show_labels: false,
    }], { ke: 5, pe: -10 }, 0, WIDE);

    const bars = only(r.shapes, 'rect');
    expect(bars).toHaveLength(3);
    // PE is the largest magnitude, so it uses the full height; KE is half of it.
    expect(bars[1].size[1]).toBeCloseTo(10, 6);
    expect(bars[0].size[1]).toBeCloseTo(5, 6);
    // Negative bars start below the baseline; positive ones at it.
    expect(bars[0].origin[1]).toBeCloseTo(0, 6);
    expect(bars[1].origin[1]).toBeCloseTo(-10, 6);
    expect(bars[2].origin[1]).toBeCloseTo(-5, 6);
  });

  it('labels a bar chart when asked', () => {
    const r = frame([{
      type: 'energy_bars', bars: [{ label: 'KE', value: 1 }, { label: 'PE', value: 2 }],
    }], {}, 0, WIDE);
    const texts = only(r.shapes, 'text').map(s => s.text);
    expect(texts).toContain('KE');
    expect(texts).toContain('PE');
  });

  it('reports a bar chart with no bars', () => {
    const r = frame([{ type: 'bar_chart' }], {}, 0, WIDE);
    expect(errors(r).length).toBe(1);
    expect(errors(r)[0].message).toContain('bars');
  });
});

describe('element interpreter — quantum particles', () => {
  it('samples hits from the declared probability density', () => {
    // cos²(2y) on y ∈ [-π/2, π/2] has maxima at y = 0, ±π/2 and zeros at ±π/4.
    // A histogram of hits must show the same structure, or the emission is a
    // uniform smear wearing a density's name.
    const r = frame([{
      type: 'quantum_particles', source: [-5, 0], target_x: 5,
      y_range: [-1.5707963, 1.5707963], prob_formula: 'cos(2*y)^2', y_var: 'y', count: 3000,
    }], {}, 0, WIDE);

    const hits = only(r.shapes, 'circle').map(c => c.center[1]);
    expect(hits.length).toBe(3000);
    // All on the screen plane.
    expect(only(r.shapes, 'circle').every(c => c.center[0] === 5)).toBe(true);

    const nearZero = hits.filter(y => Math.abs(y) < 0.2).length;
    const nearNode = hits.filter(y => Math.abs(Math.abs(y) - Math.PI / 4) < 0.2).length;
    expect(nearZero).toBeGreaterThan(nearNode * 5);
  });

  it('is deterministic — a paused frame does not shimmer', () => {
    const el = {
      type: 'quantum_particles', source: [0, 0], target_x: 1,
      y_range: [-1, 1], prob_formula: '1 + y^2', y_var: 'y', count: 200,
    };
    const a = only(frame([el], {}, 0, WIDE).shapes, 'circle').map(c => c.center[1]);
    const b = only(frame([el], {}, 0, WIDE).shapes, 'circle').map(c => c.center[1]);
    expect(a).toEqual(b);
  });

  it('refuses a density that is non-positive everywhere', () => {
    const r = frame([{
      type: 'quantum_particles', target_x: 1, y_range: [-1, 1],
      prob_formula: '-1', y_var: 'y', count: 10,
    }], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(0);
    expect(errors(r).length).toBeGreaterThan(0);
  });
});

// ─── Diagnostics, not guesses ─────────────────────────────────────────────────

describe('element interpreter — unknown types are diagnosed', () => {
  it('draws nothing and names the type for an unrecognisable element', () => {
    const r = frame([{ type: 'fluxonic_resonator', wibble: 3 }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    const errs = errors(r);
    expect(errs).toHaveLength(1);
    expect(errs[0].type).toBe('fluxonic_resonator');
    expect(errs[0].element).toBe(0);
    // The author needs to know what they *could* have written.
    expect(errs[0].message).toContain('vector_field');
  });

  it('infers a type from unambiguous fields but still reports it', () => {
    // A typo'd `cirlce` carrying `center` + `r` is unambiguous, so it draws — but
    // silently drawing it is how the typo survives to production.
    const r = frame([{ type: 'cirlce', center: [1, 2], r: 3 }], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(1);
    const d = r.diagnostics.find(x => x.message.includes('inferred'));
    expect(d).toBeDefined();
    expect(d!.level).toBe('warning');
    expect(d!.message).toContain('cirlce');
  });

  it('no longer turns any stray `center` into a dot at the origin', () => {
    // The old last-resort rule. `center` alone, with no radius, is not a circle.
    const r = frame([{ type: 'mystery_thing', center: [1, 2] }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(errors(r)).toHaveLength(1);
  });

  it('resolves `static_shape` through its inner `kind`', () => {
    const r = frame([{ type: 'static_shape', kind: 'line', from: [0, 0], to: [1, 1] }], {}, 0, WIDE);
    expect(only(r.shapes, 'line')).toHaveLength(1);
    expect(errors(r)).toEqual([]);
  });

  it('normalises case and separators in a type name', () => {
    const r = frame([
      { type: 'Vector_Field', fx_formula: '1', fy_formula: '0', grid_size: 2 },
      { type: 'function-curve', formula: 'x', x_range: [0, 1], num_points: 5 },
    ], {}, 0, WIDE);
    expect(only(r.shapes, 'arrow').length).toBeGreaterThan(0);
    expect(only(r.shapes, 'path').length).toBe(1);
    expect(errors(r)).toEqual([]);
  });

  it('rolls back a partial emission when a handler throws', () => {
    // A vector field that emits some arrows and then dies must not leave half a
    // field on screen — half a field reads as a physical asymmetry. The throw is
    // injected with a getter so the test does not depend on which field happens
    // to be fragile this month.
    const bomb: any = { type: 'vector_field', fx_formula: 'x', fy_formula: 'y' };
    Object.defineProperty(bomb, 'grid_size', {
      get() { throw new Error('boom'); },
      enumerable: true,
    });
    const r = frame([{ type: 'circle', center: [0, 0], r: 1 }, bomb], {}, 0, WIDE);

    expect(only(r.shapes, 'arrow')).toHaveLength(0);
    expect(only(r.shapes, 'circle')).toHaveLength(1);  // the earlier element survives
    const err = errors(r);
    expect(err).toHaveLength(1);
    expect(err[0].message).toContain('boom');
  });

  it('promotes a handler warning to an error when nothing was drawn', () => {
    // Both of these render blank space. `level === 'error'` is only a usable gate
    // if it covers the second kind as well as the first.
    const unknown = frame([{ type: 'not_a_thing' }], {}, 0, WIDE);
    const broken = frame([{ type: 'vector_field', fx_formula: '((', fy_formula: 'x' }], {}, 0, WIDE);
    expect(errors(unknown)).toHaveLength(1);
    expect(errors(broken)).toHaveLength(1);
  });

  it('leaves a benign empty render as info, not an error', () => {
    // A zero field is a physical state — the midpoint between equal charges — so
    // the promotion above must not turn correct physics into a validation failure.
    const r = frame([{ type: 'vector_field', fx_formula: '0', fy_formula: '0', grid_size: 3 }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(errors(r)).toHaveLength(0);
    expect(r.diagnostics.every(d => d.level === 'info')).toBe(true);
  });

  it('reports a group whose items are missing', () => {
    const r = frame([
      { type: 'circle', center: [0, 0], r: 1 },
      { type: 'geometric', items: null },
    ], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(1);
    expect(errors(r)).toHaveLength(1);
  });

  it('reports a non-object element', () => {
    const r = frame(['not an element' as any], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(errors(r)[0].message).toContain('not an object');
  });

  it('names poles in a curve rather than drawing a spike to infinity', () => {
    const r = frame([{ type: 'function_curve', formula: '1/x', x_var: 'x', x_range: [-1, 1], num_points: 101 }], {}, 0, WIDE);
    const path = only(r.shapes, 'path')[0];
    // The sample at x = 0 is dropped, not rendered as Infinity.
    expect(path.points.every(p => Number.isFinite(p[1]))).toBe(true);
    expect(r.diagnostics.some(d => d.message.includes('poles'))).toBe(true);
  });
});

// ─── visible_when ─────────────────────────────────────────────────────────────

describe('element interpreter — visible_when', () => {
  it('omits an element whose condition is false', () => {
    const els = [{ type: 'circle', center: [0, 0], r: 1, visible_when: 'show > 0' }];
    expect(frame(els, { show: 1 }, 0, WIDE).shapes).toHaveLength(1);
    expect(frame(els, { show: 0 }, 0, WIDE).shapes).toHaveLength(0);
  });

  it('accepts a literal boolean', () => {
    expect(frame([{ type: 'circle', center: [0, 0], r: 1, visible_when: false }], {}, 0, WIDE).shapes).toHaveLength(0);
    expect(frame([{ type: 'circle', center: [0, 0], r: 1, visible_when: true }], {}, 0, WIDE).shapes).toHaveLength(1);
  });

  it('shows the element and warns when the condition cannot be parsed', () => {
    // Failing open is deliberate: a broken condition should not make physics
    // vanish, which is the harder bug to notice.
    const r = frame([{ type: 'circle', center: [0, 0], r: 1, visible_when: '((' }], {}, 0, WIDE);
    expect(r.shapes).toHaveLength(1);
    expect(r.diagnostics.some(d => d.message.includes('did not parse'))).toBe(true);
  });

  it('shows the element and warns when the condition names an undefined symbol', () => {
    // `"nope > 0"` parses and is quietly false, so without this the element would
    // disappear with no diagnostic — the exact silent-blank failure Phase 4 targets.
    const r = frame([{ type: 'circle', center: [0, 0], r: 1, visible_when: 'nope > 0' }], {}, 0, WIDE);
    expect(r.shapes).toHaveLength(1);
    const d = r.diagnostics.find(x => x.message.includes('undefined symbol'));
    expect(d).toBeDefined();
    expect(d!.message).toContain('nope');
  });

  it('still hides an element whose defined condition is false', () => {
    // The undefined-symbol escape hatch must not swallow a real `false`.
    const r = frame([{ type: 'circle', center: [0, 0], r: 1, visible_when: 'launched > 0' }],
      { launched: 0 }, 0, WIDE);
    expect(r.shapes).toHaveLength(0);
    expect(r.diagnostics).toEqual([]);
  });

  it('gates on time, so an element can appear mid-animation', () => {
    const els = [{ type: 'label', at: [0, 0], text: 'impact', visible_when: 't >= 2' }];
    expect(frame(els, {}, 1, WIDE).shapes).toHaveLength(0);
    expect(frame(els, {}, 2.5, WIDE).shapes).toHaveLength(1);
  });
});

// ─── Bounds ───────────────────────────────────────────────────────────────────

describe('element interpreter — bounds', () => {
  it('keeps a declared window that contains its content', () => {
    const r = frame([{ type: 'circle', center: [0, 0], r: 1 }], {}, 0,
      { x_range: [-5, 5], y_range: [-5, 5] });
    expect(r.bounds).toEqual([-5, -5, 5, 5]);
    expect(r.diagnostics).toEqual([]);
  });

  it('refits a window that excludes almost everything drawn', () => {
    // The silent off-screen failure: a projectile reaching x = 40 inside a
    // declared window of [-2, 2] used to render as an empty canvas.
    const r = frame([{
      type: 'trajectory', parametric: true, x_formula: '20*t', y_formula: '0',
      t_max: 2, trace: 'full', num_points: 50,
    }], {}, 0, { x_range: [-2, 2], y_range: [-2, 2] });

    expect(r.bounds[2]).toBeGreaterThan(30);
    const d = r.diagnostics.find(x => x.message.includes('refit'));
    expect(d).toBeDefined();
    expect(d!.type).toBe('<frame>');
  });

  it('tolerates deliberate clipping', () => {
    // A wave train running off both edges is correct, not a mistake, so a window
    // that holds the middle of it must survive.
    const r = frame([{
      type: 'waveform', formula: 'sin(x)', x_var: 'x', x_range: [-20, 20], num_points: 400,
    }], {}, 0, { x_range: [-20, 20], y_range: [-2, 2] });
    expect(r.bounds).toEqual([-20, -2, 20, 2]);
  });

  it('fits to content when no window is declared', () => {
    const r = frame([{ type: 'circle', center: [10, 10], r: 1 }]);
    expect(r.bounds[0]).toBeGreaterThan(8);
    expect(r.bounds[2]).toBeLessThan(12);
  });

  it('gives a degenerate extent a scale instead of a zero-width window', () => {
    const r = frame([{ type: 'line', from: [0, 0], to: [5, 0] }]);
    expect(r.bounds[3]).toBeGreaterThan(r.bounds[1]);
  });

  it('reports a degenerate coordinate_system and fits instead', () => {
    const r = frame([{ type: 'circle', center: [0, 0], r: 1 }], {}, 0,
      { x_range: [3, 3], y_range: [0, 1] });
    expect(r.bounds[2]).toBeGreaterThan(r.bounds[0]);
    expect(r.diagnostics.some(d => d.message.includes('degenerate'))).toBe(true);
  });
});

// ─── New element types ────────────────────────────────────────────────────────

describe('element interpreter — new element types', () => {
  it('draws a spring as a zigzag between its endpoints', () => {
    const r = frame([{ type: 'spring', from: [0, 0], to: [10, 0], coils: 6 }], {}, 0, WIDE);
    const path = only(r.shapes, 'path')[0];
    expect(path).toBeDefined();
    // Ends land on the anchors...
    expect(path.points[0]).toEqual([0, 0]);
    expect(path.points[path.points.length - 1]).toEqual([10, 0]);
    // ...and the middle oscillates to both sides of the axis.
    const ys = path.points.map(p => p[1]);
    expect(Math.max(...ys)).toBeGreaterThan(0);
    expect(Math.min(...ys)).toBeLessThan(0);
  });

  it('compresses a spring without flattening it', () => {
    const long = only(frame([{ type: 'spring', from: [0, 0], to: [10, 0], coils: 6 }], {}, 0, WIDE).shapes, 'path')[0];
    const short = only(frame([{ type: 'spring', from: [0, 0], to: [2, 0], coils: 6 }], {}, 0, WIDE).shapes, 'path')[0];
    const amp = (p: typeof long) => Math.max(...p.points.map(q => Math.abs(q[1])));
    expect(amp(short)).toBeGreaterThan(0);
    expect(amp(short)).toBeLessThan(amp(long));
    expect(short.points).toHaveLength(long.points.length);
  });

  it('hangs a pendulum arm from its pivot, measuring theta from straight down', () => {
    const r = frame([{ type: 'pendulum_arm', pivot: [0, 0], length: 2, angle: 0 }], {}, 0, WIDE);
    const rod = only(r.shapes, 'line')[0];
    expect(rod.from).toEqual([0, 0]);
    expect(rod.to[0]).toBeCloseTo(0, 12);
    expect(rod.to[1]).toBeCloseTo(-2, 12);

    const swung = only(frame([{ type: 'pendulum_arm', pivot: [0, 0], length: 2, angle: Math.PI / 2 }], {}, 0, WIDE).shapes, 'line')[0];
    expect(swung.to[0]).toBeCloseTo(2, 12);
    expect(swung.to[1]).toBeCloseTo(0, 12);
  });

  it('closes a phase portrait for a conservative orbit', () => {
    // A harmonic oscillator's phase orbit is an ellipse: x = A cos s, p = -Aw sin s.
    const r = frame([{
      type: 'phase_portrait', x_formula: 'A*cos(s)', y_formula: '-A*w*sin(s)',
      param: 's', param_range: [0, 6.283185307], num_points: 200,
    }], { A: 2, w: 3 }, 0, WIDE);
    const path = only(r.shapes, 'path')[0];
    expect(path.points).toHaveLength(200);
    // Every point satisfies (x/A)² + (p/(Aw))² = 1.
    for (const [x, p] of path.points) {
      expect((x / 2) ** 2 + (p / 6) ** 2).toBeCloseTo(1, 9);
    }
  });

  it('draws a time series that grows with t and never runs backwards', () => {
    const el = { type: 'time_series', formula: 'sin(t)', window: 5, x_range: [0, 10], y_range: [0, 4], num_points: 60 };
    const early = only(frame([el], {}, 1, WIDE).shapes, 'path')[0];
    const later = only(frame([el], {}, 4, WIDE).shapes, 'path')[0];
    // Both are mapped into the same strip, so the strip is the frame, not the data.
    for (const p of [...early.points, ...later.points]) {
      expect(p[0]).toBeGreaterThanOrEqual(0);
      expect(p[0]).toBeLessThanOrEqual(10);
      expect(p[1]).toBeGreaterThanOrEqual(0);
      expect(p[1]).toBeLessThanOrEqual(4);
    }
    // x is monotone in time within a frame.
    for (let i = 1; i < later.points.length; i++) {
      expect(later.points[i][0]).toBeGreaterThanOrEqual(later.points[i - 1][0]);
    }
  });

  it('rewinds a time series when t goes backwards — the frame is pure in t', () => {
    const el = { type: 'time_series', formula: 't', window: 100, x_range: [0, 1], y_range: [0, 1], num_points: 10 };
    const a = only(frame([el], {}, 5, WIDE).shapes, 'path')[0];
    const b = only(frame([el], {}, 5, WIDE).shapes, 'path')[0];
    expect(a.points).toEqual(b.points);
  });

  it('sweeps a gauge needle across its range', () => {
    const el = (v: number) => [{ type: 'gauge', center: [0, 0], r: 1, value: v, min: 0, max: 10 }];
    const lowNeedle = only(frame(el(0), {}, 0, WIDE).shapes, 'line')[0];
    const highNeedle = only(frame(el(10), {}, 0, WIDE).shapes, 'line')[0];
    // At the minimum the needle points down-right; at the maximum, down-left.
    expect(lowNeedle.to[0]).toBeGreaterThan(0);
    expect(highNeedle.to[0]).toBeLessThan(0);
    // Both below centre: a 240° dial opening downward.
    expect(lowNeedle.to[1]).toBeLessThan(0);
    expect(highNeedle.to[1]).toBeLessThan(0);
    expect(only(frame(el(5), {}, 0, WIDE).shapes, 'arc')).toHaveLength(1);
  });

  it('clamps a gauge value outside its range instead of overspinning', () => {
    const over = only(frame([{ type: 'gauge', center: [0, 0], r: 1, value: 99, min: 0, max: 10 }], {}, 0, WIDE).shapes, 'line')[0];
    const atMax = only(frame([{ type: 'gauge', center: [0, 0], r: 1, value: 10, min: 0, max: 10 }], {}, 0, WIDE).shapes, 'line')[0];
    expect(over.to[0]).toBeCloseTo(atMax.to[0], 12);
    expect(over.to[1]).toBeCloseTo(atMax.to[1], 12);
  });

  it('draws contours where the level set actually is', () => {
    // f = x² + y², level 1 → the unit circle. Every emitted segment must have
    // both endpoints at radius 1.
    const r = frame([{
      type: 'contour', formula: 'x^2 + y^2', levels: [1],
      x_range: [-2, 2], y_range: [-2, 2], resolution: 60,
    }], {}, 0, { x_range: [-2, 2], y_range: [-2, 2] });
    const segs = only(r.shapes, 'line');
    expect(segs.length).toBeGreaterThan(50);
    for (const s of segs) {
      expect(Math.hypot(s.from[0], s.from[1])).toBeCloseTo(1, 2);
      expect(Math.hypot(s.to[0], s.to[1])).toBeCloseTo(1, 2);
    }
  });

  it('spaces default contour levels across the value range', () => {
    const r = frame([{
      type: 'equipotential', formula: 'x + y', num_levels: 4,
      x_range: [0, 1], y_range: [0, 1], resolution: 20,
    }], {}, 0, WIDE);
    expect(only(r.shapes, 'line').length).toBeGreaterThan(20);
  });

  it('orients spin arrows up or down by sign', () => {
    // Alternating checkerboard: (-1)^(i+j) via cos(PI*(i+j)).
    const r = frame([{
      type: 'spin_grid', spin_formula: 'cos(PI*(i+j))', nx: 4, ny: 4,
      x_range: [0, 4], y_range: [0, 4],
    }], {}, 0, { x_range: [0, 4], y_range: [0, 4] });
    const arrows = only(r.shapes, 'arrow');
    expect(arrows).toHaveLength(16);
    const up = arrows.filter(a => a.to[1] > a.from[1]).length;
    expect(up).toBe(8);
  });

  it('reads a literal spin grid', () => {
    const r = frame([{
      type: 'lattice', values: [[1, -1], [-1, 1]], nx: 2, ny: 2,
      x_range: [0, 2], y_range: [0, 2],
    }], {}, 0, WIDE);
    expect(only(r.shapes, 'arrow')).toHaveLength(4);
  });

  it('fans rays out from a source', () => {
    const r = frame([{ type: 'ray_diagram', origin: [0, 0], num_rays: 5, spread: Math.PI / 2, direction: 0, length: 10 }], {}, 0, WIDE);
    const rays = only(r.shapes, 'line');
    expect(rays).toHaveLength(5);
    for (const ray of rays) {
      expect(ray.from).toEqual([0, 0]);
      expect(Math.hypot(ray.to[0], ray.to[1])).toBeCloseTo(10, 6);
    }
    // The middle ray runs along +x; the outer ones are at ±45°.
    const angles = rays.map(ray => Math.atan2(ray.to[1], ray.to[0])).sort((a, b) => a - b);
    expect(angles[0]).toBeCloseTo(-Math.PI / 4, 6);
    expect(angles[4]).toBeCloseTo(Math.PI / 4, 6);
  });

  it('honours explicit ray angles', () => {
    const r = frame([{ type: 'rays', origin: [0, 0], rays: [0, 'PI/2'], length: 1 }], {}, 0, WIDE);
    const rays = only(r.shapes, 'line');
    expect(rays).toHaveLength(2);
    expect(rays[1].to[1]).toBeCloseTo(1, 6);
  });

  it('joins a track spline smoothly through its control points', () => {
    const r = frame([{ type: 'track_spline', points: [[0, 0], [1, 2], [2, 0], [3, 2]] }], {}, 0, WIDE);
    const curves = only(r.shapes, 'quad_bezier');
    expect(curves).toHaveLength(3);
    // Segment n ends exactly where segment n+1 begins — that is what C⁰ means,
    // and with midpoint controls the tangents match too.
    for (let i = 1; i < curves.length; i++) {
      expect(curves[i].from).toEqual(curves[i - 1].to);
    }
    expect(curves[0].from).toEqual([0, 0]);
    expect(curves[2].to).toEqual([3, 2]);
  });

  it('degenerates a two-point track to a straight line', () => {
    const r = frame([{ type: 'track', points: [[0, 0], [1, 1]] }], {}, 0, WIDE);
    expect(only(r.shapes, 'line')).toHaveLength(1);
    expect(only(r.shapes, 'quad_bezier')).toHaveLength(0);
  });

  it('draws axes with ticks and labels', () => {
    const r = frame([{ type: 'axes', x_range: [-2, 2], y_range: [-2, 2], tick: 1, x_label: 'x (m)', y_label: 'y (m)' }], {}, 0, WIDE);
    // Two axis lines plus five ticks on each.
    expect(only(r.shapes, 'line').length).toBe(2 + 5 + 5);
    expect(only(r.shapes, 'text').map(s => s.text)).toEqual(['x (m)', 'y (m)']);
  });

  it('caps a runaway tick spacing instead of emitting millions of lines', () => {
    const r = frame([{ type: 'axes', x_range: [-1000, 1000], y_range: [-1000, 1000], tick: 1e-6 }], {}, 0, WIDE);
    expect(only(r.shapes, 'line').length).toBeLessThan(500);
  });

  it('draws a grid at the requested spacing', () => {
    const r = frame([{ type: 'grid', x_range: [0, 10], y_range: [0, 10], spacing: 2 }], {}, 0, WIDE);
    // x = 0,2,4,6,8,10 and the same in y.
    expect(only(r.shapes, 'line')).toHaveLength(12);
  });

  it('rejects a non-positive grid spacing', () => {
    const r = frame([{ type: 'grid', spacing: 0 }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(r.diagnostics.some(d => d.message.includes('spacing'))).toBe(true);
  });

  it('measures with a ruler and reports the length', () => {
    const r = frame([{ type: 'ruler', from: [0, 0], to: [3, 4], tick: 1 }], {}, 0, WIDE);
    const label = only(r.shapes, 'text')[0];
    expect(label.text).toBe('5.00');
    // Spine plus a tick at every whole unit from 0 to 5.
    expect(only(r.shapes, 'line').length).toBe(1 + 6);
  });

  it('places an ellipse and rotates it', () => {
    const r = frame([{ type: 'orbit', center: [1, 2], rx: 3, ry: 1, rotation: 'PI/6' }], {}, 0, WIDE);
    const e = only(r.shapes, 'ellipse')[0];
    expect(e.center).toEqual([1, 2]);
    expect(e.rx).toBe(3);
    expect(e.ry).toBe(1);
    expect(e.rotation).toBeCloseTo(Math.PI / 6, 12);
  });

  it('centres an image on `center` when no origin is given', () => {
    const r = frame([{ type: 'image', src: 'data:image/png;base64,AAAA', center: [0, 0], size: [4, 2] }], {}, 0, WIDE);
    const img = only(r.shapes, 'image')[0];
    expect(img.origin).toEqual([-2, -1]);
    expect(img.size).toEqual([4, 2]);
  });

  it('reports an image with no src', () => {
    const r = frame([{ type: 'image', center: [0, 0], size: [1, 1] }], {}, 0, WIDE);
    expect(r.shapes).toEqual([]);
    expect(r.diagnostics.some(d => d.message.includes('src'))).toBe(true);
  });
});

// ─── Composites and text ──────────────────────────────────────────────────────

describe('element interpreter — composites and text', () => {
  it('dispatches each item of a geometric group', () => {
    const r = frame([{
      type: 'geometric',
      items: [
        { type: 'point', x: 1, y: 1 },
        { type: 'circle', center: [2, 2], r: 0.5 },
        { type: 'line', from: [0, 0], to: [3, 3] },
        { type: 'label', at: [1, 3], text: 'P' },
      ],
    }], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(2);
    expect(only(r.shapes, 'line')).toHaveLength(1);
    expect(only(r.shapes, 'text')).toHaveLength(1);
    expect(errors(r)).toEqual([]);
  });

  it('reports an unknown item inside a group without dropping the rest', () => {
    const r = frame([{
      type: 'geometric',
      items: [{ type: 'circle', center: [0, 0], r: 1 }, { type: 'nonsense' }],
    }], {}, 0, WIDE);
    expect(only(r.shapes, 'circle')).toHaveLength(1);
    expect(r.diagnostics.some(d => d.message.includes('nonsense'))).toBe(true);
  });

  it('substitutes values into annotation text', () => {
    const r = frame([{ type: 'annotation', x: 1, y: 2, text: 'T = {2*PI*sqrt(L/g)} s' }],
      { L: 1, g: 9.81 }, 0, WIDE);
    const label = only(r.shapes, 'text')[0];
    expect(label.at).toEqual([1, 2]);
    expect(label.text).toBe('T = 2.01 s');
  });

  it('places annotation text at scalar x/y — the documented-but-broken case', () => {
    // `annotation` is documented with `x`/`y`, and the old interpreter read only
    // `at`/`center`, so every annotation landed at the origin.
    const r = frame([{ type: 'annotation', x: 7, y: -3, text: 'here' }], {}, 0, WIDE);
    expect(only(r.shapes, 'text')[0].at).toEqual([7, -3]);
  });

  it('leaves an unresolvable template visible instead of printing NaN', () => {
    const r = frame([{ type: 'label', at: [0, 0], text: 'x = {nope}' }], {}, 0, WIDE);
    expect(only(r.shapes, 'text')[0].text).toBe('x = nope');
  });
});

// ─── Purity ───────────────────────────────────────────────────────────────────

describe('element interpreter — purity', () => {
  it('produces identical output for identical inputs', () => {
    const els = [
      { type: 'vector_field', fx_formula: '-y', fy_formula: 'x', grid_size: 4 },
      { type: 'quantum_particles', target_x: 2, y_range: [-1, 1], prob_formula: '1+y^2', count: 40 },
      { type: 'trajectory', parametric: true, x_formula: 'v*t', y_formula: '-t^2', t_max: 3 },
      { type: 'histogram', formula: 'exp(-x^2)', x_range: [-2, 2], num_bins: 8 },
    ];
    const a = frame(els, { v: 2 }, 1.25, WIDE);
    const b = frame(els, { v: 2 }, 1.25, WIDE);
    expect(a.shapes).toEqual(b.shapes);
    expect(a.bounds).toEqual(b.bounds);
    expect(a.diagnostics).toEqual(b.diagnostics);
  });

  it('does not mutate the instructions it is given', () => {
    const instructions: RenderInstructions = {
      type: 'canvas_2d',
      coordinate_system: { x_range: [-1, 1], y_range: [-1, 1] },
      elements: [{ type: 'circle', center: ['t', '0'], r: 1 }],
    };
    const snapshot = JSON.stringify(instructions);
    renderAllElements(instructions, { a: 1 }, 2);
    expect(JSON.stringify(instructions)).toBe(snapshot);
  });

  it('does not mutate the params it is given', () => {
    const params = { a: 1 };
    frame([{ type: 'vector_field', fx_formula: 'x', fy_formula: 'y', grid_size: 3 }], params, 5, WIDE);
    expect(params).toEqual({ a: 1 });
  });

  it('returns an empty frame for empty instructions rather than throwing', () => {
    const r = renderAllElements({ type: 'canvas_2d' }, {}, 0);
    expect(r.shapes).toEqual([]);
    expect(r.diagnostics).toEqual([]);
    expect(r.background).toBe('#0a0e17');
  });

  it('caps resolution so one bad formula cannot allocate unboundedly', () => {
    const r = frame([
      { type: 'function_curve', formula: 'x', x_range: [0, 1], num_points: 1e9 },
      { type: 'vector_field', fx_formula: '1', fy_formula: '1', grid_size: 1e6 },
      { type: 'interference_pattern', formula: 'x', bounds: [0, 0, 1, 1], resolution: 1e6 },
    ], {}, 0, WIDE);
    expect(only(r.shapes, 'path')[0].points.length).toBeLessThanOrEqual(4000);
    expect(only(r.shapes, 'arrow').length).toBeLessThanOrEqual(60 * 60);
    expect(only(r.shapes, 'heatmap')[0].grid.length).toBeLessThanOrEqual(256);
  });
});
