/**
 * Frame interpreter — the shared world→canvas layer.
 *
 * Every scene in the app funnels through `renderFrame`, so a bug here is a bug in
 * every concept at once. The three things worth pinning down:
 *
 * 1. **The Y flip.** World space is Y-up (a projectile's apex has larger y);
 *    canvas space is Y-down. Getting this wrong produces pictures that look
 *    plausible and are upside down, which is the hardest class of rendering bug
 *    to notice by eye.
 * 2. **Validation is a filter, not a crash.** One NaN coordinate out of a solver
 *    must cost one shape, not the frame.
 * 3. **Pixel-space vs world-space quantities.** Arrowheads, dash patterns and
 *    fonts are pixels; positions and radii are world units. An arrowhead that
 *    scales with the view is illegible at astronomical scales and enormous at
 *    atomic ones.
 *
 * Tested through a recording context rather than a real canvas: the assertions
 * are about which primitives get called with which numbers, and a headless
 * `CanvasRenderingContext2D` would answer that question no more precisely.
 */

import { describe, it, expect } from 'vitest';
import {
  renderFrame,
  computeTransform,
  worldToCanvas,
  worldToCanvasLength,
  validateShape,
  wavelengthToColor,
  MAX_SHAPES_PER_FRAME,
  HEATMAP_COLORMAPS,
} from '../frameInterpreter';
import type { FrameDescription, Shape } from '../../types/conceptSpec';

// ─── Recording context ────────────────────────────────────────────────────────

interface Call { op: string; args: any[] }

/**
 * A `CanvasRenderingContext2D` that remembers what it was asked to do.
 *
 * Style properties are plain fields so `applyStyle` works unchanged; every method
 * appends to `calls`. `save`/`restore` are recorded too, because a draw function
 * that leaks state is a draw function that silently restyles the next shape.
 */
function recorder() {
  const calls: Call[] = [];
  const rec = (op: string) => (...args: any[]) => { calls.push({ op, args }); };
  const ctx: any = {
    calls,
    // Style state
    strokeStyle: '', fillStyle: '', lineWidth: 1, globalAlpha: 1,
    font: '', textAlign: 'start', textBaseline: 'alphabetic',
    // Path and drawing ops
    save: rec('save'), restore: rec('restore'),
    beginPath: rec('beginPath'), closePath: rec('closePath'),
    moveTo: rec('moveTo'), lineTo: rec('lineTo'),
    quadraticCurveTo: rec('quadraticCurveTo'),
    arc: rec('arc'), ellipse: rec('ellipse'),
    stroke: rec('stroke'), fill: rec('fill'),
    fillRect: rec('fillRect'), strokeRect: rec('strokeRect'), clearRect: rec('clearRect'),
    fillText: rec('fillText'), strokeText: rec('strokeText'),
    setLineDash: rec('setLineDash'), drawImage: rec('drawImage'),
    translate: rec('translate'), rotate: rec('rotate'), scale: rec('scale'),
    createLinearGradient: () => ({ addColorStop: () => {} }),
    measureText: () => ({ width: 10 }),
  };
  return ctx as any & { calls: Call[] };
}

const W = 400;
const H = 200;

function draw(shapes: Shape[], bounds: [number, number, number, number] = [0, 0, 10, 10], padding = 0) {
  const ctx = recorder();
  const frame: FrameDescription = { bounds, shapes };
  renderFrame(ctx, frame, W, H, padding);
  return ctx;
}

function ops(ctx: { calls: Call[] }, op: string): any[][] {
  return ctx.calls.filter(c => c.op === op).map(c => c.args);
}

// ─── Transform ────────────────────────────────────────────────────────────────

describe('frame interpreter — transform', () => {
  it('maps world corners to canvas corners with Y flipped', () => {
    const tr = computeTransform([0, 0, 10, 10], 400, 200, 0);
    // World (0,0) is bottom-left → canvas bottom-left.
    expect(worldToCanvas(0, 0, tr)).toEqual([0, 200]);
    // World (10,10) is top-right → canvas top-right.
    expect(worldToCanvas(10, 10, tr)).toEqual([400, 0]);
    // Increasing world y must decrease canvas y. This is the whole point.
    expect(worldToCanvas(5, 6, tr)[1]).toBeLessThan(worldToCanvas(5, 4, tr)[1]);
  });

  it('honours padding on both axes', () => {
    const tr = computeTransform([0, 0, 10, 10], 400, 200, 20);
    expect(worldToCanvas(0, 0, tr)).toEqual([20, 180]);
    expect(worldToCanvas(10, 10, tr)).toEqual([380, 20]);
  });

  it('handles a negative-origin window', () => {
    const tr = computeTransform([-5, -5, 5, 5], 200, 200, 0);
    expect(worldToCanvas(0, 0, tr)).toEqual([100, 100]);
    expect(worldToCanvas(-5, 5, tr)).toEqual([0, 0]);
  });

  it('does not divide by zero on a degenerate window', () => {
    const tr = computeTransform([3, 3, 3, 3], 100, 100, 0);
    const [x, y] = worldToCanvas(3, 3, tr);
    expect(Number.isFinite(x)).toBe(true);
    expect(Number.isFinite(y)).toBe(true);
  });

  it('reports lengths as positive magnitudes on both axes', () => {
    const tr = computeTransform([0, 0, 10, 10], 400, 200, 0);
    expect(worldToCanvasLength(1, tr, 'x')).toBe(40);
    // scaleY is negative for the flip; a length is not.
    expect(worldToCanvasLength(1, tr, 'y')).toBe(20);
  });
});

// ─── Validation ───────────────────────────────────────────────────────────────

describe('frame interpreter — validation', () => {
  const cases: [string, Shape, boolean][] = [
    ['line', { kind: 'line', from: [0, 0], to: [1, 1] }, true],
    ['line with NaN', { kind: 'line', from: [0, NaN], to: [1, 1] }, false],
    ['circle', { kind: 'circle', center: [0, 0], r: 1 }, true],
    ['circle with negative r', { kind: 'circle', center: [0, 0], r: -1 }, false],
    ['circle with r = 0', { kind: 'circle', center: [0, 0], r: 0 }, true],
    ['path', { kind: 'path', points: [[0, 0]] }, true],
    ['empty path', { kind: 'path', points: [] }, false],
    ['rect', { kind: 'rect', origin: [0, 0], size: [1, 1] }, true],
    ['arc', { kind: 'arc', center: [0, 0], r: 1, startAngle: 0, endAngle: 1 }, true],
    ['arc with Infinity angle', { kind: 'arc', center: [0, 0], r: 1, startAngle: 0, endAngle: Infinity }, false],
    ['text', { kind: 'text', at: [0, 0], text: 'hi' }, true],
    ['heatmap', { kind: 'heatmap', grid: [[1]], bounds: [0, 0, 1, 1] }, true],
    ['empty heatmap', { kind: 'heatmap', grid: [], bounds: [0, 0, 1, 1] }, false],
    // The five kinds Phase 4 added.
    ['polygon', { kind: 'polygon', points: [[0, 0], [1, 0], [0, 1]] }, true],
    ['2-vertex polygon', { kind: 'polygon', points: [[0, 0], [1, 0]] }, false],
    ['ellipse', { kind: 'ellipse', center: [0, 0], rx: 2, ry: 1 }, true],
    ['ellipse with negative rx', { kind: 'ellipse', center: [0, 0], rx: -2, ry: 1 }, false],
    ['ellipse with NaN rotation', { kind: 'ellipse', center: [0, 0], rx: 2, ry: 1, rotation: NaN }, false],
    ['arrow', { kind: 'arrow', from: [0, 0], to: [1, 1] }, true],
    ['arrow with NaN tip', { kind: 'arrow', from: [0, 0], to: [NaN, 1] }, false],
    ['quad_bezier', { kind: 'quad_bezier', from: [0, 0], control: [1, 2], to: [2, 0] }, true],
    ['quad_bezier with NaN control', { kind: 'quad_bezier', from: [0, 0], control: [1, NaN], to: [2, 0] }, false],
    ['image', { kind: 'image', src: 'a.png', origin: [0, 0], size: [1, 1] }, true],
    ['image with empty src', { kind: 'image', src: '', origin: [0, 0], size: [1, 1] }, false],
    ['unknown kind', { kind: 'wormhole' } as any, false],
  ];

  for (const [name, shape, valid] of cases) {
    it(`${valid ? 'accepts' : 'rejects'} ${name}`, () => {
      expect(validateShape(shape)).toBe(valid);
    });
  }

  it('skips an invalid shape without dropping the rest of the frame', () => {
    // One NaN out of a solver costs one shape, not the picture.
    const ctx = draw([
      { kind: 'circle', center: [1, 1], r: 1 },
      { kind: 'circle', center: [NaN, 1], r: 1 },
      { kind: 'circle', center: [3, 3], r: 1 },
    ]);
    expect(ops(ctx, 'arc')).toHaveLength(2);
  });
});

// ─── Drawing ──────────────────────────────────────────────────────────────────

describe('frame interpreter — drawing', () => {
  it('clears the canvas and paints the background', () => {
    const ctx = recorder();
    renderFrame(ctx, { bounds: [0, 0, 1, 1], background: '#123456', shapes: [] }, W, H, 0);
    expect(ops(ctx, 'clearRect')[0]).toEqual([0, 0, W, H]);
    expect(ops(ctx, 'fillRect')[0]).toEqual([0, 0, W, H]);
  });

  it('leaves the canvas transparent when no background is given', () => {
    const ctx = draw([]);
    expect(ops(ctx, 'clearRect')).toHaveLength(1);
    expect(ops(ctx, 'fillRect')).toHaveLength(0);
  });

  it('balances save and restore for every shape kind', () => {
    // A leaked save is a leaked style: the next shape silently inherits it.
    const ctx = draw([
      { kind: 'line', from: [0, 0], to: [1, 1] },
      { kind: 'circle', center: [1, 1], r: 1 },
      { kind: 'path', points: [[0, 0], [1, 1]] },
      { kind: 'rect', origin: [0, 0], size: [1, 1] },
      { kind: 'arc', center: [2, 2], r: 1, startAngle: 0, endAngle: 1 },
      { kind: 'text', at: [1, 1], text: 'x' },
      { kind: 'polygon', points: [[0, 0], [1, 0], [0, 1]] },
      { kind: 'ellipse', center: [3, 3], rx: 1, ry: 2 },
      { kind: 'arrow', from: [0, 0], to: [5, 5] },
      { kind: 'quad_bezier', from: [0, 0], control: [1, 2], to: [2, 0] },
    ]);
    expect(ops(ctx, 'save')).toHaveLength(10);
    expect(ops(ctx, 'restore')).toHaveLength(10);
  });

  it('draws a line between the transformed endpoints', () => {
    const ctx = draw([{ kind: 'line', from: [0, 0], to: [10, 10] }]);
    expect(ops(ctx, 'moveTo')[0]).toEqual([0, 200]);
    expect(ops(ctx, 'lineTo')[0]).toEqual([400, 0]);
    expect(ops(ctx, 'stroke')).toHaveLength(1);
  });

  it('closes a polygon and strokes it even with no style', () => {
    const ctx = draw([{ kind: 'polygon', points: [[0, 0], [10, 0], [10, 10]] }]);
    expect(ops(ctx, 'moveTo')).toHaveLength(1);
    expect(ops(ctx, 'lineTo')).toHaveLength(2);
    expect(ops(ctx, 'closePath')).toHaveLength(1);
    expect(ops(ctx, 'stroke')).toHaveLength(1);
    expect(ops(ctx, 'fill')).toHaveLength(0);
  });

  it('fills a polygon that asks to be filled', () => {
    const ctx = draw([{ kind: 'polygon', points: [[0, 0], [10, 0], [10, 10]], style: { fill: '#f00' } }]);
    expect(ops(ctx, 'fill')).toHaveLength(1);
    expect(ops(ctx, 'stroke')).toHaveLength(1);
  });

  it('omits the outline when a polygon asks for no stroke', () => {
    const ctx = draw([{
      kind: 'polygon', points: [[0, 0], [10, 0], [10, 10]],
      style: { fill: '#f00', stroke: 'transparent' },
    }]);
    expect(ops(ctx, 'fill')).toHaveLength(1);
    expect(ops(ctx, 'stroke')).toHaveLength(0);
  });

  it('scales an ellipse per axis and negates its rotation for the Y flip', () => {
    // The window is 10×10 into 400×200 px, so x scales 40 and y scales 20 — an
    // ellipse must not be forced to a single scale.
    const ctx = draw([{ kind: 'ellipse', center: [5, 5], rx: 1, ry: 1, rotation: Math.PI / 4 }]);
    const [cx, cy, rx, ry, rot] = ops(ctx, 'ellipse')[0];
    expect([cx, cy]).toEqual([200, 100]);
    expect(rx).toBe(40);
    expect(ry).toBe(20);
    // World-space CCW becomes canvas-space CW.
    expect(rot).toBeCloseTo(-Math.PI / 4, 12);
  });

  it('gives a sub-pixel ellipse a visible floor', () => {
    const ctx = draw([{ kind: 'ellipse', center: [5, 5], rx: 1e-9, ry: 1e-9 }]);
    const [, , rx, ry] = ops(ctx, 'ellipse')[0];
    expect(rx).toBeGreaterThanOrEqual(0.5);
    expect(ry).toBeGreaterThanOrEqual(0.5);
  });

  it('draws a quadratic Bézier through its control point', () => {
    const ctx = draw([{ kind: 'quad_bezier', from: [0, 0], control: [5, 10], to: [10, 0] }]);
    expect(ops(ctx, 'moveTo')[0]).toEqual([0, 200]);
    expect(ops(ctx, 'quadraticCurveTo')[0]).toEqual([200, 0, 400, 200]);
    expect(ops(ctx, 'stroke')).toHaveLength(1);
  });

  it('places a heatmap without stretching it past its own bounds', () => {
    const ctx = draw([{ kind: 'heatmap', grid: [[0, 1], [1, 0]], bounds: [0, 0, 10, 10] }]);
    // Four cells, each drawn as a filled rect.
    expect(ops(ctx, 'fillRect').length).toBeGreaterThanOrEqual(4);
  });
});

// ─── Arrowheads ───────────────────────────────────────────────────────────────

describe('frame interpreter — arrowheads', () => {
  it('stops the shaft at the base of the head', () => {
    // Otherwise a translucent head shows the shaft through it.
    const ctx = draw([{ kind: 'arrow', from: [0, 5], to: [10, 5] }], [0, 0, 10, 10]);
    const shaftEnd = ops(ctx, 'lineTo')[0];
    expect(shaftEnd[0]).toBeLessThan(400);
    expect(shaftEnd[0]).toBeCloseTo(390, 6);  // 10 px head
  });

  it('sizes the head in pixels, independent of world scale', () => {
    // Same arrow, two worlds 10¹¹ apart. The head must be the same pixel size, or
    // a solar-system diagram gets an invisible head and an atomic one gets a blob.
    const small = draw([{ kind: 'arrow', from: [0, 5], to: [10, 5] }], [0, 0, 10, 10]);
    const huge = draw([{ kind: 'arrow', from: [0, 5e11], to: [1e12, 5e11] }], [0, 0, 1e12, 1e12]);
    const headLen = (ctx: ReturnType<typeof recorder>) => {
      const tip = ops(ctx, 'moveTo')[1];
      const base = ops(ctx, 'lineTo')[0];
      return Math.hypot(tip[0] - base[0], tip[1] - base[1]);
    };
    expect(headLen(small)).toBeCloseTo(10, 6);
    expect(headLen(huge)).toBeCloseTo(10, 6);
  });

  it('never draws a head longer than the arrow itself', () => {
    // A default 10 px head on a 4 px arrow would point backwards past its tail.
    const ctx = draw([{ kind: 'arrow', from: [0, 5], to: [0.1, 5] }], [0, 0, 10, 10]);
    const tip = ops(ctx, 'moveTo')[1];
    const base = ops(ctx, 'lineTo')[0];
    const arrowPx = 0.1 * 40;
    expect(Math.hypot(tip[0] - base[0], tip[1] - base[1])).toBeLessThanOrEqual(arrowPx);
    // The base still lies between tail and tip, not behind the tail.
    expect(base[0]).toBeGreaterThanOrEqual(0);
  });

  it('draws a dot for a zero-length arrow instead of dividing by zero', () => {
    // A vector field sampled at a null point of the field hits this every frame.
    const ctx = draw([{ kind: 'arrow', from: [5, 5], to: [5, 5] }]);
    expect(ops(ctx, 'arc')).toHaveLength(1);
    expect(ops(ctx, 'fill')).toHaveLength(1);
    expect(ops(ctx, 'quadraticCurveTo')).toHaveLength(0);
    for (const a of ops(ctx, 'arc')) {
      expect(Number.isFinite(a[0])).toBe(true);
      expect(Number.isFinite(a[1])).toBe(true);
      expect(a[2]).toBeGreaterThan(0);
    }
  });

  it('builds a closed triangular head three points wide', () => {
    const ctx = draw([{ kind: 'arrow', from: [0, 5], to: [10, 5] }], [0, 0, 10, 10]);
    // moveTo tail, lineTo base (shaft), then moveTo tip + 2 lineTo + closePath.
    expect(ops(ctx, 'moveTo')).toHaveLength(2);
    expect(ops(ctx, 'lineTo')).toHaveLength(3);
    expect(ops(ctx, 'closePath')).toHaveLength(1);
    // The two barbs straddle the shaft axis (y = 100 px here).
    const barbs = ops(ctx, 'lineTo').slice(1);
    expect(Math.min(...barbs.map(b => b[1]))).toBeLessThan(100);
    expect(Math.max(...barbs.map(b => b[1]))).toBeGreaterThan(100);
  });

  it('honours an explicit head size', () => {
    const ctx = draw([{ kind: 'arrow', from: [0, 5], to: [10, 5], headLength: 30, headWidth: 20 }], [0, 0, 10, 10]);
    const tip = ops(ctx, 'moveTo')[1];
    const base = ops(ctx, 'lineTo')[0];
    expect(Math.hypot(tip[0] - base[0], tip[1] - base[1])).toBeCloseTo(30, 6);
    const barbs = ops(ctx, 'lineTo').slice(1);
    expect(Math.abs(barbs[0][1] - barbs[1][1])).toBeCloseTo(20, 6);
  });
});

// ─── Guards ───────────────────────────────────────────────────────────────────

describe('frame interpreter — guards', () => {
  it('ignores a malformed frame rather than throwing', () => {
    const ctx = recorder();
    expect(() => renderFrame(ctx, null as any, W, H)).not.toThrow();
    expect(() => renderFrame(ctx, { bounds: [0, 0, 1, 1] } as any, W, H)).not.toThrow();
    expect(() => renderFrame(ctx, { shapes: [] } as any, W, H)).not.toThrow();
    expect(ops(ctx, 'clearRect')).toHaveLength(0);
  });

  it('caps the shape count', () => {
    const many: Shape[] = Array.from({ length: MAX_SHAPES_PER_FRAME + 500 }, (_, i) => ({
      kind: 'circle' as const, center: [i % 10, 1], r: 0.1,
    }));
    const ctx = draw(many);
    expect(ops(ctx, 'arc')).toHaveLength(MAX_SHAPES_PER_FRAME);
  });

  it('does not mutate the frame it was handed when truncating', () => {
    // Callers cache frames and re-render them; a truncation written back would
    // make one overshooting frame permanently clip every frame after it.
    const many: Shape[] = Array.from({ length: MAX_SHAPES_PER_FRAME + 10 }, () => ({
      kind: 'circle' as const, center: [1, 1], r: 0.1,
    }));
    const frame: FrameDescription = { bounds: [0, 0, 10, 10], shapes: many };
    renderFrame(recorder(), frame, W, H, 0);
    expect(frame.shapes).toHaveLength(MAX_SHAPES_PER_FRAME + 10);
  });

  it('renders an empty frame without complaint', () => {
    expect(() => draw([])).not.toThrow();
  });

  it('skips image shapes in a non-DOM environment instead of throwing', () => {
    // `renderFrame` runs under SSR and in tests; `Image` is not always there.
    const ctx = draw([{ kind: 'image', src: 'x.png', origin: [0, 0], size: [1, 1] }]);
    expect(ops(ctx, 'drawImage')).toHaveLength(0);
  });
});

// ─── Colour ───────────────────────────────────────────────────────────────────

describe('frame interpreter — colour', () => {
  it('maps the visible spectrum to plausible hues', () => {
    // Sanity, not colourimetry: red must be reddest, blue bluest.
    const parse = (c: string) => (c.match(/\d+/g) ?? []).slice(0, 3).map(Number);
    const [rr, rg] = parse(wavelengthToColor(680));
    const [br, , bb] = parse(wavelengthToColor(450));
    const [, gg] = parse(wavelengthToColor(530));
    expect(rr).toBeGreaterThan(rg);
    expect(bb).toBeGreaterThan(br);
    expect(gg).toBeGreaterThan(0);
  });

  it('does not fail outside the visible range', () => {
    for (const nm of [200, 380, 780, 2000]) {
      expect(typeof wavelengthToColor(nm)).toBe('string');
    }
  });

  it('exposes named colormaps', () => {
    expect(Object.keys(HEATMAP_COLORMAPS).length).toBeGreaterThan(0);
    for (const fn of Object.values(HEATMAP_COLORMAPS)) {
      for (const v of [0, 0.5, 1]) expect(typeof fn(v)).toBe('string');
    }
  });
});
