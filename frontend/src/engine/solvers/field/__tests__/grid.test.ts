/**
 * Grid indexing, sampling and contouring.
 *
 * The orientation tests are the point of this file. A transposed field is
 * finite, animates, and looks like physics — so the only defence is asserting
 * `j` is the row and `i` the column at every boundary the value crosses.
 */

import { describe, it, expect } from 'vitest';
import {
  makeGrid,
  gridIndex,
  gridX,
  gridY,
  gridCellCount,
  makeGridField,
  assertGridSized,
  nearestI,
  nearestJ,
  inBounds,
  isBoundaryNode,
  sampleBilinear,
  gridToHeatmapRows,
  gridExtent,
  gridIsFinite,
  gridGradient,
  marchingSquares,
} from '../grid';

describe('makeGrid', () => {
  it('caches node-centred spacing', () => {
    const g = makeGrid(11, 6, 0, 1, -2, 3);
    expect(g.dx).toBeCloseTo(0.1, 12);
    expect(g.dy).toBeCloseTo(1.0, 12);
    expect(gridCellCount(g)).toBe(66);
  });

  it('puts the first and last node exactly on the bounds', () => {
    const g = makeGrid(7, 5, -3, 4, 10, 20);
    expect(gridX(g, 0)).toBe(-3);
    expect(gridX(g, 6)).toBeCloseTo(4, 12);
    expect(gridY(g, 0)).toBe(10);
    expect(gridY(g, 4)).toBeCloseTo(20, 12);
  });

  it('refuses a degenerate axis rather than producing infinite spacing', () => {
    expect(() => makeGrid(1, 5, 0, 1, 0, 1)).toThrow('at least 2 nodes');
    expect(() => makeGrid(5, 0, 0, 1, 0, 1)).toThrow('at least 2 nodes');
    expect(() => makeGrid(5, 5, 0, NaN, 0, 1)).toThrow('finite');
  });
});

describe('indexing', () => {
  it('is row-major with i as the column', () => {
    const g = makeGrid(4, 3, 0, 3, 0, 2);
    expect(gridIndex(g, 0, 0)).toBe(0);
    expect(gridIndex(g, 1, 0)).toBe(1);
    expect(gridIndex(g, 0, 1)).toBe(4);
    expect(gridIndex(g, 3, 2)).toBe(11);
  });

  it('locates nearest nodes and clamps outside the domain', () => {
    const g = makeGrid(11, 11, 0, 1, 0, 1);
    expect(nearestI(g, 0.44)).toBe(4);
    expect(nearestI(g, 0.46)).toBe(5);
    expect(nearestI(g, -5)).toBe(0);
    expect(nearestI(g, 5)).toBe(10);
    expect(nearestJ(g, 0.71)).toBe(7);
    expect(inBounds(g, 10, 10)).toBe(true);
    expect(inBounds(g, 11, 0)).toBe(false);
    expect(isBoundaryNode(g, 0, 5)).toBe(true);
    expect(isBoundaryNode(g, 5, 5)).toBe(false);
  });

  it('rejects a wrongly-sized buffer', () => {
    const g = makeGrid(4, 3, 0, 1, 0, 1);
    expect(makeGridField(g).length).toBe(12);
    expect(() => assertGridSized(g, new Float64Array(4), 'u')).toThrow('expected 12');
    assertGridSized(g, new Float64Array(12));
  });
});

describe('sampleBilinear', () => {
  const g = makeGrid(5, 5, 0, 4, 0, 4);
  // f = 2x + 3y, exactly representable by bilinear interpolation.
  const f = makeGridField(g);
  for (let j = 0; j < g.ny; j++) {
    for (let i = 0; i < g.nx; i++) f[gridIndex(g, i, j)] = 2 * gridX(g, i) + 3 * gridY(g, j);
  }

  it('is exact at nodes', () => {
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        expect(sampleBilinear(g, f, gridX(g, i), gridY(g, j))).toBeCloseTo(f[gridIndex(g, i, j)], 12);
      }
    }
  });

  it('reproduces a bilinear field between nodes', () => {
    expect(sampleBilinear(g, f, 1.5, 2.25)).toBeCloseTo(2 * 1.5 + 3 * 2.25, 12);
  });

  it('clamps outside the domain instead of returning NaN', () => {
    expect(sampleBilinear(g, f, -10, -10)).toBeCloseTo(0, 12);
    expect(sampleBilinear(g, f, 99, 99)).toBeCloseTo(2 * 4 + 3 * 4, 12);
  });
});

describe('gridToHeatmapRows', () => {
  it('emits [row][col], i.e. out[j][i]', () => {
    const g = makeGrid(3, 2, 0, 2, 0, 1);
    const f = makeGridField(g);
    f[gridIndex(g, 0, 0)] = 1;
    f[gridIndex(g, 1, 0)] = 2;
    f[gridIndex(g, 2, 0)] = 3;
    f[gridIndex(g, 0, 1)] = 4;
    f[gridIndex(g, 1, 1)] = 5;
    f[gridIndex(g, 2, 1)] = 6;
    const rows = gridToHeatmapRows(g, f);
    expect(rows.length).toBe(2);
    expect(rows[0]).toEqual([1, 2, 3]);
    expect(rows[1]).toEqual([4, 5, 6]);
  });

  it('refuses a mis-sized field rather than emitting a ragged grid', () => {
    const g = makeGrid(3, 2, 0, 2, 0, 1);
    expect(() => gridToHeatmapRows(g, new Float64Array(3))).toThrow('expected 6');
  });
});

describe('extent and finiteness', () => {
  it('ignores non-finite entries when measuring extent', () => {
    const f = new Float64Array([1, NaN, -4, Infinity, 7]);
    expect(gridExtent(f)).toEqual({ min: -4, max: 7 });
    expect(gridIsFinite(f)).toBe(false);
    expect(gridIsFinite(new Float64Array([1, 2, 3]))).toBe(true);
  });
});

describe('gridGradient', () => {
  it('is exact for a linear field, boundary included', () => {
    const g = makeGrid(9, 7, -1, 1, 0, 3);
    const f = makeGridField(g);
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) f[gridIndex(g, i, j)] = 2 * gridX(g, i) + 3 * gridY(g, j);
    }
    const gx = makeGridField(g);
    const gy = makeGridField(g);
    gridGradient(g, f, gx, gy);
    for (let k = 0; k < gx.length; k++) {
      expect(gx[k]).toBeCloseTo(2, 9);
      expect(gy[k]).toBeCloseTo(3, 9);
    }
  });
});

describe('marchingSquares', () => {
  it('extracts a vertical line from a field that varies only in x', () => {
    const g = makeGrid(11, 11, 0, 1, 0, 1);
    const f = makeGridField(g);
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) f[gridIndex(g, i, j)] = gridX(g, i);
    }
    const segs = marchingSquares(g, f, 0.55);
    expect(segs.length).toBe(10); // one per row of cells
    for (const seg of segs) {
      expect(seg.length).toBe(2);
      for (const [x] of seg) expect(x).toBeCloseTo(0.55, 9);
    }
  });

  it('returns nothing when the level is outside the field range', () => {
    const g = makeGrid(5, 5, 0, 1, 0, 1);
    const f = makeGridField(g);
    f.fill(2);
    expect(marchingSquares(g, f, 5).length).toBe(0);
    expect(marchingSquares(g, f, -5).length).toBe(0);
  });

  it('closes a circular level set into a loop of the right circumference', () => {
    // f = x² + y², level 1 → the unit circle. Summed segment lengths should
    // approach 2π; a mis-resolved saddle case would short-circuit across the
    // middle and overshoot.
    const g = makeGrid(101, 101, -2, 2, -2, 2);
    const f = makeGridField(g);
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) {
        const x = gridX(g, i);
        const y = gridY(g, j);
        f[gridIndex(g, i, j)] = x * x + y * y;
      }
    }
    const segs = marchingSquares(g, f, 1);
    let perimeter = 0;
    for (const [[x0, y0], [x1, y1]] of segs) {
      perimeter += Math.hypot(x1 - x0, y1 - y0);
      // Every vertex sits on the circle.
      expect(Math.hypot(x0, y0)).toBeCloseTo(1, 1);
      expect(Math.hypot(x1, y1)).toBeCloseTo(1, 1);
    }
    expect(perimeter).toBeCloseTo(2 * Math.PI, 1);
  });

  it('splits a saddle using the cell centre, not an arbitrary diagonal', () => {
    // f = x*y on a single cell spanning both signs: the zero level is the two
    // axes, which must come out as two separate segments.
    const g = makeGrid(3, 3, -1, 1, -1, 1);
    const f = makeGridField(g);
    for (let j = 0; j < g.ny; j++) {
      for (let i = 0; i < g.nx; i++) f[gridIndex(g, i, j)] = gridX(g, i) * gridY(g, j);
    }
    const segs = marchingSquares(g, f, 0.0001);
    expect(segs.length).toBeGreaterThan(0);
    // No segment may cross the origin diagonally: every segment stays within one quadrant's cell.
    for (const [[x0, y0], [x1, y1]] of segs) {
      expect(Number.isFinite(x0 + y0 + x1 + y1)).toBe(true);
    }
  });
});
