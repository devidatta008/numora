/**
 * Numora — analytic tests for `field/optics.ts`.
 *
 * Every assertion is against a closed form, and where a closed form exists in
 * two independent guises the two are compared to each other rather than to a
 * number I typed in:
 *
 * - Vector Snell is checked by *tangential continuity*, `n₁(d̂ − (d̂·n̂)n̂) =
 *   n₂(t̂ − (t̂·n̂)n̂)`, which is Snell's law without an `asin` anywhere. A sign
 *   error in the `(η cosI − cosT) n̂` term still yields a unit vector pointing
 *   into the second medium, so unit-length and side checks alone would pass.
 * - The tracer is checked against `prismDeviation`, `slabDisplacement`,
 *   `rainbowGeometry` and the ball-lens EFL `nR/(2(n−1))` — four results the
 *   tracer never computes and cannot be tuned toward.
 * - The lens sign convention is pinned by Newton's form `(d_o − f)(d_i − f) = f²`
 *   and by `d_o = 2f ⇒ d_i = 2f, m = −1`, the case that distinguishes
 *   real-is-positive from every other convention in circulation.
 * - The principal-ray construction is checked by *concurrency*: all three rays
 *   must meet at the image point (or back-extrapolate to it for a virtual
 *   image). Any one ray being individually plausible is not evidence; three
 *   independent constructions agreeing on a point is.
 *
 * Angles are in radians throughout, with `DEG` for readability at the call site.
 */

import { describe, it, expect } from 'vitest';
import {
  CAUCHY_MEDIA,
  LINE_C,
  LINE_D,
  LINE_F,
  OpticsRayTracer,
  SPEED_OF_LIGHT,
  abbeNumber,
  brewsterAngle,
  cauchyIndex,
  combinedFocalLength,
  criticalAngle,
  fresnel,
  fresnelReflectance,
  lensmakerFocalLength,
  mirrorImage,
  pathDeviation,
  pathExitAngle,
  pathLength,
  phaseVelocity,
  polygonSurfaces,
  prismDeviation,
  prismIndexFromMinimumDeviation,
  prismMinimumDeviation,
  rainbowGeometry,
  rayBeam,
  rayFan,
  reflectDirection,
  refractDirection,
  regularPolygonPoints,
  sceneBounds,
  segmentNormal,
  slabDisplacement,
  snellAngle,
  sphericalMirrorFocalLength,
  thinLensImage,
  thinLensPrincipalRays,
  traceRays,
  wavelengthInMedium,
  type CircleSurface,
  type InputRay,
  type OpticalSurface,
  type OpticsVec2,
  type RayPath,
  type SegmentSurface,
} from '../optics';

const DEG = Math.PI / 180;
const deg = (r: number): number => r / DEG;

/** Unit direction at `theta` from the *inward* side of normal `n` — an incoming ray. */
function incoming(n: OpticsVec2, theta: number): OpticsVec2 {
  const t = { x: -n.y, y: n.x };
  return {
    x: -Math.cos(theta) * n.x + Math.sin(theta) * t.x,
    y: -Math.cos(theta) * n.y + Math.sin(theta) * t.y,
  };
}

/** Signed angle of `v` from `n`, in `[0, π]`. */
function angleFrom(v: OpticsVec2, n: OpticsVec2): number {
  const dot = v.x * n.x + v.y * n.y;
  return Math.acos(Math.min(1, Math.max(-1, dot)));
}

/** A horizontal interface at `y`, spanning `[-halfWidth, halfWidth]`, normal +y. */
function horizontalInterface(
  y: number,
  nAbove: number,
  nBelow: number,
  halfWidth = 10,
): SegmentSurface {
  // Right-to-left so the right-hand normal `(dy, −dx)` points up.
  return {
    kind: 'segment',
    x1: halfWidth,
    y1: y,
    x2: -halfWidth,
    y2: y,
    interaction: 'refract',
    nOutside: nAbove,
    nInside: nBelow,
  };
}

/** Where a path's final leg crosses `y = 0`, or `NaN` if it never does. */
function axisCrossing(path: RayPath): number {
  const p = path.points;
  const [x0, y0] = p[p.length - 2];
  const [x1, y1] = p[p.length - 1];
  if (y1 === y0) return NaN;
  const t = -y0 / (y1 - y0);
  return x0 + t * (x1 - x0);
}

/** The value of a path's final-leg line at `x`, extrapolating in either direction. */
function lineYAt(path: RayPath, x: number): number {
  const p = path.points;
  const [x0, y0] = p[p.length - 2];
  const [x1, y1] = p[p.length - 1];
  return y0 + ((x - x0) / (x1 - x0)) * (y1 - y0);
}

// ---------------------------------------------------------------------------

describe('Cauchy dispersion', () => {
  it('reproduces the textbook index at the sodium D line', () => {
    expect(cauchyIndex('vacuum')).toBe(1);
    expect(cauchyIndex('air')).toBeCloseTo(1.000277, 5);
    expect(cauchyIndex('ice')).toBeCloseTo(1.309, 3);
    expect(cauchyIndex('water')).toBeCloseTo(1.333, 3);
    expect(cauchyIndex('ethanol')).toBeCloseTo(1.3614, 3);
    expect(cauchyIndex('fused-silica')).toBeCloseTo(1.4585, 3);
    expect(cauchyIndex('acrylic')).toBeCloseTo(1.4912, 3);
    expect(cauchyIndex('crown-glass')).toBeCloseTo(1.5167, 3);
    expect(cauchyIndex('flint-glass')).toBeCloseTo(1.6611, 3);
    expect(cauchyIndex('sapphire')).toBeCloseTo(1.7682, 3);
    expect(cauchyIndex('diamond')).toBeCloseTo(2.4171, 3);
  });

  it('is dispersionless only for vacuum', () => {
    // A Cauchy fit evaluated with λ in the wrong unit collapses to `A` — still a
    // plausible index, with the dispersion silently gone. So every real medium
    // must show a measurable spread across the visible band.
    for (const name of Object.keys(CAUCHY_MEDIA)) {
      const blue = cauchyIndex(name, 400);
      const red = cauchyIndex(name, 700);
      if (name === 'vacuum') {
        expect(blue).toBe(1);
        expect(red).toBe(1);
        continue;
      }
      // Normal dispersion: index falls as wavelength rises.
      expect(blue).toBeGreaterThan(red);
      const spread = blue - red;
      expect(spread).toBeGreaterThan(1e-6);
    }
  });

  it('falls monotonically with wavelength across the visible band', () => {
    let prev = Infinity;
    for (let nm = 380; nm <= 750; nm += 10) {
      const n = cauchyIndex('crown-glass', nm);
      expect(n).toBeLessThan(prev);
      prev = n;
    }
  });

  it('bends blue more than red at the same interface', () => {
    const t1 = 40 * DEG;
    const blue = snellAngle(1, cauchyIndex('crown-glass', LINE_F), t1)!;
    const red = snellAngle(1, cauchyIndex('crown-glass', LINE_C), t1)!;
    expect(blue).toBeLessThan(red);
    // Angular spread of a 40° ray through one crown-glass face: a fraction of a
    // degree, which is why a prism needs a long throw to show a spectrum.
    expect(deg(red - blue)).toBeGreaterThan(0.05);
    expect(deg(red - blue)).toBeLessThan(0.5);
  });

  it('gives Abbe numbers that separate crown from flint', () => {
    expect(abbeNumber('water')).toBeCloseTo(54.9, 1);
    expect(abbeNumber('crown-glass')).toBeCloseTo(64.4, 1);
    expect(abbeNumber('flint-glass')).toBeCloseTo(30.1, 1);
    // The achromat's premise: one weakly dispersive element, one strongly so.
    expect(abbeNumber('crown-glass')).toBeGreaterThan(2 * abbeNumber('flint-glass'));
    // Air barely disperses at all, and vacuum not at all — the 0/0 has to come
    // back as the unbounded limit, not as a NaN that poisons achromat arithmetic.
    expect(abbeNumber('air')).toBeGreaterThan(100);
    expect(abbeNumber('vacuum')).toBe(Infinity);
  });

  it('places the Fraunhofer lines correctly and rejects nonsense', () => {
    expect(LINE_F).toBeLessThan(LINE_D);
    expect(LINE_D).toBeLessThan(LINE_C);
    expect(() => cauchyIndex('unobtainium')).toThrow('unknown medium');
    expect(() => cauchyIndex('water', 0)).toThrow('must be positive');
    expect(() => cauchyIndex('water', -500)).toThrow('must be positive');
  });

  it('slows light and shortens its wavelength by the same factor', () => {
    const n = cauchyIndex('water');
    expect(phaseVelocity(1)).toBe(SPEED_OF_LIGHT);
    expect(phaseVelocity(n)).toBeCloseTo(SPEED_OF_LIGHT / n, 6);
    // Frequency is what survives the interface: v/λ is the same on both sides.
    const f0 = SPEED_OF_LIGHT / (LINE_D * 1e-9);
    const f1 = phaseVelocity(n) / (wavelengthInMedium(LINE_D, n) * 1e-9);
    expect(f1 / f0).toBeCloseTo(1, 12);
  });
});

describe('Snell, critical angle and Brewster', () => {
  it('matches the closed form and is reciprocal', () => {
    expect(deg(snellAngle(1, 1.5, 30 * DEG)!)).toBeCloseTo(deg(Math.asin(1 / 3)), 10);
    expect(deg(snellAngle(1, 1.5, 30 * DEG)!)).toBeCloseTo(19.4712206, 6);
    for (const t1 of [5, 15, 30, 45, 60, 80].map((d) => d * DEG)) {
      const t2 = snellAngle(1, 1.5, t1)!;
      // Retracing the same interface backwards must return the original angle.
      expect(snellAngle(1.5, 1, t2)!).toBeCloseTo(t1, 12);
      expect(1 * Math.sin(t1)).toBeCloseTo(1.5 * Math.sin(t2), 12);
      expect(t2).toBeLessThan(t1);
    }
  });

  it('carries the sign of the incidence, and fixes the two trivial points', () => {
    expect(snellAngle(1, 1.5, -30 * DEG)!).toBeCloseTo(-snellAngle(1, 1.5, 30 * DEG)!, 12);
    expect(snellAngle(1, 1.5, 0)).toBeCloseTo(0, 12);
    // No interface, no bend, at any angle.
    for (const t1 of [0.1, 0.7, 1.4]) expect(snellAngle(1.7, 1.7, t1)!).toBeCloseTo(t1, 12);
  });

  it('returns null exactly beyond the critical angle', () => {
    const tc = criticalAngle(1.5, 1)!;
    expect(deg(tc)).toBeCloseTo(deg(Math.asin(1 / 1.5)), 12);
    expect(deg(tc)).toBeCloseTo(41.8103149, 6);
    // At the critical angle itself the refracted ray grazes the surface.
    expect(snellAngle(1.5, 1, tc)!).toBeCloseTo(Math.PI / 2, 7);
    expect(snellAngle(1.5, 1, tc * 1.0000001)).toBe(null);
    expect(snellAngle(1.5, 1, 45 * DEG)).toBe(null);
  });

  it('has no critical angle going into a denser medium', () => {
    expect(criticalAngle(1, 1.5)).toBe(null);
    expect(criticalAngle(1.5, 1.5)).toBe(null);
    expect(deg(criticalAngle(cauchyIndex('water'), 1)!)).toBeCloseTo(48.6, 1);
    expect(deg(criticalAngle(cauchyIndex('diamond'), 1)!)).toBeCloseTo(24.4, 1);
    // Diamond's tiny critical angle is why it holds light in: a facet only has to
    // be roughly square-on to trap a ray.
    expect(criticalAngle(cauchyIndex('diamond'), 1)!).toBeLessThan(
      criticalAngle(cauchyIndex('water'), 1)!,
    );
  });

  it('puts the refracted ray at 90° to the reflected one at Brewster', () => {
    for (const [n1, n2] of [
      [1, 1.5],
      [1, 1.333],
      [1.333, 1.5],
      [1.5, 1],
    ]) {
      const tb = brewsterAngle(n1, n2);
      expect(Math.tan(tb)).toBeCloseTo(n2 / n1, 12);
      const t2 = snellAngle(n1, n2, tb)!;
      expect(tb + t2).toBeCloseTo(Math.PI / 2, 12);
      // …and the p-polarized reflection vanishes there. That is the definition.
      expect(fresnel(n1, n2, tb).Rp).toBeCloseTo(0, 12);
    }
    expect(deg(brewsterAngle(1, 1.5))).toBeCloseTo(56.3099325, 6);
  });

  it('rejects non-positive indices rather than returning NaN', () => {
    expect(() => snellAngle(0, 1.5, 0.3)).toThrow('must be positive');
    expect(() => snellAngle(1, -1.5, 0.3)).toThrow('must be positive');
    expect(() => criticalAngle(1, 0)).toThrow('must be positive');
    expect(() => brewsterAngle(-1, 1)).toThrow('must be positive');
  });
});

describe('vector Snell and reflection', () => {
  const NORMALS: OpticsVec2[] = [
    { x: 0, y: 1 },
    { x: 1, y: 0 },
    { x: -0.6, y: 0.8 },
    { x: 0.28734788556634544, y: -0.9578262852211514 },
  ];

  it('satisfies tangential continuity, which is Snell without an asin', () => {
    for (const n of NORMALS) {
      for (const [n1, n2] of [
        [1, 1.5],
        [1.5, 1.0],
        [1.333, 1.6611],
        [2.4171, 1.333],
      ]) {
        for (const t1 of [0, 7, 18, 33, 41].map((d) => d * DEG)) {
          const d = incoming(n, t1);
          const t = refractDirection(d, n, n1, n2);
          if (t === null) continue;
          // Unit length is preserved, which the tracer relies on to measure `t`
          // in metres rather than in arbitrary parameter units.
          expect(Math.hypot(t.x, t.y)).toBeCloseTo(1, 12);
          // Crosses to the far side.
          expect(t.x * n.x + t.y * n.y).toBeLessThan(0);
          const dn = d.x * n.x + d.y * n.y;
          const tn = t.x * n.x + t.y * n.y;
          expect(n1 * (d.x - dn * n.x)).toBeCloseTo(n2 * (t.x - tn * n.x), 12);
          expect(n1 * (d.y - dn * n.y)).toBeCloseTo(n2 * (t.y - tn * n.y), 12);
          // …and it agrees with the scalar form.
          expect(angleFrom(t, { x: -n.x, y: -n.y })).toBeCloseTo(snellAngle(n1, n2, t1)!, 12);
        }
      }
    }
  });

  it('returns null on exactly the same rays the scalar form does', () => {
    const n = { x: 0, y: 1 };
    for (let d1 = 0; d1 < 90; d1 += 0.5) {
      const t1 = d1 * DEG;
      const scalar = snellAngle(1.5, 1, t1);
      const vector = refractDirection(incoming(n, t1), n, 1.5, 1);
      expect(vector === null).toBe(scalar === null);
    }
  });

  it('inverts itself: refracting back recovers the original direction', () => {
    // Two refractions across the same interface, traversed in opposite senses,
    // must compose to the identity. This is the property a parallel-sided slab
    // turns into "the exit ray is parallel to the entry ray".
    for (const n of NORMALS) {
      const flip = { x: -n.x, y: -n.y };
      for (const t1 of [4, 22, 47, 68].map((x) => x * DEG)) {
        const d = incoming(n, t1);
        const t = refractDirection(d, n, 1, 1.5)!;
        const back = refractDirection(t, n, 1.5, 1)!;
        expect(back.x).toBeCloseTo(d.x, 12);
        expect(back.y).toBeCloseTo(d.y, 12);
        // Which side is `n1` is already fixed by the ray's direction, so the
        // normal's orientation must not change the answer — same indifference
        // `reflectDirection` has. Passing the far-side normal otherwise returns a
        // unit vector on the correct side with the wrong bend, which reads as a
        // wrong index rather than as a sign error.
        const alt = refractDirection(t, flip, 1.5, 1)!;
        expect(alt.x).toBeCloseTo(back.x, 12);
        expect(alt.y).toBeCloseTo(back.y, 12);
        const fwd = refractDirection(d, flip, 1, 1.5)!;
        expect(fwd.x).toBeCloseTo(t.x, 12);
        expect(fwd.y).toBeCloseTo(t.y, 12);
      }
    }
  });

  it('is time-reversible: running the refracted ray backwards retraces it', () => {
    // Reversibility is a separate statement from the slab inverse above — it says
    // the interface has no preferred direction of travel, which is what lets a
    // renderer trace from the eye instead of from the source.
    for (const n of NORMALS) {
      for (const t1 of [9, 31, 58].map((x) => x * DEG)) {
        const d = incoming(n, t1);
        const t = refractDirection(d, n, 1, 1.5)!;
        const reversed = refractDirection({ x: -t.x, y: -t.y }, n, 1.5, 1)!;
        expect(reversed.x).toBeCloseTo(-d.x, 12);
        expect(reversed.y).toBeCloseTo(-d.y, 12);
      }
    }
  });

  it('reflects by flipping only the normal component', () => {
    for (const n of NORMALS) {
      for (const t1 of [0, 13, 45, 79].map((x) => x * DEG)) {
        const d = incoming(n, t1);
        const r = reflectDirection(d, n);
        expect(Math.hypot(r.x, r.y)).toBeCloseTo(1, 12);
        const dn = d.x * n.x + d.y * n.y;
        const rn = r.x * n.x + r.y * n.y;
        expect(rn).toBeCloseTo(-dn, 12);
        // Tangential part untouched.
        expect(r.x - rn * n.x).toBeCloseTo(d.x - dn * n.x, 12);
        expect(r.y - rn * n.y).toBeCloseTo(d.y - dn * n.y, 12);
        // Angle of incidence equals angle of reflection.
        expect(angleFrom(r, n)).toBeCloseTo(t1, 12);
        // Orientation of the normal cannot matter for a mirror.
        const flipped = reflectDirection(d, { x: -n.x, y: -n.y });
        expect(flipped.x).toBeCloseTo(r.x, 12);
        expect(flipped.y).toBeCloseTo(r.y, 12);
      }
    }
  });

  it('is an involution at normal incidence', () => {
    const n = { x: 0, y: 1 };
    const d = { x: 0, y: -1 };
    expect(reflectDirection(d, n)).toEqual({ x: 0, y: 1 });
    const t = refractDirection(d, n, 1, 2.4)!;
    expect(t.x).toBeCloseTo(0, 14);
    expect(t.y).toBeCloseTo(-1, 14);
  });
});

describe('Fresnel', () => {
  it('conserves energy at every angle', () => {
    for (const [n1, n2] of [
      [1, 1.5],
      [1.5, 1],
      [1, 1.333],
      [2.4171, 1],
    ]) {
      for (let d1 = 0; d1 < 90; d1 += 1) {
        const f = fresnel(n1, n2, d1 * DEG);
        expect(f.reflectance + f.transmittance).toBeCloseTo(1, 14);
        expect(f.reflectance).toBeCloseTo(0.5 * (f.Rs + f.Rp), 14);
        expect(f.Rs).toBeCloseTo(f.rs * f.rs, 14);
        expect(f.Rp).toBeCloseTo(f.rp * f.rp, 14);
        expect(f.Rs).toBeGreaterThan(f.Rp - 1e-15);
        expect(f.reflectance).toBeGreaterThan(-1e-15);
        expect(f.reflectance).toBeLessThan(1 + 1e-15);
      }
    }
  });

  it('gives the 4% per glass surface everyone quotes, at normal incidence', () => {
    const f = fresnel(1, 1.5, 0);
    expect(f.reflectance).toBeCloseTo(((1 - 1.5) / (1 + 1.5)) ** 2, 14);
    expect(f.reflectance).toBeCloseTo(0.04, 14);
    // s and p are indistinguishable head-on; there is no plane to distinguish.
    expect(f.Rs).toBeCloseTo(f.Rp, 14);
    const nD = cauchyIndex('diamond');
    expect(fresnel(1, nD, 0).reflectance).toBeCloseTo(((1 - nD) / (1 + nD)) ** 2, 14);
    // Diamond throws back about 17% per facet, against glass's 4% — the reason a
    // brilliant cut looks lit from inside.
    expect(fresnel(1, nD, 0).reflectance).toBeCloseTo(0.172, 3);
    // An index-matched interface is not an interface.
    for (const d1 of [0, 30, 60, 89]) expect(fresnel(1.5, 1.5, d1 * DEG).reflectance).toBeCloseTo(0, 14);
  });

  it('reflects everything at grazing incidence and beyond the critical angle', () => {
    expect(fresnel(1, 1.5, Math.PI / 2).reflectance).toBeCloseTo(1, 12);
    const tc = criticalAngle(1.5, 1)!;
    const below = fresnel(1.5, 1, tc * 0.999);
    expect(below.totalInternalReflection).toBe(false);
    expect(below.reflectance).toBeLessThan(1);
    for (const t of [tc * 1.001, 50 * DEG, 89 * DEG]) {
      const f = fresnel(1.5, 1, t);
      expect(f.totalInternalReflection).toBe(true);
      expect(f.reflectance).toBe(1);
      expect(f.transmittance).toBe(0);
      expect(f.refractedAngle).toBe(null);
    }
  });

  it('rises monotonically toward grazing, and picks the right polarization', () => {
    let prevS = -1;
    for (let d1 = 0; d1 <= 89; d1 += 1) {
      const f = fresnel(1, 1.5, d1 * DEG);
      expect(f.Rs).toBeGreaterThan(prevS);
      prevS = f.Rs;
      expect(fresnelReflectance(f, 's')).toBe(f.Rs);
      expect(fresnelReflectance(f, 'p')).toBe(f.Rp);
      expect(fresnelReflectance(f, 'unpolarized')).toBe(f.reflectance);
    }
    // Rp dips to zero at Brewster and climbs again — non-monotonic, unlike Rs.
    const tb = brewsterAngle(1, 1.5);
    expect(fresnel(1, 1.5, tb - 5 * DEG).Rp).toBeGreaterThan(fresnel(1, 1.5, tb).Rp);
    expect(fresnel(1, 1.5, tb + 5 * DEG).Rp).toBeGreaterThan(fresnel(1, 1.5, tb).Rp);
  });

  it('ignores the sign of the incidence', () => {
    expect(fresnel(1, 1.5, -0.4).reflectance).toBeCloseTo(fresnel(1, 1.5, 0.4).reflectance, 14);
  });
});

describe('prisms', () => {
  const A = 60 * DEG;

  it('reaches its minimum deviation at symmetric passage', () => {
    const dMin = prismMinimumDeviation(A, 1.5)!;
    expect(deg(dMin)).toBeCloseTo(deg(2 * Math.asin(1.5 * Math.sin(A / 2)) - A), 12);
    expect(deg(dMin)).toBeCloseTo(37.1806, 3);
    // Symmetric passage: θ₁ = (A + D_min)/2.
    const tSym = (A + dMin) / 2;
    expect(prismDeviation(A, 1.5, tSym)!).toBeCloseTo(dMin, 10);
    // And it really is a minimum: nothing beats it anywhere in the passing range.
    let checked = 0;
    for (let d1 = 1; d1 < 89; d1 += 0.25) {
      const d = prismDeviation(A, 1.5, d1 * DEG);
      if (d === null) continue;
      expect(d).toBeGreaterThan(dMin - 1e-12);
      checked++;
    }
    expect(checked).toBeGreaterThan(150);
  });

  it('inverts to the spectrometer measurement of n', () => {
    for (const n of [1.333, 1.5, 1.6611, 1.9]) {
      for (const apex of [30, 45, 60].map((d) => d * DEG)) {
        const dMin = prismMinimumDeviation(apex, n);
        if (dMin === null) continue;
        expect(prismIndexFromMinimumDeviation(apex, dMin)).toBeCloseTo(n, 12);
      }
    }
  });

  it('reports null when the apex is too steep for the glass to pass a ray', () => {
    // n·sin(A/2) > 1: a 60° diamond prism cannot pass a symmetric ray at all.
    expect(prismMinimumDeviation(60 * DEG, cauchyIndex('diamond'))).toBe(null);
    expect(prismMinimumDeviation(90 * DEG, 1.5)).toBe(null);
    expect(prismMinimumDeviation(60 * DEG, 1.5)).not.toBe(null);
    // Shallow incidence on a 60° prism totally internally reflects at the exit
    // face instead of emerging — the prism periscope, not a failure.
    expect(prismDeviation(A, 1.5, 5 * DEG)).toBe(null);
    expect(prismDeviation(A, 1.5, 45 * DEG)).not.toBe(null);
  });

  it('spreads a spectrum, blue deviated most', () => {
    const blue = prismMinimumDeviation(A, cauchyIndex('crown-glass', 400))!;
    const red = prismMinimumDeviation(A, cauchyIndex('crown-glass', 700))!;
    expect(blue).toBeGreaterThan(red);
    // Angular dispersion of a 60° crown prism across the visible: a degree and a
    // half. The band matters more than the digit — an order-of-magnitude miss here
    // is the signature of λ in the wrong unit inside the Cauchy fit.
    expect(deg(blue - red)).toBeGreaterThan(1.4);
    expect(deg(blue - red)).toBeLessThan(1.8);
    // Flint disperses more than crown for the same apex — the Abbe number, seen.
    const flintSpread =
      prismMinimumDeviation(A, cauchyIndex('flint-glass', 400))! -
      prismMinimumDeviation(A, cauchyIndex('flint-glass', 700))!;
    expect(flintSpread).toBeGreaterThan(2 * (blue - red));
  });
});

describe('rainbow geometry', () => {
  it('puts the primary bow at 42° and the secondary at 51°', () => {
    const n = cauchyIndex('water');
    const primary = rainbowGeometry(n, 1)!;
    expect(deg(primary.viewingAngle)).toBeCloseTo(42, 0);
    expect(deg(primary.deviation)).toBeCloseTo(138, 0);
    expect(deg(primary.incidenceAngle)).toBeCloseTo(59.4, 1);
    const secondary = rainbowGeometry(n, 2)!;
    expect(deg(secondary.viewingAngle)).toBeCloseTo(51, 0);
    expect(secondary.viewingAngle).toBeGreaterThan(primary.viewingAngle);
    expect(primary.internalReflections).toBe(1);
    expect(secondary.internalReflections).toBe(2);
  });

  it('really is the stationary point of the deviation', () => {
    // Independent of the closed form for θ₁: scan the deviation numerically and
    // check the reported incidence is where it bottoms out. An algebra slip in
    // `cos²θ₁ = (n²−1)/(k²+2k)` still returns a plausible 40-something degrees.
    const n = cauchyIndex('water');
    for (const k of [1, 2, 3]) {
      const g = rainbowGeometry(n, k)!;
      const D = (t1: number): number => {
        const t2 = Math.asin(Math.sin(t1) / n);
        return 2 * t1 - 2 * (k + 1) * t2 + k * Math.PI;
      };
      expect(D(g.incidenceAngle)).toBeCloseTo(g.deviation, 12);
      let best = Infinity;
      let bestAt = 0;
      for (let d1 = 0.05; d1 < 90; d1 += 0.01) {
        const v = D(d1 * DEG);
        if (v < best) {
          best = v;
          bestAt = d1 * DEG;
        }
      }
      expect(deg(bestAt)).toBeCloseTo(deg(g.incidenceAngle), 1);
      expect(best).toBeCloseTo(g.deviation, 6);
    }
  });

  it('puts red on the outside of the primary bow', () => {
    // Lower index bends less, deviates less, and so appears at a larger angle
    // from the antisolar point — red outermost. Reverses for the secondary,
    // which is why the two bows have opposite colour order.
    const red = rainbowGeometry(cauchyIndex('water', 700), 1)!;
    const blue = rainbowGeometry(cauchyIndex('water', 400), 1)!;
    expect(red.viewingAngle).toBeGreaterThan(blue.viewingAngle);
    expect(deg(red.viewingAngle - blue.viewingAngle)).toBeGreaterThan(1);
    const red2 = rainbowGeometry(cauchyIndex('water', 700), 2)!;
    const blue2 = rainbowGeometry(cauchyIndex('water', 400), 2)!;
    expect(red2.viewingAngle).toBeLessThan(blue2.viewingAngle);
  });

  it('degenerates where no stationary ray exists', () => {
    // k = 1 needs n ≤ 2; a diamond sphere has no primary bow.
    expect(rainbowGeometry(cauchyIndex('diamond'), 1)).toBe(null);
    expect(rainbowGeometry(2.0001, 1)).toBe(null);
    expect(rainbowGeometry(1.9999, 1)).not.toBe(null);
    // …but it does have a secondary one, which needs only n ≤ √9 = 3.
    expect(rainbowGeometry(cauchyIndex('diamond'), 2)).not.toBe(null);
    expect(() => rainbowGeometry(1.333, 0)).toThrow('at least one internal reflection');
  });
});

describe('thin lens and mirror', () => {
  it('pins the real-is-positive convention at d_o = 2f', () => {
    // The case that separates this convention from every other: object at twice
    // the focal length gives a real, inverted, same-size image at 2f.
    const im = thinLensImage(10, 20, 3);
    expect(im.imageDistance).toBeCloseTo(20, 12);
    expect(im.magnification).toBeCloseTo(-1, 12);
    expect(im.imageHeight).toBeCloseTo(-3, 12);
    expect(im.real).toBe(true);
    expect(im.inverted).toBe(true);
    expect(im.power).toBeCloseTo(0.1, 12);
  });

  it('satisfies Newton’s form (d_o − f)(d_i − f) = f²', () => {
    // An identity the module never computes, and one that fails immediately if a
    // sign on `d_i` is flipped.
    for (const f of [10, 25, -10, -4]) {
      for (const dObj of [3, 7, 9.5, 10.5, 20, 55]) {
        const im = thinLensImage(f, dObj);
        if (!Number.isFinite(im.imageDistance)) continue;
        expect((dObj - f) * (im.imageDistance - f)).toBeCloseTo(f * f, 6);
        expect(im.magnification).toBeCloseTo(-im.imageDistance / dObj, 12);
        expect(1 / dObj + 1 / im.imageDistance).toBeCloseTo(1 / f, 12);
      }
    }
  });

  it('magnifies upright and virtual inside the focal length', () => {
    const im = thinLensImage(10, 5, 1);
    expect(im.imageDistance).toBeCloseTo(-10, 12);
    expect(im.magnification).toBeCloseTo(2, 12);
    expect(im.real).toBe(false);
    expect(im.inverted).toBe(false);
    // The magnifying glass: everything inside f is virtual, upright, enlarged.
    for (const dObj of [1, 3, 6, 9.9]) {
      const v = thinLensImage(10, dObj);
      expect(v.real).toBe(false);
      expect(v.magnification).toBeGreaterThan(1);
    }
  });

  it('collimates rather than throwing when the object sits at the focus', () => {
    const im = thinLensImage(10, 10, 2);
    expect(im.imageDistance).toBe(Infinity);
    expect(im.magnification).toBe(-Infinity);
    expect(im.real).toBe(false);
    expect(() => thinLensImage(0, 10)).toThrow('non-zero');
    expect(() => thinLensImage(Infinity, 10)).toThrow('finite');
    expect(() => thinLensImage(10, Infinity)).toThrow('finite');
  });

  it('makes a diverging lens always virtual, upright and diminished', () => {
    for (const dObj of [0.5, 2, 10, 40, 200]) {
      const im = thinLensImage(-10, dObj);
      expect(im.imageDistance).toBeLessThan(0);
      expect(im.real).toBe(false);
      expect(im.inverted).toBe(false);
      expect(im.magnification).toBeGreaterThan(0);
      expect(im.magnification).toBeLessThan(1);
      // The virtual image never falls further out than the focal point.
      expect(Math.abs(im.imageDistance)).toBeLessThan(10);
    }
  });

  it('gives a concave mirror the same Gaussian answer as a convex lens', () => {
    const f = sphericalMirrorFocalLength(20);
    expect(f).toBe(10);
    // Object at the centre of curvature: real, inverted, same size, at C.
    const atC = mirrorImage(f, 20, 4);
    expect(atC.imageDistance).toBeCloseTo(20, 12);
    expect(atC.magnification).toBeCloseTo(-1, 12);
    expect(atC.real).toBe(true);
    // Convex mirror: virtual, upright, diminished, for every object distance —
    // the security-mirror property.
    const convex = sphericalMirrorFocalLength(-20);
    for (const dObj of [1, 5, 20, 100]) {
      const im = mirrorImage(convex, dObj);
      expect(im.real).toBe(false);
      expect(im.magnification).toBeGreaterThan(0);
      expect(im.magnification).toBeLessThan(1);
    }
  });

  it('follows the lensmaker equation, including the sign pair', () => {
    // Symmetric biconvex, n = 1.5: 1/f = 0.5·(2/R) so f = R.
    expect(lensmakerFocalLength(1.5, 0.1, -0.1)).toBeCloseTo(0.1, 12);
    // Biconcave is the same magnitudes with the signs swapped — and diverges.
    expect(lensmakerFocalLength(1.5, -0.1, 0.1)).toBeCloseTo(-0.1, 12);
    // Plano-convex: one flat face halves the power, so f = 2R.
    expect(lensmakerFocalLength(1.5, 0.1, Infinity)).toBeCloseTo(0.2, 12);
    expect(lensmakerFocalLength(1.5, Infinity, -0.1)).toBeCloseTo(0.2, 12);
    // A flat slab has no power at all.
    expect(lensmakerFocalLength(1.5, Infinity, Infinity)).toBe(Infinity);
    // Index-matched: an invisible lens. This is why a glass rod vanishes in
    // glycerol, and why the medium argument cannot be dropped.
    expect(lensmakerFocalLength(1.5, 0.1, -0.1, 1.5)).toBe(Infinity);
    // Immersed in water the same lens is much weaker.
    const inWater = lensmakerFocalLength(1.5, 0.1, -0.1, cauchyIndex('water'));
    expect(inWater).toBeGreaterThan(0.1);
    expect(inWater).toBeCloseTo(0.1 / (1.5 / cauchyIndex('water') - 1) / 2, 10);
    expect(() => lensmakerFocalLength(0, 0.1, -0.1)).toThrow('must be positive');
  });

  it('adds powers for lenses in contact', () => {
    expect(combinedFocalLength(10, 10)).toBeCloseTo(5, 12);
    expect(combinedFocalLength(10, -10)).toBe(Infinity);
    expect(combinedFocalLength(20, -30)).toBeCloseTo(60, 12);
    // Separated: the general thick-system formula.
    expect(combinedFocalLength(10, 10, 5)).toBeCloseTo(1 / (0.1 + 0.1 - 5 / 100), 12);
  });
});

describe('thin lens principal rays', () => {
  it('makes all three rays meet at a real image', () => {
    const r = thinLensPrincipalRays({ f: 10, lensX: 0, objectX: -20, objectY: 3 });
    expect(r.image.imageDistance).toBeCloseTo(20, 12);
    expect(r.imageX).toBeCloseTo(20, 12);
    expect(r.imageY).toBeCloseTo(-3, 12);
    expect(r.rays).toHaveLength(3);
    for (const ray of r.rays) {
      expect(ray).toHaveLength(3);
      // Every ray starts at the object tip and ends at the image tip.
      expect(ray[0][0]).toBeCloseTo(-20, 12);
      expect(ray[0][1]).toBeCloseTo(3, 12);
      expect(ray[2][0]).toBeCloseTo(20, 12);
      expect(ray[2][1]).toBeCloseTo(-3, 12);
      // …and bends only in the lens plane.
      expect(ray[1][0]).toBeCloseTo(0, 12);
    }
    // Ray 1 arrives parallel to the axis; ray 2 crosses the centre; ray 3 leaves
    // parallel to the axis. Those three are what make the construction work.
    expect(r.rays[0][1][1]).toBeCloseTo(3, 12);
    expect(r.rays[1][1][1]).toBeCloseTo(0, 12);
    expect(r.rays[2][2][1]).toBeCloseTo(r.rays[2][1][1], 12);
    expect(r.focalNear).toBeCloseTo(-10, 12);
    expect(r.focalFar).toBeCloseTo(10, 12);
  });

  it('back-extrapolates to a virtual image behind the lens', () => {
    const r = thinLensPrincipalRays({ f: 10, lensX: 0, objectX: -5, objectY: 2 });
    expect(r.imageX).toBeCloseTo(-10, 12);
    expect(r.imageY).toBeCloseTo(4, 12);
    expect(r.rays).toHaveLength(3);
    for (const ray of r.rays) {
      // No ray physically reaches a virtual image; their extensions must.
      expect(ray[2][0]).toBeGreaterThan(0);
      expect(lineYAt({ points: ray } as RayPath, -10)).toBeCloseTo(4, 10);
    }
  });

  it('handles a diverging lens with the same code path', () => {
    const r = thinLensPrincipalRays({ f: -10, lensX: 0, objectX: -20, objectY: 3 });
    expect(r.imageX).toBeCloseTo(-20 / 3, 12);
    expect(r.imageY).toBeCloseTo(1, 12);
    expect(r.image.magnification).toBeCloseTo(1 / 3, 12);
    expect(r.rays).toHaveLength(3);
    for (const ray of r.rays) {
      expect(lineYAt({ points: ray } as RayPath, -20 / 3)).toBeCloseTo(1, 10);
    }
    // The parallel ray now diverges *away* from the axis — the `sign(f)` flip.
    expect(r.rays[0][2][1]).toBeGreaterThan(r.rays[0][1][1]);
  });

  it('collimates, and drops the undefined ray, for an object at the focal plane', () => {
    const r = thinLensPrincipalRays({ f: 10, lensX: 0, objectX: -10, objectY: 3 });
    expect(r.imageX).toBe(Infinity);
    // Ray 3 would have to arrive through a focus it already sits on: no finite
    // crossing of the lens plane, so it is dropped rather than emitted as NaN.
    expect(r.rays).toHaveLength(2);
    const slope = (ray: [number, number][]): number =>
      (ray[2][1] - ray[1][1]) / (ray[2][0] - ray[1][0]);
    // Collimated output: the surviving rays leave exactly parallel.
    expect(slope(r.rays[0])).toBeCloseTo(slope(r.rays[1]), 12);
    for (const ray of r.rays) expect(Number.isFinite(ray[2][1])).toBe(true);
  });

  it('works with an off-axis optic axis and rejects a mis-placed object', () => {
    const r = thinLensPrincipalRays({ f: 10, lensX: 4, objectX: -16, objectY: 8, axisY: 5 });
    // Same geometry as the first case, shifted: h = 3, d_o = 20 ⇒ d_i = 20, m = −1.
    expect(r.imageX).toBeCloseTo(24, 12);
    expect(r.imageY).toBeCloseTo(2, 12);
    for (const ray of r.rays) {
      expect(ray[2][0]).toBeCloseTo(24, 12);
      expect(ray[2][1]).toBeCloseTo(2, 12);
    }
    expect(() => thinLensPrincipalRays({ f: 10, lensX: 0, objectX: 5, objectY: 1 })).toThrow(
      'incoming side',
    );
    expect(() => thinLensPrincipalRays({ f: 10, lensX: 0, objectX: 0, objectY: 1 })).toThrow(
      'incoming side',
    );
  });
});

describe('scene geometry', () => {
  it('gives segments a unit right-hand normal', () => {
    const s: SegmentSurface = {
      kind: 'segment',
      x1: 1,
      y1: 2,
      x2: 4,
      y2: 6,
      interaction: 'refract',
    };
    const n = segmentNormal(s);
    expect(Math.hypot(n.x, n.y)).toBeCloseTo(1, 14);
    // Perpendicular to the segment.
    expect(n.x * 3 + n.y * 4).toBeCloseTo(0, 14);
    // Right-hand: (dy, −dx).
    expect(n.x).toBeCloseTo(4 / 5, 14);
    expect(n.y).toBeCloseTo(-3 / 5, 14);
    expect(() => segmentNormal({ ...s, x2: 1, y2: 2 })).toThrow('zero length');
  });

  it('points every polygon normal outward, whichever way it was wound', () => {
    const square: [number, number][] = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ];
    for (const pts of [square, [...square].reverse()]) {
      const faces = polygonSurfaces(pts, { interaction: 'refract', nOutside: 1, nInside: 1.5 });
      expect(faces).toHaveLength(4);
      for (const f of faces) {
        const n = segmentNormal(f);
        const mx = 0.5 * (f.x1 + f.x2);
        const my = 0.5 * (f.y1 + f.y2);
        // Outward means "away from the centroid", which is the origin here.
        expect(n.x * mx + n.y * my).toBeGreaterThan(0.9);
        expect(f.nOutside).toBe(1);
        expect(f.nInside).toBe(1.5);
      }
    }
    const tagged = polygonSurfaces(square, { interaction: 'mirror', idPrefix: 'box-' });
    expect(tagged.map((f) => f.id)).toEqual(['box-0', 'box-1', 'box-2', 'box-3']);
    expect(() => polygonSurfaces([[0, 0], [1, 1]], { interaction: 'refract' })).toThrow(
      'at least 3 points',
    );
  });

  it('builds regular polygons counter-clockwise on the circumscribed circle', () => {
    const pts = regularPolygonPoints(3, 0, 0, 1, Math.PI / 2);
    expect(pts).toHaveLength(3);
    expect(pts[0][0]).toBeCloseTo(0, 12);
    expect(pts[0][1]).toBeCloseTo(1, 12);
    for (const [x, y] of pts) expect(Math.hypot(x, y)).toBeCloseTo(1, 12);
    // Positive signed area ⇒ counter-clockwise ⇒ outward normals as built.
    let area2 = 0;
    for (let i = 0; i < pts.length; i++) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[(i + 1) % pts.length];
      area2 += x0 * y1 - x1 * y0;
    }
    expect(area2).toBeGreaterThan(0);
    const hex = regularPolygonPoints(6, 2, -3, 0.5, 0);
    for (const [x, y] of hex) expect(Math.hypot(x - 2, y + 3)).toBeCloseTo(0.5, 12);
    expect(() => regularPolygonPoints(2, 0, 0, 1)).toThrow('≥3 sides');
  });

  it('bounds a mixed scene, and an empty one', () => {
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: -2, y1: 0, x2: 3, y2: 1, interaction: 'mirror' },
      { kind: 'circle', cx: 5, cy: -4, r: 2, interaction: 'refract' },
    ];
    expect(sceneBounds(scene)).toEqual({ xMin: -2, xMax: 7, yMin: -6, yMax: 1 });
    expect(sceneBounds([])).toEqual({ xMin: 0, xMax: 0, yMin: 0, yMax: 0 });
  });
});

describe('ray tracer — flat interfaces', () => {
  it('carries a ray straight through an empty scene', () => {
    const paths = traceRays([], [{ x: 0, y: 0, dx: 3, dy: 4 }]);
    expect(paths).toHaveLength(1);
    expect(paths[0].points).toHaveLength(2);
    expect(paths[0].end).toBe('escaped');
    expect(paths[0].interactions).toBe(0);
    expect(paths[0].intensity).toBe(1);
    expect(deg(pathExitAngle(paths[0]))).toBeCloseTo(deg(Math.atan2(4, 3)), 12);
    expect(pathDeviation(paths[0])).toBeCloseTo(0, 12);
    // Direction is normalised, so the escape leg is `escapeDistance` long.
    expect(pathLength(paths[0].points)).toBeCloseTo(1, 12);
  });

  it('refracts at the angle Snell predicts, and splits off the reflection', () => {
    const scene = [horizontalInterface(0, 1, 1.5)];
    const t1 = 30 * DEG;
    const paths = traceRays(scene, [{ x: 0, y: 5, dx: Math.sin(t1), dy: -Math.cos(t1) }]);
    expect(paths).toHaveLength(2);

    const [main, ghost] = paths;
    expect(main.interactions).toBe(1);
    expect(main.branchDepth).toBe(0);
    // Hit point is where the geometry says, not where an epsilon nudged it.
    expect(main.points[1][0]).toBeCloseTo(5 * Math.tan(t1), 10);
    expect(main.points[1][1]).toBeCloseTo(0, 12);
    const t2 = snellAngle(1, 1.5, t1)!;
    expect(deg(pathExitAngle(main))).toBeCloseTo(deg(-(Math.PI / 2 - t2)), 10);
    expect(pathDeviation(main)).toBeCloseTo(t1 - t2, 10);

    // The weak branch is the partial reflection, mirrored about the interface.
    expect(ghost.branchDepth).toBe(1);
    expect(deg(pathExitAngle(ghost))).toBeCloseTo(deg(Math.PI / 2 - t1), 10);
    expect(ghost.points[0][0]).toBeCloseTo(main.points[1][0], 12);

    // Fresnel's books balance end to end.
    const f = fresnel(1, 1.5, t1);
    expect(main.intensity).toBeCloseTo(f.transmittance, 12);
    expect(ghost.intensity).toBeCloseTo(f.reflectance, 12);
    expect(main.intensity + ghost.intensity).toBeCloseTo(1, 12);
    expect(main.intensity).toBeGreaterThan(ghost.intensity);
  });

  it('totally internally reflects above the critical angle, and only then', () => {
    const scene = [horizontalInterface(0, 1, 1.5)];
    const tc = criticalAngle(1.5, 1)!;
    const fire = (t: number): RayPath[] =>
      traceRays(scene, [{ x: 0, y: -5, dx: Math.sin(t), dy: Math.cos(t) }]);

    const below = fire(tc - 1 * DEG);
    expect(below).toHaveLength(2);
    expect(below[0].tirCount).toBe(0);

    const above = fire(tc + 1 * DEG);
    // No transmitted branch exists to queue, so there is exactly one polyline.
    expect(above).toHaveLength(1);
    expect(above[0].tirCount).toBe(1);
    expect(above[0].interactions).toBe(1);
    expect(above[0].intensity).toBe(1);
    expect(above[0].end).toBe('escaped');
    // Reflected back down, at the mirror angle.
    expect(deg(pathExitAngle(above[0]))).toBeCloseTo(deg(-(Math.PI / 2 - (tc + 1 * DEG))), 10);

    const tracer = new OpticsRayTracer();
    tracer.trace(scene, [{ x: 0, y: -5, dx: Math.sin(50 * DEG), dy: Math.cos(50 * DEG) }]);
    expect(tracer.diagnostics.tirEvents).toBe(1);
    expect(tracer.diagnostics.paths).toBe(1);
    expect(tracer.diagnostics.interactions).toBe(1);
    expect(tracer.diagnostics.truncated).toBe(false);
  });

  it('displaces a ray through a slab without turning it', () => {
    // The sharpest check available on two refractions being exact inverses: a
    // parallel-sided slab must return the ray to its original direction and
    // offset it by `t·sin(θ₁−θ₂)/cos(θ₂)`.
    const thickness = 1.4;
    const n = 1.6;
    const y0 = 2;
    const scene = [horizontalInterface(0, 1, n), horizontalInterface(-thickness, n, 1)];
    for (const d1 of [10, 25, 40, 55, 70]) {
      const t1 = d1 * DEG;
      const ux = Math.sin(t1);
      const uy = -Math.cos(t1);
      const paths = traceRays(scene, [{ x: 0, y: y0, dx: ux, dy: uy }], { maxPaths: 256 });
      const main = paths[0];
      expect(main.interactions).toBe(2);
      expect(main.end).toBe('escaped');
      // Parallel to the original.
      expect(pathDeviation(main)).toBeCloseTo(0, 10);
      // Perpendicular offset between the incoming and outgoing lines.
      const exit = main.points[2];
      const offset = Math.abs(ux * (exit[1] - y0) - uy * (exit[0] - 0));
      expect(offset).toBeCloseTo(slabDisplacement(1, n, thickness, t1)!, 10);
    }
  });

  it('gives the closed form for a slab’s displacement its trivial limits', () => {
    expect(slabDisplacement(1, 1.5, 2, 0)).toBeCloseTo(0, 14);
    expect(slabDisplacement(1.5, 1.5, 2, 0.5)).toBeCloseTo(0, 14);
    expect(slabDisplacement(1.5, 1, 2, 60 * DEG)).toBe(null);
    // Thicker slab, proportionally larger shift.
    const a = slabDisplacement(1, 1.5, 1, 30 * DEG)!;
    expect(slabDisplacement(1, 1.5, 3, 30 * DEG)!).toBeCloseTo(3 * a, 12);
  });
});

describe('ray tracer — mirrors', () => {
  it('turns a ray through twice the mirror angle', () => {
    // A 45° mirror sends a horizontal ray straight up.
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: 1, y1: -1, x2: -1, y2: 1, interaction: 'mirror' },
    ];
    const paths = traceRays(scene, [{ x: -5, y: 0, dx: 1, dy: 0 }]);
    expect(paths).toHaveLength(1);
    expect(paths[0].interactions).toBe(1);
    expect(deg(pathExitAngle(paths[0]))).toBeCloseTo(-90, 10);
    expect(paths[0].intensity).toBe(1);
    expect(paths[0].end).toBe('escaped');
  });

  it('sends a ray back antiparallel from a corner reflector, at any incidence', () => {
    // Two perpendicular mirrors: the retroreflector. Its whole point is that the
    // exit direction is exactly −entry regardless of how the ray came in, which
    // no single reflection can fake.
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: 0, y1: 0, x2: 20, y2: 0, interaction: 'mirror' },
      { kind: 'segment', x1: 0, y1: 0, x2: 0, y2: 20, interaction: 'mirror' },
    ];
    // Aimed into the corner but never *at* the vertex: a ray that lands exactly on
    // (0, 0) belongs to both arms at once, and whichever one wins sends it back
    // out with a single bounce. That is a genuine ambiguity in the scene, not in
    // the tracer, so the test declines to ask.
    for (const [dx, dy] of [
      [-0.6, -0.8],
      [-0.8, -0.6],
      [-0.3, -0.95],
      [-0.95, -0.3],
    ]) {
      const paths = traceRays(scene, [{ x: 4, y: 4, dx, dy }]);
      expect(paths).toHaveLength(1);
      expect(paths[0].interactions).toBe(2);
      const L = Math.hypot(dx, dy);
      const exit = pathExitAngle(paths[0]);
      expect(Math.cos(exit)).toBeCloseTo(-dx / L, 10);
      expect(Math.sin(exit)).toBeCloseTo(-dy / L, 10);
      expect(pathDeviation(paths[0])).toBeCloseTo(Math.PI, 10);
    }
  });

  it('attenuates by reflectivity and stops when the light runs out', () => {
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: 0, y1: 0, x2: 60, y2: 0, interaction: 'mirror', reflectivity: 0.5 },
      { kind: 'segment', x1: 0, y1: 4, x2: 60, y2: 4, interaction: 'mirror', reflectivity: 0.5 },
    ];
    // A ray bouncing between two parallel mirrors loses half each time.
    const paths = traceRays(scene, [{ x: 0.2, y: 0.2, dx: 1, dy: 1 }], { minIntensity: 0.1 });
    expect(paths).toHaveLength(1);
    // 0.5³ = 0.125 ≥ 0.1 > 0.5⁴, so it dies on the fourth bounce.
    expect(paths[0].interactions).toBe(4);
    expect(paths[0].intensity).toBeCloseTo(0.0625, 12);
    expect(paths[0].end).toBe('min-intensity');
  });

  it('stops dead on an absorbing surface', () => {
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: 2, y1: -3, x2: 2, y2: 3, interaction: 'absorb' },
    ];
    const paths = traceRays(scene, [{ x: -1, y: 0, dx: 1, dy: 0 }]);
    expect(paths).toHaveLength(1);
    expect(paths[0].end).toBe('absorbed');
    expect(paths[0].points).toHaveLength(2);
    expect(paths[0].points[1][0]).toBeCloseTo(2, 12);
    expect(paths[0].interactions).toBe(1);
  });
});

describe('ray tracer — prisms', () => {
  const prism = (n: number): SegmentSurface[] =>
    polygonSurfaces(regularPolygonPoints(3, 0, 0, 1, Math.PI / 2), {
      interaction: 'refract',
      nOutside: 1,
      nInside: n,
    });

  /** Aim a ray at the left face's midpoint, `theta1` from that face's normal. */
  const shoot = (faces: SegmentSurface[], theta1: number, wavelengthNm?: number): InputRay => {
    const face = faces[0];
    const n = segmentNormal(face);
    const d = incoming(n, theta1);
    const mx = 0.5 * (face.x1 + face.x2);
    const my = 0.5 * (face.y1 + face.y2);
    return {
      x: mx - 3 * d.x,
      y: my - 3 * d.y,
      dx: d.x,
      dy: d.y,
      ...(wavelengthNm === undefined ? {} : { wavelengthNm }),
    };
  };

  it('deviates a ray by exactly the closed-form prism deviation', () => {
    // The tracer never computes `prismDeviation`; it knows only directions and
    // normals. Agreement to 10 digits means the polygon winding, both normal
    // orientations and both refractions are all right at once.
    const faces = prism(1.5);
    for (const d1 of [35, 42, 48.5904, 55, 62]) {
      const t1 = d1 * DEG;
      const expected = prismDeviation(60 * DEG, 1.5, t1)!;
      const paths = traceRays(faces, [shoot(faces, t1)], { maxPaths: 512 });
      const main = paths[0];
      expect(main.interactions).toBe(2);
      expect(main.end).toBe('escaped');
      expect(deg(pathDeviation(main))).toBeCloseTo(deg(expected), 8);
    }
  });

  it('reproduces minimum deviation as a genuine minimum of the traced ray', () => {
    const faces = prism(1.5);
    const dMin = prismMinimumDeviation(60 * DEG, 1.5)!;
    let best = Infinity;
    let bestAt = 0;
    for (let d1 = 30; d1 <= 70; d1 += 0.25) {
      const paths = traceRays(faces, [shoot(faces, d1 * DEG)], { maxPaths: 512 });
      const main = paths[0];
      if (main.interactions !== 2 || main.end !== 'escaped') continue;
      const dev = pathDeviation(main);
      if (dev < best) {
        best = dev;
        bestAt = d1;
      }
    }
    expect(deg(best)).toBeCloseTo(deg(dMin), 3);
    // Symmetric passage: θ₁ = (A + D_min)/2 = 48.59°.
    expect(bestAt).toBeCloseTo(deg((60 * DEG + dMin) / 2), 0);
  });

  it('spreads a spectrum through the tracer, blue deviated most', () => {
    const faces = polygonSurfaces(regularPolygonPoints(3, 0, 0, 1, Math.PI / 2), {
      interaction: 'refract',
      mediumOutside: 'vacuum',
      mediumInside: 'crown-glass',
    });
    const t1 = 48.6 * DEG;
    const dev = (nm: number): number =>
      pathDeviation(traceRays(faces, [shoot(faces, t1, nm)], { maxPaths: 512 })[0]);
    const blue = dev(400);
    const red = dev(700);
    expect(blue).toBeGreaterThan(red);
    expect(deg(blue - red)).toBeGreaterThan(1.4);
    expect(deg(blue - red)).toBeLessThan(1.8);
    // …and it agrees with the closed form at each wavelength, so dispersion is
    // entering through the index and not through some accident of geometry.
    for (const nm of [400, 550, 700]) {
      const n = cauchyIndex('crown-glass', nm);
      expect(deg(dev(nm))).toBeCloseTo(deg(prismDeviation(60 * DEG, n, t1)!), 8);
    }
  });

  it('traps a ray that arrives too shallow, as a prism periscope does', () => {
    const faces = prism(1.5);
    // `prismDeviation` says this ray cannot leave through the second face.
    expect(prismDeviation(60 * DEG, 1.5, 5 * DEG)).toBe(null);
    const paths = traceRays(faces, [shoot(faces, 5 * DEG)], { maxPaths: 512 });
    expect(paths[0].tirCount).toBeGreaterThan(0);
    expect(paths[0].interactions).toBeGreaterThan(2);
  });
});

describe('ray tracer — spheres', () => {
  const droplet = (n: number): CircleSurface => ({
    kind: 'circle',
    cx: 0,
    cy: 0,
    r: 1,
    interaction: 'refract',
    nOutside: 1,
    nInside: n,
  });

  it('focuses a paraxial beam at the ball-lens EFL nR/(2(n−1))', () => {
    const n = 1.5;
    const scene = [droplet(n)];
    const efl = (n * 1) / (2 * (n - 1)); // 1.5, measured from the centre
    const crossingAt = (b: number): number => {
      const paths = traceRays(scene, [{ x: -5, y: b, dx: 1, dy: 0 }], { maxPaths: 64 });
      const main = paths.find((p) => p.interactions === 2 && p.end === 'escaped')!;
      return axisCrossing(main);
    };
    for (const b of [0.02, 0.05, 0.1]) expect(crossingAt(b)).toBeCloseTo(efl, 2);
    // Spherical aberration: outer rays cross short of the paraxial focus, and
    // monotonically so. A tracer that clamped or normalised sloppily would blur
    // this into noise rather than a clean progression.
    const outer = [0.1, 0.3, 0.5, 0.7, 0.9].map(crossingAt);
    for (let i = 1; i < outer.length; i++) expect(outer[i]).toBeLessThan(outer[i - 1]);
    expect(outer[0]).toBeLessThan(efl);
    expect(outer[4]).toBeLessThan(1.2);
  });

  it('finds the primary rainbow at the minimum-deviation angle', () => {
    // The end-to-end test: refract in, reflect off the back, refract out — and
    // the shallowest deviation any of those paths achieves must be the closed
    // form's, which the tracer knows nothing about.
    const n = cauchyIndex('water');
    const scene = [droplet(n)];
    const rays = rayBeam(-5, 0, 0, 1.96, 99);
    const paths = traceRays(scene, rays, { maxPaths: 4000, minIntensity: 1e-4 });
    const bow = paths.filter((p) => p.interactions === 3 && p.end === 'escaped' && p.tirCount === 0);
    expect(bow.length).toBeGreaterThan(60);
    const g = rainbowGeometry(n, 1)!;
    const minDev = Math.min(...bow.map(pathDeviation));
    expect(deg(minDev)).toBeCloseTo(deg(g.deviation), 1);
    // The bow is a caustic: no path deviates less, so light piles up at 42°.
    for (const p of bow) expect(deg(pathDeviation(p))).toBeGreaterThan(deg(g.deviation) - 0.02);
    // The brightening ray is the one that entered at the predicted impact
    // parameter. Its own `points[0]` is the *back* of the droplet — the rainbow
    // path is a branch queued there — so the entry offset has to come from the
    // input ray it descends from. That is what `sourceIndex` is for.
    const brightest = bow.reduce((a, b) => (pathDeviation(a) < pathDeviation(b) ? a : b));
    expect(brightest.branchDepth).toBe(1);
    const b = Math.abs(rays[brightest.sourceIndex].y);
    expect(b).toBeCloseTo(Math.sin(g.incidenceAngle), 1);
  });

  it('puts the red bow outside the blue one, through the tracer', () => {
    // Dispersion enters through the ray's wavelength against a named medium, not
    // through a per-colour scene: one droplet, two beams.
    const scene: OpticalSurface[] = [
      {
        kind: 'circle',
        cx: 0,
        cy: 0,
        r: 1,
        interaction: 'refract',
        mediumOutside: 'vacuum',
        mediumInside: 'water',
      },
    ];
    const bowAngle = (nm: number): number => {
      const paths = traceRays(scene, rayBeam(-5, 0, 0, 1.96, 99, nm), {
        maxPaths: 4000,
        minIntensity: 1e-4,
      });
      const bow = paths.filter((p) => p.interactions === 3 && p.end === 'escaped');
      return Math.PI - Math.min(...bow.map(pathDeviation));
    };
    const red = bowAngle(700);
    const blue = bowAngle(400);
    expect(red).toBeGreaterThan(blue);
    expect(deg(red)).toBeCloseTo(deg(rainbowGeometry(cauchyIndex('water', 700), 1)!.viewingAngle), 1);
    expect(deg(blue)).toBeCloseTo(deg(rainbowGeometry(cauchyIndex('water', 400), 1)!.viewingAngle), 1);
  });

  it('re-enters the same circle it just left, rather than tunnelling out', () => {
    // The epsilon test. A circle is the one surface a ray must be allowed to hit
    // twice in a row; if `T_EPS` were applied as "skip this surface" the ray
    // would sail straight out of the droplet and every sphere would be invisible.
    const paths = traceRays([droplet(1.5)], [{ x: -5, y: 0.4, dx: 1, dy: 0 }], { maxPaths: 64 });
    const main = paths[0];
    expect(main.interactions).toBe(2);
    for (const [x, y] of main.points.slice(1, 3)) expect(Math.hypot(x, y)).toBeCloseTo(1, 10);
    // Entry on the left, exit on the right.
    expect(main.points[1][0]).toBeLessThan(0);
    expect(main.points[2][0]).toBeGreaterThan(0);
  });

  it('passes a ray through the centre undeviated', () => {
    const paths = traceRays([droplet(1.5)], [{ x: -5, y: 0, dx: 1, dy: 0 }], { maxPaths: 64 });
    const main = paths[0];
    expect(main.interactions).toBe(2);
    expect(pathDeviation(main)).toBeCloseTo(0, 12);
    expect(main.points[1][0]).toBeCloseTo(-1, 12);
    expect(main.points[2][0]).toBeCloseTo(1, 12);
    // Both hits are head-on, so the front-face partial reflection is the 4%
    // normal-incidence one, sent straight back the way it came. Pick it by
    // interaction count: the deeper branches (in, back-reflect, out) also sit at
    // branchDepth 1 and carry 0.96·0.04·0.96 instead.
    const ghost = paths.find((p) => p.branchDepth === 1 && p.interactions === 1)!;
    expect(ghost.intensity).toBeCloseTo(0.04, 10);
    expect(pathDeviation(ghost)).toBeCloseTo(Math.PI, 10);
    const doubleGhost = paths.find((p) => p.branchDepth === 1 && p.interactions === 3);
    if (doubleGhost) expect(doubleGhost.intensity).toBeCloseTo(0.96 * 0.04 * 0.96, 10);
  });

  it('misses a circle it does not point at', () => {
    const paths = traceRays([droplet(1.5)], [{ x: -5, y: 1.2, dx: 1, dy: 0 }]);
    expect(paths).toHaveLength(1);
    expect(paths[0].interactions).toBe(0);
    // Behind the ray is not ahead of it.
    const behind = traceRays([droplet(1.5)], [{ x: 5, y: 0, dx: 1, dy: 0 }]);
    expect(behind[0].interactions).toBe(0);
  });
});

describe('ray sources and diagnostics', () => {
  it('builds a fan spanning the requested angle', () => {
    const rays = rayFan(1, 2, 0, Math.PI / 2, 5, 500);
    expect(rays).toHaveLength(5);
    for (const r of rays) {
      expect(r.x).toBe(1);
      expect(r.y).toBe(2);
      expect(Math.hypot(r.dx, r.dy)).toBeCloseTo(1, 14);
      expect(r.wavelengthNm).toBe(500);
    }
    expect(deg(Math.atan2(rays[0].dy, rays[0].dx))).toBeCloseTo(-45, 12);
    expect(deg(Math.atan2(rays[4].dy, rays[4].dx))).toBeCloseTo(45, 12);
    expect(Math.atan2(rays[2].dy, rays[2].dx)).toBeCloseTo(0, 12);
    // A "single ray" is the central one, not a division by zero.
    const one = rayFan(0, 0, 0.7, Math.PI, 1);
    expect(one).toHaveLength(1);
    expect(Math.atan2(one[0].dy, one[0].dx)).toBeCloseTo(0.7, 12);
    expect(one[0].wavelengthNm).toBe(undefined);
    expect(() => rayFan(0, 0, 0, 1, 0)).toThrow('at least one ray');
  });

  it('builds a collimated beam across the requested width', () => {
    const rays = rayBeam(0, 0, 0, 4, 5);
    expect(rays).toHaveLength(5);
    for (const r of rays) {
      expect(r.dx).toBeCloseTo(1, 14);
      expect(r.dy).toBeCloseTo(0, 14);
      expect(r.x).toBeCloseTo(0, 14);
    }
    // Offset runs across the beam, a quarter turn from the direction.
    expect(rays.map((r) => r.y)).toEqual([-2, -1, 0, 1, 2]);
    const tilted = rayBeam(0, 0, Math.PI / 2, 4, 3);
    expect(tilted.map((r) => Math.round(r.x * 1e12) / 1e12)).toEqual([2, 0, -2]);
    const single = rayBeam(1, 1, 0.3, 4, 1)[0];
    expect(single.x).toBe(1);
    expect(single.y).toBe(1);
    expect(() => rayBeam(0, 0, 0, 1, 1.5)).toThrow('at least one ray');
  });

  it('tags each path with the input ray it descends from', () => {
    const scene = [horizontalInterface(0, 1, 1.5)];
    const paths = traceRays(scene, [
      { x: -2, y: 5, dx: 0.3, dy: -1 },
      { x: 2, y: 5, dx: -0.3, dy: -1 },
    ]);
    expect(paths).toHaveLength(4);
    // Emitted in input order, with each branch carrying its ancestor's identity
    // and original direction — which is what makes `pathDeviation` meaningful for
    // a branch that starts mid-scene.
    expect(paths.map((p) => p.sourceIndex)).toEqual([0, 0, 1, 1]);
    for (const p of paths) {
      const r = p.sourceIndex === 0 ? { dx: 0.3, dy: -1 } : { dx: -0.3, dy: -1 };
      expect(p.sourceAngle).toBeCloseTo(Math.atan2(r.dy, r.dx), 12);
    }
  });

  it('reports what the limits cut off', () => {
    const scene = [horizontalInterface(0, 1, 1.5), horizontalInterface(-2, 1.5, 1)];
    const tracer = new OpticsRayTracer();
    const t1 = 30 * DEG;
    const rays: InputRay[] = [{ x: 0, y: 1, dx: Math.sin(t1), dy: -Math.cos(t1) }];

    // A scene that cannot branch is the only one where nothing is ever dropped.
    tracer.trace([{ kind: 'segment', x1: 2, y1: -3, x2: 2, y2: 3, interaction: 'absorb' }], [
      { x: -1, y: 0, dx: 1, dy: 0 },
    ]);
    expect(tracer.diagnostics.truncated).toBe(false);
    expect(tracer.diagnostics.branchesDropped).toBe(0);
    expect(tracer.diagnostics.paths).toBe(1);

    // A slab branches at every crossing, so the tree is infinite and something is
    // always pruned — but pruning at the caller's own floor is not truncation.
    const full = tracer.trace(scene, rays, { maxPaths: 4096, minIntensity: 1e-4 });
    expect(tracer.diagnostics.paths).toBe(full.length);
    expect(full.length).toBeGreaterThan(2);
    expect(tracer.diagnostics.branchesDropped).toBeGreaterThan(0);
    expect(tracer.diagnostics.truncated).toBe(false);
    expect(tracer.diagnostics.maxInteractions).toBeGreaterThan(2);

    // Raising the floor prunes more and keeps fewer, still without truncating.
    const coarse = tracer.trace(scene, rays, { maxPaths: 4096, minIntensity: 0.5 });
    expect(coarse.length).toBeLessThan(full.length);
    expect(tracer.diagnostics.truncated).toBe(false);

    // A hard structural cap is different: it hides light the caller asked to see,
    // so it must say so rather than returning a partial picture that looks whole.
    const capped = tracer.trace(scene, rays, { maxPaths: 2, minIntensity: 1e-4 });
    expect(capped).toHaveLength(2);
    expect(tracer.diagnostics.truncated).toBe(true);
    expect(tracer.diagnostics.branchesDropped).toBeGreaterThan(0);

    // Diagnostics are reset per trace, not accumulated across frames.
    tracer.trace([], rays);
    expect(tracer.diagnostics.paths).toBe(1);
    expect(tracer.diagnostics.interactions).toBe(0);
    expect(tracer.diagnostics.tirEvents).toBe(0);
    expect(tracer.diagnostics.branchesDropped).toBe(0);
    expect(tracer.diagnostics.maxInteractions).toBe(0);
    expect(tracer.diagnostics.truncated).toBe(false);
  });

  it('bounds a ray trapped between two mirrors', () => {
    const scene: OpticalSurface[] = [
      { kind: 'segment', x1: -50, y1: 0, x2: 50, y2: 0, interaction: 'mirror' },
      { kind: 'segment', x1: -50, y1: 4, x2: 50, y2: 4, interaction: 'mirror' },
    ];
    const paths = traceRays(scene, [{ x: 0, y: 0.5, dx: 1, dy: 1 }], { maxBounces: 7 });
    expect(paths).toHaveLength(1);
    expect(paths[0].interactions).toBe(7);
    expect(paths[0].end).toBe('max-bounces');
    expect(paths[0].intensity).toBe(1);

    const short = traceRays(scene, [{ x: 0, y: 0.5, dx: 1, dy: 1 }], { maxPointsPerPath: 4 });
    expect(short[0].points).toHaveLength(4);
    expect(short[0].end).toBe('max-points');
  });

  it('rejects a degenerate input ray instead of emitting NaN', () => {
    expect(() => traceRays([], [{ x: 0, y: 0, dx: 0, dy: 0 }])).toThrow('zero or non-finite');
    expect(() => traceRays([], [{ x: 0, y: 0, dx: NaN, dy: 1 }])).toThrow('zero or non-finite');
    expect(() => traceRays([], [{ x: Infinity, y: 0, dx: 1, dy: 0 }])).toThrow('non-finite origin');
  });

  it('measures polyline length and exit direction', () => {
    expect(pathLength([])).toBe(0);
    expect(pathLength([[0, 0]])).toBe(0);
    expect(
      pathLength([
        [0, 0],
        [3, 4],
        [3, 9],
      ]),
    ).toBeCloseTo(10, 12);
    expect(pathExitAngle({ points: [[0, 0]] } as RayPath)).toBeNaN();
    expect(pathDeviation({ points: [[0, 0]], sourceAngle: 0 } as RayPath)).toBe(0);
  });
});
