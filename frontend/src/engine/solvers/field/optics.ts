/**
 * Numora — geometric optics: dispersion, Snell, Fresnel, thin lenses and
 * mirrors, and a branching 2D ray tracer.
 *
 * This is the one module in `field/` that owns no grid. Geometric optics has no
 * field buffer to fill — the observable is a set of polylines — so importing
 * `grid.ts` here would buy nothing and imply a spatial discretisation that does
 * not exist. Rays are traced in exact world coordinates and are limited only by
 * float precision, which is why the analytic checks below hold to 10+ digits
 * rather than to a truncation order.
 *
 * **Two representations of refraction, deliberately both.**
 *
 * The scalar form (`snellAngle`, `prismDeviation`) takes angles from a normal and
 * is what a textbook result is stated in, so it is what the tests compare
 * against. The vector form (`refractDirection`, `reflectDirection`) takes a
 * direction and a surface normal and is what a tracer can actually use, because
 * a tracer never knows an "angle of incidence" — it knows `d̂` and `n̂`. Keeping
 * both and testing that `n₁sinθ₁ = n₂sinθ₂` holds for the *vector* result is how
 * a sign error in the `(η cosI − cosT) n̂` term gets caught; such an error still
 * produces a plausible bent ray, just at the wrong angle.
 *
 * **Total internal reflection is `null`, not a clamped angle.** `Math.asin` of
 * anything above 1 is `NaN`, and a `NaN` direction propagates silently through a
 * tracer until the renderer draws nothing. Returning `null` forces the caller to
 * name the TIR branch, which is the branch that makes a fibre, a prism periscope
 * and the bright side of a rainbow.
 *
 * **Fresnel splits intensity; the tracer follows the stronger branch and queues
 * the weaker one.** Every refracting interface reflects a little, and that little
 * is the entire primary rainbow (a 6% internal reflection at the back of a
 * droplet). A tracer that ignored partial reflection would be correct about
 * Snell and unable to draw the one picture people ask for.
 *
 * **Sign convention for lenses and mirrors is the real-is-positive Gaussian
 * one:** `1/f = 1/d_o + 1/d_i`, `m = −d_i/d_o`. `d_o > 0` for an object on the
 * incoming side, `d_i > 0` for a real image (downstream of a lens, in front of a
 * mirror), `f > 0` for converging (convex lens, concave mirror). Every other
 * convention in circulation differs from this one by a sign on `d_i`, which
 * flips real images to virtual — so the convention is stated here once and the
 * tests pin it with the two cases that distinguish them (`d_o = 2f ⇒ d_i = 2f`,
 * `m = −1`, real and inverted).
 */

/** Direction or point. Named to avoid colliding with `fields.ts`'s `Vec2` on re-export. */
export interface OpticsVec2 {
  x: number;
  y: number;
}

/** Vacuum speed of light, m/s. Matches `units.ts`'s `c_light`. */
export const SPEED_OF_LIGHT = 299792458;

/** Fraunhofer lines, nm — the wavelengths the Abbe number is defined at. */
export const LINE_D = 589.29;
export const LINE_F = 486.13;
export const LINE_C = 656.27;

// ---------------------------------------------------------------------------
// Dispersion
// ---------------------------------------------------------------------------

/**
 * Cauchy coefficients, `n(λ) = A + B/λ² + C/λ⁴` with **λ in micrometres**.
 *
 * The µm convention is not cosmetic: with λ in nm the `B` coefficients would be
 * order 10³ and `C` order 10⁹, and a fit evaluated in the wrong unit gives an
 * index near `A` — i.e. it still looks like glass, just without dispersion, so
 * the rainbow silently collapses to a white line. `cauchyIndex` takes nm and
 * converts, so the unit lives in exactly one place.
 */
export interface CauchyCoefficients {
  A: number;
  B: number;
  C?: number;
}

/**
 * Named media. Values are fits chosen to reproduce the textbook `n_D` at the
 * sodium line to four decimals, which is the number every problem set quotes.
 */
export const CAUCHY_MEDIA: Record<string, CauchyCoefficients> = {
  vacuum: { A: 1, B: 0 },
  air: { A: 1.0002726, B: 1.28e-6 },
  water: { A: 1.3244, B: 3.05e-3, C: 2e-5 },
  ice: { A: 1.3008, B: 2.86e-3 },
  ethanol: { A: 1.3523, B: 3.15e-3 },
  acrylic: { A: 1.4832, B: 2.78e-3 },
  'fused-silica': { A: 1.4485, B: 3.54e-3 },
  'crown-glass': { A: 1.5046, B: 4.2e-3 },
  'flint-glass': { A: 1.628, B: 1.15e-2 },
  sapphire: { A: 1.7495, B: 6.5e-3 },
  diamond: { A: 2.38, B: 1.29e-2 },
};

/**
 * Refractive index of a named medium at `wavelengthNm`.
 *
 * Defaults to the sodium D line, so `cauchyIndex('water')` is the 1.333 everyone
 * expects rather than a value that depends on an unstated colour.
 */
export function cauchyIndex(medium: string, wavelengthNm = LINE_D): number {
  const c = CAUCHY_MEDIA[medium];
  if (!c) {
    throw new Error(
      `cauchyIndex: unknown medium "${medium}" (have ${Object.keys(CAUCHY_MEDIA).join(', ')})`,
    );
  }
  if (!Number.isFinite(wavelengthNm) || wavelengthNm <= 0) {
    throw new Error(`cauchyIndex: wavelength must be positive, got ${wavelengthNm}`);
  }
  const um = wavelengthNm / 1000;
  const um2 = um * um;
  return c.A + c.B / um2 + (c.C ?? 0) / (um2 * um2);
}

/**
 * Abbe number `V_D = (n_D − 1)/(n_F − n_C)`: how little a medium disperses.
 *
 * Large means weakly dispersive. Crown glass lands near 60, flint near 35, and
 * that ratio is why an achromatic doublet is one of each — a fact the table
 * above has to reproduce or the doublet demo will not cancel.
 */
export function abbeNumber(medium: string): number {
  const nD = cauchyIndex(medium, LINE_D);
  const nF = cauchyIndex(medium, LINE_F);
  const nC = cauchyIndex(medium, LINE_C);
  const spread = nF - nC;
  // A dispersionless medium has nothing to achromatise, so its Abbe number is
  // unbounded. Returning the raw 0/0 would hand callers a NaN that then poisons
  // any achromat-design arithmetic downstream without ever looking like an error.
  if (spread === 0) return Infinity;
  return (nD - 1) / spread;
}

/** Phase velocity in a medium of index `n`, m/s. */
export function phaseVelocity(n: number): number {
  return SPEED_OF_LIGHT / n;
}

/** Wavelength inside a medium: `λ = λ₀/n`. The frequency is what is conserved. */
export function wavelengthInMedium(vacuumWavelengthNm: number, n: number): number {
  return vacuumWavelengthNm / n;
}

// ---------------------------------------------------------------------------
// Snell, critical angle, Brewster
// ---------------------------------------------------------------------------

/**
 * Snell's law in angles: the refracted angle from the normal, or `null` for TIR.
 *
 * `theta1` is measured from the normal and may be negative (the sign carries
 * which side of the normal), in which case the result carries the same sign.
 */
export function snellAngle(n1: number, n2: number, theta1: number): number | null {
  if (!(n1 > 0) || !(n2 > 0)) throw new Error(`snellAngle: indices must be positive, got ${n1}, ${n2}`);
  const sinT = (n1 * Math.sin(theta1)) / n2;
  if (Math.abs(sinT) > 1) return null;
  return Math.asin(sinT);
}

/**
 * Critical angle `asin(n₂/n₁)`, or `null` when `n₁ ≤ n₂`.
 *
 * `null` rather than `NaN` because "there is no critical angle going into a
 * denser medium" is a physical statement, and a caller drawing a TIR marker
 * needs to distinguish it from a computation that failed.
 */
export function criticalAngle(n1: number, n2: number): number | null {
  if (!(n1 > 0) || !(n2 > 0)) throw new Error(`criticalAngle: indices must be positive, got ${n1}, ${n2}`);
  if (n1 <= n2) return null;
  return Math.asin(n2 / n1);
}

/** Brewster angle `atan(n₂/n₁)`: the incidence at which the p-reflectance vanishes. */
export function brewsterAngle(n1: number, n2: number): number {
  if (!(n1 > 0) || !(n2 > 0)) throw new Error(`brewsterAngle: indices must be positive, got ${n1}, ${n2}`);
  return Math.atan2(n2, n1);
}

/**
 * Vector Snell. `d` is the incoming direction, `n` the unit normal on the
 * *incident* side (so `d·n < 0`); returns the unit refracted direction, or
 * `null` for TIR.
 *
 * The caller is responsible for having oriented `n` toward the incoming ray —
 * `traceRays` does this by flipping the surface normal when it hits a back face.
 * A tracer that skipped the flip would refract with `n₁` and `n₂` swapped and
 * produce a ray that bends the wrong way at every exit face, which on a prism
 * looks like a prism with the wrong index rather than like a bug.
 */
export function refractDirection(
  d: OpticsVec2,
  n: OpticsVec2,
  n1: number,
  n2: number,
): OpticsVec2 | null {
  const eta = n1 / n2;
  let cosI = -(d.x * n.x + d.y * n.y);
  let nx = n.x;
  let ny = n.y;
  // Which side is `n1` is fixed by `d` — the ray comes from the `n1` medium — so
  // the normal's orientation carries no extra information and must not change the
  // answer. Flipping it here makes this match `reflectDirection`'s indifference;
  // without it, handing in the far-side normal returns a unit vector on the
  // correct side of the interface with the wrong bend, which is invisible to a
  // unit-length or which-side check and shows up only as a wrong index.
  if (cosI < 0) {
    cosI = -cosI;
    nx = -nx;
    ny = -ny;
  }
  const sin2T = eta * eta * (1 - cosI * cosI);
  if (sin2T > 1) return null;
  const cosT = Math.sqrt(1 - sin2T);
  const f = eta * cosI - cosT;
  return { x: eta * d.x + f * nx, y: eta * d.y + f * ny };
}

/** Mirror reflection `d + 2(−d·n)n`, with `n` a unit normal (either orientation works). */
export function reflectDirection(d: OpticsVec2, n: OpticsVec2): OpticsVec2 {
  const dot = d.x * n.x + d.y * n.y;
  return { x: d.x - 2 * dot * n.x, y: d.y - 2 * dot * n.y };
}

export interface FresnelCoefficients {
  /** Amplitude reflection coefficients (signed). */
  rs: number;
  rp: number;
  /** Power reflectances. */
  Rs: number;
  Rp: number;
  /** Unpolarized power reflectance `(Rs + Rp)/2`. */
  reflectance: number;
  /** `1 − reflectance`. Energy is conserved by construction, and tested. */
  transmittance: number;
  /** Refracted angle, or `null` under TIR (in which case both `R` are 1). */
  refractedAngle: number | null;
  totalInternalReflection: boolean;
}

/**
 * Fresnel power split at a smooth interface, for incidence `theta1` from the
 * normal (`0 ≤ theta1 < π/2`).
 *
 * Only the real, non-absorbing case: `n₁`, `n₂` real. Under TIR both
 * reflectances are exactly 1 rather than the modulus of a complex amplitude,
 * because the evanescent branch carries no time-averaged power across the
 * interface and a tracer has nothing to do with a complex direction.
 */
export function fresnel(n1: number, n2: number, theta1: number): FresnelCoefficients {
  const a = Math.abs(theta1);
  const t2 = snellAngle(n1, n2, a);
  if (t2 === null) {
    return {
      rs: 1,
      rp: 1,
      Rs: 1,
      Rp: 1,
      reflectance: 1,
      transmittance: 0,
      refractedAngle: null,
      totalInternalReflection: true,
    };
  }
  const cosI = Math.cos(a);
  const cosT = Math.cos(t2);
  const rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
  const rp = (n2 * cosI - n1 * cosT) / (n2 * cosI + n1 * cosT);
  const Rs = rs * rs;
  const Rp = rp * rp;
  const reflectance = 0.5 * (Rs + Rp);
  return {
    rs,
    rp,
    Rs,
    Rp,
    reflectance,
    transmittance: 1 - reflectance,
    refractedAngle: t2,
    totalInternalReflection: false,
  };
}

export type Polarization = 'unpolarized' | 's' | 'p';

/** The reflectance a given polarization sees. Keeps the branch out of the tracer. */
export function fresnelReflectance(f: FresnelCoefficients, polarization: Polarization): number {
  return polarization === 's' ? f.Rs : polarization === 'p' ? f.Rp : f.reflectance;
}

// ---------------------------------------------------------------------------
// Prisms and rainbows — closed forms the tracer is checked against
// ---------------------------------------------------------------------------

/**
 * Deviation of a ray through a prism of apex angle `A` and index `n`, entering
 * the first face at `theta1` from its normal. `null` if the ray totally
 * internally reflects at the second face instead of exiting.
 *
 * `n` is relative to the surrounding medium, so a glass prism in water takes
 * `n_glass/n_water`.
 */
export function prismDeviation(apexAngle: number, n: number, theta1: number): number | null {
  const t2 = snellAngle(1, n, theta1);
  if (t2 === null) return null;
  const t3 = apexAngle - t2;
  const t4 = snellAngle(n, 1, t3);
  if (t4 === null) return null;
  return theta1 + t4 - apexAngle;
}

/**
 * Minimum deviation `2·asin(n·sin(A/2)) − A`, reached at symmetric passage.
 *
 * `null` when the prism cannot pass a symmetric ray at all — `n·sin(A/2) > 1`,
 * which is the "the apex is too steep for this glass" case (a 60° flint prism is
 * fine, a 90° diamond one is not).
 */
export function prismMinimumDeviation(apexAngle: number, n: number): number | null {
  const s = n * Math.sin(apexAngle / 2);
  if (Math.abs(s) > 1) return null;
  return 2 * Math.asin(s) - apexAngle;
}

/** Inverse of the above: the classic spectrometer measurement of `n`. */
export function prismIndexFromMinimumDeviation(apexAngle: number, minDeviation: number): number {
  return Math.sin((apexAngle + minDeviation) / 2) / Math.sin(apexAngle / 2);
}

export interface RainbowGeometry {
  /** Incidence on the droplet at minimum deviation. */
  incidenceAngle: number;
  refractionAngle: number;
  /** Total deviation of the ray, radians. ~138° for the primary bow. */
  deviation: number;
  /** Angle from the antisolar point, `|D − π|`. ~42° primary, ~51° secondary. */
  viewingAngle: number;
  internalReflections: number;
}

/**
 * The rainbow, closed form: for `k` internal reflections inside a sphere of
 * index `n`, the deviation is stationary at `cos²θ₁ = (n² − 1)/(k² + 2k)`.
 *
 * Included here — not in a demo — because it is the one nontrivial prediction
 * that exercises refraction, internal reflection and refraction again against a
 * single number, and the tracer is checked against it. `null` when no stationary
 * ray exists (`n ≥ √(k²+2k+1)`, i.e. an index too high for that order).
 */
export function rainbowGeometry(n: number, internalReflections = 1): RainbowGeometry | null {
  const k = Math.floor(internalReflections);
  if (k < 1) throw new Error(`rainbowGeometry: need at least one internal reflection, got ${internalReflections}`);
  const cos2 = (n * n - 1) / (k * k + 2 * k);
  if (!(cos2 >= 0) || cos2 > 1) return null;
  const t1 = Math.acos(Math.sqrt(cos2));
  const t2 = Math.asin(Math.sin(t1) / n);
  const deviation = 2 * t1 - 2 * (k + 1) * t2 + k * Math.PI;
  return {
    incidenceAngle: t1,
    refractionAngle: t2,
    deviation,
    viewingAngle: Math.abs(deviation - Math.PI),
    internalReflections: k,
  };
}

// ---------------------------------------------------------------------------
// Thin lenses and spherical mirrors
// ---------------------------------------------------------------------------

export interface ImageFormation {
  /** `d_i`. Positive is real; `Infinity` when the object sits at the focal point. */
  imageDistance: number;
  /** `m = −d_i/d_o`. Negative means inverted. */
  magnification: number;
  imageHeight: number;
  real: boolean;
  inverted: boolean;
  /** `1/f`, dioptres when `f` is in metres. */
  power: number;
}

/**
 * Thin lens, real-is-positive: `1/f = 1/d_o + 1/d_i`, `m = −d_i/d_o`.
 *
 * `d_o = f` gives `imageDistance = Infinity` and `magnification = −Infinity`
 * rather than a throw, because that is the physically meaningful answer (a
 * collimated output) and a renderer can draw parallel outgoing rays from it. It
 * is `f = 0` that is nonsense, and that throws.
 */
export function thinLensImage(f: number, objectDistance: number, objectHeight = 1): ImageFormation {
  if (!Number.isFinite(f) || f === 0) {
    throw new Error(`thinLensImage: focal length must be finite and non-zero, got ${f}`);
  }
  if (!Number.isFinite(objectDistance)) {
    throw new Error(`thinLensImage: object distance must be finite, got ${objectDistance}`);
  }
  const inv = 1 / f - 1 / objectDistance;
  const imageDistance = inv === 0 ? Infinity : 1 / inv;
  const magnification = -imageDistance / objectDistance;
  return {
    imageDistance,
    magnification,
    imageHeight: magnification * objectHeight,
    real: imageDistance > 0 && Number.isFinite(imageDistance),
    inverted: magnification < 0,
    power: 1 / f,
  };
}

/**
 * Spherical mirror, same equation and same convention: `f = R/2`, `f > 0`
 * concave (converging), `d_i > 0` a real image in front of the mirror.
 *
 * Sharing `thinLensImage`'s algebra is the point. The two are the same Gaussian
 * relation, and the historical practice of giving mirrors their own sign rules
 * is what produces engines where a concave mirror and a convex lens disagree
 * about where the image is.
 */
export function mirrorImage(f: number, objectDistance: number, objectHeight = 1): ImageFormation {
  return thinLensImage(f, objectDistance, objectHeight);
}

/** `f = R/2`. `R > 0` for a concave mirror (centre of curvature in front). */
export function sphericalMirrorFocalLength(R: number): number {
  return R / 2;
}

/**
 * Lensmaker's equation for a thin lens: `1/f = (n_l/n_m − 1)(1/R₁ − 1/R₂)`.
 *
 * `R₁`/`R₂` follow the light: positive when the centre of curvature is
 * downstream. So a symmetric biconvex lens is `R₁ = +R`, `R₂ = −R`, and a
 * biconcave one is the reverse — the sign pair, not the magnitudes, is what
 * makes it converge. `Infinity` is accepted for a flat face.
 */
export function lensmakerFocalLength(
  nLens: number,
  R1: number,
  R2: number,
  nMedium = 1,
): number {
  if (!(nLens > 0) || !(nMedium > 0)) {
    throw new Error(`lensmakerFocalLength: indices must be positive, got ${nLens}, ${nMedium}`);
  }
  const c1 = Number.isFinite(R1) ? 1 / R1 : 0;
  const c2 = Number.isFinite(R2) ? 1 / R2 : 0;
  const inv = (nLens / nMedium - 1) * (c1 - c2);
  return inv === 0 ? Infinity : 1 / inv;
}

/** Two thin lenses in contact: powers add. The achromat's whole trick. */
export function combinedFocalLength(f1: number, f2: number, separation = 0): number {
  const inv = 1 / f1 + 1 / f2 - separation / (f1 * f2);
  return inv === 0 ? Infinity : 1 / inv;
}

export interface PrincipalRaysConfig {
  /** Focal length; `> 0` converging. */
  f: number;
  /** Lens plane, world x. */
  lensX: number;
  /** Object tip. `objectX < lensX` puts the object on the incoming side. */
  objectX: number;
  objectY: number;
  /** Optic axis, world y. */
  axisY?: number;
  /** How far past the lens to extend rays when the image is virtual or at infinity. */
  extend?: number;
}

export interface PrincipalRays {
  image: ImageFormation;
  /** World position of the image tip; `x` is `Infinity` for a collimated output. */
  imageX: number;
  imageY: number;
  /** One polyline per principal ray, `[[x, y], …]`, in world coordinates. */
  rays: [number, number][][];
  focalNear: number;
  focalFar: number;
}

/**
 * The three principal rays of a thin lens, as polylines the renderer can stroke.
 *
 * Ray 1 arrives parallel to the axis and leaves through the far focus. Ray 2
 * passes the centre undeviated. Ray 3 arrives through the near focus and leaves
 * parallel. For a diverging lens the outgoing directions are *away from* the
 * near focus rather than toward the far one; that flip is folded into a single
 * `sign(f)` so there is one code path rather than two that can drift apart.
 *
 * Degenerate geometries drop the ray that is undefined rather than emitting a
 * `NaN` polyline: an object exactly at the near focal plane makes ray 3 vertical
 * (no finite crossing of the lens plane), and an object in the lens plane makes
 * all three meaningless.
 */
export function thinLensPrincipalRays(config: PrincipalRaysConfig): PrincipalRays {
  const { f, lensX, objectX, objectY } = config;
  const axisY = config.axisY ?? 0;
  const objectDistance = lensX - objectX;
  if (!(objectDistance > 0)) {
    throw new Error(`thinLensPrincipalRays: object must be on the incoming side, got objectX=${objectX} lensX=${lensX}`);
  }
  const h = objectY - axisY;
  const image = thinLensImage(f, objectDistance, h);
  const imageX = Number.isFinite(image.imageDistance) ? lensX + image.imageDistance : Infinity;
  const imageY = Number.isFinite(image.imageHeight) ? axisY + image.imageHeight : Infinity;

  const extend = config.extend ?? Math.max(2 * Math.abs(f), 2 * objectDistance);
  // Draw out to the image when it is real and downstream; otherwise a fixed run,
  // so a virtual image still gets rays long enough to back-extrapolate.
  const endX = Number.isFinite(imageX) && imageX > lensX ? imageX : lensX + extend;
  const sgn = f > 0 ? 1 : -1;
  const rays: [number, number][][] = [];

  // Ray 1: parallel in at height `objectY`, then through the far focus.
  {
    const dx = Math.abs(f);
    const dy = sgn * (axisY - objectY);
    const t = (endX - lensX) / dx;
    rays.push([
      [objectX, objectY],
      [lensX, objectY],
      [endX, objectY + t * dy],
    ]);
  }

  // Ray 2: straight through the lens centre.
  {
    const dy = axisY - objectY;
    const t = (endX - objectX) / objectDistance;
    rays.push([
      [objectX, objectY],
      [lensX, axisY],
      [endX, objectY + t * dy],
    ]);
  }

  // Ray 3: in through the near focus, out parallel to the axis.
  {
    const nearX = lensX - f;
    const run = nearX - objectX;
    if (Math.abs(run) > 1e-12) {
      const slope = (axisY - objectY) / run;
      const yAtLens = objectY + slope * objectDistance;
      if (Number.isFinite(yAtLens)) {
        rays.push([
          [objectX, objectY],
          [lensX, yAtLens],
          [endX, yAtLens],
        ]);
      }
    }
  }

  return { image, imageX, imageY, rays, focalNear: lensX - f, focalFar: lensX + f };
}

// ---------------------------------------------------------------------------
// Scene geometry
// ---------------------------------------------------------------------------

export type SurfaceInteraction = 'refract' | 'mirror' | 'absorb';

interface SurfaceCommon {
  interaction: SurfaceInteraction;
  /**
   * Index on the side the outward normal points to, and on the far side. Ignored
   * when the matching `medium*` name is set and dispersion is wanted.
   */
  nOutside?: number;
  nInside?: number;
  mediumOutside?: string;
  mediumInside?: string;
  /** Applies to `mirror` only. */
  reflectivity?: number;
  id?: string;
}

/**
 * A straight interface from `(x1, y1)` to `(x2, y2)`.
 *
 * **Normal is the right-hand one, `(dy, −dx)/L`**, so for a
 * counter-clockwise polygon it points outward. That single convention is why
 * `polygonSurfaces` can build a prism without the caller thinking about normals,
 * and why a polygon wound the wrong way is silently repaired there rather than
 * producing a solid that refracts inside-out.
 */
export interface SegmentSurface extends SurfaceCommon {
  kind: 'segment';
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** A circular interface. Normal is outward radial; a droplet, a lens face, a ball lens. */
export interface CircleSurface extends SurfaceCommon {
  kind: 'circle';
  cx: number;
  cy: number;
  r: number;
}

export type OpticalSurface = SegmentSurface | CircleSurface;

/** Outward unit normal of a segment: the right-hand normal. */
export function segmentNormal(s: SegmentSurface): OpticsVec2 {
  const dx = s.x2 - s.x1;
  const dy = s.y2 - s.y1;
  const L = Math.hypot(dx, dy);
  if (!(L > 0)) throw new Error('segmentNormal: degenerate segment of zero length');
  return { x: dy / L, y: -dx / L };
}

/**
 * A closed polygon as a set of segment surfaces with outward normals.
 *
 * Winding is normalised to counter-clockwise first (by signed area), so callers
 * can list a prism's corners in either order. A clockwise polygon left alone
 * would have every normal pointing inward, which makes the tracer treat the
 * outside as the dense medium — a prism that refracts backwards, which reads as
 * a wrong index rather than as a wrong sign.
 */
export function polygonSurfaces(
  points: [number, number][],
  options: Omit<SurfaceCommon, 'id'> & { idPrefix?: string },
): SegmentSurface[] {
  if (points.length < 3) throw new Error(`polygonSurfaces: need at least 3 points, got ${points.length}`);
  let area2 = 0;
  for (let i = 0; i < points.length; i++) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[(i + 1) % points.length];
    area2 += x0 * y1 - x1 * y0;
  }
  const pts = area2 < 0 ? [...points].reverse() : points;
  const { idPrefix, ...common } = options;
  const out: SegmentSurface[] = [];
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    out.push({ kind: 'segment', x1, y1, x2, y2, ...common, id: idPrefix ? `${idPrefix}${i}` : undefined });
  }
  return out;
}

/**
 * A regular prism (an equilateral triangle by default) centred on `(cx, cy)`.
 *
 * `rotation` turns it about its centre, which is how a Bending Light scene sweeps
 * the incidence angle without moving the source.
 */
export function regularPolygonPoints(
  sides: number,
  cx: number,
  cy: number,
  radius: number,
  rotation = Math.PI / 2,
): [number, number][] {
  if (!Number.isInteger(sides) || sides < 3) throw new Error(`regularPolygonPoints: need ≥3 sides, got ${sides}`);
  const pts: [number, number][] = [];
  for (let i = 0; i < sides; i++) {
    const th = rotation + (2 * Math.PI * i) / sides;
    pts.push([cx + radius * Math.cos(th), cy + radius * Math.sin(th)]);
  }
  return pts;
}

/** Axis-aligned bounding box of a scene, used to size the escape distance. */
export function sceneBounds(scene: readonly OpticalSurface[]): {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
} {
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  const put = (x: number, y: number): void => {
    if (x < xMin) xMin = x;
    if (x > xMax) xMax = x;
    if (y < yMin) yMin = y;
    if (y > yMax) yMax = y;
  };
  for (const s of scene) {
    if (s.kind === 'segment') {
      put(s.x1, s.y1);
      put(s.x2, s.y2);
    } else {
      put(s.cx - s.r, s.cy - s.r);
      put(s.cx + s.r, s.cy + s.r);
    }
  }
  if (!Number.isFinite(xMin)) return { xMin: 0, xMax: 0, yMin: 0, yMax: 0 };
  return { xMin, xMax, yMin, yMax };
}

// ---------------------------------------------------------------------------
// Ray tracing
// ---------------------------------------------------------------------------

export interface InputRay {
  x: number;
  y: number;
  /** Direction; normalised internally, so any non-zero length is fine. */
  dx: number;
  dy: number;
  intensity?: number;
  /** Enables dispersion for surfaces that name a `medium*`. */
  wavelengthNm?: number;
}

export type RayEnd =
  /** Left the scene without hitting anything more. */
  | 'escaped'
  | 'absorbed'
  | 'max-bounces'
  | 'min-intensity'
  | 'max-points';

export interface RayPath {
  /** World polyline, `[[x, y], …]`, at least two points. */
  points: [number, number][];
  intensity: number;
  wavelengthNm: number;
  /** Interactions along this polyline, including the ones inherited from its parent. */
  interactions: number;
  /** How many times this path (or its ancestry) totally internally reflected. */
  tirCount: number;
  end: RayEnd;
  /** 0 for a path that came straight from an input ray. */
  branchDepth: number;
  /** Which input ray this path descends from. */
  sourceIndex: number;
  /**
   * Direction of the *original* input ray, radians.
   *
   * Carried through every branch because a branch's own first leg starts
   * mid-scene: the primary-rainbow path begins at the back of the droplet, so its
   * first leg says nothing about where the sunlight came from. Total deviation is
   * only meaningful against this.
   */
  sourceAngle: number;
}

export interface RayTraceOptions {
  /** Interactions per path before it is cut. Default 32. */
  maxBounces?: number;
  /** Paths below this intensity are not traced. Default 0.01. */
  minIntensity?: number;
  /**
   * Total polylines emitted across all input rays. Default 64.
   *
   * Rays still queued count against it, so a 60-ray fan under the default cap
   * will emit the fan and drop its branches rather than tracing ray 0 to
   * exhaustion and starving ray 59. Scenes with a wide fan want this in the
   * thousands; `diagnostics.branchesDropped` says when it bit.
   */
  maxPaths?: number;
  /** Points per polyline. Default 256. */
  maxPointsPerPath?: number;
  /** How far to run a ray that hits nothing. Default twice the scene diagonal. */
  escapeDistance?: number;
  polarization?: Polarization;
}

export interface OpticsDiagnostics {
  paths: number;
  interactions: number;
  tirEvents: number;
  /**
   * Branches discarded by `minIntensity`, `maxBounces` or `maxPaths`. Always
   * non-zero for a scene with partial reflection: the ray tree is infinite.
   */
  branchesDropped: number;
  maxInteractions: number;
  /**
   * True when a *structural* limit cut the trace short — `maxPaths`,
   * `maxBounces` or `maxPointsPerPath`. Falling below `minIntensity` does not
   * count: that is the caller's own floor doing its job, and counting it would
   * make the flag true for every branching scene and so useless as a badge.
   */
  truncated: boolean;
}

/** Resolve a side's index: a named medium (with dispersion) wins over a fixed number. */
function sideIndex(medium: string | undefined, fixed: number | undefined, wavelengthNm: number): number {
  if (medium !== undefined) return cauchyIndex(medium, wavelengthNm);
  return fixed ?? 1;
}

/**
 * `t` below this is treated as "we are standing on this surface".
 *
 * Absolute rather than relative because scenes are authored in metres at order
 * 1–10, and a relative epsilon would have to be relative to *something* — the
 * ray's travel so far is the wrong scale after a long escape leg. Segments do
 * not rely on this at all: a straight ray meets a straight line at most once, so
 * the tracer excludes the segment it just left by identity, which is exact.
 */
const T_EPS = 1e-9;

interface Hit {
  t: number;
  index: number;
  /** Unit normal, already flipped to face the incoming ray. */
  nx: number;
  ny: number;
  /** Index on the incoming side, and on the far side. */
  n1: number;
  n2: number;
}

function intersectSegment(
  s: SegmentSurface,
  px: number,
  py: number,
  dx: number,
  dy: number,
): number {
  const ex = s.x2 - s.x1;
  const ey = s.y2 - s.y1;
  const denom = dx * ey - dy * ex;
  if (denom === 0) return -1; // parallel
  const ax = s.x1 - px;
  const ay = s.y1 - py;
  const t = (ax * ey - ay * ex) / denom;
  if (t <= T_EPS) return -1;
  const u = (ax * dy - ay * dx) / denom;
  if (u < 0 || u > 1) return -1;
  return t;
}

function intersectCircle(
  s: CircleSurface,
  px: number,
  py: number,
  dx: number,
  dy: number,
): number {
  const mx = px - s.cx;
  const my = py - s.cy;
  const b = mx * dx + my * dy;
  const c0 = mx * mx + my * my - s.r * s.r;
  const disc = b * b - c0;
  if (disc < 0) return -1;
  const sq = Math.sqrt(disc);
  const t0 = -b - sq;
  if (t0 > T_EPS) return t0;
  const t1 = -b + sq;
  return t1 > T_EPS ? t1 : -1;
}

interface Pending {
  x: number;
  y: number;
  dx: number;
  dy: number;
  intensity: number;
  wavelengthNm: number;
  interactions: number;
  tirCount: number;
  branchDepth: number;
  sourceIndex: number;
  sourceAngle: number;
  /** Segment index the ray is standing on, or -1. */
  from: number;
}

/**
 * Branching 2D ray tracer over a list of surfaces.
 *
 * Reused across frames so the pending-ray stack and the diagnostics object are
 * allocated once. `trace` is pure with respect to the scene and the input rays —
 * it reads both and writes neither — so a caller can re-trace the same scene at
 * a dozen wavelengths without cloning it.
 *
 * At a refracting interface the intensity splits by Fresnel. The tracer
 * *continues* along whichever branch is stronger and *queues* the weaker one as a
 * new polyline starting at the hit point. Following the stronger branch keeps the
 * main ray as one long polyline (which is what a renderer wants to stroke) while
 * still surfacing the faint branch that carries a rainbow or a ghost reflection.
 */
export class OpticsRayTracer {
  readonly diagnostics: OpticsDiagnostics = {
    paths: 0,
    interactions: 0,
    tirEvents: 0,
    branchesDropped: 0,
    maxInteractions: 0,
    truncated: false,
  };

  private stack: Pending[] = [];

  trace(
    scene: readonly OpticalSurface[],
    rays: readonly InputRay[],
    options: RayTraceOptions = {},
  ): RayPath[] {
    const maxBounces = options.maxBounces ?? 32;
    const minIntensity = options.minIntensity ?? 0.01;
    const maxPaths = options.maxPaths ?? 64;
    const maxPointsPerPath = options.maxPointsPerPath ?? 256;
    const polarization = options.polarization ?? 'unpolarized';
    let escapeDistance = options.escapeDistance;
    if (escapeDistance === undefined) {
      const b = sceneBounds(scene);
      const diag = Math.hypot(b.xMax - b.xMin, b.yMax - b.yMin);
      escapeDistance = diag > 0 ? 2 * diag : 1;
    }

    const d = this.diagnostics;
    d.paths = 0;
    d.interactions = 0;
    d.tirEvents = 0;
    d.branchesDropped = 0;
    d.maxInteractions = 0;
    d.truncated = false;

    const stack = this.stack;
    stack.length = 0;
    // Reverse-push so the emitted paths follow the caller's ray order.
    for (let i = rays.length - 1; i >= 0; i--) {
      const r = rays[i];
      const L = Math.hypot(r.dx, r.dy);
      if (!Number.isFinite(L) || L === 0) {
        throw new Error(`OpticsRayTracer: ray ${i} has a zero or non-finite direction (${r.dx}, ${r.dy})`);
      }
      if (!Number.isFinite(r.x) || !Number.isFinite(r.y)) {
        throw new Error(`OpticsRayTracer: ray ${i} has a non-finite origin (${r.x}, ${r.y})`);
      }
      stack.push({
        x: r.x,
        y: r.y,
        dx: r.dx / L,
        dy: r.dy / L,
        intensity: r.intensity ?? 1,
        wavelengthNm: r.wavelengthNm ?? LINE_D,
        interactions: 0,
        tirCount: 0,
        branchDepth: 0,
        sourceIndex: i,
        sourceAngle: Math.atan2(r.dy, r.dx),
        from: -1,
      });
    }

    const out: RayPath[] = [];
    while (stack.length > 0) {
      if (out.length >= maxPaths) {
        d.branchesDropped += stack.length;
        d.truncated = true;
        break;
      }
      const path = this.walk(
        stack.pop()!,
        scene,
        stack,
        { maxBounces, minIntensity, maxPaths, maxPointsPerPath, escapeDistance, polarization },
        out.length,
      );
      out.push(path);
      d.paths++;
      d.maxInteractions = Math.max(d.maxInteractions, path.interactions);
      if (path.end === 'max-bounces' || path.end === 'max-points') d.truncated = true;
    }
    return out;
  }

  /** Nearest hit ahead of `(px, py)` along `(dx, dy)`, or `null`. */
  private nearest(
    scene: readonly OpticalSurface[],
    px: number,
    py: number,
    dx: number,
    dy: number,
    from: number,
    wavelengthNm: number,
  ): Hit | null {
    let best: Hit | null = null;
    for (let i = 0; i < scene.length; i++) {
      const s = scene[i];
      let t: number;
      if (s.kind === 'segment') {
        if (i === from) continue; // a straight ray meets a straight line once
        t = intersectSegment(s, px, py, dx, dy);
      } else {
        t = intersectCircle(s, px, py, dx, dy);
      }
      if (t < 0 || (best !== null && t >= best.t)) continue;

      let nx: number;
      let ny: number;
      if (s.kind === 'segment') {
        const n = segmentNormal(s);
        nx = n.x;
        ny = n.y;
      } else {
        nx = (px + t * dx - s.cx) / s.r;
        ny = (py + t * dy - s.cy) / s.r;
      }
      const nOut = sideIndex(s.mediumOutside, s.nOutside, wavelengthNm);
      const nIn = sideIndex(s.mediumInside, s.nInside, wavelengthNm);
      // Flip the normal to face the incoming ray, and swap the indices with it.
      const facing = dx * nx + dy * ny < 0;
      best = {
        t,
        index: i,
        nx: facing ? nx : -nx,
        ny: facing ? ny : -ny,
        n1: facing ? nOut : nIn,
        n2: facing ? nIn : nOut,
      };
    }
    return best;
  }

  private walk(
    ray: Pending,
    scene: readonly OpticalSurface[],
    stack: Pending[],
    o: Required<RayTraceOptions>,
    emitted: number,
  ): RayPath {
    const d = this.diagnostics;
    const points: [number, number][] = [[ray.x, ray.y]];
    let { x, y, dx, dy, intensity, interactions, tirCount, from } = ray;
    let end: RayEnd = 'escaped';

    for (;;) {
      if (interactions >= o.maxBounces) {
        points.push([x + o.escapeDistance * dx, y + o.escapeDistance * dy]);
        end = 'max-bounces';
        break;
      }
      if (points.length >= o.maxPointsPerPath) {
        end = 'max-points';
        break;
      }
      const hit = this.nearest(scene, x, y, dx, dy, from, ray.wavelengthNm);
      if (hit === null) {
        points.push([x + o.escapeDistance * dx, y + o.escapeDistance * dy]);
        end = 'escaped';
        break;
      }

      x += hit.t * dx;
      y += hit.t * dy;
      points.push([x, y]);
      interactions++;
      d.interactions++;
      const surface = scene[hit.index];
      from = surface.kind === 'segment' ? hit.index : -1;

      if (surface.interaction === 'absorb') {
        end = 'absorbed';
        break;
      }

      if (surface.interaction === 'mirror') {
        const r = reflectDirection({ x: dx, y: dy }, { x: hit.nx, y: hit.ny });
        dx = r.x;
        dy = r.y;
        intensity *= surface.reflectivity ?? 1;
        if (intensity < o.minIntensity) {
          end = 'min-intensity';
          break;
        }
        continue;
      }

      // Refracting interface: split by Fresnel.
      const cosI = -(dx * hit.nx + dy * hit.ny);
      const theta1 = Math.acos(Math.min(1, Math.max(-1, cosI)));
      const f = fresnel(hit.n1, hit.n2, theta1);
      const refl = reflectDirection({ x: dx, y: dy }, { x: hit.nx, y: hit.ny });

      if (f.totalInternalReflection) {
        tirCount++;
        d.tirEvents++;
        dx = refl.x;
        dy = refl.y;
        continue;
      }

      const trans = refractDirection({ x: dx, y: dy }, { x: hit.nx, y: hit.ny }, hit.n1, hit.n2);
      if (trans === null) {
        // `fresnel` and `refractDirection` disagree only at the exact critical
        // angle, where `sin²T` rounds to just above 1. Treat it as TIR.
        tirCount++;
        d.tirEvents++;
        dx = refl.x;
        dy = refl.y;
        continue;
      }

      const R = fresnelReflectance(f, o.polarization);
      const iR = intensity * R;
      const iT = intensity * (1 - R);
      const takeTransmitted = iT >= iR;
      const weakIntensity = takeTransmitted ? iR : iT;

      const room = emitted + 1 + stack.length < o.maxPaths;
      if (weakIntensity >= o.minIntensity && interactions < o.maxBounces && room) {
        const w = takeTransmitted ? refl : trans;
        stack.push({
          x,
          y,
          dx: w.x,
          dy: w.y,
          intensity: weakIntensity,
          wavelengthNm: ray.wavelengthNm,
          interactions,
          tirCount,
          branchDepth: ray.branchDepth + 1,
          sourceIndex: ray.sourceIndex,
          sourceAngle: ray.sourceAngle,
          // The reflected child leaves the same segment; the transmitted child
          // crosses it. Either way it must not re-hit the line it starts on.
          from,
        });
      } else if (weakIntensity > 0) {
        d.branchesDropped++;
        // Only a structural cap counts as truncation. A branch fainter than the
        // caller's own `minIntensity` is one they declared they do not want, and
        // the Fresnel tree is infinite — if that set `truncated` the flag would
        // read true for every branching scene ever traced and so mean nothing.
        if (weakIntensity >= o.minIntensity) d.truncated = true;
      }

      const strong = takeTransmitted ? trans : refl;
      dx = strong.x;
      dy = strong.y;
      intensity = takeTransmitted ? iT : iR;
      if (intensity < o.minIntensity) {
        end = 'min-intensity';
        break;
      }
    }

    return {
      points,
      intensity,
      wavelengthNm: ray.wavelengthNm,
      interactions,
      tirCount,
      end,
      branchDepth: ray.branchDepth,
      sourceIndex: ray.sourceIndex,
      sourceAngle: ray.sourceAngle,
    };
  }
}

/** One-shot trace. Allocates a tracer; use the class on the per-frame path. */
export function traceRays(
  scene: readonly OpticalSurface[],
  rays: readonly InputRay[],
  options?: RayTraceOptions,
): RayPath[] {
  return new OpticsRayTracer().trace(scene, rays, options);
}

/**
 * A fan of rays from one point, spanning `spread` radians about `direction`.
 *
 * `count = 1` emits the central ray rather than dividing by zero, which is the
 * case a "single ray" scene actually wants.
 */
export function rayFan(
  x: number,
  y: number,
  direction: number,
  spread: number,
  count: number,
  wavelengthNm?: number,
): InputRay[] {
  if (!Number.isInteger(count) || count < 1) throw new Error(`rayFan: need at least one ray, got ${count}`);
  const out: InputRay[] = [];
  for (let i = 0; i < count; i++) {
    const th = count === 1 ? direction : direction - spread / 2 + (spread * i) / (count - 1);
    out.push({
      x,
      y,
      dx: Math.cos(th),
      dy: Math.sin(th),
      intensity: 1,
      ...(wavelengthNm === undefined ? {} : { wavelengthNm }),
    });
  }
  return out;
}

/**
 * Parallel rays across a line of length `width` centred on `(x, y)`, travelling
 * along `direction` — a collimated beam, which is what a lens or a droplet
 * wants rather than a fan.
 */
export function rayBeam(
  x: number,
  y: number,
  direction: number,
  width: number,
  count: number,
  wavelengthNm?: number,
): InputRay[] {
  if (!Number.isInteger(count) || count < 1) throw new Error(`rayBeam: need at least one ray, got ${count}`);
  const dx = Math.cos(direction);
  const dy = Math.sin(direction);
  // Offset across the beam: the direction turned a quarter turn.
  const px = -dy;
  const py = dx;
  const out: InputRay[] = [];
  for (let i = 0; i < count; i++) {
    const s = count === 1 ? 0 : -width / 2 + (width * i) / (count - 1);
    out.push({
      x: x + s * px,
      y: y + s * py,
      dx,
      dy,
      intensity: 1,
      ...(wavelengthNm === undefined ? {} : { wavelengthNm }),
    });
  }
  return out;
}

/** Total path length of a polyline — the geometric part of an optical path length. */
export function pathLength(points: readonly [number, number][]): number {
  let L = 0;
  for (let i = 1; i < points.length; i++) {
    L += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return L;
}

/**
 * Direction of a path's final leg, radians. `NaN` for a degenerate one-point
 * path, which only happens when `maxPointsPerPath` is 1.
 */
export function pathExitAngle(path: RayPath): number {
  const p = path.points;
  if (p.length < 2) return NaN;
  const a = p[p.length - 2];
  const b = p[p.length - 1];
  return Math.atan2(b[1] - a[1], b[0] - a[0]);
}

/**
 * Total deviation between a path's *original* incident direction and its exit
 * direction, folded into `[0, π]`.
 *
 * Against `sourceAngle`, not the path's own first leg — the primary-rainbow path
 * starts inside the droplet, so measuring from its first leg would report the
 * deviation of the last two refractions and miss the first one entirely.
 * Unsigned because a deviation is quoted as 42°, never as −318°, and the sign
 * depends only on which way the scene happens to be mirrored.
 */
export function pathDeviation(path: RayPath): number {
  if (path.points.length < 2) return 0;
  let d = Math.abs(pathExitAngle(path) - path.sourceAngle) % (2 * Math.PI);
  if (d > Math.PI) d = 2 * Math.PI - d;
  return d;
}

/**
 * Lateral displacement of a ray by a parallel-sided slab of thickness `t`:
 * `t·sin(θ₁ − θ₂)/cos(θ₂)`.
 *
 * The exit ray is parallel to the entry ray — the slab shifts it and does not
 * turn it — which makes this the sharpest available check on a tracer's two
 * refractions being exact inverses. `null` under TIR at the first face.
 */
export function slabDisplacement(n1: number, n2: number, thickness: number, theta1: number): number | null {
  const t2 = snellAngle(n1, n2, theta1);
  if (t2 === null) return null;
  return (thickness * Math.sin(theta1 - t2)) / Math.cos(t2);
}
