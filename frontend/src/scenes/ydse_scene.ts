/**
 * Numora — YDSE Quantum Particle Scene
 *
 * A stunning, physics-accurate simulation of Young's Double Slit Experiment.
 * Inspired by quantum mechanics: photons/electrons fire one at a time, pass
 * through the double slit, and land on the screen probabilistically. Over time,
 * the individual particle hits build up the classic interference pattern.
 *
 * Physics:
 *   I(y) = I₀ cos²(πdy / λD)   — probability distribution for particle landing
 *   Fringe spacing: Δy = λD/d
 *
 * Visual features:
 *   - Particles fire from a source on the left
 *   - They travel through one of the two slits
 *   - They land on the detection screen following the probability distribution
 *   - Each hit accumulates as a glowing dot
 *   - Over time, the interference pattern emerges from individual hits
 *   - An intensity profile graph shows I(y) alongside the screen
 *   - Animated circular wavefronts from each slit
 *   - The particle color matches the selected wavelength
 */

import type { FrameDescription, Shape, SceneModule } from '../types/conceptSpec';

// ─── Layout Constants (world-space) ─────────────────────────────────────────

const WORLD_W = 120;
const WORLD_H = 70;
const BOUNDS: [number, number, number, number] = [-5, -WORLD_H / 2, WORLD_W - 5, WORLD_H / 2];

const SOURCE_X = 5;
const BARRIER_X = 35;
const SCREEN_X = 90;
const SCREEN_HEIGHT = 55;

// ─── Persistent State (survives across frames) ──────────────────────────────
// We store accumulated particle hits on the screen. When parameters change,
// we clear the accumulator and start fresh.

interface ParticleHit {
  y: number;        // world y position on screen
  brightness: number; // 0–1, for rendering
}

interface FlyingParticle {
  x: number;
  y: number;
  targetY: number;   // final y on screen
  slitChoice: 1 | 2; // which slit it passes through
  speed: number;
  phase: 'to_slit' | 'to_screen' | 'landed';
}

let particleHits: ParticleHit[] = [];
let flyingParticles: FlyingParticle[] = [];
let lastParamHash = '';
let lastEmitTime = 0;
let totalPhotonCount = 0;

// ─── Color Helpers ──────────────────────────────────────────────────────────

function wavelengthToRGB(wavelength: number): [number, number, number] {
  let r = 0, g = 0, b = 0;

  if (wavelength >= 380 && wavelength < 440) {
    r = -(wavelength - 440) / (440 - 380); b = 1;
  } else if (wavelength >= 440 && wavelength < 490) {
    g = (wavelength - 440) / (490 - 440); b = 1;
  } else if (wavelength >= 490 && wavelength < 510) {
    g = 1; b = -(wavelength - 510) / (510 - 490);
  } else if (wavelength >= 510 && wavelength < 580) {
    r = (wavelength - 510) / (580 - 510); g = 1;
  } else if (wavelength >= 580 && wavelength < 645) {
    r = 1; g = -(wavelength - 645) / (645 - 580);
  } else if (wavelength >= 645 && wavelength <= 750) {
    r = 1;
  }

  let factor = 1.0;
  if (wavelength >= 380 && wavelength < 420) {
    factor = 0.3 + 0.7 * (wavelength - 380) / (420 - 380);
  } else if (wavelength >= 700 && wavelength <= 750) {
    factor = 0.3 + 0.7 * (750 - wavelength) / (750 - 700);
  }

  return [r * factor, g * factor, b * factor];
}

function rgbToString(rgb: [number, number, number], alpha: number = 1): string {
  return `rgba(${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)},${alpha})`;
}

// ─── Physics ────────────────────────────────────────────────────────────────

/**
 * Intensity at position y (probability density for particle landing).
 * I(y) = cos²(π d y / (λ D))
 */
function intensity(y: number, lambda: number, d: number, D: number): number {
  const phase = (Math.PI * d * y) / (lambda * D);
  return Math.cos(phase) ** 2;
}

/**
 * Sample a y-position on the screen using rejection sampling
 * from the interference pattern probability distribution.
 */
function sampleScreenPosition(lambda: number, d: number, D: number, halfHeight: number): number {
  // Rejection sampling: propose uniform y, accept with probability I(y)
  for (let attempt = 0; attempt < 200; attempt++) {
    const y = (Math.random() * 2 - 1) * halfHeight;
    const prob = intensity(y, lambda, d, D);
    if (Math.random() < prob) {
      return y;
    }
  }
  // Fallback: return center
  return 0;
}

function getParamHash(params: Record<string, number | string>): string {
  return `${params.wavelength}_${params.slit_separation}_${params.screen_distance}`;
}

// ─── Scene Module ───────────────────────────────────────────────────────────

export const ydseScene: SceneModule = {
  computeFrame(params: Record<string, number | string>, t: number): FrameDescription {
    const wavelength_nm = params.wavelength as number;
    const slit_sep_mm = params.slit_separation as number;
    const screen_dist_m = params.screen_distance as number;

    // Convert to SI
    const lambda = wavelength_nm * 1e-9;
    const d = slit_sep_mm * 1e-3;
    const D = screen_dist_m;

    // Check if parameters changed → reset accumulator
    const hash = getParamHash(params);
    if (hash !== lastParamHash) {
      particleHits = [];
      flyingParticles = [];
      lastParamHash = hash;
      lastEmitTime = t;
      totalPhotonCount = 0;
    }

    // Visual slit separation (scaled for visibility)
    const slitVisualSep = Math.max(3, Math.min(20, slit_sep_mm * 12));
    const slitY1 = slitVisualSep / 2;
    const slitY2 = -slitVisualSep / 2;

    const lightColor = wavelengthToRGB(wavelength_nm);
    const lightColorStr = rgbToString(lightColor);
    const lightColorGlow = rgbToString(lightColor, 0.6);

    // Physical screen extent
    const fringeSpacing = (lambda * D) / d;
    const numFringesVisible = 12;
    const physicalHalfHeight = fringeSpacing * numFringesVisible;

    const shapes: Shape[] = [];

    // ── Emit new particles ──────────────────────────────────────────────
    const emitRate = 8; // particles per "tick"
    const dt = t - lastEmitTime;
    if (dt > 0.03) {
      lastEmitTime = t;
      for (let i = 0; i < emitRate; i++) {
        const targetY_physical = sampleScreenPosition(lambda, d, D, physicalHalfHeight);
        // Map physical y to visual y on screen
        const targetY_visual = (targetY_physical / physicalHalfHeight) * (SCREEN_HEIGHT / 2);
        // Choose which slit it goes through (probabilistic)
        const slitChoice: 1 | 2 = Math.random() < 0.5 ? 1 : 2;

        flyingParticles.push({
          x: SOURCE_X,
          y: 0,
          targetY: targetY_visual,
          slitChoice,
          speed: 1.8 + Math.random() * 0.4,
          phase: 'to_slit',
        });
      }
    }

    // ── Update flying particles ─────────────────────────────────────────
    const slitY = (p: FlyingParticle) => p.slitChoice === 1 ? slitY1 : slitY2;
    const stillFlying: FlyingParticle[] = [];

    for (const p of flyingParticles) {
      if (p.phase === 'to_slit') {
        // Move toward the chosen slit
        const dx = BARRIER_X - p.x;
        const dy = slitY(p) - p.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < p.speed * 2) {
          p.phase = 'to_screen';
          p.x = BARRIER_X + 1;
          p.y = slitY(p);
        } else {
          const norm = p.speed * 2 / dist;
          p.x += dx * norm;
          p.y += dy * norm;
        }
        stillFlying.push(p);
      } else if (p.phase === 'to_screen') {
        // Move toward screen target
        const dx = SCREEN_X - p.x;
        const dy = p.targetY - p.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < p.speed * 2) {
          // Landed!
          p.phase = 'landed';
          particleHits.push({
            y: p.targetY,
            brightness: 0.8 + Math.random() * 0.2,
          });
          totalPhotonCount++;
        } else {
          const norm = p.speed * 2 / dist;
          p.x += dx * norm;
          p.y += dy * norm;
          stillFlying.push(p);
        }
      }
    }
    flyingParticles = stillFlying;

    // ── Background ─────────────────────────────────────────────────────

    // ── Light Source (pulsing glow) ─────────────────────────────────────
    const pulse = 0.7 + 0.3 * Math.sin(t * 4);
    shapes.push({
      kind: 'circle',
      center: [SOURCE_X, 0],
      r: 3,
      style: { fill: rgbToString(lightColor, 0.15 * pulse), stroke: 'transparent' },
    });
    shapes.push({
      kind: 'circle',
      center: [SOURCE_X, 0],
      r: 1.8,
      style: { fill: rgbToString(lightColor, 0.3 * pulse), stroke: 'transparent' },
    });
    shapes.push({
      kind: 'circle',
      center: [SOURCE_X, 0],
      r: 0.8,
      style: { fill: lightColorStr, stroke: rgbToString(lightColor, 0.5), lineWidth: 2 },
    });
    shapes.push({
      kind: 'text',
      at: [SOURCE_X, -6],
      text: `λ = ${wavelength_nm} nm`,
      style: {
        fill: lightColorStr,
        font: '11px "JetBrains Mono", monospace',
        textAlign: 'center',
      },
    });

    // ── Barrier with two slits ──────────────────────────────────────────
    const slitGap = 1.8;
    const barrierColor = 'rgba(60, 70, 90, 0.85)';
    const barrierEdge = 'rgba(100, 116, 139, 0.4)';

    // Top barrier
    shapes.push({
      kind: 'rect',
      origin: [BARRIER_X - 1.2, slitY1 + slitGap],
      size: [2.4, WORLD_H / 2 - slitY1 - slitGap + 5],
      style: { fill: barrierColor, stroke: barrierEdge, lineWidth: 1 },
    });
    // Middle barrier
    if (slitVisualSep > slitGap * 2 + 1) {
      shapes.push({
        kind: 'rect',
        origin: [BARRIER_X - 1.2, slitY2 + slitGap],
        size: [2.4, slitY1 - slitGap - (slitY2 + slitGap)],
        style: { fill: barrierColor, stroke: barrierEdge, lineWidth: 1 },
      });
    }
    // Bottom barrier
    shapes.push({
      kind: 'rect',
      origin: [BARRIER_X - 1.2, -WORLD_H / 2 - 5],
      size: [2.4, WORLD_H / 2 - (-slitY2) - slitGap + 5],
      style: { fill: barrierColor, stroke: barrierEdge, lineWidth: 1 },
    });

    // Slit openings (glowing gaps)
    shapes.push({
      kind: 'rect',
      origin: [BARRIER_X - 1.2, slitY1 - slitGap],
      size: [2.4, slitGap * 2],
      style: { fill: rgbToString(lightColor, 0.15), stroke: 'transparent' },
    });
    shapes.push({
      kind: 'rect',
      origin: [BARRIER_X - 1.2, slitY2 - slitGap],
      size: [2.4, slitGap * 2],
      style: { fill: rgbToString(lightColor, 0.15), stroke: 'transparent' },
    });

    // ── Animated wavefronts from each slit ──────────────────────────────
    const numWavefronts = 6;
    const waveSpeed = 15;
    const maxR = (SCREEN_X - BARRIER_X) * 0.7;

    for (let i = 0; i < numWavefronts; i++) {
      const phase = ((t * waveSpeed + i * (maxR / numWavefronts)) % maxR);
      const r = phase;
      const alpha = 0.12 * (1 - r / maxR);
      if (alpha <= 0.01) continue;

      // From slit 1
      shapes.push({
        kind: 'arc',
        center: [BARRIER_X, slitY1],
        r,
        startAngle: -Math.PI / 2.5,
        endAngle: Math.PI / 2.5,
        style: { stroke: rgbToString(lightColor, alpha), lineWidth: 1 },
      });
      // From slit 2
      shapes.push({
        kind: 'arc',
        center: [BARRIER_X, slitY2],
        r,
        startAngle: -Math.PI / 2.5,
        endAngle: Math.PI / 2.5,
        style: { stroke: rgbToString(lightColor, alpha), lineWidth: 1 },
      });
    }

    // ── Detection Screen (dark background) ──────────────────────────────
    shapes.push({
      kind: 'rect',
      origin: [SCREEN_X - 0.5, -SCREEN_HEIGHT / 2],
      size: [9, SCREEN_HEIGHT],
      style: { fill: 'rgba(8, 12, 21, 0.95)', stroke: 'rgba(100, 116, 139, 0.25)', lineWidth: 1 },
    });

    // ── Accumulated Particle Hits on Screen ─────────────────────────────
    // Each hit is a tiny glowing dot — the interference pattern emerges
    const maxHitsToShow = 8000;
    const hitsToRender = particleHits.slice(-maxHitsToShow);

    for (const hit of hitsToRender) {
      // Slight random x scatter for visual depth
      const dotX = SCREEN_X + 1 + Math.random() * 6.5;
      shapes.push({
        kind: 'circle',
        center: [dotX, hit.y],
        r: 0.25,
        style: {
          fill: rgbToString(lightColor, hit.brightness * 0.85),
          stroke: 'transparent',
        },
      });
    }

    // ── Draw flying particles ───────────────────────────────────────────
    for (const p of flyingParticles) {
      shapes.push({
        kind: 'circle',
        center: [p.x, p.y],
        r: 0.5,
        style: {
          fill: lightColorGlow,
          stroke: 'transparent',
        },
      });
      // Glow trail
      shapes.push({
        kind: 'circle',
        center: [p.x, p.y],
        r: 1.2,
        style: {
          fill: rgbToString(lightColor, 0.12),
          stroke: 'transparent',
        },
      });
    }

    // ── Intensity Profile (side graph) ──────────────────────────────────
    const profileX = SCREEN_X + 11;
    const profileW = 14;
    const screenYRange = SCREEN_HEIGHT / 2;
    const profilePoints: [number, number][] = [];

    // Axis line
    shapes.push({
      kind: 'line',
      from: [profileX, -screenYRange],
      to: [profileX, screenYRange],
      style: { stroke: 'rgba(255,255,255,0.12)', lineWidth: 0.8 },
    });

    for (let i = 0; i <= 150; i++) {
      const frac = i / 150;
      const y_screen = -screenYRange + frac * 2 * screenYRange;
      const y_physical = (y_screen / screenYRange) * physicalHalfHeight;
      const I = intensity(y_physical, lambda, d, D);
      profilePoints.push([profileX + I * profileW, y_screen]);
    }

    // Filled area under curve
    const fillPoints: [number, number][] = [
      [profileX, -screenYRange],
      ...profilePoints,
      [profileX, screenYRange],
    ];
    shapes.push({
      kind: 'path',
      points: fillPoints,
      closed: true,
      style: {
        fill: rgbToString(lightColor, 0.08),
        stroke: 'transparent',
      },
    });

    // Intensity curve
    shapes.push({
      kind: 'path',
      points: profilePoints,
      style: { stroke: rgbToString(lightColor, 0.7), lineWidth: 1.5 },
    });

    // Label
    shapes.push({
      kind: 'text',
      at: [profileX + profileW / 2, screenYRange + 4],
      text: 'I(y)',
      style: { fill: 'rgba(255,255,255,0.4)', textAlign: 'center', font: '11px "Inter", sans-serif' },
    });

    // ── Annotations ─────────────────────────────────────────────────────
    // Slit separation marker
    const dLabelX = BARRIER_X + 5;
    shapes.push({
      kind: 'line',
      from: [dLabelX, slitY1],
      to: [dLabelX, slitY2],
      style: { stroke: 'rgba(251, 191, 36, 0.6)', lineWidth: 1 },
    });
    shapes.push({
      kind: 'text',
      at: [dLabelX + 2, (slitY1 + slitY2) / 2],
      text: `d = ${slit_sep_mm} mm`,
      style: { fill: 'rgba(251, 191, 36, 0.8)', font: 'italic 11px "Inter", sans-serif' },
    });

    // Fringe spacing display
    const fringeSpacingMm = (wavelength_nm * screen_dist_m * 1e-3) / slit_sep_mm;
    shapes.push({
      kind: 'text',
      at: [(BARRIER_X + SCREEN_X) / 2, WORLD_H / 2 - 4],
      text: `Δy = ${fringeSpacingMm.toFixed(2)} mm`,
      style: {
        fill: 'rgba(52, 211, 153, 0.9)',
        font: '13px "JetBrains Mono", monospace',
        textAlign: 'center',
      },
    });

    // Screen distance
    shapes.push({
      kind: 'text',
      at: [(BARRIER_X + SCREEN_X) / 2, -WORLD_H / 2 + 4],
      text: `D = ${screen_dist_m} m`,
      style: {
        fill: 'rgba(255,255,255,0.35)',
        font: '11px "Inter", sans-serif',
        textAlign: 'center',
      },
    });

    // Photon counter
    shapes.push({
      kind: 'text',
      at: [SCREEN_X + 4, -SCREEN_HEIGHT / 2 - 3],
      text: `Photons: ${totalPhotonCount}`,
      style: {
        fill: 'rgba(255,255,255,0.5)',
        font: '11px "JetBrains Mono", monospace',
        textAlign: 'center',
      },
    });

    // Labels
    shapes.push({
      kind: 'text',
      at: [SOURCE_X, WORLD_H / 2 - 3],
      text: 'Source',
      style: { fill: 'rgba(255,255,255,0.3)', textAlign: 'center', font: '10px "Inter", sans-serif' },
    });
    shapes.push({
      kind: 'text',
      at: [BARRIER_X, WORLD_H / 2 - 3],
      text: 'Slits',
      style: { fill: 'rgba(255,255,255,0.3)', textAlign: 'center', font: '10px "Inter", sans-serif' },
    });
    shapes.push({
      kind: 'text',
      at: [SCREEN_X + 4, SCREEN_HEIGHT / 2 + 4],
      text: 'Detector',
      style: { fill: 'rgba(255,255,255,0.3)', textAlign: 'center', font: '10px "Inter", sans-serif' },
    });

    return {
      bounds: BOUNDS,
      background: '#060a12',
      shapes,
    };
  },
};

/**
 * Compute derived quantities for the YDSE concept.
 */
export function computeYDSEDerived(params: Record<string, number | string>): Record<string, number> {
  const wavelength_nm = params.wavelength as number;
  const slit_sep_mm = params.slit_separation as number;
  const screen_dist_m = params.screen_distance as number;

  const fringe_spacing = (wavelength_nm * screen_dist_m * 1e-3) / slit_sep_mm;

  return { fringe_spacing };
}
