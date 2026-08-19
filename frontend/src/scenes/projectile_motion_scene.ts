/**
 * Numora — Projectile Motion Scene Module
 *
 * Computes a FrameDescription for Projectile Motion.
 * Uses RK4 integration for the trajectory (which handles drag accurately)
 * and caches the trajectory based on parameters for O(1) frame computation.
 */

import type { FrameDescription, Shape, SceneModule } from '../types/conceptSpec';
import { integrateTrajectory } from '../engine/solvers/particle/integrators/rk4';

const WORLD_W = 100;
const WORLD_H = 60;
const BOUNDS: [number, number, number, number] = [-10, -10, WORLD_W - 10, WORLD_H - 10];
const GROUND_Y = 0;

// ─── Trajectory Cache ────────────────────────────────────────────────────────

interface TrajectoryCache {
  paramHash: string;
  points: { t: number; state: number[] }[];
}

let trajectoryCache: TrajectoryCache = {
  paramHash: '',
  points: [],
};

function getParamHash(params: Record<string, number | string>): string {
  return `${params.initial_velocity}_${params.launch_angle}_${params.gravity}_${params.drag_coefficient}_${params.mass}`;
}

/**
 * Computes or retrieves the full trajectory.
 */
function getTrajectory(params: Record<string, number | string>): { t: number; state: number[] }[] {
  const hash = getParamHash(params);
  if (trajectoryCache.paramHash === hash) {
    return trajectoryCache.points;
  }

  const v0 = params.initial_velocity as number;
  const theta_deg = params.launch_angle as number;
  const g = params.gravity as number;
  const b = params.drag_coefficient as number;
  const m = params.mass as number;

  const theta = (theta_deg * Math.PI) / 180;
  const v0x = v0 * Math.cos(theta);
  const v0y = v0 * Math.sin(theta);

  // state = [x, y, vx, vy]
  const initialState = [0, GROUND_Y, v0x, v0y];
  const dt = 0.02;

  const computeDerivatives = (_t: number, state: number[]) => {
    const vx = state[2];
    const vy = state[3];
    // m*ax = -b*vx  => ax = -(b/m)*vx
    // m*ay = -m*g - b*vy => ay = -g - (b/m)*vy
    const ax = -(b / m) * vx;
    const ay = -g - (b / m) * vy;
    return [vx, vy, ax, ay]; // [dx/dt, dy/dt, dvx/dt, dvy/dt]
  };

  const stopCondition = (_t: number, state: number[]) => {
    // Stop when it hits the ground (and is actually falling, not just at start)
    return state[1] < GROUND_Y && state[3] < 0;
  };

  const points = integrateTrajectory(initialState, dt, computeDerivatives, stopCondition, 5000);
  
  // Ensure the last point is exactly on the ground
  if (points.length > 1) {
    const last = points[points.length - 1];
    const prev = points[points.length - 2];
    if (last.state[1] < GROUND_Y) {
      // Linear interpolation to find exact ground intersection
      const fraction = (GROUND_Y - prev.state[1]) / (last.state[1] - prev.state[1]);
      last.t = prev.t + fraction * dt;
      last.state[0] = prev.state[0] + fraction * (last.state[0] - prev.state[0]);
      last.state[1] = GROUND_Y;
      last.state[2] = prev.state[2] + fraction * (last.state[2] - prev.state[2]);
      last.state[3] = prev.state[3] + fraction * (last.state[3] - prev.state[3]);
    }
  }

  trajectoryCache = { paramHash: hash, points };
  return points;
}

// ─── Scene Module ───────────────────────────────────────────────────────────

export const projectileMotionScene: SceneModule = {
  computeFrame(params: Record<string, number | string>, t: number): FrameDescription {
    const trajectory = getTrajectory(params);
    const shapes: Shape[] = [];

    // ── Ground ──────────────────────────────────────────────────────────
    shapes.push({
      kind: 'line',
      from: [BOUNDS[0], GROUND_Y],
      to: [BOUNDS[2], GROUND_Y],
      style: { stroke: '#4ade80', lineWidth: 2 },
    });
    
    // Grid lines for scale
    for (let x = 0; x <= BOUNDS[2]; x += 10) {
      shapes.push({
        kind: 'line',
        from: [x, GROUND_Y - 1],
        to: [x, GROUND_Y + 1],
        style: { stroke: '#4ade80', lineWidth: 1 },
      });
      if (x > 0) {
        shapes.push({
          kind: 'text',
          at: [x, GROUND_Y - 3],
          text: `${x}m`,
          style: { fill: 'rgba(74, 222, 128, 0.7)', font: '10px "Inter", sans-serif', textAlign: 'center' },
        });
      }
    }

    // ── Full Trajectory Curve ───────────────────────────────────────────
    const pathPoints: [number, number][] = trajectory.map(pt => [pt.state[0], pt.state[1]]);
    shapes.push({
      kind: 'path',
      points: pathPoints,
      style: { stroke: 'rgba(96, 165, 250, 0.4)', lineWidth: 2, lineDash: [5, 5] },
    });

    // ── Projectile at time t ────────────────────────────────────────────
    let posAtT: [number, number] = [0, 0];
    let velAtT: [number, number] = [0, 0];
    
    // Find state at time t
    if (trajectory.length > 0) {
      const finalT = trajectory[trajectory.length - 1].t;
      if (t >= finalT) {
        // Rest on ground
        const finalState = trajectory[trajectory.length - 1].state;
        posAtT = [finalState[0], finalState[1]];
        velAtT = [finalState[2], finalState[3]];
      } else if (t <= 0) {
        const startState = trajectory[0].state;
        posAtT = [startState[0], startState[1]];
        velAtT = [startState[2], startState[3]];
      } else {
        // Find interval and interpolate
        let idx = 0;
        while (idx < trajectory.length - 1 && trajectory[idx + 1].t < t) {
          idx++;
        }
        const p1 = trajectory[idx];
        const p2 = trajectory[idx + 1];
        const frac = (t - p1.t) / (p2.t - p1.t);
        
        posAtT = [
          p1.state[0] + frac * (p2.state[0] - p1.state[0]),
          p1.state[1] + frac * (p2.state[1] - p1.state[1])
        ];
        velAtT = [
          p1.state[2] + frac * (p2.state[2] - p1.state[2]),
          p1.state[3] + frac * (p2.state[3] - p1.state[3])
        ];
      }
    }

    shapes.push({
      kind: 'circle',
      center: posAtT,
      r: 1.5, // radius
      style: { fill: '#fbbf24', stroke: '#d97706', lineWidth: 1 },
    });

    // Velocity Vector
    if (posAtT[1] > GROUND_Y || t === 0) {
      // Scale velocity vector for visual purposes
      const vScale = 0.2; 
      shapes.push({
        kind: 'line',
        from: posAtT,
        to: [posAtT[0] + velAtT[0] * vScale, posAtT[1] + velAtT[1] * vScale],
        style: { stroke: '#f87171', lineWidth: 1.5 },
      });
    }

    // ── Range Marker ────────────────────────────────────────────────────
    if (pathPoints.length > 0) {
      const finalPoint = pathPoints[pathPoints.length - 1];
      shapes.push({
        kind: 'line',
        from: [finalPoint[0], GROUND_Y],
        to: [finalPoint[0], GROUND_Y - 5],
        style: { stroke: 'rgba(251, 191, 36, 0.5)', lineWidth: 1 },
      });
      shapes.push({
        kind: 'text',
        at: [finalPoint[0], GROUND_Y - 7],
        text: `R = ${finalPoint[0].toFixed(1)}m`,
        style: { fill: '#fbbf24', font: '11px "Inter", sans-serif', textAlign: 'center' },
      });
    }

    return {
      bounds: BOUNDS,
      background: '#0a0e17',
      shapes,
    };
  },
};

/**
 * Compute derived quantities for projectile motion.
 */
export function computeProjectileDerived(params: Record<string, number | string>): Record<string, number | string> {
  const v0 = params.initial_velocity as number;
  const theta_deg = params.launch_angle as number;
  const g = params.gravity as number;
  
  const theta = (theta_deg * Math.PI) / 180;
  
  // These are formulas specifically for "no drag" case as specified in the schema
  const range = (v0 * v0 * Math.sin(2 * theta)) / g;
  const maxHeight = (v0 * v0 * Math.pow(Math.sin(theta), 2)) / (2 * g);
  const timeOfFlight = (2 * v0 * Math.sin(theta)) / g;

  return {
    range_no_drag: range.toFixed(2),
    max_height_no_drag: maxHeight.toFixed(2),
    time_of_flight_no_drag: timeOfFlight.toFixed(2),
  };
}

