import type { Scene3DModule } from '../types/conceptSpec';
import type { Shape3D } from '../components/renderers/WebGL3DRenderer';
import { rk4Step } from '../engine/solvers/particle/integrators/rk4';

export const orbitalMotionScene: Scene3DModule = {
  computeFrame(params, t) {
    const GM = Number(params.star_mass) || 100;
    
    // Initial state vector: [x, y, z, vx, vy, vz]
    const initialState = [
      0, // x
      Number(params.planet_y) || 10, // y
      0, // z
      Number(params.planet_vx) || 3, // vx
      0, // vy
      0  // vz
    ];

    // Derivative function: Gravity
    // a = -GM / r^2 * (r_vec / r) = -GM / r^3 * r_vec
    const deriv = (_time: number, state: number[]) => {
      const [x, y, z, vx, vy, vz] = state;
      const r_squared = x*x + y*y + z*z;
      const r = Math.sqrt(r_squared);
      
      const ax = -GM * x / (r_squared * r);
      const ay = -GM * y / (r_squared * r);
      const az = -GM * z / (r_squared * r);

      return [vx, vy, vz, ax, ay, az];
    };

    // Integrate to time t
    // To be precise we need many small steps. For O(1) rendering we'd use Kepler's eq, 
    // but for simplicity in this demo we'll just take fixed time steps.
    const dt = 0.05;
    const steps = Math.floor(t / dt);
    
    let currentState = [...initialState];
    // Trace path
    const path: [number, number, number][] = [];
    
    // Simulate from 0 to t to find current position and trail
    // (In production, this would be cached in the engine, but this is fine for demo)
    let tempState = [...initialState];
    for (let i = 0; i <= Math.max(steps, 200); i++) { // pre-compute full orbit trail approx
      tempState = rk4Step(tempState, i * dt, dt, deriv);
      path.push([tempState[0], tempState[1], tempState[2]]);
    }

    for (let i = 0; i < steps; i++) {
      currentState = rk4Step(currentState, i * dt, dt, deriv);
    }

    const [px, py, pz] = currentState;

    const shapes: Shape3D[] = [
      // Central Star
      {
        id: 'star',
        type: 'sphere',
        x: 0, y: 0, z: 0,
        radius: 2,
        color: '#ffcc00'
      },
      // Planet
      {
        id: 'planet',
        type: 'sphere',
        x: px, y: py, z: pz,
        radius: 0.5,
        color: '#00aaff'
      },
    ];

    return { shapes };
  }
};
