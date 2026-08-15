import { Canvas } from '@react-three/fiber';
import { OrbitControls, Stars, Grid } from '@react-three/drei';
import { Suspense } from 'react';

// Using a similar shape system as Canvas2D, but in 3D
export type Shape3D = {
  id: string;
  type: 'sphere' | 'box' | 'cylinder' | 'line';
  x: number;
  y: number;
  z: number;
  color?: string;
  radius?: number; // for sphere
  width?: number; // for box
  height?: number; // for box/cylinder
  depth?: number; // for box
  points?: [number, number, number][]; // for lines
  opacity?: number;
};

interface WebGL3DRendererProps {
  frame: { shapes: Shape3D[] } | null;
  width: number;
  height: number;
}

export default function WebGL3DRenderer({ frame, width, height }: WebGL3DRendererProps) {
  if (!frame) return null;

  return (
    <div style={{ width, height, background: '#111', borderRadius: '8px', overflow: 'hidden' }}>
      <Canvas camera={{ position: [0, 20, 40], fov: 45 }}>
        <color attach="background" args={['#050505']} />
        <ambientLight intensity={0.5} />
        <pointLight position={[10, 10, 10]} intensity={1} />
        
        <Suspense fallback={null}>
          {frame.shapes.map((shape) => (
            <RenderShape3D key={shape.id} shape={shape} />
          ))}
        </Suspense>

        <OrbitControls makeDefault />
        <Stars radius={100} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />
        <Grid infiniteGrid fadeDistance={50} sectionColor="#444" cellColor="#222" />
      </Canvas>
    </div>
  );
}

function RenderShape3D({ shape }: { shape: Shape3D }) {
  const { type, x, y, z, color = 'white', opacity = 1 } = shape;
  const transparent = opacity < 1;

  if (type === 'sphere') {
    return (
      <mesh position={[x, y, z]}>
        <sphereGeometry args={[shape.radius || 1, 32, 32]} />
        <meshStandardMaterial color={color} transparent={transparent} opacity={opacity} />
      </mesh>
    );
  }

  if (type === 'box') {
    return (
      <mesh position={[x, y, z]}>
        <boxGeometry args={[shape.width || 1, shape.height || 1, shape.depth || 1]} />
        <meshStandardMaterial color={color} transparent={transparent} opacity={opacity} />
      </mesh>
    );
  }

  // Add more geometries as needed (cylinders, lines for orbits)
  return null;
}
