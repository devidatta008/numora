import React, { useEffect, useRef } from 'react';
import { Shape } from '../../../types/conceptSpec';

interface SimulationCanvasProps {
  shapes: Shape[];
  width?: number;
  height?: number;
  backgroundColor?: string;
}

export const SimulationCanvas: React.FC<SimulationCanvasProps> = ({
  shapes,
  width = 800,
  height = 600,
  backgroundColor = '#0f172a'
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Clear background
    ctx.fillStyle = backgroundColor;
    ctx.fillRect(0, 0, width, height);

    // Coordinate system transform (stub)
    ctx.save();
    // Assuming origin at center and standard cartesian
    ctx.translate(width / 2, height / 2);
    ctx.scale(1, -1);

    // Render shapes
    for (const shape of shapes) {
      if (shape.kind === 'circle' && shape.at) {
        ctx.beginPath();
        ctx.arc(shape.at[0] * 50, shape.at[1] * 50, shape.radius || 5, 0, 2 * Math.PI);
        if (shape.style?.fill) {
          ctx.fillStyle = shape.style.fill;
          ctx.fill();
        }
      } else if (shape.kind === 'path' && shape.points) {
        ctx.beginPath();
        if (shape.points.length > 0) {
          ctx.moveTo(shape.points[0][0] * 50, shape.points[0][1] * 50);
          for (let i = 1; i < shape.points.length; i++) {
            ctx.lineTo(shape.points[i][0] * 50, shape.points[i][1] * 50);
          }
        }
        if (shape.style?.stroke) {
          ctx.strokeStyle = shape.style.stroke;
          ctx.lineWidth = shape.style.lineWidth || 2;
          ctx.stroke();
        }
      }
    }

    ctx.restore();
  }, [shapes, width, height, backgroundColor]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className="rounded-xl shadow-2xl border border-slate-700 max-w-full h-auto"
    />
  );
};
