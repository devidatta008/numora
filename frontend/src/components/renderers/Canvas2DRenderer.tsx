/**
 * Numora — Canvas2DRenderer
 *
 * Renders a FrameDescription onto an HTML5 Canvas using the frame interpreter.
 * This is the renderer for concepts with render.type === 'canvas_2d'.
 */

import { useRef, useEffect, useCallback } from 'react';
import { renderFrame } from '../../engine/frameInterpreter';
import type { FrameDescription } from '../../types/conceptSpec';

interface Canvas2DRendererProps {
  frame: FrameDescription | null;
  width?: number;
  height?: number;
  zoom?: number;
  pan?: { x: number; y: number };
  className?: string;
}

export default function Canvas2DRenderer({
  frame,
  width = 800,
  height = 500,
  zoom = 1,
  pan = { x: 0, y: 0 },
  className = '',
}: Canvas2DRendererProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frame) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Handle HiDPI displays
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Apply zoom and pan mathematically to world bounds
    let drawFrame = frame;
    if (frame.bounds) {
      const [rawXMin, rawYMin, rawXMax, rawYMax] = frame.bounds;
      const worldW = rawXMax - rawXMin || 1;
      const worldH = rawYMax - rawYMin || 1;

      // Calculate pixels per world unit (ignoring padding for simple pan approximation)
      const pxPerWorldX = width / worldW;
      const pxPerWorldY = height / worldH;

      // Pan shifts the world bounds opposite to drag direction
      const panWorldX = -pan.x / pxPerWorldX;
      // y-axis in world is usually up, canvas is down.
      // Dragging down (pan.y > 0) means we want to see higher Y values?
      // Dragging down (pan.y > 0) shifts canvas visually down. So camera moved up.
      // So world bounds Y should increase.
      const panWorldY = pan.y / pxPerWorldY;

      const xCenter = (rawXMin + rawXMax) / 2 + panWorldX;
      const yCenter = (rawYMin + rawYMax) / 2 + panWorldY;
      const w = worldW / zoom;
      const h = worldH / zoom;
      
      drawFrame = {
        ...frame,
        bounds: [xCenter - w / 2, yCenter - h / 2, xCenter + w / 2, yCenter + h / 2],
      };
    }

    renderFrame(ctx, drawFrame, width, height);
  }, [frame, width, height, zoom, pan]);

  useEffect(() => {
    draw();
  }, [draw]);

  return (
    <canvas
      ref={canvasRef}
      className={`numora-canvas-renderer ${className}`}
      style={{ width: `${width}px`, height: `${height}px` }}
    />
  );
}
