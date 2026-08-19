/**
 * Numora — SliderControl
 *
 * Schema-driven slider component for numeric variables.
 * Renders a slider with label, LaTeX symbol, current value, and unit.
 */

import { useCallback } from 'react';
import type { Variable } from '../../types/conceptSpec';
import katex from 'katex';

interface SliderControlProps {
  variable: Variable;
  value: number;
  onChange: (id: string, value: number) => void;
}

export default function SliderControl({ variable, value, onChange }: SliderControlProps) {
  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      onChange(variable.id, parseFloat(e.target.value));
    },
    [variable.id, onChange]
  );

  // Render LaTeX symbol
  let symbolHtml = '';
  if (variable.symbol) {
    try {
      symbolHtml = katex.renderToString(variable.symbol, { throwOnError: false });
    } catch {
      symbolHtml = variable.symbol;
    }
  }

  const step = variable.step ?? (variable.max !== undefined && variable.min !== undefined
    ? (variable.max - variable.min) / 200
    : 0.01);

  return (
    <div className="numora-slider-control" id={`control-${variable.id}`}>
      <div className="numora-slider-header">
        <div className="numora-slider-label">
          {symbolHtml && (
            <span
              className="numora-slider-symbol"
              dangerouslySetInnerHTML={{ __html: symbolHtml }}
            />
          )}
          <span className="numora-slider-name">{variable.label}</span>
        </div>
        <span className="numora-slider-value">
          {typeof value === 'number' ? (
            Number.isInteger(step) && step >= 1
              ? value.toFixed(0)
              : value.toFixed(Math.max(0, -Math.floor(Math.log10(step))))
          ) : value}
          {variable.unit && <span className="numora-slider-unit"> {variable.unit}</span>}
        </span>
      </div>
      <input
        type="range"
        id={`slider-${variable.id}`}
        min={variable.min}
        max={variable.max}
        step={step}
        value={value}
        onChange={handleChange}
        className="numora-slider-input"
        style={{
          background: `linear-gradient(to right, #00ffc6 0%, #00ffc6 ${
            ((value - (variable.min ?? 0)) / ((variable.max ?? 100) - (variable.min ?? 0))) * 100
          }%, #333 ${
            ((value - (variable.min ?? 0)) / ((variable.max ?? 100) - (variable.min ?? 0))) * 100
          }%, #333 100%)`
        }}
      />
    </div>
  );
}
