import React from 'react';

export interface ParameterSpec {
  default: number;
  unit: string;
  range: [number, number];
}

interface ParameterPanelProps {
  parameters: Record<string, ParameterSpec>;
  values: Record<string, number>;
  onChange: (key: string, value: number) => void;
}

export const ParameterPanel: React.FC<ParameterPanelProps> = ({ parameters, values, onChange }) => {
  return (
    <div className="flex flex-col gap-4 p-4 bg-slate-900 text-white rounded-xl border border-slate-700/50 shadow-2xl backdrop-blur-md">
      <h3 className="text-lg font-semibold border-b border-slate-700 pb-2">Simulation Parameters</h3>
      <div className="flex flex-col gap-4">
        {Object.entries(parameters).map(([key, spec]) => (
          <div key={key} className="flex flex-col gap-1">
            <div className="flex justify-between items-center text-sm">
              <span className="font-medium text-slate-300">{key}</span>
              <span className="text-slate-400 font-mono">
                {values[key]?.toFixed(2)} {spec.unit}
              </span>
            </div>
            <input
              type="range"
              min={spec.range[0]}
              max={spec.range[1]}
              step={(spec.range[1] - spec.range[0]) / 100}
              value={values[key] ?? spec.default}
              onChange={(e) => onChange(key, parseFloat(e.target.value))}
              className="w-full accent-blue-500 bg-slate-800 rounded-lg appearance-none h-2"
            />
          </div>
        ))}
      </div>
    </div>
  );
};
