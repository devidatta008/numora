/**
 * Numora — DropdownControl
 *
 * Schema-driven dropdown component for categorical variables.
 */

import { useCallback } from 'react';
import type { Variable } from '../../types/conceptSpec';

interface DropdownControlProps {
  variable: Variable;
  value: string;
  onChange: (id: string, value: string) => void;
}

export default function DropdownControl({ variable, value, onChange }: DropdownControlProps) {
  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLSelectElement>) => {
      onChange(variable.id, e.target.value);
    },
    [variable.id, onChange]
  );

  return (
    <div className="numora-dropdown-control" id={`control-${variable.id}`}>
      <label className="numora-dropdown-label" htmlFor={`dropdown-${variable.id}`}>
        {variable.label}
      </label>
      <select
        id={`dropdown-${variable.id}`}
        value={value}
        onChange={handleChange}
        className="numora-dropdown-select"
      >
        {(variable.options ?? []).map((opt) => (
          <option key={opt} value={opt}>
            {opt}
          </option>
        ))}
      </select>
    </div>
  );
}
