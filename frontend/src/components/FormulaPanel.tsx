import type { ConceptSpec } from '../types/conceptSpec';
import KaTeXBlock from './KaTeXBlock';
import './FormulaPanel.css';

interface FormulaPanelProps {
  spec: ConceptSpec;
  derivedValues: Record<string, number | string>;
}

export default function FormulaPanel({ spec, derivedValues }: FormulaPanelProps) {
  if (!spec.derived_quantities || spec.derived_quantities.length === 0) {
    return null;
  }

  return (
    <div className="numora-formula-panel">
      <h3 className="numora-panel-title">Live Equations</h3>
      <div className="numora-formula-list">
        {spec.derived_quantities.map((dq) => {
          const val = derivedValues[dq.id];
          let displayVal = '---';
          if (typeof val === 'number') {
            displayVal = val.toFixed(3);
          } else if (typeof val === 'string') {
            displayVal = val;
          }
          
          return (
            <div key={dq.id} className="numora-formula-card">
              <div className="numora-formula-math">
                {/* We render the symbolic formula */}
                <KaTeXBlock math={dq.formula} />
              </div>
              <div className="numora-formula-result">
                {/* We render the evaluated result */}
                <KaTeXBlock math={`${dq.symbol || dq.id} = ${displayVal} ${dq.unit ? `\\text{ ${dq.unit}}` : ''}`} />
              </div>
              <p className="numora-formula-explanation">{dq.explanation}</p>
            </div>
          );
        })}
      </div>
    </div>
  );
}
