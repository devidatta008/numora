import React, { useState, useMemo } from 'react';
import type { ConceptMetadata } from '../api';
import KaTeXBlock from './KaTeXBlock';

export interface CurriculumItem {
  id?: string; // If matched to pre-seeded concept ID
  query?: string; // Query to resolve/generate
  title: string;
  classLevel: '11' | '12';
  subject: 'Physics' | 'Mathematics';
  chapter: string;
  difficulty: 'beginner' | 'intermediate' | 'advanced';
  shortDescription: string;
  formulaBadge?: string;
  icon: string;
  isPreloaded?: boolean;
}

export const CURRICULUM_DATA: CurriculumItem[] = [
  // ─── CLASS 11 PHYSICS ───────────────────────────────────────────────
  {
    id: 'projectile_motion',
    title: 'Projectile Motion with Drag',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Motion in a Plane',
    difficulty: 'beginner',
    shortDescription: 'Trajectory of a projectile under gravity with aerodynamic air resistance and variable launch angles.',
    formulaBadge: 'y(x) = x\\tan\\theta - \\frac{gx^2}{2v_0^2\\cos^2\\theta}',
    icon: '🎯',
    isPreloaded: true,
  },
  {
    query: '1D kinematics with constant acceleration and velocity time graph',
    title: '1D Kinematics & Velocity-Time',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Motion in a Straight Line',
    difficulty: 'beginner',
    shortDescription: 'Interactive displacement, velocity, and acceleration graphs for uniform acceleration.',
    formulaBadge: 'v = u + at, \\; s = ut + \\frac{1}{2}at^2',
    icon: '🏎️',
  },
  {
    query: 'Inclined plane with static and kinetic friction block motion',
    title: 'Inclined Plane & Friction',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Laws of Motion',
    difficulty: 'intermediate',
    shortDescription: 'Forces on a block on an incline: normal force, gravity components, and static vs kinetic friction.',
    formulaBadge: 'f_s \\le \\mu_s N, \\; a = g(\\sin\\theta - \\mu_k\\cos\\theta)',
    icon: '📐',
  },
  {
    query: 'Atwood Machine two masses over a pulley system',
    title: 'Atwood Machine (Pulley System)',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Laws of Motion',
    difficulty: 'beginner',
    shortDescription: 'Two unequal masses suspended over a frictionless pulley demonstrating Newton’s Second Law.',
    formulaBadge: 'a = \\frac{m_2 - m_1}{m_1 + m_2}g',
    icon: '⚙️',
  },
  {
    query: 'Conservation of mechanical energy with pendulum and spring',
    title: 'Conservation of Mechanical Energy',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Work, Energy & Power',
    difficulty: 'intermediate',
    shortDescription: 'Continuous transformation between kinetic energy and potential energy in an oscillating system.',
    formulaBadge: 'E_{total} = \\frac{1}{2}mv^2 + mgh = \\text{const}',
    icon: '⚡',
  },
  {
    id: 'orbital_motion',
    title: 'Keplerian Orbital Mechanics',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Gravitation',
    difficulty: 'intermediate',
    shortDescription: 'Planetary orbits in 3D around a central mass under Newton’s law of universal gravitation.',
    formulaBadge: 'F = G\\frac{M m}{r^2}, \\; T^2 \\propto a^3',
    icon: '🪐',
    isPreloaded: true,
  },
  {
    query: 'Simple Harmonic Motion mass on spring with damping and phase space',
    title: 'Simple Harmonic Motion (SHM)',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Oscillations',
    difficulty: 'intermediate',
    shortDescription: 'Harmonic oscillator displacement, velocity, acceleration, and damping effects over time.',
    formulaBadge: 'x(t) = A\\cos(\\omega t + \\phi), \\; \\omega = \\sqrt{k/m}',
    icon: '〰️',
  },
  {
    query: 'Carnot cycle PV diagram with isothermal and adiabatic expansions',
    title: 'Carnot Engine & P-V Cycle',
    classLevel: '11',
    subject: 'Physics',
    chapter: 'Thermodynamics',
    difficulty: 'advanced',
    shortDescription: 'Reversible thermodynamic heat engine cycle on a Pressure-Volume diagram showing maximum efficiency.',
    formulaBadge: '\\eta = 1 - \\frac{T_C}{T_H}',
    icon: '🔥',
  },

  // ─── CLASS 12 PHYSICS ───────────────────────────────────────────────
  {
    id: 'ydse',
    title: "Young's Double Slit Experiment",
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Wave Optics',
    difficulty: 'intermediate',
    shortDescription: 'Wave interference and photon-by-photon accumulation forming fringe patterns on a screen.',
    formulaBadge: '\\Delta y = \\frac{\\lambda D}{d}, \\; I = I_0 \\cos^2\\left(\\frac{\\pi d y}{\\lambda D}\\right)',
    icon: '🌊',
    isPreloaded: true,
  },
  {
    query: 'Electric dipole field lines and equipotential surfaces',
    title: 'Electric Dipole Field Lines',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Electrostatics',
    difficulty: 'intermediate',
    shortDescription: 'Interactive electric field vectors, field lines, and equipotential contours of point charges and dipoles.',
    formulaBadge: 'V(r) = \\frac{1}{4\\pi\\epsilon_0}\\frac{p\\cos\\theta}{r^2}',
    icon: '⚡',
  },
  {
    query: 'Parallel plate capacitor with dielectric slab insertion and capacitance',
    title: 'Capacitor & Dielectric Slab',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Electrostatic Potential',
    difficulty: 'beginner',
    shortDescription: 'Charge storage, electric field reduction, and capacitance increase upon dielectric insertion.',
    formulaBadge: 'C = \\frac{\\kappa \\epsilon_0 A}{d}',
    icon: '🔋',
  },
  {
    query: 'Lorentz force on charged particle in uniform magnetic field helical motion',
    title: 'Lorentz Force & Magnetic Helices',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Moving Charges & Magnetism',
    difficulty: 'intermediate',
    shortDescription: 'Circular and helical trajectory of a charged particle moving through a uniform magnetic field.',
    formulaBadge: '\\vec{F} = q(\\vec{v} \\times \\vec{B}), \\; r = \\frac{mv}{qB}',
    icon: '🧲',
  },
  {
    query: 'Series RLC alternating current resonance and impedance phasor diagram',
    title: 'RLC Circuit AC Resonance',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Alternating Current',
    difficulty: 'advanced',
    shortDescription: 'Phasor diagrams, impedance, current amplitude resonance, and phase angle in an RLC circuit.',
    formulaBadge: 'Z = \\sqrt{R^2 + (\\omega L - \\frac{1}{\\omega C})^2}',
    icon: '🔌',
  },
  {
    query: 'Photoelectric effect stopping potential frequency and work function',
    title: 'Photoelectric Effect (Einstein)',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Dual Nature of Radiation',
    difficulty: 'intermediate',
    shortDescription: 'Emission of electrons from metal surface with variable light frequency, intensity, and stopping potential.',
    formulaBadge: 'K_{max} = h\\nu - \\Phi = e V_0',
    icon: '⚛️',
  },
  {
    query: 'Thin convex and concave lens ray diagram with object distance and magnification',
    title: 'Thin Lens Ray Optics',
    classLevel: '12',
    subject: 'Physics',
    chapter: 'Ray Optics',
    difficulty: 'beginner',
    shortDescription: 'Real and virtual image formation with convex and concave lenses using principal rays.',
    formulaBadge: '\\frac{1}{f} = \\frac{1}{v} - \\frac{1}{u}',
    icon: '🔍',
  },

  // ─── CLASS 11 MATHEMATICS ───────────────────────────────────────────
  {
    query: 'Unit circle trigonometry with sine cosine tangent dynamic angle',
    title: 'Unit Circle & Trig Functions',
    classLevel: '11',
    subject: 'Mathematics',
    chapter: 'Trigonometric Functions',
    difficulty: 'beginner',
    shortDescription: 'Interactive unit circle tracing real-time sine, cosine, and tangent values and wave generation.',
    formulaBadge: '\\sin^2\\theta + \\cos^2\\theta = 1',
    icon: '⭕',
  },
  {
    query: 'Conic sections parabola ellipse hyperbola eccentricity focus directrix',
    title: 'Conic Sections & Eccentricity',
    classLevel: '11',
    subject: 'Mathematics',
    chapter: 'Conic Sections',
    difficulty: 'intermediate',
    shortDescription: 'Continuous morphing between circle, ellipse, parabola, and hyperbola as eccentricity e changes.',
    formulaBadge: '\\frac{x^2}{a^2} + \\frac{y^2}{b^2} = 1, \\; e = \\sqrt{1 - b^2/a^2}',
    icon: '🪞',
  },
  {
    query: 'Limit of (sin x)/x as x approaches 0 squeeze theorem visualizer',
    title: 'Limit of (sin x)/x as x → 0',
    classLevel: '11',
    subject: 'Mathematics',
    chapter: 'Limits & Derivatives',
    difficulty: 'beginner',
    shortDescription: 'Visual proof of the fundamental trigonometric limit using geometric squeeze theorem.',
    formulaBadge: '\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1',
    icon: '📊',
  },

  // ─── CLASS 12 MATHEMATICS ───────────────────────────────────────────
  {
    id: 'derivative_as_slope',
    title: 'Derivative as Instantaneous Slope',
    classLevel: '12',
    subject: 'Mathematics',
    chapter: 'Continuity & Differentiability',
    difficulty: 'beginner',
    shortDescription: 'Secant line converging to the tangent line as step size h approaches zero, revealing the derivative.',
    formulaBadge: "f'(x) = \\lim_{h \\to 0} \\frac{f(x+h) - f(x)}{h}",
    icon: '📈',
    isPreloaded: true,
  },
  {
    query: 'Riemann sums and definite integral as area under curve with rectangles',
    title: 'Definite Integral & Riemann Sums',
    classLevel: '12',
    subject: 'Mathematics',
    chapter: 'Integrals',
    difficulty: 'intermediate',
    shortDescription: 'Left, right, and midpoint rectangular approximations converging to exact integral area.',
    formulaBadge: '\\int_a^b f(x)dx = \\lim_{n \\to \\infty} \\sum_{i=1}^n f(x_i^*)\\Delta x',
    icon: '∫',
  },
  {
    query: 'First order differential equation exponential growth decay vector direction field',
    title: 'Differential Equations & Slope Fields',
    classLevel: '12',
    subject: 'Mathematics',
    chapter: 'Differential Equations',
    difficulty: 'intermediate',
    shortDescription: 'Direction fields and trajectory curves for dy/dx = f(x,y) showing solution families.',
    formulaBadge: '\\frac{dy}{dx} = ky \\implies y(t) = y_0 e^{kt}',
    icon: '📉',
  },
  {
    query: '3D vector cross product parallelogram area and right hand rule normal vector',
    title: '3D Vector Cross Product',
    classLevel: '12',
    subject: 'Mathematics',
    chapter: 'Vector Algebra',
    difficulty: 'intermediate',
    shortDescription: 'Interactive 3D vectors showing cross product magnitude as parallelogram area and perpendicular normal.',
    formulaBadge: '\\vec{a} \\times \\vec{b} = |\\vec{a}||\\vec{b}|\\sin\\theta \\; \\hat{n}',
    icon: '📐',
  },
  {
    query: 'Normal distribution Gaussian curve probability mean and standard deviation',
    title: 'Normal (Gaussian) Distribution',
    classLevel: '12',
    subject: 'Mathematics',
    chapter: 'Probability',
    difficulty: 'intermediate',
    shortDescription: 'Bell curve probability density function with adjustable mean (μ), standard deviation (σ), and 68-95-99.7 rule.',
    formulaBadge: 'f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}}e^{-\\frac{1}{2}\\left(\\frac{x-\\mu}{\\sigma}\\right)^2}',
    icon: '🔔',
  },
];

interface ConceptCatalogProps {
  concepts: ConceptMetadata[];
  onSelectConcept: (conceptId: string | null, searchPrompt?: string) => void;
  onSearchQuery: (query: string) => void;
  isSearching?: boolean;
}

export const ConceptCatalog: React.FC<ConceptCatalogProps> = ({
  concepts,
  onSelectConcept,
  onSearchQuery,
  isSearching = false,
}) => {
  const [searchInput, setSearchInput] = useState('');
  const [activeSubject, setActiveSubject] = useState<'Physics' | 'Mathematics'>('Physics');
  const [expandedChapterKey, setExpandedChapterKey] = useState<string | null>(null);

  // Match backend concepts with curriculum
  const backendConceptMap = useMemo(() => {
    const map = new Map<string, ConceptMetadata>();
    concepts.forEach(c => map.set(c.id, c));
    return map;
  }, [concepts]);

  const filteredCurriculum = useMemo(() => {
    return CURRICULUM_DATA.filter(item => {
      // Filter by subject
      if (item.subject !== activeSubject) return false;

      // Text search
      if (searchInput.trim()) {
        const q = searchInput.toLowerCase();
        const matchesTitle = item.title.toLowerCase().includes(q);
        const matchesChapter = item.chapter.toLowerCase().includes(q);
        const matchesDesc = item.shortDescription.toLowerCase().includes(q);
        const matchesSubject = item.subject.toLowerCase().includes(q);
        return matchesTitle || matchesChapter || matchesDesc || matchesSubject;
      }

      return true;
    });
  }, [activeSubject, searchInput]);

  // Group filtered items by Chapter
  const groupedChapters = useMemo(() => {
    const groups: { [key: string]: CurriculumItem[] } = {};
    filteredCurriculum.forEach(item => {
      const key = `${item.subject} (Class ${item.classLevel}) — ${item.chapter}`;
      if (!groups[key]) groups[key] = [];
      groups[key].push(item);
    });
    return groups;
  }, [filteredCurriculum]);

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchInput.trim()) return;
    onSearchQuery(searchInput.trim());
  };

  const handleCardClick = (item: CurriculumItem) => {
    if (item.id && backendConceptMap.has(item.id)) {
      onSelectConcept(item.id);
    } else {
      // Trigger AI resolver / generator with the curriculum query
      const queryToRun = item.query || item.title;
      onSearchQuery(queryToRun);
    }
  };

  return (
    <div className="numora-catalog-container">
      {/* ── Top Hero & Search Section ────────────────────────────────────────── */}
      <div className="numora-catalog-hero">
        <div className="catalog-hero-pill">
          <span className="pill-dot">●</span> Class 11 & 12 Interactive Physics & Math
        </div>
        <h1 className="catalog-hero-title">
          Explore Concepts & <span className="catalog-gradient-text">Simulations</span>
        </h1>
        <p className="catalog-hero-sub">
          Select any chapter concept below or search with natural language to generate or launch instant simulations.
        </p>

        {/* Search Bar */}
        <form className="catalog-search-form" onSubmit={handleFormSubmit}>
          <div className="catalog-search-wrap">
            <span className="catalog-search-icon">🔍</span>
            <input
              type="text"
              className="catalog-search-input"
              placeholder="Search e.g. 'SHM damping', 'YDSE fringe width', 'Electric Dipole'..."
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
            />
            {searchInput && (
              <button
                type="button"
                className="catalog-search-clear"
                onClick={() => setSearchInput('')}
                title="Clear"
              >
                ✕
              </button>
            )}
            <button
              type="submit"
              className="catalog-search-btn"
              disabled={isSearching || !searchInput.trim()}
            >
              {isSearching ? (
                <span className="btn-spinner" />
              ) : (
                <span>⚡ Visualize</span>
              )}
            </button>
          </div>
        </form>

        {/* Curriculum Switcher Tabs */}
        <div className="catalog-subject-toggle">
          <button
            className={`subject-toggle-btn ${activeSubject === 'Physics' ? 'active' : ''}`}
            onClick={() => { setActiveSubject('Physics'); setExpandedChapterKey(null); }}
          >
            ⚙️ Physics
          </button>
          <button
            className={`subject-toggle-btn ${activeSubject === 'Mathematics' ? 'active' : ''}`}
            onClick={() => { setActiveSubject('Mathematics'); setExpandedChapterKey(null); }}
          >
            📐 Mathematics
          </button>
        </div>
      </div>

      {/* ── Chapter Grid or Concept Detail View ────────────────────────────────────────── */}
      <div className="numora-catalog-content">
        {Object.keys(groupedChapters).length === 0 ? (
          <div className="catalog-empty-state">
            <div className="empty-icon">🔬</div>
            <h3>No pre-written concept matched "{searchInput}"</h3>
            <p>Click below to generate this custom concept with the AI Physics Engine:</p>
            <button
              className="catalog-generate-prompt-btn"
              onClick={() => onSearchQuery(searchInput)}
            >
              ⚡ Generate Simulation for "{searchInput}"
            </button>
          </div>
        ) : expandedChapterKey ? (
          /* Drill-down View: Showing concepts for the selected chapter */
          <div className="catalog-chapter-details">
            <button className="back-to-chapters-btn" onClick={() => setExpandedChapterKey(null)}>
              ← Back to Chapters
            </button>
            <div className="chapter-details-header">
              <span className="chapter-indicator">◈</span>
              <h2 className="chapter-title">{expandedChapterKey.split(' — ')[1]}</h2>
              <span className="chapter-count">{groupedChapters[expandedChapterKey].length} concepts</span>
            </div>
            
            <div className="concept-details-list">
              {groupedChapters[expandedChapterKey].map((item, idx) => {
                const isPreloaded = !!(item.id && backendConceptMap.has(item.id));
                return (
                  <div key={idx} className={`concept-detail-card ${isPreloaded ? 'is-preloaded' : 'is-ai'}`}>
                    <div className="detail-card-header">
                      <span className="card-icon">{item.icon}</span>
                      <div className="card-badges">
                        <span className="badge-class">Class {item.classLevel}</span>
                        <span className={`badge-difficulty ${item.difficulty}`}>{item.difficulty}</span>
                        {isPreloaded ? (
                          <span className="badge-status ready">✓ Instant</span>
                        ) : (
                          <span className="badge-status ai">⚡ AI Ready</span>
                        )}
                      </div>
                    </div>
                    
                    <h3 className="detail-card-title">{item.title}</h3>
                    <p className="detail-card-desc">{item.shortDescription}</p>
                    
                    {item.formulaBadge && (
                      <div className="card-formula-box">
                        <KaTeXBlock math={item.formulaBadge} inline />
                      </div>
                    )}
                    
                    <button className="btn-liquid-glass" onClick={() => handleCardClick(item)}>
                      <span>{isPreloaded ? 'Launch Simulation' : 'Generate & Visualize'}</span>
                      <span className="action-arrow">▶</span>
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          /* Grid View: Showing Chapter Tiles */
          <div className="chapter-tiles-grid">
            {Object.entries(groupedChapters).map(([chapterKey, items]) => {
              const chapterName = chapterKey.split(' — ')[1];
              return (
                <div 
                  key={chapterKey} 
                  className="chapter-tile"
                  onClick={() => setExpandedChapterKey(chapterKey)}
                >
                  <div className="tile-icon">
                    {activeSubject === 'Physics' ? '🌌' : '📐'}
                  </div>
                  <div className="tile-content">
                    <h3 className="tile-title">{chapterName}</h3>
                    <span className="tile-count">{items.length} {items.length === 1 ? 'concept' : 'concepts'}</span>
                  </div>
                  <div className="tile-arrow">→</div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
